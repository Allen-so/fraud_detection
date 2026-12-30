"""Reproducible, chronological fraud research. No test-set tuning."""
from __future__ import annotations
import hashlib, inspect, json, math, time, uuid
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, FunctionTransformer
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             roc_curve, confusion_matrix, precision_score, recall_score, f1_score)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

FEATURES = ["Time"] + [f"V{i}" for i in range(1,29)] + ["Amount"]
STAGES = ["import","audit","split","features","training","threshold","evaluation"]
MODELS = ["lr","rf","xgb","lgbm"]
IMPUTABLE = [c for c in FEATURES if c != "Time"]
CATEGORY = "Category"
INTERNAL = "__source_key"
PROFILE_NAMES={"ulb":"ULB / Worldline anonymized credit cards","banksim":"BankSim simulated bank payments","sparkov":"Sparkov simulated credit cards"}
PROFILE_COLUMNS={"ulb":FEATURES,"banksim":["Time","Amount",CATEGORY],"sparkov":["Time","Amount",CATEGORY,"Distance_km"]}

def input_columns(df):
    return [c for c in df.columns if c not in ("Class",INTERNAL)]

def schema_profile(df):
    return df.attrs.get("profile","ulb")

def adapt_source(df, require_target):
    """Recognize documented source schemas; never relabel arbitrary columns as PCA.
    IDs, demographics, direct addresses and label-derived fields are excluded.
    Raw row hashes preserve exact-duplicate semantics after reducing columns.
    """
    lookup={str(c).strip().lower():c for c in df.columns}
    def col(name):return df[lookup[name.lower()]]
    def numeric(name):
        raw=col(name);v=pd.to_numeric(raw,errors="coerce")
        if (raw.notna() & v.isna()).any() or np.isinf(v.to_numpy(dtype=float)).any():raise ValueError(f"Invalid numeric source column: {name}")
        return v
    def category(name):
        v=col(name).astype("string").str.strip().str.strip("'").str.strip('"')
        return v.replace("",pd.NA)
    if {"time","amount",*[f"v{i}" for i in range(1,29)]}<=set(lookup):
        df=df.rename(columns={lookup[c.lower()]:c for c in FEATURES+["Class"] if c.lower() in lookup})
        out=df[FEATURES+(["Class"] if "Class" in df else [])].copy();profile="ulb"
    elif {"step","amount","category","customer","merchant"}<=set(lookup):
        step=numeric("step");out=pd.DataFrame({"Time":step*86400,"Amount":numeric("amount"),CATEGORY:category("category")})
        if "fraud" in lookup:out["Class"]=col("fraud")
        profile="banksim"
    elif {"trans_date_trans_time","amt","category","lat","long","merch_lat","merch_long"}<=set(lookup):
        raw=col("trans_date_trans_time");dt=pd.to_datetime(raw,errors="coerce",format="mixed")
        if (raw.notna()&dt.isna()).any():raise ValueError("Malformed Sparkov transaction timestamp.")
        # Simulated local timestamps interpreted on a uniform axis; no time zone is inferred.
        seconds=(dt-pd.Timestamp("1970-01-01")).dt.total_seconds()
        lat,lon,mlat,mlon=[numeric(x) for x in ("lat","long","merch_lat","merch_long")]
        if ((abs(lat)>90)|(abs(mlat)>90)|(abs(lon)>180)|(abs(mlon)>180)).any():raise ValueError("Invalid geographic coordinates.")
        a,b,c,d=[np.radians(v) for v in (lat,lon,mlat,mlon)]
        hav=np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2
        dist=6371.0088*2*np.arcsin(np.sqrt(np.clip(hav,0,1)))
        out=pd.DataFrame({"Time":seconds,"Amount":numeric("amt"),CATEGORY:category("category"),"Distance_km":dist})
        if "is_fraud" in lookup:out["Class"]=col("is_fraud")
        profile="sparkov"
    else:
        missing=[c for c in FEATURES if c.lower() not in lookup]
        raise ValueError("Missing required columns / unknown schema. Supported: ULB (Time, V1–V28, Amount, Class), BankSim (step, amount, category, customer, merchant, fraud), Sparkov (trans_date_trans_time, amt, category, coordinates, is_fraud). Missing ULB fields: "+", ".join(missing))
    if require_target and "Class" not in out:raise ValueError("Missing required fraud label for recognized source.")
    if profile!="ulb":
        # Ignore transport-only CSV row index; hash original records with IDs retained solely for exact duplicates.
        keys=df.loc[:,[c for c in df if not str(c).lower().startswith("unnamed:")]]
        out[INTERNAL]=pd.util.hash_pandas_object(keys,index=False).astype("uint64")
    out.attrs["profile"]=profile
    return out
MISSING_METHODS = ("median","mean","mode","constant","drop","error")
NAMES = {"lr":"Logistic Regression","rf":"Random Forest","xgb":"XGBoost","lgbm":"LightGBM"}
DEFAULT = {"train_fraction":0.6,"validation_fraction":0.2,"seed":42,"drop_exact_duplicates":True,
           "elapsed_cycle":True,"amount_transform":"log","time_transform":"cycle","scaling":"standard",
           "selected_features":FEATURES.copy(),"missing_default":"median","missing_overrides":{},"missing_constant":0.0,
           "balance":True,"models": {
             "lr":{"C":1.0,"max_iter":300},
             "rf":{"n_estimators":120,"max_depth":12,"min_samples_leaf":3},
             "xgb":{"n_estimators":160,"max_depth":5,"learning_rate":0.07},
             "lgbm":{"n_estimators":180,"max_depth":6,"learning_rate":0.06,"num_leaves":31}},
           "threshold_mode":"f1","min_recall":0.75,"review_threshold":None,"selected_model":"auto"}
SOURCE = "ULB / Worldline · OpenML creditcard #1597 v1"
def read_dataset(path: Path, require_target=True, allow_missing=False):
    """Load and validate the actual feature contract. Reject missing/invalid fields."""
    df = pd.read_parquet(path) if path.suffix.lower() in (".parquet",".pq") else pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    if pd.Index([str(c).lower() for c in df.columns]).duplicated().any(): raise ValueError("Duplicate column names.")
    out=adapt_source(df,require_target)
    for c in input_columns(out)+(["Class"] if "Class" in out else []):
        if c==CATEGORY:continue
        original=out[c]
        out[c]=pd.to_numeric(original,errors="coerce")
        if (original.notna()&out[c].isna()).any() or np.isinf(out[c].to_numpy(dtype=float)).any():
            raise ValueError(f"Non-numeric or infinite values in {c}. Repair the source.")
    if not allow_missing and out.isna().any().any():
        raise ValueError("Missing, non-numeric or infinite values detected. Repair source data; no silent zero filling.")
    if "Class" in out and out.Class.isna().any():raise ValueError("Class labels cannot be missing or imputed.")
    if not require_target and out.Time.isna().any():raise ValueError("Scoring requires valid elapsed Time for every transaction.")
    if (out["Amount"]<0).any() or (out["Time"]<0).any():raise ValueError("Time and Amount must be nonnegative.")
    if "Class" in out:
        if not set(out.Class.unique()) <= {0,1}: raise ValueError("Class must be binary 0/1.")
        out["Class"]=out["Class"].astype("int8")
        if require_target and out.Class.nunique()!=2: raise ValueError("Training data needs both fraud and legitimate labels.")
    if len(out)==0: raise ValueError("Empty dataset.")
    return out

def records(df):
    """JSON-safe preview; preserve real missing cells as null."""
    return df.astype(object).where(pd.notna(df),None).to_dict("records")

def missing_policy(config,col):
    if col=="Time":return {"method":"drop"}
    if col==CATEGORY:return {"method":"mode"}
    return config.get("missing_overrides",{}).get(col,{"method":config.get("missing_default","median"),"value":config.get("missing_constant",0.0)})

def audit_dataset(df, drop_exact_duplicates=True, config=None):
    duplicates=int(df.duplicated().sum())
    clean=df.drop_duplicates().copy() if drop_exact_duplicates else df.copy()
    unique_rows=len(clean)
    cfg=config or DEFAULT
    cols=input_columns(df);counts=df[cols].isna().sum()
    for col in cols:
        method=missing_policy(cfg,col)["method"]
        if method=="error" and clean[col].isna().any():
            raise ValueError(f"{col} contains missing data; choose a treatment.")
    drop_cols=[col for col in cols if missing_policy(cfg,col)["method"]=="drop"]
    clean=clean.dropna(subset=drop_cols).copy()
    if clean.empty or clean.Class.nunique()!=2:raise ValueError("Cleaning leaves insufficient labelled examples.")
    # Chronological sorting is stable; learned imputers are fit after splitting.
    clean=clean.sort_values("Time",kind="stable").reset_index(drop=True)
    report={"rows_original":len(df),"rows_clean":len(clean),"duplicates":duplicates,"duplicates_removed":len(df)-unique_rows,"missing_rows_removed":unique_rows-len(clean),
            "missing":int(df.isna().sum().sum()),"missing_remaining":int(clean.isna().sum().sum()),
            "missing_columns":[{"column":c,"missing":int(counts[c]),"remaining":int(clean[c].isna().sum()),"method":missing_policy(cfg,c)["method"]} for c in cols],
            "fraud":int(clean.Class.sum()),"fraud_rate":float(clean.Class.mean()),
            "feature_count":len(cols),"time_min":float(clean.Time.min()),"time_max":float(clean.Time.max())}
    return clean,report

def temporal_split(df, train_fraction=.6, validation_fraction=.2):
    """Never shuffle. Keep a timestamp group entirely within one partition."""
    if not (.35<=train_fraction<=.8 and .1<=validation_fraction<=.4 and train_fraction+validation_fraction<=.9):
        raise ValueError("Train fraction 0.35–0.80; validation 0.10–0.40; test at least 0.10.")
    t=df.Time.to_numpy()
    n=len(df); a=int(np.searchsorted(t,t[int(n*train_fraction)],side="left"))
    b=int(np.searchsorted(t,t[int(n*(train_fraction+validation_fraction))],side="left"))
    parts={"train":df.iloc[:a],"validation":df.iloc[a:b],"test":df.iloc[b:]}
    summary={}
    for k,p in parts.items():
        if len(p)<2 or p.Class.nunique()!=2: raise ValueError(f"{k} partition has insufficient labelled examples; adjust split.")
        summary[k]={"rows":len(p),"fraud":int(p.Class.sum()),"rate":float(p.Class.mean()),
                    "time_min":float(p.Time.min()),"time_max":float(p.Time.max())}
    assert parts["train"].Time.max()<parts["validation"].Time.min() and parts["validation"].Time.max()<parts["test"].Time.min()
    return parts,summary

def fit_imputation(train, config):
    """Learn fills solely from observed training values, never labels or later partitions."""
    fills={}
    for col in input_columns(train):
        if col=="Time":continue
        policy=missing_policy(config,col); method=policy["method"]
        v=train[col].dropna()
        if col==CATEGORY:
            fills[col]=str(v.mode().iloc[0]) if not v.empty else "(missing)"
            continue
        if method in ("drop","error"):continue
        if method=="constant":z=float(policy.get("value",config["missing_constant"]))
        elif v.empty:raise ValueError(f"{col} has no observed training values. Choose a constant or remove rows.")
        elif method=="mean":z=float(v.mean())
        elif method=="median":z=float(v.median())
        else:z=float(v.mode().iloc[0])
        if not math.isfinite(z) or (col=="Amount" and z<0):raise ValueError(f"Invalid fill for {col}.")
        fills[col]=z
    return fills

def apply_imputation(df, fills):
    x=df.copy()
    for col,value in fills.items():x[col]=x[col].fillna(value)
    missing=[c for c in input_columns(x) if x[c].isna().any()]
    if missing:raise ValueError("Unresolved missing values: "+", ".join(missing)+". Drop-policy scoring rows must be repaired before scoring.")
    return x

def fit_categories(train,config,fills=None):
    if CATEGORY not in input_columns(train) or CATEGORY not in config["selected_features"]:return []
    train=apply_imputation(train,fills or {})
    levels=sorted(str(x) for x in train[CATEGORY].unique())
    if len(levels)>128:raise ValueError("More than 128 category values; use a reviewed lower-cardinality schema.")
    return levels

def transform_raw(df, elapsed_cycle=True, config=None, categories=None):
    """Deterministic derived features. Time is relative elapsed seconds, not clock time."""
    cfg=config or {"amount_transform":"log","time_transform":"cycle" if elapsed_cycle else "omit","selected_features":FEATURES}
    sel=cfg["selected_features"]
    x=df[[k for k in input_columns(df) if k in sel and k not in ("Time","Amount",CATEGORY)]].copy()
    if CATEGORY in sel and CATEGORY in df:
        if categories is None:raise ValueError("Fit category vocabulary on training first.")
        for level in categories:x["Category="+level]=(df[CATEGORY]==level).astype(float)
        x["Category=<unseen>"]=(~df[CATEGORY].isin(categories)).astype(float)
    if "Amount" in sel:
        if cfg["amount_transform"]=="log":x["log_amount"]=np.log1p(df.Amount)
        else:x["Amount"]=df.Amount
    if "Time" in sel:
        if cfg["time_transform"]=="cycle":
            theta=(df.Time.to_numpy()%86400)/86400*2*np.pi
            x["elapsed_sin"]=np.sin(theta);x["elapsed_cos"]=np.cos(theta)
        elif cfg["time_transform"]=="raw":x["Time"]=df.Time
    if not len(x.columns):raise ValueError("Select at least one usable feature.")
    return x

def fit_features(parts, elapsed_cycle=True, config=None, fills=None, categories=None):
    """Fit selected scaler exclusively on imputed training; test remains untouched."""
    cfg=config or {**DEFAULT,"time_transform":"cycle" if elapsed_cycle else "omit"}
    fills=fit_imputation(parts["train"],cfg) if fills is None else fills
    scaler={"standard":StandardScaler,"minmax":MinMaxScaler,"robust":RobustScaler,"none":FunctionTransformer}[cfg["scaling"]]()
    categories=fit_categories(parts["train"],cfg,fills) if categories is None else categories
    train=transform_raw(apply_imputation(parts["train"],fills),config=cfg,categories=categories)
    scaler.fit(train)
    def f(p):
        return np.asarray(scaler.transform(transform_raw(apply_imputation(p,fills),config=cfg,categories=categories)),dtype=np.float32)
    return scaler, list(train.columns), {"train":f(parts["train"]),"validation":f(parts["validation"])}

def make_model(name, params, seed, balance, y):
    ratio=float((y==0).sum()/max(1,(y==1).sum())) if balance else 1.
    if name=="lr":
        return LogisticRegression(**params,random_state=seed,class_weight="balanced" if balance else None)
    if name=="rf":
        return RandomForestClassifier(**params,random_state=seed,class_weight="balanced" if balance else None,
                                      n_jobs=2,max_features="sqrt")
    if name=="xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(**params,random_state=seed,scale_pos_weight=ratio,tree_method="hist",n_jobs=2,
                             eval_metric="logloss",verbosity=0)
    if name=="lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**params,random_state=seed,scale_pos_weight=ratio,n_jobs=2,verbosity=-1,
                              subsample=.9,colsample_bytree=.9,deterministic=True,force_col_wise=True)
    raise ValueError("Unknown model")

def train_models(xs, parts, config, log=lambda *_:None):
    """Fit contenders on one common training partition; score validation only."""
    models={}; scores={}; durations={}
    y=parts["train"].Class.to_numpy()
    for name in MODELS:
        start=time.perf_counter();log(f"Training {NAMES[name]} ...")
        model=make_model(name,config["models"][name],config["seed"],config["balance"],y)
        model.fit(xs["train"],y)
        models[name]=model
        scores[name]=np.asarray(model.predict_proba(xs["validation"])[:,1],dtype=float)
        durations[name]=round(time.perf_counter()-start,2)
        log(f"{NAMES[name]} complete · {durations[name]:.1f}s")
    return models,scores,durations

def metric_block(y, score, threshold):
    y=np.asarray(y); score=np.asarray(score)
    pred=(score>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"pr_auc":float(average_precision_score(y,score)),"roc_auc":float(roc_auc_score(y,score)),
            "threshold":float(threshold),"precision":float(precision_score(y,pred,zero_division=0)),
            "recall":float(recall_score(y,pred,zero_division=0)),"f1":float(f1_score(y,pred,zero_division=0)),
            "review_count":int(pred.sum()),"review_rate":float(pred.mean()),"false_positive":int(fp),
            "false_negative":int(fn),"true_positive":int(tp),"true_negative":int(tn),
            "false_positive_rate":float(fp/max(1,fp+tn)),"miss_rate":float(fn/max(1,fn+tp)),
            "n":len(y),"positives":int(y.sum()),"positive_rate":float(y.mean())}

def thin(x,y,max_n=240):
    if len(x)>max_n:
        i=np.unique(np.linspace(0,len(x)-1,max_n,dtype=int));x=x[i];y=y[i]
    return [[float(a),float(b)] for a,b in zip(x,y)]

def curves(y,score):
    p,r,_=precision_recall_curve(y,score)
    # Preserve both ends of each constant-recall segment; rare-fraud curves
    # must not lose their head when millions of negative instances are ranked.
    breaks=np.flatnonzero(np.diff(r)!=0)
    ix=np.unique(np.r_[0,breaks,breaks+1,len(r)-1])
    if len(ix)>1600:
        ix=np.unique(ix[np.linspace(0,len(ix)-1,1600,dtype=int)])
    fpr,tpr,_=roc_curve(y,score)
    return {"pr":[[float(r[i]),float(p[i])] for i in ix],"roc":thin(fpr,tpr,1000)}

def choose_threshold(y,score,mode="f1",min_recall=.75):
    """Choose on validation only; exact PR thresholds, not a coarse arbitrary grid."""
    p,r,t=precision_recall_curve(y,score)
    if not len(t):return .5
    p=p[:-1];r=r[:-1];f=2*p*r/np.maximum(p+r,1e-15)
    if mode=="recall":
        ix=np.where(r>=min_recall)[0]
        idx=ix[np.argmax(p[ix])] if len(ix) else np.argmax(r)
    else:idx=np.argmax(f)
    return float(t[idx])

def validate_config(config, available_features=None):
    c=json.loads(json.dumps({**DEFAULT,**config}))
    if "time_transform" not in config:c["time_transform"]="cycle" if c["elapsed_cycle"] else "omit"
    c["elapsed_cycle"]=c["time_transform"]=="cycle"
    if c["amount_transform"] not in ("log","raw") or c["time_transform"] not in ("cycle","raw","omit") or c["scaling"] not in ("standard","minmax","robust","none"):raise ValueError("Unknown feature transformation.")
    available=available_features or FEATURES
    if not isinstance(c["selected_features"],list) or not set(c["selected_features"])<=set(available):raise ValueError("Invalid feature selection.")
    c["selected_features"]=[f for f in available if f in c["selected_features"]]
    if not any(f!="Time" or c["time_transform"]!="omit" for f in c["selected_features"]):raise ValueError("Select at least one usable feature.")
    if c["missing_default"] not in MISSING_METHODS:raise ValueError("Invalid missing value method.")
    c["missing_constant"]=float(c["missing_constant"])
    if not math.isfinite(c["missing_constant"]):raise ValueError("Constant must be finite.")
    if not isinstance(c["missing_overrides"],dict) or not set(c["missing_overrides"])<=set(available)-{"Time",CATEGORY}:raise ValueError("Invalid missing value column.")
    for col,policy in c["missing_overrides"].items():
        if not isinstance(policy,dict) or policy.get("method") not in MISSING_METHODS:raise ValueError("Invalid missing value method.")
        if policy["method"]=="constant":
            policy["value"]=float(policy.get("value",c["missing_constant"]))
            if not math.isfinite(policy["value"]) or (col=="Amount" and policy["value"]<0):raise ValueError("Invalid constant.")
    if missing_policy(c,"Amount")["method"]=="constant" and missing_policy(c,"Amount").get("value",c["missing_constant"])<0:raise ValueError("Amount fill must be nonnegative.")
    for k in ["seed"]: c[k]=int(c[k])
    if not (0<=c["seed"]<2**32): raise ValueError("Invalid seed")
    for k in ["train_fraction","validation_fraction","min_recall"]:c[k]=float(c[k])
    if not 0<c["min_recall"]<=1: raise ValueError("Recall must be 0–1.")
    if not (.35<=c["train_fraction"]<=.8 and .1<=c["validation_fraction"]<=.4 and c["train_fraction"]+c["validation_fraction"]<=.9):raise ValueError("Invalid chronological split.")
    for name,params in c["models"].items():
        for k,v in params.items():
            if k in ("learning_rate","C"):
                params[k]=float(v)
                if not .0001<=params[k]<=10:raise ValueError(f"Invalid {k}")
            else:
                params[k]=int(v)
                if not 1<=params[k]<= (800 if k in ("max_iter","n_estimators") else 64):raise ValueError(f"Invalid {k}")
    if c["selected_model"] not in ["auto"]+MODELS:raise ValueError("Unknown selected model")
    if c["threshold_mode"] not in ("f1","recall"):raise ValueError("Unknown threshold mode")
    if c["review_threshold"] is not None:
        c["review_threshold"]=float(c["review_threshold"])
        if not 0<=c["review_threshold"]<=1:raise ValueError("Threshold must be 0–1.")
    return c

class Studio:
    """In-memory local workflow with audit trail and explicitly invalidated downstream outputs."""
    def __init__(self):
        self.config=json.loads(json.dumps(DEFAULT));self.status={s:"pending" for s in STAGES}
        self.outputs={};self.logs=[];self.file=None;self.df=None;self.clean=None;self.parts=None
        self.scaler=None;self.features=None;self.xs=None;self.models={};self.val_scores={}
        self.val={};self.final={};self.winner=None;self.thresholds={};self.queue=None;self.queue_raw=None
        self.test_seen=set();self.exploratory=False;self.test_fingerprint=None;self.busy=False;self.error=None
        self.run_id=uuid.uuid4().hex[:10];self.started_at=None;self.current=None;self.durations={}
        self.source=None;self.digest=None;self.train_times={};self.fills={};self.reference=None;self.session_mode="new";self.batch_id=None;self.review_history=[];self.input_features=FEATURES.copy();self.profile="ulb";self.category_levels=[]
    def log(self,msg):
        self.logs.append({"time":time.strftime("%H:%M:%S"),"stage":self.current,"message":str(msg)})
        self.logs=self.logs[-300:]
    def invalidate(self,stage):
        i=STAGES.index(stage)
        for s in STAGES[i:]:
            self.status[s]="stale" if self.status[s]!="pending" else "pending"
            self.outputs.pop(s,None);self.durations.pop(s,None)
        if i<=2:self.parts=None
        if i<=3:self.scaler=None;self.xs=None;self.fills={};self.reference=None;self.category_levels=[]
        if i<=4:self.models={};self.val_scores={};self.val={};self.train_times={}
        if i<=5:self.thresholds={};self.winner=None;self.val={}
        if i<=6:self.final={};self.queue=None;self.queue_raw=None;self.batch_id=None;self.review_history=[]
    def configure(self,new):
        new=validate_config(new,self.input_features)
        groups=[("audit",["drop_exact_duplicates","missing_default","missing_overrides","missing_constant"]),("split",["train_fraction","validation_fraction"]),
                ("features",["time_transform","amount_transform","scaling","selected_features"]),("training",["models","seed","balance"]),
                ("threshold",["threshold_mode","min_recall","review_threshold","selected_model"])]
        for stage,keys in groups:
            if any(new[k]!=self.config[k] for k in keys):
                self.invalidate(stage)
                if self.file:self.run_id=uuid.uuid4().hex[:10];self.session_mode="new"
                break
        self.config=new;self.error=None
    def load(self,path,display,source):
        self.df=read_dataset(Path(path),True,allow_missing=True)
        self.input_features=input_columns(self.df);self.profile=schema_profile(self.df)
        h=hashlib.sha256()
        with open(path,"rb") as f:
            for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
        self.digest=h.hexdigest(); self.file=display;self.source=source if self.profile=="ulb" else PROFILE_NAMES[self.profile]
        self.new_experiment()
        self.outputs["import"]={"rows":len(self.df),"fraud":int(self.df.Class.sum()),"fraud_rate":float(self.df.Class.mean()),
          "features":len(self.input_features),"missing":int(self.df[self.input_features].isna().sum().sum()),"duplicates":int(self.df.duplicated().sum()),
          "preview":records(self.df[["Time","Amount","Class"]+[c for c in self.input_features if c not in ("Time","Amount")][:3]].head(10).round(4)),
          "preview_columns":["Time","Amount","Class"]+[c for c in self.input_features if c not in ("Time","Amount")][:3],
          "missing_columns":{c:int(self.df[c].isna().sum()) for c in self.input_features},
          "sha256":self.digest,"source":self.source,"profile":self.profile,"columns":self.input_features+["Class"],"feature_fields":self.input_features}
        self.log(f"Imported {display} · {len(self.df):,} transactions")
    def defaults(self):
        c=json.loads(json.dumps(DEFAULT));c["selected_features"]=self.input_features.copy()
        if self.profile=="banksim":c["time_transform"]="omit";c["elapsed_cycle"]=False
        return c
    def new_experiment(self):
        if self.df is None:raise ValueError("Import data first.")
        self.invalidate("audit")
        self.status={s:"pending" for s in STAGES};self.status["import"]="done"
        self.config=self.defaults();self.logs=[];self.error=None
        self.run_id=uuid.uuid4().hex[:10];self.exploratory=False;self.session_mode="new"
        self.log("New experiment: downstream stages not run. Saved results remain available.")
    def processed(self,raw):
        return np.asarray(self.scaler.transform(transform_raw(apply_imputation(raw,self.fills),config=self.config,categories=self.category_levels)),dtype=np.float32)
    def run_stage(self,stage):
        if stage=="import":raise ValueError("Use Data Lab to import a dataset.")
        idx=STAGES.index(stage)
        if self.status[STAGES[idx-1]]!="done":raise ValueError("Complete the preceding stage first.")
        if self.status["evaluation"]=="done": self.run_id=uuid.uuid4().hex[:10];self.session_mode="new"
        self.invalidate(stage); self.current=stage; self.status[stage]="running";start=time.perf_counter()
        self.log(f"Started {stage}")
        try:
            if stage=="audit":
                self.clean,out=audit_dataset(self.df,self.config["drop_exact_duplicates"],self.config)
            elif stage=="split":
                self.parts,out=temporal_split(self.clean,self.config["train_fraction"],self.config["validation_fraction"])
                self.test_fingerprint=self.digest
            elif stage=="features":
                self.fills=fit_imputation(self.parts["train"],self.config)
                self.category_levels=fit_categories(self.parts["train"],self.config,self.fills)
                self.scaler,self.features,self.xs=fit_features(self.parts,config=self.config,fills=self.fills,categories=self.category_levels)
                self.reference=self.xs["train"].mean(axis=0,dtype=np.float64)
                preview=self.parts["train"][self.input_features].head(5)
                fitted=transform_raw(apply_imputation(preview,self.fills),config=self.config,categories=self.category_levels)
                sample_cols=[c for c in self.features if c in ("log_amount","Amount","Time","elapsed_sin","elapsed_cos")]
                sample_cols=(sample_cols+[c for c in self.features if c not in sample_cols])[:6]
                raw_sample_cols=[c for c in ["Time","Amount"] if c in self.config["selected_features"]]+[c for c in self.config["selected_features"] if c not in ("Time","Amount")]
                raw_sample_cols=raw_sample_cols[:6]
                out={"features":self.features,"input_count":len(self.input_features),"output_count":len(self.features),
                     "train_rows":len(self.parts["train"]),"validation_rows":len(self.parts["validation"]),
                     "note":"Imputation and scaling fitted only on training data. Held-out test untouched.",
                     "imputation":[{"column":c,"method":missing_policy(self.config,c)["method"],"value":v,
                       "train_missing":int(self.parts["train"][c].isna().sum()),"validation_missing":int(self.parts["validation"][c].isna().sum())} for c,v in self.fills.items()],
                     "sample_columns":sample_cols,"category_levels":self.category_levels,
                     "raw_sample_columns":raw_sample_cols,"raw_preview":records(preview[raw_sample_cols].round(4)),
                     "derived_preview":records(fitted[sample_cols].round(4)),
                     "scaled_preview":records(pd.DataFrame(self.xs["train"][:5],columns=self.features)[sample_cols].round(4))}
            elif stage=="training":
                self.models,self.val_scores,self.train_times=train_models(self.xs,self.parts,self.config,self.log)
                y=self.parts["validation"].Class.to_numpy()
                out={k:{"model":NAMES[k],"pr_auc":float(average_precision_score(y,s)),
                        "roc_auc":float(roc_auc_score(y,s)),"seconds":self.train_times[k]} for k,s in self.val_scores.items()}
            elif stage=="threshold":
                y=self.parts["validation"].Class.to_numpy()
                self.thresholds={k:choose_threshold(y,s,self.config["threshold_mode"],self.config["min_recall"]) for k,s in self.val_scores.items()}
                self.winner=max(self.val_scores,key=lambda k:average_precision_score(y,self.val_scores[k])) if self.config["selected_model"]=="auto" else self.config["selected_model"]
                if self.config["review_threshold"] is not None:self.thresholds[self.winner]=self.config["review_threshold"]
                self.val={k:{**metric_block(y,s,self.thresholds[k]),"curves":curves(y,s),"model":NAMES[k]} for k,s in self.val_scores.items()}
                out={"winner":self.winner,"thresholds":self.thresholds,"selection":"Validation PR-AUC (or explicit selection); threshold from validation only.","validation":self.val}
            elif stage=="evaluation":
                # Test is revealed only after model/threshold already locked on validation.
                self.exploratory=self.digest in self.test_seen
                self.test_seen.add(self.digest)
                yt=self.parts["test"].Class.to_numpy()
                xt=self.processed(self.parts["test"])
                self.final={}
                for k,m in self.models.items():
                    s=np.asarray(m.predict_proba(xt)[:,1])
                    self.final[k]={**metric_block(yt,s,self.thresholds[k]),"curves":curves(yt,s),"model":NAMES[k]}
                out={"champion":self.winner,"test_reused":self.exploratory,"test":self.final}
            else:raise ValueError("Unknown stage.")
            self.outputs[stage]=out;self.status[stage]="done";self.durations[stage]=round(time.perf_counter()-start,3)
            self.log(f"Completed {stage} · {self.durations[stage]:.2f}s")
        except Exception as e:
            self.status[stage]="failed";self.error=str(e);self.log(f"Failed {stage}: {e}");raise
        finally:self.current=None
    def run_all(self):
        if self.status["evaluation"]=="done":
            self.run_id=uuid.uuid4().hex[:10];self.session_mode="new";self.invalidate("audit")
        for s in STAGES[1:]:
            if self.status[s]!="done":self.run_stage(s)
    def validation_metrics(self,model,threshold):
        if not self.val_scores:raise ValueError("Train the models first.")
        if model not in self.val_scores:raise ValueError("Unknown model.")
        return metric_block(self.parts["validation"].Class.to_numpy(),self.val_scores[model],float(threshold))
    def score(self,raw):
        if self.status["evaluation"]!="done":raise ValueError("Complete evaluation first.")
        if set(input_columns(raw))!=set(self.input_features):raise ValueError("Scoring schema does not match locked model.")
        x=self.processed(raw)
        score=self.models[self.winner].predict_proba(x)[:,1]
        threshold=self.thresholds[self.winner]
        queue=pd.DataFrame({"id":[f"TX-{i+1:06d}" for i in range(len(raw))],"row":np.arange(len(raw)),
          "Time":raw.Time.to_numpy(),"Amount":raw.Amount.fillna(self.fills.get("Amount",np.nan)).to_numpy(),"score":score,
          "flagged":score>=threshold,"status":"Pending","notes":"","review_count":0,"reviewed_at":""})
        self.queue_raw=raw.reset_index(drop=True);self.queue=queue.sort_values("score",ascending=False).reset_index(drop=True)
        h=hashlib.sha256(pd.util.hash_pandas_object(self.queue_raw[self.input_features],index=False).values.tobytes())
        self.batch_id=h.hexdigest()[:20];self.review_history=[]
        self.log(f"Scored {len(queue):,} transactions · {int(queue.flagged.sum()):,} flagged")
        return self.queue
    def inspect_case(self,id):
        q=self.queue[self.queue.id==id]
        if q.empty:raise ValueError("Transaction not found.")
        row=q.iloc[0]; raw=self.queue_raw.iloc[[int(row["row"])]]
        x=self.processed(raw)
        # Reference-to-train-mean perturbations; local association, not SHAP or causal attribution.
        base=float(self.models[self.winner].predict_proba(x)[0,1])
        batch=np.repeat(x,len(self.features),axis=0);batch[np.arange(len(self.features)),np.arange(len(self.features))]=self.reference
        delta=base-self.models[self.winner].predict_proba(batch)[:,1]
        order=np.argsort(np.abs(delta))[::-1][:6]
        return {"transaction":q.to_dict("records")[0],"source_fields":records(raw[self.input_features])[0],"threshold":self.thresholds[self.winner],
          "contributions":[{"feature":self.features[i],"delta":float(delta[i])} for i in order],
          "method":"Replace one transformed feature with its training mean; recompute model score. Not causal attribution or SHAP.",
          "history":[event for event in self.review_history if event["id"]==id]}
    def snapshot(self):
        return {"file":self.file,"source":self.source,"config":self.config,"status":self.status,"outputs":self.outputs,
                "logs":self.logs,"durations":self.durations,"busy":self.busy,"current":self.current,"error":self.error,
                "winner":self.winner,"thresholds":self.thresholds,"validation":self.val,"test":self.final,"profile":self.profile,"input_features":self.input_features,
                "test_reused":self.exploratory,"run_id":self.run_id,"session_mode":self.session_mode,"test_seen":bool(self.digest in self.test_seen)}
    def source_code(self,stage):
        funcs={"import":[adapt_source,read_dataset],"audit":[missing_policy,audit_dataset],"split":[temporal_split],"features":[fit_imputation,apply_imputation,fit_categories,transform_raw,fit_features],
               "training":[make_model,train_models],"threshold":[choose_threshold,metric_block],"evaluation":[metric_block,curves]}
        return "\n\n".join(inspect.getsource(f) for f in funcs[stage])
