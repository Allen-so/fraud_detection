"""Local-only FastAPI interface for the verified Python pipeline."""
from __future__ import annotations
from pathlib import Path
import json, threading, uuid, os
from datetime import datetime, timezone
from typing import Literal
import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException, UploadFile, File, Query, Request
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel
from src.pipeline import Studio, STAGES, DEFAULT, MODELS, FEATURES, SOURCE, read_dataset, validate_config, schema_profile, PROFILE_NAMES
ROOT=Path(__file__).resolve().parent
ART=Path(os.environ.get("FRAUD_STUDIO_ARTIFACTS",str(ROOT/"artifacts")))
UPLOAD=Path(os.environ.get("FRAUD_STUDIO_UPLOADS",str(ROOT/"uploads"))); UPLOAD.mkdir(parents=True,exist_ok=True)
ART.mkdir(exist_ok=True)
BENCH=ROOT/"data"/"creditcard.parquet"
DATASETS={
 "ulb":{"path":BENCH,"label":"ULB / Worldline · 2013","description":"Anonymized real credit-card transactions","source":SOURCE},
 "banksim":{"path":ROOT/"data"/"cross-dataset"/"banksim.csv","label":"BankSim","description":"Simulated bank payments · categories and day-index time","source":"BankSim · López-Rojas / Axelsson"},
 "sparkov":{"path":ROOT/"data"/"cross-dataset"/"sparkov.csv","label":"Sparkov","description":"Simulated cards · timestamp, category and geographic distance","source":"Sparkov · Harris / Shenoy"}
}
LEDGER=ART/"test_history.json"
def load_seen():
    try:return set(json.loads(LEDGER.read_text()))
    except (OSError,ValueError):return set()
studio=Studio();studio.test_seen=load_seen()
lock=threading.RLock()
api=FastAPI(title="Fraud Studio",version="2.2",description="Local research and analyst review. Not a production decision system.")
api.add_middleware(TrustedHostMiddleware,allowed_hosts=["127.0.0.1","localhost"])
@api.middleware("http")
async def local_mutations(request:Request,call_next):
    if request.method not in ("GET","HEAD","OPTIONS"):
        origin=request.headers.get("origin")
        expected=f"{request.url.scheme}://{request.headers.get('host','')}"
        if origin and origin!=expected:
            return JSONResponse({"detail":"Cross-origin local mutation blocked."},status_code=403)
    return await call_next(request)
def bad(e):return HTTPException(400,detail=str(e))
def idle():
    if studio.busy:raise HTTPException(409,detail="A workflow job is running. Wait until it finishes.")
def save_result():
    out=ART/studio.run_id;out.mkdir(exist_ok=True)
    snapshot=studio.snapshot();snapshot["busy"]=False;snapshot["current"]=None
    (out/"report.json").write_text(json.dumps(snapshot,indent=2,ensure_ascii=False))
    joblib.dump({"digest":studio.digest,"config":studio.config,"models":studio.models,"scores":studio.val_scores,
      "val":studio.val,"final":studio.final,"winner":studio.winner,"thresholds":studio.thresholds,
      "times":studio.train_times,"outputs":studio.outputs,"durations":studio.durations,
      "test_reused":studio.exploratory,"run_id":studio.run_id},out/"models.joblib",compress=3)
    pointer={"id":studio.run_id,"digest":studio.digest}
    (ART/"latest.json").write_text(json.dumps(pointer))
    if studio.source==SOURCE and not studio.exploratory and not (ART/"benchmark_reference.json").exists():
        (ART/"benchmark_reference.json").write_text(json.dumps(pointer))
    LEDGER.write_text(json.dumps(sorted(studio.test_seen)))
    studio.log("Saved reproducible model bundle and report")
def run_job(stage):
    try:
        studio.error=None
        if stage=="all":studio.run_all()
        else:studio.run_stage(stage)
        if studio.status["evaluation"]=="done":save_result()
    except Exception as e:
        studio.error=str(e);studio.log("Job stopped: "+str(e))
    finally:
        with lock:studio.busy=False
class ConfigRequest(BaseModel): config:dict
class ReviewRequest(BaseModel):
    id:str
    decision:Literal["Pending","Approved","Rejected","Escalated"]
    notes:str=""
    batch_id:str
    run_id:str
@api.get("/api/state")
def get_state():return studio.snapshot()
@api.get("/api/default-config")
def default_config(): return studio.defaults()
@api.get("/api/datasets")
def datasets():
    return [{"key":k,"label":d["label"],"description":d["description"],"available":d["path"].exists()} for k,d in DATASETS.items()]
@api.get("/api/health")
def health():return {"status":"ok","benchmark_available":BENCH.exists(),"local_only":True}
@api.get("/api/code/{stage}")
def code(stage:str):
    if stage not in STAGES:raise HTTPException(404)
    return {"stage":stage,"code":studio.source_code(stage)}
@api.post("/api/config")
def configure(req:ConfigRequest):
    with lock:
        idle()
        try:studio.configure(req.config);return studio.snapshot()
        except Exception as e:raise bad(e)
@api.post("/api/new-experiment")
def new_experiment():
    with lock:
        idle()
        try:studio.new_experiment();return studio.snapshot()
        except Exception as e:raise bad(e)
@api.post("/api/benchmark")
@api.post("/api/benchmark/{key}")
def load_benchmark(key:str="ulb"):
    with lock:
        idle()
        d=DATASETS.get(key)
        if not d or not d["path"].exists():raise HTTPException(404,detail="Research data has not been downloaded yet.")
        try:studio.load(d["path"],d["path"].name,d["source"]);return studio.snapshot()
        except Exception as e:raise bad(e)
def receive(file:UploadFile):
    name=Path(file.filename or "transactions.csv").name
    ext=Path(name).suffix.lower()
    if ext not in (".csv",".parquet",".pq"):raise HTTPException(400,detail="Use CSV or Parquet.")
    p=UPLOAD/(uuid.uuid4().hex+ext);size=0
    try:
        with p.open("wb") as f:
            while chunk:=file.file.read(1024*1024):
                size+=len(chunk)
                if size>350*1024*1024:raise ValueError("File exceeds 350 MB local limit.")
                f.write(chunk)
        return p,name
    except Exception as e:
        p.unlink(missing_ok=True);raise bad(e)
@api.post("/api/import")
def import_dataset(file:UploadFile=File(...)):
    with lock:
        idle();p,name=receive(file)
        try:studio.load(p,name,"Local labelled dataset");return studio.snapshot()
        except Exception as e:raise bad(e)
        finally:p.unlink(missing_ok=True)
@api.get("/api/history")
def history():
    results=[]
    if studio.digest is None:return results
    for report in ART.glob("*/report.json"):
        try:
            r=json.loads(report.read_text())
            if r["outputs"]["import"]["sha256"] != studio.digest:continue
            if not r.get("winner") or not r.get("test"):continue
            w=r["winner"]
            results.append({"id":r["run_id"],"winner":w,"time":report.stat().st_mtime,
              "validation":{k:{f:x[f] for f in ("pr_auc","f1","recall","precision")} for k,x in r["validation"].items()},
              "test_reused":bool(r.get("test_reused",False)),"config":r["config"]})
        except (OSError,ValueError,KeyError,TypeError):continue
    return sorted(results,key=lambda x:x["time"],reverse=True)
@api.post("/api/restore")
@api.post("/api/restore/{requested_id}")
def restore(requested_id:str|None=None):
    with lock:
        idle()
        if studio.df is None:raise HTTPException(400,detail="Load the matching dataset first.")
        try:
            ref=(ART/"benchmark_reference.json") if studio.source==SOURCE and (ART/"benchmark_reference.json").exists() else (ART/"latest.json")
            if requested_id is None:
                if studio.source==SOURCE and ref.exists():
                    latest=json.loads(ref.read_text())
                    if latest["digest"]!=studio.digest:raise ValueError("Saved benchmark belongs to a different dataset.")
                    ident=latest["id"]
                else:
                    candidates=history()
                    if not candidates:raise ValueError("No saved experiment for this exact dataset.")
                    ident=candidates[0]["id"]
            else: ident=requested_id
            if not (isinstance(ident,str) and len(ident)==10 and all(c in "0123456789abcdef" for c in ident)):raise ValueError("Invalid local run ID.")
            b=joblib.load(ART/ident/"models.joblib") # only application-produced, local model artifact
            if b["digest"]!=studio.digest:raise ValueError("Artifact dataset hash mismatch.")
            studio.configure(b["config"])
            for s in ("audit","split","features"):studio.run_stage(s)
            studio.models=b["models"];studio.val_scores=b["scores"];studio.val=b["val"];studio.final=b["final"]
            studio.winner=b["winner"];studio.thresholds=b["thresholds"];studio.train_times=b["times"]
            # Preserve historical locked metrics, rebuild current preprocessing summaries.
            rebuilt={k:studio.outputs[k] for k in ("import","audit","split","features")}
            studio.outputs={**b["outputs"],**rebuilt};studio.durations=b["durations"];studio.status={s:"done" for s in STAGES}
            try:studio.logs=json.loads((ART/ident/"report.json").read_text())["logs"]
            except (OSError,ValueError,KeyError):pass
            studio.exploratory=b["test_reused"];studio.run_id=b["run_id"];studio.error=None;studio.session_mode="restored"
            studio.log("Restored local validated run (same dataset hash).")
            return studio.snapshot()
        except Exception as e:raise bad(e)
@api.post("/api/run/{stage}")
def run(stage:str):
    if stage not in STAGES[1:]+["all"]:raise HTTPException(400,detail="Invalid stage.")
    with lock:
        idle()
        if studio.df is None:raise HTTPException(400,detail="Import labelled data first.")
        studio.busy=True
        studio.error=None
        threading.Thread(target=run_job,args=(stage,),daemon=True).start()
        return {"started":True,"stage":stage}
@api.get("/api/validation/{model}")
def metric(model:str,threshold:float=Query(ge=0,le=1)):
    try:return studio.validation_metrics(model,threshold)
    except Exception as e:raise bad(e)
@api.post("/api/score-demo")
def score_demo():
    with lock:
        idle()
        if studio.status["evaluation"]!="done":raise HTTPException(400,detail="Complete evaluation first.")
        try:
            raw=studio.parts["test"][studio.input_features].copy()
            studio.score(raw);restore_batch_reviews();return queue_summary()
        except Exception as e:raise bad(e)
@api.post("/api/score")
def score_file(file:UploadFile=File(...)):
    with lock:
        idle()
        if studio.status["evaluation"]!="done":raise HTTPException(400,detail="Complete evaluation first.")
        p,name=receive(file)
        try:
            raw=read_dataset(p,False,allow_missing=True)
            if schema_profile(raw)!=studio.profile:raise ValueError("Transaction source schema does not match the locked model.")
            studio.score(raw[studio.input_features]);restore_batch_reviews();return queue_summary()
        except Exception as e:raise bad(e)
        finally:p.unlink(missing_ok=True)
def review_path():
    return ART/studio.run_id/"reviews"/(studio.batch_id+".json")
def apply_review_event(event):
    mask=studio.queue.id==event["id"]
    if mask.any():
        studio.queue.loc[mask,["status","notes","reviewed_at"]]=[event["decision"],event["notes"],event["time"]]
        studio.queue.loc[mask,"review_count"]+=1
def restore_batch_reviews():
    # Same locked model run and same ordered batch only. Never reuse decisions across datasets.
    path=review_path()
    if path.exists():
        events=json.loads(path.read_text())
        for event in events:apply_review_event(event)
        studio.review_history=events
def queue_summary():
    q=studio.queue
    if q is None:return {"total":0,"flagged":0,"reviewed":0,"pending":0,"approved":0,"rejected":0,"escalated":0,"batch_id":None}
    return {"total":len(q),"flagged":int(q.flagged.sum()),"reviewed":int(q.status.isin(["Approved","Rejected"]).sum()),
      "pending":int((q.flagged & (q.status=="Pending")).sum()),"approved":int((q.status=="Approved").sum()),
      "rejected":int((q.status=="Rejected").sum()),"escalated":int((q.status=="Escalated").sum()),
      "batch_id":studio.batch_id,"run_id":studio.run_id}
@api.get("/api/queue")
def queue(risk:str="flagged",status:str="all",search:str="",page:int=Query(1,ge=1),limit:int=Query(20,ge=1,le=100)):
    if studio.queue is None:return {**queue_summary(),"matches":0,"rows":[]}
    q=studio.queue
    if risk=="flagged":q=q[q.flagged]
    elif risk=="other":q=q[~q.flagged]
    if status.lower() in ("pending","open"):q=q[q.status=="Pending"]
    elif status.lower()=="reviewed":q=q[q.status.isin(["Approved","Rejected"])]
    elif status.lower() in ("approved","rejected","escalated"):q=q[q.status==status.capitalize()]
    if search:q=q[q.id.str.contains(search,case=False,regex=False)]
    page_rows=q.iloc[(page-1)*limit:page*limit].drop(columns=["row","notes"])
    return {**queue_summary(),"matches":len(q),"rows":page_rows.to_dict("records")}
@api.get("/api/case/{id}")
def case(id:str):
    if studio.queue is None:raise HTTPException(400,detail="Score transactions first.")
    try:return studio.inspect_case(id)
    except Exception as e:raise bad(e)
@api.post("/api/review")
def review(req:ReviewRequest):
    with lock:
        idle()
        if studio.queue is None or not (studio.queue.id==req.id).any():raise HTTPException(404,detail="Unknown case.")
        if req.batch_id!=studio.batch_id or req.run_id!=studio.run_id:raise HTTPException(409,detail="This batch or model has changed. Reload the current case.")
        if len(req.notes)>2000:raise HTTPException(400,detail="Notes max 2,000 characters.")
        prev=studio.queue.loc[studio.queue.id==req.id,"status"].iloc[0]
        event={"id":req.id,"previous":prev,"decision":req.decision,"notes":req.notes,
               "time":datetime.now(timezone.utc).isoformat(timespec="seconds"),"sequence":len(studio.review_history)+1,
               "model_run":studio.run_id,"batch_id":studio.batch_id,"reviewer":"Local analyst (simulation)"}
        path=review_path();path.parent.mkdir(parents=True,exist_ok=True)
        history=[*studio.review_history,event]
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(history,ensure_ascii=False,indent=2));tmp.replace(path)
        studio.review_history=history;apply_review_event(event)
        return {"ok":True,"event":event}
def safe_text(value):
    return "'"+value if str(value).startswith(("=","+","-","@","\t","\r")) else value
@api.get("/api/export/queue")
def export_queue():
    if studio.queue is None:raise HTTPException(400,detail="No scored batch.")
    data=studio.queue.drop(columns="row").copy()
    data["notes"]=data["notes"].map(safe_text)
    return StreamingResponse(iter([data.to_csv(index=False)]),media_type="text/csv",headers={"Content-Disposition":"attachment; filename=fraud-review-queue.csv"})
@api.get("/api/export/review-history")
def export_review_history():
    if studio.queue is None:raise HTTPException(400,detail="No scored batch.")
    cols=["id","previous","decision","notes","time","sequence","model_run","batch_id","reviewer"]
    data=pd.DataFrame(studio.review_history,columns=cols)
    data["notes"]=data["notes"].map(safe_text)
    return StreamingResponse(iter([data.to_csv(index=False)]),media_type="text/csv",headers={"Content-Disposition":"attachment; filename=fraud-review-history.csv"})
@api.get("/api/export/evaluation")
def export_evaluation():
    if not studio.final:raise HTTPException(400,detail="No locked evaluation.")
    report=ART/studio.run_id/"report.json"
    if not report.exists():raise HTTPException(404,detail="Result artifact not found.")
    return FileResponse(report,filename="fraud-evaluation.json")
@api.get("/api/export/case/{id}")
def export_case(id:str):
    return JSONResponse(case(id),headers={"Content-Disposition":f"attachment; filename={id}.json"})
@api.get("/api/notebook")
def notebook():
    return FileResponse(ROOT/"Fraud Studio Research.ipynb",filename="Fraud Studio Research.ipynb")
api.mount("/",StaticFiles(directory=ROOT/"web",html=True),name="web")
