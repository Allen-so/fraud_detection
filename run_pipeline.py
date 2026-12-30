"""Run the same workflow as the web application, headless and reproducibly."""
import argparse,json
from pathlib import Path
from src.pipeline import Studio,SOURCE,FEATURES
import joblib
def main():
    p=argparse.ArgumentParser();p.add_argument("--dataset",default="data/creditcard.parquet");p.add_argument("--output",default="artifacts")
    a=p.parse_args();s=Studio()
    root=Path(a.output);root.mkdir(exist_ok=True,parents=True)
    ledger=root/"test_history.json"
    try:s.test_seen=set(json.loads(ledger.read_text()))
    except (OSError,ValueError):pass
    s.load(Path(a.dataset),Path(a.dataset).name,SOURCE if Path(a.dataset).name=="creditcard.parquet" else "Local labelled dataset")
    for stage in ("audit","split","features","training","threshold","evaluation"):
        print("RUN",stage,flush=True);s.run_stage(stage);print(s.logs[-1]["message"],flush=True)
    out=root/s.run_id;out.mkdir(exist_ok=True)
    (out/"report.json").write_text(json.dumps(s.snapshot(),indent=2,ensure_ascii=False))
    joblib.dump({"digest":s.digest,"config":s.config,"models":s.models,"scores":s.val_scores,"val":s.val,
     "final":s.final,"winner":s.winner,"thresholds":s.thresholds,"times":s.train_times,"outputs":s.outputs,
     "durations":s.durations,"test_reused":s.exploratory,"run_id":s.run_id},out/"models.joblib",compress=3)
    (root/"latest.json").write_text(json.dumps({"id":s.run_id,"digest":s.digest}))
    ledger.write_text(json.dumps(sorted(s.test_seen)))
    print(json.dumps({"run_id":s.run_id,"champion":s.winner,"validation":{k:{x:v[x] for x in ("pr_auc","roc_auc","f1","precision","recall")} for k,v in s.val.items()},"test":{k:{x:v[x] for x in ("pr_auc","roc_auc","f1","precision","recall","true_positive","false_negative","false_positive","true_negative")} for k,v in s.final.items()}},indent=2),flush=True)
if __name__=="__main__":main()
