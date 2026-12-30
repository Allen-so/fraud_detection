"""Live localhost QA. Run against the isolated QA server on port 8767, not a user session."""
import json,urllib.request,urllib.error,copy,csv,io,time
BASE="http://127.0.0.1:8767"
count=0
def request(path,method="GET",data=None,headers=None,raw=False,expect=200):
    global count
    if isinstance(data,dict): data=json.dumps(data).encode();headers={"Content-Type":"application/json",**(headers or {})}
    r=urllib.request.Request(BASE+path,data=data,headers=headers or {},method=method)
    try:
        with urllib.request.urlopen(r,timeout=120) as response:
            assert response.status==expect,(path,response.status)
            b=response.read()
    except urllib.error.HTTPError as exc:
        assert exc.code==expect,(path,exc.code,exc.read().decode())
        b=exc.read()
    count+=1
    print("PASS",method,path,flush=True)
    return b if raw else json.loads(b)
def upload(path,filename,data,expect=200):
    boundary="FraudSmokeBoundary"
    body=(f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: text/csv\r\n\r\n".encode()+data+f"\r\n--{boundary}--\r\n".encode())
    return request(path,"POST",body,{"Content-Type":f"multipart/form-data; boundary={boundary}"},expect=expect)
s=request("/api/health");assert s["benchmark_available"] and s["local_only"]
s=request("/api/state")
assert s["file"] is None and s["status"]["import"]=="pending"
request("/api/run/all","POST",expect=400)
upload("/api/import","bad.csv",b"Time,Amount,Class\n1,5,1\n",400)
s=request("/api/benchmark","POST");assert s["outputs"]["import"]["rows"]==284807 and s["outputs"]["import"]["fraud"]==492
assert all(v=="pending" for k,v in s["status"].items() if k!="import")
assert set(s["outputs"])=={"import"}
s=request("/api/restore","POST");assert s["winner"]=="rf" and all(x=="done" for x in s["status"].values())
initial_id=s["run_id"]
assert s["test"]["rf"]["true_positive"]==56 and s["test"]["rf"]["false_negative"]==18 and s["test"]["rf"]["false_positive"]==9
assert s["validation"]["rf"]["pr_auc"]>0.75 and len(s["test"])==4
for st in s["status"]:assert "def " in request("/api/code/"+st)["code"]
request("/api/default-config")
r=request("/api/validation/rf?threshold=0.5");assert r["n"]==s["outputs"]["split"]["validation"]["rows"]
r=request("/api/score-demo","POST");assert r["total"]==s["outputs"]["split"]["test"]["rows"] and r["flagged"]==65
q=request("/api/queue?risk=flagged&status=open&page=1");assert q["matches"]==65 and len(q["rows"])==20
q2=request("/api/queue?risk=flagged&page=2");assert q2["rows"][0]["id"]!=q["rows"][0]["id"]
case_id=q["rows"][0]["id"]
c=request("/api/case/"+case_id);assert len(c["contributions"])==6 and c["transaction"]["flagged"]
assert request("/api/queue")["matches"]==65
batch_id=q["batch_id"]
for decision in ["Escalated","Approved","Pending","Rejected"]:
    r=request("/api/review","POST",{"id":case_id,"decision":decision,"notes":"QA only","batch_id":batch_id,"run_id":initial_id});assert r["ok"]
c=request("/api/case/"+case_id);assert len(c["history"])==4 and c["transaction"]["status"]=="Rejected"
assert [h["decision"] for h in c["history"]]==["Escalated","Approved","Pending","Rejected"]
assert request("/api/queue?status=rejected")["matches"]==1
assert b"Escalated" in request("/api/export/review-history",raw=True)
request("/api/review","POST",{"id":case_id,"decision":"Approved","notes":"wrong batch","batch_id":"wrong","run_id":initial_id},expect=409)
request("/api/score-demo","POST")
assert len(request("/api/case/"+case_id)["history"])==4

q=request("/api/queue?status=reviewed");assert q["matches"]==1
assert b"QA only" in request("/api/export/queue",raw=True)
assert request("/api/export/case/"+case_id)["transaction"]["notes"]=="QA only"
assert request("/api/export/evaluation")["winner"]=="rf"
assert "cells" in request("/api/notebook")
# Invalid scoring file leaves existing scored queue intact.
upload("/api/score","invalid.csv",b"Amount,V1\n100,0\n",400)
assert request("/api/queue")["total"]==s["outputs"]["split"]["test"]["rows"]
# Test valid, unlabeled CSV with exactly the correct schema.
cols=["Time"]+["V"+str(i) for i in range(1,29)]+["Amount"]
valid=(",".join(cols)+"\n"+",".join(["0"]*29+["25"])+"\n").encode()
r=upload("/api/score","valid.csv",valid);assert r["total"]==1
assert request("/api/queue?risk=all")["matches"]==1
# Changing only threshold settings invalidates threshold/evaluation but preserves fitted models.
c=copy.deepcopy(s["config"]);c["review_threshold"]=0.5
r=request("/api/config","POST",{"config":c});assert r["status"]["training"]=="done" and r["status"]["threshold"]=="stale" and r["status"]["evaluation"]=="stale"
request("/api/run/threshold","POST")
for _ in range(60):
    time.sleep(.25)
    r=request("/api/state")
    if not r["busy"]:break
assert r["status"]["threshold"]=="done" and r["status"]["evaluation"]=="stale" and r["thresholds"]["rf"]==.5
request("/api/run/evaluation","POST")
for _ in range(60):
    time.sleep(.25);r=request("/api/state")
    if not r["busy"]:break
assert r["status"]["evaluation"]=="done" and r["test_reused"] and r["run_id"]!=initial_id
h=request("/api/history");assert len(h)>=2 and any(x["id"]==initial_id for x in h)
r=request("/api/restore/"+initial_id,"POST");assert r["run_id"]==initial_id and r["test"]["rf"]["true_positive"]==56
# A new experiment retains saved baseline but clears all current results and queue.
r=request("/api/new-experiment","POST");assert r["session_mode"]=="new" and set(r["outputs"])=={"import"}
assert all(v=="pending" for k,v in r["status"].items() if k!="import")
assert request("/api/queue")["total"]==0
r=request("/api/restore/"+initial_id,"POST");assert r["session_mode"]=="restored" and r["test"]["rf"]["true_positive"]==56
request("/api/score-demo","POST");assert len(request("/api/case/"+case_id)["history"])==4
print("TOTAL live HTTP checks:",count,flush=True)
