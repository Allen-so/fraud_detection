"""Live QA against isolated localhost server, using full downloaded research files."""
import json,urllib.request,urllib.error,time
BASE="http://127.0.0.1:8767"
n=0
def req(path,method="GET",data=None,expected=200):
    global n
    if data is not None:data=json.dumps(data).encode()
    r=urllib.request.Request(BASE+path,data=data,method=method,headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(r,timeout=90) as res:
            assert res.status==expected,(path,res.status);raw=res.read()
    except urllib.error.HTTPError as e:
        assert e.code==expected,(path,e.code,e.read());raw=e.read()
    n+=1
    return json.loads(raw)
sets=req("/api/datasets");assert {x["key"] for x in sets if x["available"]}=={"ulb","banksim","sparkov"}
for key,run,rows,fraud,test,flags,winner,tp,fp in [
 ("banksim","0118383f49",594643,7200,122278,1000,"lgbm",862,138),
 ("sparkov","246e5a7a66",555719,2145,111144,272,"xgb",128,144)
]:
    s=req("/api/benchmark/"+key,"POST")
    assert (s["outputs"]["import"]["rows"],s["outputs"]["import"]["fraud"])==(rows,fraud)
    assert all(v=="pending" for k,v in s["status"].items() if k!="import")
    assert s["profile"]==key and set(s["outputs"])=={"import"}
    hist=req("/api/history");assert any(h["id"]==run for h in hist)
    req("/api/restore/97d98b1766","POST",expected=400)
    s=req("/api/restore","POST");assert s["run_id"]==run and s["winner"]==winner
    assert s["test"][winner]["true_positive"]==tp and s["test"][winner]["false_positive"]==fp
    assert any(c.startswith("Category=") for c in s["outputs"]["features"]["features"])
    q=req("/api/score-demo","POST");assert (q["total"],q["flagged"])==(test,flags)
    q=req("/api/queue");assert q["matches"]==flags
    id=q["rows"][0]["id"];c=req("/api/case/"+id);assert c["source_fields"]["Category"] and len(c["contributions"])>0
    for decision in ["Escalated","Approved","Pending"]:
        req("/api/review","POST",{"id":id,"notes":"Isolated QA only","decision":decision,"batch_id":q["batch_id"],"run_id":q["run_id"]})
    c=req("/api/case/"+id);assert len(c["history"])==3
    q=req("/api/score-demo","POST");assert q["flagged"]==flags and len(req("/api/case/"+id)["history"])==3
    print("PASS",key,rows,"rows",test,"scored",flags,"flags; history restored",flush=True)
s=req("/api/benchmark","POST");s=req("/api/restore","POST");assert s["run_id"]=="97d98b1766" and s["test"]["rf"]["true_positive"]==56
print("PASS ULB preserved;",n,"cross-dataset API checks",flush=True)
