"""Fetch the documented public research fixtures; validate the exact evaluated files.
No credentials, models, or transaction datasets are included in source control.
"""
import argparse, hashlib, shutil, tempfile, urllib.request, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DATASETS={
 "ulb":("https://data.openml.org/datasets/0000/1597/dataset_1597.pq",
        ROOT/"data/creditcard.parquet","b7efcb35a428bbe22347a05d2437d9177bab07ce61e51214a17bec584ad9496d",None),
 "banksim":("https://huggingface.co/datasets/LordNR/AMLGraphX-Banksim/resolve/9070a957261ffbcfafa8edce9ec476940fda5041/Banksim.zip",
        ROOT/"data/cross-dataset/banksim.csv","e37006f76d993bfaec3a02d717b4f0bdc1ebfa5d36449e91fb7c07e225278377","bs140513_032310.csv"),
 "sparkov":("https://huggingface.co/SquareBracket/fraud_detection/resolve/main/fraudTest.csv",
        ROOT/"data/cross-dataset/sparkov.csv","12d553ab19440c752d2531ee1af44bb64f12cc3d3839f1649f19e81c230545f0",None)
}
def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()
def fetch(key):
    url,out,expected,member=DATASETS[key]
    if out.exists():
        if digest(out)==expected:print(key,"already verified",out.relative_to(ROOT));return
        raise RuntimeError(f"{out.name} exists but hash differs. Preserve or move it before downloading.")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix=".research-") as td:
        raw=Path(td)/"download"
        with urllib.request.urlopen(url,timeout=120) as r,raw.open("wb") as f:shutil.copyfileobj(r,f)
        candidate=raw
        if member:
            candidate=Path(td)/"data.csv"
            with zipfile.ZipFile(raw) as z,z.open(member) as r,candidate.open("wb") as f:shutil.copyfileobj(r,f)
        if digest(candidate)!=expected:raise RuntimeError(f"Source hash changed for {key}; investigate before training.")
        candidate.replace(out)
    print(key,"download and SHA-256 verified",out.relative_to(ROOT))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("datasets",nargs="*",choices=[*DATASETS,"all"],default=None)
    args=p.parse_args();keys=args.datasets or ["ulb"]
    for key in (list(DATASETS) if "all" in keys else keys):fetch(key)
