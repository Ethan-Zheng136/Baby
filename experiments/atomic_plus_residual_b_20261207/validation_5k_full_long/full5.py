"""Extend the preregistered B 5k panel to the complete Plus-Long catalogue."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess

HERE = Path(__file__).resolve().parent
B = HERE.parent
P = B.parent
OLD = B / "validation_5k_500_conditional"
V5 = B / "validation_5k"
V20 = B / "validation_20k_500"
NATIVE = P / "atomic_skill_lora_20261203/plus_long"
MANIFEST = P / "pi05_plus_experts40_20261125/full_plus/manifest.json"
HOST, GPU = "discover-02", 6
ARMS = ("bank20k", "b5000")
SHA5 = "9b1a94a492f2d2d2d110562e4717da5c5cb7636949315a7d17dd2e5e98024c4f"
OLD_RESULT = "279c48b883e09eecebe4a8f5eb8ca691f51f4b53821a711da458e92f510f191d"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + "." + str(os.getpid()))
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf8")
    os.replace(tmp, path)


def mark(phase, **fields):
    write(HERE/"status.json", dict(phase=phase, host=HOST, gpu=GPU,
          time=datetime.now(timezone.utc).isoformat(), **fields))


def prior_paths(row):
    i = str(row["index"])
    owner = V5 if row["subset"] == "previous70" else OLD
    return V20/"episodes"/i/"bank20k.json", owner/"episodes"/i/"b5000.json"


def check_pair(a, b):
    for k in ("suite", "variant", "name", "task", "category", "initial", "settled", "host", "gpu"):
        assert a[k] == b[k], (a["variant"], k)
    for rec, arm in zip((a, b), ARMS):
        assert rec["arm"] == arm and type(rec["success"]) is bool
        assert [c["step"] for c in rec["calls"]] == list(range(0, rec["steps"], 5))
        assert rec["calls"] and len(rec["images"]) == 2
        for c in rec["calls"]:
            alpha=c["alpha"]
            assert len(alpha)==5 and all(math.isfinite(z) and z>=0 for z in alpha) and sum(alpha)<=1.00002
    for x, y in zip(a["calls"], b["calls"]):
        n=min(len(x["keys"]),len(y["keys"]))
        assert x["step"]==y["step"] and n and x["keys"][:n]==y["keys"][:n]


def prepare():
    reference = read(V20/"protocol.json")
    older = read(OLD/"protocol.json")
    expected = read(OLD/"complete.json")
    assert sha(OLD/"complete.json") == OLD_RESULT
    assert sha(V20/"protocol.json")==older["panel20"] and sha(V5/"protocol.json")==older["prior5"]
    assert sha(V5/"b_eval.py")==older["old5_server"] and sha(V20/"paired20.py")==older["request_adapter"]
    assert sha(B/"checkpoints/step-005000.npy")==read(V5/"checkpoint.json")["sha256"]==SHA5==older["ema5"]
    assert sha(MANIFEST)==reference["manifest"] and sha(B/"protocol.json")==reference["B_protocol"]
    assert sha(NATIVE/"protocol.json")==reference["reference_protocol"]
    suite=reference["suite"]
    native=read(NATIVE/"protocol.json")
    assert suite=="libero_10" and native["variants"]==2519 and reference["cap"]==native["cap"]==700
    mapped=read(MANIFEST)["variants"][suite]
    rows=reference["rows"]
    assert older["panel_rows"]==rows and len({r["index"] for r in rows})==len(rows)==500
    used={r["index"]:r for r in rows}
    other=[]
    seen=set()
    for i in range(2519):
        meta=read(P/"pi05_libero_plus_20261110/baseline"/suite/f"{i:05}.json")
        assert meta["suite"]==suite and meta["task_id"]==i
        name=meta["name"]
        assert name not in seen
        seen.add(name)
        task,category=mapped[name]
        assert category==meta["category"]
        if i in used:
            assert all(used[i][k]==v for k,v in (("task",task),("category",category),("name",name)))
        else:
            other.append(dict(index=i,task=task,category=category,name=name,subset="new2019"))
    assert len(other)==2019 and seen==set(mapped)
    other.sort(key=lambda r: hashlib.sha256(("b5-full-long-v1/"+str(r["index"])).encode()).digest())
    sentinel=used[144]
    files=("full5.py","run_chunk.sh","client.py")
    info=dict(suite=suite,rollout_code=reference["rollout_code"],manifest=reference["manifest"],
              cap=700,reused=rows,remaining=other,sentinel=sentinel,reference=older["reference"],ema5=SHA5,
              reference_protocol=older.get("reference_protocol",reference["reference_protocol"]),server5_protocol=older["prior5"],
              old_panel_protocol=older["panel20"],old430_protocol=sha(OLD/"protocol.json"),
              old_results=OLD_RESULT,model_server_sha=older["old5_server"],client_adapter_sha=older["request_adapter"],
              plus_commit=native["plus_commit"],replan=5,settle=30,reset_index=0,one_trial_per_variant=True,
              host=HOST,gpu=GPU,driver=subprocess.check_output(["nvidia-smi","-i","6","--query-gpu=driver_version","--format=csv,noheader"],text=True).strip(),
              sources={n:sha(HERE/n) for n in files})
    pf=HERE/"protocol.json"
    if pf.exists():
        assert read(pf)==info
    else:
        write(pf,info)
    assert len(expected["outcomes_bank_5k_20k"])==500
    return info


def metrics(a,b):
    x,y=a["success"],b["success"]
    return dict(n=1,bank=int(x),B5=int(y),rescued=int(y and not x),lost=int(x and not y),image_mismatch=int(a["images"]!=b["images"]))


def collect(plan, final):
    token=sha(HERE/"protocol.json")
    groups=defaultdict(Counter)
    slots=Counter()
    outcomes=[]
    history={i:(ref,five) for i,ref,five,_ in read(OLD/"complete.json")["outcomes_bank_5k_20k"]}
    def include(row,a,b,split,pins,hw):
        check_pair(a,b)
        for obj,arm,pin,tag in zip((a,b),ARMS,pins,(plan["reference"],SHA5)):
            assert (obj["protocol"],obj["tag"],obj["host"],obj["gpu"])==(pin,tag,*hw)
            assert (obj["variant"],obj["name"],obj["task"],obj["category"],obj["suite"])==(row["index"],row["name"],row["task"],row["category"],plan["suite"])
        for k in ("all",split,"task/"+row["task"],"category/"+row["category"]):
            groups[k].update(metrics(a,b))
        for c in b["calls"]:
            slots[str([i+1 for i,w in enumerate(c["alpha"]) if w>0])]+=1
        outcomes.append([row["index"],a["success"],b["success"],split])
    for row in plan["reused"]:
        a,b=map(read,prior_paths(row))
        assert history[row["index"]]==(a["success"],b["success"])
        pin=plan["server5_protocol"] if row["subset"]=="previous70" else plan["old430_protocol"]
        include(row,a,b,"old500",[plan["old_panel_protocol"],pin],("discover-01",5))
    old=groups["old500"]
    assert [old[k] for k in ("n","bank","B5","rescued","lost")]==[500,407,415,30,22]
    if not final:
        write(HERE/"reused_500_audit.json",old)
        return
    for row in plan["remaining"]:
        d=HERE/"episodes"/str(row["index"])
        include(row,read(d/"bank20k.json"),read(d/"b5000.json"),"new2019",[token,token],(HOST,GPU))
    assert len(outcomes)==len({r[0] for r in outcomes})==2519 and groups["new2019"]["n"]==2019
    assert sum(1 for f in (HERE/"episodes").glob("*/*.json"))==4038
    assert groups["all"]["B5"]-groups["all"]["bank"]==groups["all"]["rescued"]-groups["all"]["lost"]
    assert len([k for k in groups if k.startswith("task/")])==10 and len([k for k in groups if k.startswith("category/")])==7
    write(HERE/"audit_2519.json",dict(counts=groups,route_patterns=slots,scenes=outcomes,host_check=read(HERE/"cross_host.json")))
    lines=["# B 5k 的完整 Plus-Long 配对评测","",
           "| 分组 | 变体数 | 原五技能 | B 5k | 救回 | 丢掉 |","|---|---:|---:|---:|---:|---:|"]
    for k in ["all","old500","new2019"]+sorted(k for k in groups if "/" in k):
        c=groups[k]
        names={"all":"全量","old500":"14/5 历史 500","new2019":"15/6 新增 2,019"}
        lines.append(f"| {names.get(k,k)} | {c['n']} | {c['bank']} ({c['bank']/c['n']:.2%}) | {c['B5']} ({c['B5']/c['n']:.2%}) | {c['rescued']} | {c['lost']} |")
    lines.extend(["","每个变体一次，两种策略在同机同卡分别执行；全量按变体数加权。旧 500 场已用于检查点比较。跨主机复核场景不计入分母。",""])
    (HERE/"B_5000_Plus_Long_2519_zh.md").write_text("\n".join(lines),encoding="utf8")


def crosscheck(plan):
    row=plan["sentinel"];d=HERE/"cross_host"/str(row["index"])
    originals=list(map(read,prior_paths(row)))
    fresh=[read(d/(arm+".json")) for arm in ARMS]
    check_pair(*fresh)
    diag={}
    for arm,old,new in zip(ARMS,originals,fresh):
        assert old["initial"]==new["initial"] and old["tag"]==new["tag"]
        assert old["calls"][0]["keys"][0]==new["calls"][0]["keys"][0]
        diag[arm]={k:old[k]==new[k] for k in ("initial","settled","images","first_action","success")}
        diag[arm].update(old_success=old["success"],new_success=new["success"])
    write(HERE/"cross_host.json",dict(index=row["index"],driver15=plan["driver"],compared=diag,official=False))


def run():
    assert socket.gethostname().split(".")[0]==HOST
    lock=B.parent/"atomic_manager_plus_ep02_20261202/pool"/f"{HOST}-{GPU}.lock"
    with lock.open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        nvidia=lambda opt:subprocess.check_output(["nvidia-smi","-i",str(GPU),opt,"--format=csv,noheader,nounits"],text=True).strip()
        assert not nvidia("--query-compute-apps=pid") and int(nvidia("--query-gpu=memory.used"))<=1500
        mark("preparing")
        plan=prepare()
        collect(plan,False)
        rows=plan["remaining"]
        edges=[0,1,*range(100,len(rows),100),len(rows)]
        for start,stop in zip(edges,edges[1:]):
            def missing(r):
                return any(not (HERE/"episodes"/str(r["index"])/(a+".json")).is_file() for a in ARMS)
            if any(map(missing,rows[start:stop])) or (start==0 and not (HERE/"cross_host.json").exists()):
                mark("running",start=start,stop=stop,reused_pairs=500)
                subprocess.run(["bash","run_chunk.sh","6"],cwd=HERE,check=True,env=dict(os.environ,PANEL_START=str(start),PANEL_STOP=str(stop)))
                if start==0:crosscheck(plan)
        collect(plan,True)
        mark("complete",paired=2519,reused_pairs=500,new_pairs=2019)


if __name__=="__main__":
    with (HERE/"worker.lock").open("a") as singleton:
        fcntl.flock(singleton,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:run()
        except Exception as exc:
            mark("failed",error=repr(exc))
            raise
