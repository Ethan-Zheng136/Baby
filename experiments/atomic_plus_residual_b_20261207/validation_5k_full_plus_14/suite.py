"""Paired B-5k evaluation across the complete LIBERO-Plus catalogue on server 14."""
import collections
import datetime
import fcntl
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
LONG = ROOT.parent / "validation_5k_full_long"
sys.path.insert(0, str(LONG))
from full5 import ARMS, MANIFEST, NATIVE, P, SHA5, check_pair, metrics, read, sha, write

HOST = "discover-01"
GPUS = (6, 7)
SIZES = {"libero_spatial": 2402, "libero_object": 2518, "libero_goal": 2591, "libero_10": 2519}
PROTOCOL = ROOT / "protocol.json"
POOL = P / "atomic_manager_plus_ep02_20261202/pool"
LONG_PIN = "86073640cf529d5f785e69e3d50945e4d773e26ccb3ff8ff2cdb9e65eff44bb8"


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def prior_pairs(full, previous):
    """Read and verify complete Long pairs, including the originally audited 500."""
    from full5 import OLD, prior_paths
    expected = {i: (x,y) for i,x,y,_ in read(OLD/"complete.json")["outcomes_bank_5k_20k"]}
    previous_rows = {r["index"]:r for r in full["reused"]}
    remaining_rows = {r["index"]:r for r in full["remaining"]}
    existing = {}
    for i, row in previous_rows.items():
        paths = prior_paths(row)
        tags = (full["old_panel_protocol"], full["server5_protocol"] if row["subset"]=="previous70" else full["old430_protocol"])
        existing[i] = (row, paths, tags, ("discover-01",5))
    extra = LONG/"episodes"
    for dest_b in sorted(extra.glob("*/b5000.json")):
        i = int(dest_b.parent.name)
        assert i not in previous_rows and i in remaining_rows
        existing[i] = (remaining_rows[i], (dest_b.parent/"bank20k.json",dest_b), (LONG_PIN, LONG_PIN), ("discover-02",6))
    assert len(expected)==len(previous_rows)==500
    retained = []
    for i,(row,paths,tokens,hw) in sorted(existing.items()):
        a,b = map(read,paths)
        check_pair(a,b)
        for rec, pin, tag in zip((a,b),tokens,(full["reference"], SHA5)):
            assert (rec["suite"],rec["variant"],rec["name"],rec["task"],rec["category"]) == ("libero_10",i,row["name"],row["task"],row["category"])
            assert (rec["protocol"],rec["tag"],rec["host"],rec["gpu"])==(pin,tag,*hw)
        if i in expected: assert (a["success"],b["success"])==expected[i]
        retained.append(dict(suite="libero_10",index=i,files=[str(f.relative_to(ROOT.parent)) for f in paths],
            sha256=list(map(sha,paths)),name=row["name"],task=row["task"],category=row["category"]))
    assert not any((previous/"episodes").glob("*/*/*.json"))
    return retained


def prepare():
    from libero.libero import benchmark
    import hashlib
    previous=ROOT.parent/"validation_5k_full_plus"
    prior_plan=read(previous/"protocol.json")
    full=read(LONG/"protocol.json")
    assert sha(LONG/"protocol.json")==LONG_PIN and SHA5==full["ema5"]==prior_plan["ema5"]
    assert sha(MANIFEST)==full["manifest"]==prior_plan["manifest"]
    assert sha(ROOT.parent/"checkpoints/step-005000.npy")==SHA5
    assert sha(NATIVE/"protocol.json")==full["reference_protocol"]
    assert sha(NATIVE/"server.py")==prior_plan["bank_server_sha"]
    assert sha(ROOT.parent/"validation_5k/protocol.json")==full["server5_protocol"]
    assert sha(ROOT.parent/"validation_5k/b_eval.py")==full["model_server_sha"]
    assert sha(ROOT.parent/"validation_20k_500/paired20.py")==full["client_adapter_sha"]
    assert sha(P/"atomic_manager_plus_ep02_20261202/plus_eval.py")==full["rollout_code"]
    assert (P/"pi05_libero_plus_20261110/repo_commit.txt").read_text().strip()==full["plus_commit"]
    retained=prior_pairs(full,previous)
    used={(x["suite"],x["index"]):x for x in retained}
    assert len(used)==len(retained)
    catalog=read(MANIFEST)
    assert catalog["limits"]==prior_plan["limits"]
    rows=[]; queues={}
    for name,size in SIZES.items():
        suite=benchmark.get_benchmark_dict()[name](0)
        mapping=catalog["variants"][name]
        assert len(suite.tasks)==size==len(mapping) and {t.name for t in suite.tasks}==set(mapping)
        assert len({v[0] for v in mapping.values()})==10 and len({v[1] for v in mapping.values()})==7
        ids=[]
        for i,t in enumerate(suite.tasks):
            task,cat=mapping[t.name]
            if (name,i) in used:
                x=used[(name,i)]
                assert (x["name"],x["task"],x["category"])==(t.name,task,cat)
                continue
            ids.append(len(rows))
            rows.append(dict(suite=name,index=i,name=t.name,task=task,category=cat))
        ids.sort(key=lambda j:hashlib.sha256(("B5full-v1/"+name+"/"+str(rows[j]["index"])).encode()).digest())
        queues[name]=ids
    # Start both cards with a paired scene. All four suites get an early end-to-end check.
    chunks=[[queues[s].pop(0)] for s in SIZES]
    from itertools import zip_longest
    interleaved=[j for group in zip_longest(*(queues[s] for s in SIZES)) for j in group if j is not None]
    chunks.extend(interleaved[i:i+32] for i in range(0,len(interleaved),32))
    assert sorted(j for c in chunks for j in c)==list(range(len(rows)))
    assert len(rows)+len(used)==sum(SIZES.values())==10030
    counts=collections.Counter(x["suite"] for x in retained+rows)
    assert counts==SIZES
    fields=("limits","manifest","rollout_code","reference","ema5","reference_protocol","server5_protocol","model_server_sha",
            "bank_server_sha","client_adapter_sha","plus_commit","trials_per_variant","reset_index","settle_steps","replan_steps","seed","noise")
    plan={key:prior_plan[key] for key in fields}
    plan.update(sizes=SIZES,rows=rows,retained=retained,chunks=chunks,host=HOST,gpus=list(GPUS),
        long_protocol=LONG_PIN,previous_protocol=sha(previous/"protocol.json"),
        scope="All four LIBERO-Plus suites. Each retained or new pair has the same host and GPU for both policies.",
        sources={n:sha(ROOT/n) for n in ("suite.py","client.py","run_chunk.sh")})
    if PROTOCOL.exists(): assert read(PROTOCOL)==plan
    else: write(PROTOCOL,plan)
    print("FULL_PLUS",dict(counts),"retained",len(used),"remaining",len(rows),"chunks",len(chunks),flush=True)


def dest(row, arm):
    return ROOT/"episodes"/row["suite"]/str(row["index"])/(arm+".json")


def verify(row, rec, arm, g, token, plan):
    tag = plan["reference"] if arm == ARMS[0] else SHA5
    assert (rec["protocol"],rec["arm"],rec["tag"],rec["host"],rec["gpu"]) == (token,arm,tag,HOST,g)
    assert (rec["suite"],rec["variant"],rec["name"],rec["task"],rec["category"]) == (
        row["suite"],row["index"],row["name"],row["task"],row["category"])
    assert 0 < rec["steps"] <= plan["limits"][row["suite"]]


def read_pair(row, g, token, plan):
    a,b = (read(dest(row,arm)) for arm in ARMS)
    for rec,arm in zip((a,b),ARMS):
        verify(row,rec,arm,g,token,plan)
    check_pair(a,b)
    return a,b


def done(i):
    return ROOT/"done"/(str(i)+".json")


def claim(plan,g):
    with (ROOT/"assign.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for i in range(len(plan["chunks"])):
            if done(i).exists(): continue
            f=ROOT/"claims"/(str(i)+".json")
            if f.exists() and read(f)["gpu"] != g: continue
            if not f.exists(): write(f,dict(gpu=g,time=stamp()))
            return i
    return None


def finalize(plan):
    groups=collections.defaultdict(collections.Counter)
    token=sha(PROTOCOL)
    for i,chunk in enumerate(plan["chunks"]):
        marker=read(done(i))
        for j in chunk:
            row=plan["rows"][j]
            a,b=read_pair(row,marker["gpu"],token,plan)
            for key in ("all",row["suite"],"task/"+row["task"],"category/"+row["category"]):
                groups[key].update(metrics(a,b))
    assert sha(LONG/"protocol.json")==plan["long_protocol"]
    seen={(r["suite"],r["index"]) for r in plan["rows"]}
    assert len(seen)==len(plan["rows"])
    for row in plan["retained"]:
        key=(row["suite"],row["index"]); assert key not in seen
        seen.add(key)
        files=[ROOT.parent/f for f in row["files"]]
        assert list(map(sha,files))==row["sha256"]
        a,b=map(read,files)
        check_pair(a,b)
        for k in ("all",key[0],"task/"+row["task"],"category/"+row["category"]):
            groups[k].update(metrics(a,b))
    assert len(seen)==10030
    assert sum(1 for f in (ROOT/"episodes").glob("*/*/*.json"))==2*len(plan["rows"])
    for name,n in dict(all=10030,**SIZES).items():
        c=groups[name]
        assert c["n"]==n and c["B5"]-c["bank"]==c["rescued"]-c["lost"]
    assert len([k for k in groups if k.startswith("task/")])==40
    assert len([k for k in groups if k.startswith("category/")])==7
    lines=["# B-5k 完整 LIBERO-Plus 配对结果","","| 套件 | 场景 | 原五技能 | B-5k | 救回 | 丢掉 | 净变化（百分点） |","|---|---:|---:|---:|---:|---:|---:|"]
    for k in (*SIZES,"all"):
        c=groups[k]; n=c["n"]
        lines.append(f"| {k} | {n} | {c['bank']}/{n}（{c['bank']/n:.2%}） | {c['B5']}/{n}（{c['B5']/n:.2%}） | {c['rescued']} | {c['lost']} | {100*(c['rescued']-c['lost'])/n:+.2f} |")
    lines.extend(["","总分按 10,030 个变体等权，每种策略每变体一次。早期检查点比较用过的 500 个 Long 变体包含在总表。","逐任务、逐扰动结果与图像哈希差异计数见 complete.json。"])
    (ROOT/"B5_full_Plus_zh.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    write(ROOT/"complete.json",dict(utc=stamp(),protocol=token,retained=len(plan["retained"]),counts=groups))
    print("Final audited results:",dict(groups["all"]),flush=True)


def state(g,phase,**fields):
    write(ROOT/"workers"/(str(g)+".json"),dict(phase=phase,utc=stamp(),host=HOST,gpu=g,**fields))


def on_gpu(g,plan):
    token=sha(PROTOCOL)
    while True:
        if (ROOT/"failure.json").exists(): return
        if all(done(i).exists() for i in range(len(plan["chunks"]))): return
        with (POOL/(HOST+"-"+str(g)+".lock")).open("a") as lock:
            try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                state(g,"waiting_for_existing_slot")
                time.sleep(20)
                continue
            while not (ROOT/"failure.json").exists():
                def query(arg):
                    return subprocess.check_output(["nvidia-smi","-i",str(g),arg,"--format=csv,noheader,nounits"],text=True).strip()
                procs=query("--query-compute-apps=pid")
                if procs or int(query("--query-gpu=memory.used"))>1500:
                    state(g,"waiting_for_idle_gpu",compute_pids=procs.splitlines())
                    time.sleep(45)
                    continue
                if shutil.disk_usage(ROOT).free<2*1024**3:
                    state(g,"waiting_for_disk")
                    time.sleep(60)
                    continue
                i=claim(plan,g)
                if i is None: return
                state(g,"running",chunk=i)
                subprocess.run(["bash","run_chunk.sh",str(g),str(i)],cwd=ROOT,check=True)
                for j in plan["chunks"][i]: read_pair(plan["rows"][j],g,token,plan)
                write(done(i),dict(gpu=g,time=stamp(),pairs=len(plan["chunks"][i])))
                if i<4: print("Paired start check passed",i,stamp(),flush=True)


def worker(g):
    assert socket.gethostname().split(".")[0]==HOST and g in GPUS
    plan=read(PROTOCOL)
    assert all(sha(ROOT/n)==h for n,h in plan["sources"].items())
    assert sha(NATIVE/"server.py")==plan["bank_server_sha"]
    assert sha(ROOT.parent/"validation_5k/b_eval.py")==plan["model_server_sha"]
    assert sha(ROOT.parent/"validation_20k_500/paired20.py")==plan["client_adapter_sha"]
    with (ROOT/("worker-%d.lock"%g)).open("a") as singleton:
        fcntl.flock(singleton,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            on_gpu(g,plan)
            while not (ROOT/"complete.json").exists():
                if (ROOT/"failure.json").exists():
                    state(g,"stopped_on_failure")
                    return
                if all(done(i).exists() for i in range(len(plan["chunks"]))):
                    with (ROOT/"finish.lock").open("a") as lock:
                        fcntl.flock(lock,fcntl.LOCK_EX)
                        if not (ROOT/"complete.json").exists(): finalize(plan)
                    break
                state(g,"waiting_for_remaining_results")
                time.sleep(45)
            state(g,"complete")
        except Exception as exc:
            state(g,"failed",error=repr(exc))
            write(ROOT/"failure.json",dict(gpu=g,utc=stamp(),error=repr(exc)))
            raise


if __name__=="__main__":
    if sys.argv[1]=="prepare": prepare()
    else: worker(int(sys.argv[1]))
