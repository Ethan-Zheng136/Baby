"""Pin the diagnostic panel before reading either policy's success outcomes."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parent
B = ROOT.parent
BASE = B.parent / "atomic_skill_lora_20261203/plus_long"
MANIFEST = B.parent / "pi05_plus_experts40_20261125/full_plus/manifest.json"
SEED = "atomic-b-step20000-long-500-v1"


def read(f):
    return json.loads(f.read_bytes())


def write(f, obj):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f".{f.name}.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False))
    tmp.replace(f)


def sha(f):
    h = hashlib.sha256()
    with f.open("rb") as src:
        for chunk in iter(lambda: src.read(2 ** 20), b""):
            h.update(chunk)
    return h.hexdigest()


def establish():
    source = read(BASE / "protocol.json")
    assert source["manifest"] == sha(MANIFEST) and source["variants"] == 2519
    groups = defaultdict(list)
    by_name = read(MANIFEST)["variants"]["libero_10"]
    for index in range(2519):
        meta = read(BASE / "episodes" / str(index) / "final.json")
        task, perturbation = by_name[meta["name"]]
        assert (index, task, perturbation) == (meta["variant"], meta["task"], meta["category"])
        groups[task, perturbation].append((index, meta["name"]))
    assert len(groups) == 70 and len({t for t,c in groups}) == 10 and len({c for t,c in groups}) == 7
    old_path = B / "validation_5k" / "protocol.json"
    old = {r["index"]:r for r in read(old_path)["rows"]}
    assert len(old) == 70
    def order(text):
        return hashlib.sha256((SEED+"/"+text).encode()).digest()
    rows = []
    categories = sorted({c for t,c in groups})
    for task_index in range(10):
        task = f"libero_10/{task_index}"
        chosen, available = {}, {}
        for category in categories:
            members=groups[task,category]
            chosen[category]=[(i,n) for i,n in members if i in old]
            assert len(chosen[category]) == 1
            oi,on=chosen[category][0]
            assert (old[oi]["name"],old[oi]["task"],old[oi]["category"])==(on,task,category)
            available[category]=sorted(((i,n) for i,n in members if i not in old),key=lambda x:order(x[1]))
        offset=task_index % len(categories)
        priorities=categories[offset:]+categories[:offset]
        while sum(map(len,chosen.values()))<50:
            candidates=[c for c in priorities if available[c]]
            assert candidates
            category=min(candidates,key=lambda c:len(chosen[c]))
            chosen[category].append(available[category].pop(0))
        for category,members in chosen.items():
            rows.extend(dict(index=i,name=n,task=task,category=category,subset="previous70" if i in old else "additional430") for i,n in members)
    rows.sort(key=lambda r:order("sequence/"+r["name"]))
    assert len(rows)==len({r["index"] for r in rows})==500
    assert sum(r["subset"]=="previous70" for r in rows)==70
    plan=dict(step=20000,suite="libero_10",seed=SEED,cap=source["cap"],rows=rows,
              reference=source["models"]["final"],reference_protocol=sha(BASE/"protocol.json"),
              manifest=source["manifest"],rollout_code=source["client"],B_protocol=sha(B/"protocol.json"),
              prior_panel_protocol_sha256=sha(old_path),initial_panel_overlap=70,additional_variants=430,
              sampling="50 per task, balanced by perturbation subject to availability; hash-selected without outcomes",
              split="official diagnostic panel; prior 70 and additional 430 reported separately",
              final_check="fresh native bank20k and frozen step-020000 B EMA; paired on 14 physical GPU 5")
    dest = ROOT/"protocol.json"
    if dest.exists(): assert read(dest) == plan
    else: write(dest, plan)


def checkpoint(step):
    return B / "checkpoints" / f"step-{step:06}.npy"


def pin():
    plan = read(ROOT/"protocol.json")
    step = plan["step"]
    f = checkpoint(step)
    assert f.is_file() and any(json.loads(x)["step"] == step for x in (B/"four_steps.jsonl").read_text().splitlines() if x.endswith("}"))
    assert sha(B/"protocol.json") == plan["B_protocol"]
    record = dict(step=step, sha256=sha(f), file=f.name, partition="ema")
    latest = read(B/"latest.json")
    if latest["step"] == step: assert latest["sha256"] == record["sha256"]
    out = ROOT/"checkpoint.json"
    if out.exists(): assert record==read(out)
    else: write(out,record)


def compare(a,b):
    assert a["calls"] and b["calls"]
    for k in ("initial","settled","suite","variant","name","category","task","gpu","host","protocol"):
        assert a[k] == b[k], k
    for x,y in zip(a["calls"],b["calls"]):
        n=min(len(x["keys"]),len(y["keys"]))
        assert x["step"]==y["step"] and n and x["keys"][:n]==y["keys"][:n]
    assert a["arm"]=="bank20k" and b["arm"]=="b20000"
    return (a["success"], b["success"], a["images"]==b["images"])


def report():
    plan=read(ROOT/"protocol.json")
    counts=defaultdict(Counter)
    routes=defaultdict(list)
    pairs=[]
    for case in plan["rows"]:
        path=ROOT/"episodes"/str(case["index"])
        if not all((path/(k+".json")).exists() for k in ("bank20k","b20000")):return
        a,b=(read(path/(k+".json")) for k in ("bank20k","b20000"))
        assert a["protocol"]==sha(ROOT/"protocol.json") and a["tag"]==plan["reference"] and b["tag"]==read(ROOT/"checkpoint.json")["sha256"]
        assert (b["variant"],b["task"],b["category"],b["name"])==(case["index"],case["task"],case["category"],case["name"])
        v,w,images=compare(a,b)
        kind=("both_success" if v and w else "lost" if v else "rescued" if w else "both_failure")
        means=[sum(c["alpha"][i] for c in b["calls"])/len(b["calls"]) for i in range(5)]
        for group in ("all","task/"+case["task"],"category/"+case["category"],"subset/"+case["subset"]):
            counts[group].update(n=1,bank=int(v),B=int(w),rescued=int(w and not v),lost=int(v and not w),image_mismatch=int(not images))
        routes[kind].append(means)
        pairs.append(dict(index=case["index"],outcome=kind,route_mean=means))
    assert counts["all"]["n"]==500 and counts["subset/previous70"]["n"]==70 and counts["subset/additional430"]["n"]==430 and counts["all"]["B"]-counts["all"]["bank"]==counts["all"]["rescued"]-counts["all"]["lost"]
    write(ROOT/"complete.json",dict(checkpoint=read(ROOT/"checkpoint.json"),counts=counts,pairs=pairs,
          mean_alpha_by_outcome={k:[sum(col)/len(v) for col in zip(*v)] for k,v in routes.items()}))


if __name__=="__main__":
    import sys
    {"panel":establish,"pin":pin,"report":report}[sys.argv[1]]()
