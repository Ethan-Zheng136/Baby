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
SEED = "atomic-b-step5000-long-panel-v1"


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
    rows = []
    for (task, category), members in sorted(groups.items()):
        index, name = min(members, key=lambda x: hashlib.sha256(f"{SEED}/{x[1]}".encode()).digest())
        rows.append(dict(index=index, name=name, task=task, category=category, shard=len(rows)%2))
    assert len({r["index"] for r in rows}) == 70
    plan = dict(step=5000, suite="libero_10", seed=SEED, cap=source["cap"], rows=rows,
                reference=source["models"]["final"], reference_protocol=sha(BASE / "protocol.json"),
                manifest=source["manifest"], rollout_code=source["client"], B_protocol=sha(B/"protocol.json"),
                final_check="EMA with five residuals vs native five-skill 20k; both arms fresh on same physical GPU",
                split="interim diagnostic on official variants, overlapping eventual benchmark; no tuning")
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
    assert a["arm"]=="bank20k" and b["arm"]=="b5000"
    return (a["success"], b["success"], a["images"]==b["images"])


def report():
    plan=read(ROOT/"protocol.json")
    counts=defaultdict(Counter)
    routes=defaultdict(list)
    pairs=[]
    for case in plan["rows"]:
        path=ROOT/"episodes"/str(case["index"])
        if not all((path/(k+".json")).exists() for k in ("bank20k","b5000")):return
        a,b=(read(path/(k+".json")) for k in ("bank20k","b5000"))
        assert a["protocol"]==sha(ROOT/"protocol.json") and a["tag"]==plan["reference"] and b["tag"]==read(ROOT/"checkpoint.json")["sha256"]
        assert (b["variant"],b["task"],b["category"],b["name"])==(case["index"],case["task"],case["category"],case["name"])
        v,w,images=compare(a,b)
        kind=("both_success" if v and w else "lost" if v else "rescued" if w else "both_failure")
        means=[sum(c["alpha"][i] for c in b["calls"])/len(b["calls"]) for i in range(5)]
        for group in ("all","task/"+case["task"],"category/"+case["category"]):
            counts[group].update(n=1,bank=int(v),B=int(w),rescued=int(w and not v),lost=int(v and not w),image_mismatch=int(not images))
        routes[kind].append(means)
        pairs.append(dict(index=case["index"],outcome=kind,route_mean=means))
    assert counts["all"]["n"]==70 and counts["all"]["B"]-counts["all"]["bank"]==counts["all"]["rescued"]-counts["all"]["lost"]
    write(ROOT/"complete.json",dict(checkpoint=read(ROOT/"checkpoint.json"),counts=counts,pairs=pairs,
          mean_alpha_by_outcome={k:[sum(col)/len(v) for col in zip(*v)] for k,v in routes.items()}))


if __name__=="__main__":
    import sys
    {"panel":establish,"pin":pin,"report":report}[sys.argv[1]]()
