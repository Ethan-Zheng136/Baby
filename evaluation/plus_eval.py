import collections
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from simulate import benchmark, create_env, predicates, query
from common import MOKA, digest, read, save
from openpi_client import websocket_client_policy


ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
BRANCH = PARENT / "atomic_manager_ep02_14_20261202"
SPEC = PARENT / "pi05_plus_experts40_20261125/full_plus/manifest.json"
FIT = PARENT / "atomic_manager_20261202/offline/fixed_train_fit/step-008546.json"
SIZES = {"libero_10": 2519, "libero_goal": 2591, "libero_spatial": 2402, "libero_object": 2518}
ARMS = ("stock", "fixed", "offline", "feedback")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def catalog():
    spec = read(SPEC)
    fit = read(FIT)
    epoch = read(BRANCH / "offline/epoch-02-ema.json")
    assert epoch["step"] == fit["step"] == 8546 and fit["protocol_sha256"] == epoch["protocol_sha256"]
    assert sha(BRANCH / "offline" / epoch["manager_file"]) == epoch["manager_sha256"]
    assert "training" in fit["split"] and len(fit["rows"]) == 80
    assert sorted(collections.Counter(r["task"] for r in fit["rows"]).values()) == [2] * 40
    cases = []
    counts = {}
    for name, n in SIZES.items():
        suite = benchmark.get_benchmark_dict()[name](0)
        mapping = spec["variants"][name]
        assert len(suite.tasks) == len(mapping) == n
        assert set(mapping) == {t.name for t in suite.tasks}
        counts[name] = dict(collections.Counter(m[1] for m in mapping.values()))
        assert len(counts[name]) == 7
        cases.extend((name, suite, i, mapping[t.name][1], spec["limits"][name])
                     for i, t in enumerate(suite.tasks))
    config = dict(sizes=SIZES, perturbations=counts, limits=spec["limits"], trials=1, reset_index=0,
                  settle=30, replan=5, seed=10000, ema=epoch["manager_sha256"], fit_sha256=sha(FIT),
                  fixed_alpha=np.mean([r["alpha"] for r in fit["rows"]], axis=0).tolist(),
                  release="633dd6ac2b04ff59938b93ebdd10d1ae84d52bef", arms=ARMS,
                  manifest_sha256=sha(SPEC), plus_commit=(PARENT/"pi05_libero_plus_20261110/repo_commit.txt").read_text().strip(),
                  client_sha256=sha(Path(__file__)), model_sha256=sha(ROOT/"plus_model.py"))
    target = ROOT / "protocol.json"
    if target.exists():
        assert read(target) == json.loads(json.dumps(config))
    else:
        save(target, config)
    return cases


def rollout(case, ordinal, arm, ws):
    name,suite,i,category,cap = case
    random.seed(10000)
    np.random.seed(10000)
    torch.manual_seed(10000)
    env,task,initial = create_env(suite,i)
    try:
        env.reset()
        obs = env.set_init_state(initial)
        for _ in range(30):
            obs, *_ = env.step([0,0,0,0,0,0,-1])
        start = digest(env.sim.get_state().flatten())
        images = [digest(obs[k]) for k in ("agentview_image","robot0_eye_in_hand_image")]
        measure = predicates(env) if name == "libero_10" and task.name.startswith(MOKA) else None
        flags = [measure()] if measure else []
        steps,done,calls = 0,False,[]
        previous = None
        last = np.zeros(7, np.float32)
        while steps < cap and not done:
            q = query(obs,task.language)
            state = np.asarray(q["observation/state"], np.float32)
            history = np.concatenate((state, state if previous is None else previous,last))
            ans = ws.infer(dict(q,reset=0,_arm=arm,_variant=ordinal,_replan=len(calls),_history=history))
            previous = state.copy()
            actions = np.asarray(ans["actions"])
            assert actions.shape == (10,7) and np.isfinite(actions).all()
            calls.append(dict(step=steps,alpha=ans["alpha"].tolist(),keys=ans["keys"].tolist()))
            for a in actions[:min(5,cap-steps)]:
                obs,_,done,_ = env.step(a.tolist())
                steps += 1
                last = a.copy()
                if measure:
                    flags.append(measure())
                if done: break
        return dict(arm=arm,suite=name,variant=i,name=task.name,category=category,tag=ans["tag"],
                    initial=digest(np.asarray(initial)),settled=start,images=images,success=bool(done),
                    steps=steps,calls=calls,moka_flags=flags,protocol=sha(ROOT/"protocol.json"))
    finally:
        env.close()


def run(port):
    cases = catalog()
    ws = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", port)
    token = sha(ROOT / "protocol.json")
    assert ws.get_server_metadata()["protocol"] == token
    for mode in ("first","final"):
        import time
        if mode == "final":
            while not (BRANCH/"feedback/complete.json").is_file():
                time.sleep(60)
        stats = collections.defaultdict(collections.Counter)
        for ordinal, case in enumerate(cases):
            name,suite,i,category,cap = case
            rows = {}
            arms = ARMS[:3] if mode == "first" else ARMS
            for arm in arms:
                path = ROOT/"episodes"/name/str(i)/(arm+".json")
                row = read(path) if path.is_file() else rollout(case,ordinal,arm,ws)
                assert (row["protocol"],row["arm"],row["name"]) == (token,arm,suite.tasks[i].name)
                if rows:
                    ref = rows["stock"]
                    assert (row["initial"], row["settled"]) == (ref["initial"], ref["settled"])
                    for x,y in zip(row["calls"],ref["calls"]):
                        n = min(len(x["keys"]),len(y["keys"]))
                        assert x["step"]==y["step"] and n and x["keys"][:n]==y["keys"][:n]
                if not path.is_file(): save(path,row)
                rows[arm]=row
            for group in ("all",name,category):
                result=stats[group]
                result["paired"]+=1
                for arm in arms: result[arm]+=int(rows[arm]["success"])
                for j,arm in enumerate(arms):
                    for ref in arms[:j]:
                        result[arm+"_rescued_vs_"+ref]+=int(rows[arm]["success"] and not rows[ref]["success"])
                        result[arm+"_lost_vs_"+ref]+=int(not rows[arm]["success"] and rows[ref]["success"])
            save(ROOT/(mode+"_progress.json"),stats)
        assert stats["all"]["paired"]==10030
        save(ROOT/(mode+"_complete.json"),stats)


if __name__=="__main__":
    if sys.argv[1]=="audit":
        print("Verified Plus variants:",len(catalog()),flush=True)
    else:
        run(int(sys.argv[1]))
