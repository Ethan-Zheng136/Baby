"""Full Plus training for the five-query M and per-skill rank-10 residuals."""
import datetime
import fcntl
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from openpi.models import gemmoe
from openpi.training import config
import manager
from b_model import BANK_SHA, RESIDUAL, PlusBlock, bank, load_policy
from offline_checkpoint import write_json, file_sha256
from plus_windows import PlusWindows
from four_gpu import FourCardGradient
import probe_features
from train_offline import FullEpochs, transform_batch


ROOT = Path(__file__).resolve().parent
PROJECTS = ROOT.parent
BATCH = 64
SEED = 42


def flow(model, obs, actions, hist, manager_params, key, training, reference=False):
    aug, noise_key, time_key = jax.random.split(key, 3)
    obs, cache, mask, pos, hidden = model.manager_prefix(obs, aug if training else None)
    mask_for_probe = mask
    weights = manager.manager_apply(manager_params, hidden, mask, hist)
    if reference:
        weights = jnp.broadcast_to(jnp.array([.30, .05, .20, .10, .05]), weights.shape)
    cache, mask = model._act_prefix(cache, mask, pos)
    noise = jax.random.normal(noise_key, actions.shape)
    t = jax.random.beta(time_key, 1.5, 1, actions.shape[:-2]) * .999 + .001
    x_t = t[:, None, None] * noise + (1 - t[:, None, None]) * actions
    velocity = model._act_velocity(obs, x_t, t, cache, mask, None, weights)
    error = jnp.square(velocity - (noise - actions))
    diagnostic = probe_features.observe(hidden, mask_for_probe) if training else None
    return error.mean(), (error[..., :7].mean(), weights, velocity, diagnostic)


def checkpoint(step, state, signature):
    folder = ROOT / "checkpoints"
    folder.mkdir(exist_ok=True)
    dest = folder / f"step-{step:06}.npy"
    tmp = dest.with_suffix(".pending")
    with tmp.open("wb") as f:
        for leaf in jax.tree.leaves(state):
            np.save(f, np.asarray(leaf), allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dest)
    record = dict(step=step, file=dest.name, sha256=file_sha256(dest), protocol=signature)
    write_json(ROOT / "latest.json", record)
    for older in sorted(folder.glob("step-*.npy")):
        n = int(older.stem.split("-")[1])
        if n not in (1, 5000, 10000, 20000) and n < step - 500:
            older.unlink()


def resume(state, signature):
    record = json.loads((ROOT / "latest.json").read_bytes())
    saved = ROOT / "checkpoints" / record["file"]
    assert record["protocol"] == signature and file_sha256(saved) == record["sha256"]
    leaves, tree = jax.tree.flatten(state)
    restored = []
    with saved.open("rb") as f:
        for like in leaves:
            v = np.load(f, allow_pickle=False)
            if like.dtype == jnp.bfloat16 and v.dtype == np.dtype('V2'):
                v = v.view(np.dtype(jnp.bfloat16))
            assert v.shape == like.shape and v.dtype == like.dtype
            restored.append(jax.device_put(v))
        assert f.read(1) == b""
    return record["step"], jax.tree.unflatten(tree, restored)


def main(reference):
    assert jax.default_backend() == "gpu" and len(jax.local_devices()) == 4
    assert os.uname().nodename.split(".")[0]=="discover-02" and os.environ["CUDA_VISIBLE_DEVICES"]=="3,4,5,6"
    data = PlusWindows(PROJECTS, "train")
    val = PlusWindows(PROJECTS, "val")
    assert (len(data), len(val)) == (1890973, 205238)
    print(f"Restoring pinned 20k bank; train={len(data)}, val={len(val)}, reference={reference}", flush=True)
    policy = load_policy(PROJECTS, plus=not reference)
    gemmoe.GemmoeSparseMoeBlock = bank.SkillBlock if reference else PlusBlock
    model = policy._act.__wrapped__.__self__
    m = manager.init_manager(jax.random.key(SEED))
    one = transform_batch([data[0]], policy._input_transform)
    inv = policy._output_transform(dict(state=np.asarray(one[0].state[0]), actions=np.asarray(one[1][0]),
                                        tokenized_suffix=np.ones(1, dtype=np.int32)))["actions"]
    np.testing.assert_allclose(inv, data[0]["actions"], atol=1e-5, rtol=1e-5)
    graph, residual, fixed = nnx.split(model, RESIDUAL, ...)
    if not reference:
        assert sum(x.size for x in jax.tree.leaves(residual)) == 13824000
        for path, var in residual.flat_state().items():
            if path[-2].endswith("_out"):
                assert float(jnp.max(jnp.abs(var.value))) == 0
    params = dict(manager=m, residual=residual)

    def objective(p, frozen, obs, act, history, key, training, ref):
        model = nnx.merge(graph, p["residual"], frozen)
        return flow(model, obs, act, history, p["manager"], key, training, ref)

    compare = jax.jit(lambda p, f, o, a, h: objective(p, f, o, a, h, jax.random.key(73), False, True)[1][2])
    velocity = np.array(compare(params, fixed, *one))
    baseline = ROOT / "fixed_20k_velocity.npy"
    if reference:
        with baseline.open("wb") as f:
            np.save(f, velocity, allow_pickle=False)
        print("Fixed-input 20k reference saved", flush=True)
        return
    saved_velocity = np.load(baseline, allow_pickle=False)
    if velocity.dtype == np.dtype(jnp.bfloat16) and saved_velocity.dtype == np.dtype('V2'):
        saved_velocity = saved_velocity.view(np.dtype(jnp.bfloat16))
    assert saved_velocity.dtype == velocity.dtype and saved_velocity.shape == velocity.shape
    assert np.isfinite(velocity.astype(np.float32)).all()
    np.testing.assert_array_equal(velocity.view(np.uint8), saved_velocity.view(np.uint8))
    del compare
    print("Fixed-input, fixed-route velocity matched the 20k bank exactly", flush=True)
    steps = math.ceil(len(data) / BATCH)
    cfg = config.get_config("Atomic_libero")
    schedule = optax.warmup_cosine_decay_schedule(5e-7, 5e-5, 500, steps, end_value=5e-6)
    optim = cfg.optimizer.create(schedule)
    state = optim.init(params)
    ema = params
    files = [ROOT / n for n in ("train_b.py", "plus_windows.py", "b_model.py")]
    protocol = dict(bank=BANK_SHA, train=data.fingerprint, val=val.fingerprint, training_windows=len(data),
                    seed=SEED, global_batch=BATCH, steps=steps, data="Plus train original demos 0..39; excluded official starts",
                    objective="Atomic action flow matching; 32 dimensions; only M and additive residuals updated",
                    policy="frozen shared/20k bank; M outputs 5 specialist weights; explicit native bypass loads 20k bank",
                    rank=10, history_stride=5, lr=[5e-7,5e-5,5e-6], warmup=500, ema_decay=cfg.ema_decay,
                    sources={f.name:file_sha256(ROOT/"train_b_single_v1.py" if f.name=="train_b.py" else f) for f in files}, grad_accumulation=64)
    signature = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    if (ROOT / "protocol.json").exists():
        assert json.loads((ROOT / "protocol.json").read_bytes()) == protocol
    else:
        write_json(ROOT / "protocol.json", protocol)
    start = 0
    if (ROOT / "latest.json").exists():
        start, (params, state, ema) = resume((params, state, ema), signature)
    run_spec = dict(original_protocol=signature, global_batch=64, physical=os.environ["CUDA_VISIBLE_DEVICES"],
                    resumed_at=start, files={n:file_sha256(ROOT / n) for n in ("train_b.py","four_gpu.py","run_four.sh","probe_features.py")})
    write_json(ROOT / "four_device_run.json", run_spec)
    print("Four-device resume",run_spec,flush=True)

    def loss(p, f, o, a, h, key):
        y, (seven, alpha, _, feature) = objective(p, f, o, a, h, key, True, False)
        return y, (seven, alpha[0], feature[0])
    engine = FourCardGradient(loss, fixed, jax.local_devices())
    def make_batch(ids):
        return transform_batch([data[i] for i in ids], policy._input_transform)
    def update(p, opt, e, g, count):
        g = jax.tree.map(lambda x: x / count, g)
        delta, opt = optim.update(g, opt, p)
        new = optax.apply_updates(p, delta)
        e = jax.tree.map(lambda old, x: old * cfg.ema_decay + x * (1 - cfg.ema_decay), e, new)
        return new, opt, e, jnp.stack([optax.global_norm(g[k]) for k in ("manager", "residual")] +
                                      [optax.global_norm(delta[k]) for k in ("manager", "residual")])
    advance = jax.jit(update)
    def val_loss(p, f, obs, act, hist, key):
        y, (seven, _, _, _) = objective(p, f, obs, act, hist, key, False, False)
        return jnp.stack([y, seven])
    validate = jax.jit(val_loss)
    sampler = FullEpochs(len(data), SEED)
    validation_ids = np.random.default_rng(197).choice(len(val), 64, replace=False)
    feature_log = probe_features.FeatureLog(ROOT/'probe',len(data))
    if start==1:
        @jax.jit
        def prefix_only(p, frozen, obs, key):
            prefix_model=nnx.merge(graph,p['residual'],frozen)
            _,_,mask,_,hidden=prefix_model.manager_prefix(obs,jax.random.split(key,3)[0])
            return probe_features.observe(hidden,mask)
        first=[]
        for j,i in enumerate(sampler.indices(0,BATCH)):
            obs,_,_=make_batch([i])
            first.append(np.asarray(prefix_only(params,fixed,obs,jax.random.fold_in(jax.random.key(SEED),j)))[0])
        feature_log.write(0,np.stack(first),True)
    for step in range(start + 1, steps + 1):
        tic = time.monotonic()
        begin = (step - 1) * BATCH
        ids = sampler.indices(begin, min(BATCH, len(data) - begin))
        total, metrics = engine.batch(params, ids, begin, make_batch, SEED)
        params, state, ema, norms = advance(params, state, ema, total, len(ids))
        norms = np.asarray(norms)
        raw_metrics=np.asarray(metrics)
        feature_log.write(begin,raw_metrics[:,7:],step==start+1 or step%100==0 or step==steps)
        metrics = np.mean(raw_metrics[:,:7], axis=0)
        assert np.isfinite(metrics).all() and np.isfinite(norms).all()
        if step == start + 1:
            assert np.all(norms > 0), norms
        record = dict(step=step, seen=begin+len(ids), seconds=time.monotonic()-tic,
                      utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      loss=float(metrics[0]), action7=float(metrics[1]), mean_alpha=metrics[2:].tolist(),
                      grad_manager_residual=norms[:2].tolist(), update_manager_residual=norms[2:].tolist())
        if step==2 and start==1:
            old=next(row for row in (json.loads(x) for x in (ROOT/'steps.jsonl').read_text().splitlines()) if row['step']==2)
            for k in ('loss','action7','mean_alpha','grad_manager_residual','update_manager_residual'):
                np.testing.assert_allclose(record[k],old[k],rtol=0.03 if 'residual' in k else 0.005,atol=1e-6)
            record['compared_with_single_device_step']=2
        if step == start + 1 or step % 500 == 0 or step == steps:
            checkpoint(step, (params,state,ema), signature)
        if step==2 and start==1:
            write_json(ROOT/'four_gpu_smoke.json',dict(record=record,global_batch=BATCH,devices=run_spec['physical'],
                       exact_fixed_route_parity=True,checkpoint=json.loads((ROOT/'latest.json').read_text())))
        if step % 500 == 0 or step == steps:
            values = [np.asarray(validate(ema, fixed, *transform_batch([val[i]], policy._input_transform),
                                          jax.random.fold_in(jax.random.key(903), int(i)))) for i in validation_ids]
            record["val64_all32_action7"] = np.mean(values, axis=0).tolist()
        with (ROOT / "four_steps.jsonl").open("a") as f:
            print(json.dumps(record, allow_nan=False), file=f)
        write_json(ROOT / "progress.json", record)
        if step <= start + 3 or step % 25 == 0:
            print(record, flush=True)
    write_json(ROOT / "complete.json", dict(steps=steps, windows=len(data), protocol=signature))


if __name__ == "__main__":
    with (ROOT / "process.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(sys.argv[1:] == ["reference"])
