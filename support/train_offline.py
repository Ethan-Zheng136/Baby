"""Train Atomic's five-query manager with its frozen ACT velocity field."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
from pathlib import Path
import time

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from openpi.models import gemmoe, pi0_atomic
from openpi.models.model import AtomicObservation
from openpi.policies import policy_config
from openpi.shared import nnx_utils
from openpi.training import config

import manager
from offline_checkpoint import file_sha256, load_manager, load_progress, save_manager, save_progress, write_json


RELEASE = "633dd6ac2b04ff59938b93ebdd10d1ae84d52bef"
DATA_REVISION = "6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551"
SOURCE = {
    "pi0_atomic.py": "6e3b2aec947ac9e0d44ba18833d5ba30955ef7765e921042fc4a13e59c1c3e46",
    "gemmoe.py": "cb22811acbd62e765e637c471f20bafd01e3ff10917de4b94cef083a0563e5c1",
}


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source_signature(module):
    src = Path(module.__file__).read_bytes().replace(b"\r\n", b"\n").rstrip(b"\n")
    return hashlib.sha256(src).hexdigest()


def frozen_digest(model):
    """Stream actual loaded parameter bytes through the host, in chunks."""
    h = hashlib.sha256()
    for path, leaf in jax.tree_util.tree_flatten_with_path(nnx.state(model, nnx.Param))[0]:
        h.update(str((jax.tree_util.keystr(path), leaf.shape, str(leaf.dtype))).encode())
        flat = leaf.reshape(-1)
        span = max(1, (16 << 20) // leaf.dtype.itemsize)
        for i in range(0, flat.size, span):
            h.update(np.asarray(flat[i:i + span]).view(np.uint8))
    return h.hexdigest()


class FullEpochs:
    def __init__(self, size, seed):
        self.size = size
        self.seed = seed
        self.epoch = None
        self.order = None

    def indices(self, offset, count):
        result = []
        while count:
            epoch, phase = divmod(offset, self.size)
            if epoch != self.epoch:
                rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed, epoch])))
                self.order = rng.permutation(self.size)
                self.epoch = epoch
            take = min(count, self.size - phase)
            result.extend(self.order[phase:phase + take].tolist())
            offset += take
            count -= take
        return result


class Synthetic:
    """Numerical smoke only. Carries no official demonstrations or evaluation inputs."""
    fingerprint = "synthetic-v1"

    def __len__(self):
        return 8

    def __getitem__(self, i):
        rng = np.random.default_rng(i)
        state = rng.normal(0, .1, 8).astype(np.float32)
        return dict(image=rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
                    wrist_image=rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
                    state=state, prompt="synthetic calibration stripes",
                    history=np.concatenate([state, state, np.zeros(7, np.float32)]),
                    actions=rng.uniform(-.3, .3, (10, 7)).astype(np.float32))


def open_dataset(args):
    if args.synthetic_smoke:
        return Synthetic(), "synthetic"
    from author_offline import AuthorOfflineDataset

    path = args.data / "training_origins.json"
    manifest = json.loads(path.read_bytes())
    if (manifest["source_repo"], manifest["revision"], manifest["split"]) != (
        "openvla/modified_libero_rlds", DATA_REVISION, "train"
    ):
        raise ValueError("Need the verified official training split")
    episodes = manifest["episodes"]
    if (len(episodes), len({e["task"] for e in episodes})) != (1693, 40):
        raise ValueError("Incomplete author corpus")
    data = AuthorOfflineDataset(args.data)
    offsets = np.asarray(data.episode_offsets)
    if (len(data) != 273465 or len(offsets) != 1694 or any(
        e["source_split"] != "train" or e["author_episode"] != i or
        e["length"] != offsets[i + 1] - offsets[i] for i, e in enumerate(episodes)
    )):
        raise ValueError("Indexed examples do not match all 1693 training episodes")
    return data, file_sha256(path)


def transform_batch(samples, transform):
    rows = []
    histories = []
    for s in samples:
        raw = {"observation/image": s["image"], "observation/wrist_image": s["wrist_image"],
               "observation/state": s["state"], "prompt": s["prompt"], "thought": [s["prompt"]],
               "actions": s["actions"].copy()}
        rows.append(transform(raw))
        histories.append(s["history"])
    tensors = jax.tree.map(lambda *xs: jnp.asarray(np.stack(xs)), *rows)
    actions = tensors.pop("actions")
    history = jnp.asarray(np.stack(histories), jnp.float32)
    if actions.shape != (len(rows), 10, 32) or history.shape != (len(rows), 23):
        raise ValueError("Expected Atomic action chunks [B,10,32] and causal history [B,23]")
    return AtomicObservation.from_dict(tensors), actions, history


@jax.jit
def manager_vjp(params, hidden, mask, history, alpha_grad):
    def connected_loss(p):
        return jnp.sum(manager.manager_apply(p, hidden, mask, history) * jax.lax.stop_gradient(alpha_grad))
    return jax.grad(connected_loss)(params)


@jax.jit
def accumulate(current, delta):
    return jax.tree.map(jnp.add, current, delta)


def train(args):
    mode = "synthetic_smoke" if args.synthetic_smoke else ("train_smoke" if args.smoke else "full")
    is_smoke = mode != "full"
    if min(args.microbatch, args.accumulation, args.updates, args.save_every) < 1 or args.seed < 0:
        raise ValueError("Expected positive batch, accumulation, updates, save interval and a nonnegative seed")
    if jax.default_backend() != "gpu":
        raise ValueError("This experiment requires a CUDA worker")
    cfg = config.get_config("Atomic_libero")
    if not is_smoke and (args.microbatch * args.accumulation != cfg.batch_size or args.updates != cfg.num_train_steps):
        raise ValueError("Full offline training requires the author batch and update count")
    release = json.loads((args.checkpoint.parent / "checkpoint.verified.json").read_bytes())
    if release["commit"] != RELEASE or release["repo"] != "likui/AtomicVLA-libero":
        raise ValueError("Unexpected release checkpoint")
    code = {Path(m.__file__).name: source_signature(m) for m in (pi0_atomic, gemmoe)}
    if code != SOURCE:
        raise ValueError(f"Loaded Atomic sources differ from the audited, patched release: {code}")
    data, train_manifest_sha = open_dataset(args)
    steps = 1 if is_smoke else args.updates
    n_micro = 1 if is_smoke else args.accumulation
    batch = args.microbatch * n_micro
    experiment = dict(mode=mode, seed=args.seed, updates=steps, microbatch=args.microbatch,
        accumulation=n_micro, batch=batch, dataset_fingerprint=data.fingerprint, source_revision=DATA_REVISION,
        training_origins_sha256=train_manifest_sha, dataset_frames=len(data), release=release, atomic_source=code,
        manager_source=file_sha256(Path(manager.__file__)), driver_source=file_sha256(__file__),
        optimizer=str(cfg.optimizer), schedule=str(cfg.lr_schedule), ema_decay=cfg.ema_decay,
        checkpoint_parameters="author EMA manager exported for inference; live AdamW manager and moments persisted for resume",
        supervision="Atomic action flow matching; all 10x32 coordinates; no stage/route/skill/decision labels",
        sampling="PCG64 epoch permutation without replacement, fold_in RNG per global microbatch",
        augmentation="author train=True image preprocessing; no future tokens in manager context",
        backend=str(jax.devices()[0]), jax_version=jax.__version__, numpy_version=np.__version__)
    fingerprint = digest(experiment)
    protocol_path = args.out / "protocol.json"
    if protocol_path.exists() and digest(json.loads(protocol_path.read_bytes())) != fingerprint:
        raise ValueError("Run protocol changed. Use its original program and settings for resuming.")
    write_json(protocol_path, experiment)
    complete = args.out / ("smoke.json" if is_smoke else "complete.json")
    if complete.is_file():
        record = json.loads(complete.read_bytes())
        if record["protocol_sha256"] != fingerprint:
            raise ValueError("Unexpected completed run")
        load_manager(args.out / record["manager_file"], record["manager_sha256"])
        return
    print(f"{utc()} loading Atomic checkpoint; {mode=}, {steps=}, {batch=}", flush=True)
    policy = policy_config.create_trained_policy(cfg, args.checkpoint)
    model = policy._act.__wrapped__.__self__
    if (model.pi05, model.action_horizon, model.action_dim, model.num_local_experts) != (True, 10, 32, 5):
        raise ValueError("Unexpected Atomic model")
    prefix_fn = nnx_utils.module_jit(model.manager_prefix)
    flow_grad = nnx_utils.module_jit(model.manager_flow_gradient)
    route = jax.jit(manager.manager_apply)
    optimizer = cfg.optimizer.create(cfg.lr_schedule.create())
    signature = frozen_digest(model)
    schedule = FullEpochs(len(data), args.seed)
    params = manager.init_manager(jax.random.key(args.seed))
    start = 0
    metadata = dict(protocol_sha256=fingerprint, frozen_sha256=signature)
    if (args.out / "latest.json").is_file():
        record, params, opt_state = load_progress(args.out, optimizer, fingerprint)
        ema = load_manager(args.out / record["ema_file"], record["ema_sha256"])
        start = record["step"]
        if record["frozen_sha256"] != signature or record["examples"] != start * batch:
            raise ValueError("Frozen checkpoint or example counter changed")
    else:
        opt_state = optimizer.init(params)
        ema = params
    init_params = params if is_smoke else None
    update_key = jax.random.fold_in(jax.random.key(args.seed), 1)
    readout = {}

    @jax.jit
    def update(p, opt, ema, total):
        g = jax.tree.map(lambda x: x / n_micro, total)
        delta, opt = optimizer.update(g, opt, p)
        p = optax.apply_updates(p, delta)
        ema = jax.tree.map(lambda old, new: cfg.ema_decay * old + (1 - cfg.ema_decay) * new, ema, p)
        return p, opt, ema, optax.global_norm(g), optax.global_norm(delta)

    begin = time.monotonic()
    for step in range(start, steps):
        total = None
        metrics = []
        for j in range(n_micro):
            micro = step * n_micro + j
            ids = schedule.indices(micro * args.microbatch, args.microbatch)
            obs, actions, hist = transform_batch([data[i] for i in ids], policy._input_transform)
            augkey, nk, tk = jax.random.split(jax.random.fold_in(update_key, micro), 3)
            obs, cache, mask, pos, hidden = prefix_fn(obs, augkey)
            alpha = route(params, hidden, mask, hist)
            (loss, active_loss), d_alpha = flow_grad(obs, cache, mask, pos, actions, nk, tk, alpha)
            gradient = manager_vjp(params, hidden, mask, hist, d_alpha)
            total = gradient if total is None else accumulate(total, gradient)
            values = np.asarray(jax.device_get(jnp.stack(
                [loss, active_loss, jnp.linalg.norm(d_alpha), jnp.mean(jnp.sum(alpha, axis=-1))]
            )))
            if not np.isfinite(values).all():
                raise FloatingPointError(f"Nonfinite flow/route at microbatch {micro}")
            metrics.append(values)
            if j == 0 and step == start:
                print(f"{utc()} first microbatch {micro} complete; sample IDs {ids}; metrics {values}", flush=True)
        params, opt_state, ema, grad_norm, update_norm = update(params, opt_state, ema, total)
        norms = np.asarray(jax.device_get([grad_norm, update_norm]), dtype=float)
        if not np.isfinite(norms).all() or (step == 0 and not (norms > 0).all()):
            raise FloatingPointError(f"Invalid manager gradient/update at step {step}: {norms}")
        vals = np.mean(metrics, axis=0).tolist()
        readout = dict(utc=utc(), step=step+1, examples=(step+1)*batch, loss=vals[0], loss_action7=vals[1],
            alpha_gradient_norm=vals[2], specialist_mass=vals[3], manager_grad_norm=norms[0],
            manager_update_norm=norms[1], examples_per_second=(step+1-start)*batch/(time.monotonic()-begin))
        if step == start or (step+1) % 10 == 0 or step+1 == steps:
            print(json.dumps(readout, allow_nan=False), flush=True)
        if step == 0 or (step+1) % args.save_every == 0 or step+1 == steps:
            old_ema = record["ema_file"] if step else None
            name = f"ema-{step+1:06d}.npz"
            metadata.update(examples=(step+1)*batch, last_metrics=readout, ema_file=name,
                            ema_sha256=save_manager(args.out / name, ema))
            record = save_progress(args.out, step+1, params, opt_state, metadata)
            if old_ema and old_ema != name and old_ema.startswith("ema-") and Path(old_ema).name == old_ema:
                (args.out / old_ema).unlink(missing_ok=True)
    if signature != frozen_digest(model):
        raise AssertionError("Frozen Atomic weights changed")
    verified = load_manager(args.out / record["ema_file"], record["ema_sha256"])
    for old, new in zip(jax.tree.leaves(ema), jax.tree.leaves(verified), strict=True):
        np.testing.assert_array_equal(np.asarray(old), np.asarray(new))
    if is_smoke and start == 0 and not any(np.any(np.asarray(a) != np.asarray(b))
        for a,b in zip(jax.tree.leaves(params), jax.tree.leaves(init_params), strict=True)):
        raise AssertionError("No manager leaf changed in the smoke optimizer step")
    write_json(complete, dict(record, live_manager_file=record["manager_file"], live_manager_sha256=record["manager_sha256"],
        manager_file=record["ema_file"], manager_sha256=record["ema_sha256"],
        frozen_verified=True, saved_manager_verified=True, mode=mode,
        finished_utc=utc(), full_epochs=int(record["examples"]//len(data))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data", "out"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--seed", default=42, type=int)
    p.add_argument("--microbatch", default=1, type=int)
    p.add_argument("--accumulation", default=64, type=int)
    p.add_argument("--updates", default=140000, type=int)
    p.add_argument("--save-every", default=100, type=int)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--synthetic-smoke", action="store_true")
    group.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)
