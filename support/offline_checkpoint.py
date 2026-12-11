"""Non-pickled, hash-checked checkpoints for the five-query manager."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile

import jax
import jax.numpy as jnp
import numpy as np


def file_sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@contextmanager
def atomic_write(path):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            yield f
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
        parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, value):
    with atomic_write(path) as f:
        f.write((json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())


def _arrays(params):
    leaves = jax.tree_util.tree_flatten_with_path(params)[0]
    return {"/".join(k.key for k in path): np.asarray(leaf) for path, leaf in leaves}


def save_manager(path, params):
    with atomic_write(path) as f:
        np.savez(f, **_arrays(params))
    return file_sha256(path)


def load_manager(path, expected_sha256):
    from manager import init_manager

    if not expected_sha256 or file_sha256(path) != expected_sha256:
        raise ValueError("Manager checksum differs from the published snapshot")
    template = jax.eval_shape(init_manager, jax.random.key(0))
    paths, treedef = jax.tree_util.tree_flatten_with_path(template)
    with np.load(path, allow_pickle=False) as npz:
        expected = ["/".join(k.key for k in path) for path, _ in paths]
        if set(npz.files) != set(expected):
            raise ValueError("Incompatible manager parameter tree")
        leaves = []
        for key, (_, spec) in zip(expected, paths, strict=True):
            x = npz[key]
            if x.shape != spec.shape or x.dtype != spec.dtype or not np.isfinite(x).all():
                raise ValueError(f"Invalid manager parameter {key}")
            leaves.append(jnp.asarray(x))
    return jax.tree.unflatten(treedef, leaves)


def save_progress(out, step, params, optimizer_state, header):
    previous = out / "latest.json"
    old = json.loads(previous.read_text()) if previous.is_file() else {}
    manager = out / f"manager-{step:06d}.npz"
    moment = out / f"optimizer-{step:06d}.npz"
    manager_hash = save_manager(manager, params)
    with atomic_write(moment) as f:
        np.savez(f, *[np.asarray(x) for x in jax.tree.leaves(optimizer_state)])
    record = dict(header, step=step, manager_file=manager.name, manager_sha256=manager_hash,
                  optimizer_file=moment.name, optimizer_sha256=file_sha256(moment))
    write_json(previous, record)
    if old and old["step"] != step:
        for prefix in ("manager", "optimizer"):
            known = f"{prefix}-{int(old['step']):06d}.npz"
            if old[prefix + "_file"] == known:
                (out / known).unlink(missing_ok=True)
    return record


def load_progress(out, optimizer, protocol_sha256):
    record = json.loads((out / "latest.json").read_text())
    if record["protocol_sha256"] != protocol_sha256:
        raise ValueError("Refusing to resume a different experiment")
    params = load_manager(out / record["manager_file"], record["manager_sha256"])
    path = out / record["optimizer_file"]
    if file_sha256(path) != record["optimizer_sha256"]:
        raise ValueError("Optimizer checksum mismatch")
    shapes, treedef = jax.tree.flatten(jax.eval_shape(optimizer.init, params))
    with np.load(path, allow_pickle=False) as f:
        if len(f.files) != len(shapes):
            raise ValueError("Incompatible optimizer tree")
        leaves = []
        for i, shape in enumerate(shapes):
            x = f[f"arr_{i}"]
            if x.shape != shape.shape or x.dtype != shape.dtype or not np.isfinite(x).all():
                raise ValueError(f"Incompatible optimizer leaf {i}")
            leaves.append(jnp.asarray(x))
    return record, params, jax.tree.unflatten(treedef, leaves)
