"""First-frame RGB router and optional branch-local projection for Atomic B-5k."""
import hashlib
import json
from pathlib import Path
import numpy as np


def rgb16(image):
    x = np.asarray(image)
    if x.shape != (224, 224, 3) or x.dtype != np.uint8:
        raise ValueError("Use the 224 x 224 uint8 RGB observation sent to B-5k.")
    return x.astype(np.float32).reshape(16, 14, 16, 14, 3).mean((1, 3)).ravel().astype(np.float64) / 255.


class Repair:
    def __init__(self, path):
        path = Path(path)
        manifest = json.loads(Path(__file__).with_name('weights.json').read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['files'][path.name]:
            raise ValueError("Unexpected GradRGB checkpoint digest")
        with np.load(path, allow_pickle=False) as data:
            self.state = dict(data)
        self.delta = {i:self.state[p+'_A'] @ self.state[p+'_B'] for i,p in [(-60,'M'),(60,'P')]}
        self.delta[0] = None

    def decide(self, features):
        d = self.state
        centered = np.asarray(features, dtype=np.float64) - d['mean']
        if centered.shape != (768,) or not np.isfinite(centered).all():
            raise ValueError('Invalid pooled RGB')
        logits = (centered / max(1e-12, np.linalg.norm(centered))) @ d['coef']
        index = int(logits.argmax())
        raw = int(d['classes'][index])
        dist = round(float(np.linalg.norm(d['centers'][d['prototype_labels']==raw] - centered, axis=1).min()),6)
        return dict(raw=raw, d=dist, used=raw if dist <= d['threshold'][index] else 0)

    def select(self, image):
        log = self.decide(rgb16(image))
        return log, self.delta[log['used']]


def _act_delta(net, delta, *args, **kwargs):
    # Executed only inside OpenPI module_jit, whose network state is local to the call.
    w = net.action_out_proj.kernel
    w.value = (w.value + delta).astype(w.value.dtype)
    return net.act(*args, **kwargs)


def bind_policy(policy):
    """Build once per policy. Pass the result to episode_executor for each reset."""
    from types import MethodType
    from openpi.shared import nnx_utils
    net = policy._act.__wrapped__.__self__
    if tuple(net.action_out_proj.kernel.shape) != (1024, 32):
        raise ValueError('Unexpected Atomic action projection')
    return nnx_utils.module_jit(MethodType(_act_delta, net))


def episode_executor(executor, bound, repair, first_image):
    """Use a fresh shallow executor for one episode. Always pass the original at reset."""
    from copy import copy
    from functools import partial
    log, delta = repair.select(first_image)
    local = copy(executor)
    if delta is not None:
        local._act = partial(bound, delta)
    return log, local
