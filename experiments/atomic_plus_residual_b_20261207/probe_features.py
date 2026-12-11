"""A fixed linear observation of Atomic's contextual prefix, with no policy input or loss."""
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np


DIM = 256
COORDS = np.sort(np.random.default_rng(8407).choice(2048,DIM,replace=False)).astype(np.int32)


def observe(hidden, mask):
    values=jax.lax.stop_gradient(hidden)[...,COORDS].astype(jnp.float32)
    return jnp.where(mask[...,None],values,0).sum(axis=1)/jnp.maximum(mask.sum(axis=1,keepdims=True),1)


class FeatureLog:
    def __init__(self, folder, windows):
        path=Path(folder)/'train_prefix.f16'
        existed=path.is_file()
        if existed:
            assert path.stat().st_size==2*windows*DIM
        self.data=np.memmap(path, dtype=np.float16, mode='r+' if existed else 'w+',shape=(windows,DIM))

    def write(self, start, features, flush):
        assert features.shape[1:]==(DIM,) and np.isfinite(features).all()
        self.data[start:start+len(features)]=features
        if flush:self.data.flush()
