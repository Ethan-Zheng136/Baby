"""Single-host data parallel gradient of the original 64-window objective."""
import jax
import jax.numpy as jnp
import numpy as np


class FourCardGradient:
    def __init__(self, loss, fixed, devices):
        if len(devices) != 4:
            raise ValueError("Four physical GPUs required")
        self.devices = devices
        self.fixed = jax.device_put_replicated(fixed, devices)
        single = jax.value_and_grad(loss, has_aux=True)

        def evaluate(p, f, obs, act, hist, key, valid):
            (y, diagnostic), gradient = single(p, f, obs, act, hist, key)
            seven,alpha,*observer=diagnostic
            gradient = jax.tree.map(lambda x: jnp.where(valid, x, jnp.zeros_like(x)), gradient)
            values = jnp.concatenate([jnp.stack([y, seven]), alpha,*observer])
            return gradient, values

        self.evaluate = jax.pmap(evaluate, devices=devices)
        self.add = jax.pmap(lambda left, right: jax.tree.map(jnp.add, left, right),
                            donate_argnums=(0,), devices=devices)
        self.sum_cards = jax.pmap(lambda g: jax.lax.psum(g, 'card'), axis_name='card', devices=devices)

    def batch(self, params, ids, offset, make_batch, seed):
        parameters = jax.device_put_replicated(params, self.devices)
        total, metrics = None, []
        for n in range(0, len(ids), 4):
            group = ids[n:n+4]
            padded = group + [group[-1]] * (4-len(group))
            batch = make_batch(padded)
            shards = jax.tree.map(
                lambda x: jax.device_put_sharded([x[i:i+1] for i in range(4)], self.devices), batch)
            keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.key(seed), i))(
                np.arange(offset+n, offset+n+4, dtype=np.uint32))
            delta, values = self.evaluate(parameters, self.fixed, *shards, keys, np.arange(4) < len(group))
            total = delta if total is None else self.add(total, delta)
            metrics.extend(np.asarray(values)[:len(group)])
        synced = self.sum_cards(total)
        gradient = jax.tree.map(lambda x: x.addressable_shards[0].data[0], synced)
        return gradient, metrics
