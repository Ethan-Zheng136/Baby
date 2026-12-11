"""Frozen Atomic_libero execution with a manager-controlled specialist mixture.

Requires the sibling atomic_manager.patch on the pinned AtomicVLA checkout.
Use one immutable prefix and the same action RNG key for paired candidate
actions. Rollout drivers own both the environment state and the RNG sequence.
"""

from collections.abc import Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as atomic_model
from openpi.shared import nnx_utils


class ManagerPrefix(NamedTuple):
    observation: atomic_model.AtomicObservation
    kv_cache: tuple
    mask: jax.Array
    positions: jax.Array
    hidden: jax.Array


class FrozenAtomicExecutor:
    def __init__(self, policy):
        # The upstream policy retains the original bound NNX method through
        # functools.wraps. module_jit freezes that loaded instance's weights.
        model = policy._act.__wrapped__.__self__
        if not model.pi05 or (model.num_local_experts, model.action_horizon, model.action_dim) != (5, 10, 32):
            raise ValueError("Expected the released five-expert Atomic_libero model.")
        self._prefix = nnx_utils.module_jit(model.manager_prefix)
        self._act = policy._act
        self._input_transform = policy._input_transform
        self._output_transform = policy._output_transform

    def encode(self, requests: Sequence[dict]) -> ManagerPrefix:
        """Transform raw observations just as the stock client does at reset."""
        if not requests:
            raise ValueError("Expected a nonempty batch of environment requests.")
        samples = []
        for request in requests:
            model_input = {
                name: request[name]
                for name in ("observation/image", "observation/wrist_image", "observation/state", "prompt")
            }
            model_input["thought"] = [request["prompt"]]
            samples.append(self._input_transform(model_input))
        inputs = jax.tree.map(lambda *xs: jnp.stack(xs), *samples)
        obs = atomic_model.AtomicObservation.from_dict(inputs)
        processed, cache, mask, positions, hidden = self._prefix(obs)
        return ManagerPrefix(processed, cache, mask, positions, jax.lax.stop_gradient(hidden))

    def execute(self, prefix: ManagerPrefix, specialist_weights, action_key) -> np.ndarray:
        """Return the released policy's postprocessed float actions [B,10,7].

        For native RNG parity, action_key is the third result of the stock
        four-way per-request split; passing the scene seed directly is different.
        """
        weights = np.asarray(specialist_weights, dtype=np.float32)
        if weights.shape != (prefix.mask.shape[0], 5):
            raise ValueError(f"Expected specialist weights [B,5], got {weights.shape}.")
        if not np.isfinite(weights).all() or np.any(weights < 0) or np.any(weights.sum(axis=-1) > 1 + 1e-6):
            raise ValueError("Weights must be finite, nonnegative and have row sums at most one.")
        actions = self._act(
            action_key, prefix.observation, prefix.kv_cache, prefix.mask, prefix.positions,
            manager_alpha=jnp.asarray(weights),
        )
        actions = np.asarray(actions)
        states = np.asarray(prefix.observation.state)
        # The author's output transform operates on an individual sample,
        # including the EOS placeholder for its text suffix decoder.
        converted = [
            self._output_transform({
                "state": state,
                "actions": action,
                "tokenized_suffix": np.ones((1,), dtype=np.int32),
            })["actions"]
            for state, action in zip(states, actions, strict=True)
        ]
        return np.stack(converted)
