"""Frozen 20k bank plus independent, additive rank-10 updates on each projection."""
import hashlib
from pathlib import Path
from unittest.mock import patch

from flax import linen as nn, nnx, traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import gemmoe, model
from openpi.policies import policy_config
from openpi.shared.nnx_utils import PathRegex
from openpi.training import config
import skill_model as bank


BANK_SHA = "0b17d76a2d76b7f23630de421825c8cffc32b40ba5df833645595882d90a257f"
RESIDUAL = nnx.All(nnx.Param, PathRegex(r".*/moe_1/expert_[1-5]/w[123]_plus_(in|out)/kernel"))


class PlusSkill(nn.Module):
    @nn.compact
    def __call__(self, x, gate, up, down):
        def change(h, width, name):
            def pair(tag, rank):
                low = nn.Dense(rank, use_bias=False, name=f"{name}_{tag}_in")(h)
                return nn.Dense(width, use_bias=False, name=f"{name}_{tag}_out",
                                kernel_init=nn.initializers.zeros)(low)
            return pair("low", 32) + pair("plus", 10)
        h = nn.silu(gate + change(x, gate.shape[-1], "w1")) * (up + change(x, up.shape[-1], "w3"))
        return h @ down + change(h, x.shape[-1], "w2")


class PlusBlock(bank.SkillBlock):
    def setup(self):
        c = self.config
        assert c.num_local_experts == 5 and not c.lora_configs.get("ffn")
        self.shared = gemmoe.lora.FeedForward(c.width, c.mlp_dim, name="expert_0")
        self.skills = [PlusSkill(name=f"expert_{i}") for i in range(1, 6)]


def load_policy(projects, plus):
    cfg = config.get_config("Atomic_libero")
    source = projects / "pi_reproduction_20261127/checkpoint"
    checkpoint = projects / "atomic_skill_lora_20261203/checkpoints/step_20000/policy_ema.npz"
    with checkpoint.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == BANK_SHA
    original = model.restore_params
    with patch.object(gemmoe, "GemmoeSparseMoeBlock", PlusBlock if plus else bank.SkillBlock):
        template = nnx.eval_shape(cfg.model.create, jax.random.key(42))
        shapes = nnx.state(template).flat_state()
        def restore(path, *, dtype):
            assert Path(path).resolve() == (source / "params").resolve()
            frozen = traverse_util.flatten_dict(original(path, restore_type=np.ndarray, dtype=dtype))
            dropped = [k for k in frozen if bank.PRIVATE(k, None)]
            assert len(dropped) == 15
            for key in dropped:
                del frozen[key]
            with np.load(checkpoint, allow_pickle=False) as archive:
                assert len(archive.files) == 31
                for name in archive.files:
                    k = tuple(name.split("/"))
                    x = archive[name]
                    assert x.shape == shapes[k].value.shape
                    frozen[k] = x.astype(dtype)
            rest = set(shapes) - set(frozen)
            assert len(rest) == (30 if plus else 0) and all(RESIDUAL(k, shapes[k]) for k in rest)
            for k in sorted(rest):
                shape = shapes[k].value.shape
                seed = hashlib.sha256(("/".join(k) + "/42").encode()).digest()[:8]
                rng = np.random.default_rng(int.from_bytes(seed, "big"))
                frozen[k] = (np.zeros(shape, np.float32) if k[-2].endswith("_out") else
                             rng.standard_normal(shape, dtype=np.float32) / np.float32(shape[-2] ** 0.5))
            assert set(frozen) == set(shapes)
            return traverse_util.unflatten_dict({k: jax.device_put(v) for k, v in frozen.items()})
        with patch.object(model, "restore_params", restore):
            return policy_config.create_trained_policy(cfg, source)
