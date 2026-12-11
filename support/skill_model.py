"""Inference definitions extracted from the evaluated five-skill bank."""
import flax.linen as nn
import jax.numpy as jnp
from openpi.models import gemmoe
from openpi.shared.nnx_utils import PathRegex

PRIVATE = PathRegex(r".*/moe_1/expert_[1-5]/w[123]/kernel")

RANK = 32

class Skill(nn.Module):
    @nn.compact
    def __call__(self, x, gate, up, down):
        def residual(inp, width, name):
            low = nn.Dense(RANK, use_bias=False, name=name + "_low_in")(inp)
            return nn.Dense(width, use_bias=False, name=name + "_low_out",
                            kernel_init=nn.initializers.zeros)(low)
        hidden = nn.silu(gate + residual(x, gate.shape[-1], "w1")) * (
            up + residual(x, up.shape[-1], "w3"))
        return hidden @ down + residual(hidden, x.shape[-1], "w2")

class SkillBlock(nn.Module):
    config: object

    def setup(self):
        c = self.config
        assert c.num_local_experts == 5 and not c.lora_configs.get("ffn")
        self.shared = gemmoe.lora.FeedForward(c.width, c.mlp_dim, name="expert_0")
        self.skills = [Skill(name=f"expert_{i}") for i in range(1, 6)]

    def __call__(self, x, combine_weights, deterministic=True):
        shared = self.shared(x)
        h = x.astype(jnp.float32)
        reference = self.shared.w_gating.astype(jnp.float32)
        gate, up = h @ reference[0], h @ reference[1]
        down = self.shared.w_linear.astype(jnp.float32)
        outputs = [shared] + [s(h, gate, up, down) for s in self.skills]
        return jnp.einsum("bte,bted->btd", combine_weights, jnp.stack(outputs, axis=2)).astype(x.dtype)
