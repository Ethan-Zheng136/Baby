"""Manager over the five dedicated FFNs in the released AtomicVLA LIBERO policy.

Trainable arrays live exclusively in the pytree returned by init_manager.
manager_logits is also the interface for paired rollout perturbations: perturb the
five logits before expert_weights, then execute the *projected* coefficients.
"""

import jax
import jax.numpy as jnp


PREFIX_WIDTH = 2048
WIDTH = 256
NUM_EXPERTS = 5
NUM_HEADS = 4
HEAD_WIDTH = WIDTH // NUM_HEADS
HISTORY_WIDTH = 23


def init_manager(key):
    """Create five distinct queries and an initially dense, shared-heavy mixture."""
    def normal(shape, scale):
        nonlocal key
        key, subkey = jax.random.split(key)
        return jax.random.normal(subkey, shape, dtype=jnp.float32) * scale

    def dense(fan_in, fan_out, scale=1.0):
        return normal((fan_in, fan_out), scale / fan_in**0.5)

    def norm():
        return {
            "gain": jnp.ones(WIDTH, dtype=jnp.float32),
            "bias": jnp.zeros(WIDTH, dtype=jnp.float32),
        }

    return {
        "query": normal((NUM_EXPERTS, WIDTH), 1.0),
        "prefix_kv": dense(PREFIX_WIDTH, 2 * WIDTH),
        "cross_out": dense(WIDTH, WIDTH),
        "history": dense(HISTORY_WIDTH, WIDTH),
        "self_norm": norm(),
        "self_qkv": dense(WIDTH, 3 * WIDTH),
        "self_out": dense(WIDTH, WIDTH),
        "ffn_norm": norm(),
        "ffn_up": dense(WIDTH, 4 * WIDTH),
        "ffn_down": dense(4 * WIDTH, WIDTH),
        "score_norm": norm(),
        "score": dense(WIDTH, 1, scale=0.0005),
        # For scores [0, -.76, ..., -.76], sparsemax = [.80, .04, ..., .04].
        # A small distinct score per slot breaks the tie without saturating gates.
        "score_bias": jnp.asarray(-0.76, dtype=jnp.float32),
    }


def _layer_norm(x, params):
    centered = x - x.mean(axis=-1, keepdims=True)
    variance = jnp.mean(jnp.square(centered), axis=-1, keepdims=True)
    return centered * jax.lax.rsqrt(variance + 1e-5) * params["gain"] + params["bias"]


def _attention(query, key, value, mask=None):
    """Return [B,S,WIDTH] from S queries and N key/value pairs."""
    def heads(x):
        return x.reshape(*x.shape[:2], NUM_HEADS, HEAD_WIDTH)

    scores = jnp.einsum("bshd,bnhd->bhsn", heads(query), heads(key)) / HEAD_WIDTH**0.5
    if mask is not None:
        scores = jnp.where(mask[:, None, None, :], scores, -jnp.inf)
    weights = jax.nn.softmax(scores, axis=-1)
    summary = jnp.einsum("bhsn,bnhd->bshd", weights, heads(value))
    return summary.reshape(*query.shape[:2], WIDTH)


def manager_logits(params, hidden, valid_mask, history):
    """Map Atomic's contextual prefix and the pre-action history to five logits.

    hidden: [B,N,2048], valid_mask: bool[B,N] from the actual prefix prefill.
    Each row must contain at least one valid position. An entirely masked prefix
    yields nonfinite logits; validate finite routes before executing any action.
    history: float[B,23] = current proprio[8], previous replan proprio[8],
    last executed env action[7]. At reset use current proprio twice and a zero
    previous action. Use the same scaling convention in training and deployment.
    """
    if hidden.ndim != 3 or hidden.shape[-1] != PREFIX_WIDTH:
        raise ValueError(f"Expected hidden [B,N,{PREFIX_WIDTH}], got {hidden.shape}")
    if valid_mask.shape != hidden.shape[:2] or valid_mask.dtype != jnp.bool_:
        raise ValueError("Expected boolean valid_mask [B,N] matching the hidden positions")
    if history.shape != (hidden.shape[0], HISTORY_WIDTH):
        raise ValueError(f"Expected history [B,{HISTORY_WIDTH}], got {history.shape}")

    hidden = jax.lax.stop_gradient(hidden).astype(jnp.float32)
    history = jax.lax.stop_gradient(history).astype(jnp.float32)
    # Clear masked positions first so even NaNs in dummy cameras cannot enter V.
    hidden = jnp.where(valid_mask[..., None], hidden, 0.0)
    key, value = jnp.split(hidden @ params["prefix_kv"], 2, axis=-1)
    queries = jnp.broadcast_to(params["query"], (hidden.shape[0], NUM_EXPERTS, WIDTH))
    slots = queries + _attention(queries, key, value, valid_mask) @ params["cross_out"]
    slots = slots + (history @ params["history"])[:, None, :]

    context = _layer_norm(slots, params["self_norm"])
    query, key, value = jnp.split(context @ params["self_qkv"], 3, axis=-1)
    slots = slots + _attention(query, key, value) @ params["self_out"]
    context = _layer_norm(slots, params["ffn_norm"])
    slots = slots + jax.nn.gelu(context @ params["ffn_up"]) @ params["ffn_down"]
    logits = _layer_norm(slots, params["score_norm"]) @ params["score"]
    return logits[..., 0] + params["score_bias"]


def expert_weights(logits):
    """Sparsemax([shared = 0, logits])[...,1:], allowing exact all-zero routes."""
    if logits.ndim != 2 or logits.shape[1] != NUM_EXPERTS:
        raise ValueError(f"Expected manager logits [B,{NUM_EXPERTS}], got {logits.shape}")
    logits = logits.astype(jnp.float32)
    scores = jnp.concatenate((jnp.zeros_like(logits[:, :1]), logits), axis=-1)
    scores = scores - scores.max(axis=-1, keepdims=True)
    descending = jnp.sort(scores, axis=-1)[:, ::-1]
    cumulative = jnp.cumsum(descending, axis=-1)
    ranks = jnp.arange(1, NUM_EXPERTS + 2, dtype=scores.dtype)
    support_size = jnp.sum(1 + ranks * descending > cumulative, axis=-1, keepdims=True)
    threshold = (jnp.take_along_axis(cumulative, support_size - 1, axis=-1) - 1) / support_size
    return jnp.maximum(scores[:, 1:] - threshold, 0)


def manager_apply(params, hidden, valid_mask, history):
    """Return the dedicated expert coefficients [B,5] for this replan."""
    return expert_weights(manager_logits(params, hidden, valid_mask, history))


def combine_weights(alpha, horizon=10):
    """Broadcast valid [B,5] alpha to Atomic's shared-first FFN interface [B,T,6]."""
    if alpha.ndim != 2 or alpha.shape[1] != NUM_EXPERTS or horizon < 1:
        raise ValueError(f"Expected alpha [B,{NUM_EXPERTS}] and a positive horizon")
    shared = jnp.maximum(1 - alpha.sum(axis=-1, keepdims=True), 0)
    full = jnp.concatenate((shared, alpha), axis=-1)
    return jnp.broadcast_to(full[:, None, :], (alpha.shape[0], horizon, NUM_EXPERTS + 1))
