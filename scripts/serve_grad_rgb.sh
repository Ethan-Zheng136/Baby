#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
exp="$root/experiments/atomic_plus_residual_b_20261207"
: "${ATOMIC_REPO:?Set ATOMIC_REPO to the patched AtomicVLA checkout}"
: "${1:?Pass the path to seed17.npz, seed43.npz or seed71.npz}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export VERIFIED_PHYSICAL_GPU="${VERIFIED_PHYSICAL_GPU:-$CUDA_VISIBLE_DEVICES}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="$exp/validation_5k:$exp:$root/support:$ATOMIC_REPO/src:$ATOMIC_REPO/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
exec python "$root/repairs/grad_rgb/serve.py" "$1" "${2:-8000}"
