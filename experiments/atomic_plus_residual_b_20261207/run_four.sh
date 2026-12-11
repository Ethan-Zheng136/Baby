#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
work=$PWD
p=$(dirname "$work")
case "$(hostname -s):${1-}" in
    discover-02:3,4,5,6) ;;
    *) exit 2 ;;
esac
exec 9>"$work/launcher.lock"
flock -n 9 || exit 4
[[ -s user_no_gpu0.json && -s latest.json && -s fixed_20k_velocity.npy && -s full_data_audit.json && ! -e complete.json ]]
IFS=, read -ra cards <<<"$1"
for card in "${cards[@]}"; do
    [[ -z "$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)" ]]
    (( $(nvidia-smi -i "$card" --query-gpu=memory.used --format=csv,noheader,nounits) < 1500 ))
done
source "$p/atomic_skill_lora_20261203/env.sh"
branch="$p/atomic_manager_ep02_14_20261202"
export PYTHONPATH="$work:$branch/checkout/src:$branch/code:$PYTHONPATH"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$1" XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS=cuda,cpu PYTHONUNBUFFERED=1
export TMPDIR="$work/tmp" JAX_COMPILATION_CACHE_DIR="$work/cache"
mkdir -p "$TMPDIR" "$JAX_COMPILATION_CACHE_DIR"
exec "$PY" -u train_b.py
