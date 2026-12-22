#!/usr/bin/env bash
# Run from the project root. All environment changes stay in this Bash process.
set -e
if [[ "${CONDA_DEFAULT_ENV:-}" != qwen38-gpu ]]; then
    source "$("${CONDA_EXE:-conda}" info --base)/etc/profile.d/conda.sh"
    conda activate qwen38-gpu
fi

suite="$(dirname -- "$0")/run_suite.py"
if [[ "${1:-}" == --visualize ]]; then
    exec python -u "$suite" "$@"
fi

compat="${CONDA_PREFIX:?Activate qwen38-gpu first}/cuda-compat"
if [[ -f "$compat/libcuda.so.1" ]]; then
    export VLLM_ENABLE_CUDA_COMPATIBILITY=1
    export VLLM_CUDA_COMPATIBILITY_PATH="$compat"
    export LD_LIBRARY_PATH="$compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export VLLM_USE_FLASHINFER_SAMPLER=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID

if [[ "${1:-}" == --repair-9b ]]; then
    shift
    exec python -u "$(dirname -- "$0")/repair_9b.py" --gpus 2,3 "$@"
fi

exec python -u "$suite" --gpus 2,3 --four-class-bbox "$@"
