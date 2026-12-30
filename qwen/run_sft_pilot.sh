#!/usr/bin/env bash
# Run from the same server environment as the previous Qwen evaluation.
set -e
if [[ "${CONDA_DEFAULT_ENV:-}" != qwen38-gpu ]]; then
    source "$("${CONDA_EXE:-conda}" info --base)/etc/profile.d/conda.sh"
    conda activate qwen38-gpu
fi
set -uo pipefail
cd -- "$(dirname -- "$0")/.."
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    exec python qwen/sft_pilot.py --help
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
unset NPROC_PER_NODE NNODES NODE_RANK RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
export VLLM_USE_FLASHINFER_SAMPLER=0
compat="$CONDA_PREFIX/cuda-compat"
if [[ -f "$compat/libcuda.so.1" ]]; then
    export VLLM_ENABLE_CUDA_COMPATIBILITY=1 VLLM_CUDA_COMPATIBILITY_PATH="$compat"
    export LD_LIBRARY_PATH="$compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# The old .ready-4.6.2 marker only verified CLI startup. The Arrow writer
# imports datasets.features.Json later, during Dataset.map().
check_dataset_features() {
    CUDA_VISIBLE_DEVICES="" "$1" - <<'PY'
import datasets
from datasets.features import Json, List
print(f"Training environment: datasets {datasets.__version__}, messages feature {List(Json())}")
PY
}

# Use the original vLLM Python for evaluation. Install training dependencies
# only in the separate virtual environment, sharing its CUDA PyTorch wheels.
if [[ -z "${SFT_PYTHON:-}" ]]; then
    env_dir="$HOME/.venvs/maskreview-sft"
    if [[ ! -x "$env_dir/bin/python" ]]; then
        python -m venv --system-site-packages "$env_dir"
    fi
    ready="$env_dir/.ready-swift4.6.2-datasets4.8.4"
    if [[ ! -f "$ready" ]] || ! check_dataset_features "$env_dir/bin/python"; then
        "$env_dir/bin/python" -m pip install 'ms-swift==4.6.2' 'datasets==4.8.4' \
            'transformers>=5.2,<5.27' 'qwen-vl-utils>=0.0.14' decord
        CUDA_VISIBLE_DEVICES="" "$env_dir/bin/python" -m swift.cli.main sft --help >/dev/null
        check_dataset_features "$env_dir/bin/python"
        touch "$ready"
    fi
    export SFT_PYTHON="$env_dir/bin/python"
else
    check_dataset_features "$SFT_PYTHON"
fi
exec python -u qwen/sft_pilot.py "$@"
