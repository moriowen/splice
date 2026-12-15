# Sourced by setup.sh and every job. The venv, the HF cache (the model is ~15 GB), pip's
# cache and the project live under SPLICE_ROOT (default: $HOME). Set SPLICE_ROOT to a volume
# with ~60 GB free when home has a small quota. Override any path by exporting it before
# submitting.
set -eo pipefail

PROJECT_DIR="${PROJECT_DIR:-${SPLICE_ROOT:-$HOME}/splice}"
VENV="${VENV:-${SPLICE_ROOT:-$HOME}/splice-venv}"
export HF_HOME="${HF_HOME:-${SPLICE_ROOT:-$HOME}/hf}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${SPLICE_ROOT:-$HOME}/pip-cache}"
# Default: Qwen3-8B (ungated, dense, all layers full attention). Phase 1 used
# MODEL=unsloth/mistral-7b-instruct-v0.3 (same SHA-256 shards as the gated official repo).
export MODEL="${MODEL:-Qwen/Qwen3-8B}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

# Lmod and venv activation reference unset variables, so strict mode (-u) comes after them.
if command -v module >/dev/null 2>&1; then
    module load python/3.11.9 >/dev/null 2>&1 || true
fi
if [ -f "$VENV/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$VENV/bin/activate"
fi
set -u

cd "$PROJECT_DIR"
mkdir -p logs results data
