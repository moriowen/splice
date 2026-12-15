#!/bin/bash
# One-time setup, run on the cluster login node from the project directory:
#
#   cd ${SPLICE_ROOT:-~}/splice && bash slurm/setup.sh
#
# The default MODEL is an ungated mirror (see env.sh), so no HF token is needed. For the
# official repo, export HF_TOKEN for an account that accepted the Mistral license.
source "$(dirname "$0")/env.sh"

# System python may be older than 3.10 (Futurama: 3.9), so uv supplies 3.11 when present.
if [ ! -f "$VENV/bin/activate" ]; then
    if command -v uv >/dev/null 2>&1; then
        uv venv -q --seed --python 3.11 "$VENV"
    else
        python3 -c 'import sys; assert sys.version_info >= (3, 10), sys.version' \
            || { echo "need python >= 3.10, or uv to install it"; exit 1; }
        python3 -m venv "$VENV"
    fi
fi
set +u; source "$VENV/bin/activate"; set -u
# A venv that uv made without --seed has no pip (e.g. reusing an existing VENV=~/qwen-env)
if [ -x "$VENV/bin/pip" ]; then PIP=(pip); else PIP=(uv pip); fi
"${PIP[@]}" install -q -e '.[dev]'

if [ ! -f data/locomo10.json ]; then
    curl -sSL -o data/locomo10.json \
        https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
fi

# Fails fast if the token is missing or the gated license has not been accepted.
python - <<'EOF'
import os
from huggingface_hub import hf_hub_download
hf_hub_download(os.environ["MODEL"], "config.json")
print("Hugging Face access to", os.environ["MODEL"], "OK")
EOF

python -m pytest -q  # CPU-only toy-model tests, a few seconds
echo "setup done. next: bash slurm/submit.sh"
