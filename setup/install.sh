#!/usr/bin/env bash
# One-time setup on the Nexus login node (needs internet). ~10 minutes, ~6 GB.
#   bash setup/install.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"

echo "== disk before =="; quota -s 2>/dev/null || true; du -sh "$GAH_ROOT" 2>/dev/null || true

if ! command -v uv >/dev/null 2>&1; then
  echo "== installing uv into $GAH_ROOT/.uv/bin =="
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$GAH_ROOT/.uv/bin" UV_NO_MODIFY_PATH=1 sh
fi
uv --version

if [ ! -x .venv/bin/python ]; then
  echo "== creating venv (python 3.11) =="
  uv venv .venv --python 3.11
fi
source .venv/bin/activate

echo "== installing torch (CUDA 12.4 wheels; work with any NVIDIA driver >= 525) =="
UV_LINK_MODE=copy uv pip install "torch==2.6.0" "torchvision==0.21.0" --index-url https://download.pytorch.org/whl/cu124
echo "== installing the rest =="
UV_LINK_MODE=copy uv pip install -r requirements.txt
uv cache clean || true

python - <<'EOF'
import torch, transformers
print("torch", torch.__version__, "cuda build", torch.version.cuda, "| transformers", transformers.__version__)
EOF
echo "== running fast unit tests =="
python -m pytest tests/test_logic.py -q

echo "== disk after =="; quota -s 2>/dev/null || true; du -sh "$GAH_ROOT"
echo "Done. Next: bash setup/download.sh"
