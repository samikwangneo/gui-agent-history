# Source this file (`source setup/env.sh`) before running anything.
# Keeps every cache inside the project folder so the 30 GB home quota is easy to watch.
export GAH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$GAH_ROOT/.uv/bin:$PATH"
export UV_CACHE_DIR="$GAH_ROOT/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$GAH_ROOT/.uv/python"
export HF_HOME="$GAH_ROOT/.cache/huggingface"
export TORCH_HOME="$GAH_ROOT/.cache/torch"
export XDG_CACHE_HOME="$GAH_ROOT/.cache"
export PIP_NO_CACHE_DIR=1
export MPLCONFIGDIR="$GAH_ROOT/.cache/matplotlib"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
if [ -f "$GAH_ROOT/.venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$GAH_ROOT/.venv/bin/activate"
fi
cd "$GAH_ROOT"
