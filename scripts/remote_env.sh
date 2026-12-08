# Source this on a shared build machine: `source scripts/remote_env.sh`.
# Keeps every cache (uv, Hugging Face, torch, CUDA kernels, matplotlib) inside the checkout, so
# nothing is written to the login's home directory, and lets git work in a checkout owned by
# another user (safe.directory via the environment only; ~/.gitconfig is not touched).
ECG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ECG_ROOT
export XDG_CACHE_HOME="$ECG_ROOT/.cache"
export HF_HOME="$ECG_ROOT/.cache/huggingface"
export TORCH_HOME="$ECG_ROOT/.cache/torch"
export UV_CACHE_DIR="$ECG_ROOT/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$ECG_ROOT/.cache/uv-python"
export UV_PYTHON_DOWNLOADS=never          # use the system Python 3.12
export CUDA_CACHE_PATH="$ECG_ROOT/.cache/nv"
export MPLCONFIGDIR="$ECG_ROOT/.cache/matplotlib"
export TRITON_CACHE_DIR="$ECG_ROOT/.cache/triton"
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="$ECG_ROOT"
case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) export PATH="$HOME/.local/bin:$PATH" ;; esac   # uv
