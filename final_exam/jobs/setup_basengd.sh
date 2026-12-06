#!/bin/bash
# One-time setup on basengd for the final exam jobs: a separate virtual environment (~/venvs/dreamer, so the rl and vla
# environments stay untouched) and dreamerv3-torch at a pinned commit. CPU and network only; never uses the GPU.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
VENV=$HOME/venvs/dreamer
DREAMER_COMMIT=6ef8646d807cd10ce0c88e10a7e943211e7fc44c   # NM512/dreamerv3-torch, 2025 master

if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
fi
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q torch gymnasium "gym==0.26.2" ruamel.yaml pyyaml tensorboard einops moviepy matplotlib \
  opencv-python-headless pytest
"$VENV/bin/pip" install -q -e "$REPO" --no-deps

mkdir -p "$REPO/third_party"
if [ ! -d "$REPO/third_party/dreamerv3-torch/.git" ]; then
  git clone -q https://github.com/NM512/dreamerv3-torch.git "$REPO/third_party/dreamerv3-torch"
fi
git -C "$REPO/third_party/dreamerv3-torch" checkout -q "$DREAMER_COMMIT"
"$VENV/bin/python" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "setup done"
