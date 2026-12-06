#!/bin/bash
# Q1 real dog: continue seed 0 with the nine training walks added to its replay buffer (simulation keeps running),
# about 50k more environment steps (seed 0 stopped near 205k), in a copy of the run so the simulation-only agent stays as it is.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
export DREAMER_DIR=$PWD/third_party/dreamerv3-torch
PY=~/venvs/dreamer/bin/python
SRC=runs/dreamer/go2_nav_s0
DST=runs/dreamer/go2_nav_s0_real
if [ ! -f "$DST/latest.pt" ]; then
  mkdir -p "$DST/train_eps" "$DST/eval_eps"
  cp "$SRC/latest.pt" "$DST/"
  cp "$SRC"/train_eps/*.npz "$DST/train_eps/"
  for f in runs/dreamer/real_eps/real*.npz; do
    case "$(basename "$f")" in real20261205T231301Z-*|real20261206T011405Z-*) ;; *) cp "$f" "$DST/train_eps/";; esac
  done
fi
# dreamerv3-torch counts steps from the replay files, so the real episodes (about 21k steps) count toward --steps
timeout 6h $PY final_exam/q1_dreamerv3/train_dreamer.py --configs go2_nav --logdir "$DST" --seed 0 --device cuda:0 \
  --steps 270000
