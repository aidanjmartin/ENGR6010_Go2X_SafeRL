#!/bin/bash
# Q1: train DreamerV3 on the Go2 X navigation task, seed 0, stopped near 205k environment steps by stop_at_steps.sh (go2_nav sets 400k).
# Resumable: rerunning with the same --logdir continues from latest.pt and the saved replay buffer.
set -euo pipefail
cd "$(dirname "$0")/../../../.."          # repository root (this file runs from final_exam/jobs/queue/running)
export DREAMER_DIR=$PWD/third_party/dreamerv3-torch
timeout 20h ~/venvs/dreamer/bin/python final_exam/q1_dreamerv3/train_dreamer.py \
  --configs go2_nav --logdir runs/dreamer/go2_nav_s0 --seed 0 --device cuda:0
