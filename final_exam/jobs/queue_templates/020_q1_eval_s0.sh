#!/bin/bash
# Q1: evaluate seed 0 on 100 fixed scenes per family against go-to-goal and random, open-loop LiDAR prediction chart,
# and copy a sample of the training data into the repository.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
export DREAMER_DIR=$PWD/third_party/dreamerv3-torch
PY=~/venvs/dreamer/bin/python
$PY final_exam/q1_dreamerv3/evaluate.py --logdir runs/dreamer/go2_nav_s0 --episodes 100 \
  --out final_exam/q1_dreamerv3/results/s0 --device cuda:0
$PY final_exam/q1_dreamerv3/export_data.py --logdir runs/dreamer/go2_nav_s0 --out final_exam/q1_dreamerv3/data
cp runs/dreamer/go2_nav_s0/metrics.jsonl runs/dreamer/go2_nav_s0/config.yaml final_exam/q1_dreamerv3/results/s0/
$PY final_exam/q1_dreamerv3/plot_training.py runs/dreamer/go2_nav_s0/metrics.jsonl --out final_exam/q1_dreamerv3/results/s0
