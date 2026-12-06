#!/bin/bash
# Q1 real dog: the fine-tuned agent on the same held-out walks and on the same simulated scenes as seed 0.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
export DREAMER_DIR=$PWD/third_party/dreamerv3-torch
PY=~/venvs/dreamer/bin/python
$PY final_exam/q1_dreamerv3/evaluate.py --logdir runs/dreamer/go2_nav_s0_real --episodes 100 \
  --out final_exam/q1_dreamerv3/results/s0_real --device cuda:0
$PY final_exam/q1_dreamerv3/eval_real.py --logdir runs/dreamer/go2_nav_s0_real --real runs/dreamer/real_eps \
  --walks 20261205T231301Z 20261206T011405Z --sim-rollouts final_exam/q1_dreamerv3/results/s0/rollouts \
  --out final_exam/q1_dreamerv3/results/real_s0_real
cp runs/dreamer/go2_nav_s0_real/metrics.jsonl final_exam/q1_dreamerv3/results/s0_real/
