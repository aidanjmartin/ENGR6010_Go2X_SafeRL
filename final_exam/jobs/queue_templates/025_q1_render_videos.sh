#!/bin/bash
# Q1: top-down videos of seed 0's evaluation rollouts (3 per scene family), H.264.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
~/venvs/dreamer/bin/python final_exam/q1_dreamerv3/render_rollouts.py final_exam/q1_dreamerv3/results/s0/rollouts \
  --out final_exam/q1_dreamerv3/results/s0/videos
