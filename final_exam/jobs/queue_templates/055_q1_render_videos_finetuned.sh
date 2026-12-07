#!/bin/bash
# Q1: the same videos for the agent fine-tuned with the real walks.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
~/venvs/dreamer/bin/python final_exam/q1_dreamerv3/render_rollouts.py final_exam/q1_dreamerv3/results/s0_real/rollouts \
  --out final_exam/q1_dreamerv3/results/s0_real/videos
