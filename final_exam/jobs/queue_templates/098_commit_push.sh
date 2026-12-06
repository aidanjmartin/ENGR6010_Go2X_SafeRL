#!/bin/bash
# Push the overnight results (Q1 training, evaluation, real-walk tests and fine-tune; Q2 videos) to the final-exam
# branch. Runs after the GPU jobs, before MAPLE resumes; runs whether or not they succeeded.
bash "$(dirname "$0")/../../commit_push.sh" "Final exam: overnight results (Q1 DreamerV3 training, evaluation, real-walk tests and fine-tune; Q2 simulation videos)"
