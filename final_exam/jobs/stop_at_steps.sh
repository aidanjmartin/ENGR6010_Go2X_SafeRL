#!/bin/bash
# Stop a DreamerV3 run at its first checkpoint save (latest.pt, written after every 20k-step training chunk) once
# the run has reached STEPS environment steps. Used to cut seed 0 from 400k to about 200k steps while it ran.
RUN=$1; STEPS=$2
last=$(stat -c %Y $RUN/latest.pt 2>/dev/null || echo 0)
while true; do
  sleep 30
  now=$(stat -c %Y $RUN/latest.pt 2>/dev/null || echo 0)
  [ "$now" = "$last" ] && continue
  last=$now
  step=$(ls $RUN/train_eps | sed -E "s/.*-([0-9]+)\.npz/\1/" | awk "{s+=\$1-1} END {print s}")
  echo "$(date "+%F %T") checkpoint saved at $step steps"
  if [ "$step" -ge "$STEPS" ]; then
    sleep 20
    pkill -TERM -f "train_dreamer.py --configs go2_nav --logdir runs/dreamer/go2_nav_s0 " && echo "$(date "+%F %T") stopped training at $step steps"
    exit 0
  fi
done
