#!/bin/bash
# launch.sh NAME WORKERS [sim_batch.py args...]: start WORKERS sim_batch.py processes through the GPU guard, each
# retried after a MAPLE refusal or preemption (exit 75) until it finishes. Logs: results/phase2/logs/NAME_<w>.log
cd /home/electronics/Go2X_Tello_Team
NAME=$1; K=$2; shift 2
for w in $(seq 0 $((K-1))); do
  ( while true; do
      building_sim/results/hybrid/gpu_guard.sh building_sim/results/phase2/logs/${NAME}_$w.log \
        .venv/bin/python phase2/sim_batch.py --worker $w --workers $K "$@"
      rc=$?; [ $rc -ne 75 ] && break; sleep 120
    done ) > /dev/null 2>&1 &
done
