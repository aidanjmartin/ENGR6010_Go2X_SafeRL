#!/bin/bash
# Run study seeds one after another (each in level order L3, L1, L2, L0). 2 workers while a DreamerV3 process (the
# final-exam job) holds the GPU, else 3; when DreamerV3 leaves, the queue stops its 2 workers and relaunches the same
# seed with 3 (finished episodes are kept and skipped). A seed repeats until complete (at most 4 launches).
# No episode starts after 16:58.
#   queue.sh SEED [SEED ...]     (an item "nodec" runs the secondary no-decision-limit analysis instead)
cd /home/electronics/Go2X_Tello_Team
ST=building_sim/results/phase2/STATUS.md
R=building_sim/results/phase2
busy() { pgrep -f "^(\S*python\S* phase2/sim_batch\.py|/bin/bash phase2/launch\.sh)" > /dev/null; }   # workers and their MAPLE-wait loops
dreamer() { nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -qi dreamer; }
late() { [ "$(date +%H%M)" -ge 1658 ]; }
NROOMS=38
for s in "$@"; do
  while busy; do sleep 20; done
  if [ "$s" = nodec ]; then        # secondary analysis: seed 0, L1 and L3, no decision limit (240 s only)
    want=$((NROOMS * 2 * 3)); dir=$R/runs_nodec; pat=""
  else
    want=$((NROOMS * 4 * 3)); dir=$R/runs; pat="_s${s}_"
  fi
  count() { ls $dir/results 2>/dev/null | grep -c "$pat"; }
  for try in 1 2 3 4; do
    [ "$(count)" -ge $want ] && break
    late && { echo "$(date '+%F %T') queue: 16:58 reached, $s stopped at $(count)/$want" >> $ST; exit 0; }
    K=3; dreamer && K=2
    echo "$(date '+%F %T') queue: $s launch $try with $K workers ($(count)/$want done)" >> $ST
    if [ "$s" = nodec ]; then
      phase2/launch.sh study_nodec $K --levels L3,L1 --seeds 0 --max-decisions 1000 --stop-at 16:58 --out $dir
    else
      phase2/launch.sh study_s$s $K --levels L3,L1,L2,L0 --seeds $s --stop-at 16:58
    fi
    sleep 30
    while busy; do
      if [ $K = 2 ] && ! dreamer; then
        echo "$(date '+%F %T') queue: DreamerV3 left the GPU; relaunching $s with 3 workers" >> $ST
        pkill -TERM -f "phase2/sim_batch.py"; sleep 15; pkill -KILL -f "phase2/sim_batch.py"; sleep 5
        break
      fi
      sleep 20
    done
  done
  echo "$(date '+%F %T') queue: $s finished ($(count)/$want episode results)" >> $ST
  .venv/bin/python phase2/build_report.py > /dev/null 2>&1
done
echo "$(date '+%F %T') queue: all items done" >> $ST
