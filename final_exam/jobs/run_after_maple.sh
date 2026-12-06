#!/bin/bash
# Final exam job runner for basengd. MAPLE work has priority: a job here starts only when the MAPLE queue
# (~/Desktop/MAPLE/experiments_v2/queue) has nothing pending or running AND no process is using the GPU, checked twice
# five minutes apart. The check repeats before every job, so new MAPLE jobs always go first between our jobs.
# This runner never edits the MAPLE queue and never talks to a robot (simulation only).
# IGNORE_MAPLE=1 skips the wait (for when MAPLE has been paused on purpose; see queue_templates/099_resume_maple.sh).
#
# Jobs: executable *.sh files in final_exam/jobs/queue/pending, run in name order, one at a time.
# Logs: final_exam/jobs/logs/<job>.log; history: final_exam/jobs/queue/history.tsv
#
#   tmux new -d -s final-jobs "bash final_exam/jobs/run_after_maple.sh"
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
Q=$HERE/queue
L=$HERE/logs
MAPLE_Q=$HOME/Desktop/MAPLE/experiments_v2/queue
mkdir -p "$Q/pending" "$Q/running" "$Q/done" "$Q/failed" "$L"
cd "$REPO"

maple_idle() {
  [ -z "$(ls "$MAPLE_Q/pending"/*.sh "$MAPLE_Q/running"/*.sh 2>/dev/null)" ] || return 1
  [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] || return 1
  return 0
}

wait_for_gpu() {
  [ "${IGNORE_MAPLE:-0}" = 1 ] && return 0
  while true; do
    if maple_idle; then
      sleep 300
      maple_idle && return 0
    fi
    sleep 120
  done
}

echo "$(date '+%F %T') runner started, pid $$"
while true; do
  job=$(ls "$Q/pending"/*.sh 2>/dev/null | sort | head -1)
  if [ -z "$job" ]; then sleep 60; continue; fi
  echo "$(date '+%F %T') waiting for MAPLE queue and GPU to be idle before $(basename "$job")"
  wait_for_gpu
  job=$(ls "$Q/pending"/*.sh 2>/dev/null | sort | head -1)   # the list may have changed while waiting
  [ -z "$job" ] && continue
  name=$(basename "$job" .sh)
  mv "$job" "$Q/running/"
  start=$(date '+%F %T'); echo "$start START $name"
  bash "$Q/running/$name.sh" > "$L/$name.log" 2>&1; rc=$?
  end=$(date '+%F %T'); echo "$end END $name rc=$rc"
  if [ $rc -eq 0 ]; then mv "$Q/running/$name.sh" "$Q/done/"; else mv "$Q/running/$name.sh" "$Q/failed/"; fi
  printf '%s\t%s\t%s\t%s\n' "$start" "$end" "$rc" "$name" >> "$Q/history.tsv"
done
