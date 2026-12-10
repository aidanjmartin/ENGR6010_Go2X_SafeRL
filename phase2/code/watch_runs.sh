#!/bin/bash
# Background post-processing of real Phase 2 runs (Dec 10): for each run folder with "dog": "wireless-..." in
# header.json and a summary.json, once: run_video.mp4 (make_run_video.py), twin_video.mp4 (twin_replay.py) and,
# when ~/robot-team-data/phase2/truth_map.json names a ground truth for the run's level, score_auto.json
# (score_real.py). Shadow checks are skipped. Log: ~/robot-team-data/phase2/watch_runs.log
cd ~/Go2X_Tello_Team && source .venv/bin/activate
D=~/robot-team-data/phase2
while true; do
  for r in $D/*_L?_t*_*/; do
    r=${r%/}
    [ -f "$r/summary.json" ] || continue
    grep -q '"dog": "wireless' "$r/header.json" 2>/dev/null || continue
    [ -f "$r/.processed" ] && continue
    sleep 5                                   # let the run finish writing
    echo "$(date '+%F %T') processing $r" >> $D/watch_runs.log
    lvl=$(python -c "import json;print(json.load(open('$r/header.json')).get('level') or '')")
    truth=$(cat "$r/truth_path.txt" 2>/dev/null)
    [ -n "$truth" ] || truth=$(python -c "import json;print(json.load(open('$D/truth_map.json')).get('$lvl',''))" 2>/dev/null)
    if [ -n "$truth" ]; then python phase2/score_real.py "$r" --truth "$truth" > "$r/score_auto.txt" 2>&1; fi
    python phase2/make_run_video.py "$r" >> $D/watch_runs.log 2>&1
    python phase2/twin_replay.py "$r" >> $D/watch_runs.log 2>&1
    touch "$r/.processed"
    echo "$(date '+%F %T') done $r: $(ls $r/*.mp4 2>/dev/null | xargs -n1 basename | tr '\n' ' ')" >> $D/watch_runs.log
  done
  sleep 10
done
