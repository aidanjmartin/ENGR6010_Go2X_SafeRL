#!/bin/bash
# Stop every Phase 2 simulation GPU process at 17:12 (the brief: all stopped by 17:20, the GPU is Aidan's at night):
# the seed queue, the sim workers, the render servers (and their Gazebo) and the model server. Logs to STATUS.md.
cd /home/electronics/Go2X_Tello_Team
ST=building_sim/results/phase2/STATUS.md
LOG=building_sim/results/phase2/logs
until [ "$(date +%H%M)" -ge 1712 ]; do sleep 30; done
touch $LOG/STOP_SERVERS
tmux kill-session -t p2-queue 2>/dev/null
pkill -TERM -f "phase2/launch.sh"                 # the retry loops first, so nothing restarts
pkill -TERM -f "phase2/serve_p2.sh"
pkill -TERM -f "phase2/sim_batch.py"
pkill -TERM -f "phase2/p2cam.py"
pkill -TERM -f "phase2/hserver_p2.py"
sleep 25
pkill -KILL -f "phase2/sim_batch.py"; pkill -KILL -f "phase2/p2cam.py"; pkill -KILL -f "phase2/hserver_p2.py"
pkill -KILL -f "results/phase2/work/worlds/p2_f"
sleep 5
tmux kill-session -t p2-render 2>/dev/null; tmux kill-session -t p2-models 2>/dev/null
left=$(pgrep -af "phase2/(sim_batch|p2cam|hserver_p2|launch.sh|serve_p2)|worlds/p2_f" | grep -v pgrep | wc -l)
.venv/bin/python phase2/build_report.py > /dev/null 2>&1
n=$(ls building_sim/results/phase2/runs/results | wc -l)
echo "$(date '+%F %T') FINAL (simulation): every Phase 2 simulation GPU process stopped ($left left); $n episode results; GPU now: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader). For tonight start the model server per PHASE2_RUNBOOK.md 4.1" >> $ST
