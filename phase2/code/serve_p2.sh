#!/bin/bash
# Phase 2 servers, each through the GPU guard and restarted after a MAPLE preemption (wait 120 s):
#   serve_p2.sh render     render servers for floors 1, 2, 3 on ports 6041, 6042, 6043 (phase2/p2cam.py)
#   serve_p2.sh models     SmolVLA subgoal (checkpoint 004000) + Qwen3-VL-2B on port 6051 (phase2/hserver_p2.py)
HY=/home/electronics/Go2X_Tello_Team/building_sim/results/hybrid
P2=/home/electronics/Go2X_Tello_Team/phase2
LOG=/home/electronics/Go2X_Tello_Team/building_sim/results/phase2/logs
mkdir -p $LOG
cd $HY
loop() { while true; do ./gpu_guard.sh "$@"; [ -f $LOG/STOP_SERVERS ] && exit 0; sleep 120; done; }
case "$1" in
render)
  source /opt/ros/jazzy/setup.bash
  for f in ${FLOORS:-1 2 3}; do loop $LOG/render_$f.out nice -n 5 python3 $P2/p2cam.py $f $((6040+f)) & done ;;
models)
  export HF_HUB_OFFLINE=1
  loop $LOG/models_6051.out nice -n 5 /home/electronics/venvs/vla/bin/python $P2/hserver_p2.py --port 6051 \
    --vlm models/qwen3vl2b --policy subgoal=work/train_subgoal/checkpoints/004000/pretrained_model & ;;
esac
wait
