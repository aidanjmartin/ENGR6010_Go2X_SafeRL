#!/bin/bash
# Q2: simulation videos of the fine-tuned SmolVLA (step 9,000, the checkpoint chosen on validation rooms) on held-out
# rooms: two quick finds, one long search, one floor-3 room, and one logged failure. The policy server runs on the GPU
# (about 1.5 GB); Gazebo renders headless.
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../../../.." && pwd)
cd ~/Go2X_Tello_Team/building_sim
set +u; source /opt/ros/jazzy/setup.bash; set -u   # ROS's setup script reads unset variables
CKPT=~/vla_data/train_run1/checkpoints/009000/pretrained_model
LOG=$REPO/final_exam/jobs/logs/vla_server.log
~/venvs/vla/bin/python vla/policy_server.py $CKPT --port 6012 > $LOG 2>&1 &
SPID=$!
trap 'kill $SPID 2>/dev/null; wait $SPID 2>/dev/null' EXIT
for i in $(seq 1 120); do grep -q listening $LOG 2>/dev/null && break; sleep 2; done
grep -q listening $LOG || { echo "policy server did not start"; exit 1; }
timeout 3h python3 $REPO/final_exam/q2_vla/record_vla_episodes.py --port 6012 \
  --episodes 1:127:91038 1:136:91076 1:136:91075 1:146:91112 3:300:93000 \
  --out $REPO/final_exam/q2_vla/videos
