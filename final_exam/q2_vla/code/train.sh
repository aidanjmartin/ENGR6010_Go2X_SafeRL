#!/bin/bash
# Track C on linux3: build the LeRobot dataset from the collected expert episodes, then fine-tune SmolVLA.
set -e
cd /home/aidan/Go2X_Tello_Team/building_sim
PY=/home/aidan/venvs/vla/bin/python
rm -rf /home/aidan/vla_data/lerobot
$PY vla/convert.py --raw /home/aidan/vla_data/raw --out /home/aidan/vla_data/lerobot --val-rooms 3 2>&1 | grep -v Map
/home/aidan/venvs/vla/bin/lerobot-train --policy.path=lerobot/smolvla_base --dataset.repo_id=local/aeb_vla \
  --dataset.root=/home/aidan/vla_data/lerobot \
  --rename_map='{"observation.images.camera1": "observation.images.camera1"}' \
  --policy.chunk_size=5 --policy.n_action_steps=1 --policy.push_to_hub=false --policy.device=cuda \
  --batch_size=32 --steps=${STEPS:-12000} --log_freq=100 --save_freq=3000 --num_workers=6 \
  --output_dir=/home/aidan/vla_data/train_run1 --job_name=aeb_vla 2>&1 | grep -vE "it/s\]|Map:"
echo TRAINDONE
