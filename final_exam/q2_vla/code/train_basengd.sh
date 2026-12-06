#!/bin/bash
# Track C on basengd (used while linux3 was offline): build the dataset, then fine-tune SmolVLA on the GPU.
# The GPU belongs to the MAPLE queue from 2026-11-26 00:00: training stops itself by 23:15 at the latest.
set -e
cd /home/electronics/Go2X_Tello_Team/building_sim
PY=/home/electronics/venvs/vla/bin/python
OUT=/home/electronics/vla_data
rm -rf $OUT/lerobot
nice -n 19 $PY vla/convert.py --raw $OUT/raw --out $OUT/lerobot --val-rooms 3 2>&1 | grep -v Map
END=$(date -d "today 23:15" +%s); LEFT=$(( END - $(date +%s) ))
[ $LEFT -gt 600 ] || { echo "too late for GPU work"; exit 1; }
timeout $LEFT nice -n 19 /home/electronics/venvs/vla/bin/lerobot-train --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=local/aeb_vla --dataset.root=$OUT/lerobot \
  --rename_map='{"observation.images.camera1": "observation.images.camera1"}' \
  --policy.chunk_size=5 --policy.n_action_steps=1 --policy.push_to_hub=false --policy.device=cuda \
  --batch_size=32 --steps=${STEPS:-12000} --log_freq=100 --save_freq=3000 --num_workers=2 \
  --output_dir=$OUT/train_run1 --job_name=aeb_vla 2>&1 | grep -vE "it/s\]|Map:"
echo TRAINDONE
