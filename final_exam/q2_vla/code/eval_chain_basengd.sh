#!/bin/bash
# Track C on basengd after training: checkpoint choice on the validation rooms (training rooms left out of the
# dataset), then the held-out closed-loop comparison. Every GPU process here stops by 23:15.
cd /home/electronics/Go2X_Tello_Team/building_sim
source /opt/ros/jazzy/setup.bash
D=/home/electronics/vla_data
VPY=/home/electronics/venvs/vla/bin/python
until grep -q "training finished" $D/progress.log; do sleep 60; done
left() { echo $(( $(date -d "today 23:15" +%s) - $(date +%s) )); }
serve() {   # serve <ckpt dir> <port>
  rm -f $D/server_$2.log                               # an old "listening" line must not count
  timeout $(left) nice -n 19 $VPY vla/policy_server.py $1 --port $2 > $D/server_$2.log 2>&1 &
  SPID=$!
  for i in $(seq 1 120); do grep -q listening $D/server_$2.log 2>/dev/null && return 0; sleep 2; done
  return 1
}
VAL=$(python3 -c "import json; print(' '.join(json.load(open('$D/dataset_info.json'))['val_rooms']))")
best=""; bestv=-1
for ck in 006000 009000 012000; do
  P=$D/train_run1/checkpoints/$ck/pretrained_model
  [ -d $P ] || continue
  serve $P 6011 || { kill $SPID; continue; }
  for fr in $VAL; do f=${fr%%:*}; r=${fr##*:}
    timeout $(left) nice -n 19 python3 vla/evaluate.py --floor $f --rooms $r --methods vla --seeds 5 --seed0 70000 \
      --port 6011 --tag _val_$ck --out $D/eval >> $D/eval_val.log 2>&1
  done
  kill $SPID; wait $SPID 2>/dev/null
  v=$(cat $D/eval/eval_val_${ck}_f*.jsonl | python3 -c "import sys,json; R=[json.loads(l) for l in sys.stdin]; print(sum(r['success'] for r in R)/max(1,len(R)))")
  echo "$(date '+%F %T') checkpoint $ck validation success $v" >> $D/progress.log
  if python3 -c "import sys; sys.exit(0 if float('$v') >= float('$bestv') else 1)"; then best=$ck; bestv=$v; fi
done
echo "$(date '+%F %T') chosen checkpoint $best (validation success $bestv)" >> $D/progress.log
prev=$(cat $D/chosen_checkpoint.txt 2>/dev/null)
if [ -n "$prev" ] && [ "$prev" != "$best" ]; then mkdir -p $D/eval/old_$prev; mv $D/eval/eval_heldout_f*.jsonl $D/eval/old_$prev/ 2>/dev/null; fi
echo $best > $D/chosen_checkpoint.txt
serve $D/train_run1/checkpoints/$best/pretrained_model 6011
for f in 1 2 3; do
  timeout $(left) nice -n 19 python3 vla/evaluate.py --floor $f --methods vla,expert,search --seeds 3 --port 6011 \
    --tag _heldout --out $D/eval >> $D/eval_heldout.log 2>&1
  echo "$(date '+%F %T') held-out floor $f done" >> $D/progress.log
done
kill $SPID
echo "$(date '+%F %T') VLA evaluation finished" >> $D/progress.log
