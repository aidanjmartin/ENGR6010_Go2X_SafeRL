#!/bin/bash
# Resume MAPLE after the final exam GPU jobs. MAPLE's running training job (its Python process and data-loader
# workers, listed in maple_paused_pids.txt when they were paused) was frozen with SIGSTOP; SIGCONT continues it
# exactly where it stopped, and MAPLE's own queue runner then goes on with its pending jobs. Only the training
# processes were stopped, not the tmux pane's shell: tmux resumes a stopped pane process group on its own.
# Runs last in the queue, whether or not the jobs before it succeeded.
HERE=$(cd "$(dirname "$0")/../.." && pwd)
PIDS=$(cat "$HERE/maple_paused_pids.txt")
for p in $PIDS; do kill -CONT "$p" 2>/dev/null && echo "resumed $p"; done
sleep 2
ps -o pid,stat,etime,cmd -p "$(echo $PIDS | tr ' ' ,)" | cut -c1-100
