#!/bin/bash
# Copy the Phase 2 code and results documents into the phase2 worktree (branch aidan/phase2-harder-search) and
# commit there; the main checkout (aidan/stage3-hardware and its uncommitted changes) is not touched.
#   sync_commit.sh "message"
set -e
SRC=/home/electronics/Go2X_Tello_Team
WT=/home/electronics/Go2X_Tello_Team_phase2wt
R=building_sim/results/phase2
mkdir -p $WT/phase2 $WT/$R
rsync -a --exclude __pycache__ $SRC/phase2/ $WT/phase2/
rsync -a --exclude runs --exclude runs_train --exclude runs_smoke --exclude mock_runs --exclude work --exclude logs $SRC/$R/ $WT/$R/
mkdir -p $WT/$R/episode_results && rsync -a --delete $SRC/$R/runs/results/ $WT/$R/episode_results/
for d in runs_nodec runs_guardcheck; do
  [ -d $SRC/$R/$d/results ] && mkdir -p $WT/$R/episode_results_${d#runs_} && rsync -a --delete $SRC/$R/$d/results/ $WT/$R/episode_results_${d#runs_}/
done
mkdir -p $WT/$R/work && cp $SRC/$R/work/gpu_guard.sh.orig $WT/$R/work/ 2>/dev/null || true
cd $WT && git add phase2 $R && git commit -q -m "$1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && git log --oneline -1
