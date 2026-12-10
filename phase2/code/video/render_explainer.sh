#!/bin/bash
# Render the Phase 2 explainer project with Kdenlive's own engine (melt from the Kdenlive AppImage).
# Usage: render_explainer.sh [in out]   (frames, for a test segment)
set -e
T=$HOME/robot-team-data/tools/kdenlive/squashfs-root
this_dir=$T
source "$T/apprun-hooks/craft-runenv-hook.sh"
source "$T/apprun-hooks/linuxdeploy-plugin-qt-hook.sh"
export QT_QPA_PLATFORM=offscreen
K=$HOME/robot-team-videos/phase2/kdenlive
OUT=$HOME/robot-team-videos/phase2/Phase2_explainer.mp4
SEG=""
if [ -n "$1" ]; then SEG="in=$1 out=$2"; OUT=$HOME/robot-team-videos/phase2/test_$1.mp4; fi
TMP=${OUT%.mp4}.part.mp4
"$T/usr/bin/melt" -quiet -profile atsc_1080p_30 "$K/phase2_explainer.mlt" $SEG -consumer avformat:"$TMP" \
  vcodec=libx264 crf=18 preset=veryfast pix_fmt=yuv420p r=30 an=1 real_time=-12 threads=12 progressive=1
mv "$TMP" "$OUT"
echo "rendered $OUT"
