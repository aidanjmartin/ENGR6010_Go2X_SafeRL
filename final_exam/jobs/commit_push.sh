#!/bin/bash
# Commit final_exam/ to the final-exam branch on GitHub without touching the working clone's branch or files.
# A separate git worktree (../ENGR6010_Go2X_SafeRL_final_exam) holds the branch; final_exam/ is copied into it,
# without job logs, queue state, or any file over 95 MB (GitHub refuses files over 100 MB), then committed and
# pushed with the gh login. DNS on basengd drops out at times, so the push retries for up to 30 minutes.
#
#   bash final_exam/jobs/commit_push.sh "commit message"
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
WT=$(dirname "$REPO")/ENGR6010_Go2X_SafeRL_final_exam
BRANCH=final-exam
MSG=${1:-"Final exam: results"}
cd "$REPO"
if [ ! -d "$WT/.git" ] && [ ! -f "$WT/.git" ]; then
  git fetch -q origin "$BRANCH" 2>/dev/null
  if git show-ref -q "refs/remotes/origin/$BRANCH"; then
    git worktree add -q "$WT" -B "$BRANCH" "origin/$BRANCH"
  else
    git worktree add -q "$WT" -b "$BRANCH" HEAD
  fi
fi
rsync -a --delete --max-size=95m \
  --exclude 'jobs/logs/' --exclude 'jobs/queue/' --exclude 'jobs/runner.log' --exclude 'jobs/setup.log' \
  --exclude 'jobs/maple_paused_pids.txt' --exclude '.realcheck*' --exclude '__pycache__/' \
  "$REPO/final_exam/" "$WT/final_exam/"
cd "$WT"
git add -A final_exam
if git diff --cached --quiet; then
  echo "nothing new to commit"
else
  git commit -q -m "$MSG" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01YQqgxDaPQUesseA6nzstfy"
  echo "committed: $(git log --oneline -1)"
fi
for i in $(seq 1 30); do
  if git -c credential.helper='!gh auth git-credential' push -q origin "$BRANCH" 2>&1; then
    echo "pushed $BRANCH: $(git rev-parse --short HEAD)"
    exit 0
  fi
  sleep 60
done
echo "push failed after 30 tries"
exit 1
