# Final exam runbook

How the final exam work runs on basengd, how to check on it, and the real Go2 X session for Question 2.

## Overnight jobs (December 6 to 7, 2026)

`jobs/run_after_maple.sh` runs in tmux session `final-jobs` and takes the scripts in `jobs/queue/pending/` in name
order, one at a time. A failed job moves to `jobs/queue/failed/` and the queue goes on.

| order | job | what it does |
| :--- | :--- | :--- |
| 010 | `010_q1_dreamer_s0.sh` | DreamerV3 seed 0; `jobs/stop_at_steps.sh` (tmux `stop-s0`) ends it at the first checkpoint past 200,000 steps (about 205,000) |
| 015 | `015_q2_vla_videos.sh` | SmolVLA simulation videos of five held-out episodes (`q2_vla/videos/`) |
| 020 | `020_q1_eval_s0.sh` | 100 fixed scenes per family against two baselines, training plots, data export |
| 025 | `025_q1_render_videos.sh` | top-down videos of the evaluation rollouts (`q1_dreamerv3/results/s0/videos/`) |
| 030 | `030_q1_real_eval_s0.sh` | real walks to replay episodes; the agent on the two held-out walks |
| 040 | `040_q1_finetune_real.sh` | about 45,000 more steps with the nine other real walks in the replay buffer |
| 050 | `050_q1_eval_finetuned.sh` | the fine-tuned agent on the same scenes and held-out walks |
| 055 | `055_q1_render_videos_finetuned.sh` | its rollout videos |
| 098 | `098_commit_push.sh` | commits `final_exam/` and pushes the `final-exam` branch |
| 099 | `099_resume_maple.sh` | resumes the paused MAPLE training job |

Expected end: about 2 a.m. on December 7. Seed 0 trains at about 8 environment steps per second.

### MAPLE

MAPLE's job 137 (fold 1 of the full model, epoch 13 of 20) was paused on December 6 at 3:36 p.m. so these jobs
could use the GPU. Its training process and six data-loader workers were stopped with SIGSTOP (process IDs in
`jobs/maple_paused_pids.txt`). Only those processes were stopped, not the tmux pane's shell, because tmux sends
SIGCONT to a pane whose own process stops. The paused process keeps its 15.4 GB of GPU memory, which leaves about
4 GB for these jobs.

Job 099 resumes it. To resume it early:

```bash
kill -CONT $(cat ~/ENGR6010_Go2X_SafeRL/final_exam/jobs/maple_paused_pids.txt)
```

MAPLE's own queue runner then continues with jobs 138 and 139. Jobs 132, 133 and 134 failed on December 5 at
11 p.m. with CUDA out of memory (another process held 12 GB of the GPU) and need to be queued again in MAPLE.

### Checking on the jobs

```bash
cd ~/ENGR6010_Go2X_SafeRL/final_exam/jobs
tail runner.log                          # job starts and ends
ls queue/pending queue/running queue/done queue/failed
tail logs/<job>.log                      # one job's output
tail logs/stop_at_steps.log              # seed 0 checkpoints
tail -1 ../../runs/dreamer/go2_nav_s0/metrics.jsonl
```

## GitHub

`jobs/commit_push.sh` commits `final_exam/` to the `final-exam` branch from a separate worktree
(`~/ENGR6010_Go2X_SafeRL_final_exam`), so the working clone's branch and files stay as they are. It leaves out job
logs, queue state and files over 95 MB, and retries the push for 30 minutes when DNS fails.

On the Mac, `final_exam/` in the working clone is an untracked copy. Move it aside before checking out
`final-exam`, or git refuses to overwrite it.

## Real Go2 X session for Question 2 (December 7, evening)

On basengd, dog on its hotspot, someone at the dog with the handheld remote, the red chair in a room, the dog
outside the room's door facing in.

1. Start the policy server:

   ```bash
   cd ~/Go2X_Tello_Team/building_sim
   ~/venvs/vla/bin/python vla/policy_server.py ~/vla_data/train_run1/checkpoints/009000/pretrained_model --port 6011
   ```

   It needs about 2 GB of GPU memory. With MAPLE running (15.4 GB), other GPU jobs at the same time can push MAPLE
   out of memory.

2. Shadow run, with the real link and camera, a simulated body, and no motion sent:

   ```bash
   cd ~/Go2X_Tello_Team && source .venv/bin/activate
   python ~/ENGR6010_Go2X_SafeRL/final_exam/q2_vla/real_dog_vla.py --hardware --dog shadow-ap
   ```

   Check `inputs/step_NNN.jpg` (what the model sees) and `decisions.jsonl` (what it chose) in the run folder under
   `~/robot-team-data/vla_room/`.

3. Real run:

   ```bash
   python ~/ENGR6010_Go2X_SafeRL/final_exam/q2_vla/real_dog_vla.py --hardware --dog wireless-ap
   ```

   Any key in the terminal stops the dog. Forward steps are at most 0.75 m at 0.3 m/s and stop short of LiDAR
   obstacles; turns are 30 degrees at 1.2 rad/s; at most 60 actions or 240 s. Add `--real-hfov <degrees>` once the
   Go2 camera's horizontal field of view is known, so the image matches the simulated 90 degree view.

4. Video of each run:

   ```bash
   python ~/ENGR6010_Go2X_SafeRL/final_exam/q2_vla/make_run_video.py ~/robot-team-data/vla_room/<run folder>
   ```

On a mock dog fed with recorded Go2 camera video, forward steps came out at 0.76 m for 0.75 m and turns at 34
degrees for 30; the real dog's response will differ.

## Still to do

- The Word document with charts and the Question 1 conceptual answers, once the overnight results are in.
- The YouTube video: simulation (Question 1 rollout videos, Question 2 videos) and the real dog (the Stage 3 walk
  playback videos for Question 1, the Question 2 run videos). Its link goes in `README.md`.
- Submission on Canvas by December 10, 11:30 p.m.
