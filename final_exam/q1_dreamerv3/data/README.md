# DreamerV3 training data (Go2 X navigation, simulation)

Collected by `train_dreamer.py --configs go2_nav` in run `go2_nav_s0`.

| set | episodes | steps | success | collision | timeout |
|---|---|---|---|---|---|
| all | 1266 | 205288 | 771 | 493 | 2 |
| prefill | 25 | 5018 | 0 | 24 | 1 |
| policy_sample | 1241 | 200270 | 771 | 469 | 1 |

- `prefill/`: every episode from the random warm-up (uniform random velocity commands), before any learning.
- `policy_sample/`: evenly spaced episodes collected later by the learning agent (closed-loop exploration).
  The full replay buffer stays on basengd; the `all` row counts it.

Each `.npz` is one episode, one row per 0.05 s step (the file name ends in steps + 1):

| array | shape | meaning |
|---|---|---|
| `lidar` | (T, 32) | 2D LiDAR ranges / 4 m, with the training noise and dropouts |
| `goal` | (T, 3) | goal distance / 11.3 m, cos and sin of the body-frame goal bearing |
| `proprio` | (T, 6) | body velocity / limits (0.5 m/s, 0.3 m/s, 0.8 rad/s), previous normalized action |
| `action` | (T, 3) | normalized (vx, vy, wz) command taken at that step, in [-1, 1] |
| `reward` | (T,) | reward received on arriving at that step |
| `is_first`, `is_terminal` | (T,) | episode start; success or collision end |
| `discount` | (T,) | 0 after a terminal step, else 1 |
| `logprob` | (T,) | log-probability of the action under the policy that took it |
| `log_success`, `log_collision` | (T,) | 1 on the step that ended the episode that way (logging only) |
| `image` | (T, 8, 8, 3) | all zeros: a placeholder dreamerv3-torch requires; not used by the model |
