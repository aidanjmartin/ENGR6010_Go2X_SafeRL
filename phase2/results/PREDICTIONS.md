# Phase 2 predictions (fixed before the first study episode, 2026-12-09 09:25 CST)

These are the expected simulation success rates per level and method, from the method designs alone. This file is
not edited after the study starts; `REPORT.md` compares the results with it.

**What was seen before writing this.** Two render tests (OWLv2 detects the legged blue chair at 2 to 6 m with
scores 0.63 to 0.77, and the full phrase "a blue chair next to the red toolbox" boxes the red toolbox itself), and one
smoke test of all three methods on one held-out scene (`f3_350_s0_L3`): the deterministic method spun in place
(a bug in the shared approach code, fixed for all methods), the probabilistic method reached the decision limit,
and the learned method's Qwen3-VL-2B check answered "yes" for two overlapping distractor chairs with no toolbox in
view, then stopped at them. Everything after that smoke test was debugged on training rooms only. Nothing was tuned
on held-out rooms.

## Predicted success (simulation, 40 held-out rooms, 1 seed; L3 35 rooms)

| level | deterministic | probabilistic | learned | expected order |
| :--- | ---: | ---: | ---: | :--- |
| L0 easy (chair visible from the start) | 0.85 | 0.85 | 0.85 | level |
| L1 hidden | 0.60 | 0.65 | 0.70 | learned and probabilistic ahead of deterministic |
| L2 look-alikes + relation | 0.30 | 0.30 | 0.40 | learned ahead, by little |
| L3 hidden + look-alikes + relation | 0.20 | 0.20 | 0.30 | learned ahead, by little |

## Why

- **L0.** The chair is in the first frame, so search order does not matter. All three methods confirm it with two
  detections and use the same approach code; failures come from the approach (an obstacle near the chair, a lost
  box), which is the same for all. Expected spread: under 0.05.
- **L1.** The chair is out of the first view, mostly to the side (the camera sees 74.9 degrees). The deterministic
  method looks only from two points on the start heading (1.5 m and 3 m in), turning a full circle at each: it finds
  chairs visible from that line and misses chairs behind a cabinet or around a corner from it. The probabilistic
  method picks viewpoints over the whole search area but spends 14 decisions per viewpoint (walk, turn, 12 looks),
  so about 4 viewpoints fit in 60 decisions. The learned method spends about 3 decisions per subgoal and keeps
  detecting while it walks, so it covers more of the area per decision; its subgoal model sees a narrower,
  cropped image and a memory drawn from LiDAR, unlike its training, but grounding the subgoal on coverage
  candidates limits the damage.
- **L2.** Three identical blue chairs; only the toolbox tells the target apart. The deterministic and probabilistic
  methods pass the whole phrase to OWLv2, which scores every blue chair about the same and sometimes boxes the
  toolbox itself. They go to the first confirmed box (deterministic) or the strongest belief cluster
  (probabilistic). With one of three chairs right, and the toolbox approach sometimes ending within 0.65 m of the
  target (the target sits within 0.6 m of the toolbox), about 0.3 each, with many wrong-target stops. The learned
  method can reject a chair after the Qwen check, but a 2-billion-parameter model that says "yes" readily (seen
  once) rejects few distractors, so its edge is small.
- **L3.** L2's confusion plus L1's search: a distractor is visible from the start and the target is not, so every
  method meets a wrong chair first. The deterministic and probabilistic methods take it; the learned method
  continues only when Qwen says "no".
- **Wrong-target failures** should be near zero at L0 and L1 and the main failure at L2 and L3 for the
  deterministic and probabilistic methods; search failures (time or decision limit) should dominate L1.
