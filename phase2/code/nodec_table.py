"""Secondary analysis: the same seed-0 L1 and L3 scenes with and without the 60-decision limit (240 s only).

    ~/Go2X_Tello_Team/.venv/bin/python phase2/nodec_table.py
Writes building_sim/results/phase2/tables/nodec.md and summary_nodec.json. Paired over scenes that both runs
finished for the method; 95% intervals from 2,000 bootstrap resamples of rooms.
"""
import json
from collections import defaultdict

import numpy as np

from analyze import METHODS, ROOT, load, wilson


def main():
    A, B = load(ROOT / "runs"), load(ROOT / "runs_nodec")
    rng = np.random.default_rng(0)
    rows = ["| level | method | scenes | success, 60 decisions [95% CI] | success, no decision limit [95% CI] | "
            "difference [95% CI] | ends at the time limit without the decision limit |",
            "| :--- | :--- | ---: | :--- | :--- | :--- | ---: |"]
    S = {}
    for lv in ("L1", "L3"):
        for m in METHODS:
            keys = [k for k in B if k[1] == m and B[k]["level"] == lv and k in A]
            if not keys:
                continue
            a = [A[k]["outcome"] == "success" for k in keys]
            b = [B[k]["outcome"] == "success" for k in keys]
            rooms = defaultdict(list)
            for k, x, y in zip(keys, a, b):
                rooms[(A[k]["floor"], A[k]["room"])].append(y - x)
            R = list(rooms.values())
            boot = [np.mean(np.concatenate([R[i] for i in rng.integers(0, len(R), len(R))])) for _ in range(2000)]
            pa, la, ha = wilson(sum(a), len(a))
            pb, lb, hb = wilson(sum(b), len(b))
            d = float(np.mean(b) - np.mean(a))
            lo, hi = np.percentile(boot, [2.5, 97.5])
            tl = sum(B[k]["end_reason"] == "time limit" for k in keys)
            S[f"{lv} {m}"] = {"n": len(keys), "limit": pa, "nolimit": pb, "diff": d, "lo": float(lo), "hi": float(hi),
                              "time_limit": tl}
            rows.append(f"| {lv} | {m} | {len(keys)} | {pa:.2f} [{la:.2f}, {ha:.2f}] | {pb:.2f} [{lb:.2f}, {hb:.2f}] | "
                        f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {tl} |")
    (ROOT / "tables/nodec.md").write_text("\n".join(rows) + "\n")
    (ROOT / "summary_nodec.json").write_text(json.dumps(S, indent=1))
    print("\n".join(rows))


if __name__ == "__main__":
    main()
