"""Make the video of one real Go2 X run of real_dog_vla.py: the dog's camera with each decision on top.

    python final_exam/q2_vla/make_run_video.py ~/robot-team-data/vla_room/<time>_vla_room

Reads record/camera.mp4 and record/camera_frames.jsonl (each frame's arrival time), decisions.jsonl (each decision's
time on the same clock, time.monotonic_ns()) and inputs/step_NNN.jpg (the image the model received). Writes
run_video.mp4 in the run folder, at the camera's own frame timing (about 14 frames per second):

  - the camera frame, 960 x 540
  - top left: the step number, the chosen action and the four action scores of the latest decision
  - top right: the 320 x 240 image that decision was made from
  - bottom: the instruction, and at the end how the run ended (summary.json)
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # Phase 2: video_writer.py sits next to this file
from video_writer import H264Writer  # noqa: E402

ACTIONS = ["forward", "left", "right", "stop"]
W, H = 960, 540


def text(img, s, org, scale=0.7, color=(255, 255, 255)):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2 if scale >= 0.8 else 1, cv2.LINE_AA)


def banners(img):
    """Solid bands behind the text: text drawn over moving video smears in H.264 (motion compensation)."""
    img[:100, :560] = (25, 25, 25)
    img[H - 36:, :] = (25, 25, 25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run = Path(a.run).expanduser()
    header = json.loads((run / "header.json").read_text())
    decisions = [json.loads(line) for line in open(run / "decisions.jsonl")]
    summary = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
    frames = [json.loads(line) for line in open(run / "record" / "camera_frames.jsonl")]
    times = np.array([f["t_mono_ns"] for f in frames])
    dec_t = np.array([d["t_mono_ns"] for d in decisions]) if decisions else np.zeros(0)
    fps = (len(times) - 1) / max((times[-1] - times[0]) / 1e9, 1e-3) if len(times) > 1 else 14.0
    out = Path(a.out) if a.out else run / "run_video.mp4"
    vw = H264Writer(str(out), fps, (W, H), crf=20)
    cap = cv2.VideoCapture(str(run / "record" / "camera.mp4"))
    insets = {}
    last = None
    for k, t in enumerate(times):
        ok, frame = cap.read()
        if not ok:
            break
        img = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        banners(img)
        j = int(np.searchsorted(dec_t, t, side="right")) - 1
        if j >= 0:
            d = decisions[j]
            text(img, f"step {d['step'] + 1}: {d['action']}", (16, 34), 0.9)
            if "scores" in d:
                text(img, "scores  " + "   ".join(f"{a_[0]} {s:+.2f}" for a_, s in zip(ACTIONS, d["scores"])),
                     (16, 64), 0.55)
            elif "note" in d:
                text(img, d["note"], (16, 64), 0.55)
            if "moved_m" in d:
                text(img, f"walked {d['moved_m']:.2f} m ({d['result']})", (16, 90), 0.55)
            elif "turned_deg" in d:
                text(img, f"turned {d['turned_deg']:+.0f} deg ({d['result']})", (16, 90), 0.55)
            elif "result" in d:
                text(img, d["result"], (16, 90), 0.55)
            if d["step"] not in insets:
                p = run / "inputs" / f"step_{d['step']:03d}.jpg"
                insets[d["step"]] = cv2.imread(str(p)) if p.exists() else None
            inset = insets[d["step"]]
            if inset is not None:
                img[10:250, W - 330:W - 10] = inset
                cv2.rectangle(img, (W - 331, 9), (W - 9, 251), (255, 255, 255), 1)
                img[256:280, W - 331:W - 9] = (25, 25, 25)
                text(img, "model input" if "scores" in d else "detector input", (W - 322, 274), 0.5)
        else:
            text(img, "standing up", (16, 34), 0.9)
        text(img, header["instruction"], (16, H - 18), 0.6)
        vw.write(img)
        last = img
    if last is not None and summary:
        end = last.copy()
        end[H // 2 - 34:H // 2 + 14, :] = (25, 25, 25)
        text(end, f"END: {summary['end_reason']}, {summary['actions']} actions, {summary['duration_s']} s",
             (16, H // 2), 0.9, (80, 255, 80))
        for _ in range(int(fps * 3)):
            vw.write(end)
    vw.release()
    print(f"wrote {out}: {k + 1} frames at {fps:.1f} frames/s, {len(decisions)} decisions")


if __name__ == "__main__":
    main()
