"""One 1920x1080 clip per real run, in its method's look (phase2/style.py): a header in the method's color and
pattern with its marker, the run's camera + digital twin video (twin_video.mp4) framed in that color, and an end card
that says how the run ended and why (outcome from real_labels.csv).

    python phase2/brand_clips.py [--out ~/robot-team-data/phase2/clips] [run folder names ...]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style  # noqa: E402

W, H, FPS = 1920, 1080, 14
DATA = Path.home() / "robot-team-data/phase2"
LABELS = HERE.parent / "building_sim/results/phase2/real_labels.csv"
DESC = {"deterministic": "fixed scan points, full turns, first detection confirmed twice",
        "probabilistic": "belief map, next view by expected detections, pin at 0.9 of the mass",
        "learned": "SmolVLA subgoals on camera + LiDAR memory, Qwen3-VL-2B relation check"}
VERDICT = {"success": "SUCCESS", "wrong target": "WRONG TARGET", "blocked": "BLOCKED",
           "search failure": "SEARCH FAILURE", "software failure": "SOFTWARE FAILURE",
           "connection failure": "CONNECTION FAILURE"}
FONT = cv2.FONT_HERSHEY_DUPLEX


def put(img, s, org, scale, color=(255, 255, 255), th=2):
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, th, cv2.LINE_AA)


def glyph(img, m, c, r, color=(255, 255, 255)):
    x, y = c
    if style.MARKER[m] == "s":
        cv2.rectangle(img, (x - r, y - r), (x + r, y + r), color, -1)
    elif style.MARKER[m] == "o":
        cv2.circle(img, (x, y), r, color, -1, cv2.LINE_AA)
    else:
        pts = np.array([[x, y - r], [x - r, y + r], [x + r, y + r]], np.int32)
        cv2.fillPoly(img, [pts], color, cv2.LINE_AA)
    cv2.putText(img, "", (0, 0), FONT, 1, color)


def pattern(img, m, y0, y1):
    """The figure hatch of the method, drawn faintly across the header band."""
    col = tuple(min(255, int(v * 0.75)) for v in style.BGR[m])
    if m == "deterministic":
        for x in range(-H, W, 28):
            cv2.line(img, (x, y1), (x + (y1 - y0), y0), col, 3, cv2.LINE_AA)
    elif m == "probabilistic":
        for y in range(y0 + 10, y1, 22):
            for x in range(10 + (y // 22 % 2) * 11, W, 22):
                cv2.circle(img, (x, y), 3, col, -1, cv2.LINE_AA)
    else:
        for x in range(-H, W, 34):
            cv2.line(img, (x, y1), (x + (y1 - y0), y0), col, 2, cv2.LINE_AA)
            cv2.line(img, (x, y0), (x + (y1 - y0), y1), col, 2, cv2.LINE_AA)


def header(m, lab, instr, run):
    top = np.zeros((H, W, 3), np.uint8)
    top[:] = (24, 24, 24)
    top[:150] = style.BGR[m]
    pattern(top, m, 0, 150)
    cv2.rectangle(top, (20, 18), (W - 20, 132), (0, 0, 0), -1)
    cv2.rectangle(top, (20, 18), (W - 20, 132), style.BGR[m], 4)
    glyph(top, m, (75, 75), 30, style.BGR[m])
    put(top, style.LABEL[m].upper() + " METHOD", (125, 70), 1.35, style.BGR[m], 3)
    put(top, DESC[m], (125, 115), 0.8, (235, 235, 235), 1)
    put(top, run[:16].replace("T", " ") + " UTC", (W - 420, 70), 0.8, (200, 200, 200), 1)
    put(top, f"real Go2 X run, {lab['instruction_kind']} instruction", (W - 560, 115), 0.75, (200, 200, 200), 1)
    put(top, 'typed: "' + instr[:90] + '"', (40, H - 30), 0.95, (255, 255, 255), 2)
    return top


def wrap(s, n):
    words, lines, cur = s.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > n:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    return lines + [cur] if cur else lines


def end_card(last, m, lab):
    img = (last.astype(np.float32) * 0.35).astype(np.uint8)
    oc = style.OUTCOME_BGR[lab["outcome"]]
    cv2.rectangle(img, (160, 330), (W - 160, 830), (15, 15, 15), -1)
    cv2.rectangle(img, (160, 330), (W - 160, 830), style.BGR[m], 8)
    glyph(img, m, (250, 430), 42, style.BGR[m])
    put(img, VERDICT[lab["outcome"]], (320, 460), 2.6, oc, 6)
    put(img, "stopped near: " + lab["stopped_near"], (230, 560), 1.0, (240, 240, 240), 2)
    for i, line in enumerate(wrap(lab["notes"], 85)[:4]):
        put(img, line, (230, 620 + 50 * i), 0.85, (210, 210, 210), 1)
    put(img, style.LABEL[m] + " method", (W - 560, 400), 1.0, style.BGR[m], 2)
    return img


class Writer:
    """Raw BGR frames into ffmpeg (libx264, yuv420p)."""

    def __init__(self, path):
        import subprocess
        import imageio_ffmpeg
        self.p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
                                   "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                                   "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", str(path)],
                                  stdin=subprocess.PIPE)

    def write_frame(self, rgb):
        self.p.stdin.write(np.ascontiguousarray(rgb[:, :, ::-1]).tobytes())

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.p.stdin.close()
        self.p.wait()


def make(run, lab, out):
    import imageio.v3 as iio
    m = run.rsplit("_", 1)[1]
    rd = DATA / run
    h = json.load(open(rd / "header.json"))
    instr = h.get("typed_instruction") or h.get("instruction", "")
    base = header(m, lab, instr, run)
    src = rd / "twin_video.mp4"
    out.mkdir(parents=True, exist_ok=True)
    dst = out / f"{run}_clip.mp4"
    frames = []
    if src.exists():
        frames = iio.imiter(src, plugin="pyav")
    with Writer(dst) as f:
        last = None
        n = 0
        for fr in frames:
            fr = fr[:, :, ::-1]
            vw = 1760
            vh = int(fr.shape[0] * vw / fr.shape[1])
            vh = min(vh, 820)
            vw = int(fr.shape[1] * vh / fr.shape[0])
            img = base.copy()
            x0, y0 = (W - vw) // 2, 165
            img[y0:y0 + vh, x0:x0 + vw] = cv2.resize(fr, (vw, vh), interpolation=cv2.INTER_AREA)
            cv2.rectangle(img, (x0 - 5, y0 - 5), (x0 + vw + 5, y0 + vh + 5), style.BGR[m], 6)
            last = img
            f.write_frame(np.ascontiguousarray(img[:, :, ::-1]))
            n += 1
        if last is None:                                # the run never started: a title and the end card only
            last = base.copy()
            put(last, "no camera record: the run did not start", (500, 560), 1.2, (200, 200, 200), 2)
            for _ in range(FPS * 2):
                f.write_frame(np.ascontiguousarray(last[:, :, ::-1]))
        card = end_card(last, m, lab)
        for _ in range(int(FPS * 3.5)):
            f.write_frame(np.ascontiguousarray(card[:, :, ::-1]))
    cv2.imwrite(str(out / f"{run}_card.jpg"), card)
    return dst, n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--out", default=str(DATA / "clips"))
    a = ap.parse_args()
    labs = {r["run_folder"]: r for r in csv.DictReader(open(LABELS))}
    for run in a.runs or list(labs):
        dst, n = make(run, labs[run], Path(a.out))
        print(dst, n, "frames", flush=True)


if __name__ == "__main__":
    main()
