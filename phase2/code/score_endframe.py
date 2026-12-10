"""End-of-run check from the dog's own sensors: where did the dog stop relative to the object the instruction names?

The methods never see this check. It runs OWLv2 (held-out queries: the named object's, plus every other prop class
as a competing query so each box takes its best label) on the run's last
camera frame, takes the nearest box of the named object (lowest bottom edge), and measures the range to it with the run's
last LiDAR map (points 0.05 to 1.0 m above the floor within 3 degrees of that bearing; the 10th-percentile range).
The gap is the distance from the body front (0.35 m ahead of the body center) to that point. Success needs the
named object in the last frame and a gap of at most 0.65 m, the Phase 2 rule.

For a relation instruction ("the chair next to the trash can"), the target is the chair box whose center is nearest
the relation object's box center in the image; when the relation object is not in the frame, the check reports that
the target cannot be confirmed (not a success).

    python phase2/score_endframe.py <run folder> [<run folder> ...]
Writes <run>/score_endframe.json and <run>/endframe_check.jpg.
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

F_PX, CX, CY, CAM_H, CAM_AHEAD, BODY_FRONT, SUCCESS_M, MIN_SCORE = 835.0, 640.0, 360.0, 0.35, 0.30, 0.35, 0.65, 0.12

# instruction words -> held-out OWLv2 query for the named object (and the relation object, if any)
CLASSES = [("trash can", "a grey trash can"), ("red box", "a red toolbox"), ("toolbox", "a red toolbox"),
           ("fell over", "a chair lying on its side"), ("table", "a table"), ("bathroom door", "a door"),
           ("door", "a door"), ("chair", "a blue chair"), ("chauir", "a chair")]


DISTRACTORS = ["a blue chair", "a red toolbox", "a grey trash can", "a table", "a door", "a chair lying on its side"]


def queries_for(instr):
    t = instr.lower()
    rel = None
    for word in ("next to the", "beside the", "near the", "by the"):
        if word in t:
            head, tail = t.split(word, 1)
            rel = next((q for k, q in CLASSES if k in tail.split(",")[0]), None)
            t = head
            break
    if "on the table" in t:                       # "the chair that's on the table": it rests on the table, so the
        return "a table", None                    # table's position is the target's (the chair is above the LiDAR band)
    target = next((q for k, q in CLASSES if k in t), None)
    return target, rel


def last_frame(run):
    import imageio.v3 as iio
    fr = None
    for fr in iio.imiter(run / "record" / "camera.mp4", plugin="pyav"):
        pass
    return fr


def lidar_range(run, box):
    """Range from the body front to the object in the box: LiDAR returns inside the box's bearing span whose range
    agrees with the box's bottom edge on a flat floor (camera about CAM_H above the floor, level), so a nearer object
    in front of the target or the wall behind it is not taken for it."""
    z = np.load(run / "lidar_last.npz")
    pts, (px, py, pyaw, pz) = z["pts"], z["pose_xyyawz"]
    floor = pz - 0.40
    pts = pts[(pts[:, 2] > floor + 0.05) & (pts[:, 2] < floor + 1.0)]
    cam = np.array([px + CAM_AHEAD * math.cos(pyaw), py + CAM_AHEAD * math.sin(pyaw)])
    d = pts[:, :2] - cam
    ang = np.arctan2(d[:, 1], d[:, 0]) - pyaw
    ang = (ang + np.pi) % (2 * np.pi) - np.pi
    r = np.hypot(d[:, 0], d[:, 1])
    u0, u1 = box[0] + 0.2 * (box[2] - box[0]), box[2] - 0.2 * (box[2] - box[0])
    a_hi, a_lo = math.atan2(CX - u0, F_PX), math.atan2(CX - u1, F_PX)
    vb = box[3]
    if vb >= 700:                                   # bottom cut off by the frame: the object is close
        lo, hi = 0.0, 1.3
    else:
        est = CAM_H * F_PX / max(vb - CY, 5.0)
        lo, hi = 0.5 * est, 1.7 * est
    sel = (ang >= a_lo - 0.02) & (ang <= a_hi + 0.02) & (r > 0.05) & (r >= lo) & (r <= hi) & (r < 4.0)
    if sel.sum() < 3:
        return None
    hit = pts[sel][np.argsort(r[sel])[max(0, int(0.1 * sel.sum()) - 1)]]
    front = np.array([px + BODY_FRONT * math.cos(pyaw), py + BODY_FRONT * math.sin(pyaw)])
    return round(float(np.hypot(*(hit[:2] - front))), 2)


def check(run, det):
    run = Path(run)
    h = json.load(open(run / "header.json"))
    instr = h.get("typed_instruction") or h.get("instruction", "")
    target, rel = queries_for(instr)
    res = {"run": run.name, "instruction": instr, "target_query": target, "relation_query": rel}
    if not (run / "record" / "camera.mp4").exists() or not (run / "lidar_last.npz").exists():
        res.update(success=None, note="no camera or LiDAR record (the run did not start)")
        (run / "score_endframe.json").write_text(json.dumps(res, indent=1))
        return res
    img = last_frame(run)
    qs = [q for q in (target, rel) if q]
    qs += [q for q in DISTRACTORS if q not in qs]  # every prop class competes, so each box gets its best label
    boxes, scores, labels = det.detect(img, qs)
    boxes, scores, labels = np.asarray(boxes, float), np.asarray(scores, float), np.asarray(labels, int)
    keep = scores >= MIN_SCORE
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    tb = [(b, s) for b, s, l in zip(boxes, scores, labels) if qs[l] == target]
    rb = [(b, s) for b, s, l in zip(boxes, scores, labels) if rel and qs[l] == rel]
    pick = None
    if tb:
        if rel:
            if rb:
                rc = max(rb, key=lambda x: x[1])[0]
                rc = ((rc[0] + rc[2]) / 2, (rc[1] + rc[3]) / 2)
                pick = min(tb, key=lambda x: math.hypot((x[0][0] + x[0][2]) / 2 - rc[0], (x[0][1] + x[0][3]) / 2 - rc[1]))
        else:
            pick = max(tb, key=lambda x: (x[0][3], x[1]))     # the nearest instance (lowest bottom edge)
    vis = img[:, :, ::-1].copy()
    for b, s in rb:
        cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 160, 0), 2)
    for b, s in tb:
        cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 200, 255), 2)
    gap, bearing = None, None
    if pick is not None:
        b = pick[0]
        # bearing of the box's lower-middle part (the object's body, not its top edge)
        u = (b[0] + b[2]) / 2
        bearing = math.atan2(CX - u, F_PX)
        gap = lidar_range(run, b)
        cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 4)
    if pick is None:
        verdict = "target not confirmed in the last frame"
    elif gap is None:
        verdict = "target in view, no LiDAR return within 4 m on its bearing"
    else:
        verdict = f"target {gap:.2f} m from the body front"
    success = bool(pick is not None and gap is not None and gap <= SUCCESS_M)
    cv2.putText(vis, verdict, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0) if success else (0, 0, 255), 2)
    cv2.imwrite(str(run / "endframe_check.jpg"), vis)
    res.update(target_score=None if pick is None else round(float(pick[1]), 3),
               bearing_deg=None if bearing is None else round(math.degrees(bearing), 1),
               gap_lidar_m=gap, success=success, verdict=verdict,
               n_target_boxes=len(tb), n_relation_boxes=len(rb))
    (run / "score_endframe.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from perception.pins import OwlPinner
    det = OwlPinner().det
    for r in sys.argv[1:]:
        print(json.dumps(check(r, det)))


if __name__ == "__main__":
    main()
