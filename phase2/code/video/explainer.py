"""The Phase 2 explainer video (YouTube, 1920x1080, 30 frames/s), edited as a Kdenlive project.

Scenes with animated text are drawn here (PIL, the house style of ~/robot-team-videos/src/engine.py); figure slides
are Kdenlive compositions (background on V1, the figure on V2 with a qtblend push-in, a Kdenlive title on V3); the
real runs are excerpts of the per-run clips (phase2/brand_clips.py). The project (kdenlive/phase2_explainer.kdenlive)
opens in Kdenlive; the render uses Kdenlive's own engine (melt from the Kdenlive AppImage).

Every number on screen comes from the paper (building_sim/results/phase2/paper) and its source files.
Method colors and markers follow phase2/style.py. Runs whose camera shows people are not used.

    python phase2/video/explainer.py            # scenes, excerpts, project
    phase2/video/render_explainer.sh            # render with melt
"""
import math
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

HOME = Path.home()
sys.path.insert(0, str(HOME / "robot-team-videos/src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine as E  # noqa: E402
import kd_build as K  # noqa: E402
import style  # noqa: E402

FPS, W, H = 30, 1920, 1080
OUT = HOME / "robot-team-videos/phase2"
CLIPS = OUT / "clips"
FIG = HOME / "Go2X_Tello_Team/building_sim/results/phase2/figures"
PFIG = HOME / "Go2X_Tello_Team/building_sim/results/phase2/paper/figs"
RUNCLIPS = HOME / "robot-team-data/phase2/clips"
MIX = 12
COL = {m: tuple(int(style.COLOR[m][i:i + 2], 16) for i in (1, 3, 5)) for m in style.METHODS}
EYEBROW = (190, 198, 210)


# ------------------------------------------------------------------------------------------- drawing helpers
def eyebrow_head(base, t, eb, head, t0=0.0, y0=58, color=EYEBROW):
    a = E.fade(t, t0, 0.5)
    dy = (1 - a) * 18
    E.put_center(base, E.text_layer(eb.upper(), E.font("SemiBold", 28), color, spacing=7), W // 2, y0, a, dy)
    E.put_center(base, E.text_layer(head, E.font("Bold", 62), E.WHITE), W // 2, y0 + 42, a, dy)


def glyph(d, m, cx, cy, r, fill):
    if style.MARKER[m] == "s":
        d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=(0, 0, 0), width=2)
    elif style.MARKER[m] == "o":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=(0, 0, 0), width=2)
    else:
        d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=fill, outline=(0, 0, 0))


def pattern(layer, m, box, a):
    """The method's figure hatch, faint, inside box."""
    x0, y0, x1, y1 = box
    d = ImageDraw.Draw(layer)
    c = COL[m] + (int(70 * a),)
    if m == "deterministic":
        for x in range(x0 - (y1 - y0), x1, 26):
            d.line([(x, y1), (x + (y1 - y0), y0)], fill=c, width=3)
    elif m == "probabilistic":
        for y in range(y0 + 12, y1, 24):
            for x in range(x0 + 12 + (y // 24 % 2) * 12, x1, 24):
                d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=c)
    else:
        for x in range(x0 - (y1 - y0), x1, 34):
            d.line([(x, y1), (x + (y1 - y0), y0)], fill=c, width=2)
            d.line([(x, y0), (x + (y1 - y0), y1)], fill=c, width=2)
    m_ = Image.new("L", layer.size, 0)
    ImageDraw.Draw(m_).rectangle(box, fill=255)
    return m_


def card(base, box, a=1.0, edge=E.EDGE, fill=E.CARD, width=2):
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(lay).rounded_rectangle(box, 18, fill=fill + (int(235 * a),), outline=edge + (int(255 * a),),
                                          width=width)
    base.alpha_composite(lay)


def text(base, s, x, y, size, color=E.WHITE, weight="Regular", a=1.0):
    E.over(base, E.text_layer(s, E.font(weight, size), color), a, (x, y))


def wrap(s, f, width):
    words, lines, cur = s.split(), [], ""
    for w_ in words:
        if f.getlength((cur + " " + w_).strip()) > width:
            lines.append(cur)
            cur = w_
        else:
            cur = (cur + " " + w_).strip()
    return lines + ([cur] if cur else [])


# ------------------------------------------------------------------------------------------- scenes
def s_hook(t):
    b = E.canvas()
    instr = "Find the blue chair next to the red toolbox and stop in front of it."
    card(b, (210, 330, 1710, 610))
    text(b, "TYPED INSTRUCTION", 260, 365, 24, EYEBROW, "SemiBold")
    n = int(len(instr) * E.clamp((t - 0.4) / 3.2))
    f = E.font("Medium", 46)
    lines = wrap(instr[:n], f, 1380)
    for i, ln in enumerate(lines):
        text(b, ln, 260, 420 + 62 * i, 46, E.WHITE, "Medium")
    if int(t * 2) % 2 == 0 and n < len(instr):
        lx = 260 + (f.getlength(lines[-1]) if lines else 0) + 4
        ImageDraw.Draw(b).rectangle([lx, 425 + 62 * (len(lines) - 1), lx + 4, 470 + 62 * (len(lines) - 1)],
                                    fill=E.WHITE)
    a = E.fade(t, 4.0, 0.6)
    E.put_center(b, E.text_layer("Three ways to search. One quadruped robot. Which one finds the right chair?",
                                 E.font("Regular", 34), (205, 210, 218)), W // 2, 690, a)
    return b


def s_title(t):
    b = E.canvas()
    a = E.fade(t, 0.1, 0.7)
    E.put_center(b, E.text_layer("Finding a Named Object", E.font("Bold", 84), E.WHITE), W // 2, 330, a)
    E.put_center(b, E.text_layer("with a Legged Robot", E.font("Light", 84), (210, 214, 220)), W // 2, 430, a)
    d = ImageDraw.Draw(b)
    for i, m in enumerate(style.METHODS):
        aa = E.fade(t, 0.8 + 0.25 * i, 0.5)
        cx = W // 2 - 420 + i * 420
        lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        glyph(ImageDraw.Draw(lay), m, cx - 110, 600, 16, COL[m] + (255,))
        E.over(b, lay, aa)
        E.over(b, E.text_layer(style.LABEL[m], E.font("SemiBold", 38), COL[m]), aa, (cx - 80, 578))
    del d
    E.put_center(b, E.text_layer("AIDAN J. MARTIN  ·  MIDDLE TENNESSEE STATE UNIVERSITY  ·  ENGR 6010",
                                 E.font("Medium", 22), E.DIM, spacing=3), W // 2, 740, E.fade(t, 1.6, 0.6))
    return b


def s_difficulty(t):
    b = E.canvas()
    eyebrow_head(b, t, "The task, made harder step by step", "Four levels in the same rooms")
    rows = [("L0  easy", "One blue chair, visible from the start"),
            ("L1  hidden", "The chair is hidden behind a table or cabinet"),
            ("L2  look-alikes + relation", "Three blue chairs; the target stands next to a red toolbox"),
            ("L3  both", "Target and toolbox hidden, a look-alike in view")]
    for i, (k, v) in enumerate(rows):
        a = E.fade(t, 0.6 + 0.55 * i, 0.5)
        y = 270 + 160 * i
        card(b, (240, y, 1680, y + 130), a)
        text(b, k, 290, y + 38, 40, E.WHITE, "Bold", a)
        text(b, v, 800, y + 45, 32, (205, 210, 218), "Regular", a)
    E.caption(b, t, "Success: the front of the dog stops within 0.65 m of the target. Limits: 240 s and 60 decisions.",
              t0=2.6, color=E.MUTED, size=26)
    return b


METHOD_TEXT = {
    "deterministic": ("A fixed plan", ["Walks to scan points 1.5 m and 3.0 m ahead",
                                       "Turns a full circle in 12 steps at each point",
                                       "Takes the first detection that the next frame confirms"]),
    "probabilistic": ("A belief over where the target is", ["Keeps a probability map of the target's position",
                                                            "Bayes' rule after every look, with the measured detector model",
                                                            "Next view: most expected detections per second; pin at 0.9 of the mass"]),
    "learned": ("Trained models choose and check", ["SmolVLA (450M parameters) picks the next viewpoint",
                                                     "Fine-tuned in simulation: 2,320 expert episodes, 6,000 steps",
                                                     "Qwen3-VL-2B answers: is this the chair next to the toolbox?"]),
}


def s_method(m):
    def draw(t):
        b = E.canvas()
        a = E.fade(t, 0.0, 0.5)
        lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        msk = pattern(lay, m, (0, 0, W, 200), a)
        b.paste(lay, (0, 0), Image.composite(lay.getchannel("A"), Image.new("L", (W, H), 0), msk))
        card(b, (200, 250, 1720, 900), a, edge=COL[m], width=5)
        lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        glyph(ImageDraw.Draw(lay), m, 300, 350, 38, COL[m] + (255,))
        E.over(b, lay, a)
        text(b, style.LABEL[m].upper() + " SEARCH", 370, 312, 60, COL[m], "Bold", a)
        sub, bullets = METHOD_TEXT[m]
        text(b, sub, 370, 392, 34, (215, 220, 226), "Regular", a)
        for i, s in enumerate(bullets):
            aa = E.fade(t, 0.9 + 0.7 * i, 0.5)
            lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            glyph(ImageDraw.Draw(lay), m, 300, 532 + 110 * i, 12, COL[m] + (255,))
            E.over(b, lay, aa)
            text(b, s, 340, 510 + 110 * i, 40, E.WHITE, "Medium", aa)
        E.caption(b, t, "All three use the OWLv2 open-vocabulary detector and the same approach and safety stop.",
                  t0=2.0, color=E.MUTED, size=26)
        return b
    return draw


def s_study(t):
    b = E.canvas()
    eyebrow_head(b, t, "Simulation study", "A fair, paired comparison")
    tiles = [("38", "held-out rooms of a campus building, never used in training"),
             ("1,938", "episodes: every method meets exactly the same scenes"),
             ("12", "success rates predicted in writing before the first episode"),
             ("1", "decision code for the simulation and the real dog")]
    for i, (big, small) in enumerate(tiles):
        a = E.fade(t, 0.5 + 0.5 * i, 0.5)
        x = 140 + 420 * i
        card(b, (x, 330, x + 380, 760), a)
        E.put_center(b, E.text_layer(big, E.font("Bold", 110), E.WHITE), x + 190, 400, a)
        f = E.font("Regular", 30)
        for j, ln in enumerate(wrap(small, f, 320)):
            E.put_center(b, E.text_layer(ln, f, (205, 210, 218)), x + 190, 570 + 42 * j, a)
    E.caption(b, t, "Gazebo renders, a motion model fitted to the Go2 X, simulated LiDAR, and the real models on the rendered frames.",
              t0=2.4, color=E.MUTED, size=26)
    return b


def s_section(eb, head, sub):
    def draw(t):
        b = E.canvas()
        a = E.fade(t, 0.1, 0.6)
        E.put_center(b, E.text_layer(eb.upper(), E.font("SemiBold", 30), EYEBROW, spacing=8), W // 2, 400, a)
        E.put_center(b, E.text_layer(head, E.font("Bold", 76), E.WHITE), W // 2, 450, a)
        E.put_center(b, E.text_layer(sub, E.font("Regular", 34), (205, 210, 218)), W // 2, 570, E.fade(t, 0.7, 0.6))
        return b
    return draw


def s_takeaways(t):
    b = E.canvas()
    eyebrow_head(b, t, "What we learned", "Three takeaways")
    rows = [("Easy and hidden targets: all three methods tie.",
             "The learned method is fastest: median 8.2 s at L1, against 20.2 s and 41.0 s."),
            ("Look-alikes and a relation: a small VLM says yes too often.",
             "Qwen3-VL-2B accepted 172 of 218 look-alike chairs at L3; no method reads the relation."),
            ("The real robot adds its own failures.",
             "Blocked approaches (8 runs) and wrong-target stops (4 runs) of 25. Next: test the relation from LiDAR positions, route around blockers.")]
    for i, (h, s) in enumerate(rows):
        a = E.fade(t, 0.6 + 0.9 * i, 0.5)
        y = 260 + 230 * i
        card(b, (180, y, 1740, y + 200), a)
        text(b, f"{i + 1}", 230, y + 45, 80, E.SKY, "Bold", a)
        text(b, h, 330, y + 40, 40, E.WHITE, "Bold", a)
        f = E.font("Regular", 30)
        for j, ln in enumerate(wrap(s, f, 1360)):
            text(b, ln, 330, y + 105 + 40 * j, 30, (205, 210, 218), "Regular", a)
    return b


def s_end(t):
    b = E.canvas()
    a = E.fade(t, 0.1, 0.6)
    E.put_center(b, E.text_layer("Code, data and paper", E.font("Bold", 64), E.WHITE), W // 2, 380, a)
    E.put_center(b, E.text_layer("github.com/aidanjmartin/ENGR6010_Go2X_SafeRL  (branch phase2-paper, folder phase2/)", E.font("Medium", 38),
                                 E.SKY), W // 2, 490, a)
    E.put_center(b, E.text_layer("Simulation: 1,938 paired episodes.  Real robot: 25 runs, reported as counts.",
                                 E.font("Regular", 30), (205, 210, 218)), W // 2, 580, E.fade(t, 0.6, 0.6))
    E.put_center(b, E.text_layer("AIDAN J. MARTIN  ·  MIDDLE TENNESSEE STATE UNIVERSITY", E.font("Medium", 22), E.DIM,
                                 spacing=3), W // 2, 700, E.fade(t, 1.0, 0.6))
    return b


def render(name, dur, draw):
    CLIPS.mkdir(parents=True, exist_ok=True)
    out = CLIPS / f"{name}.mp4"
    n = int(round(dur * FPS))
    p = subprocess.Popen([E.FF, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                          "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    for i in range(n):
        p.stdin.write(draw(i / FPS).convert("RGB").tobytes())
    p.stdin.close()
    p.wait()
    return out, n


def excerpt(run, speed=2.0):
    """A per-run clip at 30 frames/s: the run sped up, the 3.5 s end card at normal speed."""
    src = RUNCLIPS / f"{run}_clip.mp4"
    out = CLIPS / f"real_{run}.mp4"
    dur = K.frames_of(src) / FPS
    cut = max(dur - 3.5, 0.1)
    fc = (f"[0:v]trim=0:{cut:.3f},setpts=(PTS-STARTPTS)/{speed}[a];[0:v]trim={cut:.3f},setpts=PTS-STARTPTS[b];"
          f"[a][b]concat=n=2:v=1[v];[v]fps=30[o]")
    subprocess.run([E.FF, "-loglevel", "error", "-y", "-i", str(src), "-filter_complex", fc, "-map", "[o]", "-c:v",
                    "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(out)], check=True)
    return out, K.frames_of(out)


# ------------------------------------------------------------------------------------------- project
def title_xml(eyebrow, head, cap, frames):
    items = []
    eb = eyebrow.upper()
    w = K._text_w(eb, "SemiBold", 28, 7)
    items.append(K._text_item(0, eb, 960 - w / 2, K.EYEBROW_TOP, 28, 600, "190,198,210,255", 7))
    w = K._text_w(head, "Bold", 58)
    items.append(K._text_item(1, head, 960 - w / 2, K.HEAD_TOP, 58, 700, K.WHITE))
    if cap:
        w = K._text_w(cap, "Regular", 24)
        items.append(K._text_item(2, cap, 960 - w / 2, K.CAP_TOP, 24, 400, K.MUTED))
    return (f'<kdenlivetitle duration="{frames}" LC_NUMERIC="C" width="1920" height="1080" out="{frames - 1}">'
            + "".join(items) + '<startviewport rect="0,0,1920,1080"/><endviewport rect="0,0,1920,1080"/>'
            '<background color="0,0,0,0"/></kdenlivetitle>')


def figure_slide(doc, pos, img, eb, head, cap, secs, bg_kid):
    n = round(secs * FPS) + MIX
    doc.place(1, pos, bg_kid, 0, n - 1)
    a, b = pos + MIX // 2, pos + n - MIX // 2 - 1
    ln = b - a + 1
    im = Image.open(img)
    iw, ih = im.size
    kid = doc.add_clip("image", Path(img).stem, 101, str(img), 15000)
    box_x, box_y, box_w, box_h = 100, 185, 1720, 800
    s = min(box_w / iw, box_h / ih)
    w0, h0 = iw * s, ih * s
    x0, y0 = 960 - w0 / 2, box_y + (box_h - h0) / 2
    s1 = 1.03
    w1, h1 = w0 * s1, h0 * s1
    x1, y1 = 960 - w1 / 2, y0 - (h1 - h0) / 2
    r = lambda x, y, w, h, o: f"{x:.1f} {y:.1f} {w:.1f} {h:.1f} {o:.3f}"   # noqa: E731
    keys = (f"0={r(x0, y0 + 14, w0, h0, 0)};9~={r(x0, y0, w0, h0, 1)};{ln - 9}={r(x1, y1, w1, h1, 1)};"
            f"{ln - 1}={r(x1, y1, w1, h1, 0)}")
    doc.place(2, a, kid, 0, ln - 1, doc.qtblend(0, ln - 1, keys))
    tk = doc.add_clip("title", f"Title: {head}", 103, length=ln, xmldata=title_xml(eb, head, cap, ln))
    tkeys = f"0=0 10 1920 1080 0;9~=0 0 1920 1080 1;{ln - 9}=0 0 1920 1080 1;{ln - 1}=0 0 1920 1080 0"
    doc.place(3, a, tk, 0, ln - 1, doc.qtblend(0, ln - 1, tkeys))
    doc.guides.append({"comment": head, "pos": pos, "type": 0})
    return pos + n - MIX


def video_clip(doc, pos, path, n, name):
    kid = doc.add_clip("video", name, 100, str(path), n)
    doc.place(1, pos, kid, 0, n - 1)
    doc.guides.append({"comment": name, "pos": pos, "type": 1})
    return pos + n - MIX


REAL = [("20261210T223232Z_L1_t4_deterministic", "Deterministic: success"),
        ("20261210T224329Z_L2_t4_deterministic", "Deterministic: wrong target"),
        ("20261210T213712Z_L2_t1_probabilistic", "Probabilistic: success"),
        ("20261210T223414Z_L1_t6_probabilistic", "Probabilistic: blocked"),
        ("20261210T223845Z_L1_t3_learned", "Learned: success"),
        ("20261210T224540Z_L2_t2_learned", "Learned: blocked")]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bgp = OUT / "bg.png"
    E.background().save(bgp)
    scenes = {}
    for name, dur, draw in [("00_hook", 6.5, s_hook), ("01_title", 5.0, s_title), ("02_levels", 8.0, s_difficulty),
                            ("03_det", 7.5, s_method("deterministic")), ("04_pro", 7.5, s_method("probabilistic")),
                            ("05_lea", 7.5, s_method("learned")), ("06_study", 7.5, s_study),
                            ("07_real", 5.0, s_section("Part two", "The real Go2 X",
                                                       "25 runs in a building lounge. The person only types the instruction.")),
                            ("08_runs", 4.0, s_section("Real runs", "One success and one failure per method",
                                                       "Sped up 2x. The end card gives the outcome, judged from the dog's camera and LiDAR.")),
                            ("09_take", 10.0, s_takeaways), ("10_end", 6.0, s_end)]:
        if "--reuse" in sys.argv and (CLIPS / f"{name}.mp4").exists():
            scenes[name] = (CLIPS / f"{name}.mp4", K.frames_of(CLIPS / f"{name}.mp4"))
            continue
        scenes[name] = render(name, dur, draw)
        print("scene", name, flush=True)
    excerpts = {r: excerpt(r) for r, _ in REAL}
    print("excerpts done", flush=True)

    doc = K.Doc("Phase 2: finding a named object with a legged robot")
    doc.guides = []
    bg = doc.add_clip("image", "background", 102, str(bgp), 15000)
    pos = 0
    vc = lambda key: video_clip(doc, pos, scenes[key][0], scenes[key][1], key)  # noqa: E731
    for key in ("00_hook", "01_title", "02_levels"):
        pos = vc(key)
    pos = figure_slide(doc, pos, FIG / "fig_pipeline.png", "How it works",
                       "Same detector, same controller, three ways to search",
                       "OWLv2 boxes objects for a text query; the dog steers on the box and stops at 0.35 m LiDAR clearance",
                       7.0, bg)
    for key in ("03_det", "04_pro", "05_lea", "06_study"):
        pos = vc(key)
    pos = figure_slide(doc, pos, FIG / "fig_success.png", "Simulation result",
                       "Tied on easy and hidden targets; the learned method falls at L2 and L3",
                       "Success with 95% intervals: L3 0.40, 0.42 and 0.11. 152 to 190 paired scenes per method and level",
                       9.0, bg)
    pos = figure_slide(doc, pos, FIG / "fig_failures.png", "Why it falls",
                       "The learned method stops at the wrong chair",
                       "Qwen3-VL-2B answered yes for 172 of 218 look-alike chairs at L3 (19 of 19 for the target)",
                       8.0, bg)
    pos = figure_slide(doc, pos, FIG / "case_f3_333_s0_L3_learned.png", "One scene, L3",
                       "A yes with no toolbox in view",
                       "The learned method stops at a look-alike 1.07 m from the target after 5 s: wrong target",
                       7.0, bg)
    pos = figure_slide(doc, pos, FIG / "fig_approached.png", "No method reads the relation",
                       "OWLv2 boxes the toolbox for the whole phrase",
                       "At L3 the deterministic method approached the toolbox in 142 of 190 episodes; strict success is 0.07 to 0.08 for all",
                       9.0, bg)
    pos = vc("07_real")
    pos = figure_slide(doc, pos, PFIG / "fig_real_runs.png", "Real robot",
                       "The dog maps the lounge by itself, then searches",
                       "Each map took 89 s; the dog came back within 0.37 m of its start. Object positions are held out for scoring",
                       9.0, bg)
    pos = vc("08_runs")
    for r, label in REAL:
        pos = video_clip(doc, pos, excerpts[r][0], excerpts[r][1], label)
    pos = figure_slide(doc, pos, FIG / "real_outcomes.png", "25 real runs",
                       "Deterministic 4 of 10, probabilistic 1 of 9, learned 3 of 6",
                       "Counts, not rates. Blocked approaches (8) and wrong-target stops (4) were the main failures",
                       8.0, bg)
    for key in ("09_take", "10_end"):
        pos = vc(key)
    text_, total = doc.xml()
    kd = OUT / "kdenlive"
    kd.mkdir(exist_ok=True)
    (kd / "phase2_explainer.kdenlive").write_text(text_)
    (kd / "phase2_explainer.mlt").write_text(text_.replace('producer="main_bin"', 'producer="project"', 1))
    print(f"project: {total} frames = {total / FPS:.1f} s")


if __name__ == "__main__":
    main()
