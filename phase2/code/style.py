"""One look per method for every Phase 2 figure and video: color (Okabe-Ito, color-blind safe), marker, hatch and
line style, so each method stays distinct when printed in grayscale."""

METHODS = ["deterministic", "probabilistic", "learned"]
COLOR = {"deterministic": "#0072B2", "probabilistic": "#E69F00", "learned": "#009E73"}
MARKER = {"deterministic": "s", "probabilistic": "o", "learned": "^"}
HATCH = {"deterministic": "///", "probabilistic": "...", "learned": "xxx"}
LINE = {"deterministic": "-", "probabilistic": "--", "learned": ":"}
LABEL = {"deterministic": "Deterministic", "probabilistic": "Probabilistic", "learned": "Learned"}
# the same colors as BGR for OpenCV video frames
BGR = {m: tuple(int(COLOR[m][i:i + 2], 16) for i in (5, 3, 1)) for m in METHODS}
# outcome colors (videos and the outcome figure); the outcome figure also uses hatches per method
OUTCOMES = ["success", "wrong target", "blocked", "search failure", "software failure", "connection failure"]
OUTCOME_BGR = {"success": (80, 200, 60), "wrong target": (40, 40, 230), "blocked": (30, 140, 255),
               "search failure": (160, 80, 200), "software failure": (128, 128, 128), "connection failure": (90, 90, 90)}


def apply_rc():
    import matplotlib as mpl
    mpl.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                         "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 150,
                         "savefig.dpi": 300, "hatch.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False})
