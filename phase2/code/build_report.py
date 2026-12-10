"""Build building_sim/results/phase2/REPORT.md from REPORT.src.md: runs analyze.py, then replaces each line
"{{table:NAME}}" with tables/NAME.md and "{{stamp}}" with the result count and time.

    ~/Go2X_Tello_Team/.venv/bin/python phase2/build_report.py
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path.home() / "Go2X_Tello_Team/building_sim/results/phase2"
HERE = Path(__file__).resolve().parent


def value(S, key):
    """{{v:levels.L3.learned.p|.2f}}: a number from summary.json; path parts may contain spaces."""
    path, _, fmt = key.partition("|")
    v = S
    try:
        for part in path.split("."):
            v = v[part] if not isinstance(v, list) else v[int(part)]
    except (KeyError, IndexError):
        return "0" if path.split(".")[-2:-1] == ["failure_ends"] else "n/a"
    if isinstance(v, list) and path == "seeds":
        return ", ".join(str(x) for x in v)
    return format(v, fmt or "")


def main():
    subprocess.run([sys.executable, str(HERE / "analyze.py"), "runs", "_allrooms"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, str(HERE / "analyze.py")], check=True, stdout=subprocess.DEVNULL)
    nodec = ROOT / "tables/nodec.md"
    if (ROOT / "runs_nodec/results").is_dir() and any((ROOT / "runs_nodec/results").glob("*.json")):
        subprocess.run([sys.executable, str(HERE / "nodec_table.py")], check=True, stdout=subprocess.DEVNULL)
    else:
        nodec.write_text("(The run without the decision limit has not started yet.)\n")
    S = json.loads((ROOT / "summary.json").read_text())
    src = (ROOT / "REPORT.src.md").read_text()
    out = []
    for line in src.splitlines():
        s = line.strip()
        if s.startswith("{{table:") and s.endswith("}}"):
            out.append((ROOT / "tables" / f"{s[8:-2]}.md").read_text().rstrip())
        else:
            line = line.replace("{{stamp}}", f"{S['n_results']} episode results, built {time.strftime('%Y-%m-%d %H:%M')}")
            out.append(re.sub(r"\{\{v:([^}]+)\}\}", lambda mt: value(S, mt.group(1)), line))
    (ROOT / "REPORT.md").write_text("\n".join(out) + "\n")
    print("REPORT.md:", S["n_results"], "results")


if __name__ == "__main__":
    main()
