"""Reproducibility check (W04 slide 28: "re-executing this Run ID gives the
same result within eps"). Compares the multi-seed validation summary just
produced with the one committed at HEAD, using the eps in params.yaml.
Exit code 1 if any metric moved by more than eps.

    python scripts/compare_to_committed.py      (run from the repo root, in the image or CI)
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import ROOT, load_params  # noqa: E402

params = load_params()
rel = params["seeds"]["report_path"]
new = json.loads((ROOT / rel).read_text(encoding="utf-8"))["summary"]
committed = subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:{rel}"], capture_output=True, text=True)
if committed.returncode != 0:
    print(f"{rel} is not committed at HEAD yet - nothing to compare against")
    sys.exit(0)
old = json.loads(committed.stdout)["summary"]

ok = True
for metric, eps in params["tolerance"]["epsilon"].items():
    diff = abs(new[metric]["mean"] - old[metric]["mean"])
    bitwise = new[metric] == old[metric]
    print(f"{metric}: committed {old[metric]['mean']:.6f}, rerun {new[metric]['mean']:.6f}, "
          f"|diff| {diff:.6f}, eps {eps} -> {'bitwise identical' if bitwise else 'within eps' if diff <= eps else 'OUTSIDE eps'}")
    ok &= diff <= eps
sys.exit(0 if ok else 1)
