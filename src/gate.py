"""gate.py — compare a candidate with production before it ships (W04,
slide 29: code push -> CI -> CT -> Gate -> CD).

Inputs: the candidate's multi-seed VALIDATION report
(reports/multiseed_metrics.json, from ``src.evaluate --multiseed``) and the
production record (reports/production.json, committed). Both use the same
validation split, so they are comparable; the test set is never used here.

Decision, using the tolerance eps fixed in params.yaml before the run:
    promote     primary metric better by more than eps, guard not worse by more than eps
    equivalent  primary within eps (no evidence of a difference), guard not worse -> keep production
    reject      primary or guard worse by more than eps -> exit code 1 (stops `dvc repro` / CI)
With no production record yet, the first candidate is promoted.

The decision is written to reports/gate_decision.json. Production is only
replaced on request:
    python -X utf8 -m src.gate             # decide only (what dvc repro runs)
    python -X utf8 -m src.gate --promote   # decide, and if "promote", update reports/production.json
"""
import argparse
import json
import sys
from datetime import datetime, timezone

from src.tolerance import compare
from src.utils import ROOT, load_params, save_json


def decide(candidate: dict, production: dict | None, params: dict) -> dict:
    """Gate decision for a candidate multi-seed report vs the production record."""
    g, eps = params["gate"], params["tolerance"]["epsilon"]
    primary, guard = g["primary_metric"], g["guard_metric"]
    cand = {m: candidate["summary"][m]["mean"] for m in (primary, guard)}

    if production is None:
        return {"decision": "promote", "reason": "no production model yet", "candidate": cand}

    prod = {m: production["summary"][m]["mean"] for m in (primary, guard)}
    verdicts = {m: compare(cand[m], prod[m], eps[m]) for m in (primary, guard)}
    if "worse" in verdicts.values():
        decision = "reject"
    elif verdicts[primary] == "better":
        decision = "promote"
    else:
        decision = "equivalent"
    return {
        "decision": decision,
        "reason": f"{primary}: {verdicts[primary]}, {guard}: {verdicts[guard]} (eps {eps[primary]}, {eps[guard]})",
        "candidate": cand,
        "production": prod,
        "production_run_id": production.get("run", {}).get("run_id"),
        "verdicts": verdicts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="candidate vs production gate")
    parser.add_argument("--promote", action="store_true", help="replace production if the decision is 'promote'")
    args = parser.parse_args()

    params = load_params()
    candidate = json.loads((ROOT / params["seeds"]["report_path"]).read_text(encoding="utf-8"))
    prod_path = ROOT / params["gate"]["production_path"]
    production = json.loads(prod_path.read_text(encoding="utf-8")) if prod_path.exists() else None

    result = decide(candidate, production, params)
    result["candidate_run_id"] = candidate["run"]["run_id"]
    result["time_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    save_json(result, ROOT / params["gate"]["decision_path"])
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if args.promote and result["decision"] == "promote":
        save_json({k: candidate[k] for k in ("split", "seeds", "summary", "report", "run")}, prod_path)
        print(f"production updated -> {prod_path}")
    if result["decision"] == "reject":
        sys.exit("Gate: candidate is worse than production beyond eps — not shipped.")


if __name__ == "__main__":
    main()
