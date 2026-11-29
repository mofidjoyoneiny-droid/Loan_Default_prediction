"""tolerance.py — report results over seeds and compare them with a
tolerance eps (W04, slides 22-23).

A single seed is not a result: report mean ± sample standard deviation over
several seeds. Two results are only "different" if they differ by more than
eps, and eps is fixed in params.yaml BEFORE the experiment is run.
"""
import math
from statistics import mean, stdev


def summarize(values: list[float]) -> dict:
    """Mean, sample standard deviation (ddof=1), min, max and n of a list of metric values."""
    values = [float(v) for v in values]
    if not values:
        raise ValueError("no values to summarize")
    return {
        "mean": mean(values),
        "std": stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "n": len(values),
    }


def summarize_runs(runs: list[dict], metrics: list[str]) -> dict:
    """Per-metric summary of a list of per-seed metric dicts."""
    return {m: summarize([r[m] for r in runs]) for m in metrics}


def within_tolerance(a: float, b: float, eps: float) -> bool:
    """True if a and b are equal up to eps (|a - b| <= eps): no evidence of a real difference."""
    return math.isclose(a, b, rel_tol=0.0, abs_tol=eps) or abs(a - b) <= eps


def compare(candidate: float, reference: float, eps: float) -> str:
    """'better', 'worse' or 'equivalent' (within eps) — candidate vs reference, higher is better."""
    if within_tolerance(candidate, reference, eps):
        return "equivalent"
    return "better" if candidate > reference else "worse"
