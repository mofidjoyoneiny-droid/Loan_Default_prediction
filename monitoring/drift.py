"""monitoring/drift.py — data drift reports and retraining trigger.

Idea: compare the distribution of new data with the training data; if it changes
significantly, trigger retraining.

⏳ To be implemented in upcoming lectures.
"""


def drift_report(reference, current) -> dict:
    """Compare training data (reference) with new data (current)."""
    raise NotImplementedError("To be implemented in an upcoming lecture")


def should_retrain(report: dict) -> bool:
    """Return True if drift is large enough to require retraining."""
    raise NotImplementedError("To be implemented in an upcoming lecture")
