"""seed.py — control randomness (W04, slides 19-21).

Seeding removes most run-to-run randomness on one machine; it does not make
one run representative (that is what the multi-seed report in
src.evaluate is for).

PYTHONHASHSEED (string hashing, set/dict iteration order) cannot be set from
inside a running interpreter — it must be in the environment at launch. The
Dockerfile, Makefile and CI set it; ``check_pythonhashseed`` reports whether
the current process was launched that way so the run log can record it.
"""
import os
import random
import warnings

import numpy as np


def set_global_seed(seed: int) -> None:
    """Seed every random number generator this project uses.

    The project has no deep-learning framework yet (W05); scikit-learn and
    cleanlab take their seed through ``random_state`` arguments and NumPy.
    """
    random.seed(seed)
    np.random.seed(seed)


def check_pythonhashseed(expected: int) -> bool:
    """True if this process was launched with PYTHONHASHSEED=expected; warns otherwise."""
    ok = os.environ.get("PYTHONHASHSEED") == str(expected)
    if not ok:
        warnings.warn(
            f"PYTHONHASHSEED is {os.environ.get('PYTHONHASHSEED')!r}, expected '{expected}'. "
            "Launch through the Makefile or Docker image (or set it before Python starts) "
            "for a fully reproducible run.",
            stacklevel=2,
        )
    return ok
