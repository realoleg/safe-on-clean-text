from __future__ import annotations

import math
from fractions import Fraction

import numpy as np


def conformal_rank(n: int, alpha: float) -> int:
    """
    Rank of the conformal threshold: k = ceil((n + 1)(1 - alpha)), computed exactly.
    """

    return math.ceil((n + 1) * (1 - Fraction(str(alpha))))


def conformal_threshold(scores: np.ndarray, alpha: float) -> float:
    """
    k-th smallest calibration score; +inf if k > n (too few scores: the label is always included).
    """

    n = len(scores)
    k = conformal_rank(n, alpha)
    if k > n:
        return math.inf
    return float(np.sort(scores)[k - 1])
