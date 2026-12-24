from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import betabinom

from safe_on_clean_text.conformal.scores import RISK_CLASS

# Per-example indicators; every metric below is a mean of one of them (so it can be reweighted by class).
INDICATORS = [
    "covered",
    "set_size",
    "singleton",
    "empty",
    "full",
    "flag",
    "dismiss",
    "workload",
    "uncertainty_referral",
]


@lru_cache(maxsize=None)
def reference_band(n_calibration: int, m_test: int, alpha: float, level: float = 0.95) -> tuple[float, float]:
    """
    Central `level` interval of test coverage when the guarantee holds:
    BetaBinomial(m, n + 1 - l, l) / m with l = floor((n + 1) alpha). If l = 0 the threshold is +inf and coverage is 1.
    """

    if n_calibration == 0 or m_test == 0:
        return math.nan, math.nan

    ell = math.floor((n_calibration + 1) * Fraction(str(alpha)))
    if ell == 0:
        return 1.0, 1.0

    distribution = betabinom(m_test, n_calibration + 1 - ell, ell)
    tail = (1 - level) / 2
    return float(distribution.ppf(tail) / m_test), float(distribution.ppf(1 - tail) / m_test)


def triage_frame(sets: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """
    Per-example indicators (columns in INDICATORS order). Triage: {not risk} -> dismiss, {risk} -> flag,
    full or empty -> refer to a human. workload = not dismissed (flag + refer); uncertainty_referral = full or empty set.
    """

    size = sets.sum(axis=1)
    flag = sets[:, RISK_CLASS] & ~sets[:, 1 - RISK_CLASS]
    dismiss = sets[:, 1 - RISK_CLASS] & ~sets[:, RISK_CLASS]
    matrix = np.column_stack(
        [
            sets[np.arange(len(labels)), labels],
            size,
            size == 1,
            size == 0,
            size == 2,
            flag,
            dismiss,
            ~dismiss,
            (size == 0) | (size == 2),
        ]
    ).astype(np.float64)
    return pd.DataFrame(matrix, columns=INDICATORS)


def summarize_indicators(indicators: pd.DataFrame, labels: np.ndarray) -> dict[str, float]:
    """
    Overall means of the indicators plus class-conditional means (suffix _0 / _1).
    c0, c1 = class coverage; sensitivity = share of risk cases not dismissed. An empty class gives NaN.
    All indicators are 0/1 or set sizes, so the sums are exact and the means do not depend on summation order.
    """

    assert list(indicators.columns) == INDICATORS
    matrix = indicators.to_numpy()
    summary: dict[str, float] = {}
    for suffix, rows in [("", matrix), ("_0", matrix[labels == 0]), ("_1", matrix[labels == 1])]:
        with np.errstate(invalid="ignore"):
            means = rows.sum(axis=0) / len(rows)
        summary[f"n{suffix}"] = len(rows)
        summary.update({f"{name}{suffix}": float(mean) for name, mean in zip(INDICATORS, means)})

    summary["coverage"] = summary.pop("covered")
    summary["c0"] = summary.pop("covered_0")
    summary["c1"] = summary.pop("covered_1")
    summary["sensitivity"] = summary[f"workload_{RISK_CLASS}"]
    return summary


def reweight(summary: dict[str, float], prevalence: float) -> dict[str, float]:
    """
    Metric at risk prevalence pi: pi * metric(risk class) + (1 - pi) * metric(non-risk class).
    Works on a dict of scalars or on a DataFrame of runs (column-wise).
    """

    class_metrics = {"coverage": ("c0", "c1")} | {
        name: (f"{name}_0", f"{name}_1") for name in INDICATORS if name != "covered"
    }
    return {
        name: prevalence * summary[risk] + (1 - prevalence) * summary[non_risk]
        for name, (non_risk, risk) in class_metrics.items()
    }
