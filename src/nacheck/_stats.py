"""Small statistics helpers (no SciPy dependency)."""

from __future__ import annotations

import math

import numpy as np


def norm_sf(z: float) -> float:
    """Upper tail of the standard normal."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _gammainc_upper_reg(a: float, x: float) -> float:
    """Regularised upper incomplete gamma Q(a, x)."""
    if x <= 0:
        return 1.0
    if x < a + 1:  # series for P, then 1 - P
        term = 1.0 / a
        total = term
        ap = a
        for _ in range(500):
            ap += 1
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        p = total * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return max(0.0, 1.0 - p)
    # continued fraction for Q
    b = x + 1 - a
    c = 1e300
    d = 1 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-14:
            break
    return min(1.0, math.exp(-x + a * math.log(x) - math.lgamma(a)) * h)


def chi2_sf(x: float, df: int) -> float:
    """Upper tail of the chi-square distribution."""
    if df <= 0:
        return 1.0
    return _gammainc_upper_reg(df / 2.0, x / 2.0)


def chi2_independence(missing: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    """Chi-square test of "missing" (bool) vs a categorical array. Returns (statistic, p)."""
    levels, inv = np.unique(groups, return_inverse=True)
    if len(levels) < 2:
        return 0.0, 1.0
    table = np.zeros((len(levels), 2))
    np.add.at(table, (inv, missing.astype(int)), 1)
    row = table.sum(1, keepdims=True)
    col = table.sum(0, keepdims=True)
    exp = row @ col / table.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = float(np.nansum(np.where(exp > 0, (table - exp) ** 2 / exp, 0.0)))
    dof = (len(levels) - 1) * 1
    return stat, chi2_sf(stat, dof)


def welch(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Welch's two-sample test, normal approximation. Returns (standardised difference d, p)."""
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) < 3 or len(b) < 3:
        return 0.0, 1.0
    va, vb = a.var(ddof=1), b.var(ddof=1)
    se = math.sqrt(va / len(a) + vb / len(b))
    pooled = math.sqrt((va + vb) / 2) or 1.0
    if se == 0:
        return 0.0, 1.0
    z = (a.mean() - b.mean()) / se
    return float((a.mean() - b.mean()) / pooled), 2 * norm_sf(abs(z))


def eta_squared(values: np.ndarray, groups: np.ndarray) -> float:
    """Share of the variance of ``values`` explained by ``groups`` (one-way ANOVA effect size)."""
    ok = ~np.isnan(values)
    values, groups = values[ok], groups[ok]
    if len(values) < 5:
        return 0.0
    total = ((values - values.mean()) ** 2).sum()
    if total == 0:
        return 0.0
    between = 0.0
    for g in np.unique(groups):
        v = values[groups == g]
        between += len(v) * (v.mean() - values.mean()) ** 2
    return float(between / total)


def skewness(values: np.ndarray) -> float:
    v = values[~np.isnan(values)]
    if len(v) < 3 or v.std() == 0:
        return 0.0
    return float(((v - v.mean()) ** 3).mean() / v.std() ** 3)
