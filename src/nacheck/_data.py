"""A realistic messy survey dataset for examples and tests."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_messy(n: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Simulated household survey with the usual missing-value mess.

    * ``income``: real NaN plus ``-999`` codes, missing far more often in the Mountain region
    * ``exam_score``: numbers stored as text because of ``"N/A"`` and ``"absent"``
    * ``age``: a few random NaN
    * ``gender``: ``"unknown"`` and blank strings
    * ``distance_km``: ``9999`` codes
    * ``phone`` and ``email``: missing together (a skipped survey section)
    * ``comments``: mostly empty
    * ``passed``: the target (0/1), a few missing
    * a handful of almost-empty rows
    """
    rng = np.random.default_rng(seed)
    region = rng.choice(["Mountain", "Hill", "Terai", "Valley"], size=n, p=[0.2, 0.3, 0.35, 0.15])
    age = rng.integers(14, 19, n).astype(float)
    base_income = {"Mountain": 18.0, "Hill": 30.0, "Terai": 34.0, "Valley": 55.0}
    income = np.array([base_income[r] for r in region]) * rng.lognormal(0, 0.35, n)
    distance = rng.gamma(1.5, 1.5, n) + np.where(region == "Mountain", 3.0, 0.0)
    score = np.clip(45 + 0.35 * income + rng.normal(0, 10, n) - 1.5 * distance, 0, 100)
    passed = (score + rng.normal(0, 8, n) > 55).astype(float)
    gender = rng.choice(["F", "M"], size=n)

    df = pd.DataFrame({
        "student_id": np.arange(1, n + 1),
        "region": region,
        "age": age,
        "gender": gender.astype(object),
        "income": income.round(1),
        "distance_km": distance.round(1),
        "exam_score": score.round(0).astype(int).astype(str).astype(object),
        "phone": [f"98{rng.integers(10_000_000, 99_999_999)}" for _ in range(n)],
        "email": [f"student{i}@school.np" for i in range(1, n + 1)],
        "comments": np.where(rng.random(n) < 0.1, "needs support", None).astype(object),
        "passed": passed,
    })
    # income: missing much more in Mountain (MAR), as both NaN and -999
    p_miss = np.where(region == "Mountain", 0.4, 0.05)
    miss = rng.random(n) < p_miss
    code = miss & (rng.random(n) < 0.5)
    df.loc[miss & ~code, "income"] = np.nan
    df.loc[code, "income"] = -999
    # random age gaps
    df.loc[rng.random(n) < 0.03, "age"] = np.nan
    # gender unknown / blank
    g = rng.random(n)
    df.loc[g < 0.04, "gender"] = "unknown"
    df.loc[(g >= 0.04) & (g < 0.06), "gender"] = " "
    # distance 9999
    df.loc[rng.random(n) < 0.03, "distance_km"] = 9999
    # exam score text gaps; students who were absent more often failed
    e = rng.random(n)
    df.loc[e < 0.05, "exam_score"] = "N/A"
    df.loc[(e >= 0.05) & (e < 0.08), "exam_score"] = "absent"
    # phone and email skipped together
    skip = rng.random(n) < 0.12
    df.loc[skip, ["phone", "email"]] = None
    df.loc[skip & (rng.random(n) < 0.3), "email"] = "N/A"
    # target missing for a few
    df.loc[rng.random(n) < 0.01, "passed"] = np.nan
    # almost-empty rows
    empty = rng.choice(n, size=max(3, n // 150), replace=False)
    df.loc[empty, ["age", "gender", "income", "distance_km", "exam_score", "phone", "email"]] = None
    return df
