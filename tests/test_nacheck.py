import numpy as np
import pandas as pd
import pytest

import nacheck
from nacheck import Fixer, find_hidden, make_messy, reveal, scan
from nacheck._stats import chi2_independence, chi2_sf, eta_squared, norm_sf, skewness, welch


@pytest.fixture(scope="module")
def messy():
    return make_messy(n=1000, seed=0)


@pytest.fixture(scope="module")
def report(messy):
    return scan(messy, target="passed")


# ------------------------------------------------------------------ hidden values
def test_finds_numeric_codes(messy):
    f = find_hidden(messy)
    assert f["income"].numeric_values == {-999.0: int((messy["income"] == -999).sum())}
    assert f["distance_km"].numeric_values == {9999.0: int((messy["distance_km"] == 9999).sum())}


def test_finds_text_codes_and_numbers_stored_as_text(messy):
    f = find_hidden(messy)
    assert f["exam_score"].numeric_as_text
    assert set(f["exam_score"].text_values) == {"N/A", "absent"}
    assert set(f["gender"].text_values) == {"unknown", " "}
    assert "phone" not in f or not f["phone"].numeric_as_text  # phone numbers stay text


def test_text_sentinels_are_case_and_space_insensitive():
    df = pd.DataFrame({"a": ["x", " N/A ", "Unknown", "NULL", "-", "y", "?", "#N/A"]})
    f = find_hidden(df)["a"]
    assert f.n_hidden == 6


@pytest.mark.parametrize("vals", [
    [0, 12, 45, 67, 88, 99, 99, 50, 61, 73],          # 99 is a real top score
    [5000, 7000, 9999, 9999, 12000, 15000, 8000, 11000, 6000, 10000],  # 9999 within range
    [-5, -1, -1, -1, 3, 7, -2, 4, 0, 1],              # -1 is normal when negatives are allowed
])
def test_no_false_alarms_on_real_values(vals):
    df = pd.DataFrame({"v": vals})
    assert find_hidden(df) == {}


def test_minus_one_flagged_only_in_non_negative_column():
    df = pd.DataFrame({"count": [3, 5, 2, -1, 8, -1, 4, -1, 6, 7, 1, 2]})
    assert find_hidden(df)["count"].numeric_values == {-1.0: 3}


def test_single_occurrence_of_code_is_not_enough():
    df = pd.DataFrame({"v": [1.0, 2, 3, 4, 5, 6, -999, 7, 8, 9]})
    assert find_hidden(df) == {}
    assert find_hidden(df, min_count=1)["v"].numeric_values == {-999.0: 1}


def test_extra_sentinels_and_ignore():
    df = pd.DataFrame({"a": ["ok", "n.k.", "n.k.", "None", "fine"], "b": [1.0, -7, -7, 3, 4]})
    f = find_hidden(df, text_sentinels=["n.k."], numeric_sentinels=[-7], ignore=["None"])
    assert set(f["a"].text_values) == {"n.k."}
    assert f["b"].numeric_values == {-7.0: 2}


def test_reveal_makes_real_nan_and_converts_text_numbers(messy):
    out = reveal(messy)
    assert out["income"].isna().sum() == messy["income"].isna().sum() + (messy["income"] == -999).sum()
    assert pd.api.types.is_float_dtype(out["exam_score"])
    assert not (out["distance_km"] == 9999).any()
    assert (messy["income"] == -999).any()  # original untouched


def test_accessor(messy):
    assert isinstance(messy.nacheck.scan(), nacheck.NAReport)
    assert messy.nacheck.reveal()["income"].isna().sum() > messy["income"].isna().sum()
    assert messy.nacheck.fix(target="passed").isna().sum().sum() == 0


# ------------------------------------------------------------------ where / why
def test_counts_and_where(report, messy):
    inc = report["income"]
    assert inc.n_hidden == int((messy["income"] == -999).sum())
    assert inc.n_nan == int(messy["income"].isna().sum())
    rows = report.where("income")
    assert len(rows) == inc.n_missing
    assert inc.rows == list(rows[:5])


def test_distortion_message(report):
    assert "-999 pulls the mean from" in report["income"].distortion


def test_finds_that_income_depends_on_region(report):
    inc = report["income"]
    assert inc.pattern == "depends"
    assert "region = Mountain" in inc.relation


def test_random_gaps_are_called_random():
    rng = np.random.default_rng(1)
    n = 2000
    df = pd.DataFrame({"x": rng.normal(size=n), "g": rng.choice(list("abcd"), n), "z": rng.normal(size=n)})
    df.loc[rng.random(n) < 0.1, "x"] = np.nan
    assert scan(df)["x"].pattern == "random"


def test_no_false_dependence_across_seeds():
    hits = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        n = 800
        df = pd.DataFrame({"x": rng.normal(size=n), "g": rng.choice(list("abc"), n), "z": rng.normal(size=n),
                           "w": rng.normal(size=n)})
        df.loc[rng.random(n) < 0.15, "x"] = np.nan
        hits += scan(df)["x"].pattern == "depends"
    assert hits <= 1


def test_target_relation_flags_indicator():
    rng = np.random.default_rng(2)
    n = 1500
    x = rng.normal(size=n)
    miss = rng.random(n) < 0.2
    y = (rng.random(n) < np.where(miss, 0.7, 0.3)).astype(float)
    df = pd.DataFrame({"x": np.where(miss, np.nan, x), "y": y})
    r = scan(df, target="y")["x"]
    assert r.target_relation and r.indicator


# ------------------------------------------------------------------ recommendations
def test_recommendations(report):
    assert report["income"].action == "group_median" and report["income"].by == "region"
    assert report["income"].indicator
    assert report["comments"].action == "drop_column"
    assert report["passed"].action == "drop_rows"
    assert report["gender"].action == "constant"
    assert report["phone"].action == "constant"
    assert report["region"].action == "keep"


def test_mean_vs_median():
    rng = np.random.default_rng(3)
    n = 1000
    df = pd.DataFrame({"sym": rng.normal(50, 10, n), "skew": rng.lognormal(0, 1, n)})
    df.loc[rng.random(n) < 0.1, ["sym", "skew"]] = np.nan
    r = scan(df)
    assert r["sym"].action == "mean"
    assert r["skew"].action == "median"


def test_tiny_random_gaps_drop_rows():
    df = pd.DataFrame({"x": np.arange(1000, dtype=float)})
    df.loc[[5, 500], "x"] = np.nan
    assert scan(df)["x"].action == "drop_rows"


def test_categorical_few_gaps_use_mode():
    df = pd.DataFrame({"c": ["a"] * 60 + ["b"] * 38 + [None] * 2})
    r = scan(df)["c"]
    assert r.action == "mode"


def test_time_series():
    idx = pd.date_range("2026-01-01", periods=60, freq="D")
    df = pd.DataFrame({"temp": np.sin(np.arange(60)) * 10 + 20, "status": ["on"] * 60}, index=idx)
    df.iloc[[5, 6, 30], 0] = np.nan
    df.iloc[[10, 11], 1] = None
    r = scan(df)
    assert r["temp"].action == "interpolate" and r["status"].action == "ffill"
    out = r.fix()
    assert out.isna().sum().sum() == 0
    assert out["temp"].iloc[5] == pytest.approx((df["temp"].iloc[4] * 2 + df["temp"].iloc[7]) / 3, rel=1e-6)


def test_id_column():
    df = pd.DataFrame({"user_id": list(range(100)), "v": np.arange(100.0)})
    df["user_id"] = df["user_id"].astype(float)
    df.loc[3, "user_id"] = np.nan
    assert scan(df)["user_id"].action == "drop_rows"


# ------------------------------------------------------------------ report
def test_summary_text(report):
    s = str(report)
    assert s.startswith("nacheck: 1,000 rows x 11 columns")
    assert "[HIDDEN] income: -999" in s
    assert "[TOGETHER] phone and email" in s
    assert "[ROWS]" in s
    assert "report.fix()" in s
    assert report._repr_html_().startswith("<pre>")


def test_to_frame(report):
    t = report.to_frame()
    assert {"column", "missing", "pct", "hidden", "rows", "pattern", "fix", "reason"} <= set(t.columns)
    assert "region" not in set(t["column"])
    assert "region" in set(report.to_frame(all_columns=True)["column"])


def test_clean_frame():
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    r = scan(df)
    assert r.n_missing == 0
    assert "No missing values" in str(r)


def test_empty_rows_and_together(report):
    assert len(report.empty_rows) >= 3
    assert ("phone", "email") in [(a, b) for a, b, _ in report.together]


# ------------------------------------------------------------------ fixing
def test_fix_cleans_everything(report):
    out = report.fix()
    assert out.isna().sum().sum() == 0
    assert "comments" not in out.columns
    assert "income_was_missing" in out.columns
    assert any("median by region" in line for line in report.fix_log)
    assert report.fix_log[-1].startswith("result:")


def test_group_median_values(report, messy):
    out = report.fix()
    clean = reveal(messy)
    was = out["income_was_missing"] == 1
    m_med = clean.loc[clean["region"] == "Mountain", "income"].median()
    assert (out.loc[was & (out["region"] == "Mountain"), "income"] == m_med).all()


def test_fix_overrides(report):
    out = report.fix({"income": "median", "gender": {"action": "constant", "value": "Not given"}})
    assert "Not given" in set(out["gender"])
    assert "income_was_missing" not in out.columns
    with pytest.raises(ValueError, match="unknown action"):
        report.fix({"income": "magic"})
    with pytest.raises(ValueError, match="needs 'by'"):
        report.fix({"age": "group_median"})
    with pytest.raises(KeyError):
        report.fix({"nope": "mean"})


def test_fixer_reuses_train_values_on_test(messy):
    train, test = messy.iloc[:700], messy.iloc[700:]
    r = scan(train, target="passed")
    r.fix()
    out = r.fixer.transform(test, drop_rows=False)
    assert len(out) == len(test) - 0  # no rows dropped
    assert not (out["income"] == -999).any()
    assert r.fixer.fill_["age"] == pytest.approx(reveal(train)["age"].mean())
    # numbers stored as text are converted on new data too
    assert pd.api.types.is_float_dtype(out["exam_score"])


def test_fixer_requires_fit():
    with pytest.raises(RuntimeError):
        Fixer({"a": {"action": "mean"}}).transform(pd.DataFrame({"a": [1.0, None]}))


def test_categorical_dtype_constant():
    df = pd.DataFrame({"c": pd.Categorical(["a", "b", None] * 20 + ["a"] * 40)})
    out = scan(df).fix({"c": "constant"})
    assert "Missing" in set(out["c"].astype(str))


def test_errors():
    with pytest.raises(TypeError):
        scan([1, 2, 3])
    with pytest.raises(KeyError):
        scan(pd.DataFrame({"a": [1]}), target="b")
    with pytest.raises(KeyError):
        scan(pd.DataFrame({"a": [1]}), time_col="t")


def test_plot(report):
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    ax = report.plot()
    assert ax.get_title().startswith("Missing values")


# ------------------------------------------------------------------ stats helpers
def test_stats_helpers():
    assert chi2_sf(3.841, 1) == pytest.approx(0.05, abs=1e-3)
    assert chi2_sf(18.307, 10) == pytest.approx(0.05, abs=1e-3)
    assert chi2_sf(0.0, 3) == 1.0
    assert norm_sf(1.96) == pytest.approx(0.025, abs=1e-3)
    stat, p = chi2_independence(np.array([True, False] * 50), np.array(["a", "b"] * 50))
    assert p < 1e-10
    d, p = welch(np.array([1.0, 2, 3, 4, 5]), np.array([1.0, 2, 3, 4, 5]))
    assert d == 0 and p == pytest.approx(1.0)
    assert eta_squared(np.array([1.0, 1, 1, 5, 5, 5]), np.array(["a", "a", "a", "b", "b", "b"])) == pytest.approx(1.0)
    assert skewness(np.array([1.0, 2, 3])) == pytest.approx(0.0)


def test_percent_strings_are_numbers_stored_as_text():
    # like Nepal's 2011 district table: some rows "47.2", others "64.10%"
    pct = [f"{v:.2f}%" for v in [64.1, 26.4, 29.9, 28.7, 12.5, 24.4]]
    vals = ["47.2", "28.8", "22.9", "41.5", "33.0"] + pct + [None]
    df = pd.DataFrame({"poverty": vals})
    clean = nacheck.reveal(df)
    assert clean["poverty"].dtype == float
    assert clean["poverty"].iloc[5] == 64.1 and clean["poverty"].iloc[0] == 47.2
    report = nacheck.scan(df)
    assert report.to_frame().set_index("column").loc["poverty", "kind"] == "numeric"
