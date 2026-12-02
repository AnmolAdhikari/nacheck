"""Scan a DataFrame: where values are missing, why, and what to do about each column."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ._detect import ColumnFindings, _apply_reveal, _fmt_num, _is_texty, find_hidden
from ._stats import chi2_independence, eta_squared, skewness, welch

ACTIONS = ("keep", "drop_column", "drop_rows", "mean", "median", "mode", "constant", "group_median",
           "interpolate", "ffill")


@dataclass
class ColumnReport:
    """Everything nacheck found about one column."""

    column: object
    kind: str                       # numeric | boolean | datetime | categorical | text | id
    n_rows: int
    n_nan: int                      # real missing values (NaN / None)
    n_hidden: int                   # disguised missing values (-999, "N/A", ...)
    hidden_values: dict[str, int] = field(default_factory=dict)
    numeric_as_text: bool = False
    rows: list = field(default_factory=list)           # first few index labels with a missing value
    pattern: str = "none"           # none | random | depends | target
    relation: str = ""              # plain-English description of what missingness depends on
    relation_p: float = 1.0
    target_relation: str = ""
    distortion: str = ""            # how hidden codes distort the mean
    action: str = "keep"
    by: object = None               # grouping column for group_median
    fill_value: object = None       # for constant
    indicator: bool = False
    reason: str = ""

    @property
    def n_missing(self) -> int:
        return self.n_nan + self.n_hidden

    @property
    def pct(self) -> float:
        return self.n_missing / self.n_rows if self.n_rows else 0.0

    def plan(self) -> dict[str, Any]:
        return {"action": self.action, "by": self.by, "value": self.fill_value, "indicator": self.indicator}

    @property
    def fix_text(self) -> str:
        a = self.action
        txt = {
            "keep": "nothing to do",
            "drop_column": "drop the column",
            "drop_rows": "drop the rows",
            "mean": "fill with the mean",
            "median": "fill with the median",
            "mode": "fill with the most common value",
            "constant": f"fill with {self.fill_value!r}",
            "group_median": f"fill with the median by {self.by!r}",
            "interpolate": "interpolate over time",
            "ffill": "carry the last value forward",
        }[a]
        if self.indicator:
            txt += f" + add '{self.column}_was_missing'"
        return txt


def _kind(s: pd.Series, name: object) -> str:
    n = int(s.notna().sum())
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    nun = int(s.nunique(dropna=True))
    looks_id = "id" in str(name).lower().replace("_", " ").split() or str(name).lower().endswith("_id") \
        or str(name).lower() == "id"
    if pd.api.types.is_numeric_dtype(s):
        if looks_id and n > 20 and nun == n:
            return "id"
        if nun <= 2 and set(pd.unique(s.dropna())) <= {0, 1}:
            return "boolean"
        return "numeric"
    if looks_id and n > 20 and nun == n:
        return "id"
    if nun <= max(20, int(0.05 * max(n, 1))):
        return "categorical"
    return "text"


def _fmt_pct(x: float) -> str:
    return f"{100 * x:.0f}%" if x >= 0.095 or x == 0 else f"{100 * x:.1f}%"


def _fmt_val(x: float) -> str:
    ax = abs(x)
    if ax >= 1000:
        return f"{x:,.0f}"
    if ax >= 10:
        return f"{x:.1f}"
    return f"{x:.2f}"


class NAReport:
    """Result of :func:`scan`. Print it, or use :meth:`to_frame`, :meth:`fix` and :meth:`plot`."""

    def __init__(self, df: pd.DataFrame, columns: list[ColumnReport], findings: dict[object, ColumnFindings],
                 revealed: pd.DataFrame, empty_rows: list, together: list[tuple[object, object, float]],
                 target: object, settings: dict[str, Any]):
        self._df = df
        self.columns = columns
        self.findings = findings
        self.revealed = revealed
        self.empty_rows = empty_rows
        self.together = together
        self.target = target
        self._settings = settings
        self.fix_log: list[str] = []
        self.fixer = None

    # ------------------------------------------------------------------ accessors
    def __getitem__(self, column: object) -> ColumnReport:
        for c in self.columns:
            if c.column == column:
                return c
        raise KeyError(column)

    @property
    def n_missing(self) -> int:
        return sum(c.n_missing for c in self.columns)

    @property
    def n_hidden(self) -> int:
        return sum(c.n_hidden for c in self.columns)

    @property
    def plan(self) -> dict[object, dict[str, Any]]:
        """The recommended action for every column (edit it, then pass to :meth:`fix`)."""
        return {c.column: c.plan() for c in self.columns}

    def to_frame(self, all_columns: bool = False) -> pd.DataFrame:
        """One row per column: where values are missing, the pattern, and the recommended fix."""
        rows = []
        for c in self.columns:
            if c.n_missing == 0 and not all_columns:
                continue
            rows.append({
                "column": c.column, "kind": c.kind, "missing": c.n_missing, "pct": round(100 * c.pct, 1),
                "real_nan": c.n_nan, "hidden": c.n_hidden,
                "hidden_values": ", ".join(f"{k} x{v}" for k, v in c.hidden_values.items()),
                "rows": ", ".join(map(str, c.rows)), "pattern": c.pattern, "depends_on": c.relation,
                "fix": c.fix_text, "reason": c.reason,
            })
        return pd.DataFrame(rows)

    def where(self, column: object) -> pd.Index:
        """Index labels of every row where ``column`` is missing (real or hidden)."""
        return self.revealed.index[self.revealed[column].isna().to_numpy()]

    def summary(self) -> str:
        n, p = self._df.shape
        total = n * p
        lines = [f"nacheck: {n:,} rows x {p} columns · {self.n_missing:,} missing values "
                 f"({_fmt_pct(self.n_missing / total if total else 0)}), of which {self.n_hidden:,} were hidden"]
        if self.n_missing == 0:
            lines.append("No missing values found, real or hidden.")
            return "\n".join(lines)
        for c in self.columns:
            if c.n_hidden or c.numeric_as_text:
                bits = ", ".join(f"{k} x{v}" for k, v in c.hidden_values.items())
                msg = f"[HIDDEN] {c.column}: {bits}" if bits else f"[HIDDEN] {c.column}:"
                if c.numeric_as_text:
                    msg += " (numbers stored as text)"
                if c.distortion:
                    msg += f" -> {c.distortion}"
                lines.append(msg)
        lines.append("")
        for c in self.columns:
            if c.n_missing == 0:
                continue
            head = f"{c.column}: {c.n_missing:,} missing ({_fmt_pct(c.pct)})"
            if c.rows:
                more = ", ..." if c.n_missing > len(c.rows) else ""
                head += f" in rows {', '.join(map(str, c.rows))}{more}"
            lines.append(head)
            if c.relation:
                lines.append(f"    why:  {c.relation}")
            if c.target_relation:
                lines.append(f"    note: {c.target_relation}")
            lines.append(f"    fix:  {c.fix_text}  ({c.reason})")
        for a, b, j in self.together:
            lines.append(f"[TOGETHER] {a!s} and {b!s} are missing in the same rows ({100 * j:.0f}% overlap):"
                         " probably one skipped section or failed source")
        if self.empty_rows:
            show = ", ".join(map(str, self.empty_rows[:5])) + (", ..." if len(self.empty_rows) > 5 else "")
            lines.append(f"[ROWS] {len(self.empty_rows)} rows are mostly empty (>= 50% missing): {show} -> drop them")
        lines.append("")
        lines.append("Apply all fixes:  clean = report.fix()")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return self.summary()

    def _repr_html_(self) -> str:
        import html

        return f"<pre>{html.escape(self.summary())}</pre>"

    # ------------------------------------------------------------------ fixing
    def fix(self, plan: dict[object, dict[str, Any] | str] | None = None, *, drop_empty_rows: bool = True,
            verbose: bool = False) -> pd.DataFrame:
        """Apply the recommended fixes (optionally overriding some) and return a cleaned copy.

        ``plan`` can override any column, e.g. ``{"age": "median", "city": {"action": "constant",
        "value": "Unknown"}}``. The fitted :class:`Fixer` is kept in ``report.fixer`` so you can apply the
        *same* fill values to new data (``report.fixer.transform(test_df)``) without leakage.
        """
        from ._fix import Fixer

        full = self.plan
        for col, spec in (plan or {}).items():
            if col not in full:
                raise KeyError(f"unknown column {col!r}")
            if isinstance(spec, str):
                spec = {"action": spec}
            merged = {"action": full[col]["action"], "by": None, "value": None, "indicator": False}
            merged.update(spec)
            if merged["action"] not in ACTIONS:
                raise ValueError(f"unknown action {merged['action']!r}; choose from {ACTIONS}")
            if merged["action"] == "group_median" and merged.get("by") is None:
                raise ValueError("group_median needs 'by'")
            if merged["action"] == "constant" and merged.get("value") is None:
                merged["value"] = "Missing"
            full[col] = merged
        fixer = Fixer(full, findings=self.findings, target=self.target, drop_empty_rows=drop_empty_rows)
        out = fixer.fit_transform(self._df)
        self.fixer = fixer
        self.fix_log = fixer.log
        if verbose:
            print("\n".join(self.fix_log))
        return out

    def plot(self, ax=None, max_rows: int = 400):
        """Missing-value map: one column per variable, dark cells are missing (hidden ones in orange)."""
        from ._plot import plot_report

        return plot_report(self, ax=ax, max_rows=max_rows)


# ---------------------------------------------------------------------- analysis
def _relations(col: object, miss: np.ndarray, df: pd.DataFrame, kinds: dict[object, str], target: object,
               alpha: float) -> tuple[str, float, str]:
    """Strongest column that predicts whether ``col`` is missing. Returns (description, p_adj, other)."""
    best = ("", 1.0, None)
    candidates = [o for o in df.columns if o != col and o != target and kinds[o] in ("numeric", "categorical",
                                                                                      "boolean")]
    k = max(len(candidates), 1)
    for o in candidates:
        s = df[o]
        ok = s.notna().to_numpy()
        if ok.sum() < 10 or ok.mean() < 0.5:
            continue
        m = miss[ok]
        if m.sum() < 5 or (~m).sum() < 5:
            continue
        if kinds[o] == "numeric":
            v = s.to_numpy(dtype=float, na_value=np.nan)[ok]
            d, p = welch(v[m], v[~m])
            if abs(d) < 0.2:
                continue
            p_adj = min(1.0, p * k)
            if p_adj < best[1]:
                hi = "higher" if d > 0 else "lower"
                desc = (f"missing more often when {o!s} is {hi} (mean {_fmt_val(v[m].mean())} when missing vs "
                        f"{_fmt_val(v[~m].mean())} when present)")
                best = (desc, p_adj, o)
        else:
            g = s.astype(str).to_numpy()[ok]
            stat, p = chi2_independence(m, g)
            rates = pd.Series(m).groupby(g).mean()
            if len(rates) < 2:
                continue
            top = rates.idxmax()
            others = m[g != top].mean() if (g != top).any() else 0.0
            if rates[top] < 1.5 * others and rates[top] - others < 0.1:
                continue
            p_adj = min(1.0, p * k)
            if p_adj < best[1]:
                desc = (f"missing {_fmt_pct(rates[top])} of the time when {o!s} = {top!s} vs "
                        f"{_fmt_pct(others)} otherwise")
                best = (desc, p_adj, o)
    if best[1] >= alpha:
        return "", best[1], None
    return best


def _group_column(col: object, values: np.ndarray, df: pd.DataFrame, kinds: dict[object, str], target: object,
                  min_eta: float) -> tuple[object, float]:
    best, best_eta = None, 0.0
    for o in df.columns:
        if o in (col, target) or kinds[o] not in ("categorical", "boolean"):
            continue
        s = df[o]
        if s.isna().mean() > 0.05 or s.nunique() < 2 or s.nunique() > 20:
            continue
        g = s.astype(str).to_numpy()
        ok = s.notna().to_numpy()
        eta = eta_squared(values[ok], g[ok])
        if eta > best_eta:
            best, best_eta = o, eta
    return (best, best_eta) if best_eta >= min_eta else (None, best_eta)


def scan(df: pd.DataFrame, target: object = None, *, time_col: object = None,
         text_sentinels: Iterable[str] = (), numeric_sentinels: Iterable[float] = (), ignore: Iterable[object] = (),
         drop_column_above: float = 0.6, alpha: float = 0.01, max_rows_shown: int = 5) -> NAReport:
    """Find every missing value (real and hidden), explain where and why, and recommend a fix per column.

    Parameters
    ----------
    df : DataFrame
    target : column you want to predict, if any. Its missing rows are dropped (never filled), and
        nacheck checks whether missingness in other columns predicts it.
    time_col : column holding time, for time-series data (or use a DatetimeIndex). Numeric columns are then
        interpolated and others carried forward.
    text_sentinels, numeric_sentinels : extra values that mean "missing" in your data (e.g. ``"n.k."``, ``-7``).
    ignore : values that look like missing codes but are real in your data (e.g. ``"None"`` or ``99``).
    drop_column_above : recommend dropping a column when more than this share is missing.
    alpha : significance level for "missingness depends on another column".
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("scan() needs a pandas DataFrame")
    if target is not None and target not in df.columns:
        raise KeyError(f"target column {target!r} not found")
    if time_col is not None and time_col not in df.columns:
        raise KeyError(f"time_col {time_col!r} not found")
    if df.columns.duplicated().any():
        raise ValueError("column names must be unique")

    findings = find_hidden(df, text_sentinels=text_sentinels, numeric_sentinels=numeric_sentinels, ignore=ignore)
    revealed = _apply_reveal(df, findings)
    kinds = {c: _kind(revealed[c], c) for c in revealed.columns}
    is_ts = time_col is not None or isinstance(df.index, pd.DatetimeIndex)
    n = len(df)
    miss_all = revealed.isna().to_numpy()

    reports: list[ColumnReport] = []
    for j, col in enumerate(revealed.columns):
        f = findings.get(col)
        miss = miss_all[:, j]
        n_hidden = f.n_hidden if f else 0
        rep = ColumnReport(column=col, kind=kinds[col], n_rows=n, n_nan=int(miss.sum()) - n_hidden,
                           n_hidden=n_hidden, hidden_values=f.values() if f else {},
                           numeric_as_text=bool(f and f.numeric_as_text))
        rep.rows = list(revealed.index[miss][:max_rows_shown])
        # how hidden numeric codes distort the mean
        if f and f.numeric_values and kinds[col] == "numeric":
            raw = df[col]
            raw = pd.to_numeric(raw.astype("string").str.strip().str.replace(",", "", regex=False),
                                errors="coerce") if _is_texty(raw) else raw.astype(float)
            m_raw, m_clean = float(np.nanmean(raw.to_numpy(dtype=float, na_value=np.nan))), float(revealed[col].mean())
            codes = "/".join(_fmt_num(k) for k in f.numeric_values)
            rep.distortion = f"{codes} pulls the mean from {_fmt_val(m_clean)} to {_fmt_val(m_raw)}"
        if rep.n_missing == 0:
            rep.pattern, rep.action, rep.reason = "none", "keep", "no missing values"
            reports.append(rep)
            continue
        if 0 < miss.sum() < n:
            desc, p_adj, _ = _relations(col, miss, revealed, kinds, target, alpha)
            rep.relation, rep.relation_p = desc, p_adj
            rep.pattern = "depends" if desc else "random"
            if target is not None and col != target and kinds.get(target) in ("numeric", "boolean"):
                t = revealed[target].to_numpy(dtype=float, na_value=np.nan)
                d, p = welch(t[miss], t[~miss])
                if p < alpha and abs(d) >= 0.1:
                    rep.target_relation = (f"rows missing {col!s} have a {'higher' if d > 0 else 'lower'} "
                                           f"{target!s} ({_fmt_val(np.nanmean(t[miss]))} vs "
                                           f"{_fmt_val(np.nanmean(t[~miss]))}): the gap itself is informative")
                    if rep.pattern == "random":
                        rep.pattern = "target"
        _recommend(rep, revealed, kinds, target, is_ts, drop_column_above)
        reports.append(rep)

    # rows that are mostly empty
    frac = miss_all.mean(1) if miss_all.size else np.zeros(n)
    empty_rows = list(revealed.index[frac >= 0.5]) if revealed.shape[1] >= 4 else []
    # columns missing together
    together = []
    cols = [r.column for r in reports if 5 <= r.n_missing < n]
    idx = {c: i for i, c in enumerate(revealed.columns)}
    for a_i, a in enumerate(cols):
        for b in cols[a_i + 1:]:
            ma, mb = miss_all[:, idx[a]], miss_all[:, idx[b]]
            inter, union = (ma & mb).sum(), (ma | mb).sum()
            j = inter / union if union else 0.0
            if j >= 0.6:
                together.append((a, b, float(j)))
    together.sort(key=lambda t: -t[2])
    settings = {"time_col": time_col, "drop_column_above": drop_column_above, "alpha": alpha}
    return NAReport(df, reports, findings, revealed, empty_rows, together, target, settings)


def _recommend(rep: ColumnReport, revealed: pd.DataFrame, kinds: dict[object, str], target: object, is_ts: bool,
               drop_above: float) -> None:
    col, pct, kind = rep.column, rep.pct, rep.kind
    informative = rep.pattern in ("depends", "target")
    if col == target:
        rep.action, rep.reason = "drop_rows", "never fill the target you want to predict"
        return
    if pct > drop_above:
        rep.action, rep.reason = "drop_column", f"{_fmt_pct(pct)} missing is too much to fill reliably"
        return
    if kind == "id":
        if pct <= 0.05:
            rep.action, rep.reason = "drop_rows", "identifiers cannot be guessed and few rows are affected"
        else:
            rep.action, rep.reason = "keep", "identifiers cannot be guessed; fix them at the source"
        return
    if is_ts and kind in ("numeric",):
        rep.action, rep.reason = "interpolate", "time series: neighbouring values are the best guess"
        return
    if is_ts:
        rep.action, rep.reason = "ffill", "time series: the last known value is the best guess"
        return
    if kind == "datetime":
        if pct <= 0.05:
            rep.action, rep.reason = "drop_rows", "few rows, and dates cannot be safely guessed"
        else:
            rep.action, rep.reason = "keep", "dates cannot be safely guessed; handle these rows by hand"
        return
    if kind == "numeric":
        if pct <= 0.01 and not informative:
            rep.action, rep.reason = "drop_rows", "very few rows and the gaps look random, so dropping is safe"
            return
        v = revealed[col].to_numpy(dtype=float, na_value=np.nan)
        by, eta = _group_column(col, v, revealed, kinds, target, 0.10)
        sk = skewness(v)
        if by is not None:
            rep.action, rep.by = "group_median", by
            rep.reason = f"{by!s} explains {100 * eta:.0f}% of its variation, so one overall value would be wrong"
        elif abs(sk) > 1:
            rep.action, rep.reason = "median", f"skewed (skewness {sk:.1f}), so the median is more typical"
        else:
            rep.action, rep.reason = "mean", "roughly symmetric and the gaps look random"
        if informative and pct >= 0.02:
            rep.indicator = True
            rep.reason += "; the flag keeps the information that it was missing"
        return
    if kind == "boolean":
        rep.action, rep.reason = "mode", "yes/no column, the most common answer"
        if informative and pct >= 0.02:
            rep.indicator = True
            rep.reason += "; the flag keeps the information that it was missing"
        return
    # categorical / text
    if kind == "text":
        rep.action, rep.fill_value = "constant", "Missing"
        rep.reason = "free text or unique values (names, phones, emails) cannot be guessed, so mark them"
        return
    if pct < 0.05 and not informative:
        rep.action, rep.reason = "mode", "few gaps and they look random"
    else:
        rep.action, rep.fill_value = "constant", "Missing"
        rep.reason = ("missingness carries information, so keep it as its own category" if informative
                      else "too many gaps to give them all the most common value")
