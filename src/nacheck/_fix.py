"""Apply a missing-value plan, learning fill values on one dataset and reusing them on others."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ._detect import ColumnFindings, _fmt_num, _is_texty


class Fixer:
    """Learns fill values with :meth:`fit` and applies them with :meth:`transform` (scikit-learn style).

    Fit on training data and transform test data with the *same* medians, means and categories, so no
    information leaks from test into train.
    """

    def __init__(self, plan: dict[object, dict[str, Any]], findings: dict[object, ColumnFindings] | None = None,
                 target: object = None, drop_empty_rows: bool = True):
        self.plan = plan
        self.target = target
        self.drop_empty_rows = drop_empty_rows
        # remember which codes meant "missing" so new data is cleaned the same way
        self._text_codes: dict[object, set[str]] = {}
        self._num_codes: dict[object, set[float]] = {}
        self._as_number: set[object] = set()
        for col, f in (findings or {}).items():
            self._text_codes[col] = set(f.text_values)
            self._num_codes[col] = set(f.numeric_values)
            if f.numeric_as_text:
                self._as_number.add(col)
        self.fill_: dict[object, Any] = {}
        self.log: list[str] = []
        self._fitted = False

    # -------------------------------------------------------------- helpers
    def _reveal(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in out.columns:
            s = out[col]
            if col in self._text_codes and self._text_codes[col] and _is_texty(s):
                s = s.mask(s.astype("string").isin(self._text_codes[col]).fillna(False).to_numpy(dtype=bool))
            if col in self._as_number:
                s = pd.to_numeric(s.astype("string").str.strip().str.replace(",", "", regex=False),
                                  errors="coerce").astype(float)
            if self._num_codes.get(col) and pd.api.types.is_numeric_dtype(s):
                s = s.astype(float)
                s = s.mask(s.isin(self._num_codes[col]))
            out[col] = s
        return out

    def fit(self, df: pd.DataFrame) -> Fixer:
        data = self._reveal(df)
        for col, spec in self.plan.items():
            if col not in data.columns:
                continue
            a = spec["action"]
            s = data[col]
            if a == "mean":
                self.fill_[col] = float(s.mean())
            elif a == "median":
                self.fill_[col] = float(s.median())
            elif a == "mode":
                m = s.mode(dropna=True)
                self.fill_[col] = m.iloc[0] if len(m) else None
            elif a == "constant":
                self.fill_[col] = spec.get("value", "Missing")
            elif a == "group_median":
                by = spec["by"]
                self.fill_[col] = {"groups": s.groupby(data[by].astype(str)).median().to_dict(),
                                   "overall": float(s.median())}
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame, *, drop_rows: bool = True) -> pd.DataFrame:
        """Clean ``df`` with the learned values. Set ``drop_rows=False`` on data you must keep whole."""
        if not self._fitted:
            raise RuntimeError("call fit() first")
        log: list[str] = []
        data = self._reveal(df)
        n_codes = sum(len(v) for v in self._text_codes.values()) + sum(len(v) for v in self._num_codes.values())
        if n_codes or self._as_number:
            hidden = int(data.isna().sum().sum() - df.isna().sum().sum())
            log.append(f"revealed {hidden:,} hidden missing values as NaN")
        # 1. drop columns
        drop_cols = [c for c, s in self.plan.items() if s["action"] == "drop_column" and c in data.columns]
        if drop_cols:
            data = data.drop(columns=drop_cols)
            log.append(f"dropped column(s): {', '.join(map(str, drop_cols))}")
        # 2. drop mostly-empty rows
        if drop_rows and self.drop_empty_rows and data.shape[1] >= 4:
            empty = data.isna().mean(1) >= 0.5
            if empty.any():
                data = data[~empty]
                log.append(f"dropped {int(empty.sum())} mostly-empty row(s)")
        # 3. drop rows for drop_rows columns
        if drop_rows:
            cols = [c for c, s in self.plan.items() if s["action"] == "drop_rows" and c in data.columns]
            if cols:
                bad = data[cols].isna().any(axis=1)
                if bad.any():
                    data = data[~bad]
                    log.append(f"dropped {int(bad.sum())} row(s) missing {', '.join(map(str, cols))}")
        # 4. indicators (before filling)
        for col, spec in self.plan.items():
            if spec.get("indicator") and col in data.columns:
                data[f"{col}_was_missing"] = data[col].isna().astype(int)
        # 5. fill
        for col, spec in self.plan.items():
            if col not in data.columns:
                continue
            a = spec["action"]
            s = data[col]
            n_miss = int(s.isna().sum())
            if n_miss == 0 or a in ("keep", "drop_rows", "drop_column"):
                continue
            if a in ("mean", "median", "mode", "constant"):
                value = self.fill_[col]
                if a == "constant" and not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)
                                            or isinstance(s.dtype, pd.CategoricalDtype)):
                    s = s.astype(object)
                if isinstance(s.dtype, pd.CategoricalDtype) and value not in s.cat.categories:
                    s = s.cat.add_categories([value])
                data[col] = s.fillna(value)
                shown = _fmt_num(round(value, 3)) if isinstance(value, float) else repr(value)
                log.append(f"{col}: filled {n_miss:,} with the {a if a != 'constant' else 'value'} {shown}")
            elif a == "group_median":
                info = self.fill_[col]
                by = spec["by"]
                keys = data[by].astype(str)
                vals = keys.map(info["groups"]).astype(float).fillna(info["overall"])
                data[col] = s.fillna(vals)
                parts = ", ".join(f"{k} {_fmt_num(round(v, 2))}" for k, v in list(info["groups"].items())[:6])
                log.append(f"{col}: filled {n_miss:,} with the median by {by} ({parts})")
            elif a == "interpolate":
                filled = s.interpolate(limit_direction="both")
                data[col] = filled
                log.append(f"{col}: interpolated {n_miss:,}")
            elif a == "ffill":
                data[col] = s.ffill().bfill()
                log.append(f"{col}: carried forward {n_miss:,}")
        for col, spec in self.plan.items():
            if spec.get("indicator") and f"{col}_was_missing" in data.columns:
                log.append(f"added {col}_was_missing ({int(data[f'{col}_was_missing'].sum()):,} flagged)")
        left = int(data.isna().sum().sum())
        log.append(f"result: {data.shape[0]:,} rows x {data.shape[1]} columns, {left:,} missing values left")
        self.log = log
        return data

    def fit_transform(self, df: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        return self.fit(df).transform(df, **kwargs)
