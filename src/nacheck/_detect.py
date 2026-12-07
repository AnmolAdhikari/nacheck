"""Finding missing values that are disguised as real data."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

#: Text values that usually mean "missing" (compared case-insensitively after stripping spaces).
TEXT_SENTINELS: frozenset[str] = frozenset({
    "", "na", "n/a", "n.a.", "n.a", "nan", "null", "none", "nil", "-", "--", "---", "?", "??",
    "missing", "unknown", "unk", "not available", "not applicable", "no data", "no answer",
    "undefined", "#n/a", "#na", "#value!", "#null!", "#div/0!", ".", "blank", "empty", "not known",
    "dont know", "don't know", "refused", "not stated", "n.d.", "nd",
})

#: Numeric codes often used for "missing" in surveys and exports.
NUMERIC_SENTINELS: frozenset[float] = frozenset({
    -1.0, -9.0, -99.0, -999.0, -9999.0, -99999.0, -999999.0,
    99.0, 999.0, 9999.0, 99999.0, 999999.0, 9999999.0,
})

_ALL_NINES = re.compile(r"^-?9{2,}(\.0+)?$")


@dataclass
class ColumnFindings:
    """Hidden missing values found in one column."""

    column: object
    text_values: dict[str, int] = field(default_factory=dict)      # raw string -> count
    numeric_values: dict[float, int] = field(default_factory=dict)  # code -> count
    numeric_as_text: bool = False
    hidden_mask: np.ndarray | None = None

    @property
    def n_hidden(self) -> int:
        return 0 if self.hidden_mask is None else int(self.hidden_mask.sum())

    def values(self) -> dict[object, int]:
        out: dict[object, int] = {}
        out.update({repr(k): v for k, v in self.text_values.items()})
        for k, v in self.numeric_values.items():
            out[_fmt_num(k)] = v
        return out


def _fmt_num(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else repr(float(x))


def _is_texty(s: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)


def _numeric_sentinel_mask(values: pd.Series, extra: Iterable[float], min_count: int) -> tuple[np.ndarray,
                                                                                               dict[float, int]]:
    """Mask of numeric codes that look like "missing" in a float series (NaN-free positions only)."""
    v = values.to_numpy(dtype=float, na_value=np.nan)
    present = ~np.isnan(v)
    mask = np.zeros(len(v), dtype=bool)
    found: dict[float, int] = {}
    if present.sum() < 5:
        return mask, found
    extra = {float(e) for e in extra}
    uniq, counts = np.unique(v[present], return_counts=True)
    for code, cnt in zip(uniq, counts, strict=True):
        code = float(code)
        is_candidate = code in NUMERIC_SENTINELS or bool(_ALL_NINES.match(_fmt_num(code))) or code in extra
        if not is_candidate:
            continue
        if code in extra:
            hit = v == code
            mask |= hit
            found[code] = int(cnt)
            continue
        rest = v[present & (v != code)]
        if len(rest) < 5:
            continue
        q1, q3 = np.percentile(rest, [25, 75])
        iqr = q3 - q1
        if iqr == 0:
            iqr = float(np.std(rest)) or 1.0
        far = code < q1 - 3 * iqr or code > q3 + 3 * iqr
        if code == -1.0:
            # -1 only counts if it is the sole negative value in an otherwise non-negative column
            far = bool((rest >= 0).all()) and cnt >= 3
        if far and cnt >= min_count:
            mask |= v == code
            found[code] = int(cnt)
    return mask, found



def _to_number(s: pd.Series) -> pd.Series:
    """Parse numbers written as text: strips spaces, thousands commas and a trailing percent sign
    (so "1,234" -> 1234 and "64.10%" -> 64.1, matching a plain 47.2 in the same column)."""
    t = s.astype("string").str.strip().str.replace(",", "", regex=False)
    t = t.str.replace(r"^(-?[0-9.]+)\s*%$", r"\1", regex=True)
    return pd.to_numeric(t, errors="coerce")

def find_hidden(df: pd.DataFrame, *, text_sentinels: Iterable[str] = (), numeric_sentinels: Iterable[float] = (),
                ignore: Iterable[object] = (), min_count: int = 2) -> dict[object, ColumnFindings]:
    """Find disguised missing values in every column.

    Returns ``{column: ColumnFindings}`` for columns where something was found.
    """
    texts = {t.strip().lower() for t in TEXT_SENTINELS} | {str(t).strip().lower() for t in text_sentinels}
    ignore_txt = {str(i).strip().lower() for i in ignore}
    texts -= ignore_txt
    nums = [float(n) for n in numeric_sentinels]
    ignore_num = set()
    for i in ignore:
        try:
            ignore_num.add(float(i))
        except (TypeError, ValueError):
            pass
    out: dict[object, ColumnFindings] = {}
    for col in df.columns:
        s = df[col]
        f = ColumnFindings(col)
        mask = np.zeros(len(s), dtype=bool)
        if _is_texty(s):
            notna = s.notna().to_numpy()
            as_str = s.astype("string")
            norm = as_str.str.strip().str.lower()
            is_txt = norm.isin(texts).fillna(False).to_numpy(dtype=bool) & notna
            if is_txt.any():
                raw_counts = as_str[is_txt].value_counts()
                f.text_values = {str(k): int(v) for k, v in raw_counts.items()}
                mask |= is_txt
            # numbers stored as text?
            rest = s[notna & ~is_txt]
            if len(rest):
                parsed = _to_number(rest)
                ok_num = parsed.dropna()
                looks_code = (len(ok_num) > 20 and (ok_num == ok_num.round()).all()
                              and ok_num.nunique() >= 0.95 * len(ok_num)
                              and rest.astype("string").str.strip().str.len().median() >= 7)
                if parsed.notna().mean() >= 0.9 and parsed.notna().sum() >= 5 and not looks_code:
                    f.numeric_as_text = True
                    # leftover words in a numeric column ("absent", "pending", ...) are missing too
                    words = rest[parsed.isna().to_numpy()]
                    if len(words):
                        wc = words.astype("string").value_counts()
                        for k, v in wc.items():
                            f.text_values[str(k)] = f.text_values.get(str(k), 0) + int(v)
                        mask[s.index.get_indexer(words.index)] = True
                    full = pd.Series(np.nan, index=s.index, dtype=float)
                    full.loc[rest.index] = parsed.to_numpy(dtype=float, na_value=np.nan)
                    nm, found = _numeric_sentinel_mask(full, nums, min_count)
                    nm &= ~np.isin(full.to_numpy(), list(ignore_num)) if ignore_num else True
                    found = {k: v for k, v in found.items() if k not in ignore_num}
                    f.numeric_values = found
                    mask |= nm
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            nm, found = _numeric_sentinel_mask(s.astype(float), nums, min_count)
            found = {k: v for k, v in found.items() if k not in ignore_num}
            if ignore_num:
                nm &= ~np.isin(s.to_numpy(dtype=float, na_value=np.nan), list(ignore_num))
            f.numeric_values = found
            mask |= nm
        if mask.any() or f.numeric_as_text:
            f.hidden_mask = mask
            out[col] = f
    return out


def reveal(df: pd.DataFrame, *, text_sentinels: Iterable[str] = (), numeric_sentinels: Iterable[float] = (),
           ignore: Iterable[object] = (), min_count: int = 2) -> pd.DataFrame:
    """Return a copy of ``df`` where every disguised missing value is a real ``NaN``.

    Columns that held numbers as text (because of entries like ``"N/A"``) are converted to numbers.
    """
    found = find_hidden(df, text_sentinels=text_sentinels, numeric_sentinels=numeric_sentinels,
                        ignore=ignore, min_count=min_count)
    return _apply_reveal(df, found)


def _apply_reveal(df: pd.DataFrame, found: dict[object, ColumnFindings]) -> pd.DataFrame:
    out = df.copy()
    for col, f in found.items():
        s = out[col]
        mask = f.hidden_mask if f.hidden_mask is not None else np.zeros(len(s), dtype=bool)
        if f.numeric_as_text:
            num = _to_number(s)
            num = num.astype(float)
            num[mask] = np.nan
            out[col] = num
        elif pd.api.types.is_numeric_dtype(s):
            out[col] = s.astype(float).mask(mask)
        else:
            out[col] = s.mask(mask)
    return out
