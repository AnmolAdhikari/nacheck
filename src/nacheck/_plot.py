"""Missing-value map."""

from __future__ import annotations

import numpy as np


def plot_report(report, ax=None, max_rows: int = 400):
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
    except ImportError as exc:  # pragma: no cover
        raise ImportError("plotting needs matplotlib: pip install 'nacheck[plot]'") from exc
    df = report._df
    cols = list(df.columns)
    real = df.isna().to_numpy()
    hidden = np.zeros_like(real)
    for j, c in enumerate(cols):
        f = report.findings.get(c)
        if f is not None and f.hidden_mask is not None:
            hidden[:, j] = f.hidden_mask
    grid = np.where(hidden, 2, np.where(real, 1, 0))
    if len(grid) > max_rows:
        idx = np.linspace(0, len(grid) - 1, max_rows).astype(int)
        grid = grid[idx]
    if ax is None:
        _, ax = plt.subplots(figsize=(max(5, 0.55 * len(cols)), 4))
    ax.imshow(grid, aspect="auto", interpolation="nearest",
              cmap=ListedColormap(["#eef2f7", "#1e293b", "#e8590c"]), vmin=0, vmax=2)
    ax.set_xticks(range(len(cols)), [str(c) for c in cols], rotation=45, ha="right", fontsize=8)
    ax.set_yticks([])
    ax.set_ylabel(f"rows ({len(df):,})")
    pct = [f"{100 * r.pct:.0f}%" for r in report.columns]
    for j, p in enumerate(pct):
        ax.text(j, -0.02 * len(grid) - 1, p, ha="center", va="bottom", fontsize=7, color="#334155")
    ax.set_title("Missing values: dark = real NaN, orange = hidden (-999, 'N/A', ...)", fontsize=9, pad=14)
    for s in ax.spines.values():
        s.set_visible(False)
    return ax
