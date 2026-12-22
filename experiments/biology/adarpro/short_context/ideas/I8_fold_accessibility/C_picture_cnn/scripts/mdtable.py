"""Minimal markdown table writer (the adaredit environment lacks `tabulate`; it is shared, so nothing is installed)."""
from __future__ import annotations

import pandas as pd


def md(df: pd.DataFrame, floatfmt: str = "{:.6g}") -> str:
    """DataFrame -> GitHub markdown table."""
    def f(v):
        if isinstance(v, float):
            return floatfmt.format(v)
        return str(v)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(f(v) for v in row) + " |")
    return "\n".join(lines)
