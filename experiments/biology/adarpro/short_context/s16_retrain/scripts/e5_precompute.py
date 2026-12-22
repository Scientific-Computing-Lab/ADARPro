"""Feature definitions extracted by name for the benchmark pipelines."""
def pair_competition(g, s1, e1, s2, e2):
    """s15 05c_competition.py:66-80, line for line (05c cannot be imported: it runs its pipeline at import)."""
    out = {}
    idxs = {}
    for arm, s, e in (("1", s1, e1), ("2", s2, e2)):
        r, idx = S02B.best_repeat(g, s, e)
        out[f"strand{arm}"] = None if r is None else str(r["strand"])
        out[f"arm{arm}_same"] = np.nan if r is None else S02B.nearest(g, idx, r["strand"], True, s, e)
        idxs[arm] = idx
    lo_end = min(int(e1), int(e2))
    hi_start = max(int(s1), int(s2))
    btw = g[(g["start"] >= lo_end) & (g["end"] <= hi_start) & (~g.index.isin([i for i in idxs.values() if i is not None]))]
    out["between_n"] = int(len(btw))
    out["gap_bp_05c"] = max(hi_start - lo_end, 0)
    return out
