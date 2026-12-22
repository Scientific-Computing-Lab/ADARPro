"""Feature definitions loaded by window_fields.py."""

def thermo(seq: str, lp: int):
    """Return the 5 ensemble features for one crop; (NaNs) on failure."""
    s = seq.replace("T", "U").replace("t", "u")
    n = len(s)
    fc = RNA.fold_compound(s)
    _struct, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    _pp, pf = fc.pf()                         # pf = ensemble free energy
    bpp = fc.bpp()                            # 1-indexed; bpp[i][j] defined for i<j
    ent = fc.positional_entropy()             # 1-indexed, length n+1
    t = lp + 1                                # target, 1-indexed
    # total pairing probability of the target
    pair_prob = 0.0
    for j in range(1, n + 1):
        if j == t:
            continue
        a, b = (t, j) if t < j else (j, t)
        try:
            pair_prob += bpp[a][b]
        except (IndexError, TypeError):
            pass
    target_ent = ent[t] if t < len(ent) else float("nan")
    # mean entropy over non-N positions (exclude the synthetic linker)
    real = [ent[k + 1] for k in range(n) if s[k] != "N" and (k + 1) < len(ent)]
    mean_ent = sum(real) / len(real) if real else float("nan")
    return pair_prob, target_ent, mean_ent, mfe, pf
