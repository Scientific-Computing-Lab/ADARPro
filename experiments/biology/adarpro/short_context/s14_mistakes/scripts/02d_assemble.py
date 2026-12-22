"""Feature definitions loaded by window_fields.py."""

def topology(struct: str, seq: str) -> dict:
    """Coarse topology descriptors of the crop (ICLR exp7 proxy)."""
    pm, _ = build_pair_map(struct)
    n = len(struct)
    helix_fraction = len(pm) / n if n else np.nan
    # helices: opening pairs (i<j); a new helix starts when (i-1,j+1) is not also a pair
    openings = sorted((i, pm[i]) for i in pm if i < pm[i])
    n_helices = 0
    cur = 0
    longest = 0
    for (i, j) in openings:
        if (i - 1) in pm and pm.get(i - 1) == j + 1:
            cur += 1
        else:
            n_helices += 1
            cur = 1
        longest = max(longest, cur)
    # loops: unpaired runs excluding the N-linker
    runs = []
    k = 0
    while k < n:
        if k not in pm and seq[k] != "N":
            s = k
            while k + 1 < n and (k + 1) not in pm and seq[k + 1] != "N":
                k += 1
            runs.append(k - s + 1)
        k += 1
    n_unpaired = sum(1 for k in range(n) if k not in pm and seq[k] != "N")
    n_paired = len(pm)
    return {
        "vis_helix_fraction": helix_fraction,
        "vis_longest_helix": longest,
        "vis_n_helices": n_helices,
        "vis_loop_to_helix_ratio": (n_unpaired / n_paired) if n_paired else np.nan,
        "vis_mean_loop_len": (sum(runs) / len(runs)) if runs else 0.0,
    }
