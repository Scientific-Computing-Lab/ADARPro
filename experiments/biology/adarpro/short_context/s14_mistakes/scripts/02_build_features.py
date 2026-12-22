"""Feature definitions extracted by name for the benchmark pipelines."""
def unpaired_runs(pm: dict, lo: int, hi: int) -> list[tuple[int, int]]:
    """Maximal runs of unpaired (not-in-pairmap) positions within [lo,hi] inclusive."""
    runs = []
    i = lo
    while i <= hi:
        if i not in pm:
            j = i
            while j + 1 <= hi and (j + 1) not in pm:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs

def stem_length_at(pm: dict, pos: int) -> int:
    """Length of the contiguous stacked helix the base at `pos` belongs to (0 if unpaired).
    Walk both directions while positions keep pairing to consecutively-decreasing partners."""
    if pos not in pm:
        return 0
    length = 1

    i, p = pos, pm[pos]
    while (i + 1) in pm and pm.get(i + 1) == p - 1:
        length += 1; i += 1; p -= 1

    i, p = pos, pm[pos]
    while (i - 1) in pm and pm.get(i - 1) == p + 1:
        length += 1; i -= 1; p += 1
    return length

def local_base_content(seq: str, pos: int, radius: int = 10) -> tuple[float, float]:
    """(GC fraction, A fraction) in seq[pos-radius : pos+radius+1], ignoring 'N'."""
    lo, hi = max(0, pos - radius), min(len(seq) - 1, pos + radius)
    w = [c for c in seq[lo:hi + 1] if c != "N"]
    if not w:
        return np.nan, np.nan
    gc = sum(c in "GC" for c in w) / len(w)
    a = sum(c == "A" for c in w) / len(w)
    return gc, a

def _runs_and_nearest(pm: dict, lo: int, hi: int, ppos: int):
    """count of unpaired runs in [lo,hi], and (dist,size) of the one nearest to ppos; (0,None) if none."""
    if lo > hi:
        return 0, None
    runs = unpaired_runs(pm, lo, hi)
    if not runs:
        return 0, None
    nd, ns = None, None
    for (a, b) in runs:
        d = (ppos - b) if b < ppos else (a - ppos)
        if nd is None or d < nd:
            nd, ns = d, (b - a + 1)
    return len(runs), (nd, ns)

def parent_features(pm: dict, ppos: int, ls: int, le: int, plen: int, a0: int, a1: int) -> dict:
    """INVISIBLE Tier-1 geometry in the ORIGINAL parent frame. LOOP features are restricted to the
    parent arm OUTSIDE the crop window [a0,a1] — i.e. the loop context the short model canNOT see
    (small loops inside the crop are VISIBLE and handled in crop_features). ls,le = linker span."""
    before = ppos < ls
    arm_lo, arm_hi = (0, ls - 1) if before else (le + 1, plen - 1)
    dist_to_linker = (ls - ppos) if before else (ppos - le)
    dist_to_outer_end = ppos if before else (plen - 1 - ppos)
    dist_nearest_arm_end = min(dist_to_linker, dist_to_outer_end)
    span = max(1, arm_hi - arm_lo)
    rel_pos_in_arm = ((ppos - arm_lo) / span) if before else ((arm_hi - ppos) / span)


    end_seg = (arm_lo, a0 - 1) if before else (a1 + 1, arm_hi)
    link_seg = (a1 + 1, arm_hi) if before else (arm_lo, a0 - 1)
    n_end, near_end = _runs_and_nearest(pm, end_seg[0], end_seg[1], ppos)
    n_link, near_link = _runs_and_nearest(pm, link_seg[0], link_seg[1], ppos)
    cands = [x for x in (near_end, near_link) if x is not None]
    if cands:
        nd, ns = min(cands, key=lambda t: t[0])
    else:
        nd, ns = np.nan, 0
    return dict(
        inv_dist_to_linker=dist_to_linker,
        inv_dist_to_nearest_mol_end=dist_to_outer_end,
        inv_dist_nearest_arm_end=dist_nearest_arm_end,
        inv_rel_pos_in_arm=rel_pos_in_arm,
        inv_n_loops_beyond_crop_end=n_end,
        inv_n_loops_beyond_crop_linker=n_link,
        inv_nearest_beyond_crop_loop_dist=nd,
        inv_nearest_beyond_crop_loop_size=ns,
    )

def crop_features(seq: str, struct: str, lp: int) -> dict:
    """VISIBLE Tier-2/3 features in the crop frame (what the model consumes)."""
    pm, _ = build_pair_map(struct)
    paired = lp in pm
    partner_base = seq[pm[lp]] if paired else None
    if paired:
        pair_class = "AU_WC" if is_complement("A", partner_base) else "noncanonical"
    else:
        pair_class = "unpaired"

    if not paired:
        dist_unpaired = 0
    else:
        d = 1
        while True:
            left = lp - d; right = lp + d
            if (left >= 0 and left not in pm) or (right < len(struct) and right not in pm):
                break
            if left < 0 and right >= len(struct):
                d = np.nan; break
            d += 1
        dist_unpaired = d
    nn5 = seq[lp - 1] if lp - 1 >= 0 else None
    nn3 = seq[lp + 1] if lp + 1 < len(seq) else None
    gc, aC = local_base_content(seq, lp, 10)


    runs = [(a, b) for (a, b) in unpaired_runs(pm, 0, len(struct) - 1) if "N" not in seq[a:b + 1]]
    n_bulges = sum(1 for (a, b) in runs if (b - a + 1) <= 3)
    n_small_loops = sum(1 for (a, b) in runs if 2 <= (b - a + 1) <= 6)
    n_loops_crop = len(runs)

    nearest_loop_size = 0
    best = None
    for (a, b) in runs:
        d = 0 if a <= lp <= b else (lp - b if b < lp else a - lp)
        if best is None or d < best:
            best, nearest_loop_size = d, (b - a + 1)
    return dict(
        vis_target_paired=int(paired),
        vis_partner_base=partner_base if partner_base else "none",
        vis_pair_class=pair_class,
        vis_nn_5p=nn5 if nn5 else "none",
        vis_nn_3p=nn3 if nn3 else "none",
        vis_stem_len=stem_length_at(pm, lp),
        vis_dist_nearest_unpaired=dist_unpaired,
        vis_local_gc=gc,
        vis_local_a=aC,
        vis_n_bulges_in_crop=n_bulges,
        vis_n_small_loops_2_6=n_small_loops,
        vis_n_loops_in_crop=n_loops_crop,
        vis_nearest_loop_size=nearest_loop_size,
    )
