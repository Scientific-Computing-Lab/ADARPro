"""Feature definitions loaded by window_fields.py."""

WC = {frozenset("AU"), frozenset("GC")}

GU = {frozenset("GU")}

def pair_map(struct: str) -> dict:
    pm, st = {}, []
    for i, ch in enumerate(struct):
        if ch == "(":
            st.append(i)
        elif ch == ")":
            j = st.pop()
            pm[i], pm[j] = j, i
    return pm

def opposite(p: int, pm: dict, n: int):
    """(opposite position or None, type)."""
    if not 0 <= p < n:
        return None, "edge"
    if p in pm:
        return pm[p], "paired"
    lft = p - 1
    while lft >= 0 and lft not in pm:
        lft -= 1
    rgt = p + 1
    while rgt < n and rgt not in pm:
        rgt += 1
    if lft < 0 or rgt >= n:
        return None, "unstructured"
    a, b = pm[lft], pm[rgt]
    # an internal loop needs the two closing pairs nested on either side: lft<p<rgt<b<a (p on the 5' strand of the
    # helix) or b<a<lft<p<rgt (p on the 3' strand); otherwise (e.g. hairpin: rgt pairs lft) it is not one
    if not (b < a and (rgt < b or a < lft)) or any(q in pm for q in range(b + 1, a)):
        return None, "loop"            # hairpin / multi-loop / exterior; motif() relabels linker-closed loops
    p_side, o_side = rgt - lft - 1, a - b - 1
    if o_side == 0:
        return None, "bulge"
    if p_side == o_side:
        return a - (p - lft), "mismatch"      # antiparallel: one step right on p's strand = one step left opposite
    return None, "loop_asym"

def motif(seq: str, struct: str, t: int) -> dict:
    pm, n = pair_map(struct), len(seq)
    out = {}
    for tag, p in (("m1", t - 1), ("0", t), ("p1", t + 1)):
        q, typ = opposite(p, pm, n)
        if q is not None and seq[q].upper() == "N":       # aligned onto the synthetic linker: not a nucleotide
            q, typ = None, "linker"
        if typ == "loop":                                 # split loops closed across the 10-N linker (re-check)
            lft, rgt = p - 1, p + 1
            while lft >= 0 and lft not in pm:
                lft -= 1
            while rgt < n and rgt not in pm:
                rgt += 1
            if "N" in seq[lft + 1:rgt].upper():           # the unpaired run around p contains linker letters
                typ = "loop_linker"
        b = seq[p].upper() if 0 <= p < n else "-"
        ob = seq[q].upper() if q is not None else "-"
        if typ == "paired":
            pair = frozenset((b.replace("T", "U"), ob.replace("T", "U")))
            typ = "WC" if pair in WC else "GU" if pair in GU else "noncanonical"
        out[f"mp_type_{tag}"] = typ
        out[f"mp_pair_{tag}"] = f"{b}:{ob}"
    return out
