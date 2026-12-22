"""Partition predicted base pairs and loops."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

UNPAIRED_KINDS = ("hairpin", "bulge", "mismatch_1x1", "internal", "branch_point", "open_junction", "outer_end")
KINDS = ("helix",) + UNPAIRED_KINDS
_VIENNA_UNPAIRED = {"hairpin": "h", "bulge": "i", "mismatch_1x1": "i", "internal": "i", "branch_point": "m",
                    "open_junction": "e", "outer_end": "e"}
_VIENNA_CLOSED = {"hairpin": "H", "stack": "I", "bulge": "I", "mismatch_1x1": "I", "internal": "I",
                  "branch_point": "M"}


def pair_table(ss: str) -> np.ndarray:
    """pt[i] = partner of i, or -1.  Raises on anything but a balanced ( ) . string."""
    pt = np.full(len(ss), -1, dtype=np.int64)
    stack = []
    for i, ch in enumerate(ss):
        if ch == "(":
            stack.append(i)
        elif ch == ")":
            if not stack:
                raise ValueError(f"unbalanced ')' at {i}")
            j = stack.pop()
            pt[i], pt[j] = j, i
        elif ch != ".":
            raise ValueError(f"unexpected character {ch!r} at {i}")
    if stack:
        raise ValueError(f"{len(stack)} unclosed '('")
    return pt


@dataclass
class Loop:
    kind: str
    i: int
    j: int
    order: int
    unpaired: list = field(default_factory=list)
    branches: list = field(default_factory=list)     # (k, l) pairs directly inside the loop
    l5: int = -1                                     # interior loops: unpaired on the 5' side
    l3: int = -1                                     # interior loops: unpaired on the 3' side

    @property
    def members(self) -> list:
        if self.kind == "exterior":
            if self.order < 2:
                return []
            first, last = self.branches[0][0], self.branches[-1][1]
            between = [u for u in self.unpaired if first < u < last]
            return sorted(between + [p for b in self.branches for p in b])
        return sorted(self.unpaired + [self.i, self.j] + [p for b in self.branches for p in b])


@dataclass
class Decomposition:
    pt: np.ndarray
    kind: np.ndarray            # per nucleotide, one of KINDS
    loop_of: np.ndarray         # per nucleotide: unpaired -> index of its loop; paired -> index of the loop it CLOSES
    loops: list                 # list[Loop]; index 0 is the exterior loop

    def loops_of_kind(self, *kinds: str) -> list:
        return [lp for lp in self.loops if lp.kind in kinds]

    @property
    def open_junction(self):
        ext = self.loops[0]
        return ext if ext.order >= 2 else None


def _walk(pt: np.ndarray, start: int, stop: int):
    """Unpaired positions and directly-enclosed branches in (start, stop) exclusive, one level deep."""
    unp, br = [], []
    k = start
    while k < stop:
        p = pt[k]
        if p == -1:
            unp.append(k)
            k += 1
        elif p > k:
            br.append((k, int(p)))
            k = p + 1
        else:
            raise ValueError(f"crossing pair at {k}")
    return unp, br


def decompose(ss: str) -> Decomposition:
    pt = pair_table(ss)
    n = len(ss)
    kind = np.empty(n, dtype=object)
    loop_of = np.full(n, -1, dtype=np.int64)
    loops: list[Loop] = []

    unp, br = _walk(pt, 0, n)
    ext = Loop("exterior", -1, -1, order=len(br), unpaired=unp, branches=br)
    loops.append(ext)
    if br:
        first, last = br[0][0], br[-1][1]
        for u in unp:
            kind[u] = "open_junction" if (len(br) >= 2 and first < u < last) else "outer_end"
            loop_of[u] = 0
    else:
        for u in unp:
            kind[u], loop_of[u] = "outer_end", 0

    for i in range(n):
        j = int(pt[i])
        if j <= i:
            continue
        unp, br = _walk(pt, i + 1, j)
        if not br:
            lp = Loop("hairpin", i, j, order=1, unpaired=unp)
        elif len(br) == 1:
            k, l_ = br[0]
            l5, l3 = k - i - 1, j - l_ - 1
            if l5 == 0 and l3 == 0:
                knd = "stack"
            elif l5 == 0 or l3 == 0:
                knd = "bulge"
            elif l5 == 1 and l3 == 1:
                knd = "mismatch_1x1"
            else:
                knd = "internal"
            lp = Loop(knd, i, j, order=2, unpaired=unp, branches=br, l5=l5, l3=l3)
        else:
            lp = Loop("branch_point", i, j, order=len(br) + 1, unpaired=unp, branches=br)
        idx = len(loops)
        loops.append(lp)
        kind[i] = kind[j] = "helix"
        loop_of[i] = loop_of[j] = idx
        for u in unp:
            kind[u], loop_of[u] = lp.kind, idx

    assert all(k_ in KINDS for k_ in kind), "every nucleotide must get a kind"
    return Decomposition(pt=pt, kind=kind, loop_of=loop_of, loops=loops)


def vienna_letters(dec: Decomposition) -> str:
    """The decomposition in ViennaRNA db_to_element_string's alphabet, for a position-by-position comparison."""
    out = []
    for p, k_ in enumerate(dec.kind):
        if k_ == "helix":
            out.append(_VIENNA_CLOSED[dec.loops[dec.loop_of[p]].kind])
        else:
            out.append(_VIENNA_UNPAIRED[k_])
    return "".join(out)


def stacked_runs(pt: np.ndarray) -> list[int]:
    """Lengths (bp) of maximal runs of directly stacked pairs (i, j), (i+1, j-1), ...  Any unpaired nucleotide or
    branch ends a run.  G-U counts as a pair."""
    runs = []
    n = len(pt)
    for i in range(n):
        j = pt[i]
        if j <= i:
            continue
        if i > 0 and pt[i - 1] == j + 1:          # continues a run started further out
            continue
        L = 1
        a, b = i, j
        while a + 1 < b - 1 and pt[a + 1] == b - 1:
            a, b, L = a + 1, b - 1, L + 1
        runs.append(L)
    return runs


def linker_span(seq: str, n_linker: int = 10) -> tuple[int, int]:
    """[start, end) of the single run of n_linker N.  Raises unless there is exactly one."""
    hits = [m.span() for m in re.finditer("N{%d,}" % n_linker, seq)]
    if len(hits) != 1 or hits[0][1] - hits[0][0] != n_linker:
        raise ValueError(f"expected exactly one {n_linker}-N linker, found {hits}")
    return hits[0]


def arm_index(n: int, ls: int, le: int) -> np.ndarray:
    """Per position: 1 = 5' arm [0, ls), 0 = linker [ls, le), 2 = 3' arm [le, n).  Toy folds without a linker:
    pass ls = le = n (everything is arm 1)."""
    a = np.ones(n, dtype=np.int64)
    a[ls:le] = 0
    a[le:] = 2
    return a


def rel_pos_in_arm(p: int, n: int, ls: int, le: int) -> float:
    """0 = molecule end, 1 = next to the linker; NaN inside the linker."""
    if p < ls:
        return p / (ls - 1) if ls > 1 else 0.0
    if p >= le:
        return (n - 1 - p) / (n - 1 - le) if n - 1 > le else 0.0
    return float("nan")


def distance_to_members(sites: np.ndarray, members: np.ndarray, pt: np.ndarray, arm: np.ndarray) -> tuple:
    """For each site position: (own, partner) = sequence distance to the nearest member position on the SAME arm as
    the site (own) / as the site's pairing partner (partner; inf when the site is unpaired).  inf when no member
    lies on that arm."""
    members = np.asarray(sorted(set(int(m) for m in members)), dtype=np.int64)
    by_arm = {a: members[arm[members] == a] for a in (0, 1, 2)} if len(members) else {0: members, 1: members,
                                                                                       2: members}

    def nearest(p: int) -> float:
        m = by_arm[int(arm[p])]
        if len(m) == 0:
            return np.inf
        k = np.searchsorted(m, p)
        best = np.inf
        if k < len(m):
            best = min(best, m[k] - p)
        if k > 0:
            best = min(best, p - m[k - 1])
        return float(best)

    own = np.array([nearest(int(p)) for p in sites], dtype=float)
    part = np.array([nearest(int(pt[p])) if pt[p] >= 0 else np.inf for p in sites], dtype=float)
    return own, part


# ----------------------------------------------------------------------------------------------- step-4 additions
def directional_distance(sites: np.ndarray, members: np.ndarray, arm: np.ndarray) -> tuple:
    """Per site, along its OWN arm: (d5, d3) = distance to the nearest member at index <= site (5' side, upstream)
    and at index >= site (3' side, downstream).  Both arms run 5'->3' in index order, so 'upstream' is lower index
    on either arm.  inf when no member lies on that side within the arm.  A site that is itself a member gets 0, 0."""
    members = np.asarray(sorted(set(int(m) for m in members)), dtype=np.int64)
    d5 = np.full(len(sites), np.inf)
    d3 = np.full(len(sites), np.inf)
    for a in (1, 2):
        m = members[arm[members] == a] if len(members) else members
        if len(m) == 0:
            continue
        for k, p in enumerate(sites):
            if arm[p] != a:
                continue
            i = np.searchsorted(m, p, side="right")      # m[:i] <= p
            if i > 0:
                d5[k] = p - m[i - 1]
            j = np.searchsorted(m, p, side="left")       # m[j:] >= p
            if j < len(m):
                d3[k] = m[j] - p
    return d5, d3


def nearest_loop(sites: np.ndarray, loops: list, pt: np.ndarray, arm: np.ndarray) -> tuple:
    """For each site: index into `loops` of the nearest loop (by min over own-arm and partner-arm distance to the
    loop's members; ties -> the earlier loop) and that distance.  (-1, inf) when `loops` is empty or none is on the
    site's or its partner's arm."""
    idx = np.full(len(sites), -1, dtype=np.int64)
    best = np.full(len(sites), np.inf)
    for li, lp in enumerate(loops):
        own, part = distance_to_members(sites, np.array(lp.members, dtype=np.int64), pt, arm)
        d = np.minimum(own, part)
        better = d < best
        idx[better], best[better] = li, d[better]
    return idx, best


def branch_sizes(lp: Loop) -> list[int]:
    """Nucleotides enclosed by each inner branch (k..l inclusive), largest first."""
    return sorted((l_ - k + 1 for k, l_ in lp.branches), reverse=True)


def helix_len_strict(pt: np.ndarray, p: int) -> int:
    """Stacked-run length (bp) of the pair at p; 0 if unpaired.  Same rule as s14 02_build_features.stem_length_at
    (M4's par_stem_len): any unpaired nucleotide or branch ends the run; G-U counts as a pair."""
    if pt[p] < 0:
        return 0
    i, j = (p, int(pt[p])) if pt[p] > p else (int(pt[p]), p)
    L = 1
    a, b = i, j
    while a + 1 < b - 1 and pt[a + 1] == b - 1:
        a, b, L = a + 1, b - 1, L + 1
    a, b = i, j
    while a - 1 >= 0 and b + 1 < len(pt) and pt[a - 1] == b + 1:
        a, b, L = a - 1, b + 1, L + 1
    return L


def helix_len_bridged(pt: np.ndarray, p: int) -> int:
    """As helix_len_strict, but a 1x1 mismatch does not end the run (the pairs on both sides of it are counted as
    one helix).  Descriptive only (protocol)."""
    if pt[p] < 0:
        return 0
    n = len(pt)
    i, j = (p, int(pt[p])) if pt[p] > p else (int(pt[p]), p)
    L = 1
    a, b = i, j
    while True:                                           # inward
        if a + 1 < b - 1 and pt[a + 1] == b - 1:
            a, b, L = a + 1, b - 1, L + 1
        elif a + 2 < b - 2 and pt[a + 1] < 0 and pt[b - 1] < 0 and pt[a + 2] == b - 2:
            a, b, L = a + 2, b - 2, L + 1
        else:
            break
    a, b = i, j
    while True:                                           # outward
        if a - 1 >= 0 and b + 1 < n and pt[a - 1] == b + 1:
            a, b, L = a - 1, b + 1, L + 1
        elif a - 2 >= 0 and b + 2 < n and pt[a - 1] < 0 and pt[b + 1] < 0 and pt[a - 2] == b + 2:
            a, b, L = a - 2, b + 2, L + 1
        else:
            break
    return L
