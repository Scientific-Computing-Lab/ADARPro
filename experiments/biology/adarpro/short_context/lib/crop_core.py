"""Extract paired segments and map coordinates."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------------
# PERMITTED ADDITION (a) -- sys.modules registration for dynamic loading.
# Must run BEFORE the first @dataclass below.  See module docstring.
# ----------------------------------------------------------------------------
import sys as _sys
import types as _types

_DYNAMIC_LOAD = _sys.modules.get(__name__) is None
if _DYNAMIC_LOAD:                      # pragma: no cover - only on dynamic load
    _sys.modules[__name__] = _types.ModuleType(__name__)


# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
@dataclass
class Config:
    window: int = 30          # half-window around target -> strand1 is 2*window+1 nt
    linker: int = 10          # synthetic N-linker length joining the two strands
    max_gap: int = 12         # merge partner gaps <= this (bulges); break above (scatter)
    min_len: int = 100        # drop crops shorter than this (too_short)
    max_len: int = 200        # drop crops longer than this (too_long); raised per design
    refold: bool = True       # run ViennaRNA refold check

    # ---- PERMITTED ADDITION (b): config-time assert.  See module docstring.
    def __post_init__(self):
        assert self.max_gap <= 2 * self.window + 1, (
            f"max_gap={self.max_gap} > 2*window+1={2 * self.window + 1}: the partner "
            "cluster can then swallow the target window, _assemble emits crossing "
            "brackets, and every affected record dies in _assert_invariants with "
            "'cropped Vienna is not balanced' (truncating the run's output). "
            "Refusing at config time."
        )
        assert self.window >= 1, f"window={self.window} must be >= 1"
        assert self.linker >= 1, f"linker={self.linker} must be >= 1"


# Watson-Crick + wobble, on RNA letters (sequence is DNA; we compare as-is using a map)
_COMP = {frozenset("AT"), frozenset("AU"), frozenset("GC"),
         frozenset("GT"), frozenset("GU")}


def is_complement(a: str, b: str) -> bool:
    return frozenset((a.upper(), b.upper())) in _COMP


# ----------------------------------------------------------------------------
# Parsing / structure helpers
# ----------------------------------------------------------------------------
CONTENT_RE = re.compile(r'L:(.*?), A:(.*?), R:(.*?), Alu Vienna Structure:(.*)')


def parse_content(content: str):
    m = CONTENT_RE.search(content)
    if not m:
        return None
    return m.group(1), m.group(2), m.group(3), m.group(4)


def build_pair_map(vienna: str) -> Tuple[Dict[int, int], bool]:
    """Return (pair_map, balanced). Tolerant: never raises."""
    pm: Dict[int, int] = {}
    stack: List[int] = []
    balanced = True
    for i, ch in enumerate(vienna):
        if ch == '(':
            stack.append(i)
        elif ch == ')':
            if stack:
                j = stack.pop()
                pm[i] = j
                pm[j] = i
            else:
                balanced = False
    if stack:
        balanced = False
    return pm, balanced


def find_n_linkers(seq: str, min_run: int = 10) -> List[Tuple[int, int]]:
    """Runs of >= min_run N's, as (start, end_inclusive)."""
    return [(m.start(), m.end() - 1) for m in re.finditer(r'N{%d,}' % min_run, seq)]


# ----------------------------------------------------------------------------
# Crop result container
# ----------------------------------------------------------------------------
@dataclass
class CropResult:
    kept: bool
    reason: Optional[str] = None
    seq: Optional[str] = None
    vienna: Optional[str] = None
    new_L: Optional[str] = None
    new_A: Optional[str] = None
    new_R: Optional[str] = None
    target_in_cropped: Optional[int] = None
    length: Optional[int] = None
    n_pairs: Optional[int] = None
    n_noncanonical: Optional[int] = None
    has_partner_strand: bool = False


def crop_site_v2(L: str, A: str, R: str, vienna: str, cfg: Config) -> CropResult:
    full = L + A + R
    target = len(L)

    if len(full) != len(vienna):
        return CropResult(False, "len_mismatch")

    pm, balanced = build_pair_map(vienna)
    if not balanced:
        return CropResult(False, "bad_structure")

    linkers = find_n_linkers(full, cfg.linker)

    # ---- Clean arm bounds (bounded by N-linkers and sequence ends)
    left_bound, right_bound = 0, len(full) - 1
    inside_linker = False
    for ns, ne in linkers:
        if ns <= target <= ne:
            inside_linker = True
        if ne < target:
            left_bound = max(left_bound, ne + 1)
        if ns > target:
            right_bound = min(right_bound, ns - 1)
    if inside_linker:
        return CropResult(False, "target_in_linker")

    # ---- Place a fixed (2*window+1)-nt strand1 inside the clean arm, centered on
    # the target but SHIFTED toward whichever side has room when the target is near
    # a boundary. So if the target has only 20 nt on the left, we take those 20 and
    # extend the right to 40 (20 + target + 40 = 61) instead of dropping the site.
    # Only drop when the clean arm itself is shorter than a full window.
    win_len = 2 * cfg.window + 1
    if (right_bound - left_bound + 1) < win_len:
        return CropResult(False, "arm_too_short")
    win_start = target - cfg.window
    win_end = target + cfg.window
    if win_start < left_bound:                  # near left boundary -> extend right
        win_end += (left_bound - win_start)
        win_start = left_bound
    if win_end > right_bound:                    # near right boundary -> extend left
        win_start -= (win_end - right_bound)
        win_end = right_bound

    # ---- Partners of window bases that lie OUTSIDE the window
    partners = []
    for pos in range(win_start, win_end + 1):
        q = pm.get(pos)
        if q is not None and not (win_start <= q <= win_end):
            partners.append(q)

    if not partners:
        # self-contained window: no opposite strand to bring in
        strand2 = None
    else:
        # anchor = target's own partner if external, else nearest external-paired base's partner
        if target in pm and not (win_start <= pm[target] <= win_end):
            anchor = pm[target]
        else:
            anchor, bestd = None, None
            for pos in range(win_start, win_end + 1):
                q = pm.get(pos)
                if q is not None and not (win_start <= q <= win_end):
                    d = abs(pos - target)
                    if bestd is None or d < bestd:
                        bestd, anchor = d, q

        # stem-following: contiguous cluster of partners around the anchor
        sp = sorted(set(partners))
        clusters, cur = [], [sp[0]]
        for x in sp[1:]:
            if x - cur[-1] <= cfg.max_gap:
                cur.append(x)
            else:
                clusters.append(cur)
                cur = [x]
        clusters.append(cur)

        chosen = next((c for c in clusters if c[0] <= anchor <= c[-1]), None)
        if chosen is None:
            chosen = min(clusters, key=lambda c: min(abs(anchor - c[0]), abs(anchor - c[-1])))
        s2min, s2max = chosen[0], chosen[-1]

        # clamp strand2 so it never crosses an N-linker (keep the anchor side)
        for ns, ne in linkers:
            if ns <= anchor <= ne:
                continue
            if ne < anchor and ne >= s2min:
                s2min = max(s2min, ne + 1)
            if ns > anchor and ns <= s2max:
                s2max = min(s2max, ns - 1)
        s2min = max(0, s2min)
        s2max = min(len(full) - 1, s2max)
        strand2 = (s2min, s2max) if s2min <= s2max else None

    return _assemble(full, vienna, pm, target, (win_start, win_end), strand2, cfg)


def _assemble(full, vienna, pm, target, strand1, strand2, cfg: Config) -> CropResult:
    a0, a1 = strand1
    if strand2 is None:
        seq = full[a0:a1 + 1]
        positions = list(range(a0, a1 + 1))
        has_partner = False
    else:
        b0, b1 = strand2
        link = ['N'] * cfg.linker
        if a0 < b0:
            seq = full[a0:a1 + 1] + ''.join(link) + full[b0:b1 + 1]
            positions = list(range(a0, a1 + 1)) + [None] * cfg.linker + list(range(b0, b1 + 1))
        else:
            seq = full[b0:b1 + 1] + ''.join(link) + full[a0:a1 + 1]
            positions = list(range(b0, b1 + 1)) + [None] * cfg.linker + list(range(a0, a1 + 1))
        has_partner = True

    orig2crop = {p: i for i, p in enumerate(positions) if p is not None}

    # Vienna: emit a bracket only when BOTH ends survive in the fragment (neutralize else)
    vie = ['.'] * len(seq)
    n_pairs = 0
    n_noncanon = 0
    for i, p in enumerate(positions):
        if p is None:
            continue
        q = pm.get(p)
        if q is not None and q in orig2crop:
            ci, cj = i, orig2crop[q]
            vie[i] = '(' if ci < cj else ')'
            if ci < cj:
                n_pairs += 1
                if not is_complement(full[p], full[q]):
                    n_noncanon += 1
    cropped_vienna = ''.join(vie)

    target_in_cropped = orig2crop[target]
    length = len(seq)

    # real (genomic) N's = N's that came from the original sequence (not the synthetic linker)
    real_n = sum(1 for i, p in enumerate(positions) if p is not None and full[p] == 'N')
    if real_n > 0:
        return CropResult(False, "real_N", length=length, has_partner_strand=has_partner)
    if length > cfg.max_len:
        return CropResult(False, "too_long", length=length, has_partner_strand=has_partner)
    if length < cfg.min_len:
        return CropResult(False, "too_short", length=length, has_partner_strand=has_partner)

    new_L = seq[:target_in_cropped]
    new_A = seq[target_in_cropped]
    new_R = seq[target_in_cropped + 1:]

    res = CropResult(
        kept=True, reason=None, seq=seq, vienna=cropped_vienna,
        new_L=new_L, new_A=new_A, new_R=new_R, target_in_cropped=target_in_cropped,
        length=length, n_pairs=n_pairs, n_noncanonical=n_noncanon,
        has_partner_strand=has_partner,
    )
    _assert_invariants(res, full, pm, positions, orig2crop)
    return res


def _assert_invariants(res: CropResult, full, pm, positions, orig2crop):
    """Hard invariants -- a violation is a bug, fail loud."""
    assert res.new_A == "A", f"target base is {res.new_A!r}, not A"
    assert len(res.seq) == len(res.vienna), "seq/vienna length mismatch"
    assert res.new_L + res.new_A + res.new_R == res.seq, "L+A+R != seq"
    # provenance: every non-linker char comes verbatim from the original
    for i, p in enumerate(positions):
        if p is not None:
            assert res.seq[i] == full[p], "provenance: cropped char != original"
    # balanced + pairs subset of original
    cpm, balanced = build_pair_map(res.vienna)
    assert balanced, "cropped Vienna is not balanced"
    for i, j in cpm.items():
        if i < j:
            oi, oj = positions[i], positions[j]
            assert oi is not None and oj is not None, "pair touches linker"
            assert pm.get(oi) == oj, "cropped pair not present in original (invented pair)"


# ----------------------------------------------------------------------------
# Refold check (ViennaRNA)
# ----------------------------------------------------------------------------
_RNA = None
def _get_rna():
    global _RNA
    if _RNA is None:
        import RNA  # type: ignore
        _RNA = RNA
    return _RNA


def refold_metrics(seq: str, vienna: str):
    """Return (refold_recovery, bp_distance). recovery = fraction of carried pairs
    that re-form when the fragment is folded independently."""
    RNA = _get_rna()
    struct, _mfe = RNA.fold(seq.replace("T", "U"))
    carried, _ = build_pair_map(vienna)
    refold, _ = build_pair_map(struct)
    carried_pairs = {(i, j) for i, j in carried.items() if i < j}
    refold_pairs = {(i, j) for i, j in refold.items() if i < j}
    if carried_pairs:
        recovery = len(carried_pairs & refold_pairs) / len(carried_pairs)
    else:
        recovery = None
    bp_dist = RNA.bp_distance(vienna, struct)
    return recovery, bp_dist


# ----------------------------------------------------------------------------
# PERMITTED ADDITION (a), tail half: make attribute access on the module object
# registered above see everything defined in this file.
# ----------------------------------------------------------------------------
if _DYNAMIC_LOAD:                      # pragma: no cover - only on dynamic load
    _sys.modules[__name__].__dict__.update(globals())
