#!/usr/bin/env python3
"""
test_crop_core.py -- the ONE hand-computed unit case for S1.

crop_core._assert_invariants is a SMOKE TEST: it checks the cropper against its own
notion of what it just built.  This file is the independent check.  The expected crop
below was written out BY HAND from the synthetic duplex, position by position, before
crop_site_v2 was ever called on it, and every character is asserted.

The duplex is designed so that three of the four things that can silently go wrong in
the geometry are all exercised at once:

  * the 10-N linker boundary          (exactly one run, at hand-computed coordinates)
  * one MERGED BULGE                  (an unpaired base inside the partner cluster,
                                       spanned because its gap <= max_gap)
  * ORPHAN NEUTRALISATION             (window bases whose partner is outside the
                                       fragment must become '.', never a bracket)

and the contrast case (same duplex, max_gap = 1) proves the merge is what produces
the longer crop rather than some other accident.

Run:  python test_crop_core.py          (also importable by pytest)
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crop_core as CC  # noqa: E402

# ---------------------------------------------------------------------------
# THE SYNTHETIC DUPLEX -- written out by hand.
#
# 29 nt.  Arm1 = 0..9, loop = 10..17, arm2 = 18..28 with a 1-nt BULGE at 23.
#
#   idx : 0123456789 01234567 89012345678
#                              1         2
#   seq : GCATGACGTC TTCGAATT GACGTGCATGC
#   vie : (((((((((( ........ ))))).)))))
#
# Base pairs, by hand (all Watson-Crick):
#   0 G - 28 C     5 A - 22 T   <-- the target's own pair
#   1 C - 27 G     6 C - 21 G
#   2 A - 26 T     7 G - 20 C
#   3 T - 25 A     8 T - 19 A
#   4 G - 24 C     9 C - 18 G
#   unpaired: 10..17 (loop) and 23 (the bulge)
# ---------------------------------------------------------------------------
FULL = "GCATGACGTC" + "TTCGAATT" + "GACGTGCATGC"
VIE = "(" * 10 + "." * 8 + ")" * 5 + "." + ")" * 5

TARGET = 5                      # FULL[5] == 'A'
L = FULL[:TARGET]               # "GCATG"
A = FULL[TARGET]                # "A"
R = FULL[TARGET + 1:]           # "CGTCTTCGAATTGACGTGCATGC"


def test_duplex_is_what_i_think_it_is():
    """Hand-checked properties of the INPUT, before any cropping."""
    assert len(FULL) == 29, len(FULL)
    assert len(VIE) == 29, len(VIE)
    assert FULL == "GCATGACGTCTTCGAATTGACGTGCATGC"
    assert VIE == "((((((((((........))))).)))))"
    assert FULL[TARGET] == "A"
    assert L + A + R == FULL
    pm, balanced = CC.build_pair_map(VIE)
    assert balanced
    # the ten pairs, hand-written:
    expected_pairs = {0: 28, 1: 27, 2: 26, 3: 25, 4: 24,
                      5: 22, 6: 21, 7: 20, 8: 19, 9: 18}
    for i, j in expected_pairs.items():
        assert pm[i] == j, (i, pm.get(i), j)
        assert pm[j] == i, (j, pm.get(j), i)
    assert 23 not in pm, "position 23 must be the unpaired bulge"
    for k in range(10, 18):
        assert k not in pm, f"loop position {k} must be unpaired"
    assert len(pm) == 20, len(pm)
    assert CC.find_n_linkers(FULL, 10) == [], "input has no N-linker"


# ---------------------------------------------------------------------------
# CASE 1 -- max_gap = 2: the bulge gap (24-22 == 2) IS merged.
#
# window = 3  ->  strand1 = [TARGET-3, TARGET+3] = [2, 8], 7 nt.
# Partners of 2..8 that lie outside [2,8]:  2->26 3->25 4->24 5->22 6->21 7->20 8->19
#   sorted = [19,20,21,22,24,25,26];  gaps 1,1,1,2,1,1  -- all <= max_gap=2
#   -> ONE cluster [19..26].  anchor = pm[5] = 22, inside it.  strand2 = (19,26), 8 nt.
#
# a0=2 < b0=19  ->  target arm FIRST:
#   seq       = FULL[2:9]  +  "N"*10  +  FULL[19:27]
#             = "ATGACGT"  +  NNNNNNNNNN  +  "ACGTGCAT"      (7 + 10 + 8 = 25 nt)
#   positions = [2,3,4,5,6,7,8] + [None]*10 + [19,20,21,22,23,24,25,26]
#   orig2crop = {2:0,3:1,4:2,5:3,6:4,7:5,8:6, 19:17,20:18,21:19,22:20,
#                23:21,24:22,25:23,26:24}
#
# dot-bracket, computed position by position:
#   i=0  p=2  q=26 -> cj=24  ci<cj  '('
#   i=1  p=3  q=25 -> cj=23           '('
#   i=2  p=4  q=24 -> cj=22           '('
#   i=3  p=5  q=22 -> cj=20           '('      <- the target's own pair survives
#   i=4  p=6  q=21 -> cj=19           '('
#   i=5  p=7  q=20 -> cj=18           '('
#   i=6  p=8  q=19 -> cj=17           '('
#   i=7..16   linker                  '.'  x10
#   i=17 p=19 q=8  -> cj=6   ci>cj  ')'
#   i=18 p=20 q=7  -> cj=5            ')'
#   i=19 p=21 q=6  -> cj=4            ')'
#   i=20 p=22 q=5  -> cj=3            ')'
#   i=21 p=23 q=None (THE BULGE)      '.'   <- merged in, carried, unpaired
#   i=22 p=24 q=4  -> cj=2            ')'
#   i=23 p=25 q=3  -> cj=1            ')'
#   i=24 p=26 q=2  -> cj=0            ')'
#   vienna = "(((((((" + "."*10 + "))))" + "." + ")))"          (25 nt, 7 pairs)
# ---------------------------------------------------------------------------
EXP1_SEQ = "ATGACGT" + "NNNNNNNNNN" + "ACGTGCAT"
EXP1_VIE = "(((((((" + ".........." + "))))" + "." + ")))"
EXP1_TARGET_IN_CROPPED = 3
EXP1_LINKER = (7, 16)
EXP1_PAIRS = {(0, 24), (1, 23), (2, 22), (3, 20), (4, 19), (5, 18), (6, 17)}


def test_case1_merged_bulge_position_by_position():
    cfg = CC.Config(window=3, linker=10, max_gap=2, min_len=10, max_len=200,
                    refold=False)
    res = CC.crop_site_v2(L, A, R, VIE, cfg)

    assert res.kept is True, res.reason
    assert res.reason is None

    # ---- length and the two strings, whole
    assert len(EXP1_SEQ) == 25 and len(EXP1_VIE) == 25   # my hand arithmetic
    assert res.length == 25, res.length
    assert res.seq == EXP1_SEQ, f"\n got {res.seq}\nwant {EXP1_SEQ}"
    assert res.vienna == EXP1_VIE, f"\n got {res.vienna}\nwant {EXP1_VIE}"

    # ---- and now character by character, both strings, no exceptions
    for i in range(25):
        assert res.seq[i] == EXP1_SEQ[i], (i, res.seq[i], EXP1_SEQ[i])
        assert res.vienna[i] == EXP1_VIE[i], (i, res.vienna[i], EXP1_VIE[i])

    # ---- the 10-N linker boundary, by hand: seq[7:17], flanked by real bases
    assert CC.find_n_linkers(res.seq, 10) == [EXP1_LINKER]
    assert res.seq[7:17] == "N" * 10
    assert res.seq[6] == "T" == FULL[8], "base immediately BEFORE the linker"
    assert res.seq[17] == "A" == FULL[19], "base immediately AFTER the linker"
    assert res.vienna[7:17] == "." * 10, "linker must never carry a bracket"

    # ---- the merged bulge: original 23, unpaired, carried as '.'
    assert res.seq[21] == "G" == FULL[23], "the bulge base itself"
    assert res.vienna[21] == ".", "the bulge must be unpaired in the crop"
    # and it is genuinely a MERGE: 22 and 24 are both present and both paired
    assert res.vienna[20] == ")" and res.vienna[22] == ")"

    # ---- target
    assert res.target_in_cropped == EXP1_TARGET_IN_CROPPED
    assert res.new_A == "A"
    assert res.seq[res.target_in_cropped] == "A"
    assert res.new_L == "ATG", res.new_L
    assert res.new_R == "CGTNNNNNNNNNNACGTGCAT", res.new_R
    assert res.new_L + res.new_A + res.new_R == res.seq

    # ---- the pair set, written out by hand
    pm, balanced = CC.build_pair_map(res.vienna)
    assert balanced
    got = {(i, j) for i, j in pm.items() if i < j}
    assert got == EXP1_PAIRS, f"\n got {sorted(got)}\nwant {sorted(EXP1_PAIRS)}"
    assert res.n_pairs == 7, res.n_pairs
    assert res.n_noncanonical == 0, res.n_noncanonical
    assert res.has_partner_strand is True

    # ---- target arm comes FIRST here (a0=2 < b0=19)
    assert res.target_in_cropped < EXP1_LINKER[0]


# ---------------------------------------------------------------------------
# CASE 2 -- same duplex, max_gap = 1: the bulge gap (== 2) is NOT merged.
#
#   sorted partners [19,20,21,22,24,25,26], gap 24-22 = 2 > 1
#   -> clusters [19,20,21,22] and [24,25,26].  anchor = 22 -> first cluster.
#   -> strand2 = (19,22), 4 nt.   seq = FULL[2:9] + N*10 + FULL[19:23]  (21 nt)
#
# Now 2->26, 3->25, 4->24 are ORPHANS (partner outside the fragment) and must be
# NEUTRALISED to '.', not emitted as unmatched brackets:
#   i=0 p=2 q=26 absent '.'   i=1 p=3 q=25 absent '.'   i=2 p=4 q=24 absent '.'
#   i=3 p=5 q=22 -> cj=20 '(' i=4 '(' i=5 '(' i=6 '('
#   i=7..16 linker '.'
#   i=17 p=19 q=8 -> cj=6 ')'  i=18 ')'  i=19 ')'  i=20 ')'
#   vienna = "..." + "((((" + "."*10 + "))))"                 (21 nt, 4 pairs)
# ---------------------------------------------------------------------------
EXP2_SEQ = "ATGACGT" + "NNNNNNNNNN" + "ACGT"
EXP2_VIE = "..." + "((((" + ".........." + "))))"
EXP2_PAIRS = {(3, 20), (4, 19), (5, 18), (6, 17)}


def test_case2_unmerged_gap_and_orphan_neutralisation():
    cfg = CC.Config(window=3, linker=10, max_gap=1, min_len=10, max_len=200,
                    refold=False)
    res = CC.crop_site_v2(L, A, R, VIE, cfg)

    assert res.kept is True, res.reason
    assert len(EXP2_SEQ) == 21 and len(EXP2_VIE) == 21
    assert res.length == 21, res.length
    assert res.seq == EXP2_SEQ, f"\n got {res.seq}\nwant {EXP2_SEQ}"
    assert res.vienna == EXP2_VIE, f"\n got {res.vienna}\nwant {EXP2_VIE}"
    for i in range(21):
        assert res.seq[i] == EXP2_SEQ[i], (i, res.seq[i], EXP2_SEQ[i])
        assert res.vienna[i] == EXP2_VIE[i], (i, res.vienna[i], EXP2_VIE[i])

    assert res.vienna[:3] == "...", "orphans 2,3,4 must be neutralised"
    assert CC.find_n_linkers(res.seq, 10) == [(7, 16)]
    assert res.target_in_cropped == 3
    assert res.seq[3] == "A"
    pm, balanced = CC.build_pair_map(res.vienna)
    assert balanced
    assert {(i, j) for i, j in pm.items() if i < j} == EXP2_PAIRS
    assert res.n_pairs == 4, res.n_pairs
    assert res.n_noncanonical == 0

    # the contrast that makes case 1 meaningful: merging added exactly 4 nt
    assert 25 - res.length == 4, "the merged bulge cluster is 4 nt longer"


# ---------------------------------------------------------------------------
# CASE 3 -- the length gate, by hand.  Case 2's crop is 21 nt, so min_len=22
# must drop it as too_short and min_len=21 must keep it.
# ---------------------------------------------------------------------------
def test_case3_length_gate_boundary():
    keep = CC.crop_site_v2(L, A, R, VIE, CC.Config(window=3, linker=10, max_gap=1,
                                                   min_len=21, max_len=200,
                                                   refold=False))
    drop = CC.crop_site_v2(L, A, R, VIE, CC.Config(window=3, linker=10, max_gap=1,
                                                   min_len=22, max_len=200,
                                                   refold=False))
    assert keep.kept is True and keep.length == 21
    assert drop.kept is False and drop.reason == "too_short" and drop.length == 21


# ---------------------------------------------------------------------------
# CASE 4 -- permitted addition (b): the config-time assert.
# max_gap <= 2*window+1 must hold; at window=30, max_gap=62 it must refuse.
# ---------------------------------------------------------------------------
def test_case4_config_assert():
    CC.Config(window=30, max_gap=61)          # boundary: allowed
    for bad in (62, 100):
        try:
            CC.Config(window=30, max_gap=bad)
        except AssertionError:
            pass
        else:
            raise AssertionError(f"Config(window=30, max_gap={bad}) should refuse")


TESTS = [test_duplex_is_what_i_think_it_is,
         test_case1_merged_bulge_position_by_position,
         test_case2_unmerged_gap_and_orphan_neutralisation,
         test_case3_length_gate_boundary,
         test_case4_config_assert]


def run_all(log=None):
    """Run every test; return list of (name, 'PASS'|'FAIL: msg')."""
    out = []
    for fn in TESTS:
        try:
            fn()
            out.append((fn.__name__, "PASS"))
        except Exception as exc:                        # noqa: BLE001
            out.append((fn.__name__, f"FAIL: {type(exc).__name__}: {exc}"))
    if log is not None:
        for name, st in out:
            log(f"unit/{name}", st == "PASS", st)
    return out


if __name__ == "__main__":
    results = run_all()
    for name, st in results:
        print(f"{st.split(':')[0]:5s}  {name}" + ("" if st == "PASS" else f"   {st}"))
    bad = [r for r in results if r[1] != "PASS"]
    print(f"\n{len(results) - len(bad)}/{len(results)} hand-computed unit assertions passed")
    sys.exit(1 if bad else 0)
