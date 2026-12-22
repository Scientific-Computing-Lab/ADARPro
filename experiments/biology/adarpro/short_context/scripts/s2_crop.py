from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # short_context/
sys.path.insert(0, str(ROOT / "lib"))

import crop_core as cc                  # noqa: E402  (verbatim S1 geometry)

RELEASE = ROOT.parent.parent / "upstream"
DERIVED = RELEASE / "data" / "derived"
SITE_MASTER = DERIVED / "site_master.parquet"
RAW_COMBINED = DERIVED / "cross_tissue" / "development_raw_combined_sites.parquet"
RAW_TISSUE = DERIVED / "cross_tissue" / "development_raw_individual_tissue_sites.parquet"

OUT = ROOT / "s2_out"
LOGS = ROOT / "logs"

WINDOW = 30
LINKER = 10
MAX_GAP = 12
MIN_LEN = 2 * WINDOW + 1                # 61
MAX_LEN = 200

CFG = cc.Config(window=WINDOW, linker=LINKER, max_gap=MAX_GAP,
                min_len=MIN_LEN, max_len=MAX_LEN, refold=False)

GG_TARGET_INDEX = 30                    # GuideGen's construct puts the target at 30


# ---------------------------------------------------------------------------
# recover the crop's PARENT coordinates from the CropResult alone
# ---------------------------------------------------------------------------
def derive_arm_coordinates(res, full, parent_pm, parent_target, cfg):
    """No geometry is recomputed here.

    The target-arm start is arithmetic on the recorded target index; the partner-arm
    start is read off the PARENT pair map through a bracket the cropper itself
    emitted.  Both are then checked against the parent slice -- that check is the
    byte round-trip, re-run independently in s2_independent_checks.py (C2).
    """
    seq, vie, tic = res.seq, res.vienna, res.target_in_cropped
    runs = cc.find_n_linkers(seq, cfg.linker)

    if res.has_partner_strand:
        if len(runs) != 1:
            raise AssertionError(f"expected exactly one {cfg.linker}-N run, got {len(runs)}")
        ns, ne = runs[0]
        if ne - ns + 1 != cfg.linker:
            raise AssertionError(f"linker run is {ne - ns + 1} nt, not {cfg.linker}")
        part0 = (0, ns - 1)
        part1 = (ne + 1, len(seq) - 1)
        if tic <= part0[1]:
            arm_order = "target_arm_first"
            tgt_c, prt_c = part0, part1
        else:
            arm_order = "partner_arm_first"
            tgt_c, prt_c = part1, part0
    else:
        if len(runs) != 0:
            raise AssertionError(f"no-partner crop has {len(runs)} N-runs")
        arm_order = "no_partner"
        tgt_c, prt_c = (0, len(seq) - 1), None

    t0c, t1c = tgt_c
    target_offset_in_arm = tic - t0c
    a0 = parent_target - target_offset_in_arm
    a1 = a0 + (t1c - t0c)
    if a0 < 0 or a1 >= len(full):
        raise AssertionError("target-arm parent coordinates out of range")
    if full[a0:a1 + 1] != seq[t0c:t1c + 1]:
        raise AssertionError("target-arm parent slice != emitted target arm")

    b0 = b1 = None
    partner_cluster_len = 0
    if prt_c is not None:
        p0c, p1c = prt_c
        partner_cluster_len = p1c - p0c + 1
        cpm, _ = cc.build_pair_map(vie)
        for i, j in cpm.items():
            if t0c <= i <= t1c and p0c <= j <= p1c:
                pi = a0 + (i - t0c)
                pj = parent_pm.get(pi)
                if pj is None:
                    raise AssertionError("cross-arm bracket has no parent pair")
                b0 = pj - (j - p0c)
                break
        if b0 is None:
            raise AssertionError("partner arm present but no cross-arm bracket anchors it")
        b1 = b0 + (p1c - p0c)
        if b0 < 0 or b1 >= len(full):
            raise AssertionError("partner-arm parent coordinates out of range")
        if full[b0:b1 + 1] != seq[p0c:p1c + 1]:
            raise AssertionError("partner-arm parent slice != emitted partner arm")

    first_arm = "target" if tgt_c[0] == 0 else "partner"
    return dict(
        arm_order=arm_order,
        target_offset_in_arm=int(target_offset_in_arm),
        partner_cluster_len=int(partner_cluster_len),
        target_arm_len=int(t1c - t0c + 1),
        a0=int(a0), a1=int(a1),
        b0=(int(b0) if b0 is not None else -1),
        b1=(int(b1) if b1 is not None else -1),
        first_arm=first_arm,
    )


def crop_one_pair(pair_id, sequence, structure, positions):
    """All sites of one parent pair.  The parent pair map is built once per parent."""
    import RNA

    parent_pm, parent_balanced = cc.build_pair_map(structure)
    rows = []
    for lp in positions:
        rec = dict(pair_id=int(pair_id), local_position=int(lp),
                   parent_length=len(sequence))
        if lp < 0 or lp >= len(sequence) or sequence[lp] != "A":
            rec.update(kept=False, drop_reason="focal_base_not_A")
            rows.append(rec)
            continue
        if not parent_balanced:
            rec.update(kept=False, drop_reason="bad_structure")
            rows.append(rec)
            continue
        L, A, R = sequence[:lp], sequence[lp], sequence[lp + 1:]
        try:
            res = cc.crop_site_v2(L, A, R, structure, CFG)
        except AssertionError as exc:
            rec.update(kept=False, drop_reason="ASSERT:%s" % exc)
            rows.append(rec)
            continue
        if not res.kept:
            rec.update(kept=False, drop_reason=res.reason)
            rows.append(rec)
            continue
        try:
            geo = derive_arm_coordinates(res, sequence, parent_pm, lp, CFG)
        except AssertionError as exc:
            rec.update(kept=False, drop_reason="ASSERT_GEO:%s" % exc)
            rows.append(rec)
            continue

        refolded, _mfe = RNA.fold(res.seq.replace("T", "U"))
        carried, _ = cc.build_pair_map(res.vienna)
        refold_pm, _ = cc.build_pair_map(refolded)
        carried_pairs = {(i, j) for i, j in carried.items() if i < j}
        refold_pairs = {(i, j) for i, j in refold_pm.items() if i < j}
        recovery = (len(carried_pairs & refold_pairs) / len(carried_pairs)
                    if carried_pairs else float("nan"))
        rec.update(
            kept=True, drop_reason=None,
            crop_sequence=res.seq,
            structure_carried=res.vienna,
            structure_refolded=refolded,
            crop_local_position=int(res.target_in_cropped),
            crop_length=int(res.length),
            n_pairs_carried=int(res.n_pairs),
            n_pairs_refold=len(refold_pairs),
            n_noncanonical=int(res.n_noncanonical),
            has_partner_strand=bool(res.has_partner_strand),
            refold_recovery=float(recovery),
            bp_distance=int(RNA.bp_distance(res.vienna, refolded)),
            exact_geometry=bool(geo["arm_order"] == "target_arm_first"
                                and res.target_in_cropped == GG_TARGET_INDEX),
            **geo,
        )
        rows.append(rec)
    return rows
