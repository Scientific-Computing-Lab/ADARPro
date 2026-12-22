"""Draw the seven aligned image channels."""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

# ----------------------------------------------------------------------------------------------- config
SC = Path(__file__).resolve().parents[4]
I8 = SC / "ideas" / "I8_fold_accessibility"
ROOT = I8 / "C_picture_cnn"
DATA, RES, FIG, LOGS = ROOT / "data", ROOT / "results", ROOT / "figures" / "s3_gallery", ROOT / "logs"
sys.path.insert(0, str(I8 / "lib"))
import fold_elements as fe  # noqa: E402
import fold_render as fr  # noqa: E402

P_PARENT = SC / "s2_out" / "parent_lookup.parquet"
P_SITES = DATA / "s1_sites.parquet"
P_RAW = SC / "s2_out" / "development_raw_individual_tissue_sites_cropped.parquet"
PROGRAMS = ["naview", "puzzler"]
SIZE = 160                    # pixels per side
C0 = SIZE // 2                # the target's pixel (80, 80)
PX_PER_STEP = 2.0             # one base step = 2 px  ->  the box spans +-40 steps
HALF_STEPS = SIZE / 2 / PX_PER_STEP
K_AXIS = 1
LAYERS = ["backbone", "pairs", "A", "C", "G", "U", "target"]
LETTER_LAYER = {"A": 2, "C": 3, "G": 4, "U": 5, "T": 5}
STRIP = 32                    # the CNN strip's reach (radius 32) on each strand
CENTRAL_STEPS = 16            # the central sub-box, +-16 steps
STRIP_REACH_STEPS = 32        # a sub-box with the strip's own reach, +-32 steps (B6)
SCRAMBLE_SEED = 20261112
GALLERY_SEED = 20261112
NAVIEW_CROSS_MAX = 0.05       # stop if more than 5% of folds cross under naview


# ----------------------------------------------------------------------------------------------- drawing
def rotation_for(xy: np.ndarray, t: int) -> np.ndarray:
    """2x2 rotation that turns the local axis (base t-K -> t+K, clipped at the ends) to point along +x."""
    a, b = max(t - K_AXIS, 0), min(t + K_AXIS, len(xy) - 1)
    v = xy[b] - xy[a]
    th = np.arctan2(v[1], v[0])
    c, s = np.cos(-th), np.sin(-th)
    return np.array([[c, -s], [s, c]])                      # det +1: a rotation, never a mirror


def draw_site(seq: str, xy: np.ndarray, pt: np.ndarray, t: int, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Rasterise one site's 7 binary layers. Returns (layers uint8 (7, SIZE, SIZE), P = pixel offsets of every base
    in math orientation, y up)."""
    R = rotation_for(xy, t)
    P = ((xy - xy[t]) @ R.T) * (PX_PER_STEP / step)          # offsets in pixels, target at (0, 0)
    col = C0 + P[:, 0]
    row = C0 - P[:, 1]                                       # image rows grow downwards; same convention for all
    near = (np.abs(P[:, 0]) <= C0 + 4) & (np.abs(P[:, 1]) <= C0 + 4)
    imgs = [Image.new("1", (SIZE, SIZE), 0) for _ in LAYERS]
    dr = [ImageDraw.Draw(im) for im in imgs]
    idx = np.flatnonzero(near)
    for i in idx:                                            # backbone segments touching the box
        for j in (i - 1, i + 1):
            if 0 <= j < len(xy) and (j > i or not near[j]):
                dr[0].line([(col[i], row[i]), (col[j], row[j])], fill=1, width=1)
        p = pt[i]
        if p >= 0 and (p > i or not near[p]):               # each pair drawn once
            dr[1].line([(col[i], row[i]), (col[p], row[p])], fill=1, width=1)
        L = LETTER_LAYER.get(seq[i].upper())
        if L is not None:
            dr[L].point((round(col[i]), round(row[i])), fill=1)
    dr[6].ellipse((C0 - 2, C0 - 2, C0 + 2, C0 + 2), fill=1)
    arr = np.stack([np.asarray(im, dtype=np.uint8) for im in imgs])
    return arr, P


def partner_anchor(pt: np.ndarray, t: int) -> int | None:
    """The base opposite the target: its pair partner; if unpaired, the partner of the nearest paired base within +-5
    (5' side first on ties); else None."""
    if pt[t] >= 0:
        return int(pt[t])
    for d in range(1, 6):
        for j in (t - d, t + d):
            if 0 <= j < len(pt) and pt[j] >= 0:
                return int(pt[j])
    return None


def site_geometry(P: np.ndarray, pt: np.ndarray, t: int, n: int) -> dict:
    """Orientation smoke-test values and what the box holds beyond the strip."""
    g = {}
    g["tm1_left"] = bool(P[t - 1, 0] < 0) if t - 1 >= 0 else None
    g["tp1_right"] = bool(P[t + 1, 0] > 0) if t + 1 < n else None
    g["paired"] = bool(pt[t] >= 0)
    g["partner_below"] = bool(P[pt[t], 1] < 0) if pt[t] >= 0 else None
    q = partner_anchor(pt, t)
    j = np.arange(n)
    dist_t = np.abs(j - t)
    dist_q = np.abs(j - q) if q is not None else np.full(n, 10 ** 9)
    out = (dist_t > STRIP) & (dist_q > STRIP)
    inbox = (np.abs(P[:, 0]) < C0) & (np.abs(P[:, 1]) < C0)
    incen = (np.abs(P[:, 0]) <= CENTRAL_STEPS * PX_PER_STEP) & (np.abs(P[:, 1]) <= CENTRAL_STEPS * PX_PER_STEP)
    g["n_out_box"] = int((out & inbox).sum())
    g["n_out_central"] = int((out & incen).sum())
    inreach = (np.abs(P[:, 0]) <= STRIP_REACH_STEPS * PX_PER_STEP) & (np.abs(P[:, 1]) <= STRIP_REACH_STEPS * PX_PER_STEP)
    g["n_out_reach32"] = int((out & inreach).sum())
    g["strand_left_to_right"] = bool(P[min(t + 1, n - 1), 0] > P[max(t - 1, 0), 0])
    sel = out & inbox
    g["nearest_out_seqdist"] = int(np.minimum(dist_t, dist_q)[sel].min()) if sel.any() else None
    g["has_anchor"] = q is not None
    return g
