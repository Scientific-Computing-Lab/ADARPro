"""Compute RNA layout coordinates."""
from __future__ import annotations

import os
import re
import tempfile

import numpy as np

LAYOUTS = {"naview": "PLOT_TYPE_NAVIEW", "puzzler": "PLOT_TYPE_PUZZLER", "simple": "PLOT_TYPE_SIMPLE",
           "circular": "PLOT_TYPE_CIRCULAR", "turtle": "PLOT_TYPE_TURTLE"}

KIND_COLORS = {"helix": "#c9c9c9", "hairpin": "#6aa84f", "bulge": "#8e7cc3", "mismatch_1x1": "#76a5af",
               "internal": "#3d85c6", "branch_point": "#cc0000", "open_junction": "#e69138", "outer_end": "#999999"}
LINKER_COLOR = "#000000"
STATE_COLORS = {"nonedited": "#1f4e79", "intermediate": "#b8860b", "edited": "#a61c00"}
STATE_LABEL = {"nonedited": "<1%", "intermediate": "1-15%", "edited": ">=15%"}


def layout_coords(seq: str, ss: str, layout: str = "naview") -> np.ndarray:
    """(n, 2) float array of nucleotide coordinates in ViennaRNA's layout `layout`.  Raises if the layout fails or
    returns the wrong number of points."""
    import RNA
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {sorted(LAYOUTS)}")
    lay = RNA.plot_layout(ss, getattr(RNA, LAYOUTS[layout]))
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        p = os.path.join(td, "fold.eps")
        rc = RNA.plot_structure_eps(p, seq, ss, lay)
        txt = open(p).read()
    if rc != 1:
        raise RuntimeError(f"plot_structure_eps returned {rc} for layout {layout}")
    m = re.search(r"/coor\s*\[(.*?)\]\s*def", txt, re.S)
    if not m:
        raise RuntimeError("no /coor block in the EPS")
    pts = re.findall(r"\[\s*([-\d.eE+]+)\s+([-\d.eE+]+)\s*\]", m.group(1))
    xy = np.array(pts, dtype=float)
    if xy.shape != (len(ss), 2) or not np.isfinite(xy).all():
        raise RuntimeError(f"layout {layout}: got {xy.shape} coordinates for {len(ss)} nt")
    return xy


def orient_horizontal(xy: np.ndarray) -> np.ndarray:
    """Rotate (rigidly) so the drawing's long axis is horizontal, 5' end on the left.  Display only: distances,
    crossings and clashes are unchanged by a rotation."""
    c = xy - xy.mean(axis=0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    r = c @ vt.T
    if np.linalg.det(vt) < 0:                 # keep it a rotation, not a reflection
        r[:, 1] = -r[:, 1]
    if r[0, 0] > r[-1, 0]:                    # 5' end on the left (rotate 180 degrees)
        r = -r
    return r


def _seg_intersect(p1, p2, q1, q2):
    """Vectorised proper-intersection test of segment p1p2 against many segments q1q2 (arrays)."""
    def orient(a, b, c):
        return np.sign((b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0]))
    o1 = orient(p1, p2, q1)
    o2 = orient(p1, p2, q2)
    o3 = orient(q1, q2, p1)
    o4 = orient(q1, q2, p2)
    return (o1 * o2 < 0) & (o3 * o4 < 0)


def backbone_crossings(xy: np.ndarray) -> int:
    """Number of pairs of non-adjacent backbone segments (i, i+1) that cross.  0 for a drawing without overlaps."""
    a, b = xy[:-1], xy[1:]
    n = len(a)
    total = 0
    for i in range(n - 2):
        q1, q2 = a[i + 2:], b[i + 2:]
        total += int(_seg_intersect(a[i], b[i], q1, q2).sum())
    return total


def clashes(xy: np.ndarray, frac: float = 0.5) -> int:
    """Pairs of nucleotides more than 2 apart in sequence that sit closer than frac x the median backbone step."""
    step = float(np.median(np.linalg.norm(np.diff(xy, axis=0), axis=1)))
    d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
    iu = np.triu_indices(len(xy), k=3)
    return int((d[iu] < frac * step).sum())


def pair_distance_ratio(xy: np.ndarray, pt: np.ndarray) -> float:
    """Median distance between paired nucleotides / median distance between random non-adjacent nucleotides.
    Well below 1 when the coordinates follow the structure (a check that coordinates and pairs line up)."""
    pi = np.where(pt > np.arange(len(pt)))[0]
    dp = np.linalg.norm(xy[pi] - xy[pt[pi]], axis=1)
    rng = np.random.default_rng(0)
    i = rng.integers(0, len(xy), 4000)
    j = rng.integers(0, len(xy), 4000)
    keep = np.abs(i - j) > 2
    dr = np.linalg.norm(xy[i[keep]] - xy[j[keep]], axis=1)
    return float(np.median(dp) / np.median(dr))


def draw_fold(ax, xy, pt, kinds, linker=None, emph_pairs=(), emph_color="#cc0000", marks=(), title="",
              label_marks=True, s=9):
    """Backbone, pair lines, nucleotides coloured by kind; emph_pairs drawn thick; marks = list of dicts with
    pos, color, label."""
    ax.plot(xy[:, 0], xy[:, 1], "-", color="#b0b0b0", lw=0.6, zorder=1)
    pi = np.where(pt > np.arange(len(pt)))[0]
    for i in pi:
        ax.plot(xy[[i, pt[i]], 0], xy[[i, pt[i]], 1], "-", color="#dddddd", lw=0.5, zorder=1)
    for (i, j, col) in emph_pairs:
        ax.plot(xy[[i, j], 0], xy[[i, j], 1], "-", color=col, lw=2.0, zorder=3)
    cols = [KIND_COLORS.get(k, "#999999") for k in kinds]
    if linker is not None:
        for p in range(*linker):
            cols[p] = LINKER_COLOR
    ax.scatter(xy[:, 0], xy[:, 1], c=cols, s=s, zorder=2, linewidths=0)
    for k, m in enumerate(marks):
        p = m["pos"]
        ax.scatter([xy[p, 0]], [xy[p, 1]], s=s * 14, facecolors="none", edgecolors=m["color"], linewidths=2.0, zorder=5)
        if label_marks:
            ax.annotate(m["label"], xy[p], xytext=(10 + 14 * k, 16 + 14 * k), textcoords="offset points", fontsize=8,
                        color=m["color"],
                        fontweight="bold", zorder=6,
                        arrowprops=dict(arrowstyle="-", color=m["color"], lw=0.8))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=10)


def draw_arcs(ax, pt, kinds, linker=None, emph_pairs=(), marks=(), title=""):
    """Arc diagram: x = sequence position, one arc per pair (height ~ span), a kind-coloured strip on the axis."""
    from matplotlib.patches import Arc, Rectangle
    n = len(pt)
    pi = np.where(pt > np.arange(n))[0]
    emph = {(i, j): c for (i, j, c) in emph_pairs}
    for i in pi:
        j = int(pt[i])
        c = emph.get((i, j))
        ax.add_patch(Arc(((i + j) / 2, 0), j - i, (j - i) * 0.5, theta1=0, theta2=180,
                         color=c or "#9a9a9a", lw=1.8 if c else 0.35, zorder=3 if c else 2))
    cols = [KIND_COLORS.get(k, "#999999") for k in kinds]
    for p in range(n):
        ax.add_patch(Rectangle((p - 0.5, -n * 0.025), 1, n * 0.02, color=cols[p], lw=0))
    if linker is not None:
        ax.add_patch(Rectangle((linker[0] - 0.5, -n * 0.04), linker[1] - linker[0], n * 0.035, color=LINKER_COLOR,
                               lw=0))
    for m in marks:
        ax.axvline(m["pos"], color=m["color"], lw=1.2, ls="--", zorder=4)
        ax.text(m["pos"], -n * 0.06, m["short"], color=m["color"], fontsize=7, ha="center", va="top", rotation=90)
    ax.set_xlim(-2, n + 1)
    ax.set_ylim(-n * 0.12, n * 0.27)
    ax.set_yticks([])
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel("sequence position (5' arm | linker | 3' arm)")
    ax.set_title(title, fontsize=10)


def zoom(ax, xy, pt, kinds, center, half=30, **kw):
    """draw_fold restricted to the window [center-half, center+half] in sequence, framed on the window's coordinates,
    other nucleotides drawn faintly (so overlap from elsewhere in the drawing stays visible)."""
    lo, hi = max(0, center - half), min(len(xy) - 1, center + half)
    draw_fold(ax, xy, pt, kinds, s=22, **kw)
    w = xy[lo:hi + 1]
    pad = 0.15 * max(np.ptp(w[:, 0]), np.ptp(w[:, 1]), 1.0)
    ax.set_xlim(w[:, 0].min() - pad, w[:, 0].max() + pad)
    ax.set_ylim(w[:, 1].min() - pad, w[:, 1].max() + pad)
    return (w[:, 0].min() - pad, w[:, 0].max() + pad, w[:, 1].min() - pad, w[:, 1].max() + pad)
