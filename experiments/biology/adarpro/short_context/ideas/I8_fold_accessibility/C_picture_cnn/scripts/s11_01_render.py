"""Render intact and spatially shuffled images."""
from __future__ import annotations

import argparse
import hashlib
import json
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s3_render as s3  # noqa: E402  (importing runs no step-3 code: main() is behind __name__)
from mdtable import md  # noqa: E402

fe, fr = s3.fe, s3.fr
ROOT, DATA, RES, LOGS = s3.ROOT, s3.DATA, s3.RES, s3.LOGS
FIG = ROOT / "figures"
N_SITES = 83185
N_FOLDS = 705
MAX_PROCS = 16                        # the step-11 prep cap on the shared alu box (another audit is running)
GATE_SEED = 20261114                  # the regression-gate sample's rng seed
GATE_N = 2000
LUT = np.array([bin(i).count("1") for i in range(256)], np.uint8)   # popcount of one packed byte
# step 3's gallery sites, read off the y-labels of figures/s3_gallery/s3_gallery.png (pair, position); the gallery
# rule below (copied from s3_render.publish_gallery) must reproduce them, or the check fails
S3_GALLERY_EXPECTED = [(763, 68), (865, 426), (875, 411), (85, 524), (767, 546), (465, 396), (326, 98), (326, 141)]
P_S3_GALLERY = FIG / "s3_gallery" / "s3_gallery.png"
GATE_COORDS = RES / "s11_layout_coords.parquet"   # v2 (B27): the layout survey's coordinates, for gate G5
FINGERPRINT_FILES = {"s11_01_render.py": Path(__file__).resolve(), "s3_render.py": HERE / "s3_render.py",
                     "fold_render.py": Path(fr.__file__).resolve(), "fold_elements.py": Path(fe.__file__).resolve(),
                     "s1_sites.parquet": s3.P_SITES, "parent_lookup.parquet": s3.P_PARENT}


# ----------------------------------------------------------------------------------------------- helpers
def sha256(path: Path, buf: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(buf), b""):
            h.update(b)
    return h.hexdigest()


def fingerprint() -> dict:
    import PIL
    import RNA
    fp = {f"sha256 {k}": sha256(p) for k, p in FINGERPRINT_FILES.items()}
    cpu = next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")), "unknown")
    # the CPU model is part of the fingerprint: the rotation (arctan2 / cos / sin in s3_render.rotation_for) differs in
    # its last bits between AVX2 (alu16, step 3's host) and AVX-512 (alu17), which flips a truncated line pixel at a
    # float tie (results/s11_01b_gate_diagnosis.md)
    fp.update({"ViennaRNA": RNA.__version__, "Pillow": PIL.__version__, "numpy": np.__version__,
               "python": sys.executable, "cpu": cpu})
    return fp


def load_folds(structures: Path | None) -> tuple[pd.DataFrame, dict]:
    """The stored folds (s2_out/parent_lookup.parquet), or the stored sequences with the structures of `structures`.
    Raises with a clear message on anything the renderer cannot draw faithfully."""
    par = pd.read_parquet(s3.P_PARENT)[["pair_id", "parent_sequence", "parent_structure"]].copy()
    par["pair_id"] = par.pair_id.astype(int)
    info = {"structures": "stored MFE folds (s2_out/parent_lookup.parquet)"}
    if structures is None:
        return par, info
    alt = pd.read_parquet(structures)
    for c in ("pair_id", "parent_structure"):
        if c not in alt.columns:
            raise SystemExit(f"--structures {structures}: column {c!r} missing (have {list(alt.columns)})")
    alt = alt.copy()
    alt["pair_id"] = alt.pair_id.astype(int)
    if alt.pair_id.duplicated().any():
        raise SystemExit(f"--structures: {int(alt.pair_id.duplicated().sum())} duplicated pair_id")
    if set(alt.pair_id) != set(par.pair_id):
        raise SystemExit(f"--structures: pair_id set differs from the stored folds "
                         f"(missing {len(set(par.pair_id) - set(alt.pair_id))}, extra {len(set(alt.pair_id) - set(par.pair_id))})")
    m = par.merge(alt.rename(columns={"parent_structure": "alt_structure", "parent_sequence": "alt_sequence"}),
                  on="pair_id", how="left", validate="one_to_one")
    bad_len = int((m.alt_structure.str.len() != m.parent_sequence.str.len()).sum())
    if bad_len:
        raise SystemExit(f"--structures: {bad_len} structures differ in length from the stored sequence")
    if "alt_sequence" in m.columns:
        norm = lambda s: s.str.upper().str.replace("T", "U", regex=False)   # noqa: E731
        bad_seq = int((norm(m.alt_sequence) != norm(m.parent_sequence)).sum())
        if bad_seq:
            raise SystemExit(f"--structures: {bad_seq} sequences differ from the stored ones")
    chars = set("".join(m.alt_structure))
    if not chars <= set("()."):
        raise SystemExit(f"--structures: characters {sorted(chars - set('().'))} found; only '(' ')' '.' can be drawn "
                         "(pseudoknots are not drawable by ViennaRNA layouts: strip them in the folding step)")
    bpd, same, nbp = [], 0, []
    for r in m.itertuples():
        pa, pb = fe.pair_table(r.parent_structure), fe.pair_table(r.alt_structure)   # raises if unbalanced
        sa = {(i, int(j)) for i, j in enumerate(pa) if j > i}
        sb = {(i, int(j)) for i, j in enumerate(pb) if j > i}
        bpd.append(len(sa ^ sb))
        nbp.append(len(sb))
        same += int(r.alt_structure == r.parent_structure)
    bpd = np.array(bpd)
    info = {"structures": str(structures), "sha256 structures": sha256(Path(structures)),
            "folds identical to the stored MFE": f"{same} / {len(m)}",
            "base-pair distance to the stored MFE: median": float(np.median(bpd)),
            "base-pair distance: max": int(bpd.max()), "base pairs per fold: median": float(np.median(nbp))}
    par["parent_structure"] = m.alt_structure.to_numpy()
    return par, info


def load_coords(path: Path, program: str, par: pd.DataFrame) -> tuple[dict, dict]:
    """v2 (B27): given layout coordinates for the 705 folds -- a parquet (pair_id, program, i, x, y), rows of
    `program` -- as {pair_id: (n, 2) float array}. Refuses unless every fold has exactly i = 0..n-1 (n = the stored
    sequence's length) with finite x, y. The coordinates are used as the layout's own (rotation and scale are still
    step 3's, in s3.draw_site)."""
    C = pd.read_parquet(path)
    for c in ("pair_id", "program", "i", "x", "y"):
        if c not in C.columns:
            raise SystemExit(f"--coords {path}: column {c!r} missing (have {list(C.columns)})")
    C = C[C.program == program]
    if C.empty:
        raise SystemExit(f"--coords {path}: no rows for program {program!r}")
    C = C.sort_values(["pair_id", "i"])
    lens = dict(zip(par.pair_id.astype(int), par.parent_sequence.str.len()))
    out = {}
    for p, g in C.groupby("pair_id"):
        p = int(p)
        n = lens.get(p)
        if n is None:
            raise SystemExit(f"--coords: pair_id {p} not in the stored folds")
        if not (g.i.to_numpy() == np.arange(n)).all():
            raise SystemExit(f"--coords: pair {p}: i is not exactly 0..{n - 1}")
        xy = g[["x", "y"]].to_numpy(float)
        if not np.isfinite(xy).all():
            raise SystemExit(f"--coords: pair {p}: non-finite coordinates")
        out[p] = xy
    if set(out) != set(lens):
        raise SystemExit(f"--coords: {len(set(lens) - set(out))} folds have no coordinates for {program!r}")
    return out, {"coords": str(path), "coords program": program, "sha256 coords": sha256(Path(path)),
                 "coords rows": int(len(C))}


def dilate1(bb: np.ndarray) -> np.ndarray:
    """(..., H, W) bool -> True where any pixel within Chebyshev distance 1 is True."""
    p = np.pad(bb, [(0, 0)] * (bb.ndim - 2) + [(1, 1), (1, 1)])
    H, W = bb.shape[-2:]
    out = np.zeros_like(bb)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            out |= p[..., dy:dy + H, dx:dx + W]
    return out


# ----------------------------------------------------------------------------------------------- one molecule
def work(job: tuple) -> dict:
    """One molecule under one layout: census row, coordinates, its sites' pictures (+ scrambled), per-site values."""
    pair_id, seq, ss, sites, layout, scrambled, xy_given = job
    pt = fe.pair_table(ss)
    out = {"pair_id": pair_id, "census": None, "pics": [], "scr": [], "geo": [], "coords": None}
    try:
        # v2 (B27): coordinates may be given (--coords, a drawing program outside ViennaRNA); else ViennaRNA's layout
        xy = np.asarray(xy_given, float) if xy_given is not None else fr.layout_coords(seq, ss, layout)
    except Exception as e:                                    # recorded; the census check fails on it
        out["census"] = {"pair_id": pair_id, "program": layout, "ok": False, "error": repr(e)}
        return out
    n = len(ss)
    step = float(np.median(np.linalg.norm(np.diff(xy, axis=0), axis=1)))   # as s3_render.work
    out["census"] = {"pair_id": pair_id, "program": layout, "ok": True, "n": n, "step": step,
                     "crossings": fr.backbone_crossings(xy), "clashes": fr.clashes(xy),
                     "pair_dist_ratio": fr.pair_distance_ratio(xy, pt)}
    out["coords"] = pd.DataFrame({"pair_id": pair_id, "program": layout, "i": np.arange(n), "x": xy[:, 0], "y": xy[:, 1]})
    NL = len(s3.LAYERS)
    letters = np.array([c.upper() in s3.LETTER_LAYER for c in seq])
    for site_index, t in sites:
        t = int(t)
        arr, P = s3.draw_site(seq, xy, pt, t, step)          # step 3's drawing, unchanged
        out["pics"].append((int(site_index), np.packbits(arr, axis=-1)))
        g = s3.site_geometry(P, pt, t, n)
        g.update({"site_index": int(site_index), "program": layout, "centre_target": int(arr[6, s3.C0, s3.C0]),
                  "centre_A": int(arr[2, s3.C0, s3.C0]), **{f"px_{L}": int(arr[k].sum()) for k, L in enumerate(s3.LAYERS)}})
        # order smoke-test: the letters of bases t-1 and t+1 sit at their own pixels in their own layers.
        # v2 (B27): a neighbour the layout draws OUTSIDE the box has no pixel to check; it is counted
        # (neighbour_out_of_box), not judged. v1 failed such sites, which step 3's own accepted puzzler pictures
        # also have (4 sites, pair 278), so v1 refused EternaFold / MXfold2 for a faithful drawing (pair 325).
        col, row = np.round(s3.C0 + P[:, 0]).astype(int), np.round(s3.C0 - P[:, 1]).astype(int)
        nb_ok, nb_out = True, 0
        for j in (t - 1, t + 1):
            if 0 <= j < n and letters[j]:
                c, w = col[j], row[j]
                if 0 <= c < s3.SIZE and 0 <= w < s3.SIZE:
                    nb_ok &= bool(arr[s3.LETTER_LAYER[seq[j].upper()], w, c] == 1)
                else:
                    nb_out += 1
        g["neighbour_letters_ok"] = nb_ok
        g["neighbour_out_of_box"] = nb_out
        # letters vs backbone: exact (same pixel) and within 1 px (Pillow truncates line ends, letters are rounded)
        let = arr[2:6].any(0)
        bb = arr[0].astype(bool)
        g["letter_px"] = int(let.sum())
        g["letter_off_backbone_exact"] = int((let & ~bb).sum())
        g["letter_off_backbone_1px"] = int((let & ~dilate1(bb)).sum())
        # resolution (s3c's definition): bases with a letter whose rounded pixel lies in the box, and shared pixels
        inb = (col >= 0) & (col < s3.SIZE) & (row >= 0) & (row < s3.SIZE) & letters
        g["bases_in_box"] = int(inb.sum())
        g["collisions"] = int(inb.sum()) - len(set(zip(col[inb].tolist(), row[inb].tolist())))
        out["geo"].append(g)
        if scrambled:                                         # arm S: step 3's rule, this site's own seed
            perm = np.random.default_rng(s3.SCRAMBLE_SEED + int(site_index)).permutation(s3.SIZE * s3.SIZE)
            s = arr.reshape(NL, -1)[:, perm].reshape(arr.shape)
            out["scr"].append((int(site_index), np.packbits(s, axis=-1)))
    return out


def render(layout: str, par: pd.DataFrame, sites: pd.DataFrame, subset: np.ndarray | None, scrambled: bool,
           procs: int, log: logging.Logger, coords: dict | None = None) -> dict:
    """Draw `subset` (site_index array; None = all sites). Returns arrays whose row k is site rows[k].
    coords (v2, B27): {pair_id: (n, 2) array} given coordinates; `layout` is then only the program label."""
    want = sites if subset is None else sites[sites.site_index.isin(set(subset.tolist()))]
    by_pair = {int(p): list(zip(g.site_index, g.parent_local_position)) for p, g in want.groupby("pair_id")}
    jobs_par = par if subset is None else par[par.pair_id.isin(list(by_pair))]
    jobs = [(int(r.pair_id), r.parent_sequence, r.parent_structure, by_pair.get(int(r.pair_id), []), layout, scrambled,
             None if coords is None else coords[int(r.pair_id)])
            for r in jobs_par.itertuples()]
    rows = np.arange(len(sites)) if subset is None else np.sort(subset)
    pos = {int(s): k for k, s in enumerate(rows)}
    shape = (len(rows), len(s3.LAYERS), s3.SIZE, s3.SIZE // 8)
    pics = np.zeros(shape, np.uint8)
    scr = np.zeros(shape, np.uint8) if scrambled else None
    filled = np.zeros(len(rows), bool)
    census, geo, coords = [], [], []
    t0 = time.time()
    with Pool(procs) as pool:
        for k, o in enumerate(pool.imap_unordered(work, jobs, chunksize=4)):
            census.append(o["census"])
            geo += o["geo"]
            if o["coords"] is not None:
                coords.append(o["coords"])
            for si, a in o["pics"]:
                pics[pos[si]] = a
                filled[pos[si]] = True
            for si, a in o["scr"]:
                scr[pos[si]] = a
            if (k + 1) % 100 == 0:
                log.info(f"  {layout}: {k + 1}/{len(jobs)} molecules ({time.time() - t0:.0f}s)")
    log.info(f"  {layout}: {len(jobs)} molecules, {int(filled.sum())} pictures in {time.time() - t0:.1f}s")
    return {"rows": rows, "pics": pics, "scr": scr, "filled": filled, "census": pd.DataFrame(census),
            "geo": pd.DataFrame(geo).sort_values("site_index").reset_index(drop=True) if geo else pd.DataFrame(),
            "coords": pd.concat(coords, ignore_index=True) if coords else pd.DataFrame(), "seconds": time.time() - t0}


def compare(new: np.ndarray, ref_path: Path, rows: np.ndarray, label: str) -> tuple[dict, list]:
    ref = np.load(ref_path, mmap_mode="r")
    old = np.asarray(ref[rows])
    same = (new.reshape(len(rows), -1) == old.reshape(len(rows), -1)).all(1)
    det = []
    for k in np.flatnonzero(~same):
        a = np.unpackbits(new[k], axis=-1)[:, :, :s3.SIZE]
        b = np.unpackbits(old[k], axis=-1)[:, :, :s3.SIZE]
        d = (a != b).sum((1, 2))
        det.append({"comparison": label, "site_index": int(rows[k]), "pixels_differing": int(d.sum()),
                    **{f"diff_{L}": int(d[j]) for j, L in enumerate(s3.LAYERS)}})
    summ = {"comparison": label, "reference": str(ref_path.relative_to(ROOT)), "sites": len(rows),
            "bit_identical": int(same.sum()), "differing": int((~same).sum()),
            "pixels_differing_total": int(sum(r["pixels_differing"] for r in det)),
            "pass": bool(same.all())}
    return summ, det


# ----------------------------------------------------------------------------------------------- modes
def mode_gate(args, log) -> int:
    sites = pd.read_parquet(s3.P_SITES)
    assert len(sites) == N_SITES and (sites.site_index.to_numpy() == np.arange(N_SITES)).all()
    sample = np.sort(np.random.default_rng(args.gate_seed).choice(N_SITES, args.gate_n, replace=False))
    pd.DataFrame({"site_index": sample}).to_csv(RES / "s11_01_regression_sample.csv", index=False)
    log.info(f"gate: {len(sample)} sites (rng seed {args.gate_seed}), {sites[sites.site_index.isin(sample)].pair_id.nunique()} molecules")
    stored, _ = load_folds(None)
    refed, refed_info = load_folds(s3.P_PARENT)                # the stored folds fed back through the loader
    summ, det = [], []
    r = render("naview", stored, sites, sample, True, args.procs, log)
    for lab, arr, ref in [("G1 naview", r["pics"], "pictures_naview.npy"),
                          ("G3 naview scrambled", r["scr"], "pictures_naview_scrambled.npy")]:
        s, d = compare(arr, DATA / ref, r["rows"], lab)
        summ.append({**s, "render_seconds": round(r["seconds"], 1)}); det += d
    r = render("puzzler", stored, sites, sample, False, args.procs, log)
    s, d = compare(r["pics"], DATA / "pictures_puzzler.npy", r["rows"], "G2 puzzler")
    summ.append({**s, "render_seconds": round(r["seconds"], 1)}); det += d
    r = render("puzzler", refed, sites, sample, False, args.procs, log)
    s, d = compare(r["pics"], DATA / "pictures_puzzler.npy", r["rows"],
                   "G4 puzzler, stored folds via --structures (wiring smoke-test)")
    summ.append({**s, "render_seconds": round(r["seconds"], 1)}); det += d
    # v2 (B27): G5 -- the --coords path. The layout survey's stored puzzler coordinates (equal to data/s3_coords.parquet,
    # survey check) fed in as given coordinates must reproduce pictures_puzzler.npy. Wiring smoke-test, not a validation.
    cxy, _ = load_coords(GATE_COORDS, "puzzler", stored)
    r = render("puzzler", stored, sites, sample, False, args.procs, log, coords=cxy)
    s, d = compare(r["pics"], DATA / "pictures_puzzler.npy", r["rows"],
                   "G5 puzzler, survey coordinates via --coords (wiring smoke-test)")
    summ.append({**s, "render_seconds": round(r["seconds"], 1)}); det += d
    S = pd.DataFrame(summ).sort_values("comparison").reset_index(drop=True)
    fp = fingerprint()
    S["host"] = os.uname().nodename
    S["sha256 s11_01_render.py"] = fp["sha256 s11_01_render.py"][:16]
    S.to_csv(RES / "s11_01_regression_gate.csv", index=False)
    cols = ["comparison", "site_index", "pixels_differing"] + [f"diff_{L}" for L in s3.LAYERS]
    pd.DataFrame(det, columns=cols).to_csv(RES / "s11_01_regression_sites.csv", index=False)
    ok = bool(S["pass"].all())
    fp.update({"gate_pass": ok, "gate_seed": args.gate_seed, "gate_n": args.gate_n, "host": os.uname().nodename,
               "written": time.strftime("%Y-%m-%d %H:%M:%S"), "structures loader check": refed_info})
    (RES / "s11_01_gate_fingerprint.json").write_text(json.dumps(fp, indent=1) + "\n")
    for row in S.to_dict("records"):
        log.info(f"  {'ok  ' if row['pass'] else 'FAIL'} {row['comparison']}: {row['bit_identical']}/{row['sites']} "
                 f"bit-identical, {row['differing']} differ ({row['pixels_differing_total']} pixels)")
    log.info(f"gate {'PASSED' if ok else 'FAILED'}: results/s11_01_regression_gate.csv")
    return 0 if ok else 1
