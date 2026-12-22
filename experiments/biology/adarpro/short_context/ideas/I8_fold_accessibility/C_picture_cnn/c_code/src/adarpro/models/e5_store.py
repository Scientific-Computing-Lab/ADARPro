"""Check auxiliary tensor stores."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

DATA_FILES = ("crops.parquet", "nodes.parquet", "edges.parquet", "sites.parquet", "ends.parquet", "pairs.parquet",
              "crosswalk.parquet", "test_keys.parquet")
FV_PATTERN = r"[0-9a-f]{64}"           # == E2 ArchSpec.validate
FEATURE_VERSION_RULE = (
    "sha256(json.dumps({data file name: sha256 hex of its bytes}, sort_keys=True).encode()).hexdigest() over the 8 "
    "data files " + ", ".join(DATA_FILES) + "; 64 lowercase hex (the E2 ArchSpec.validate form [0-9a-f]{64}); the "
    "store directory is named by it; the manifest is not hashed. Verify a loaded store with "
    "e5_store.verify_store(store_dir, expected) (protocol).")


# value for seg_len / n_loops_beyond / d_crop_* at an end letter / d_parent_end at the molecule end).
SENTINELS = {
    "nodes.d_crop_end": {"sentinel": -1, "valid_when": "the crop letter is not 'N' (crops.sequence[k] != 'N')"},
    "nodes.d_crop_linker": {"sentinel": -1, "valid_when": "the crop letter is not 'N'"},
    "sites.parent_pos": {"sentinel": -1, "valid_when": "sites.node_seg != 0 (0 = crop linker letter)"},
    "sites.parent_arm": {"sentinel": -1, "valid_when": "sites.node_seg != 0"},
    "sites.d_parent_linker": {"sentinel": -1, "valid_when": "sites.node_seg != 0"},
    "sites.d_parent_end": {"sentinel": -1, "valid_when": "sites.node_seg != 0"},
    "ends.crop_pos/parent_pos/parent_arm/seg_lo/seg_hi": {"sentinel": -1, "valid_when": "ends.present"},
    "ends.seg_len/n_loops_beyond": {"sentinel": 0, "valid_when": "ends.present (0 is also a real value)"},
    "ends.nearest_loop_dist": {"sentinel": -1, "valid_when": "ends.present & ends.has_loop_beyond"},
    "ends.nearest_loop_size": {"sentinel": 0, "valid_when": "ends.present & ends.has_loop_beyond"},
    "crops.p1_pp_partner/own/linker": {"sentinel": "NaN", "valid_when": "crops.has_linker (P1 descriptors, not "
                                                                         "module inputs)"},
}


class StoreMismatch(RuntimeError):
    pass


def sha256_file(path, block: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(block):
            h.update(chunk)
    return h.hexdigest()


def feature_version_from_hashes(file_sha: dict) -> str:
    if set(file_sha) != set(DATA_FILES):
        raise StoreMismatch(f"data file set {sorted(file_sha)} != {sorted(DATA_FILES)}")
    return hashlib.sha256(json.dumps(file_sha, sort_keys=True).encode()).hexdigest()


def compute_feature_version(store_dir) -> tuple[str, dict]:
    store_dir = Path(store_dir)
    file_sha = {f: sha256_file(store_dir / f) for f in DATA_FILES}
    return feature_version_from_hashes(file_sha), file_sha


def verify_store(store_dir, expected: str | None = None, check_dir_name: bool = True,
                 require_status_ok: bool = True) -> dict:
    """Recompute the feature_version from the data bytes and refuse (StoreMismatch) unless it equals the manifest's,
    the per-file sha256 in the manifest, the directory name (check_dir_name), the STATUS line, and `expected`."""
    store_dir = Path(store_dir)
    problems = []
    if expected is not None and not re.fullmatch(FV_PATTERN, str(expected)):
        problems.append(f"expected feature_version {expected!r} is not 64 lowercase hex")
    manifest = json.loads((store_dir / "manifest.json").read_text())
    fv, file_sha = compute_feature_version(store_dir)
    if manifest.get("feature_version") != fv:
        problems.append(f"manifest feature_version {manifest.get('feature_version')!r} != recomputed {fv}")
    for f in DATA_FILES:
        m_sha = manifest.get("tables", {}).get(f, {}).get("sha256")
        if m_sha != file_sha[f]:
            problems.append(f"{f}: manifest sha256 {m_sha} != file bytes {file_sha[f]}")
    if check_dir_name and store_dir.name != fv:
        problems.append(f"directory name {store_dir.name!r} != recomputed {fv}")
    if expected is not None and expected != fv:
        problems.append(f"expected {expected} != recomputed {fv}")
    if require_status_ok:
        status = (store_dir / "STATUS").read_text()
        if not status.startswith("OK ") or f"feature_version={fv}" not in status.split():
            problems.append(f"STATUS is not 'OK ... feature_version={fv}': {status.strip()!r}")
    if problems:
        raise StoreMismatch("; ".join(problems))
    return manifest


# ------------------------------------------------------------------------------------------------ builder helpers
def masked_log1p(values, valid) -> np.ndarray:
    """log1p on the valid entries, 0.0 placeholder elsewhere; raises if a valid entry is negative or NaN (so a
    sentinel can never reach log1p)."""
    v = np.asarray(values, dtype=np.float64)
    ok = np.asarray(valid, dtype=bool)
    if v.shape != ok.shape:
        raise ValueError(f"shape {v.shape} != mask {ok.shape}")
    bad = ok & ~(v >= 0)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} valid entries are negative / NaN (unmasked sentinel?)")
    out = np.zeros_like(v)
    out[ok] = np.log1p(v[ok])
    return out


def standardise_masked(x, valid, mean: float, std: float) -> np.ndarray:
    """(x - mean) / std on the valid entries, 0.0 on the masked ones AFTER standardisation (protocol)."""
    if not (np.isfinite(mean) and np.isfinite(std) and std > 0):
        raise ValueError(f"bad standardisation stats mean={mean} std={std}")
    x = np.asarray(x, dtype=np.float64)
    ok = np.asarray(valid, dtype=bool)
    out = np.where(ok, (x - mean) / std, 0.0)
    assert_finite("standardise_masked", out)
    return out


def assert_finite(name: str, arr) -> None:
    a = np.asarray(arr, dtype=np.float64)
    n_bad = int((~np.isfinite(a)).sum())
    if n_bad:
        raise ValueError(f"{name}: {n_bad} non-finite values")


# ------------------------------------------------------------------------------------------------ CLI
def _main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify")
    v.add_argument("store_dir")
    v.add_argument("--expect")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args(argv)
    if args.cmd == "verify":
        try:
            m = verify_store(args.store_dir, args.expect)
        except StoreMismatch as exc:
            print(f"REFUSED {args.store_dir}: {exc}")
            return 1
        print(f"OK {args.store_dir}: feature_version {m['feature_version']} recomputed from the 8 data files == "
              f"manifest == directory name == STATUS" + (" == --expect" if args.expect else "") +
              f"; matches {FV_PATTERN}: {bool(re.fullmatch(FV_PATTERN, m['feature_version']))}")
        return 0
    fa, sa = compute_feature_version(args.a)
    fb, sb = compute_feature_version(args.b)
    for f in DATA_FILES:
        print(f"{f}: {'identical' if sa[f] == sb[f] else 'DIFFERENT'} ({sa[f][:16]} / {sb[f][:16]})")
    print(f"recomputed full feature_version: a {fa} / b {fb}; all 8 data files identical: "
          f"{all(sa[f] == sb[f] for f in DATA_FILES)}")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
