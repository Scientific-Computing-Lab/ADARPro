"""Prepare the two development-only Combined picture banks and fold inputs."""

import argparse
import itertools
import json
import logging
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import PIL

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from check_reuse import (ARMS, BATCH_SIZE, CANONICAL_ID, CONTEXTS, FOLDS, PICTURE,
                         PNAS, RAW_DIR, RAW_ID, ROOT, SHORT, SITE_KEY, SLOTS,
                         check_development, check_pair_folds, pin, sha256)

sys.path.insert(0, str(PICTURE / "scripts"))
import s11_01_render as renderer


def aligned_crop(archive_path, paper_path, identity, key, raw=False):
    crop = pd.read_parquet(archive_path, filters=[("context", "=", "Combined")])
    paper = pd.read_parquet(
        paper_path, columns=[c for c in identity if c != "parent_position"] + [
            "local_position", "pair_local_key", "editing_index", "start2", "end1", "sequence"],
        filters=[("context", "=", "Combined")],
    ).rename(columns={"local_position": "parent_position"})
    crop = crop.rename(columns={"parent_local_position": "parent_position"})
    cols = identity + ["pair_local_key", "editing_index", "start2", "end1"]
    archived = crop.set_index(key, verify_integrity=True).sort_index()
    current = paper.set_index(key, verify_integrity=True).sort_index()
    compare = [c for c in cols if c not in key and c != "development_fold"]
    pd.testing.assert_frame_equal(archived[compare], current[compare], check_dtype=False)
    changes = archived.development_fold.ne(current.development_fold)
    changed_pairs = set(current.reset_index().loc[changes.to_numpy(), "pair_id"])
    crop["development_fold"] = current.development_fold.reindex(
        crop.set_index(key).index
    ).to_numpy()
    check_development(crop)
    check_pair_folds(crop)
    gap = crop.start2 - crop.end1
    target = [seq[int(t)] for seq, t in zip(crop.sequence, crop.local_position)]
    if not crop.kept.all() or (gap < 0).any() or set(target) != {"A"}:
        raise ValueError("Invalid crop target, kept flag, or genomic gap")
    if not crop.sequence.str.len().eq(crop.structure.str.len()).all():
        raise ValueError("Cropped sequence and structure lengths disagree")
    crop["gap_log1p"] = np.log1p(gap.to_numpy()).astype(np.float32)
    if raw:
        expected = np.where(crop.editing_index.lt(1), 0, np.where(crop.editing_index.ge(15), 1, -1))
        recorded = crop.binary_label.fillna(-1).to_numpy()
        if not np.array_equal(expected, recorded):
            raise ValueError("Raw binary labels do not match the archived sampling cutoffs")
    return crop, paper, int(changes.sum()), changed_pairs


def plan_folds(canonical, raw, out):
    partitions = []
    for outer in FOLDS:
        inner = (outer + 1) % len(FOLDS)
        training_folds = sorted(set(FOLDS) - {outer, inner})
        train = raw.loc[raw.development_fold.isin(training_folds)]
        roles = {
            "raw_fit": train,
            "canonical_fit": canonical.loc[canonical.development_fold.isin(training_folds)],
            "selection": canonical.loc[canonical.development_fold.eq(inner)],
            "assessment": canonical.loc[canonical.development_fold.eq(outer)],
        }
        roles["binary_fit"] = train.loc[train.binary_label.isin([0, 1])]
        fit_pairs = set(train.pair_id) | set(roles["canonical_fit"].pair_id)
        groups = [fit_pairs, set(roles["selection"].pair_id), set(roles["assessment"].pair_id)]
        if any(a & b for a, b in itertools.combinations(groups, 2)):
            raise ValueError(f"A pair crosses fit, selection, or assessment in outer fold {outer}")
        partition = {"outer_fold": outer, "inner_fold": inner, "training_folds": training_folds}
        for name, frame in roles.items():
            role_path = out / f"outer_{outer}_{name}.csv"
            frame[["example_id", "pair_id", "site_id", "development_fold"]].to_csv(role_path, index=False)
            partition[name] = {"rows": len(frame), "pairs": int(frame.pair_id.nunique()),
                               "path": role_path.name, "sha256": sha256(role_path)}
        partitions.append(partition)
    return partitions


def extend_banks(out, index, missing, parents, coords_path, procs):
    coords, _ = renderer.load_coords(coords_path, "puzzler", parents)
    old_count = len(index) - len(missing)
    old_index = index.iloc[:old_count]
    sample = old_index.sample(n=2000, random_state=20261114)
    same_parents = old_index.loc[old_index.pair_id.isin(missing.pair_id)].drop_duplicates("pair_id")
    old_rows = np.union1d(sample.site_index, same_parents.site_index)
    log = logging.getLogger("combined")
    refs = renderer.render("puzzler", parents, index, old_rows, True, procs, log, coords)
    if not np.array_equal(refs["rows"], old_rows) or not refs["filled"].all():
        raise ValueError("Missing reference renders")
    expected_banks = dict(line.split()[::-1] for line in (
        PICTURE / "logs/s11_pictures_sha256_puzzler_eterna.txt").read_text().splitlines())
    source_banks = {}
    for name, ref_key in zip(ARMS.values(), ("pics", "scr")):
        relative = f"data/pictures_{name}.npy"
        source_path = PICTURE / relative
        digest = pin(source_path, expected_banks[relative])
        old = np.load(source_path, mmap_mode="r", allow_pickle=False)
        if old.shape != (old_count, 7, 160, 20) or old.dtype != np.uint8:
            raise ValueError(f"Invalid archived bank {name}")
        differs = np.any(old[old_rows] != refs[ref_key], axis=(1, 2, 3))
        if differs.any():
            raise ValueError(f"{differs.sum()} of {len(old_rows)} reference renders differ in {name}")
        source_banks[name] = (old, ref_key, digest)
    print(f"Bit-identical archived reference renders in both arms: {len(old_rows)}", flush=True)

    rows = missing.site_index.to_numpy()
    rendered = renderer.render("puzzler", parents, index, rows, True, procs, log, coords)
    geo = rendered["geo"]
    if (not rendered["filled"].all() or not rendered["census"].ok.all()
            or not rendered["census"].step.round(3).eq(25.0).all()
            or not np.array_equal(geo.site_index, rows)
            or not geo.centre_target.eq(1).all() or not geo.centre_A.eq(1).all()
            or not geo.strand_left_to_right.all() or not geo.neighbour_letters_ok.all()
            or not geo.letter_off_backbone_1px.eq(0).all()):
        raise ValueError("A new picture failed the archived rendering checks")
    for start in range(0, len(rows), 512):
        part = slice(start, start + 512)
        pics, scrambled = rendered["pics"][part], rendered["scr"][part]
        expected = geo[[f"px_{layer}" for layer in renderer.s3.LAYERS]].to_numpy()[part]
        if (not np.array_equal(renderer.LUT[pics].sum(axis=(2, 3)), expected)
                or not np.array_equal(renderer.LUT[scrambled].sum(axis=(2, 3)), expected)
                or np.any(np.all(pics == scrambled, axis=(1, 2, 3)))):
            raise ValueError("A new picture failed the packed-plane or shuffle checks")
    geo.to_parquet(out / "new_image_geometry.parquet", index=False)

    banks = {}
    for name, (old, render_key, source_digest) in source_banks.items():
        filename = out / f"pictures_{name}.npy"
        bank = np.lib.format.open_memmap(filename, mode="w+", dtype=np.uint8,
                                         shape=(len(index), *old.shape[1:]))
        for start in range(0, old_count, 1024):
            bank[start:min(start + 1024, old_count)] = old[start:min(start + 1024, old_count)]
        bank[old_count:] = rendered[render_key]
        bank.flush()
        del bank
        bank = np.load(filename, mmap_mode="r", allow_pickle=False)
        for start in range(0, old_count, 1024):
            part = slice(start, min(start + 1024, old_count))
            if not np.array_equal(bank[part], old[part]):
                raise ValueError(f"A copied archived row differs in {name}")
        if not np.array_equal(bank[old_count:], rendered[render_key]):
            raise ValueError(f"An appended row differs from its render in {name}")
        banks[name] = {"path": filename.name, "sha256": sha256(filename),
                       "source_sha256": source_digest, "shape": list(bank.shape)}
    return banks, len(old_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = args.output
    out.mkdir()
    paper_master = PNAS / "data/derived/site_master.parquet"
    paper_raw = RAW_DIR / "development_raw_combined_sites.parquet"
    crop_master = SHORT / "s3_out/site_master_cropped_foldfix.parquet"
    crop_raw = SHORT / "s3_out/development_raw_combined_sites_cropped_foldfix.parquet"
    index_path = PICTURE / "data/s1_sites.parquet"
    structures = PICTURE / "data/s11_structures_eterna.parquet"
    coordinates = PICTURE / "results/s11_coords_puzzler_eterna.parquet"
    recorded = {line.split(maxsplit=2)[2]: line.split()[1] for line in
                (HERE.parent / "reuse_check.stdout").read_text().splitlines() if line.startswith("SHA256 ")}
    paths = [paper_master, paper_raw, crop_master, crop_raw, index_path, structures]
    source_pins = {str(path.relative_to(ROOT)): pin(path, recorded[str(path.relative_to(ROOT))])
                   for path in paths}
    render_library = [renderer.__file__, renderer.s3.__file__, renderer.fr.__file__, renderer.fe.__file__]
    archive_code = [PICTURE / path for path in (
        "c_registry/s11_pet_arms.json", "c_registry/s11_pet_lock.json", "c_registry/frozen_ccode.json",
        "scripts/s11_fold_body.sh", "c_code/src/adarpro/models/multitask_oof.py",
        "c_code/src/adarpro/models/graph_builder.py", "c_code/src/adarpro/models/arch_spec.py")]
    for path in [coordinates, renderer.s3.P_PARENT, *map(Path, render_library), *archive_code]:
        source_pins[str(path.relative_to(ROOT))] = pin(path)

    canonical, canonical_paper, canonical_changed, canonical_pairs = aligned_crop(
        crop_master, paper_master, CANONICAL_ID, ["example_id"])
    raw, raw_paper, raw_changed, raw_pairs = aligned_crop(
        crop_raw, paper_raw, RAW_ID, SITE_KEY, raw=True)
    if (len(canonical), len(raw), canonical_changed, raw_changed) != (19098, 93919, 13, 97):
        raise ValueError("Combined row counts or historical fold differences changed")
    if raw_pairs != canonical_pairs or len(raw_pairs) != 1:
        raise ValueError("Expected the same single corrected duplex in both crop tables")

    index = pd.read_parquet(index_path)
    if not np.array_equal(index.site_index, np.arange(len(index))):
        raise ValueError("Archive bank index is not consecutive and ordered")
    old_count = len(index)
    parents, _ = renderer.load_folds(structures)
    pnas_parents = pd.concat([canonical_paper, raw_paper])[["pair_id", "sequence"]].drop_duplicates()
    match = pnas_parents.merge(parents, on="pair_id", how="left", validate="one_to_one")
    pnas_sequence = match.sequence.str.upper().str.replace("T", "U", regex=False)
    fold_sequence = match.parent_sequence.str.upper().str.replace("T", "U", regex=False)
    if not pnas_sequence.eq(fold_sequence).all():
        raise ValueError("Combined parent sequences differ from the saved EternaFold parents")
    key = ["pair_id", "parent_local_position", "site_id"]
    required = pd.concat([canonical, raw])[SITE_KEY + ["development_fold"]].drop_duplicates()
    required = required.rename(columns={"parent_position": "parent_local_position"}).sort_values(key)
    lookup = required.merge(index[key + ["site_index"]], on=key, how="left", validate="one_to_one")
    missing = lookup.loc[lookup.site_index.isna()].copy()
    missing["site_index"] = np.arange(old_count, old_count + len(missing))
    missing["n_tissues"] = 0
    original_folds = pd.read_parquet(
        renderer.s3.P_PARENT, columns=["pair_id", "parent_structure"]
    ).set_index("pair_id", verify_integrity=True).parent_structure
    missing["parent_length"] = missing.pair_id.map(original_folds.str.len())
    missing["paired_in_parent"] = [original_folds.at[pair][pos] in "()"
                                   for pair, pos in zip(missing.pair_id, missing.parent_local_position)]
    if (old_count, len(required), len(missing), missing.pair_id.nunique()) != (83185, 93919, 10734, 172):
        raise ValueError("Combined bank coverage changed")
    extended = pd.concat([index, missing[index.columns]], ignore_index=True).astype(index.dtypes.to_dict())
    if extended.duplicated(["pair_id", "parent_local_position"]).any() or extended.site_id.duplicated().any():
        raise ValueError("Extended bank contains duplicate picture keys")
    positions = extended.rename(columns={"parent_local_position": "parent_position"}).set_index(SITE_KEY)
    for frame in (canonical, raw):
        picture_rows = positions.reindex(frame.set_index(SITE_KEY).index)
        frame["site_index"] = picture_rows.site_index.to_numpy()
        expected_keys = frame.pair_id.astype(str) + ":" + frame.parent_position.astype(str)
        if (frame.site_index.isna().any() or not frame.pair_local_key.eq(expected_keys).all()
                or not np.array_equal(frame.development_fold, picture_rows.development_fold)):
            raise ValueError("A Combined row has the wrong picture key")
    extended.to_parquet(out / "s1_sites.parquet", index=False)
    for name, frame in [("canonical_cropped", canonical), ("raw_cropped", raw)]:
        frame.rename(columns={"parent_position": "parent_local_position"}).to_parquet(
            out / f"{name}.parquet", index=False)
    folds = plan_folds(canonical, raw, out)
    print(f"Matched {len(canonical)} canonical and {len(raw)} raw rows; {len(missing)} new pictures", flush=True)
    banks, replay_rows = extend_banks(out, extended, missing, parents, coordinates, args.workers)

    files = {path.name: sha256(path) for path in out.iterdir() if path.suffix in (".csv", ".parquet")}
    all_gaps = pd.concat([canonical, raw]).groupby("pair_id").gap_log1p.nunique()
    if not all_gaps.eq(1).all():
        raise ValueError("A pair has inconsistent gaps")
    picture_seeds = {slot: 20260821 + 10000 * slot for slot in SLOTS}
    jobs = [{"context": "Combined", "arm": arm, "picture_bank": bank, "outer_fold": f,
             "inner_fold": (f + 1) % len(FOLDS), "seed_slot": slot,
             "seed": seed, "fold_seed": seed + 1000 * CONTEXTS.index("Combined") + f,
             "epochs": 400, "batch_size": BATCH_SIZE}
            for (arm, bank), f, (slot, seed) in itertools.product(
                ARMS.items(), FOLDS, picture_seeds.items())]
    manifest = {"development_only": True, "canonical_rows": len(canonical), "raw_rows": len(raw),
                "corrected_fold_rows": {"canonical": canonical_changed, "raw": raw_changed},
                "corrected_pairs": sorted(raw_pairs), "new_pictures": len(missing),
                "new_picture_parents": int(missing.pair_id.nunique()), "preserved_pictures": old_count,
                "reference_rows_bit_identical_each_bank": replay_rows,
                "renderer_environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                                         "pillow": PIL.__version__, "host": platform.node(),
                                         "disabled_cpu_features": os.environ.get("NPY_DISABLE_CPU_FEATURES", "")},
                "banks": banks, "inputs_sha256": source_pins, "files_sha256": files,
                "folds": folds, "jobs": jobs}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {len(jobs)} jobs and verified both {len(extended)}-row picture banks", flush=True)


if __name__ == "__main__":
    main()
