"""Check development-site, fold and artifact identity for the archived picture reader."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PNAS = ROOT / "upstream"
SHORT = ROOT / "adarpro/short_context"
PICTURE = SHORT / "ideas/I8_fold_accessibility/C_picture_cnn"
RAW_DIR = PNAS / "data/derived/cross_tissue"
CONTEXTS = ("Artery", "Brain", "Liver", "MuscleSkeletal", "Combined")
FOLDS = range(5)
SLOTS = range(1, 6)
PNAS_SEEDS = (20260821, 20265821, 20270821, 20275821, 20280821)
ARMS = {"s16_i8c_pet1_yng": "puzzler_eterna", "s16_i8c_pets_yng": "puzzler_eterna_scrambled"}
SITE_KEY = ["pair_id", "parent_position", "site_id"]
CANONICAL_ID = ["example_id", "context", *SITE_KEY, "source_split", "development_fold", "label"]
RAW_ID = ["context", *SITE_KEY, "development_fold", "binary_label"]

BATCH_SIZE = 256


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pin(path, expected=None):
    digest = sha256(path)
    if expected is not None and digest != expected:
        raise ValueError(f"Digest mismatch for {path}")
    print(f"SHA256 {digest} {path.relative_to(ROOT)}")
    return digest


def read_positions(path, columns, position_column):
    frame = pd.read_parquet(path, columns=[position_column if c == "parent_position" else c for c in columns])
    return frame.rename(columns={position_column: "parent_position"})


def check_development(frame):
    if not set(frame.source_split).issubset({"train", "valid"}):
        raise ValueError("Expected a development-only input")


def check_pair_folds(frame):
    if set(frame.development_fold) != set(FOLDS) or frame.groupby("pair_id").development_fold.nunique().max() != 1:
        raise ValueError("Expected five folds with each pair assigned to exactly one")


def count_with_images(rows, index):
    return rows[SITE_KEY].merge(index, on=SITE_KEY, how="left", validate="many_to_one").site_index.notna().sum()


def epoch_batches(canonical, fold):
    inner = (fold + 1) % len(FOLDS)
    draws = (~canonical.development_fold.isin([fold, inner])).sum()
    selects = canonical.development_fold.eq(inner).sum()
    return math.ceil(draws / BATCH_SIZE) + math.ceil(selects / BATCH_SIZE)


def verify_pnas_scores(canonical, context, registry_hashes):
    identity = canonical.example_id.to_numpy()
    cache_root = PNAS / "experiments/runs/step11/scores"
    for seed in PNAS_SEEDS:
        cache = cache_root / f"seed{seed}" / f"{context}.parquet"
        if sha256(cache) != registry_hashes[str(seed)]:
            raise ValueError(f"Score cache hash differs from the registered development run: {cache}")
        meta = json.loads(cache.with_suffix(".json").read_text())
        if meta["canonical_test_access"] is not False or len(meta["checkpoints"]) != 2 * len(FOLDS):
            raise ValueError(f"Unexpected development score receipt: {cache}")
        if any(value > 1e-5 for value in meta["maximum_reproduction_difference"].values()):
            raise ValueError(f"Original score recreation failed: {cache}")
        keys = pd.read_parquet(cache, columns=["example_id", "outer_fold"])
        if len(keys) != len(identity) * len(FOLDS):
            raise ValueError(f"Wrong number of score rows: {cache}")
        for fold in FOLDS:
            if not np.array_equal(identity, keys.loc[keys.outer_fold.eq(fold), "example_id"].to_numpy()):
                raise ValueError(f"Score cache identity failed: {cache}, fold {fold}")
    return len(PNAS_SEEDS)


def get_baseline_receipts(master_hash):
    path = PNAS / "experiments/experiments.csv"
    ids = {f"gap_stage_seed_curve_{context}_seed20260821_v2": context for context in CONTEXTS}
    with path.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["run_id"] in ids]
    if len(rows) != len(ids):
        raise ValueError("Expected one registered development averaging curve per endpoint")
    receipts = {}
    for row in rows:
        hashes = json.loads(row["input_hashes"])
        if row["canonical_test_access"] != "false" or hashes["site_master"] != master_hash:
            raise ValueError(f"Registered baseline uses a different development input: {row['run_id']}")
        receipts[ids[row["run_id"]]] = hashes["score_caches"]
    if set(receipts) != set(CONTEXTS):
        raise ValueError("Missing registered development endpoint")
    return receipts


def verify_pictures(canonical, archived, raw, context, receipts):
    count = 0
    for fold in FOLDS:
        inner = (fold + 1) % len(FOLDS)
        assessment = canonical.loc[canonical.development_fold.eq(fold)]
        selection = archived.loc[archived.development_fold.eq(inner)]
        fit = raw.loc[~raw.development_fold.isin([fold, inner]) & raw.binary_label.isin([0, 1])]
        groups = [set(frame.pair_id) for frame in (assessment, selection, fit)]
        if any(left & right for left, right in itertools.combinations(groups, 2)):
            raise ValueError(f"Picture roles overlap in {context}, fold {fold}")
        train_draws = (~archived.development_fold.isin([fold, inner])).sum()
        selected_columns = ["example_id", "context", "pair_id", "pair_local_key", "label", "development_fold"]
        expected = assessment[selected_columns].sort_values("example_id").reset_index(drop=True)
        for arm, slot in itertools.product(ARMS, SLOTS):
            path = PICTURE / f"c_tree/runs/seed{slot}/{arm}/{context}/outer_{fold}"
            receipt = receipts.loc[(context, arm, fold, slot)]
            config = json.loads((path / "config.json").read_text())
            expected_config = {
                "context": context, "mode": arm, "outer_fold": fold, "inner_fold": inner,
                "canonical_test_access": False, "per_epoch_samples": train_draws,
                "seed": 20260821 + 10000 * slot, "batch_size": BATCH_SIZE, "epochs": 400,
            }
            if any(config[key] != value for key, value in expected_config.items()):
                raise ValueError(f"Wrong picture training roles or recipe: {path}")
            if config["arch_spec"]["picture_input"] != ARMS[arm]:
                raise ValueError(f"Wrong picture bank: {path}")
            if receipt.state != "COMPLETED" or receipt.check != "PASS" or (path / "best.pth").stat().st_size == 0:
                raise ValueError(f"Picture checkpoint receipt failed: {path}")
            saved = pd.read_parquet(path / "outer_predictions.parquet", columns=selected_columns)
            saved = saved.sort_values("example_id").reset_index(drop=True)
            pd.testing.assert_frame_equal(expected, saved, check_dtype=False)
            count += 1
    return count
