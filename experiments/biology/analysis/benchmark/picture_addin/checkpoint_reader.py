"""Inspect archived Cpet development readers on paired raster edits."""

import argparse
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
SC = HERE.parents[2] / "adarpro" / "short_context"
C = SC / "ideas/I8_fold_accessibility/C_picture_cnn"
TISSUES = ("Artery", "Brain", "Liver", "MuscleSkeletal")
FOLDS = (0, 3)
SLOTS = (1, 3, 5)
BANK = {"s16_i8c_pet1_yng": "puzzler_eterna", "s16_i8c_pets_yng": "puzzler_eterna_scrambled"}
REAL, SHUFFLED = BANK
SIZE = 160
CENTER = SIZE // 2
PAIR_PLANE = 1
MAX_SITES = 16
PARITY_TOL = 2e-5
LAYER_NAMES = [
    f"{kind}{block}" for block in range(1, 6) for kind in ("conv", "relu", "pool")
] + ["flatten", "dense", "dense_relu"]
IDS = ["example_id", "context", "pair_id", "pair_local_key", "development_fold"]
PRED = ["mode", "probability", "threshold", "prediction", "best_epoch"]
OUTER_COLUMNS = IDS + PRED
PERMUTATION_SEED = 20261112
READER_KEYS = ["context", "fold", "slot", "arm"]
DIAGNOSTIC_KEYS = READER_KEYS + ["input"]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_digest(path, expected):
    digest = sha256(path)
    require(digest == expected, f"Digest mismatch: {path}")
    print(f"SHA256_OK {path.relative_to(SC)} {digest}")


def validate_archive():
    job = (C / "c_jobs/i8c_s11_Cpet.sbatch").read_text()
    for relative, digest in re.findall(r'w3_sha "\$W3D/([^"]+)" ([0-9a-f]{64})', job):
        validate_digest(C / relative, digest)
    frozen = json.loads((C / "c_registry/frozen_ccode.json").read_text())
    tree = C / "c_code"
    items = []
    for folder in ("src", "code"):
        for path in sorted((tree / folder).rglob("*")):
            if path.is_file() and path.suffix in (".py", ".json") and "__pycache__" not in path.parts:
                items.append(f"{path.relative_to(tree)}:{sha256(path)}")
    code_digest = hashlib.sha256("\n".join(items).encode()).hexdigest()
    require(
        (code_digest, len(items)) == (frozen["src_code_digest"], frozen["src_code_nfiles"]),
        "Frozen CNN source digest mismatch",
    )
    print(f"FROZEN_CODE_OK {len(items)} files {code_digest}")
    validate_digest(C / "data/s1_sites.parquet", re.search(r"^W3_SITES_SHA=(\w+)", job, re.M)[1])
    for key in BANK.values():
        digest = re.search(rf"^  {key}\) W3_PIC_SHA=([0-9a-f]{{64}})", job, re.M)[1]
        validate_digest(C / "data" / f"pictures_{key}.npy", digest)
    return job


def load_development_identity():
    sites = pd.read_parquet(
        C / "data/s1_sites.parquet",
        columns=["site_index", "pair_id", "parent_local_position", "development_fold"],
    )
    require(np.array_equal(sites.site_index, np.arange(len(sites))), "Picture indexes out of order")
    require(sites.development_fold.isin(range(5)).all(), "Non-development picture fold")
    require(sites.groupby("pair_id").development_fold.nunique().eq(1).all(), "A duplex crosses picture folds")
    sites["pair_local_key"] = sites.pair_id.astype(str) + ":" + sites.parent_local_position.astype(str)
    sites = sites.set_index("pair_local_key", verify_integrity=True)
    print(f"DEVELOPMENT_BANK_INDEX_OK sites={len(sites)} pairs={sites.pair_id.nunique()}")

    # S15 assembles canonical development rows by joining the graph and CNN OOF frames.
    # The gap here is the same log1p of the genomic arm gap as the frozen pair feature.
    path = SC / "s15_addin/results/S1_addin_table.parquet"
    gap = pd.read_parquet(
        path,
        columns=["example_id", "tissue", "fold", "pair_id", "parent_local_position", "inv_genomic_gap_log1p"],
    ).rename(columns={
        "tissue": "context", "fold": "development_fold",
        "inv_genomic_gap_log1p": "gap_log1p",
    })
    gap["pair_local_key"] = gap.pair_id.astype(str) + ":" + gap.parent_local_position.astype(str)
    require(gap.example_id.is_unique and gap.development_fold.isin(range(5)).all(), "Invalid S15 development identity")
    require(gap.groupby("pair_id").gap_log1p.nunique().eq(1).all(), "Inconsistent gap within duplex")
    require(np.isfinite(gap.gap_log1p).all(), "Nonfinite S15 gap")
    print(f"DEVELOPMENT_GAP_OK rows={len(gap)} pairs={gap.pair_id.nunique()} sha256={sha256(path)}")
    return sites, gap.set_index("example_id")


def load_model(directory, config, outer, mto, arch):
    spec = arch.ArchSpec.from_dict(config["arch_spec"])
    require(spec.input_signature_sha256() == config["input_signature_sha256"], f"Input signature mismatch: {directory}")
    model, _ = mto.create_model(
        torch.device("cpu"), spec,
        feature_stats=config["feature_stats"], module_seed=config["module_seed"],
    )
    path = directory / "best.pth"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    require(saved["config"] == config, f"Checkpoint config mismatch: {directory}")
    best = saved["best"]
    require(
        int(best["epoch"]) == int(outer.best_epoch.iloc[0])
        and float(best["threshold"]) == float(outer.threshold.iloc[0]),
        f"Selected checkpoint differs from archive: {directory}",
    )
    model.load_state_dict(saved["model_state"], strict=True)
    model.eval()
    stats = config["feature_stats"]["gap_context"]
    require(
        stats["columns"] == ["gap_log1p"]
        and torch.equal(model.s16_gap_mean, torch.tensor(stats["mean"], dtype=torch.float32))
        and torch.equal(model.s16_gap_std, torch.tensor(stats["std"], dtype=torch.float32)),
        f"Gap standardization differs from config: {directory}",
    )
    return model, sha256(path)


def recorded_scores(model, pictures, gaps, mto, record=None):
    bits = mto.unpack_picture(torch.from_numpy(pictures), mto.PICTURE_LAYER_IDX["all"])
    if record is not None:
        record("input", bits)
    embedding = bits
    for name, layer in zip(LAYER_NAMES, model.s16_picture_reader):
        embedding = layer(embedding)
        if record is not None:
            record(name, embedding)
    carrier = type("GapContext", (), {"gap_context": gaps, "num_graphs": len(gaps)})
    standardized = model._s16_graph_input(carrier, "gap_context", model.s16_gap_mean, model.s16_gap_std)
    gap_embedding = model.s16_gap_head(standardized)
    head_input = torch.cat([embedding, gap_embedding], dim=1)
    score = model.binary_head(head_input)
    if record is not None:
        weight = model.binary_head.weight[:, : embedding.shape[1]]
        record("picture_contribution", nn.functional.linear(embedding, weight))
        record("raw_score", score)
        require(weight.square().sum().item() > 0, "Binary head has no picture coefficient")
        planted_input = head_input.clone()
        planted_input[:, : embedding.shape[1]] += weight / weight.square().sum()
        planted_score = model.binary_head(planted_input)
        return score.view(-1), (planted_score - score).view(-1)
    return score.view(-1)
