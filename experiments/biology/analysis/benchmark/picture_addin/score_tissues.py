"""Replay the archived picture readers on matched PNAS development rows."""

import argparse
import json
import runpy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import torch

from check_reuse import HERE, ROOT, PNAS, PICTURE, ARMS, CONTEXTS, FOLDS, SLOTS, sha256


TISSUES = CONTEXTS[:-1]
IDENTITY = ["example_id", "context", "pair_id", "pair_local_key", "development_fold", "label"]
REPLAY_TOLERANCE = 1e-5
DIAGNOSTIC = HERE / "checkpoint_reader.py"
OUTPUT = HERE / "tissues" / "picture_scores"


def load_inputs(tissue, arm, diagnostic):
    master = pd.read_parquet(
        PNAS / "data/derived/site_master.parquet",
        columns=IDENTITY + ["source_split", "start2", "end1"],
        filters=[("context", "=", tissue)],
    )
    if not set(master.source_split).issubset({"train", "valid"}) or not master.example_id.is_unique:
        raise ValueError(f"Invalid development rows for {tissue}")
    sites, gap_rows = diagnostic["load_development_identity"]()
    positions = sites.loc[master.pair_local_key].reset_index(drop=True)
    if not (positions.pair_id.eq(master.pair_id).all()
            and positions.development_fold.eq(master.development_fold).all()):
        raise ValueError(f"Picture site and fold join changed for {tissue}")
    gaps = gap_rows.loc[master.example_id].reset_index(drop=True)
    for col in ["context", "pair_id", "pair_local_key", "development_fold"]:
        if not gaps[col].eq(master[col]).all():
            raise ValueError(f"Archived gap join changed in {col} for {tissue}")
    gap = gaps.gap_log1p.to_numpy(dtype=np.float32)
    expected = np.log1p((master.start2 - master.end1).to_numpy()).astype(np.float32)
    if not np.allclose(gap, expected, rtol=0, atol=2e-6):
        raise ValueError(f"Picture gap differs from the PNAS gap for {tissue}")
    bank = np.load(PICTURE / "data" / f"pictures_{ARMS[arm]}.npy", mmap_mode="r", allow_pickle=False)
    packed = bank[positions.site_index.to_numpy()]
    return master, packed, gap


def model_for_fold(tissue, arm, fold, slot, master, diagnostic, mto, arch):
    directory = PICTURE / f"c_tree/runs/seed{slot}/{arm}/{tissue}/outer_{fold}"
    config = json.loads((directory / "config.json").read_text())
    expected = {"context": tissue, "mode": arm, "outer_fold": fold, "inner_fold": (fold + 1) % 5,
                "seed": 20260821 + 10000 * slot, "canonical_test_access": False}
    if any(config[name] != value for name, value in expected.items()) or config["arch_spec"]["picture_input"] != ARMS[arm]:
        raise ValueError(f"Wrong checkpoint configuration: {directory}")
    outer = pd.read_parquet(directory / "outer_predictions.parquet", columns=IDENTITY + [
        "probability", "threshold", "prediction", "best_epoch"
    ]).set_index("example_id", verify_integrity=True)
    assessment = master.loc[master.development_fold.eq(fold)].reset_index(drop=True)
    if len(outer) != len(assessment):
        raise ValueError(f"Archive assessment row count changed: {directory}")
    outer = outer.loc[assessment.example_id].reset_index()
    pd.testing.assert_frame_equal(outer[IDENTITY], assessment[IDENTITY], check_dtype=False)
    model, digest = diagnostic["load_model"](directory, config, outer, mto, arch)
    return model, digest, outer


def score_positions(model, packed, gap, positions, diagnostic, mto, batch_size):
    output = []
    for begin in range(0, len(positions), batch_size):
        indices = positions[begin:begin + batch_size]
        logits = diagnostic["recorded_scores"](model, packed[indices], torch.from_numpy(gap[indices, None]), mto)
        output.append(torch.sigmoid(logits).cpu().numpy())
    scores = np.concatenate(output)
    if not np.isfinite(scores).all() or not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("Invalid picture probabilities")
    return scores


def check_replay(prob, reference):
    error = np.max(np.abs(prob - reference.probability.to_numpy()))
    if error > REPLAY_TOLERANCE:
        raise ValueError(f"Archived checkpoint replay error {error:.8g} exceeds {REPLAY_TOLERANCE}")
    disagree = (prob >= reference.threshold.to_numpy()) != reference.prediction.to_numpy().astype(bool)
    near_threshold = (np.abs(prob - reference.threshold.to_numpy()) <= REPLAY_TOLERANCE) & (
        np.abs(reference.probability.to_numpy() - reference.threshold.to_numpy()) <= REPLAY_TOLERANCE
    )
    if np.any(disagree & ~near_threshold):
        raise ValueError("Archived threshold decisions differ away from numerical boundaries")
    return float(error), int(disagree.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tissue", required=True, choices=TISSUES)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--fold", choices=FOLDS, type=int)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    diagnostic = runpy.run_path(str(DIAGNOSTIC))
    if args.pilot:
        diagnostic["validate_archive"]()
    sys.path.insert(0, str(PICTURE / "c_code/src"))
    from adarpro.models import arch_spec as arch
    from adarpro.models import multitask_oof as mto

    if not Path(mto.__file__).resolve().is_relative_to(PICTURE / "c_code"):
        raise RuntimeError("Wrong archived reader source")
    arch.PICTURE_INPUTS += tuple(key for key in ARMS.values() if key not in arch.PICTURE_INPUTS)
    master, pictures, gap = load_inputs(args.tissue, args.arm, diagnostic)
    print(f"{args.tissue} {args.arm} rows={len(master)} torch={torch.__version__} CPU threads={args.threads}")
    folder = OUTPUT / args.tissue / args.arm
    folder.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        folds = [0] if args.pilot else ([args.fold] if args.fold is not None else FOLDS)
        for fold in folds:
            slots = [1] if args.pilot else list(SLOTS)
            scores = master[IDENTITY].copy()
            receipts = []
            for slot in slots:
                model, digest, archive = model_for_fold(args.tissue, args.arm, fold, slot, master, diagnostic, mto, arch)
                model.to(memory_format=torch.channels_last)
                held = np.flatnonzero(master.development_fold.eq(fold).to_numpy())
                positions = held[:512] if args.pilot else np.arange(len(master))
                started = time.monotonic()
                prob = score_positions(model, pictures, gap, positions, diagnostic, mto, args.batch_size)
                seconds = time.monotonic() - started
                replay = prob if args.pilot else prob[held]
                error, disagreements = check_replay(replay, archive.iloc[:len(replay)])
                receipt = {"fold": fold, "slot": slot, "checkpoint_sha256": digest,
                           "score_rows": len(positions), "replay_rows": len(replay),
                           "max_probability_error": error, "near_threshold_call_disagreements": disagreements,
                           "seconds": seconds, "torch": torch.__version__, "threads": args.threads}
                receipts.append(receipt)
                print(json.dumps(receipt), flush=True)
                if not args.pilot:
                    scores[f"slot_{slot}"] = prob
            label = "pilot" if args.pilot else f"fold_{fold}"
            if not args.pilot:
                tmp = folder / f"{label}.tmp.parquet"
                scores.to_parquet(tmp, index=False)
                tmp.replace(folder / f"{label}.parquet")
            (folder / f"{label}_receipt.json").write_text(json.dumps(receipts, indent=2) + "\n")


if __name__ == "__main__":
    main()
