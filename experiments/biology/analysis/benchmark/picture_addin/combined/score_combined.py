"""Replay the Combined picture checkpoints and reuse the matched tissue comparison."""

import argparse
import json
from pathlib import Path
import runpy
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np
import pandas as pd
import torch

from check_reuse import ARMS, FOLDS, PICTURE, SLOTS, check_development, sha256
from score_tissues import DIAGNOSTIC, IDENTITY, check_replay, score_positions


INPUTS = HERE / "inputs"
RUN = HERE / "comparison"
TRAINING = HERE / "training"


def read_canonical():
    canonical = pd.read_parquet(INPUTS / "canonical_cropped.parquet")
    check_development(canonical)
    if not canonical.example_id.is_unique:
        raise ValueError("Combined roster contains duplicate examples")
    return canonical


def score(arm, fold, slot):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    diagnostic = runpy.run_path(str(DIAGNOSTIC))
    sys.path.insert(0, str(PICTURE / "c_code/src"))
    from adarpro.models import arch_spec as arch
    from adarpro.models import multitask_oof as mto

    if not Path(mto.__file__).resolve().is_relative_to(PICTURE / "c_code"):
        raise ValueError("Expected archived picture model code")
    arch.PICTURE_INPUTS += tuple(name for name in ARMS.values() if name not in arch.PICTURE_INPUTS)
    manifest = json.loads((INPUTS / "manifest.json").read_text())
    launch = json.loads((TRAINING / "launch.json").read_text())
    if sha256(INPUTS / "manifest.json") != launch["manifest_sha256"] or not manifest["development_only"]:
        raise ValueError("Expected frozen development inputs")
    canonical = read_canonical()
    if len(canonical) != manifest["canonical_rows"]:
        raise ValueError("Combined roster changed")
    bank = np.load(INPUTS / f"pictures_{ARMS[arm]}.npy", mmap_mode="r", allow_pickle=False)
    packed = bank[canonical.site_index.to_numpy()]
    gaps = canonical.gap_log1p.to_numpy(dtype=np.float32)
    held = np.flatnonzero(canonical.development_fold.eq(fold))
    results = canonical[IDENTITY].copy()
    index, task = next((i, t) for i, t in enumerate(launch["array_tasks"])
                       if (t["arm"], t["outer_fold"], t["seed_slot"]) == (arm, fold, slot))
    run = TRAINING / f"jobs/41722972_{index}/result"
    receipt = json.loads((run / "receipt.json").read_text())
    config = json.loads((run / "config.json").read_text())
    if receipt["task"] != task or config["canonical_test_access"] is not False:
        raise ValueError(f"Unexpected training receipt or config for task {index}")
    for name in ("config.json", "best.pth", "outer_predictions.parquet"):
        if sha256(run / name) != receipt["files_sha256"][name]:
            raise ValueError(f"Saved output changed for task {index}: {name}")
    reference = pd.read_parquet(run / "outer_predictions.parquet")
    pd.testing.assert_frame_equal(reference[IDENTITY].reset_index(drop=True),
                                  results.iloc[held][IDENTITY].reset_index(drop=True), check_dtype=False)
    model, digest = diagnostic["load_model"](run, config, reference, mto, arch)
    model.to(memory_format=torch.channels_last)
    start = time.monotonic()
    with torch.inference_mode():
        probabilities = score_positions(model, packed, gaps, np.arange(len(results)), diagnostic, mto, 128)
    error, disagreements = check_replay(probabilities[held], reference)
    results[f"slot_{slot}"] = probabilities
    checked = {"fold": fold, "slot": slot, "checkpoint_sha256": digest,
               "score_rows": len(results), "replay_rows": len(held), "max_probability_error": error,
               "near_threshold_call_disagreements": disagreements, "seconds": time.monotonic() - start}
    folder = RUN / "checkpoint_scores" / arm / f"fold_{fold}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"slot_{slot}.parquet"
    temp = path.with_suffix(".tmp.parquet")
    results.to_parquet(temp, index=False)
    temp.replace(path)
    checked["score_sha256"] = sha256(path)
    path.with_suffix(".json").write_text(json.dumps(checked, indent=2) + "\n")
    print(json.dumps(checked), flush=True)


def merge_checkpoint_scores():
    canonical = read_canonical()[IDENTITY]
    for arm in ARMS:
        output = RUN / "picture_scores" / "Combined" / arm
        output.mkdir(parents=True, exist_ok=True)
        for fold in FOLDS:
            table = canonical.copy()
            receipts = []
            for slot in SLOTS:
                path = RUN / "checkpoint_scores" / arm / f"fold_{fold}/slot_{slot}.parquet"
                receipt = json.loads(path.with_suffix(".json").read_text())
                if sha256(path) != receipt["score_sha256"]:
                    raise ValueError(f"Checkpoint score table changed: {path}")
                scores = pd.read_parquet(path)
                pd.testing.assert_frame_equal(scores[IDENTITY], canonical, check_dtype=False)
                table[f"slot_{slot}"] = scores[f"slot_{slot}"]
                receipts.append(receipt)
            table.to_parquet(output / f"fold_{fold}.parquet", index=False)
            (output / f"fold_{fold}_receipt.json").write_text(json.dumps(receipts, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--fold", choices=FOLDS, type=int)
    parser.add_argument("--slot", choices=SLOTS, type=int)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    if args.fit or args.reference_only:
        import fit_tissues

        fit_tissues.OUTPUT = RUN
        if args.fit:
            merge_checkpoint_scores()
        fit_tissues.fit_context("Combined", reference_only=args.reference_only)
    elif args.arm is not None and args.fold is not None and args.slot is not None:
        score(args.arm, args.fold, args.slot)
    else:
        parser.error("Specify --fit, --reference-only, or an arm, fold and seed slot")


if __name__ == "__main__":
    main()
