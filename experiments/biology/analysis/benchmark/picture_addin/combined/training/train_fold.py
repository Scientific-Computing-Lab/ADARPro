"""Run one frozen Combined development fit using the verified picture loader."""

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from verify_loader import attach_picture_inputs

sys.path.insert(0, str(HERE.parents[1]))
from check_reuse import PICTURE, ROOT, check_development, sha256


def check_roles(canonical, raw, roles, inputs):
    training = roles["training_folds"]
    fit = raw.loc[raw.development_fold.isin(training)]
    frames = {
        "canonical_fit": canonical.loc[canonical.development_fold.isin(training)],
        "raw_fit": fit,
        "binary_fit": fit.loc[fit.binary_label.isin([0, 1])],
        "selection": canonical.loc[canonical.development_fold.eq(roles["inner_fold"])],
        "assessment": canonical.loc[canonical.development_fold.eq(roles["outer_fold"])],
    }
    columns = ["example_id", "pair_id", "site_id", "development_fold"]
    for role, rows in frames.items():
        entry = roles[role]
        path = inputs / entry["path"]
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"Frozen {role} split changed")
        expected = pd.read_csv(path)
        pd.testing.assert_frame_equal(rows[columns].reset_index(drop=True), expected, check_dtype=False)
    return frames["assessment"]


def copy_atomic(source, directory):
    temp = directory / f".{source.name}.tmp"
    shutil.copyfile(source, temp)
    os.replace(temp, directory / source.name)


def train(args):
    manifest = json.loads((args.inputs / "manifest.json").read_text())
    task = json.loads(args.task.read_text())
    if (not manifest["development_only"] or task not in manifest["jobs"]
            or task["context"] != "Combined" or task["epochs"] != 400):
        raise ValueError("Expected a frozen 400-epoch Combined development fit")
    context, arm = task["context"], task["arm"]
    fold, slot = task["outer_fold"], task["seed_slot"]
    roles = manifest["folds"][fold]
    if roles["inner_fold"] != task["inner_fold"]:
        raise ValueError("Inner fold differs from the task manifest")

    tree = PICTURE / "c_code"
    sys.path[:0] = [str(tree / "src"), str(PICTURE / "scripts")]
    from s11_driver import _tree_digest, extend_picture_inputs

    registry = PICTURE / "c_registry"
    for name in ["s11_pet_arms.json", "s11_pet_lock.json", "frozen_ccode.json"]:
        path = registry / name
        if sha256(path) != manifest["inputs_sha256"][str(path.relative_to(ROOT))]:
            raise ValueError(f"Frozen registry input changed: {name}")
    frozen = json.loads((registry / "frozen_ccode.json").read_text())
    if _tree_digest(tree) != (frozen["src_code_digest"], frozen["src_code_nfiles"]):
        raise ValueError("Frozen trainer source changed")
    loader_path = HERE.parent / "verify_loader.py"
    if sha256(loader_path) != manifest["code_sha256"][loader_path.name]:
        raise ValueError("Verified input loader changed")
    reference = PICTURE / f"c_tree/runs/seed{slot}/{arm}/Artery/outer_0/config.json"
    if sha256(reference) != manifest["seed_reference_sha256"][str(reference.relative_to(ROOT))]:
        raise ValueError("Archived seed reference changed")
    archived_seed = json.loads(reference.read_text())["seed"]
    if task["seed"] != archived_seed or task["fold_seed"] != archived_seed + 4000 + fold:
        raise ValueError("Task seed differs from the archived picture seed")

    from adarpro.models import arch_spec as arch
    from adarpro.models import graph_builder, multitask_oof as mto

    if not Path(mto.__file__).resolve().is_relative_to(tree):
        raise ValueError("Loaded a different trainer")
    extend_picture_inputs(arch, (task["picture_bank"],))
    spec = arch.ArchSpec.from_dict(json.loads((registry / "s11_pet_arms.json").read_text())[arm])
    lock = json.loads((registry / "s11_pet_lock.json").read_text())
    arch.check_arm(arm, spec)
    if (spec.sha256() != lock[arm] or spec.epoch_cap != task["epochs"]
            or spec.picture_input != task["picture_bank"] or spec.gap_route != "head"):
        raise ValueError("Task differs from the verified picture arm")
    device = torch.device("cuda")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected a single visible GPU")
    card = torch.cuda.get_device_name(0)
    if "1080 Ti" not in card:
        raise RuntimeError(f"Expected the pilot GPU type, got {card}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(8)
    torch.set_num_interop_threads(4)

    canonical = pd.read_parquet(args.inputs / "canonical_cropped.parquet")
    raw = pd.read_parquet(args.inputs / "raw_cropped.parquet")
    for rows, size in [(canonical, manifest["canonical_rows"]), (raw, manifest["raw_rows"])]:
        check_development(rows)
        if len(rows) != size or set(rows.context) != {context}:
            raise ValueError("Staged development rows changed")
    assessment = check_roles(canonical, raw, roles, args.inputs)
    if canonical[["baseline_oof_probability", "baseline_oof_prediction"]].isna().any().any():
        raise ValueError("Canonical baseline predictions are incomplete")
    baseline = mto.upstream_modules(PICTURE / "c_tree")
    baseline_path = Path(baseline.__file__).resolve()
    if sha256(baseline_path) != manifest["inputs_sha256"][str(baseline_path.relative_to(ROOT))]:
        raise ValueError("Frozen cropped graph builder changed")
    os.environ["C_PICTURE_DIR"] = str(args.inputs)
    bank, site_map = graph_builder.picture_bank(spec.picture_input)
    print(f"Building {len(canonical)} canonical and {len(raw)} raw graphs for {task}", flush=True)
    canonical_graphs = attach_picture_inputs(canonical, bank, site_map, baseline, mto)
    raw_graphs = attach_picture_inputs(raw, bank, site_map, baseline, mto, raw=True)

    create_model = mto.create_model
    sample_indices = mto.sample_epoch_indices
    atomic_save = mto.atomic_save
    run_audit = {"initial_parameters_sha256": None, "epoch_draws_sha256": []}

    def audited_create(*model_args, **model_kwargs):
        model, optimizer = create_model(*model_args, **model_kwargs)
        digest = hashlib.sha256()
        for parameter in model.parameters():
            digest.update(parameter.detach().cpu().numpy().tobytes())
        run_audit["initial_parameters_sha256"] = digest.hexdigest()
        return model, optimizer

    def audited_sample(*sample_args, **sample_kwargs):
        indices = sample_indices(*sample_args, **sample_kwargs)
        run_audit["epoch_draws_sha256"].append(hashlib.sha256(indices.tobytes()).hexdigest())
        return indices

    def save_checkpoint(payload, path):
        atomic_save(payload, path)
        if path.name == "last.pth":
            for name in ["config.json", "history.csv", "best.pth", "last.pth"]:
                copy_atomic(path.parent / name, args.recovery)

    merged_lock = {**arch.load_arms_lock(), arm: lock[arm]}
    with (
        mock.patch.dict(arch.S16_ARMS, {arm: spec}),
        mock.patch.object(arch, "load_arms_lock", return_value=merged_lock),
        mock.patch.object(mto, "create_model", audited_create),
        mock.patch.object(mto, "sample_epoch_indices", audited_sample),
        mock.patch.object(mto, "atomic_save", save_checkpoint),
    ):
        outer = mto.run_fold(canonical, canonical_graphs, raw, raw_graphs, None, context, arm, fold,
                             task["epochs"], task["batch_size"], 25, task["seed"], device,
                             args.output, spec=spec)
    keys = ["example_id", "pair_id", "pair_local_key", "label", "development_fold"]
    pd.testing.assert_frame_equal(outer[keys].reset_index(drop=True), assessment[keys].reset_index(drop=True),
                                  check_dtype=False)
    if not np.isfinite(outer["probability"]).all() or len(run_audit["epoch_draws_sha256"]) != task["epochs"]:
        raise ValueError("Outer predictions or fit history are incomplete")
    path = args.output / arm / context / f"outer_{fold}"
    history = pd.read_csv(path / "history.csv")
    if history.epoch.tolist() != list(range(1, task["epochs"] + 1)):
        raise ValueError("Expected one history row for every epoch")
    files = ["config.json", "history.csv", "best.pth", "last.pth", "outer_predictions.parquet"]
    receipt = {"task": task, "assessment_rows": len(outer), "device": card,
               "torch": torch.__version__, "precision": "float32",
               **run_audit, "files_sha256": {name: sha256(path / name) for name in files}}
    (path / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (args.output / "result_path.txt").write_text(str(path.relative_to(args.output)) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("task", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("recovery", type=Path)
    train(parser.parse_args())
