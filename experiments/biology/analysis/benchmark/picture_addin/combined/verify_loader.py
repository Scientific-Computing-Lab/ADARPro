"""Verify the Combined inputs through the frozen graph builders and picture reader."""

import argparse
import json
import os
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from check_reuse import ARMS, PICTURE, PNAS, ROOT, SHORT, check_development, sha256
from score_tissues import DIAGNOSTIC, IDENTITY, check_replay, model_for_fold


def attach_picture_inputs(rows, bank, site_map, baseline, mto, *, raw=False):
    """Build the frozen cropped graph and attach the two tensors used by the Cpet arms."""
    positions = np.asarray([site_map[key] for key in rows.pair_local_key], dtype=np.int64)
    if "site_index" in rows and not np.array_equal(rows.site_index.to_numpy(), positions):
        raise ValueError("Picture index does not match the row's declared site")
    gaps = rows.gap_log1p.to_numpy(dtype=np.float32)
    if not np.isfinite(gaps).all():
        raise ValueError("Missing or invalid log gap")
    graphs = (mto.make_training_graphs(rows, baseline, include_local=False) if raw
              else mto.build_graphs(rows, baseline))
    for graph, position, gap in zip(graphs, positions, gaps):
        graph.picture = torch.from_numpy(np.array(bank[position], dtype=np.uint8))[None]
        graph.gap_context = torch.tensor([[gap]], dtype=torch.float32)
    return graphs


def check_gap_reference(canonical, raw, diagnostic):
    _, reference = diagnostic["load_development_identity"]()
    # The individual-tissue archive can cross-check the same genomic gap by pair.
    # Preparation already verified both arm coordinates against PNAS for every row.
    pair_reference = reference.drop_duplicates("pair_id").set_index("pair_id").gap_log1p
    checks = {}
    for name, frame in [("canonical", canonical), ("raw", raw)]:
        shared = frame.loc[frame.pair_id.isin(pair_reference.index)]
        exact = np.log1p((frame.start2 - frame.end1).to_numpy()).astype(np.float32)
        if not np.array_equal(exact, frame.gap_log1p.to_numpy()):
            raise ValueError(f"Combined {name} gap values differ from the PNAS geometry")
        error = float(np.max(np.abs(
            pair_reference.loc[shared.pair_id].to_numpy() - shared.gap_log1p.to_numpy())))
        if error > 2e-6:
            raise ValueError(f"Combined {name} gap values differ from the archived pairs")
        checks[name] = {"rows_verified_from_coordinates": len(frame),
                        "rows_with_archive_reference": len(shared), "max_archive_abs_error": error}
    return checks


def verify_combined(canonical, raw, bank, sites, baseline, mto, archive_count):
    packed_count = len(bank)
    for frame in (canonical, raw):
        positions = np.asarray([sites[key] for key in frame.pair_local_key], dtype=np.int64)
        if not np.array_equal(frame.site_index.to_numpy(), positions) or positions.max() >= packed_count:
            raise ValueError("A Combined row cannot load its declared picture")
    for frame, is_raw in [(canonical, False), (raw, True)]:
        sample = frame.groupby(["development_fold", frame.site_index.ge(archive_count)]).head(8)
        graphs = attach_picture_inputs(sample, bank, sites, baseline, mto, raw=is_raw)
        batch = next(iter(mto.DataLoader(graphs, batch_size=len(graphs), shuffle=False)))
        if (tuple(batch.picture.shape) != (len(sample), 7, 160, 20)
                or batch.picture.dtype != torch.uint8
                or not np.array_equal(batch.gap_context.numpy().ravel(), sample.gap_log1p.to_numpy())):
            raise ValueError("Combined batch changed picture or gap tensor layout")
        if is_raw:
            expected = sample.binary_label.isin([0, 1]).to_numpy()
            if (not np.array_equal(batch.binary_mask.numpy(), expected)
                    or not np.array_equal(batch.binary_label.numpy()[expected],
                                          sample.binary_label.to_numpy()[expected])):
                raise ValueError("Combined raw batch changed the archived binary sampling labels")
        elif not np.array_equal(batch.y.numpy().ravel(), sample.label.to_numpy()):
            raise ValueError("Combined canonical batch changed labels")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    args = parser.parse_args()
    folder = args.inputs.resolve()
    os.environ["C_PICTURE_DIR"] = str(folder)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(PICTURE / "c_code/src"))
    from adarpro.models import arch_spec as arch
    from adarpro.models import graph_builder, multitask_oof as mto

    if not Path(mto.__file__).resolve().is_relative_to(PICTURE / "c_code"):
        raise ValueError("Loaded a different picture trainer")
    arch.PICTURE_INPUTS += tuple(name for name in ARMS.values() if name not in arch.PICTURE_INPUTS)
    specs = json.loads((PICTURE / "c_registry/s11_pet_arms.json").read_text())
    identities = {arch.ArchSpec.from_dict(specs[arm]).picture_input: {
        k: v for k, v in specs[arm].items() if k != "picture_input"} for arm in ARMS}
    real, scrambled = ARMS.values()
    if identities[real] != identities[scrambled] or identities[real]["gap_route"] != "head":
        raise ValueError("The two frozen arm specs differ beyond their image input")

    diagnostic = runpy.run_path(str(DIAGNOSTIC))
    baseline = mto.upstream_modules(PICTURE / "c_tree")
    baseline_path = Path(baseline.__file__).resolve()
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["inputs_sha256"][str(baseline_path.relative_to(ROOT))] = sha256(baseline_path)
    manifest["code_sha256"] = {name: sha256(HERE / name) for name in
                               ("prepare_inputs.py", "verify_loader.py")}
    canonical = pd.read_parquet(folder / "canonical_cropped.parquet")
    raw = pd.read_parquet(folder / "raw_cropped.parquet")
    for frame in (canonical, raw):
        check_development(frame)
    gap_check = check_gap_reference(canonical, raw, diagnostic)
    print("Combined gap comparison", gap_check, flush=True)

    artery = pd.read_parquet(PNAS / "data/derived/site_master.parquet", columns=IDENTITY,
                            filters=[("context", "=", "Artery")])
    crop = pd.read_parquet(
        SHORT / "s3_out/site_master_cropped_foldfix.parquet",
        columns=IDENTITY + ["sequence", "structure", "local_position", "start2", "end1", "source_split"],
        filters=[("context", "=", "Artery"), ("development_fold", "=", 0)],
    )
    check_development(crop)
    crop = crop.set_index("example_id", verify_integrity=True)
    checks = {}
    for arm, bank_name in ARMS.items():
        bank, site_map = graph_builder.picture_bank(bank_name)
        verify_combined(canonical, raw, bank, site_map, baseline, mto, manifest["preserved_pictures"])
        model, digest, reference = model_for_fold("Artery", arm, 0, 1, artery, diagnostic, mto, arch)
        model.to(memory_format=torch.channels_last)
        reference = reference.iloc[:512]
        probe = crop.loc[reference.example_id].reset_index()
        pd.testing.assert_frame_equal(probe[IDENTITY], reference[IDENTITY], check_dtype=False)
        probe["gap_log1p"] = np.log1p((probe.start2 - probe.end1).to_numpy()).astype(np.float32)
        graphs = attach_picture_inputs(probe, bank, site_map, baseline, mto)
        with torch.inference_mode():
            prob, labels = mto.predict_binary(
                model, mto.DataLoader(graphs, batch_size=128, shuffle=False), torch.device("cpu"))
        if not np.array_equal(labels, probe.label):
            raise ValueError("Checkpoint replay labels changed")
        error, changed = check_replay(prob, reference)
        checks[arm] = {"checkpoint_sha256": digest, "tissue": "Artery", "outer_fold": 0,
                       "seed_slot": 1, "rows": len(prob), "max_probability_error": error,
                       "changed_calls": changed}
        print(arm, checks[arm], flush=True)
    manifest["loader_verification"] = {"gap": gap_check, "checkpoint_replays": checks,
                                      "torch_version": torch.__version__}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
