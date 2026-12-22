"""Test predicted arm AEI in the frozen Stage J site stacker on local CPU."""

from __future__ import annotations

import argparse
import json
import resource
import sys
from io import BytesIO
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
J_SCRIPT_SHA256 = "043e9b4b9851e5fa19915cf469b3cd9e3ea76750d8e30aa8cc527359a8203b67"
J_RECEIPT_SHA256 = "a31148cebc91d30887b94be5978f25360e692eadb5979ca899faa9655d53d509"
G1_PINS = {
    "g1_arms.csv": "6d919554ec6edb76f3b1fec22204d2f74efee3582d8cae04174cfdafb029ffb2",
    "g1_support_pairs.csv": "072e4f6bb041c164807cc8b5e170d7a2f3ba9c41e155cf079105cd77d2fc2bf9",
}
ARM_KEYS = ["pair_id", "context", "arm"]
AEI_COLS = [*ARM_KEYS, "development_fold", "linkage_group_id", "element_key", "prediction_aei_percent"]
FEATURES = ("predicted_aei_target_arm_percent", "predicted_aei_partner_arm_percent")
SHUFFLE_SEEDS = (202612171221, 202612171222, 202612171223, 202612171224)
REGIME = "separated"


def stage_j():
    path = HERE / "check_j.py"
    import hashlib
    require(hashlib.sha256(path.read_bytes()).hexdigest() == J_SCRIPT_SHA256, "Reviewed Stage J changed.")
    import check_j

    require(Path(check_j.__file__).resolve() == path, "Unexpected Stage J module.")
    return check_j


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_pinned(j, name, expected):
    data = (HERE / name).read_bytes()
    require(j.sha(data) == expected, f"Unexpected digest for {name}.")
    return data


def load_predictions(j, receipt_sha256, report):
    require(len(receipt_sha256) == 64 and all(c in "0123456789abcdef" for c in receipt_sha256),
            "Pass the reviewed SHA-256 of the completed L2 receipt.")
    l2 = json.loads(read_pinned(j, "l2_stdout.json", receipt_sha256))
    require(l2["status"] == "completed", "The L2 prediction run did not complete.")
    l2_sha256 = l2["script_sha256"]
    read_pinned(j, "check_l2.py", l2_sha256)
    folds = l2["folds"]
    require(set(folds) == set(map(str, j.FOLDS)), "L2 fold records differ from the original folds.")
    for k in j.FOLDS:
        record = folds[str(k)]
        require(record["evaluation_fold"] == k
                and set(record["training_folds"]) == set(j.FOLDS) - {k}
                and record["linked_group_overlap"] == record["repeat_element_overlap"] == 0 and record["train_rows"] > 0
                and record["predicted_rows"] > 0,
                f"L2 training or evaluation provenance differs in fold {k}.")
    score_record = l2["score_record"]
    require(score_record["file"] == "l2_arm_predictions.parquet" and set(AEI_COLS) <= set(score_record["columns"]),
            "Unexpected L2 prediction file or schema.")
    data = read_pinned(j, score_record["file"], score_record["sha256"])
    table = pq.read_table(BytesIO(data), columns=AEI_COLS, use_threads=False)
    require(table.column_names == AEI_COLS and table.num_rows == score_record["rows"],
            "L2 projection differs from its execution receipt.")
    predictions = table.to_pandas(use_threads=False)
    require(predictions.notna().all().all(), "An arm context is missing an AEI prediction or identity.")
    require(predictions["prediction_aei_percent"].between(0, 100, inclusive="both").all(),
            "The L2 prediction is outside the stated percent scale.")
    require({str(int(k)): int(v) for k, v in predictions.groupby("development_fold").size().items()}
            == {k: record["predicted_rows"] for k, record in folds.items()},
            "Saved AEI prediction membership differs from L2 fold records.")
    report["l2_provenance"] = {
        "receipt_sha256": receipt_sha256,
        "script_sha256": l2_sha256,
        "prediction_record": score_record,
        "projection": AEI_COLS,
        "folds": folds,
    }
    return predictions


def benchmark_keys(inputs):
    pairs = inputs.frame[["pair_id", "tissue", "fold"]].assign(half=inputs.side, linked_unit=inputs.unit)
    pairs = pairs.drop_duplicates().sort_values(["fold", "half", "tissue", "pair_id"]).reset_index(drop=True)
    require(not pairs.duplicated(["pair_id", "tissue"]).any(), "A pair in one tissue occurs on multiple benchmark splits.")
    require(pairs.groupby("linked_unit")[["fold", "half"]].nunique().le(1).all().all(),
            "A linked unit has an evaluation fold or half conflict.")
    return pairs


def site_arm_roles(frame, arms):
    sites = frame[["pair_id", "fold", "site_id"]]
    tokens = sites["site_id"].str.rsplit(":", n=2, expand=True)
    require(tokens.shape[1] == 3 and tokens.notna().all().all() and tokens[1].str.fullmatch(r"[1-9][0-9]*").all()
            and tokens[2].isin(("+", "-")).all(), "Unexpected stage J genomic site identifier.")
    site_pos = tokens[1].astype("int64").to_numpy() - 1
    inside = {}
    for arm in (1, 2):
        value = arms.xs(arm, level="arm").loc[sites["pair_id"]]
        require(np.array_equal(tokens[0], value["chromosome"])
                and np.array_equal(tokens[2], value["pair_strand"])
                and np.array_equal(sites["fold"], value["development_fold"]),
                "The site and its candidate arm disagree on chromosome, strand or fold.")
        inside[arm] = (value["arm_start"].to_numpy() <= site_pos) & (site_pos < value["arm_end"].to_numpy())
    require(np.all(inside[1] ^ inside[2]), "A site is outside both original arms or lies in both.")
    return np.where(inside[1], 1, 2)


def verify_arm_join(j, inputs, predictions, report):
    arm_fields = ["pair_id", "arm", "development_fold", "chromosome", "pair_strand", "arm_start", "arm_end",
                  "own_repeat_status", "own_repeat_start", "own_repeat_end"]
    arms = pd.read_csv(BytesIO(read_pinned(j, "g1_arms.csv", G1_PINS["g1_arms.csv"])),
                       usecols=arm_fields).set_index(["pair_id", "arm"], verify_integrity=True)
    support_fields = ["pair_id", "development_fold", "linkage_group_id", "linked_across_folds"]
    support = pd.read_csv(BytesIO(read_pinned(j, "g1_support_pairs.csv", G1_PINS["g1_support_pairs.csv"])),
                          usecols=support_fields).set_index("pair_id", verify_integrity=True)
    pairs = benchmark_keys(inputs)
    expected = pairs.rename(columns={"tissue": "context", "fold": "development_fold"})
    expected = expected.loc[expected.index.repeat(2)].assign(arm=np.tile([1, 2], len(expected)))
    expected = expected.reset_index(drop=True)
    attributes = arms.loc[pd.MultiIndex.from_frame(expected[["pair_id", "arm"]])]
    linkage = support.loc[expected["pair_id"]]
    require(np.array_equal(expected["development_fold"], attributes["development_fold"])
            and np.array_equal(expected["development_fold"], linkage["development_fold"])
            and (linkage["linked_across_folds"].to_numpy() == 0).all()
            and attributes["own_repeat_status"].eq("unique").all(),
            "An AEI target lacks an unambiguous retained arm or disagrees with the Stage J fold.")
    require((attributes["arm_start"].to_numpy() == attributes["own_repeat_start"].to_numpy()).all()
            and (attributes["arm_end"].to_numpy() == attributes["own_repeat_end"].to_numpy()).all(),
            "Original and annotated arm endpoints differ.")
    expected["element_key"] = (attributes["chromosome"].astype(str) + ":" + attributes["arm_start"].astype(str)
                               + "-" + attributes["arm_end"].astype(str)).to_numpy()
    expected["linkage_group_id"] = linkage["linkage_group_id"].astype(str).to_numpy()
    actual = predictions.set_index(ARM_KEYS, verify_integrity=True)
    index = pd.MultiIndex.from_frame(expected[ARM_KEYS])
    require(index.is_unique and len(actual) == len(index) and set(actual.index) == set(index),
            "L2 arm, pair and tissue membership differs from Stage J.")
    actual = actual.loc[index].reset_index(drop=True)
    for col in ("development_fold", "linkage_group_id", "element_key"):
        require(np.array_equal(actual[col].astype(str), expected[col].astype(str)),
                f"L2 prediction disagrees with G1 {col}.")
    require(expected.groupby("element_key")["development_fold"].nunique().le(1).all(),
            "A predicted element recurs in multiple retained evaluation folds.")

    target_arm = site_arm_roles(inputs.frame, arms)
    row_keys = pd.MultiIndex.from_frame(inputs.frame[["pair_id", "tissue"]])
    unique_pair_keys = pd.MultiIndex.from_frame(pairs[["pair_id", "tissue"]])
    pair_rows = unique_pair_keys.get_indexer(row_keys)
    require(np.all(pair_rows >= 0), "Missing pair and tissue identity for an evaluation site.")
    ordered_aei = actual["prediction_aei_percent"].to_numpy(dtype=float).reshape(-1, 2)
    require(np.isfinite(ordered_aei).all(), "A benchmark arm prediction is not finite.")
    report["join"] = {
        "site_rows": len(row_keys),
        "pair_tissues": len(pairs),
        "predicted_arm_tissues": len(actual),
        "sites_on_arm_1": int((target_arm == 1).sum()),
        "sites_on_arm_2": int((target_arm == 2).sum()),
        "fallback_rows": 0,
        "linked_and_exact_element_groups_do_not_cross_original_folds": True,
        "arm_coordinates": "G1 original endpoints equal annotated RepeatMasker endpoints; 0-based half-open.",
        "arm_role": "Site_id position converted to zero-based; the target belongs to one original arm.",
        "pair_order_sha256": j.sha(pairs.to_csv(index=False, lineterminator="\n").encode()),
        "arm_aei_sha256": j.score_hash(ordered_aei),
    }
    return pairs, pair_rows, target_arm, ordered_aei


def row_values(arm_aei, pair_rows, target_arm):
    target = target_arm - 1
    return dict(zip(FEATURES, (arm_aei[pair_rows, target], arm_aei[pair_rows, 1 - target])))


def shuffle_pairs(j, pairs, arm_aei, seed):
    """Permute two arm values together using only fixed tissue and split identities."""
    rng = np.random.default_rng(seed)
    permutation = np.arange(len(pairs))
    cells = []
    for (tissue, fold, half), rows in pairs.groupby(["tissue", "fold", "half"], sort=True).indices.items():
        require(len(rows) > 1, "A tissue/fold/half has no other pair for the prespecified shuffle.")
        permutation[rows] = rng.permutation(rows)
        cells.append({
            "tissue": tissue, "fold": int(fold), "half": int(half), "pairs": len(rows),
            "pair_ids_changed": int(np.count_nonzero(permutation[rows] != rows)),
            "arm_vectors_changed": int(np.count_nonzero(np.any(arm_aei[permutation[rows]] != arm_aei[rows], axis=1))),
        })
    split_columns = pairs[["tissue", "fold", "half"]].to_numpy()
    require(np.array_equal(np.sort(permutation), np.arange(len(pairs)))
            and np.array_equal(split_columns, split_columns[permutation]),
            "AEI shuffle moves between tissue groups, original folds or Stage J halves.")
    shuffled = arm_aei[permutation]
    return shuffled, {
        "seed": seed, "cells": cells,
        "pair_index_permutation_sha256": j.sha(permutation.astype("<i8").tobytes()),
        "arm_aei_sha256": j.score_hash(shuffled),
    }


def replay_stage_j_baseline(j, fresh_record, archived, margin):
    old = archived["models"][REGIME]["fit"]["k34"]
    score_hash = j.score_hash(margin)
    require(score_hash == old["score_sha256"], "Refitted Stage J baseline differs from its pinned score hash.")
    require(len(fresh_record) == len(old["fit_cells"]), "Stage J baseline fold/half count changed.")
    for fresh, prior in zip(fresh_record, old["fit_cells"]):
        columns = set(prior) - {"wall_seconds", "cpu_seconds"}
        require(all(fresh[key] == prior[key] for key in columns),
                "Refitted baseline fold/half, stopping unit, tree count or score changed.")
    return {"archived_score_sha256": old["score_sha256"], "replayed_score_sha256": score_hash,
            "fit_cells_equal_excluding_timings": True}


def verify_baseline_budget(analysis, archived):
    prior = archived["models"][REGIME]["analysis"]
    require(len(analysis["cells"]) == len(prior["cells"]), "Stage J evaluation cells changed.")
    for fresh, old in zip(analysis["cells"], prior["cells"]):
        check = set(old) - {"misses", "fractional_boundary"}
        require(all(fresh[key] == old[key] for key in check)
                and fresh["misses"]["k34"] == old["misses"]["k34"]
                and fresh["fractional_boundary"]["k34"] == old["fractional_boundary"]["k34"],
                "Baseline site membership, false-alarm allowance or reference miss count changed.")
    bootstrap = analysis["bootstrap"]
    old = prior["bootstrap"]
    for key in ("units_by_stratum", "weight_sha256", "positive_rows_by_replicate", "allowance_by_replicate"):
        require(bootstrap[key] == old[key], f"Stage J bootstrap changed for {key}.")
    require(bootstrap["misses_by_arm_and_replicate"]["k34"] == old["misses_by_arm_and_replicate"]["k34"],
            "Baseline resampled misses differ from Stage J.")
    return True


def write_scores(j, inputs, target_arm, candidates, scores):
    path = HERE / "l3_scores.parquet"
    rows = j.score_rows(inputs)
    rows["target_arm"] = target_arm
    for column, values in candidates.items():
        rows[column] = values
    for name, values in scores.items():
        rows[f"{REGIME}__{name}"] = values
    out = BytesIO()
    rows.to_parquet(out, index=False, compression="zstd")
    data = out.getvalue()
    path.write_bytes(data)
    return {"file": path.name, "sha256": j.sha(data), "rows": len(rows), "columns": rows.columns.to_list()}


def dry_run(j):
    from types import SimpleNamespace

    pairs = pd.DataFrame(
        {"pair_id": [1, 2, 3, 4], "tissue": ["Artery"] * 4, "fold": [0] * 4,
         "half": [0, 0, 1, 1], "linked_unit": ["1", "2", "3", "4"]}
    )
    arm_aei = np.array([[1., 11.], [2., 12.], [3., 13.], [4., 14.]])
    frame = pd.DataFrame({"pair_id": [1, 2, 3, 4], "fold": [0] * 4,
                          "site_id": ["chr1:1:+", "chr1:3:+", "chr1:2:+", "chr1:4:+"]})
    arm_rows = pairs.loc[pairs.index.repeat(2), ["pair_id", "fold"]].assign(
        arm=np.tile([1, 2], 4), chromosome="chr1", pair_strand="+",
        arm_start=np.tile([0, 2], 4), arm_end=np.tile([2, 4], 4))
    arms = arm_rows.rename(columns={"fold": "development_fold"}).set_index(["pair_id", "arm"])
    target_arm = site_arm_roles(frame, arms)
    values = row_values(arm_aei, np.arange(4), target_arm)
    require(np.array_equal(target_arm, [1, 2, 1, 2])
            and np.array_equal(values[FEATURES[0]], [1, 12, 3, 14])
            and np.array_equal(values[FEATURES[1]], [11, 2, 13, 4]),
            "Toy half-open role or target/partner orientation failed.")
    swapped, _ = shuffle_pairs(j, pairs, arm_aei, SHUFFLE_SEEDS[0])
    require(all(set(swapped[k:k+2, 0]) == set(arm_aei[k:k+2, 0]) for k in (0, 2))
            and np.all(swapped[:, 1] - swapped[:, 0] == 10), "Toy pair-level shuffle failed.")
    lib = j.load_recipe()
    mini = SimpleNamespace(k34=("first",), categories={},
                           frame=pd.DataFrame({"z": [0., 1., 2., 3.], "z_cnn": [0., 1., 2., 3.],
                                               "tissue": ["Artery"] * 4, "first": [1., 1., 1., 1.]}))
    base = j.build_matrix(lib, mini, mini.k34)
    candidate = j.build_matrix(lib, mini, mini.k34, values)
    require(candidate.columns.to_list() == [*base.columns, *FEATURES] and candidate[base.columns].equals(base),
            "Toy K34 feature order changed.")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l2-receipt-sha256", help="Expected SHA-256 for l2_stdout.json.")
    parser.add_argument("--dry-run", action="store_true", help="Check small synthetic identities and shuffles only.")
    args = parser.parse_args()
    if args.dry_run == bool(args.l2_receipt_sha256):
        parser.error("Pass --dry-run or --l2-receipt-sha256.")
    wall, cpu = perf_counter(), process_time()
    report = {"status": "started"}
    try:
        j = stage_j()
        report["script_sha256"] = j.sha(Path(__file__).read_bytes())
        report["j_script_sha256"] = J_SCRIPT_SHA256
        j.check_environment(report)
        report["toy_checks_passed"] = dry_run(j)
        if args.dry_run:
            report["status"] = "dry_run_completed"
            return 0
        archived = json.loads(read_pinned(j, "j_stdout.json", J_RECEIPT_SHA256))
        require(archived["status"] == "completed" and archived["script_sha256"] == J_SCRIPT_SHA256,
                "Stage J baseline receipt is incomplete or has different source.")
        report["j_stdout_sha256"] = J_RECEIPT_SHA256
        report["g1_sha256"] = G1_PINS
        predictions = load_predictions(j, args.l2_receipt_sha256, report)
        inputs = j.verified_inputs(report)
        lib = j.load_recipe()
        report["environment"]["xgboost"] = lib.xgb.__version__
        require(lib.xgb.__version__ == archived["environment"]["xgboost"], "The Stage J XGBoost version changed.")
        pairs, row_map, target, aeis = verify_arm_join(j, inputs, predictions, report)
        split = j.prepare_splits(inputs, REGIME)
        columns = row_values(aeis, row_map, target)
        arms = {"k34": None, "predicted_aei": columns}
        shuffles = {}
        for i, seed in enumerate(SHUFFLE_SEEDS, start=1):
            name = f"shuffle_{i}"
            permutation, digest = shuffle_pairs(j, pairs, aeis, seed)
            arms[name] = row_values(permutation, row_map, target)
            shuffles[name] = digest
        require(len({value["arm_aei_sha256"] for value in shuffles.values()}) == len(SHUFFLE_SEEDS)
                and all(value["arm_aei_sha256"] != report["join"]["arm_aei_sha256"]
                        for value in shuffles.values()), "Shuffled AEIs coincide with another assignment.")
        report["shuffles"] = shuffles
        report["design"] = {
            "protocol": REGIME,
            "site_inputs": list(inputs.k34),
            "added_inputs": list(FEATURES),
            "shuffle": "Jointly reassign ordered arm-1 and arm-2 predictions across pair IDs within each tissue, fold and half.",
            "model": {**lib.XGB_PARAMS, "n_jobs": 1, "device": "cpu", "monotone_constraints": {"z": 1}},
            "scope": "Retained Stage J development roster. Each AEI and neural member excludes the original fold; "
                     "stopping and stacker fit use only that fold's opposite half.",
        }

        scores = {}
        report["fit"] = {}
        common_columns = None
        for name, extras in arms.items():
            matrix = j.build_matrix(lib, inputs, inputs.k34, extras=extras)
            if common_columns is None:
                common_columns = matrix.columns.to_list()
            else:
                require(matrix.columns.to_list() == [*common_columns, *FEATURES], "Augmented feature ordering changed.")
            margin, record = j.fit_scores(lib, inputs, matrix, split, f"L3/{name}")
            scores[name] = margin
            report["fit"][name] = {"fit_cells": record, "score_sha256": j.score_hash(margin)}
            if name == "k34":
                report["baseline_replay"] = replay_stage_j_baseline(j, record, archived, margin)

        contrasts = {
            "predicted_aei_vs_k34": {"k34": 1., "predicted_aei": -1.},
            "predicted_aei_vs_mean_shuffle": {
                **{name: 1. / len(shuffles) for name in shuffles}, "predicted_aei": -1.},
        }
        for name in shuffles:
            contrasts[f"predicted_aei_vs_{name}"] = {name: 1., "predicted_aei": -1.}
            contrasts[f"{name}_vs_k34"] = {"k34": 1., name: -1.}
        report["contrasts_over_misses"] = contrasts
        report["score_record"] = write_scores(j, inputs, target, columns, scores)
        print("Reading matched-budget misses and intervals for L3", file=sys.stderr, flush=True)
        analysis = report["analysis"] = j.evaluate_scores(lib, inputs, scores, contrasts, REGIME)
        report["baseline_replay"]["point_and_bootstrap_budgets_and_misses_equal"] = verify_baseline_budget(analysis, archived)
        base = "predicted_aei_vs_k34"
        shuffled = "predicted_aei_vs_mean_shuffle"
        intervals = analysis["bootstrap"]["intervals"]
        gain = analysis["pooled"]["contrasts"][base]["gain_pp"]
        checks = {
            "minimum_useful_gain_pp": j.PRIMARY_MINIMUM_PP,
            "increment_at_least_rate": gain >= j.PRIMARY_MINIMUM_PP,
            "positive_lower_vs_k34": intervals[base]["paired_95_interval_pp"][0] > 0,
            "positive_lower_vs_mean_shuffle": intervals[shuffled]["paired_95_interval_pp"][0] > 0,
        }
        checks["advance"] = all(value for key, value in checks.items() if key != "minimum_useful_gain_pp")
        report["registered_checks"] = checks
        report["status"] = "completed"
        return 0
    except Exception as error:
        report["status"] = "blocked"
        report["reason"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report["timings"] = {
            "wall_seconds": perf_counter() - wall,
            "cpu_seconds": process_time() - cpu,
            "max_rss_platform_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        print(json.dumps(report, allow_nan=False, indent=2), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
