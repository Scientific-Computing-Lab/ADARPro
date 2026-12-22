"""Fit and compare the matched picture add-in on the four PNAS development cohorts."""

import argparse
import json
import sys

import numpy as np
import pandas as pd

from check_reuse import HERE, PNAS, ARMS, CONTEXTS, FOLDS, PNAS_SEEDS, SLOTS, sha256


TISSUES = CONTEXTS[:-1]
OUTPUT = HERE / "tissues"
METRICS = ("auroc", "f1", "auprc", "brier")
N_RESAMPLES = 2000
RESAMPLE_SEED = PNAS_SEEDS[0] + 4000
ARM_NAMES = ("real_picture", "shuffled_picture")

sys.path.insert(0, str(PNAS / "src"))
from adarpro.models import gap_stage as gap
from adarpro.models.fixed_checkpoint_ensemble import equal_logit_average_many
from adarpro.models.multitask_oof import choose_threshold
from adarpro.models.residual import bootstrap_differences, metrics


def baseline_inputs(tissue):
    columns = list(dict.fromkeys(gap.IDENTITY + gap.PAIR_COLUMNS + [
        "source_split", "baseline_oof_probability", "baseline_oof_prediction",
    ]))
    master_path = PNAS / "data/derived/site_master.parquet"
    canonical = pd.read_parquet(master_path, columns=columns, filters=[("context", "=", tissue)])
    if not set(canonical.source_split).issubset({"train", "valid"}) or not canonical.example_id.is_unique:
        raise ValueError(f"Invalid development input for {tissue}")
    gaps, _, _ = gap.shuffled_gap_values(gap.pair_gap_table(canonical), gap.DEFAULT_SHUFFLE_SEED)
    cache = PNAS / "experiments/runs/step11/scores"
    scores = {}
    hashes = {str(master_path.relative_to(PNAS)): sha256(master_path)}
    for seed in PNAS_SEEDS:
        path = cache / f"seed{seed}/{tissue}.parquet"
        hashes[str(path.relative_to(PNAS))] = sha256(path)
        scores[seed] = pd.read_parquet(path)
        for fold in FOLDS:
            cell = scores[seed].loc[scores[seed].outer_fold.eq(fold), "example_id"]
            if not np.array_equal(cell.to_numpy(), canonical.example_id.to_numpy()):
                raise ValueError(f"Baseline score cache has different rows: {tissue}, {seed}, {fold}")
    return canonical, gaps, scores, hashes


def make_stage_table(canonical, gaps, scores, tissue, fold):
    arrays = {}
    for feature in ("graph_probability", "cnn_probability"):
        arrays[feature] = gap.average_probabilities([
            scores[seed].loc[scores[seed].outer_fold.eq(fold), feature].to_numpy() for seed in PNAS_SEEDS
        ])
    table = gap.stage_table(canonical, tissue, arrays["graph_probability"], arrays["cnn_probability"], gaps)
    if not table.example_id.equals(canonical.example_id):
        raise ValueError(f"Stage table has different rows: {tissue}, {fold}")
    inner = table.development_fold.eq((fold + 1) % 5)
    equal = equal_logit_average_many(list(arrays.values()))
    threshold, _ = choose_threshold(table.label.to_numpy()[inner], equal[inner])
    table["expanded_reference_prediction"] = (equal >= threshold).astype(int)
    return table


def picture_score(canonical, tissue, arm, fold):
    folder = OUTPUT / f"picture_scores/{tissue}/{arm}"
    path = folder / f"fold_{fold}.parquet"
    receipt = json.loads((folder / f"fold_{fold}_receipt.json").read_text())
    if [item["slot"] for item in receipt] != list(SLOTS) or any(
        item["fold"] != fold or item["max_probability_error"] > 1e-5
        or item["score_rows"] != len(canonical) for item in receipt
    ):
        raise ValueError(f"Unverified picture score file: {path}")
    frame = pd.read_parquet(path)
    for col in ("example_id", "context", "pair_id", "pair_local_key", "development_fold", "label"):
        if not np.array_equal(frame[col].to_numpy(), canonical[col].to_numpy()):
            raise ValueError(f"Mismatch in picture score {col}: {path}")
    array = gap.average_probabilities([frame[f"slot_{slot}"].to_numpy() for slot in SLOTS])
    return gap.logit(array), sha256(path)


def check_reference(prediction, expected):
    columns = gap.IDENTITY + ["probability", "threshold", "prediction"]
    left = prediction[columns].sort_values("example_id").reset_index(drop=True)
    right = expected[columns].sort_values("example_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(left.drop(columns="probability"), right.drop(columns="probability"), check_dtype=False)
    delta = float(np.max(np.abs(left.probability - right.probability)))
    if delta > 1e-9:
        raise ValueError(f"No-picture prediction does not reproduce the saved reference: {delta:.9g}")
    return delta


def fit_context(tissue, reference_only):
    canonical, gaps, scores, input_hashes = baseline_inputs(tissue)
    expected_path = PNAS / f"experiments/runs/step11/seed_curve/{tissue}/all_runs/predictor/oof_predictions.parquet"
    expected = pd.read_parquet(expected_path)
    out = OUTPUT / "fits" / tissue
    out.mkdir(parents=True, exist_ok=True)
    input_hashes[str(expected_path.relative_to(PNAS))] = sha256(expected_path)
    predictions, selections = [], []
    for fold in FOLDS:
        table = make_stage_table(canonical, gaps, scores, tissue, fold)
        arms = {"baseline": gap.ARMS["gap"]}
        if not reference_only:
            for name, arm in zip(ARM_NAMES, ARMS):
                table[name], digest = picture_score(canonical, tissue, arm, fold)
                input_hashes[f"{arm}/fold_{fold}"] = digest
                arms[name] = gap.ARMS["gap"] + [name]
        for arm, features in arms.items():
            pred, selected = gap.fit_arm(table, features, fold, PNAS_SEEDS[0])
            predictions.append(pred[gap.IDENTITY + ["probability", "threshold", "prediction"]].assign(arm=arm))
            selections.append(dict(selected, arm=arm))
    predictions = pd.concat(predictions, ignore_index=True)
    comparison = predictions.loc[predictions.arm.eq("baseline")]
    delta = check_reference(comparison, expected)
    print(f"{tissue}: baseline replay passes, max probability difference {delta:.9g}", flush=True)
    (out / "baseline_replay.json").write_text(json.dumps({"max_probability_difference": delta}, indent=2) + "\n")
    if reference_only:
        return

    fitted = {name: data.sort_values("example_id").reset_index(drop=True) for name, data in predictions.groupby("arm")}
    values = []
    for name, data in fitted.items():
        if len(data) != len(canonical) or set(data.example_id) != set(canonical.example_id):
            raise ValueError(f"Incomplete canonical coverage: {tissue}, {name}")
        values.append({"tissue": tissue, "arm": name, "rows": len(data), "pairs": data.pair_id.nunique(),
                       **{key: value for key, value in metrics(data.label, data.probability, data.prediction).items()
                          if key in METRICS}})
    results = pd.DataFrame(values).set_index("arm")
    summaries, bootstraps = [], []
    for other in ("baseline", "shuffled_picture"):
        distribution = bootstrap_differences(fitted["real_picture"], fitted[other], N_RESAMPLES, RESAMPLE_SEED)
        distribution = distribution.loc[distribution.metric.isin(METRICS)].assign(reference=other)
        bootstraps.append(distribution)
        for metric, interval in distribution.groupby("metric"):
            if len(interval) != N_RESAMPLES:
                raise ValueError(f"Incomplete bootstrap: {tissue}, {other}, {metric}")
            lower, median, upper = interval.difference.quantile([0.025, 0.5, 0.975])
            summaries.append({"tissue": tissue, "reference": other, "metric": metric,
                              "difference": results.loc["real_picture", metric] - results.loc[other, metric],
                              "lower": lower, "median": median, "upper": upper})

    predictions.to_parquet(out / "oof_predictions.parquet", index=False)
    pd.DataFrame(selections).to_csv(out / "fold_selections.csv", index=False)
    pd.concat(bootstraps).to_parquet(out / "bootstrap.parquet", index=False)
    intervals = pd.DataFrame(summaries)
    intervals.to_csv(out / "contrasts.csv", index=False)
    results.reset_index().to_csv(out / "metrics.csv", index=False)
    (out / "provenance.json").write_text(json.dumps({
        "tissue": tissue, "bootstrap_replicates": N_RESAMPLES, "bootstrap_seed": RESAMPLE_SEED,
        "input_sha256": input_hashes, "baseline_replay_max_difference": delta, "scope": "development only",
        "auroc_both_intervals_positive": bool(intervals.loc[intervals.metric.eq("auroc"), "lower"].gt(0).all()),
    }, indent=2) + "\n")
    print(results.to_string(), flush=True)
    print(intervals.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tissue", choices=TISSUES, required=True)
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    fit_context(args.tissue, args.reference_only)


if __name__ == "__main__":
    main()
