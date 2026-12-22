"""Reconcile the per-tissue estimates from the saved out-of-fold predictions."""

import itertools
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from check_reuse import ARMS, CONTEXTS, FOLDS, HERE, SLOTS


TISSUES = CONTEXTS[:-1]
RUN = HERE / "tissues"


def independent_metrics(label, probability, call):
    label = np.asarray(label, dtype=bool)
    call = np.asarray(call, dtype=bool)
    positives = label.sum()
    negatives = len(label) - positives
    # Mann–Whitney formulation, with midranks for tied scores.
    auc = (rankdata(probability)[label].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    f1 = 2 * (label & call).sum() / (positives + call.sum())
    return {"auroc": float(auc), "f1": float(f1)}


def main():
    receipts = []
    for tissue, arm, fold in itertools.product(TISSUES, ARMS, FOLDS):
        path = RUN / f"picture_scores/{tissue}/{arm}/fold_{fold}_receipt.json"
        fold_receipts = json.loads(path.read_text())
        if [row["slot"] for row in fold_receipts] != list(SLOTS):
            raise ValueError(f"Missing archived checkpoint replay in {path}")
        receipts.extend(fold_receipts)
    print(f"Checkpoint replays: {len(receipts)}; largest absolute probability error: "
          f"{max(row['max_probability_error'] for row in receipts):.8g}; near-threshold calls changed: "
          f"{sum(row['near_threshold_call_disagreements'] for row in receipts)}")

    metrics, contrasts = [], []
    for tissue in TISSUES:
        folder = RUN / "fits" / tissue
        saved = pd.read_csv(folder / "metrics.csv").set_index("arm")
        intervals = pd.read_csv(folder / "contrasts.csv")
        scores = pd.read_parquet(folder / "oof_predictions.parquet")
        draws = pd.read_parquet(folder / "bootstrap.parquet")
        for arm, rows in scores.groupby("arm"):
            for metric, value in independent_metrics(rows.label, rows.probability, rows.prediction).items():
                if abs(float(saved.loc[arm, metric]) - value) > 1e-12:
                    raise ValueError(f"Independent metric differs: {tissue}, {arm}, {metric}")
        for row in intervals.itertuples(index=False):
            effect = saved.loc["real_picture", row.metric] - saved.loc[row.reference, row.metric]
            draw = draws.loc[draws.reference.eq(row.reference) & draws.metric.eq(row.metric), "difference"]
            bounds = np.quantile(draw, [0.025, 0.5, 0.975])
            if abs(effect - row.difference) > 1e-12 or not np.allclose(bounds, [row.lower, row.median, row.upper], atol=1e-12, rtol=0):
                raise ValueError(f"Contrast differs from saved predictions or bootstrap: {tissue}, {row.reference}, {row.metric}")
        metrics.append(saved.reset_index())
        contrasts.append(intervals)

    metrics = pd.concat(metrics, ignore_index=True)
    contrasts = pd.concat(contrasts, ignore_index=True)
    metrics.to_csv(RUN / "metrics.csv", index=False)
    contrasts.to_csv(RUN / "contrasts.csv", index=False)
    decision = contrasts.loc[contrasts.metric.eq("auroc")].groupby("tissue").lower.min().gt(0)
    print("Independent rank-AUROC and F1 checks agree with all saved out-of-fold estimates.")
    print("All points and paired intervals match the saved bootstrap distributions.")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(contrasts.loc[contrasts.metric.isin(["auroc", "f1"])].to_string(
        index=False, float_format=lambda value: f"{value:.6f}"))
    for (reference, metric), rows in contrasts.loc[contrasts.metric.isin(["auroc", "f1"])].groupby(
        ["reference", "metric"], sort=True
    ):
        changes = rows.difference * 100
        intervals_positive = rows.lower.gt(0).sum()
        print(f"{metric.upper()} vs {reference}: {changes.min():.2f} to {changes.max():.2f} percentage points; "
              f"{intervals_positive} of {len(rows)} intervals above zero")
    print("Tissues with AUROC intervals above zero against both references:",
          ", ".join(tissue for tissue in TISSUES if decision[tissue]) or "none")


if __name__ == "__main__":
    main()
