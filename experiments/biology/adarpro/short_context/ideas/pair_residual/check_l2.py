"""Predict pooled percent AEI for every retained benchmark arm and tissue."""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import pandas as pd
import pyarrow as pa
import pysam
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import check_l1 as source

HERE = Path(__file__).resolve().parent
FASTA = Path(os.environ.get("HG38_FASTA","hg38.fa"))
FAI = FASTA.with_suffix(".fa.fai")
FAI_SHA = "3b425de206296a5c8053023fa5ca61da43cfe78c1737c12e58c83367c7e83c21"
SOURCE_SHA = "1ae0a0d5b89e48e782191f4972b33d2a899e385ae10b27c35abcfa2a809c4d04"
RECEIPT_SHA = "24a3b43f4176ddf2a1e835fe1bad857c9ef7b78668363a9e11085636c1fdfd1b"
OUT = HERE / "l2_arm_predictions.parquet"
CONTINUOUS = ("gc_fraction", "a_fraction", "ag_fraction", "log_own_length", "log_partner_length", "log_gap",
              "arm_overlap", "log_local_alu_count", "same_orientation")
CATEGORICAL = ("context", "family")
ALPHA = 10.0
RC = str.maketrans("ACGT", "TGCA")
IDENTITY = ("pair_id", "arm", "context", "development_fold", "linkage_group_id", "element_key")
OBSERVED = "observed_aei_percent"
PREDICTED = "prediction_aei_percent"
AVERAGE = "training_mean_aei_percent"
AEI_RECALC = Path(os.environ.get("AEI_SOURCE","recalc"))
AEI_CODE = {
    "initial_preprocess_batched_generalized.py": "87104d2ec3d956c7892672d576329cf5dc5d3704c6767191c7c14d1bad817f11",
    "GTEx/EI_recalc.groups.aei.sh": "64afc739459232eb1db5c93fb0cddc46b9779d420ed815940431fd561d1ab32b",
}


def check_environment(report):
    limits = {name: os.environ.get(name) for name in source.THREADS}
    source.require(sys.dont_write_bytecode and os.environ.get("TMPDIR") == "/tmp"
                   and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and all(x == "1" for x in limits.values()),
                   "Use one CPU worker, empty CUDA visibility, node-local scratch and Python -B")
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    report["environment"] = {"python": sys.version, "pyarrow": pa.__version__, "pysam": pysam.__version__,
                             "numpy": np.__version__, "scikit_learn": sklearn.__version__, "threads": limits}


def model_rows(report):
    source.require(Path(source.__file__).resolve() == HERE / "check_l1.py"
                   and source.digest_file(Path(source.__file__)) == SOURCE_SHA, "L1 implementation changed")
    l1 = json.loads(source.read_pinned(HERE / "l1_stdout.json", RECEIPT_SHA))
    source.require(l1["status"] == "completed" and l1["script_sha256"] == SOURCE_SHA,
                   "L1 coverage receipt does not match its reviewed script")
    report["l1_receipt_sha256"], report["l1_script_sha256"] = RECEIPT_SHA, SOURCE_SHA
    producers = {name: source.read_pinned(AEI_RECALC / name, digest).decode("utf-8")
                 for name, digest in AEI_CODE.items()}
    source.require('pl.col("IndexedCanonicalOfA2G") + pl.col("IndexedMismatchesOfA2G")'
                   in producers["initial_preprocess_batched_generalized.py"]
                   and "RNAEditingIndex1.1" in producers["GTEx/EI_recalc.groups.aei.sh"]
                   and "ucscHg38Alu.bed.gz" in producers["GTEx/EI_recalc.groups.aei.sh"],
                   "AEI producer does not document indexed A-to-G coverage or hg38 Alu coordinates")
    report["aei_producer_sha256"] = {str(AEI_RECALC / name): digest for name, digest in AEI_CODE.items()}
    identity = report["identity_replay"] = {}
    saved, manifest = source.source_data(identity)
    kept, support = source.read_roster(identity, saved)
    source.require(all(identity[k] == l1[k] for k in ("benchmark", "projection_sha256")),
                   "L1 outcome-free roster replay differs")
    targets, ambiguous = source.arm_keys(saved, support, set(kept.pair_id), identity)
    source.require(identity["g1_arm_mapping"] == l1["g1_arm_mapping"], "L1 arm coordinates or mapping differs")
    variants = {shift: source.variant_keys(targets, shift) for shift in source.SHIFTS}
    blocks = []
    report["aei_sources"] = {}
    for context, tissue in source.CONTEXTS.items():
        selected, provenance = source.scan_tissue(tissue, manifest, variants)
        expected = l1["tissues"][context]
        source.require(provenance == expected["source_checks"], f"Pooled source identities differ in {context}")
        observed_coverage = source.coverage(kept, support, variants[(0, 0)], ambiguous, selected, context)
        source.require(json.loads(json.dumps(observed_coverage)) == {k: expected[k] for k in observed_coverage},
                       f"L1 coverage replay differs in {context}")
        per_pair = kept.loc[kept.context.eq(context), ["pair_id", "development_fold"]].drop_duplicates()
        rows = []
        for fold_pair in per_pair.itertuples(index=False):
            pair, fold = int(fold_pair.pair_id), int(fold_pair.development_fold)
            group = support.loc[pair, "linkage_group_id"]
            for arm in (1, 2):
                key = variants[(0, 0)].get((pair, arm))
                source.require(key is not None and key not in ambiguous, "A retained arm has no unique element identity")
                values = selected.get(key, ())
                percent = np.nan
                if len(values) == 1 and source.check_counts(values[0]) == "usable_indexed_values":
                    canonical, mismatch = (float(v) for v in values[0][:2])
                    percent = 100. * mismatch / (canonical + mismatch)
                    source.require(np.isfinite(percent) and 0 <= percent <= 100., "Pooled AEI is outside its percent range")
                rows.append((pair, arm, context, fold, str(group), key, percent))
        block = pd.DataFrame(rows, columns=(*IDENTITY, OBSERVED))
        coverage = Counter(block.groupby("pair_id")[OBSERVED].count())
        expected_counts = {int(k): v for k, v in expected["overall"]["pairs_by_number_of_usable_arms"].items()}
        source.require(coverage == expected_counts, f"L2 target coverage differs from L1 in {context}")
        report["aei_sources"][context] = {
            "file_sha256": provenance["file_sha256"], "path": provenance["path"],
            "coverage_reproduced": True, "eligible_arm_tissues": len(block), "measured_arm_tissues": int(block[OBSERVED].notna().sum()),
            "pairs_by_measured_arm_count": dict(coverage),
        }
        blocks.append(block)
    frame = pd.concat(blocks, ignore_index=True).sort_values(["pair_id", "context", "arm"]).reset_index(drop=True)
    source.require(not frame.duplicated(["pair_id", "context", "arm"]).any()
                   and frame.groupby(["pair_id", "context"]).arm.agg(set).map(lambda x: x == {1, 2}).all()
                   and not frame.duplicated(["element_key", "context"]).any()
                   and frame.groupby("linkage_group_id").development_fold.nunique().eq(1).all()
                   and frame.groupby("element_key").development_fold.nunique().eq(1).all(),
                   "Outcome coverage, unique element-tissue weighting or fold isolation failed")
    return frame, saved


def sequence_summary(sequence, orientation):
    oriented = sequence if orientation == "+" else sequence.translate(RC)[::-1]
    source.require(orientation in ("+", "-"), "Unknown pair transcript strand")
    a, c, g, t = (oriented.count(base) for base in "ACGT")
    canonical = a + c + g + t
    site_pairs = sum(x in "ACGT" and y in "ACGT" for x, y in zip(oriented, oriented[1:]))
    source.require(canonical > 0 and site_pairs > 0, "A mapped arm lacks usable reference bases")
    ag = sum(x == "A" and y == "G" for x, y in zip(oriented, oriented[1:]))
    return (c + g) / canonical, a / canonical, ag / site_pairs, len(oriented) - canonical


def add_features(frame, saved, report):
    fields = ["pair_id", "arm", "development_fold", "pair_strand", "chromosome", "arm_start", "arm_end",
              "gap_bp", "own_repeat_start", "own_repeat_end", "own_repeat_orientation", "own_repeat_name",
              "local_alu_count_1000"]
    raw = pd.read_csv(io.BytesIO(saved["g1_arms.csv"]), usecols=fields)
    arms = raw.loc[raw.pair_id.isin(frame.pair_id)].set_index(["pair_id", "arm"], verify_integrity=True).sort_index()
    source.require(len(arms) == 2 * frame.pair_id.nunique(), "Each retained pair must have two annotated arms")
    source.require(source.digest_file(FAI) == FAI_SHA, "Genome index differs from the checked hg38 file")
    file_stat = FASTA.stat()
    source.require(file_stat.st_size == 3273481150 and FASTA.is_file(), "Unexpected hg38 FASTA file")
    digest_data = []
    records, noncanonical_arms, noncanonical_bases = [], 0, 0
    with pysam.FastaFile(str(FASTA), filepath_index=str(FAI)) as genome:
        for (pair, arm), r in arms.iterrows():
            start, end = int(r.own_repeat_start), int(r.own_repeat_end)
            source.require((start, end) == (r.arm_start, r.arm_end)
                           and 0 <= start < end <= genome.get_reference_length(r.chromosome),
                           "Source coordinate and genome index do not match the benchmark arm")
            reference = genome.fetch(r.chromosome, start, end).upper()
            source.require(len(reference) == end - start, "Indexed sequence length disagrees with the arm span")
            key = f"{r.chromosome}:{start}-{end}"
            # Only hashes of the actual arm intervals enter the receipt.
            digest_data.append((int(pair), int(arm), key, source.sha(reference.encode("ascii"))))
            gc, a, ag, ambiguous_bases = sequence_summary(reference, r.pair_strand)
            noncanonical_bases += ambiguous_bases
            noncanonical_arms += ambiguous_bases > 0
            partner = arms.loc[(pair, 3 - arm)]
            fam = r.own_repeat_name[:4] if r.own_repeat_name[:4] in ("AluJ", "AluS", "AluY") else "other"
            source.require(r.local_alu_count_1000 >= 0 and r.own_repeat_orientation in ("+", "-"),
                           "Invalid numeric or categorical feature value")
            records.append((int(pair), int(arm), int(r.development_fold), key, gc, a, ag, np.log1p(end - start),
                            np.log1p(partner.arm_end - partner.arm_start), np.log1p(max(0, r.gap_bp)),
                            int(r.gap_bp < 0), np.log1p(r.local_alu_count_1000),
                            int(r.own_repeat_orientation == r.pair_strand), fam))
    features = pd.DataFrame(records, columns=("pair_id", "arm", "development_fold", "element_key", *CONTINUOUS, "family"))
    keys = ["pair_id", "arm", "development_fold", "element_key"]
    merged = frame.merge(features, how="left", on=keys, validate="many_to_one", sort=False)
    source.require(merged[list(IDENTITY)].equals(frame[list(IDENTITY)]) and len(merged) == len(frame)
                   and np.isfinite(merged[list(CONTINUOUS)].to_numpy(dtype=float)).all()
                   and merged[list(CATEGORICAL)].notna().all().all(), "Missing approved model input or changed arm row order")
    st = FASTA.stat()
    source.require((st.st_size, st.st_mtime_ns, st.st_ino) == (file_stat.st_size, file_stat.st_mtime_ns, file_stat.st_ino),
                   "FASTA file changed during interval reads")
    report["reference"] = {
        "fasta": str(FASTA), "fasta_size_bytes": int(st.st_size), "fasta_mtime_ns": int(st.st_mtime_ns),
        "fai": str(FAI), "fai_sha256": FAI_SHA, "mapped_arm_slices": len(digest_data),
        "used_arm_slice_sha256": source.sha(json.dumps(digest_data, separators=(",", ":")).encode("ascii")),
        "slice_digest_convention": "SHA-256 of JSON array in pair/arm order containing pair, arm, coordinate key, "
                                   "and SHA-256 of each uppercased genomic-forward slice.",
        "model_sequence_orientation": "Tissue-independent reference sequence oriented to the pair transcript strand. "
                                      "A/GC fractions use canonical bases. AG uses adjacent canonical positions.",
        "noncanonical_bases": int(noncanonical_bases), "arms_with_noncanonical_bases": int(noncanonical_arms),
        "family": "AluJ, AluS, AluY from RepeatMasker subfamily prefix. Other subfamilies use one common category.",
    }
    return merged


def fit_fold_model(train, prediction):
    preprocessing = ColumnTransformer([("numeric", StandardScaler(), list(CONTINUOUS)),
                                        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                                         list(CATEGORICAL))], remainder="drop")
    fit = make_pipeline(preprocessing, Ridge(alpha=ALPHA, solver="cholesky"))
    y_log = np.log1p(train[OBSERVED].to_numpy(dtype=float))
    fit.fit(train, y_log)
    score = np.expm1(np.clip(fit.predict(prediction), 0., np.log1p(100.)))
    ctx_means = pd.Series(y_log, index=train.index).groupby(train["context"]).mean()
    baseline = np.expm1(prediction["context"].map(ctx_means).to_numpy(dtype=float))
    source.require(np.isfinite(score).all() and np.isfinite(baseline).all(),
                   "The fold model or tissue-specific training mean generated a missing prediction")
    return score, baseline


def rank_correlation(a, b):
    if a.nunique() < 2 or b.nunique() < 2:
        return None
    return float(a.rank().corr(b.rank()))


def error_metrics(rows):
    measured = rows.loc[rows[OBSERVED].notna()]
    source.require(not measured.empty, "No measured arm-tissue points to evaluate")
    y = measured[OBSERVED]
    error = (y - measured[PREDICTED]).abs()
    baseline = (y - measured[AVERAGE]).abs()
    return {"eligible_rows": len(rows), "observed_rows": len(measured), "missing_observation_rows": len(rows) - len(measured),
            "mean_absolute_error_aei_pp": float(error.mean()), "baseline_mean_absolute_error_aei_pp": float(baseline.mean()),
            "mae_reduction_aei_pp": float((baseline - error).mean())}


def fit_and_score(frame, report):
    out = frame[[*IDENTITY, OBSERVED]].copy()
    out[PREDICTED], out[AVERAGE] = np.nan, np.nan
    report["folds"] = {}
    folds = frame.development_fold
    source.require(set(folds) == set(source.FOLDS), "The final arm roster lacks an original fold")
    for f in source.FOLDS:
        outside = folds.ne(f)
        train = frame.loc[outside & frame[OBSERVED].notna()]
        evaluation = frame.loc[~outside]
        group_overlap = set(train.linkage_group_id) & set(evaluation.linkage_group_id)
        element_overlap = set(train.element_key) & set(evaluation.element_key)
        source.require(not group_overlap and not element_overlap
                       and set(train.development_fold) == set(source.FOLDS) - {f}
                       and set(train.context) == set(source.CONTEXTS),
                       "Whole evaluated locus or element may have entered the AEI training split")
        score, baseline = fit_fold_model(train, evaluation)
        out.loc[~outside, PREDICTED] = score
        out.loc[~outside, AVERAGE] = baseline
        report["folds"][f] = {
            "training_folds": sorted(set(train.development_fold.astype(int))),
            "evaluation_fold": f, "train_rows": len(train), "predicted_rows": len(evaluation),
            "observed_evaluation_rows": int(evaluation[OBSERVED].notna().sum()),
            "linked_group_overlap": len(group_overlap), "repeat_element_overlap": len(element_overlap),
        }
    source.require(out[[PREDICTED, AVERAGE]].notna().all().all()
                   and np.isfinite(out[[PREDICTED, AVERAGE]].to_numpy()).all(), "Incomplete prediction roster")
    report["pooled_metrics"] = error_metrics(out)
    report["by_tissue"] = {}
    for ctx, cohort in out.groupby("context", sort=True):
        cells = {}
        for fold, rows in cohort.groupby("development_fold", sort=True):
            valid = rows.loc[rows[OBSERVED].notna()]
            cells[int(fold)] = {**error_metrics(rows),
                                "spearman_model": rank_correlation(valid[OBSERVED], valid[PREDICTED]),
                                "spearman_tissue_mean": rank_correlation(valid[OBSERVED], valid[AVERAGE])}
        ranks = [c["spearman_model"] for c in cells.values() if c["spearman_model"] is not None]
        report["by_tissue"][ctx] = {**error_metrics(cohort), "fold_metrics": cells,
                                     "arithmetic_mean_fold_spearman": float(np.mean(ranks)) if ranks else None}
    return out


def main(report, settings_only):
    check_environment(report)
    report["recipe"] = {
        "response": "100 times indexed A-to-G mismatches divided by canonical plus mismatch counts. "
                    "Exclude records without positive indexed-site and read support using the frozen L1 rule.",
        "fit_scale": "log1p(percent AEI). Reverse with expm1 after clipping model logits to the feasible log AEI range.",
        "baseline": "Within-tissue arithmetic mean training log1p percent AEI, transformed back to percent.",
        "continuous": CONTINUOUS, "categorical": CATEGORICAL, "ridge_alpha": ALPHA,
        "training": "Fit numeric scaling, categorical levels and regression on observed arm-tissue records "
                    "outside the evaluation fold. No site outcomes, selected-site summaries or read counts enter the features.",
    }
    if settings_only:
        return
    frame, saved = model_rows(report)
    matrix = add_features(frame, saved, report)
    out = fit_and_score(matrix, report)
    out = out[[*IDENTITY, PREDICTED, OBSERVED, AVERAGE]]
    out.to_parquet(OUT, index=False, compression="zstd")
    report["score_record"] = {"file": OUT.name, "sha256": source.digest_file(OUT), "rows": len(out),
                              "columns": list(out.columns)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings-only", action="store_true", help="Print fixed settings without opening data")
    args = parser.parse_args()
    wall, cpu = perf_counter(), process_time()
    receipt = {"status": "started", "script_sha256": source.digest_file(Path(__file__).resolve())}
    try:
        main(receipt, args.settings_only)
        receipt["status"] = "settings_only" if args.settings_only else "completed"
    except Exception as error:
        receipt["status"], receipt["error"] = "blocked", f"{type(error).__name__}: {error}"
        raise
    finally:
        receipt["timing"] = {"wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu}
        print(json.dumps(receipt, indent=2, allow_nan=False), flush=True)
