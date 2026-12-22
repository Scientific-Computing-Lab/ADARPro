"""Check tissue AEI joins on frozen development identities and annotation only."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter, process_time

import pandas as pd
import pyarrow as pa

HERE = Path(__file__).resolve().parent
SC = HERE.parents[1]
POOL = Path(os.environ.get("AEI_POOL","pooling"))
MANIFEST = "run_manifest_2026-08-10T12:23:46.622685.json"
SUFFIX = "_PooledByElementMergedReps_aluelement_tissue.csv"
CONTEXTS = {"Artery": "Artery-Tibial", "Brain": "Brain-Cerebellum", "Liver": "Liver",
            "MuscleSkeletal": "Muscle-Skeletal"}
FOLDS = tuple(range(5))
COUNT_FIELDS = ("IndexedCanonicalOfA2G", "IndexedMismatchesOfA2G", "NumOfIndexedOverallSitesOfA2G")
HEADER = ("AluElement", "Tissue", *COUNT_FIELDS, "nSample", "Donor")
KEY_PATTERN = re.compile(r"[^:\s]+:[0-9]+-[0-9]+")
SHIFTS = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1))
LOCAL_PINS = {
    "check_g1.py": "ad01ea1141ad4e3bed7de2b33a51ea617aa19dbd7c1f66a52a13b1b1863743ef",
    "check_h1.py": "1f60c261126a119f1ae7e06aacdb3f59f2b0f1f605c86316b011f7fca1c21a4c",
    "g1_arms.csv": "6d919554ec6edb76f3b1fec22204d2f74efee3582d8cae04174cfdafb029ffb2",
    "g1_stdout.json": "fecb592b32fab3a213289f3b32a515b3478d8ea5e0ce0b7e138f10eabc6a6ed3",
    "g1_support_pairs.csv": "072e4f6bb041c164807cc8b5e170d7a2f3ba9c41e155cf079105cd77d2fc2bf9",
    "h1_stdout.json": "8dc97b93135737a88896e9d8e73bcfccc366a6905edcc5faef99546202e031f6",
    "j_inputs_stdout.json": "e01f31bb67765d4c0c18e681fd35922b456fb8a11bc653c3531ad22772f4df21",
}
HISTORICAL_PATH = SC / "ideas/I3/P0_data/results/p02_PROVENANCE.md"
HISTORICAL_SHA = "bf133af67ca094134493c05d93443a087be34197dfd9332eee6fb311fa2a1048"
MANIFEST_SHA = "9da668d3bdd3f99ff3612367b45be1b887dd0cba6256871d6f18ffc93814c6a9"
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "ARROW_NUM_THREADS")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest_file(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_pinned(path, expected):
    data = path.read_bytes()
    require(sha(data) == expected, f"Pinned source changed: {path.name}")
    return data


def source_data(report):
    saved = {name: read_pinned(HERE / name, fingerprint) for name, fingerprint in LOCAL_PINS.items()}
    history = read_pinned(HISTORICAL_PATH, HISTORICAL_SHA).decode("utf-8")
    require("Artery = ArteryTibial and Brain = BrainCerebellum" in history
            and "| Liver |" in history and "| MuscleSkeletal |" in history,
            "Historical context map does not support the prespecified tissue mapping")
    manifest = json.loads(read_pinned(POOL / MANIFEST, MANIFEST_SHA))
    require(manifest["status"] == "ok", "Pooled source manifest did not complete")
    config = manifest["config"]
    require(config["columns"]["indexed_cov"] == list(COUNT_FIELDS)
            and config["replicates_summary"]["group_by"] == ["AluElement", "Length", "Donor", "Tissue"]
            and "indexed_cov" in config["replicates_summary"]["mean"]
            and config["pooled_tissue"]["group_by"] == ["AluElement", "Tissue"]
            and config["pooled_tissue"]["sum"] == [*COUNT_FIELDS, "Sample"]
            and config["pooled_tissue"]["rename"] == {"Sample": "nSample"},
            "Pooled source manifest does not record the expected count aggregations")
    report["provenance"] = {
        "local_input_sha256": LOCAL_PINS, "historical_context_source": str(HISTORICAL_PATH.relative_to(SC)),
        "historical_context_sha256": HISTORICAL_SHA, "tissue_context_map": CONTEXTS,
        "manifest_file": str(POOL / MANIFEST), "manifest_sha256": MANIFEST_SHA,
        "pool_definition": "Counts averaged across replicate samples per donor and then summed per element and tissue.",
        "tissue_scope": "The historical names identify the same tissue types. Donor, library and assay-pool equivalence "
                        "was not established. No donor identifiers are used.",
    }
    return saved, manifest


def read_roster(report, saved):
    import check_h1 as h1

    require(Path(h1.__file__).resolve() == HERE / "check_h1.py", "Unexpected H1 helper location")
    h = json.loads(saved["h1_stdout.json"])
    j = json.loads(saved["j_inputs_stdout.json"])
    require(h["status"] == j["status"] == "completed" and j["benchmark"]["retained_row_id_order_sha256"]
            == h["benchmark"]["retained_row_id_order_sha256"], "Previously verified J and H1 rosters differ")
    report["projection_sha256"], report["projection_contract"] = {}, {}
    p01 = h1.project("P01 identities", report)
    p03 = h1.project("P03 identities", report)
    require(all(report["projection_sha256"][n] == h["projection_sha256"][n]
                for n in ("P01 identities", "P03 identities")), "Historical P0 identifier projections differ")
    by_site = h1.align(p01, p03, ("context", "site_id"), "P01/P03 site")
    by_window = h1.align(p01, p03, ("context", "pair_local_key"), "P01/P03 pair/local")
    require((by_site == by_window).all(), "P01 and P03 joins disagree")
    p03 = p03.iloc[by_site].reset_index(drop=True)
    h1.require_equal(p01, p03, h1.ID, "P01/P03 identity")
    p03["crop_uid"] = p01["crop_uid"]
    k = p03.loc[p03["canonical_example_id"].notna()].rename(columns={"canonical_example_id": "example_id"}).copy()
    k["cell"] = k["context"] + "_f" + k["development_fold"].astype(str)
    s1 = h1.project("S1 identities", report).rename(columns={"tissue": "context", "fold": "development_fold"})
    require(report["projection_sha256"]["S1 identities"] == h["projection_sha256"]["S1 identities"],
            "Historical S1 identifier projection differs")
    by_id = h1.align(k, s1, ("example_id",), "P03/S1 canonical ID")
    by_window = h1.align(k, s1, ("context", "crop_uid"), "P03/S1 tissue-window")
    require((by_id == by_window).all(), "P03 and S1 joins disagree")
    h1.require_equal(k, s1.iloc[by_id], ("example_id", "context", "crop_uid", "development_fold", "pair_id", "cell"),
                     "P03/S1 identity")

    support = pd.read_csv(io.BytesIO(saved["g1_support_pairs.csv"]),
                          usecols=["pair_id", "development_fold", "linkage_group_id", "linked_across_folds"])
    support = support.set_index("pair_id", verify_integrity=True)
    crossfold = support.groupby("linkage_group_id").development_fold.transform("nunique").gt(1)
    require(crossfold.astype(int).equals(support.linked_across_folds.astype(int)), "G1 linkage flags do not reconstruct")
    mapped = support.loc[p03.pair_id]
    require(set(p03.pair_id) == set(support.index)
            and (mapped.development_fold.to_numpy() == p03.development_fold.to_numpy()).all(),
            "G1 and P03 pair fold rosters differ")
    kept = k.loc[~k.pair_id.isin(support.index[crossfold])].sort_values(["pair_id", "crop_uid", "context"])
    b = h["benchmark"]
    require(sha("\n".join(kept.example_id).encode("ascii")) == b["retained_row_id_order_sha256"]
            and len(kept) == b["retained_rows"] and kept.pair_id.nunique() == b["retained_pair_ids"]
            and len(k) - len(kept) == b["excluded_benchmark_rows"], "Stage J exclusions failed")
    report["benchmark"] = {
        "retained_rows": len(kept), "retained_pairs": int(kept.pair_id.nunique()),
        "excluded_rows": int(len(k) - len(kept)), "excluded_pairs": b["excluded_benchmark_pair_ids"],
        "excluded_crossfold_components": b["excluded_whole_component_ids"],
        "retained_row_id_order_sha256": b["retained_row_id_order_sha256"],
    }
    return kept, support


def arm_keys(saved, support, retained_pairs, report):
    annotation = json.loads(saved["g1_stdout.json"])
    require(annotation["arm_csv_sha256"] == LOCAL_PINS["g1_arms.csv"]
            and annotation["script_sha256"] == LOCAL_PINS["check_g1.py"], "G1 receipt does not bind its annotation")
    fields = ["pair_id", "arm", "development_fold", "chromosome", "arm_start", "arm_end",
              "own_repeat_status", "own_repeat_id", "own_repeat_start", "own_repeat_end", "own_repeat_orientation"]
    arms = pd.read_csv(io.BytesIO(saved["g1_arms.csv"]), usecols=fields)
    arms = arms.set_index(["pair_id", "arm"], verify_integrity=True).sort_index()
    require(arms.reset_index().groupby("pair_id").arm.agg(set).map(lambda a: a == {1, 2}).all()
            and set(arms.index.get_level_values("pair_id")) == set(support.index),
            "G1 arm roster differs from the physical-link roster")
    require((arms.development_fold.to_numpy()
             == support.loc[arms.index.get_level_values("pair_id"), "development_fold"].to_numpy()).all(),
            "An annotated Alu arm has a mismatching fold")
    by_key = defaultdict(set)
    targets = {}
    span_checks = []
    for key, r in arms.iterrows():
        if r.own_repeat_status != "unique":
            continue
        start, end = int(r.own_repeat_start), int(r.own_repeat_end)
        require(0 <= start < end and max(start, r.arm_start) < min(end, r.arm_end),
                "A G1 RepeatMasker interval is invalid or does not overlap its arm")
        element = f"{r.chromosome}:{start}-{end}"
        require(r.own_repeat_id.startswith(f"{element}:{r.own_repeat_orientation}:"),
                "The G1 repeat identifier does not encode its annotated coordinates")
        by_key[element].add(r.own_repeat_id)
        targets[key] = (r.chromosome, start, end)
        span_checks.append((key[0], start == r.arm_start and end == r.arm_end,
                            start < r.arm_start or end > r.arm_end))
    ambiguous = {key for key, ids in by_key.items() if len(ids) != 1}

    def span_summary(checks):
        return {"mapped_arms": len(checks),
                "repeat_interval_equals_benchmark_arm": sum(x[1] for x in checks),
                "repeat_interval_differs_from_benchmark_arm": sum(not x[1] for x in checks),
                "repeat_interval_extends_past_benchmark_arm": sum(x[2] for x in checks)}

    report["g1_arm_mapping"] = {
        "development_arms": len(arms), "arms_by_own_repeat_status": dict(Counter(arms.own_repeat_status)),
        "distinct_repeat_intervals": len(by_key), "intervals_with_distinct_g1_repeat_records": sorted(ambiguous),
        "original_span_check_all_development": span_summary(span_checks),
        "original_span_check_retained_benchmark": span_summary([x for x in span_checks if x[0] in retained_pairs]),
        "annotation_convention": "GRCh38 RepeatMasker intervals, 0-based start and exclusive end. "
                                 "The element key contains no strand.",
    }
    return targets, ambiguous


def variant_keys(targets, shift):
    ds, de = shift
    return {arm: f"{chrom}:{start + ds}-{end + de}" for arm, (chrom, start, end) in targets.items()
            if start + ds >= 0 and end + de > start + ds}


def scan_tissue(tissue, manifest, variants):
    filename = tissue + SUFFIX
    path = POOL / "tissues" / filename
    require(path.resolve() == path and path.is_file(), f"Expected approved local pooled table: {filename}")
    record = manifest["outputs"][filename]
    require(Path(record["path"]).name == filename and record["cols"] == len(HEADER)
            and manifest["tissues"][tissue]["status"] == "processed", f"Manifest does not bind {filename}")
    exact = set(variants[(0, 0)].values())
    seen, selected = Counter(), defaultdict(list)
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = csv.reader(handle, strict=True)
        require(tuple(next(rows)) == HEADER, f"Unexpected pooled schema in {filename}")
        for row in rows:
            require(len(row) == len(HEADER) and row[1] == tissue and KEY_PATTERN.fullmatch(row[0]),
                    f"Malformed element identity, row or tissue in {filename}")
            key = row[0]
            start, end = key.rsplit(":", 1)[1].split("-")
            require(int(start) < int(end), f"Invalid element coordinate interval in {filename}")
            seen[key] += 1
            if key in exact:
                # The final field is the aggregate donor count, not sample identity.
                selected[key].append(tuple(row[2:6]))
    require(sum(seen.values()) == record["rows"], f"Manifest row count differs in {filename}")
    shifts = [
        {"roni_minus_repeatmasker_start": ds, "roni_minus_repeatmasker_end": de,
         "mapped_arms_single_row": sum(seen.get(key, 0) == 1 for key in values.values()),
         "mapped_arms_duplicate_rows": sum(seen.get(key, 0) > 1 for key in values.values())}
        for (ds, de), values in variants.items()
    ]
    require(shifts[0]["mapped_arms_single_row"] > max(s["mapped_arms_single_row"] for s in shifts[1:]),
            f"Exact interval convention is not cleanly distinguished from one-base alternatives in {filename}")
    return selected, {
        "path": str(path), "file_sha256": digest_file(path), "rows": sum(seen.values()),
        "distinct_element_keys": len(seen), "duplicate_element_keys": sum(n > 1 for n in seen.values()),
        "excess_duplicate_rows": sum(n - 1 for n in seen.values() if n > 1), "shift_diagnostics": shifts,
        "manifest_recorded_path": record["path"], "manifest_path_relocated": str(path) != record["path"],
        "manifest_binding": "Filename, tissue, shape and processed state were checked. SHA-256 pins the local file. "
                            "The manifest's content digest algorithm was unavailable in the approved pool artifacts.",
    }


def check_counts(raw):
    require(len(raw) == len(COUNT_FIELDS) + 1, "Unexpected count projection arity")
    if any(not value or value.strip().lower() in ("na", "nan", "null") for value in raw):
        return "missing_indexed_values"
    try:
        canonical, mismatch, indexed_sites, samples = (float(value) for value in raw)
    except ValueError:
        return "invalid_indexed_values"
    if any(not math.isfinite(v) or v < 0 for v in (canonical, mismatch, indexed_sites, samples)):
        return "invalid_indexed_values"
    if not samples.is_integer():
        return "invalid_indexed_values"
    if canonical + mismatch == 0 or indexed_sites == 0 or samples == 0:
        return "zero_indexed_support"
    return "usable_indexed_values"


def coverage(kept, support, keys, ambiguous, selected, context):
    tally = kept.loc[kept.context.eq(context)].groupby(["development_fold", "pair_id"]).size()
    details = []
    shared = defaultdict(set)
    count_qc = defaultdict(list)
    for (fold, pair), n_rows in tally.items():
        status = []
        for arm in (1, 2):
            key = keys.get((pair, arm))
            records = selected.get(key, ())
            if key is None:
                result = "unassigned_g1_repeat"
            elif key in ambiguous:
                result = "ambiguous_g1_interval"
            elif len(records) > 1:
                result = "ambiguous_roni_duplicate"
            elif not records:
                result = "no_exact_element_row"
            else:
                result = check_counts(records[0])
                shared[key].add(pair)
                if result in ("usable_indexed_values", "zero_indexed_support"):
                    count_qc[key] = [float(value) for value in records[0]]
            status.append(result)
        details.append((fold, pair, int(n_rows), status))
    collisions = {element: sorted(pairs) for element, pairs in shared.items() if len(pairs) > 1}
    for pairs in collisions.values():
        ids = support.loc[pairs]
        require(ids.development_fold.nunique() == ids.linkage_group_id.nunique() == 1,
                "A shared pooled element links retained pairs across folds or G1 components")

    def summarize(ingroup):
        excluded_mapping = {"unassigned_g1_repeat", "ambiguous_g1_interval", "ambiguous_roni_duplicate", "no_exact_element_row"}
        return {
            "eligible_pairs": len(ingroup), "eligible_site_tissue_rows": sum(x[2] for x in ingroup),
            "arm_status": dict(Counter(status for x in ingroup for status in x[3])),
            "pairs_by_number_of_exact_unique_arms": dict(Counter(sum(s not in excluded_mapping for s in x[3])
                                                                 for x in ingroup)),
            "pairs_by_number_of_usable_arms": dict(Counter(x[3].count("usable_indexed_values") for x in ingroup)),
            "site_tissue_rows_with_two_usable_arms": sum(x[2] for x in ingroup if x[3] == ["usable_indexed_values"] * 2),
        }

    ranges = {}
    for i, name in enumerate((*COUNT_FIELDS, "nSample")):
        values = [x[i] for x in count_qc.values()]
        ranges[name] = {"finite_valid_elements": len(values), "minimum": min(values, default=None),
                        "maximum": max(values, default=None), "zero": sum(v == 0 for v in values),
                        "non_integer": sum(not v.is_integer() for v in values)}
    return {"overall": summarize(details), "matched_element_count_qc": ranges,
            "by_original_fold": {fold: summarize([x for x in details if x[0] == fold]) for fold in FOLDS},
            "retained_elements_used_by_multiple_pairs": collisions,
            "crossfold_shared_elements": 0,
            "missing_or_unusable_arm_ids": [
                {"pair_id": int(pair), "development_fold": int(fold), "arm": arm, "status": status}
                for fold, pair, _, statuses in details for arm, status in enumerate(statuses, 1)
                if status != "usable_indexed_values"
            ]}


def main(report):
    limits = {name: os.environ.get(name) for name in THREADS}
    require(sys.dont_write_bytecode and os.environ.get("TMPDIR") == "/tmp"
            and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and all(v == "1" for v in limits.values()),
            "Use Python -B, node-local scratch, one CPU thread per library, and empty CUDA visibility")
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    report["environment"] = {"python": sys.version, "numpy_threads": limits, "pyarrow": pa.__version__,
                             "cuda_visible_devices": ""}
    saved, manifest = source_data(report)
    kept, support = read_roster(report, saved)
    targets, ambiguous = arm_keys(saved, support, set(kept.pair_id), report)
    variants = {shift: variant_keys(targets, shift) for shift in SHIFTS}
    report["coverage_rule"] = "Report each retained pair that has a benchmark observation in the context once. "
    report["coverage_rule"] += "An arm needs an unambiguous exact element key and finite nonnegative indexed counts "
    report["coverage_rule"] += "with positive read denominator, indexed-site count and integral positive sample count."
    report["tissues"] = {}
    for context, named in CONTEXTS.items():
        selected, details = scan_tissue(named, manifest, variants)
        matched = coverage(kept, support, variants[(0, 0)], ambiguous, selected, context)
        report["tissues"][context] = {"source_tissue": named, "source_checks": details, **matched}


if __name__ == "__main__":
    wall, cpu = perf_counter(), process_time()
    receipt = {"status": "started", "script_sha256": digest_file(Path(__file__).resolve())}
    try:
        main(receipt)
        receipt["status"] = "completed"
    except Exception as error:
        receipt["status"], receipt["error"] = "blocked", f"{type(error).__name__}: {error}"
        raise
    finally:
        receipt["timing"] = {"wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu}
        print(json.dumps(receipt, indent=2, allow_nan=False), flush=True)
