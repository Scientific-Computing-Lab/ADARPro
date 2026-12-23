"""Reconstruct same- and different-duplex AUROCs from published aggregate tables."""
import argparse
import csv
import io
from fractions import Fraction as F
from pathlib import Path

TABLES = Path(__file__).resolve().parents[3] / "tables"
INPUTS = ("human.csv", "within_duplex_coverage.csv", "within_auc.csv")
SETS = ("Artery", "Brain", "Liver", "MuscleSkeletal", "Combined")
MODELS = {"AdarEdit": "AdarEdit", "ADARpro": "human"}
KINDS = ("within", "between", "pooled")
EPS2 = F(1, 10**6)
EPS = F(1, 10**12)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def unique(rows, **selector):
    matches = [r for r in rows if all(r[k] == v for k, v in selector.items())]
    require(len(matches) == 1, "missing or duplicate row " + str(selector))
    return matches[0]


def count(value):
    x = F(value)
    require(x.denominator == 1 and x >= 0, "invalid count")
    return int(x)


def partition(total, within, pooled_auc, within_auc):
    """Recover integers in half-credit units, retaining exact rational arithmetic."""
    require(0 < within < total, "empty comparison category")
    p, w = F(pooled_auc), F(within_auc)
    require(0 <= p <= 1 and 0 <= w <= 1, "AUROC out of range")
    n = dict(pooled=total, within=within, between=total-within)
    raw = dict(pooled=2*total*p, within=2*within*w)
    raw["between"] = raw["pooled"] - raw["within"]
    twice = {k: round(value) for k, value in raw.items()}
    deviation = {k: abs(raw[k] - twice[k]) for k in KINDS}
    require(max(deviation.values()) <= EPS2, "inconsistent half-win count")
    require(all(0 <= twice[k] <= 2*n[k] for k in KINDS), "impossible win count")
    require(twice["pooled"] == twice["within"] + twice["between"], "counts do not add up")
    auc = {k: F(twice[k], 2*n[k]) for k in KINDS}
    reconstructed = (within*auc["within"] + (total-within)*auc["between"]) / total
    require(reconstructed == auc["pooled"], "exact recomposition")
    require(abs(reconstructed-p) <= EPS and abs(w-auc["within"]) <= EPS, "source precision")
    require(abs((total*p-within*w)/(total-within) - auc["between"]) <= EPS, "direct formula")
    return auc, twice, deviation, abs(reconstructed-p)


def analyse(tables):
    cov = tables["within_duplex_coverage.csv"]
    require(sorted(r["context"] for r in cov) == sorted(SETS), "coverage roster")
    out, diagnostics = {}, []
    for t in SETS:
        c = {k: count(v) for k,v in unique(cov, context=t).items() if k != "context"}
        high = c["included_high"] + c["excluded_high"]
        low = c["included_low"] + c["excluded_low"]
        require(c["sites"] == high+low and c["duplexes"] == c["eligible"]+c["high_only"]+c["low_only"],
                t+" coverage totals")
        for side, opposite in (("high","low"), ("low","high")):
            require(c[side+"_only"] <= c["excluded_"+side] and
                    (c[side+"_only"] == 0) == (c["excluded_"+side] == 0), t+" single-class totals")
            require(0 < c["eligible"] <= c["included_"+side] <= c["comparisons"] <=
                    c["included_"+side]*c["included_"+opposite], t+" mixed-class totals")
        total, within = high*low, c["comparisons"]
        weighted = unique(tables["within_auc.csv"], context=t, weighting="comparison_weighted")
        counts = {"within":within, "between":total-within, "pooled":total}
        rows = {k:dict(comparisons=n, share_pct=F(100*n,total)) for k,n in counts.items()}
        for model, key in MODELS.items():
            r = unique(tables["human.csv"], context=t, model=key)
            require((count(r["n"]),count(r["clusters"]),count(r["positives"])) ==
                    (c["sites"],c["duplexes"],high), t+" inconsistent model coverage")
            values, wins, dev, error = partition(total, within, r["auroc"], weighted[model])
            diagnostics.append(dict(context=t, model=model, recomposition_abs_error=float(error),
                                    twice_wins_residual={k:float(v) for k,v in dev.items()}))
            for k in KINDS:
                rows[k][model+"_twice_wins"] = wins[k]
                rows[k][model+"_auc"] = values[k]
                rows[k][model+"_ranking_error_pct"] = 100*(1-values[k])
        for k in KINDS:
            rows[k]["gain_pp"] = 100*(rows[k]["ADARpro_auc"]-rows[k]["AdarEdit_auc"])
        require(abs(rows["within"]["gain_pp"] - F(weighted["delta_pp"])) <= EPS, t+" weighted contrast")
        out[t] = rows

    # Means average the dataset-specific rates. Summing counts would duplicate observations.
    for name, members in [("mean5", SETS), ("mean4", SETS[:-1])]:
        out[name] = {}
        for k in KINDS:
            out[name][k] = {col:sum(out[t][k][col] for t in members)/len(members)
                            for col in out[SETS[0]][k] if col != "comparisons" and not col.endswith("_twice_wins")}
        ref = unique(tables["within_auc.csv"], context=name, weighting="comparison_weighted")
        for model, key in MODELS.items():
            require(abs(out[name]["within"][model+"_auc"]-F(ref[model])) <= EPS, "within mean")
            if name == "mean5":
                old = unique(tables["human.csv"], context="mean", model=key)
                require(abs(out[name]["pooled"][model+"_auc"]-F(old["auroc"])) <= EPS, "pooled mean")
    gaps = {t:{m+"_gap_pp":100*(r["within"][m+"_auc"]-r["between"][m+"_auc"]) for m in MODELS}
            for t,r in out.items()}
    return out, gaps, diagnostics


def render(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: float(v) if isinstance(v, F) else v for k, v in row.items()})
    return stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify both published tables (default).")
    mode.add_argument("--output-dir", type=Path, help="Write fresh CSV files to this directory.")
    args = parser.parse_args()
    tables = {}
    for name in INPUTS:
        with (TABLES / name).open(newline="") as stream:
            tables[name] = list(csv.DictReader(stream))
    out, gaps, checks = analyse(tables)
    rows = [dict(context=t, comparison=k, **parts[k]) for t, parts in out.items() for k in KINDS]
    require(len(rows) == 21 and len(checks) == 10, "output shape")
    exports = {
        "duplex_decomposition.csv": render(rows),
        "duplex_gaps.csv": render([dict(context=t, **g) for t, g in gaps.items()]),
    }
    if args.output_dir is None:
        for name, text in exports.items():
            require((TABLES / name).read_text() == text, "Stale " + name)
        print("Verified both tables for ten model and dataset combinations.")
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name in exports:
            require(not (args.output_dir / name).exists(), "Refusing to overwrite " + name)
        for name, text in exports.items():
            with (args.output_dir / name).open("x", newline="") as stream:
                stream.write(text)


if __name__ == "__main__":
    main()
