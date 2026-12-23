"""Paired within-duplex estimates. No file access."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

MODELS = ("human", "AdarEdit")
KEYS = ["example_id", "context", "pair_id", "pair_local_key", "label"]
COLUMNS = KEYS + ["probability"]
SCHEMES = ("equal_duplex", "comparison_weighted")
SEED, DRAWS = 20260821, 5000
TOL = 1e-10


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def validate(x, context, expected):
    check(list(x.columns) == COLUMNS, "schema")
    check(not x.isna().any().any() and x.example_id.is_unique, "missing or duplicate")
    check(x.context.eq(context).all(), "wrong context")
    check(len(x) == expected["n"] and x.pair_id.nunique() == expected["clusters"], "coverage")
    check(set(x.label) == {0, 1} and int(x.label.sum()) == expected["positives"], "labels")
    check(pd.api.types.is_numeric_dtype(x.probability), "non-numeric probability")
    p = x.probability.to_numpy(float)
    check(np.isfinite(p).all() and x.probability.between(0, 1).all(), "probabilities")
    pooled = float(roc_auc_score(x.label, p))
    check(abs(pooled - expected["auroc"]) <= TOL, "pooled AUROC")
    return pooled


def match(a, b):
    """Validated tables only. Never use an inner join."""
    check(len(a) == len(b) and a.example_id.isin(b.example_id).all(), "example IDs")
    b = b.set_index("example_id", verify_integrity=True).loc[a.example_id].reset_index()
    for col in KEYS:
        check(np.array_equal(a[col], b[col]), "discordant " + col)
    return a[KEYS].assign(human=a.probability.to_numpy(), AdarEdit=b.probability.to_numpy())


def auc(y, scores):
    h = int(y.sum())
    comparisons = h * (len(y) - h)
    check(comparisons > 0, "single class")
    wins = rankdata(scores, method="average")[y == 1].sum() - h * (h + 1) / 2
    value = wins / comparisons
    check(0 <= value <= 1 and abs(value - roc_auc_score(y, scores)) < 1e-12,
          "independent AUROC check")
    return value


def summarize(x, context):
    """Each eligible duplex contributes one row, independent of its length."""
    groups = []
    hi_only = lo_only = hi = lo = excluded_hi = excluded_lo = 0
    for key, g in x.groupby("pair_id", sort=False, observed=True):
        y = g.label.to_numpy(int)
        h = int(y.sum())
        l = len(y) - h
        if l == 0:
            hi_only += 1
            excluded_hi += h
        elif h == 0:
            lo_only += 1
            excluded_lo += l
        else:
            hi += h
            lo += l
            groups.append((key, h*l, *(auc(y, g[m].to_numpy(float)) for m in MODELS)))
    check(groups, "no eligible duplexes")
    data = pd.DataFrame(groups, columns=["pair_id", "comparisons", *MODELS]).set_index("pair_id")
    check(len(groups) + hi_only + lo_only == x.pair_id.nunique(), "duplex totals")
    check(hi + excluded_hi == x.label.sum() and hi + lo + excluded_hi + excluded_lo == len(x),
          "site totals")
    counts = dict(context=context, sites=len(x), duplexes=x.pair_id.nunique(), eligible=len(groups),
                  high_only=hi_only, low_only=lo_only, included_high=hi, included_low=lo,
                  excluded_high=excluded_hi, excluded_low=excluded_lo,
                  comparisons=int(data.comparisons.sum()))
    return data, counts


def draws(k, n=DRAWS, seed=SEED):
    rng = np.random.default_rng(seed)
    w = np.ones((n+1, k), dtype=np.int32)
    for i in range(1, n+1):
        w[i] = np.bincount(rng.integers(k, size=k), minlength=k)
    check(np.all(w.sum(axis=1) == k), "resampling totals")
    return w


def estimate(groups, ids, w, scheme):
    check(scheme in SCHEMES, "weighting")
    index = pd.Index(ids).get_indexer(groups.index)
    check(np.all(index >= 0), "duplex outside union")
    # One contribution per draw of a duplex, even for comparison weighting.
    mass = w[:, index].astype(float)
    if scheme == SCHEMES[1]:
        mass *= groups.comparisons.to_numpy(float)
    totals = mass.sum(axis=1)
    check(np.all(totals > 0), "empty bootstrap denominator")
    scores = groups[list(MODELS)].to_numpy(float)
    paired = np.column_stack((scores, scores[:, 0] - scores[:, 1]))
    return mass @ paired / totals[:, None]


def row(scheme, context, z):
    check(np.isfinite(z).all() and np.all((z[:, :2] >= 0) & (z[:, :2] <= 1)), "bounds")
    check(np.max(np.abs(z[:, 0] - z[:, 1] - z[:, 2])) < 1e-12, "contrast sign")
    lo, hi = np.quantile(100 * z[1:, 2], [.025, .975], method="linear")
    return dict(weighting=scheme, context=context, ADARpro=z[0, 0], AdarEdit=z[0, 1],
                delta_pp=100*z[0, 2], lower95_pp=lo, upper95_pp=hi)


def compare(tables, union_size):
    check(len(tables) == 5 and "Combined" in tables, "five contexts")
    ids = np.unique(np.concatenate([x.pair_id.to_numpy() for x in tables.values()]))
    check(len(ids) == union_size, "union size")
    w = draws(len(ids))
    summaries, coverage = {}, []
    for t, x in tables.items():
        summaries[t], counts = summarize(x, t)
        coverage.append(counts)
    rows = []
    for scheme in SCHEMES:
        z = {t: estimate(g, ids, w, scheme) for t, g in summaries.items()}
        rows.extend(row(scheme, t, v) for t, v in z.items())
        rows.append(row(scheme, "mean5", np.mean(list(z.values()), axis=0)))
        rows.append(row(scheme, "mean4", np.mean([v for t, v in z.items() if t != "Combined"], axis=0)))
    return coverage, rows
