"""Feature definitions extracted by name for the benchmark pipelines."""
RMSK_COLUMNS = ["score", "milli_div", "milli_del", "milli_ins", "chromosome", "start", "end",
                "strand", "repeat_name", "repeat_class", "repeat_family", "rep_start", "rep_end",
                "rep_left", "repeat_id"]

RMSK_USECOLS = list(range(1, 8)) + list(range(9, 17))

def load_alu(path: Path) -> pd.DataFrame:
    t = pd.read_csv(path, sep="\t", header=None, usecols=RMSK_USECOLS, names=RMSK_COLUMNS,
                    compression="gzip",
                    dtype={"chromosome": "category", "strand": "category",
                           "repeat_name": "category", "repeat_class": "category",
                           "repeat_family": "category"})
    return t[(t["repeat_class"] == "SINE") & (t["repeat_family"] == "Alu")].copy()

def best_repeat(reps: pd.DataFrame, start: int, end: int):
    cand = reps[(reps["start"] < end) & (reps["end"] > start)]
    if cand.empty:
        return None, None
    overlap = np.minimum(cand["end"], end) - np.maximum(cand["start"], start)
    idx = overlap.idxmax()
    return reps.loc[idx], int(idx)

def interval_distance(start: np.ndarray, end: np.ndarray, left: int, right: int) -> np.ndarray:
    return np.maximum.reduce([start - right, left - end, np.zeros(len(start), dtype=int)])

def nearest(reps: pd.DataFrame, own_idx, strand, same: bool, start: int, end: int) -> float:
    cond = (reps["strand"] == strand) if same else (reps["strand"] != strand)
    alt = reps[cond & (reps.index != own_idx)]
    if alt.empty:
        return np.nan
    d = interval_distance(alt["start"].to_numpy(), alt["end"].to_numpy(), start, end)
    return float(np.min(d))
