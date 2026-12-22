"""Construct the graph representation and attach network inputs."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from adarpro.models import e5_store
from adarpro.models.arch_spec import (
    MOTIF_FEATURES,
    MOTIF_SLOTS,
    MOTIF_TYPES,
    N_LEGACY_NODE_COLUMNS,
    PYG_FORBIDDEN_SUBSTRINGS,
    ArchSpec,
    as_spec,
    dict_sha256,
)
from adarpro.models.baseline_oof import build_graphs


E5_STORE_HELPER_SHA256 = "068614be7c2de5c56deceeae6878851a59f562c3b67aa164bd1648789aa88ac4"
END_ORDER = ("target_outer", "target_inner", "partner_outer", "partner_inner")
BASE_ONE_HOT = {"A": 0, "G": 1, "C": 2, "U": 3, "T": 3, "N": 4}       # == gnnadar BASE_MAP column order
LEGACY_GRAPH_KEYS_LABELLED = {"x", "edge_index", "y"}
LEGACY_GRAPH_KEYS_RAW = LEGACY_GRAPH_KEYS_LABELLED | {"ordinal_label", "editing_fraction", "binary_mask",
                                                      "binary_label"}
ROLES = ("labelled", "raw")
M2_KIND_STAT = {"paired": "m2_paired", "mismatch": "m2_mismatch_anchored", "blank": "m2_unpaired_blank"}


class StoreKeyMiss(RuntimeError):
    """K4: a row whose window / site / pair key is not in the store (hard failure, never a fallback)."""


# ------------------------------------------------------------------------------------------------------- gap shuffle
GAP_SHUFFLE_RULE = ("domain D = the tissue's development pair_ids in ascending order; order = D sorted by "
                    "sha256('s16-gap-shuffle:<seed>:<tissue>:<pair_id>') hex; donor(D[k]) = order[k]; a row's gap "
                    "tensors carry gap_log1p(donor(pair_id))")


def gap_shuffle_domain(tissue: str, *tables) -> dict:
    """The fixed permutation domain of the shuffled-gap control: every pair_id of `tissue` in the given development
    tables (multitask_oof.run passes its canonical AND raw tables).  Every table must be that tissue's rows only."""
    ids: set = set()
    for table in tables:
        contexts = set(table["context"].unique())
        if contexts != {tissue}:
            raise ValueError(f"gap-shuffle domain for {tissue!r}: table has contexts {sorted(contexts)}")
        ids |= {int(p) for p in table["pair_id"].tolist()}
    if not ids:
        raise ValueError("empty gap-shuffle domain")
    return {"tissue": str(tissue), "pair_ids": tuple(sorted(ids))}


def _shuffle_key(seed: int, tissue: str, pair_id: int) -> str:
    return hashlib.sha256(f"s16-gap-shuffle:{int(seed)}:{tissue}:{int(pair_id)}".encode()).hexdigest()


def gap_permutation(seed: int, tissue: str, pair_ids) -> dict:
    """{pair_id: donor pair_id} — GAP_SHUFFLE_RULE; a bijection on the domain (fixed points allowed and counted).
    Pure hashlib + sorting: no RNG stream, so it is identical on every host and library version."""
    domain = sorted(int(p) for p in pair_ids)
    if len(set(domain)) != len(domain) or not domain:
        raise ValueError("gap-shuffle domain must be non-empty and unique")
    order = sorted(domain, key=lambda p: _shuffle_key(seed, tissue, p))
    return dict(zip(domain, order))


def _ids_sha256(values) -> str:
    return hashlib.sha256(json.dumps([int(v) for v in values], separators=(",", ":")).encode()).hexdigest()


def gap_shuffle_record(spec, domain: dict) -> dict:
    """What a shuffled-gap fold records in config.json: seed, tissue, rule, domain + permutation hashes, fixed points
    and the full permutation [[pair_id, donor], ...] (auditable without re-running)."""
    spec = as_spec(spec)
    if spec.gap_shuffle_seed is None:
        raise ValueError("spec has no gap_shuffle_seed")
    perm = gap_permutation(spec.gap_shuffle_seed, domain["tissue"], domain["pair_ids"])
    pairs = list(perm.items())
    return {"seed": spec.gap_shuffle_seed, "tissue": domain["tissue"], "rule": GAP_SHUFFLE_RULE,
            "n_pairs": len(pairs), "domain_sha256": _ids_sha256(perm),
            "permutation_sha256": _ids_sha256([v for kv in pairs for v in kv]),
            "fixed_points": [p for p, d in pairs if p == d], "permutation": [[p, d] for p, d in pairs]}


def graph_cache_key(spec) -> str:
    """Key for re-using a built graph list across members (the locked-test scorer): the input signature PLUS, named
    explicitly, the head-scalar names (order) and the gap-context columns (+ the gap shuffle).  The E4 scorer keyed on
    input_signature_sha256 alone, whose graph_tensors carry only the head-scalar COUNT, so two members with different
    head scalars of the same count would have shared one graph list (carried item (d))."""
    spec = as_spec(spec)
    return dict_sha256({"input_signature": spec.input_signature(), "head_scalars": list(spec.head_scalars),
                        "gap_context_columns": spec.gap_context_columns(),
                        "gap_shuffle_seed": spec.gap_shuffle_seed})


def content_hash(sequence: str, structure: str, local_position) -> str:
    """K1 window key H (the E5 store convention, manifest conventions.keys)."""
    return hashlib.sha256(f"{sequence}\t{structure}\t{int(local_position)}".encode()).hexdigest()


def _helper_guard() -> None:
    path = Path(e5_store.__file__)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != E5_STORE_HELPER_SHA256:
        raise RuntimeError(f"{path}: sha256 {digest} != the pinned E5 helper {E5_STORE_HELPER_SHA256} (protocol)")


# ------------------------------------------------------------------------------------------------------- store needs
def store_needs(spec: ArchSpec) -> frozenset:
    """Which store parts a spec reads.  Window-only specs never touch site / pair keys (guide-deployable)."""
    spec = as_spec(spec)
    needs = set()
    if not spec.new_flags_on():
        return frozenset()
    needs.add("window")
    if spec.m3_node_pp or spec.cnn_pp_channels:
        needs.add("fold_nodes")
    if spec.m5w:
        needs.add("window_dist")
    if spec.m3_edge_bpp:
        needs.add("edges")
    if spec.motif or spec.cnn_partner_v2:
        needs.add("motif")
    if spec.head_scalars:
        needs.add("head")
    if spec.m5 or spec.competition:
        needs.add("site")
    if spec.m5:
        needs.add("ends")
    if spec.gap_route != "none" or spec.competition:
        needs.update({"site", "pair"})
    return frozenset(needs)


ALL_NEEDS = frozenset({"window", "fold_nodes", "window_dist", "edges", "motif", "head", "site", "ends", "pair",
                       "test_keys"})


def _list_column(table: pa.Table, name: str) -> tuple[np.ndarray, np.ndarray]:
    array = table.column(name).combine_chunks()
    if array.null_count:
        raise RuntimeError(f"store list column {name} has nulls")
    offsets = array.offsets.to_numpy().astype(np.int64)
    values = array.values.to_numpy(zero_copy_only=False)
    if array.values.null_count:
        raise RuntimeError(f"store list column {name} has null items")
    return offsets, values


class FeatureStore:
    """A verified E5 store (protocol), loaded once per job, read-only, label-free by construction (S3:
    the store holds no label column; only the listed columns are parsed)."""

    def __init__(self, store_dir, feature_version: str, needs=ALL_NEEDS):
        started = time.time()
        _helper_guard()
        self.dir = Path(store_dir)
        self.feature_version = str(feature_version)
        manifest = e5_store.verify_store(self.dir, self.feature_version)
        self.manifest = manifest
        self.file_sha = {name: manifest["tables"][name]["sha256"] for name in e5_store.DATA_FILES}
        self.needs = frozenset(needs) | {"window"}
        unknown = self.needs - ALL_NEEDS
        if unknown:
            raise ValueError(f"unknown store needs {sorted(unknown)}")
        self._load()
        self.load_seconds = time.time() - started

    @classmethod
    def open(cls, feature_root, spec: ArchSpec, extra_needs=()) -> "FeatureStore":
        spec = as_spec(spec)
        if not spec.consumes_store():
            raise ValueError("this spec consumes no E5 store")
        return cls(Path(feature_root) / spec.feature_version, spec.feature_version,
                   store_needs(spec) | frozenset(extra_needs))

    def _read(self, name: str, columns: list[str]) -> pa.Table:
        data = (self.dir / name).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != self.file_sha[name]:
            raise e5_store.StoreMismatch(f"{name}: bytes read ({digest}) != verified sha256 {self.file_sha[name]}")
        schema = pq.read_schema(pa.BufferReader(data))
        missing = [c for c in columns if c not in schema.names]
        if missing:
            raise RuntimeError(f"{name}: missing columns {missing}")
        if any("label" in c for c in columns):
            raise RuntimeError("the builder never reads a label column (S3)")
        return pq.read_table(pa.BufferReader(data), columns=columns)

    def _load(self) -> None:
        needs = self.needs
        crop_columns = ["H", "sequence", "structure", "local_position", "n_nodes", "has_linker", "crop_linker_lo",
                        "crop_linker_hi"]
        if "motif" in needs:
            crop_columns += ["mp_type_m1", "mp_pair_m1", "mp_type_0", "mp_pair_0", "mp_type_p1", "mp_pair_p1",
                             "opp_m1", "opp_0", "opp_p1"]
        if "head" in needs:
            crop_columns += ["inv_ensemble_free_energy", "inv_mean_ensemble_entropy", "inv_target_entropy",
                             "inv_target_pair_prob"]
        crops = self._read("crops.parquet", crop_columns)
        self.crop_H = crops.column("H").to_pylist()
        self.h_row = {h: i for i, h in enumerate(self.crop_H)}
        if len(self.h_row) != len(self.crop_H):
            raise RuntimeError("crops.parquet: duplicate H")
        self.crop_sequence = crops.column("sequence").to_pylist()
        self.crop_structure = crops.column("structure").to_pylist()
        self.crop_local_position = crops.column("local_position").to_numpy()
        self.crop_n_nodes = crops.column("n_nodes").to_numpy()
        self.crop_has_linker = crops.column("has_linker").to_numpy(zero_copy_only=False)
        self.crop_linker = (crops.column("crop_linker_lo").to_numpy(), crops.column("crop_linker_hi").to_numpy())
        if "motif" in needs:
            self.motif_type = [crops.column(f"mp_type_{s}").to_pylist() for s in ("m1", "0", "p1")]
            self.motif_pair = [crops.column(f"mp_pair_{s}").to_pylist() for s in ("m1", "0", "p1")]
            self.motif_opp = np.stack([crops.column(f"opp_{s}").to_numpy() for s in ("m1", "0", "p1")], axis=1)
        if "head" in needs:
            self.head = {c: crops.column(c).to_numpy() for c in ("inv_ensemble_free_energy",
                                                                 "inv_mean_ensemble_entropy", "inv_target_entropy",
                                                                 "inv_target_pair_prob")}
        del crops
        node_columns = (["pp", "ent"] if "fold_nodes" in needs else []) + (
            ["d_crop_end", "d_crop_linker"] if "window_dist" in needs else [])
        self.nodes = {}
        if node_columns:
            nodes = self._read("nodes.parquet", ["H"] + node_columns)
            if nodes.column("H").to_pylist() != self.crop_H:
                raise RuntimeError("nodes.parquet row order differs from crops.parquet")
            for c in node_columns:
                self.nodes[c] = _list_column(nodes, c)
            del nodes
        if "edges" in needs:
            edges = self._read("edges.parquet", ["H", "pair_i", "pair_j", "pair_bpp"])
            if edges.column("H").to_pylist() != self.crop_H:
                raise RuntimeError("edges.parquet row order differs from crops.parquet")
            self.edges = {c: _list_column(edges, c) for c in ("pair_i", "pair_j", "pair_bpp")}
            del edges
        if "site" in needs:
            cross = self._read("crosswalk.parquet", ["pair_id", "H", "crop_uid"])
            keys = list(zip(cross.column("pair_id").to_pylist(), cross.column("H").to_pylist()))
            self.crosswalk = dict(zip(keys, cross.column("crop_uid").to_pylist()))
            if len(self.crosswalk) != len(keys):
                raise RuntimeError("crosswalk.parquet: (pair_id, H) is not unique")
            site_columns = ["crop_uid", "pair_id", "H", "parent_local_position", "comp_target_same",
                            "comp_partner_same", "node_seg", "d_parent_linker", "d_parent_end"]
            sites = self._read("sites.parquet", site_columns)
            self.site_uid = sites.column("crop_uid").to_pylist()
            self.uid_row = {u: i for i, u in enumerate(self.site_uid)}
            if len(self.uid_row) != len(self.site_uid):
                raise RuntimeError("sites.parquet: duplicate crop_uid")
            self.site_pair = sites.column("pair_id").to_numpy()
            self.site_H = sites.column("H").to_pylist()
            self.site_ppos = sites.column("parent_local_position").to_numpy()
            self.site_comp = (sites.column("comp_target_same").to_numpy(),
                              sites.column("comp_partner_same").to_numpy())
            self.site_lists = {c: _list_column(sites, c) for c in ("node_seg", "d_parent_linker", "d_parent_end")}
            del sites
        if "ends" in needs:
            ends = self._read("ends.parquet", ["crop_uid", "end", "present", "crop_pos", "n_loops_beyond",
                                               "has_loop_beyond", "nearest_loop_dist", "nearest_loop_size"])
            uids = ends.column("crop_uid").to_pylist()
            names = ends.column("end").to_pylist()
            if len(uids) != 4 * len(self.site_uid) or uids[::4] != self.site_uid or any(
                    uids[4 * k + j] != uids[4 * k] for k in range(len(self.site_uid)) for j in (1, 2, 3)):
                raise RuntimeError("ends.parquet is not 4 consecutive rows per site in sites.parquet order")
            if names != list(END_ORDER) * len(self.site_uid):
                raise RuntimeError(f"ends.parquet end order is not {END_ORDER} for every site")
            self.ends = {c: ends.column(c).to_numpy(zero_copy_only=False).reshape(-1, 4)
                         for c in ("present", "crop_pos", "n_loops_beyond", "has_loop_beyond", "nearest_loop_dist",
                                   "nearest_loop_size")}
            del ends
        if "pair" in needs:
            pairs = self._read("pairs.parquet", ["pair_id", "gap_bp", "gap_log1p", "comp_either_same",
                                                 "comp_both_same", "comp_between_n"])
            ids = pairs.column("pair_id").to_pylist()
            self.pair_row = {p: i for i, p in enumerate(ids)}
            if len(self.pair_row) != len(ids):
                raise RuntimeError("pairs.parquet: duplicate pair_id")
            self.pair = {c: pairs.column(c).to_numpy() for c in ("gap_bp", "gap_log1p", "comp_either_same",
                                                                 "comp_both_same", "comp_between_n")}
            del pairs
        if "test_keys" in needs:
            tk = self._read("test_keys.parquet", ["tissue", "row_in_ctx", "pair_id", "crop_uid", "H"])
            self.test_keys = {}
            for tissue, row, pid, uid, h in zip(*(tk.column(c).to_pylist() for c in
                                                  ("tissue", "row_in_ctx", "pair_id", "crop_uid", "H"))):
                self.test_keys[(tissue, int(row))] = (int(pid), uid, h)
            self.test_rows_per_tissue = {}
            for tissue, _ in self.test_keys:
                self.test_rows_per_tissue[tissue] = self.test_rows_per_tissue.get(tissue, 0) + 1

    def node_slice(self, column: str, row: int) -> np.ndarray:
        offsets, values = self.nodes[column]
        return values[offsets[row]:offsets[row + 1]]

    def site_slice(self, column: str, row: int) -> np.ndarray:
        offsets, values = self.site_lists[column]
        return values[offsets[row]:offsets[row + 1]]

    def edge_slices(self, row: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        out = []
        for column in ("pair_i", "pair_j", "pair_bpp"):
            offsets, values = self.edges[column]
            out.append(values[offsets[row]:offsets[row + 1]])
        return tuple(out)


# ------------------------------------------------------------------------------------------------------- keys
def resolve_keys(table, store: FeatureStore, spec: ArchSpec, *, test_tissue: str | None = None) -> dict:
    """K1-K4 key resolution for every row (100% hit or StoreKeyMiss).  Returns per-row store row indices."""
    needs = store_needs(spec)
    missing_needs = needs - store.needs
    if missing_needs:
        raise RuntimeError(f"store was opened without {sorted(missing_needs)}")
    sequences = table["sequence"].tolist()
    structures = table["structure"].tolist()
    positions = [int(v) for v in table["local_position"].tolist()]
    hashes = [content_hash(s, t, p) for s, t, p in zip(sequences, structures, positions)]
    window_rows = [store.h_row.get(h) for h in hashes]
    misses = [i for i, r in enumerate(window_rows) if r is None]
    if misses:
        raise StoreKeyMiss(f"K4: {len(misses)} of {len(hashes)} rows have no window H in store "
                           f"{store.feature_version[:12]} (first rows {misses[:5]})")
    bad = [i for i, r in enumerate(window_rows) if store.crop_sequence[r] != sequences[i]
           or store.crop_structure[r] != structures[i] or int(store.crop_local_position[r]) != positions[i]]
    if bad:
        raise StoreKeyMiss(f"K1 guard: {len(bad)} rows hit an H whose stored strings differ (first {bad[:5]})")
    keys = {"H": hashes, "window_row": np.asarray(window_rows, dtype=np.int64), "n_rows": len(hashes)}
    if test_tissue is not None:
        _check_test_keys(table, store, test_tissue, hashes)
    if "site" in needs or "pair" in needs:
        pair_ids = [int(v) for v in table["pair_id"].tolist()]
        uids = [store.crosswalk.get((p, h)) for p, h in zip(pair_ids, hashes)]
        misses = [i for i, u in enumerate(uids) if u is None]
        if misses:
            raise StoreKeyMiss(f"K4: {len(misses)} of {len(uids)} rows have no (pair_id, H) in the crosswalk "
                               f"(first rows {misses[:5]})")
        site_rows = np.asarray([store.uid_row[u] for u in uids], dtype=np.int64)
        if any(store.site_H[r] != h or int(store.site_pair[r]) != p for r, h, p in zip(site_rows, hashes, pair_ids)):
            raise StoreKeyMiss("K2 guard: a crosswalk crop_uid points at a site with another H / pair_id")
        if "parent_local_position" in table.columns:   # dev rows carry their own crop_uid (K2 assert)
            own = [f"{p}:{int(q)}" for p, q in zip(pair_ids, table["parent_local_position"].tolist())]
            wrong = [i for i, (u, o) in enumerate(zip(uids, own)) if u != o]
            if wrong:
                raise StoreKeyMiss(f"K2: {len(wrong)} dev rows map to a crop_uid other than their own "
                                   f"pair_id:parent_local_position (first {wrong[:5]})")
        keys.update(pair_id=pair_ids, crop_uid=uids, site_row=site_rows)
        pair_rows = [store.pair_row.get(p) for p in pair_ids] if "pair" in needs else None
        if pair_rows is not None:
            misses = [i for i, r in enumerate(pair_rows) if r is None]
            if misses:
                raise StoreKeyMiss(f"K4/K3: {len(misses)} rows have no pair_id in pairs.parquet")
            pair_rows = np.asarray(pair_rows, dtype=np.int64)
            if {"start2", "end1"} <= set(table.columns):   # dev rows carry the coordinates: gap = start2 - end1
                gap = table["start2"].to_numpy(dtype=np.int64) - table["end1"].to_numpy(dtype=np.int64)
                if not np.array_equal(gap, store.pair["gap_bp"][pair_rows]):
                    raise StoreKeyMiss("K3 guard: row start2 - end1 differs from the store's pair gap_bp")
            keys["pair_row"] = pair_rows
    return keys


def _check_test_keys(table, store: FeatureStore, tissue: str, hashes: list) -> None:
    """Locked-test rows: (tissue, row_in_ctx) -> (pair_id, crop_uid, H) from C1a (store test_keys) must agree with the
    content key, and the table must be exactly C1a's rows for the tissue (row-count check)."""
    if "test_keys" not in store.needs:
        raise RuntimeError("test rows need a store opened with test_keys")
    if "row_in_ctx" not in table.columns:
        raise RuntimeError("test rows need row_in_ctx (the row's position in test_short_refold/<tissue>.parquet)")
    rows = [int(v) for v in table["row_in_ctx"].tolist()]
    expected = store.test_rows_per_tissue.get(tissue)
    if expected is None or len(rows) != expected or sorted(rows) != list(range(expected)):
        raise StoreKeyMiss(f"test {tissue}: {len(rows)} rows vs {expected} C1a rows (row_in_ctx must be 0..n-1)")
    if "site" not in store.needs:
        raise RuntimeError("the test-key check needs the crosswalk (open the store with 'site')")
    pair_ids = [int(v) for v in table["pair_id"].tolist()]
    bad = []
    for i, (row, h, pid) in enumerate(zip(rows, hashes, pair_ids)):
        key = store.test_keys[(tissue, row)]
        if key[0] != pid or key[2] != h or key[1] != store.crosswalk.get((pid, h)):
            bad.append(i)
    if bad:
        raise StoreKeyMiss(f"test {tissue}: {len(bad)} rows disagree with C1a (tissue, row_in_ctx) keys "
                           f"(first {bad[:5]})")


# ------------------------------------------------------------------------------------------------------- windows
def _partners(structure: str) -> np.ndarray:
    """The 76d3583 local_window pairing rule (an unmatched ')' is ignored)."""
    partners = np.full(len(structure), -1, dtype=np.int64)
    stack = []
    for index, symbol in enumerate(structure):
        if symbol == "(":
            stack.append(index)
        elif symbol == ")" and stack:
            partner = stack.pop()
            partners[index] = partner
            partners[partner] = index
    return partners


def local_window_v2(sequence: str, structure: str, target: int, radius: int, *, partner_anchor: int | None = None,
                    pp: np.ndarray | None = None, ent: np.ndarray | None = None) -> torch.Tensor:
    """The 76d3583 ``local_window`` (12 channels, same values), vectorised, with two s16 options:

    * M2 (``partner_anchor``): for an UNPAIRED target, the partner strand is anchored at the given opposite base (the
      store's opp_0, defined only for symmetric-internal-loop 'mismatch' targets, protocol); paired targets keep their
      structure partner, other unpaired targets keep the blank partner strand.
    * M2b (``pp`` / ``ent``): 4 more channels t_pair_prob, t_pos_entropy, p_pair_prob, p_pos_entropy = the raw pp /
      positional entropy of the target-strand / partner-strand letter at each window position (0 off the crop; the
      caller passes 0 on linker letters).
    With neither option the output equals ``multitask_oof.local_window`` bitwise (tests/s16_e4 checks every row)."""
    base_index = {"A": 0, "G": 1, "C": 2, "T": 3, "U": 3, "N": 4}
    n = len(sequence)
    width = 2 * radius + 1
    extra = pp is not None
    if extra != (ent is not None):
        raise ValueError("M2b needs both pp and ent")
    if extra and (len(pp) != n or len(ent) != n):
        raise ValueError("pp / ent length differs from the sequence")
    values = np.zeros((16 if extra else 12, width), dtype=np.float32)
    values[4, :] = 1.0
    values[10, :] = 1.0
    partners = _partners(structure)
    target_partner = int(partners[target])
    if partner_anchor is not None and target_partner < 0:
        target_partner = int(partner_anchor)
    codes = np.array([base_index.get(ch.upper(), 4) for ch in sequence], dtype=np.int64)
    paired = np.array([ch in "()" for ch in structure], dtype=np.float32)
    offsets = np.arange(-radius, radius + 1)
    sides = (target + offsets, target_partner - offsets if target_partner >= 0 else np.full(width, -1))
    for side, (channel_offset, source) in enumerate(zip((0, 6), sides)):
        inside = (source >= 0) & (source < n)
        columns = np.flatnonzero(inside)
        letters = source[inside]
        values[channel_offset + 4, columns] = 0.0
        values[channel_offset + codes[letters], columns] = 1.0
        values[channel_offset + 5, columns] = paired[letters]
        if extra:
            values[12 + 2 * side, columns] = pp[letters]
            values[13 + 2 * side, columns] = ent[letters]
    return torch.from_numpy(values[None])


# ------------------------------------------------------------------------------------------------------- motif
def motif_tensor(sequence: str, target: int, types: list, opposites: list, pairs: list) -> torch.Tensor:
    """M1 [1, 6, 17]: slots t-1, t, t+1, opp(t-1), opp(t), opp(t+1); each = 5-letter one-hot (A, G, C, U, N; T -> U)
    + present flag + the slot's motif-type one-hot (the store's P1m types, gate G1).  The own-letter slot and its
    opposite slot carry the same type.  Cross-checks the store's 'b:o' pair strings against the sequence."""
    n = len(sequence)
    out = torch.zeros((1, MOTIF_SLOTS, MOTIF_FEATURES), dtype=torch.float32)
    for k, position in enumerate((target - 1, target, target + 1)):
        kind = types[k]
        if kind not in MOTIF_TYPES:
            raise RuntimeError(f"motif type {kind!r} not in {MOTIF_TYPES}")
        own = sequence[position].upper() if 0 <= position < n else None
        opposite = int(opposites[k])
        if opposite >= n:
            raise RuntimeError("opposite base outside the crop")
        opp = sequence[opposite].upper() if opposite >= 0 else None
        if opp == "N":
            raise RuntimeError("an opposite base on a linker letter (the store relabels it 'linker' with no base)")
        if (kind == "edge") != (own is None):
            raise RuntimeError(f"motif type {kind!r} disagrees with the letter being off the crop ({own is None})")
        stored = pairs[k]
        if stored != f"{own or '-'}:{opp or '-'}":
            raise RuntimeError(f"store motif pair {stored!r} != sequence letters {own or '-'}:{opp or '-'}")
        for slot, base in ((k, own), (k + 3, opp)):
            if base is not None:
                out[0, slot, BASE_ONE_HOT[base]] = 1.0
                out[0, slot, 5] = 1.0
            out[0, slot, 6 + MOTIF_TYPES.index(kind)] = 1.0
    return out


# ------------------------------------------------------------------------------------------------------- builder
def build_graph_set(table, *, role: str, spec, baseline, store: FeatureStore | None = None,
                    test_tissue: str | None = None, report: dict | None = None,
                    gap_shuffle_domain: dict | None = None) -> list:
    """Build the graphs of `table` for `spec` (a legacy mode, an s16 arm label or an ArchSpec).

    role 'labelled': y = row.label (canonical / validation; locked-test callers pass a label-free table with label 0);
    role 'raw': y = 0 and the 4 training targets from editing_index (make_training_graphs).
    Flags off: exactly the 76d3583 graphs (the legacy functions themselves).  Flags on: the legacy graphs plus the
    module tensors of spec.input_signature(), from `store` (verified, feature_version == spec.feature_version).
    gap_shuffle_domain: required iff spec.gap_shuffle_seed is set (``gap_shuffle_domain(context, canonical, raw)``)."""
    from adarpro.models import multitask_oof as mt   # lazy: multitask_oof imports this module

    spec = as_spec(spec)
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    if spec.gap_shuffle_seed is None and gap_shuffle_domain is not None:
        raise ValueError("a gap-shuffle domain was given for a spec without gap_shuffle_seed")
    if spec.gap_shuffle_seed is not None:
        if test_tissue is not None:
            raise ValueError("the shuffled-gap control is development-only: locked-test rows are refused")
        if gap_shuffle_domain is None:
            raise ValueError("a shuffled-gap spec needs gap_shuffle_domain (graph_builder.gap_shuffle_domain(context, "
                             "canonical, raw)); there is no unshuffled fallback")
    v2_window = spec.use_local and (spec.cnn_partner_v2 or spec.cnn_pp_channels)
    if role == "labelled":
        graphs = build_graphs(table, baseline)
        if spec.use_local and not v2_window:
            mt.attach_local_windows(graphs, table, shifted=spec.shifted_local, radius=spec.local_radius)
    else:
        graphs = mt.make_training_graphs(
            table, baseline, include_local=spec.use_local and not v2_window,
            shifted_local=spec.shifted_local, radius=spec.local_radius,
        )
    if not spec.new_flags_on():
        if store is not None:
            raise ValueError("a store was given for a spec with no s16 module")
        return graphs
    if store is None:
        raise ValueError(f"spec consumes the E5 store (feature_version {spec.feature_version}); no store given")
    if store.feature_version != spec.feature_version:
        raise e5_store.StoreMismatch(f"store {store.feature_version} != spec feature_version {spec.feature_version}")
    started = time.time()
    keys = resolve_keys(table, store, spec, test_tissue=test_tissue)
    shuffle_stats = {}
    if spec.gap_shuffle_seed is not None:
        shuffle_stats = _apply_gap_shuffle(table, spec, store, keys, gap_shuffle_domain)
    stats = _attach_modules(graphs, table, spec, store, keys, role)
    stats.update(shuffle_stats)
    stats.update(rows=len(graphs), role=role, seconds=round(time.time() - started, 2),
                 feature_version=store.feature_version)
    if report is not None:
        report.update(stats)
    return graphs


def _apply_gap_shuffle(table, spec: ArchSpec, store: FeatureStore, keys: dict, domain: dict) -> dict:
    """keys['gap_pair_row'] = the store pair row of each row's DONOR pair (the gap source); keys['pair_row'] (the row's
    own pair: K3 guard, competition) is untouched.  Any row outside the domain is a hard failure."""
    tissue = domain["tissue"]
    contexts = set(table["context"].unique())
    if contexts != {tissue}:
        raise ValueError(f"shuffled-gap build: table contexts {sorted(contexts)} != the domain tissue {tissue!r}")
    perm = gap_permutation(spec.gap_shuffle_seed, tissue, domain["pair_ids"])
    pair_ids = keys["pair_id"]
    outside = [i for i, p in enumerate(pair_ids) if p not in perm]
    if outside:
        raise StoreKeyMiss(f"shuffled gap: {len(outside)} rows have a pair_id outside the {tissue} domain "
                           f"(first rows {outside[:5]})")
    donors = [perm[p] for p in pair_ids]
    rows = [store.pair_row.get(d) for d in donors]
    if any(r is None for r in rows):
        raise StoreKeyMiss("shuffled gap: a donor pair_id is not in pairs.parquet")
    keys["gap_pair_row"] = np.asarray(rows, dtype=np.int64)
    flat = [v for kv in perm.items() for v in kv]
    return {"gap_shuffle_seed": spec.gap_shuffle_seed, "gap_shuffle_tissue": tissue,
            "gap_shuffle_domain_pairs": len(perm), "gap_shuffle_permutation_sha256": _ids_sha256(flat),
            "gap_shuffle_fixed_points": sum(1 for p, d in perm.items() if p == d),
            "gap_shuffle_rows_own_pair": sum(1 for p, d in zip(pair_ids, donors) if p == d)}


_PICTURE_CACHE: dict = {}


def picture_bank(name: str):
    """I8 C: (memory-mapped packed pictures of one file, {'pair:pos' -> site_index}).  Directory = $C_PICTURE_DIR
    (default: C_picture_cnn/data; cluster jobs point it at a node-local copy)."""
    if name not in _PICTURE_CACHE:
        import os
        import pandas as pd
        from adarpro.models.arch_spec import picture_shape   # I8 C step 6c: 160 or 256 files
        d = Path(os.environ.get("C_PICTURE_DIR", "short_context/ideas/"
                                "I8_fold_accessibility/C_picture_cnn/data"))
        bank = np.load(d / f"pictures_{name}.npy", mmap_mode="r")
        sites = pd.read_parquet(d / "s1_sites.parquet", columns=["site_index", "pair_id", "parent_local_position"])
        if bank.dtype != np.uint8 or tuple(bank.shape[1:]) != tuple(picture_shape(name)) or len(bank) != len(sites):
            raise RuntimeError(f"picture file {name}: {bank.dtype} {bank.shape} vs {len(sites)} sites")
        if not (sites.site_index.to_numpy() == np.arange(len(sites))).all():
            raise RuntimeError("s1_sites.site_index is not 0..N-1 in order")
        smap = {f"{int(p)}:{int(q)}": int(s) for s, p, q in
                zip(sites.site_index, sites.pair_id, sites.parent_local_position)}
        _PICTURE_CACHE[name] = (bank, smap)
    return _PICTURE_CACHE[name]


def _attach_modules(graphs: list, table, spec: ArchSpec, store: FeatureStore, keys: dict, role: str) -> dict:
    node_specs = spec.node_column_specs()
    layout = spec.node_layout()
    stats = {"end_letter_collisions": 0, "no_linker_rows": 0, **{v: 0 for v in M2_KIND_STAT.values()}}
    sequences = table["sequence"].tolist()
    structures = table["structure"].tolist()
    positions = [int(v) for v in table["local_position"].tolist()]
    window_rows = keys["window_row"]
    head_columns = list(spec.head_scalars)
    gap_columns = spec.gap_context_columns()
    expected_keys = None
    if spec.picture_input is not None:   # I8 C: the picture replaces the strip
        if "pair_local_key" not in table.columns:
            raise RuntimeError("a picture arm needs the table's pair_local_key ('pair:parent position')")
        bank, smap = picture_bank(spec.picture_input)
        plk = table["pair_local_key"].astype(str).tolist()
        missing = [k for k in plk if k not in smap]
        if missing:
            raise RuntimeError(f"{len(missing)} rows have no picture (first {missing[:3]})")
    for i, graph in enumerate(graphs):
        sequence, structure, target = sequences[i], structures[i], positions[i]
        wr = int(window_rows[i])
        n = int(graph.x.shape[0])
        if n != len(sequence) or n != int(store.crop_n_nodes[wr]):
            raise RuntimeError(f"row {i}: graph has {n} nodes, sequence {len(sequence)}, store "
                               f"{int(store.crop_n_nodes[wr])}")
        letters = np.array([ch != "N" for ch in sequence.upper()])
        linker_x = (graph.x[:, 4] > 0.5).numpy()
        if not np.array_equal(~letters, linker_x):
            raise RuntimeError(f"row {i}: N letters differ from the graph's N one-hot (model carrier)")
        has_linker = bool(store.crop_has_linker[wr])
        if has_linker != bool((~letters).any()):
            raise RuntimeError(f"row {i}: store has_linker disagrees with the sequence")
        if has_linker:
            lo, hi = int(store.crop_linker[0][wr]), int(store.crop_linker[1][wr])
            if not (np.flatnonzero(~letters).tolist() == list(range(lo, hi + 1))):
                raise RuntimeError(f"row {i}: the N letters are not the stored crop linker [{lo}, {hi}]")
        else:
            stats["no_linker_rows"] += 1
        sr = int(keys["site_row"][i]) if "site_row" in keys else None
        pr = int(keys["pair_row"][i]) if "pair_row" in keys else None
        # the gap source: the row's own pair, or its donor pair under the shuffled-gap control (_apply_gap_shuffle)
        gr = int(keys["gap_pair_row"][i]) if "gap_pair_row" in keys else pr
        gap = float(store.pair["gap_log1p"][gr]) if gr is not None else None
        # ---- M2 / M2b windows (target-anchored, radius from the spec)
        if spec.picture_input is not None:   # I8 C: packed uint8 bits [1, 7, 160, 20]; no strip is built
            graph.picture = torch.from_numpy(np.array(bank[smap[plk[i]]], dtype=np.uint8))[None]
        elif spec.use_local and (spec.cnn_partner_v2 or spec.cnn_pp_channels):
            anchor = None
            if spec.cnn_partner_v2:
                anchor, kind = _m2_anchor(structure, target, store, wr)
                stats[M2_KIND_STAT[kind]] += 1
            pp = ent = None
            if spec.cnn_pp_channels:
                pp = np.where(letters, store.node_slice("pp", wr), 0.0) + 0.0      # + 0.0: no -0.0 bytes
                ent = np.where(letters, store.node_slice("ent", wr), 0.0) + 0.0
            graph.local_window = local_window_v2(sequence, structure, target, spec.local_radius,
                                                 partner_anchor=anchor, pp=pp, ent=ent)
        # ---- extra node columns in ArchSpec order
        columns = []
        if node_specs:
            values = _node_values(spec, store, wr, sr, letters, linker_x, gap, n, stats, i)
            for name, carrier in node_specs:
                if name in ("is_hub", "gap_on_hub"):
                    columns.append(np.zeros(n))          # letters: no hub value (masked; hub row appended below)
                else:
                    columns.append(values[name])
            extra = torch.tensor(np.stack(columns, axis=1), dtype=torch.float32)
            e5_store.assert_finite(f"row {i} extra node columns", extra.numpy())
            graph.x = torch.cat([graph.x, extra], dim=1)
        if spec.gap_route == "hub":
            hub = torch.zeros((1, len(layout)), dtype=torch.float32)
            hub[0, layout.index("is_hub")] = 1.0
            hub[0, layout.index("gap_on_hub")] = gap
            graph.x = torch.cat([graph.x, hub], dim=0)
            nodes = torch.arange(n)
            hub_id = torch.full((n,), n, dtype=torch.long)
            graph.edge_index = torch.cat(
                [graph.edge_index, torch.stack([torch.cat([hub_id, nodes]), torch.cat([nodes, hub_id])])], dim=1)
        if spec.m3_edge_bpp:
            graph.edge_attr = _edge_attr(graph.edge_index, n, structure, store, wr, i,
                                         hub=spec.gap_route == "hub")
        if spec.motif:
            graph.motif = motif_tensor(sequence, target, [store.motif_type[k][wr] for k in range(3)],
                                       store.motif_opp[wr].tolist(), [store.motif_pair[k][wr] for k in range(3)])
        if head_columns:
            graph.head_scalars = torch.tensor([[float(store.head[c][wr]) for c in head_columns]], dtype=torch.float32)
        if gap_columns:
            vals = [gap]
            if spec.competition:
                vals += [float(store.site_comp[0][sr]), float(store.site_comp[1][sr]),
                         float(store.pair["comp_either_same"][pr]), float(store.pair["comp_both_same"][pr]),
                         float(store.pair["comp_between_n"][pr])]
            graph.gap_context = torch.tensor([vals], dtype=torch.float32)
        _check_graph(graph, spec, layout, n, i, role)
        graph_keys = tuple(sorted(graph.keys()))
        if expected_keys is None:
            expected_keys = graph_keys
        elif graph_keys != expected_keys:
            raise RuntimeError(f"row {i}: key set {graph_keys} differs from {expected_keys}")
    stats["graph_keys"] = list(expected_keys or ())
    return stats


def _m2_anchor(structure: str, target: int, store: FeatureStore, wr: int) -> tuple[int | None, str]:
    """M2 (protocol): the store's opp_0 is the structure partner for paired targets and the mirrored opposite base for
    'mismatch' (symmetric internal loop) targets; -1 otherwise."""
    partners = _partners(structure)
    kind0 = store.motif_type[1][wr]
    opp0 = int(store.motif_opp[wr][1])
    if partners[target] >= 0:
        if opp0 != int(partners[target]):
            raise RuntimeError("store opp_0 differs from the structure partner of a paired target")
        return None, "paired"
    if kind0 == "mismatch":
        if opp0 < 0 or partners[opp0] >= 0:
            raise RuntimeError("a 'mismatch' target without an unpaired opposite base")
        return opp0, "mismatch"
    if opp0 >= 0:
        raise RuntimeError(f"unpaired target of type {kind0!r} has an opposite base (protocol covers 'mismatch' only)")
    return None, "blank"


def _node_values(spec, store, wr, sr, letters, linker_x, gap, n, stats, i) -> dict:
    out = {}
    if spec.m3_node_pp:
        pp = store.node_slice("pp", wr)
        ent = store.node_slice("ent", wr)
        if len(pp) != n or len(ent) != n:
            raise RuntimeError(f"row {i}: store pp/ent length != {n}")
        out["pp"] = np.where(letters, pp, 0.0) + 0.0                      # + 0.0: no -0.0 bytes
        out["ent"] = np.where(letters, ent, 0.0) + 0.0
    if spec.m5w:
        d_end = store.node_slice("d_crop_end", wr).astype(np.float64)
        d_link = store.node_slice("d_crop_linker", wr).astype(np.float64)
        if len(d_end) != n:
            raise RuntimeError(f"row {i}: store d_crop_* length != {n}")
        out["d_crop_end"] = e5_store.masked_log1p(d_end, letters)
        out["d_crop_linker"] = e5_store.masked_log1p(d_link, letters)
        out["no_linker"] = np.full(n, 0.0 if bool(store.crop_has_linker[wr]) else 1.0)
    if spec.m5:
        seg = store.site_slice("node_seg", sr)
        if len(seg) != n:
            raise RuntimeError(f"row {i}: store node_seg length != {n}")
        valid = seg != 0
        if not np.array_equal(valid, letters):
            raise RuntimeError(f"row {i}: sites.node_seg != 0 disagrees with the letters (model carrier)")
        out["d_parent_end"] = e5_store.masked_log1p(store.site_slice("d_parent_end", sr).astype(np.float64), valid)
        out["d_parent_linker"] = e5_store.masked_log1p(
            store.site_slice("d_parent_linker", sr).astype(np.float64), valid)
        is_end = np.zeros(n)
        has_loop = np.zeros(n)
        n_loops = np.zeros(n)
        loop_dist = np.zeros(n)
        loop_size = np.zeros(n)
        claimed = set()
        for k in range(4):                                                 # END_ORDER priority
            if not bool(store.ends["present"][sr, k]):
                continue
            pos = int(store.ends["crop_pos"][sr, k])
            if not (0 <= pos < n) or not letters[pos]:
                raise RuntimeError(f"row {i}: present end letter at {pos} is not a crop letter")
            if pos in claimed:
                stats["end_letter_collisions"] += 1
                continue
            claimed.add(pos)
            is_end[pos] = 1.0
            n_loops[pos] = np.log1p(float(store.ends["n_loops_beyond"][sr, k]))
            if bool(store.ends["has_loop_beyond"][sr, k]):                             # valid when present & loop
                has_loop[pos] = 1.0
                dist = float(store.ends["nearest_loop_dist"][sr, k])
                size = float(store.ends["nearest_loop_size"][sr, k])
                if dist < 0 or size <= 0:
                    raise RuntimeError(f"row {i}: a loop-beyond end with sentinel distance / size")
                loop_dist[pos] = np.log1p(dist)
                loop_size[pos] = np.log1p(size)
            elif int(store.ends["nearest_loop_dist"][sr, k]) != -1:
                raise RuntimeError(f"row {i}: an end without a loop beyond carries a loop distance")
        out.update(is_end_letter=is_end, has_loop_beyond=has_loop, n_loops_beyond=n_loops,
                   nearest_loop_dist=loop_dist, nearest_loop_size=loop_size)
    if spec.gap_route == "linker":
        out["gap_on_linker"] = np.where(linker_x, gap, 0.0)
    return out


def _edge_attr(edge_index: torch.Tensor, n: int, structure: str, store: FeatureStore, wr: int, i: int,
               hub: bool = False):
    """[E, 1] from the FINAL edge_index: 1.0 on backbone edges (|i - j| == 1), the stored MFE-pair bpp on pair edges
    (protocol), 1.0 on route-2 hub edges (protocol; hub = node n, appended last, 2n edges to / from every letter).  Every stored
    pair must be an edge in both directions and every non-backbone, non-hub edge a stored pair."""
    pair_i, pair_j, pair_bpp = store.edge_slices(wr)
    if np.any(np.abs(pair_j.astype(np.int64) - pair_i.astype(np.int64)) < 4) or np.any(pair_j <= pair_i):
        raise RuntimeError(f"row {i}: a stored MFE pair closer than a hairpin or not i < j")
    partners = _partners(structure)
    if int((partners >= 0).sum()) != 2 * len(pair_i) or not np.array_equal(partners[pair_i.astype(np.int64)],
                                                                            pair_j.astype(np.int64)):
        raise RuntimeError(f"row {i}: stored MFE pairs differ from the structure's pairs")
    src = edge_index[0].numpy().astype(np.int64)
    dst = edge_index[1].numpy().astype(np.int64)
    hub_edge = ((src == n) | (dst == n)) if hub else np.zeros(src.shape[0], dtype=bool)
    if hub:

        if (int(hub_edge.sum()) != 2 * n or np.any((src == n) & (dst == n))
                or not np.array_equal(np.sort(dst[src == n]), np.arange(n))
                or not np.array_equal(np.sort(src[dst == n]), np.arange(n))):
            raise RuntimeError(f"row {i}: route-2 hub edges are not exactly hub <-> every letter")
    if src[~hub_edge].max(initial=-1) >= n or dst[~hub_edge].max(initial=-1) >= n:
        raise RuntimeError("edge attributes for edges to a non-letter node are not defined")
    attr = np.ones(src.shape[0], dtype=np.float64)
    pair_edge = (np.abs(src - dst) != 1) & ~hub_edge
    lo, hi = np.minimum(src, dst), np.maximum(src, dst)
    key_edge = lo * 100_000 + hi
    key_store = pair_i.astype(np.int64) * 100_000 + pair_j.astype(np.int64)
    order = np.argsort(key_store)
    found = np.searchsorted(key_store[order], key_edge[pair_edge])
    found = np.clip(found, 0, max(len(key_store) - 1, 0))
    if len(key_store) == 0 and pair_edge.any():
        raise RuntimeError(f"row {i}: pair edges but no stored MFE pairs")
    if pair_edge.any() and not np.array_equal(key_store[order][found], key_edge[pair_edge]):
        raise RuntimeError(f"row {i}: a non-backbone edge is not a stored MFE pair")
    if int(pair_edge.sum()) != 2 * len(pair_i):
        raise RuntimeError(f"row {i}: {int(pair_edge.sum())} pair edges vs {2 * len(pair_i)} stored directions")
    if pair_edge.any():
        attr[pair_edge] = pair_bpp[order][found]
    if not np.all((attr > 0) & (attr <= 1.0)):
        raise RuntimeError(f"row {i}: edge attribute outside (0, 1]")
    out = torch.tensor(attr, dtype=torch.float32).view(-1, 1)
    e5_store.assert_finite(f"row {i} edge_attr", out.numpy())
    return out


def _check_graph(graph, spec: ArchSpec, layout: list, n: int, i: int, role: str) -> None:
    hub = 1 if spec.gap_route == "hub" else 0
    if tuple(graph.x.shape) != (n + hub, len(layout)):
        raise RuntimeError(f"row {i}: x {tuple(graph.x.shape)} != {(n + hub, len(layout))}")
    e5_store.assert_finite(f"row {i} x", graph.x.numpy())
    if spec.m3_edge_bpp and tuple(graph.edge_attr.shape) != (graph.edge_index.shape[1], 1):
        raise RuntimeError(f"row {i}: edge_attr not aligned with edge_index")
    for name, shape in spec.graph_tensors().items():
        value = getattr(graph, name, None)
        if value is None or tuple(value.shape) != (1, *shape):
            raise RuntimeError(f"row {i}: graph tensor {name} {None if value is None else tuple(value.shape)} != "
                               f"{(1, *shape)}")
        e5_store.assert_finite(f"row {i} {name}", value.numpy())
    if spec.picture_input is not None and graph.picture.dtype != torch.uint8:   # I8 C
        raise RuntimeError(f"row {i}: picture dtype {graph.picture.dtype} != uint8")
    if spec.use_local and spec.picture_input is None:   # I8 C: picture arms carry no strip
        channels = len(spec.cnn_channel_layout())
        if tuple(graph.local_window.shape) != (1, channels, 2 * spec.local_radius + 1):
            raise RuntimeError(f"row {i}: local_window {tuple(graph.local_window.shape)}")
        e5_store.assert_finite(f"row {i} local_window", graph.local_window.numpy())
    legacy = LEGACY_GRAPH_KEYS_RAW if role == "raw" else LEGACY_GRAPH_KEYS_LABELLED
    for key in graph.keys():
        if key in legacy or key == "local_window":
            continue
        if any(s in key for s in PYG_FORBIDDEN_SUBSTRINGS):
            raise RuntimeError(f"attribute name {key!r} triggers PyG collation special cases (protocol)")
        if key not in ("edge_attr", *spec.graph_tensors()):
            raise RuntimeError(f"row {i}: unexpected graph attribute {key!r}")


def build_report_line(label: str, context: str, part: str, store: FeatureStore, report: dict) -> str:
    """One JSON log line per s16 build (arms only; flags-off builds print nothing new)."""
    payload = {"s16_build": part, "label": label, "context": context, "store_load_s": round(store.load_seconds, 2),
               **report}
    return json.dumps(payload, sort_keys=True)
