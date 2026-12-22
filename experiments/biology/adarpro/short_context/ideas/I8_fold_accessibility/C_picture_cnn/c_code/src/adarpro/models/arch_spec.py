"""Network architecture settings."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

SPEC_VERSION = 1
SUPERVISION = ("binary", "multitask")
SAMPLERS = ("pair_first", "row_wise")
POOLS = ("mean", "mean+target", "mean+anchor", "mean+duplicate")
GAP_ROUTES = ("none", "head", "hub", "linker", "film")


MODULE_SEED_OFFSET = 7_000_000

# Legacy model geometry (MultiTaskGAT defaults; asserted against the model in tests).
HIDDEN_DIM = 32
GAT_HEADS = 4
GAT_WIDTH = HIDDEN_DIM * GAT_HEADS  # 128
N_GAT_LAYERS = 3
LOCAL_EMBEDDING = 64
PAIR_CONTEXT_EMBEDDING = 32

# M1 motif (s15 P1m): 6 slots (t-1, t, t+1, opp(t-1), opp(t), opp(t+1)) x (5-letter one-hot + present + 11 types).
MOTIF_TYPES = ("WC", "GU", "noncanonical", "mismatch", "bulge", "loop_asym", "loop", "loop_linker", "linker",
               "unstructured", "edge")
MOTIF_SLOTS = 6
MOTIF_FEATURES = 5 + 1 + len(MOTIF_TYPES)  # 17
MOTIF_ENCODER_WIDTH = 32
GAP_HEAD_WIDTH = 32
FILM_HIDDEN = 32
COMPETITION_COLUMNS = ("comp_target_same", "comp_partner_same", "comp_either_same", "comp_both_same",
                       "comp_between_n")
# M6 head scalars: the s15 literal-set inv_* totals (E5 store crops.parquet names), any ordered non-empty subset.
HEAD_SCALAR_COLUMNS = ("inv_ensemble_free_energy", "inv_mean_ensemble_entropy", "inv_target_entropy",
                       "inv_target_pair_prob")

LEGACY_NODE_COLUMNS = ("A", "G", "C", "U", "N", "paired", "offset", "is_target")
N_LEGACY_NODE_COLUMNS = len(LEGACY_NODE_COLUMNS)
LEGACY_CNN_CHANNELS = ("t_A", "t_G", "t_C", "t_U", "t_N", "t_paired", "p_A", "p_G", "p_C", "p_U", "p_N", "p_paired")
M2B_CNN_CHANNELS = ("t_pair_prob", "t_pos_entropy", "p_pair_prob", "p_pos_entropy")
# I8 C (picture CNN): picture files and layer sets.  Packed bits: [7 layers, 160 rows, 160/8 bytes], np.packbits
# big-endian order; layers 0 backbone, 1 pairs, 2-5 A C G U, 6 target.
PICTURE_INPUTS = ("naview", "puzzler", "naview_scrambled",
                  "naview_big", "puzzler_big", "naview_big_scrambled")   # I8 C step 6c: the big box (+-64 steps)
PICTURE_LAYER_IDX = {"all": (0, 1, 2, 3, 4, 5, 6), "shape": (0, 1, 6)}
PICTURE_SHAPE = (7, 160, 20)

PICTURE_SHAPE_BIG = (7, 256, 32)


def picture_size(picture_input) -> int:
    """I8 C step 6c: picture side in px of a picture_input's file (256 for the '_big' files, else 160)."""
    return 256 if picture_input is not None and "_big" in picture_input else 160


def picture_shape(picture_input) -> tuple:
    """I8 C step 6c: packed shape [7, side, side / 8] of a picture_input's file."""
    return PICTURE_SHAPE_BIG if picture_size(picture_input) == 256 else PICTURE_SHAPE



PICTURE_FIXES = ("init", "nodecay", "init_nodecay")


# is set to 0 AFTER standardisation, and is excluded from the standardisation statistics):
#   letters  = non-linker, non-hub nodes (x[:,4]==0 and not hub)   [store: letter != 'N'; sites.node_seg != 0]
#   linker   = x[:,4]==1                                            [route 3 carriers]
#   hub      = is_hub column                                        [route 2]
#   end      = is_end_letter column                                 [store: ends.present]
#   end_loop = is_end_letter & has_loop_beyond columns              [store: ends.present & ends.has_loop_beyond]
#   None     = a raw 0/1 flag column, never standardised.
# Names follow the E5 store columns (nodes.pp/ent/d_crop_*, sites.d_parent_*, ends.*).  The builder supplies the

CARRIERS = ("letters", "linker", "hub", "end", "end_loop")
# (name, carrier) in the FIXED block order [m3] [m5w] [m5] [linker] [hub]; blocks appear only when on.
_NODE_BLOCKS = {
    "m3": (("pp", "letters"), ("ent", "letters")),
    "m5w": (("d_crop_end", "letters"), ("d_crop_linker", "letters"), ("no_linker", None)),
    "m5": (("d_parent_end", "letters"), ("d_parent_linker", "letters"), ("is_end_letter", None),
           ("has_loop_beyond", None), ("n_loops_beyond", "end"), ("nearest_loop_dist", "end_loop"),
           ("nearest_loop_size", "end_loop")),
    "linker": (("gap_on_linker", "linker"),),
    "hub": (("is_hub", None), ("gap_on_hub", "hub")),
}


PYG_FORBIDDEN_SUBSTRINGS = ("index", "batch", "face", "adj", "ptr")

LEGACY_SUFFIXES = ("_local", "_local_only", "_local_r7", "_shifted_local", "_target_pool", "_anchor_pool",
                   "_duplicate_pool", "_context", "_context_engagement")


@dataclass(frozen=True)
class ArchSpec:
    """Immutable architecture + training contract.  Field order is part of LEGACY_SPECS (positional)."""

    # ---- training contract (was: mode.startswith("binary"), "pair_balanced" in mode) ----
    supervision: str = "binary"            # binary -> states (0,2), BCE; multitask -> (0,1,2), BCE+0.5CE+0.5Huber
    sampler: str = "pair_first"            # pair_first = uniform pair then site; row_wise = uniform row per state
    # ---- legacy architecture (was: endswith(...) / "_context" in mode) ----
    pool: str = "mean"                     # _target_pool / _anchor_pool / _duplicate_pool
    use_local: bool = False                # _local | _local_only | _local_r7 | _shifted_local
    local_only: bool = False               # _local_only (CNN-only head)
    local_radius: int = 32                 # 7 for _local_r7
    shifted_local: bool = False            # _shifted_local (window anchored 96 nt away)
    pair_context: bool = False             # "_context" in mode (16-col pair MLP at head, buffers)
    engagement: bool = False               # _context_engagement (aux head + loss + outputs)
    # ---- s16 modules (all default OFF; OFF == legacy code path) ----
    motif: bool = False                    # M1 motif encoder at the head
    cnn_partner_v2: bool = False           # M2 (window data only; same tensor shape -> sentinel guards it)
    cnn_pp_channels: bool = False          # M2b (CNN input 12 -> 16 channels)
    m3_node_pp: bool = False               # M3 node cols: total pairing prob + positional entropy
    m3_edge_bpp: bool = False              # M3 GATConv edge_attr (bpp on MFE pair edges, 1.0 backbone)
    m3_self_loop_fill: float = 1.0
    head_scalars: tuple = ()               # M6 column names, order significant
    gap_route: str = "none"                # M4 none|head|hub|linker|film
    competition: bool = False              # M4c (FiLM input only)
    gap_shuffle_seed: int | None = None    # Stage-2 shuffled-gap CONTROL: each pair's gap -> another pair's gap of the
    #                                        same tissue (one fixed seeded permutation, graph_builder.gap_permutation)
    m5: bool = False                       # M5 arm geometry (full track)
    m5w: bool = False                      # M5w window distances (window-only track)
    epoch_cap: int | None = None           # must equal --epochs when set
    feature_version: str | None = None
    spec_version: int = SPEC_VERSION
    # ---- I3 A6 (late field; in NO locked arm): per-row binary-loss weight band (lo, hi, w).  Raw rows with
    # lo <= editing_index < hi (percent) get weight w in the binary BCE, every other row weight 1; the binary loss
    # is sum(w * bce) / sum(w) over the batch's binary rows.  Not a model input (input_signature unchanged).
    binary_weight_band: tuple | None = None
    # ---- I3 W3 (late field; in NO locked arm): per-epoch draw-budget scale s.  run_fold draws round(s x N) rows per
    # epoch, N = the canonical training-row count (the unscaled budget), split equally over the supervision's
    # states by sample_epoch_indices.  Not a model input (input_signature unchanged).
    epoch_sample_scale: float | None = None
    # ---- I3 W4 (late field; in NO locked arm): regression-only training.  None = normal.  "log" / "raw": the loss
    # is ONLY the continuous-head Huber on the editing level and the continuous head is the score (multitask_oof).
    regression_target: str | None = None
    # ---- I3 W5 (late field; in NO locked arm): draws split equally over editing-level bins (edges in %).
    level_bins: tuple | None = None

    # the CNN-only head INSTEAD of the 12 x 65 strip (None = the strip, the old path); picture_layers = 'all' (7
    # layers) or 'shape' (backbone, pairs, target).  A model input: input_signature changes when set.
    picture_input: str | None = None
    picture_layers: str = "all"
    # ---- I8 C step 6b (late field; in NO locked arm): picture_fix = 'init' (reader re-drawn Kaiming-normal, fan_in,
    # relu; biases 0), 'nodecay' (reader in an Adam group with weight_decay 0), 'init_nodecay' (both).  Not a model
    # input: input_signature unchanged.
    picture_fix: str | None = None

    # ------------------------------------------------------------------ flags
    def new_flags_on(self) -> bool:
        return any((self.motif, self.cnn_partner_v2, self.cnn_pp_channels, self.m3_node_pp, self.m3_edge_bpp,
                    bool(self.head_scalars), self.gap_route != "none", self.competition, self.m5, self.m5w,
                    self.picture_input is not None))   # I8 C

    def consumes_store(self) -> bool:
        """True when ANY s16 module flag is on: every module's inputs live in the verified E5 store, so every module
        arm is bound to exactly one store version, which the E4 builder verifies (protocol:
        verify_store(store_dir, spec.feature_version), refuse on mismatch).

        The store holds M1 / M2 motif + opposite-base columns (crops.mp_* / opp_*, gate G1, protocol), M5w window
        distances (nodes.d_crop_*, which protocol makes a builder input), M3 / M2b folding (nodes.pp / ent, edges),
        M6 (crops.inv_*), the gap and competition (pairs, sites) and M5 (sites, ends).  (An earlier draft exempted
        M1 / M2 / M5w as builder-computed; protocol made M5w store-backed, and a store version that E4 cannot verify
        would break protocol.)"""
        return self.new_flags_on()

    def graph_modules_on(self) -> bool:
        return any((self.motif, self.m3_node_pp, self.m3_edge_bpp, bool(self.head_scalars),
                    self.gap_route != "none", self.competition, self.m5, self.m5w))

    def legacy_kwargs(self) -> dict:
        return dict(use_local=self.use_local, local_only=self.local_only, local_radius=self.local_radius,
                    use_target_pool=self.pool == "mean+target", use_anchor_pool=self.pool == "mean+anchor",
                    use_duplicate_pool=self.pool == "mean+duplicate", use_pair_context=self.pair_context)

    # ------------------------------------------------------------------ serialisation
    def to_dict(self) -> dict:
        """Stored / hashed form.  LATE_FIELDS at their default are omitted (see module docstring)."""
        d = asdict(self)
        d["head_scalars"] = list(self.head_scalars)
        for name, default in LATE_FIELDS.items():
            if d[name] == default:
                del d[name]
        if "binary_weight_band" in d:
            d["binary_weight_band"] = [float(v) for v in d["binary_weight_band"]]
        if "epoch_sample_scale" in d:
            d["epoch_sample_scale"] = float(d["epoch_sample_scale"])
        if "level_bins" in d:
            d["level_bins"] = [float(v) for v in d["level_bins"]]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ArchSpec":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown ArchSpec keys (newer code?): {sorted(unknown)}")
        d = dict(d)
        d["head_scalars"] = tuple(d.get("head_scalars", ()))
        if d.get("binary_weight_band") is not None:
            d["binary_weight_band"] = tuple(float(v) for v in d["binary_weight_band"])
        if d.get("level_bins") is not None:
            d["level_bins"] = tuple(float(v) for v in d["level_bins"])
        scale = d.get("epoch_sample_scale")
        if isinstance(scale, int) and not isinstance(scale, bool):
            d["epoch_sample_scale"] = float(scale)
        spec = cls(**d)
        spec.validate()
        return spec

    def sha256(self) -> str:
        return dict_sha256(self.to_dict())

    # ------------------------------------------------------------------ validation
    def validate(self) -> None:
        bad = []
        if self.supervision not in SUPERVISION:
            bad.append(f"supervision {self.supervision!r}")
        if self.sampler not in SAMPLERS:
            bad.append(f"sampler {self.sampler!r}")
        if self.pool not in POOLS:
            bad.append(f"pool {self.pool!r}")
        if self.gap_route not in GAP_ROUTES:
            bad.append(f"gap_route {self.gap_route!r}")
        for name in ("use_local", "local_only", "shifted_local", "pair_context", "engagement", "motif",
                     "cnn_partner_v2", "cnn_pp_channels", "m3_node_pp", "m3_edge_bpp", "competition", "m5", "m5w"):
            if not isinstance(getattr(self, name), bool):
                bad.append(f"{name} must be bool")
        if self.local_radius not in (32, 7):
            bad.append(f"local_radius {self.local_radius!r} not in (32, 7)")
        if self.local_only and not self.use_local:
            bad.append("local_only needs use_local")
        if self.shifted_local and not self.use_local:
            bad.append("shifted_local needs use_local")
        if self.local_radius != 32 and not self.use_local:
            bad.append("local_radius without use_local")
        if self.engagement and not self.pair_context:
            bad.append("engagement needs pair_context")
        if self.engagement and self.supervision != "binary":
            bad.append("engagement loss is dropped for multitask (train_epoch:474-483)")
        if (self.cnn_partner_v2 or self.cnn_pp_channels) and not self.use_local:
            bad.append("CNN flags need use_local")
        if (self.cnn_partner_v2 or self.cnn_pp_channels) and self.shifted_local:
            bad.append("CNN partner/pp flags are target-anchored; not defined for the shifted control window")
        if self.competition and self.gap_route != "film":
            bad.append("competition needs gap_route=film")
        if self.gap_route != "none" and self.pair_context:
            bad.append("gap route with pair_context: the 16-col pair context already carries the gap; "
                       "route 1 uses its own 1-column gap table")

        cnn_gap_head = self.gap_route == "head" and not any((self.motif, self.m3_node_pp, self.m3_edge_bpp,
                                                             bool(self.head_scalars), self.competition, self.m5, self.m5w))
        if self.local_only and ((self.graph_modules_on() and not cnn_gap_head) or self.pool != "mean" or self.pair_context):
            bad.append("graph modules are dead weight in a local_only (CNN-only) head")
        if self.m5 and self.m5w:
            bad.append("m5 (full) and m5w (window-only) are track-exclusive")
        if self.m5w and (self.gap_route != "none" or self.competition or self.m5):
            bad.append("m5w is the window-only track: no genome features (gap / competition / m5)")
        if self.gap_shuffle_seed is not None:
            if (not isinstance(self.gap_shuffle_seed, int) or isinstance(self.gap_shuffle_seed, bool)
                    or self.gap_shuffle_seed < 0):
                bad.append("gap_shuffle_seed must be a non-negative int or None")
            if self.gap_route == "none":
                bad.append("gap_shuffle_seed needs a gap route (it permutes the gap value)")
        if not isinstance(self.m3_self_loop_fill, float) or self.m3_self_loop_fill != 1.0:
            bad.append("m3_self_loop_fill is pinned to 1.0 (protocol)")
        if not isinstance(self.head_scalars, tuple):
            bad.append("head_scalars must be a tuple")
        else:
            if any(name not in HEAD_SCALAR_COLUMNS for name in self.head_scalars):
                bad.append(f"head_scalars must be from {HEAD_SCALAR_COLUMNS}")
            if len(set(self.head_scalars)) != len(self.head_scalars):
                bad.append("head_scalars has duplicates")
        if self.epoch_cap is not None and (not isinstance(self.epoch_cap, int) or isinstance(self.epoch_cap, bool)
                                           or self.epoch_cap < 1):
            bad.append("epoch_cap must be a positive int or None")
        if self.consumes_store() and not self.feature_version:
            bad.append("feature_version required when E5-precomputed features are consumed")
        if not self.consumes_store() and self.feature_version is not None:
            bad.append("feature_version set but no module consumes the E5 store")
        if self.feature_version is not None and not re.fullmatch(r"[0-9a-f]{64}", str(self.feature_version)):
            bad.append("feature_version must be a sha256 hex digest")
        if self.binary_weight_band is not None:
            band = self.binary_weight_band
            if (not isinstance(band, tuple) or len(band) != 3
                    or not all(isinstance(v, float) and math.isfinite(v) for v in band)):
                bad.append("binary_weight_band must be a tuple of 3 finite floats (lo, hi, w)")
            else:
                band_lo, band_hi, band_w = band
                if not 0.0 <= band_lo < band_hi <= 1.0:
                    bad.append("binary_weight_band needs 0 <= lo < hi <= 1 (state-0 rows only, editing_index in %)")
                if not 0.0 <= band_w <= 1.0:
                    bad.append("binary_weight_band weight must be in [0, 1]")
        if self.epoch_sample_scale is not None:
            scale = self.epoch_sample_scale
            if not isinstance(scale, float) or not math.isfinite(scale):
                bad.append("epoch_sample_scale must be a finite float or None")
            elif not 1.0 <= scale <= 3.0:
                bad.append("epoch_sample_scale must be in [1.0, 3.0]")
        if self.regression_target is not None:
            if self.regression_target not in ("log", "raw", "logit", "blend"):
                bad.append("regression_target must be None, 'log', 'raw', 'logit' or 'blend'")
            if self.supervision != "multitask":
                bad.append("regression_target needs supervision multitask (all three states drawn)")
        if self.level_bins is not None:
            lb = self.level_bins
            if (not isinstance(lb, tuple) or len(lb) < 2 or not all(isinstance(v, float) and math.isfinite(v) for v in lb)
                    or not all(0.0 < a < b < 100.0 for a, b in zip(lb, lb[1:]))):
                bad.append("level_bins must be a tuple of >= 2 strictly increasing floats in (0, 100)")
            if self.regression_target is None or self.epoch_sample_scale is None:
                bad.append("level_bins needs regression_target and epoch_sample_scale")
        if self.picture_input is not None:   # I8 C
            if self.picture_input not in PICTURE_INPUTS:
                bad.append(f"picture_input must be one of {PICTURE_INPUTS}")
            if not (self.use_local and self.local_only):
                bad.append("picture_input needs the CNN-only head (use_local, local_only)")
            if self.shifted_local or self.local_radius != 32 or self.cnn_pp_channels:
                bad.append("picture_input replaces the target-anchored 12-channel strip (no shifted / r7 / pp)")
        if self.picture_layers not in PICTURE_LAYER_IDX:
            bad.append(f"picture_layers must be one of {tuple(PICTURE_LAYER_IDX)}")
        if self.picture_layers != "all" and self.picture_input is None:
            bad.append("picture_layers needs picture_input")
        if self.picture_fix is not None:   # I8 C step 6b
            if self.picture_fix not in PICTURE_FIXES:
                bad.append(f"picture_fix must be None or one of {PICTURE_FIXES}")
            if self.picture_input is None:
                bad.append("picture_fix needs picture_input")
        if self.spec_version != SPEC_VERSION:
            bad.append(f"spec_version {self.spec_version} != {SPEC_VERSION}")
        if bad:
            raise ValueError("invalid ArchSpec: " + "; ".join(bad))

    # ------------------------------------------------------------------ derived layouts
    def legacy_embedding_dim(self) -> int:
        """Width of the legacy head input (MultiTaskGAT embedding_dim; asserted against the model in tests)."""
        if self.local_only:
            return LOCAL_EMBEDDING
        width = GAT_WIDTH
        if self.pool != "mean":
            width += GAT_WIDTH
        if self.use_local:
            width += LOCAL_EMBEDDING
        if self.pair_context:
            width += PAIR_CONTEXT_EMBEDDING
        return width

    def _node_blocks_on(self) -> list[str]:
        on = {"m3": self.m3_node_pp, "m5w": self.m5w, "m5": self.m5, "linker": self.gap_route == "linker",
              "hub": self.gap_route == "hub"}
        return [block for block in _NODE_BLOCKS if on[block]]

    def node_column_specs(self) -> list[tuple[str, str | None]]:
        """[(name, carrier)] for EXTRA node columns (after the 8 legacy columns), fixed block order."""
        out = []
        for block in self._node_blocks_on():
            out.extend(_NODE_BLOCKS[block])
        return out

    def node_layout(self) -> list[str]:
        return list(LEGACY_NODE_COLUMNS) + [name for name, _ in self.node_column_specs()]

    def gap_context_columns(self) -> list[str]:
        """Graph-level gap tensor columns (route 1 'head' or route 4 'film'; + competition under M4c)."""
        if self.gap_route not in ("head", "film"):
            return []
        return ["gap_log1p"] + (list(COMPETITION_COLUMNS) if self.competition else [])

    def head_layout(self) -> list[list]:
        """[[block, width], ...] in concatenation order: legacy embedding, [motif], [head scalars], [gap head]."""
        layout = [["legacy", self.legacy_embedding_dim()]]
        if self.motif:
            layout.append(["motif", MOTIF_ENCODER_WIDTH])
        if self.head_scalars:
            layout.append(["head_scalars", len(self.head_scalars)])
        if self.gap_route == "head":
            layout.append(["gap_head", GAP_HEAD_WIDTH])
        return layout

    def head_dim(self) -> int:
        return sum(width for _, width in self.head_layout())

    def cnn_channel_layout(self) -> list[str]:
        if not self.use_local:
            return []
        return list(LEGACY_CNN_CHANNELS) + (list(M2B_CNN_CHANNELS) if self.cnn_pp_channels else [])

    def stat_blocks(self) -> dict[str, list[str]]:
        """Columns whose standardisation statistics ride as model buffers (protocol), per block."""
        blocks = {}
        if self.node_column_specs():
            blocks["node"] = [name for name, _ in self.node_column_specs()]
        if self.head_scalars:
            blocks["head_scalars"] = list(self.head_scalars)
        if self.gap_context_columns():
            blocks["gap_context"] = self.gap_context_columns()
        return blocks

    def graph_tensors(self) -> dict[str, list[int]]:
        """Graph-level tensors the model reads, with per-graph shape (stored as [1, *shape] on each Data)."""
        out = {}
        if self.motif:
            out["motif"] = [MOTIF_SLOTS, MOTIF_FEATURES]
        if self.head_scalars:
            out["head_scalars"] = [len(self.head_scalars)]
        if self.gap_context_columns():
            out["gap_context"] = [len(self.gap_context_columns())]
        if self.picture_input is not None:   # I8 C: packed uint8 bits
            out["picture"] = list(picture_shape(self.picture_input))   # I8 C step 6c (160 inputs: unchanged)
        return out

    def input_signature(self) -> dict:
        """Everything that changes the graph tensors a model consumes (E4 GraphSpec is a projection of this).

        The head-scalar NAMES and the gap shuffle are keys only when set (no registered arm before them had either,
        so every earlier signature is unchanged); without the names two M6 specs with different scalars of the same
        count had one signature (carried item (d))."""
        signature = {
            "node_columns": self.node_layout(),
            "node_carriers": [None] * N_LEGACY_NODE_COLUMNS + [c for _, c in self.node_column_specs()],
            "edge_attr_dim": 1 if self.m3_edge_bpp else 0,
            "hub_node": self.gap_route == "hub",
            "graph_tensors": self.graph_tensors(),
            "local_window": (None if (not self.use_local or self.picture_input is not None) else {   # I8 C
                "channels": self.cnn_channel_layout(),
                "radius": self.local_radius,
                "shifted": self.shifted_local,
                "partner_v2": self.cnn_partner_v2,
            }),
            "pair_context": self.pair_context,
            "engagement_target": self.engagement,
            "feature_version": self.feature_version,
        }
        if self.head_scalars:
            signature["head_scalars"] = list(self.head_scalars)
        if self.gap_shuffle_seed is not None:
            signature["gap_shuffle_seed"] = self.gap_shuffle_seed
        if self.picture_input is not None:   # I8 C: key only when set (every earlier signature unchanged)
            signature["picture"] = {"input": self.picture_input, "layers": self.picture_layers,
                                    "packed_shape": list(picture_shape(self.picture_input))}   # 6c
        return signature

    def input_signature_sha256(self) -> str:
        return dict_sha256(self.input_signature())


# Fields appended after arms were locked: {name: default}.  to_dict omits them at the default (earlier arms' stored
# dicts / sha256 / sentinels unchanged); from_dict restores the default when the key is absent.
LATE_FIELDS = {"gap_shuffle_seed": None, "binary_weight_band": None,   # binary_weight_band: I3 A6 copy only
               "epoch_sample_scale": None,                            # epoch_sample_scale: I3 W3 copy only
               "regression_target": None, "level_bins": None,
               "picture_input": None, "picture_layers": "all",
               "picture_fix": None}                                                  # I8 C step 6b                       # I8 C copy only                             # epoch_sample_scale: I3 W3 copy only


def dict_sha256(payload: dict) -> str:
    """sha256 over canonical JSON (sorted keys, no whitespace).  Hash the STORED dict when loading."""
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ---------------------------------------------------------------------------------------------- legacy table
_B, _M = "binary", "multitask"
_PF, _RW = "pair_first", "row_wise"
LEGACY_SPECS: dict[str, ArchSpec] = {
    "binary_natural": ArchSpec(_B, _RW),
    "multitask": ArchSpec(_M, _RW),
    "binary_natural_local": ArchSpec(_B, _RW, use_local=True),
    "multitask_local": ArchSpec(_M, _RW, use_local=True),
    "binary_pair_balanced": ArchSpec(_B, _PF),
    "multitask_pair_balanced": ArchSpec(_M, _PF),
    "binary_pair_balanced_local": ArchSpec(_B, _PF, use_local=True),
    "binary_pair_balanced_local_only": ArchSpec(_B, _PF, use_local=True, local_only=True),
    "binary_pair_balanced_local_r7": ArchSpec(_B, _PF, use_local=True, local_radius=7),
    "binary_pair_balanced_shifted_local": ArchSpec(_B, _PF, use_local=True, shifted_local=True),
    "binary_pair_balanced_target_pool": ArchSpec(_B, _PF, pool="mean+target"),
    "binary_pair_balanced_anchor_pool": ArchSpec(_B, _PF, pool="mean+anchor"),
    "binary_pair_balanced_duplicate_pool": ArchSpec(_B, _PF, pool="mean+duplicate"),
    "binary_pair_balanced_context": ArchSpec(_B, _PF, pair_context=True),
    "binary_pair_balanced_context_engagement": ArchSpec(_B, _PF, pair_context=True, engagement=True),
}

def spec_for_mode(mode: str) -> ArchSpec:
    """Strict lookup over the 15 frozen legacy names.  No suffix parsing at runtime."""
    try:
        spec = LEGACY_SPECS[mode]
    except (KeyError, TypeError):
        raise ValueError(f"not a legacy mode: {mode!r}") from None
    spec.validate()
    return spec


# ---------------------------------------------------------------------------------------------- s16 arms
# Append-only.  Every entry must also be in ARMS_LOCK.json with the same sha256 (verify_arms_lock); changing an

E5_FEATURE_VERSION = "10e1d6114d5686e20eed46a3b7208d578ae3f160256ab83badef653c811071ca"
_CNN_ONLY = LEGACY_SPECS["binary_pair_balanced_local_only"]
_GRAPH_PF = LEGACY_SPECS["binary_pair_balanced"]              # Stage-2 member: graph-only, pair-first sampler
_GRAPH_RW = LEGACY_SPECS["binary_natural"]                    # Stage-2 member: graph-only, row-wise sampler
S2_GAP_SHUFFLE_SEED = 20261009                                # s16_s2_rw_r3_shuf permutation seed (fixed, recorded)
S16_ARMS: dict[str, ArchSpec] = {


    "s16_s1_m2": replace(_CNN_ONLY, cnn_partner_v2=True, epoch_cap=400, feature_version=E5_FEATURE_VERSION),
    "s16_s1_m2_m2b": replace(_CNN_ONLY, cnn_partner_v2=True, cnn_pp_channels=True, epoch_cap=400,
                             feature_version=E5_FEATURE_VERSION),
    # conditional M2b-without-M2 run (Stage-4 CNN drop-one of M2): registered now, run only if needed
    "s16_s1_m2b": replace(_CNN_ONLY, cnn_pp_channels=True, epoch_cap=400, feature_version=E5_FEATURE_VERSION),
    # Stage 2 (PLAN §6; released 2026-10-08): graph member, 1000 epochs, gap only (no window modules, no
    # competition: Q-B3).  route 2 = hub node, route 3 = gap on the linker nodes, route 4 = FiLM.
    "s16_s2_pf_r2": replace(_GRAPH_PF, gap_route="hub", epoch_cap=1000, feature_version=E5_FEATURE_VERSION),
    "s16_s2_pf_r3": replace(_GRAPH_PF, gap_route="linker", epoch_cap=1000, feature_version=E5_FEATURE_VERSION),
    "s16_s2_pf_r4": replace(_GRAPH_PF, gap_route="film", epoch_cap=1000, feature_version=E5_FEATURE_VERSION),
    "s16_s2_rw_r2": replace(_GRAPH_RW, gap_route="hub", epoch_cap=1000, feature_version=E5_FEATURE_VERSION),
    "s16_s2_rw_r3": replace(_GRAPH_RW, gap_route="linker", epoch_cap=1000, feature_version=E5_FEATURE_VERSION),
    "s16_s2_rw_r4": replace(_GRAPH_RW, gap_route="film", epoch_cap=1000, feature_version=E5_FEATURE_VERSION),
    # route 1 (gap at the head) on pair-first: the known-failure check; cannot be selected (Q-B4)
    "s16_s2_pf_r1": replace(_GRAPH_PF, gap_route="head", epoch_cap=1000, feature_version=E5_FEATURE_VERSION),
    # ---- Stage-3 engineering (released 2026-10-09: "release stage 3 engineering", "Yes control").
    # Stage-2 shuffled-gap control: s16_s2_rw_r3 with every pair's gap replaced by another pair's gap of the SAME
    # tissue through one fixed seeded permutation of the tissue's pair_ids (graph_builder.gap_permutation); the gap

    # Development-only (final_ok is False; the builder refuses locked-test rows).
    "s16_s2_rw_r3_shuf": replace(_GRAPH_RW, gap_route="linker", epoch_cap=1000, feature_version=E5_FEATURE_VERSION,
                                 gap_shuffle_seed=S2_GAP_SHUFFLE_SEED),
    # Stage 3a step 1 (PLAN §4 M1 / ctl, §6): the motif mini-graph encoder on the graph-only member, 1000 epochs, no
    # gap and no other window module; and its pre-registered focal-readout control = "the existing `_target_pool`
    # mode" (Q-C3: global mean + the final target-node embedding at the head, NO motif).  Registered under BOTH
    # samplers because the window-only sampler awaits the row-wise close-call re-check.  The control consumes no E5
    # store, so it carries no feature_version (validate() forbids one).
    "s16_s3a_pf_m1": replace(_GRAPH_PF, motif=True, epoch_cap=1000, feature_version=E5_FEATURE_VERSION),
    "s16_s3a_pf_m1ctl": replace(LEGACY_SPECS["binary_pair_balanced_target_pool"], epoch_cap=1000),
    "s16_s3a_rw_m1": replace(_GRAPH_RW, motif=True, epoch_cap=1000, feature_version=E5_FEATURE_VERSION),
    "s16_s3a_rw_m1ctl": replace(_GRAPH_RW, pool="mean+target", epoch_cap=1000),

    # verdict.  Both tracks are ROW-WISE, so every arm below is the row-wise
    # graph-only member, 1000 epochs, the verified E5 store, everything else at its default.  Each equals its base arm
    # plus exactly the named module(s) (tests/s16_e2 T1 asserts it field by field):
    #   3a M5w (window distances, PLAN §4 M5w) on the row-wise base       = binary_natural   + m5w   (M1-dropped branch)
    #   3a M5w on top of M1                                                = s16_s3a_rw_m1    + m5w   (M1-kept branch)
    #   3b gap route 3 (linker) on top of M1 (the M1 step is shared 3a/3b) = s16_s3a_rw_m1    + linker
    #                                                                      = s16_s2_rw_r3     + motif
    # (the M1-dropped 3b branch is the existing s16_s2_rw_r3 with fresh seeds; no new arm).
    "s16_s3a_rw_m5w": replace(_GRAPH_RW, m5w=True, epoch_cap=1000, feature_version=E5_FEATURE_VERSION),
    "s16_s3a_rw_m1_m5w": replace(_GRAPH_RW, motif=True, m5w=True, epoch_cap=1000, feature_version=E5_FEATURE_VERSION),
    "s16_s3b_rw_m1_r3": replace(_GRAPH_RW, motif=True, gap_route="linker", epoch_cap=1000,
                                feature_version=E5_FEATURE_VERSION),

    # Every remaining Stage-3 combination on the row-wise graph-only base (binary_natural), 1000 epochs, the verified E5
    # store; each = the base + exactly the named modules:  m5w = M5w window distances; m6 = M6 head scalars (all 4,


    # or m5 (the rest are 3a arms).  The existing s16_s3a_rw_m5w and s16_s2_rw_r3 cover the singletons m5w and r3.
    "s16_s3a_rw_m6": replace(_GRAPH_RW, head_scalars=HEAD_SCALAR_COLUMNS, epoch_cap=1000,
        feature_version=E5_FEATURE_VERSION),
    "s16_s3a_rw_m3": replace(_GRAPH_RW, m3_node_pp=True, m3_edge_bpp=True, epoch_cap=1000,
        feature_version=E5_FEATURE_VERSION),
    "s16_s3a_rw_m5w_m6": replace(_GRAPH_RW, m5w=True, head_scalars=HEAD_SCALAR_COLUMNS, epoch_cap=1000,
        feature_version=E5_FEATURE_VERSION),
    "s16_s3a_rw_m5w_m3": replace(_GRAPH_RW, m5w=True, m3_node_pp=True, m3_edge_bpp=True, epoch_cap=1000,
        feature_version=E5_FEATURE_VERSION),
    "s16_s3a_rw_m6_m3": replace(_GRAPH_RW, head_scalars=HEAD_SCALAR_COLUMNS, m3_node_pp=True, m3_edge_bpp=True, epoch_cap=1000,
        feature_version=E5_FEATURE_VERSION),
    "s16_s3a_rw_m5w_m6_m3": replace(_GRAPH_RW, m5w=True, head_scalars=HEAD_SCALAR_COLUMNS, m3_node_pp=True, m3_edge_bpp=True, epoch_cap=1000,
        feature_version=E5_FEATURE_VERSION),
    "s16_s3b_rw_m5": replace(_GRAPH_RW, m5=True, epoch_cap=1000,
        feature_version=E5_FEATURE_VERSION),
    "s16_s3b_rw_r3_m5": replace(_GRAPH_RW, gap_route="linker", m5=True, epoch_cap=1000,
        feature_version=E5_FEATURE_VERSION),
    "s16_s3b_rw_r3_m5_m6": replace(_GRAPH_RW, gap_route="linker", m5=True, head_scalars=HEAD_SCALAR_COLUMNS, epoch_cap=1000,
        feature_version=E5_FEATURE_VERSION),
    "s16_s3b_rw_r3_m5_m3": replace(_GRAPH_RW, gap_route="linker", m5=True, m3_node_pp=True, m3_edge_bpp=True, epoch_cap=1000,
        feature_version=E5_FEATURE_VERSION),
    "s16_s3b_rw_r3_m5_m6_m3": replace(_GRAPH_RW, gap_route="linker", m5=True, head_scalars=HEAD_SCALAR_COLUMNS, m3_node_pp=True, m3_edge_bpp=True, epoch_cap=1000,
        feature_version=E5_FEATURE_VERSION),
    "s16_s3b_rw_r3_m6": replace(_GRAPH_RW, gap_route="linker", head_scalars=HEAD_SCALAR_COLUMNS, epoch_cap=1000,
        feature_version=E5_FEATURE_VERSION),
    "s16_s3b_rw_r3_m3": replace(_GRAPH_RW, gap_route="linker", m3_node_pp=True, m3_edge_bpp=True, epoch_cap=1000,
        feature_version=E5_FEATURE_VERSION),
    "s16_s3b_rw_r3_m6_m3": replace(_GRAPH_RW, gap_route="linker", head_scalars=HEAD_SCALAR_COLUMNS, m3_node_pp=True, m3_edge_bpp=True, epoch_cap=1000,
        feature_version=E5_FEATURE_VERSION),
    "s16_s3b_rw_m5_m6": replace(_GRAPH_RW, m5=True, head_scalars=HEAD_SCALAR_COLUMNS, epoch_cap=1000,
        feature_version=E5_FEATURE_VERSION),
    "s16_s3b_rw_m5_m3": replace(_GRAPH_RW, m5=True, m3_node_pp=True, m3_edge_bpp=True, epoch_cap=1000,
        feature_version=E5_FEATURE_VERSION),
    "s16_s3b_rw_m5_m6_m3": replace(_GRAPH_RW, m5=True, head_scalars=HEAD_SCALAR_COLUMNS, m3_node_pp=True, m3_edge_bpp=True, epoch_cap=1000,
        feature_version=E5_FEATURE_VERSION),

    # FINAL_MODE, so the row-wise graph-only base (the window-only / full network if no Stage-3 module is kept) needs an
    # arm to be final-trained: binary_natural + epoch_cap only (no module, no feature store).
    "s16_s4_rw_base": replace(_GRAPH_RW, epoch_cap=1000),
}

ARMS_LOCK_PATH = Path(__file__).with_name("ARMS_LOCK.json")
_LABEL_PATTERN = re.compile(r"s16_[a-z0-9_]+")


def check_arm_label(label: str) -> None:
    """Arm labels can never be mistaken for a legacy mode by the suffix parsers left in legacy tools."""
    bad = []
    if not isinstance(label, str) or not _LABEL_PATTERN.fullmatch(label):
        bad.append("must match s16_[a-z0-9_]+")
    else:
        if label in LEGACY_SPECS:
            bad.append("equals a legacy mode")
        if "pair_balanced" in label or "_context" in label:
            bad.append("contains a legacy token ('pair_balanced' / '_context')")
        if label.startswith("binary") or label.startswith("multitask"):
            bad.append("starts with binary/multitask")
        if any(label.endswith(suffix) for suffix in LEGACY_SUFFIXES):
            bad.append("ends with a legacy suffix")
    if bad:
        raise ValueError(f"invalid s16 arm label {label!r}: " + "; ".join(bad))


def check_arm(label: str, spec: ArchSpec) -> None:
    check_arm_label(label)
    spec.validate()
    if spec in LEGACY_SPECS.values():
        raise ValueError(f"arm {label!r} equals a legacy spec; use the legacy label")


def load_arms_lock(path: Path = ARMS_LOCK_PATH) -> dict[str, str]:
    lock = json.loads(path.read_text())
    if not isinstance(lock, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in lock.items()):
        raise RuntimeError(f"malformed {path}")
    return lock


def verify_arms_lock(arms: dict[str, ArchSpec] | None = None, lock: dict[str, str] | None = None) -> None:
    """S16_ARMS == ARMS_LOCK.json exactly (labels and sha256).  A removed, renamed or edited arm raises."""
    arms = S16_ARMS if arms is None else arms
    lock = load_arms_lock() if lock is None else lock
    problems = []
    for label, spec in arms.items():
        check_arm(label, spec)
        if label not in lock:
            problems.append(f"{label}: not in ARMS_LOCK.json")
        elif lock[label] != spec.sha256():
            problems.append(f"{label}: spec sha256 {spec.sha256()} != locked {lock[label]} (edit => new label)")
    for label in lock:
        if label not in arms:
            problems.append(f"{label}: locked but missing from S16_ARMS (arms are append-only)")
    if problems:
        raise RuntimeError("ARMS_LOCK violation: " + "; ".join(problems))


def resolve_label(label: str) -> ArchSpec:
    """LEGACY_SPECS ∪ S16_ARMS (strict).  An arm is checked against ARMS_LOCK.json on every resolve."""
    if label in LEGACY_SPECS:
        return spec_for_mode(label)
    if isinstance(label, str) and label in S16_ARMS:
        spec = S16_ARMS[label]
        check_arm(label, spec)
        lock = load_arms_lock()
        if lock.get(label) != spec.sha256():
            raise RuntimeError(f"arm {label!r} does not match ARMS_LOCK.json")
        return spec
    raise ValueError(f"unknown mode / arm label: {label!r}")


def is_arm(label: str) -> bool:
    return isinstance(label, str) and label in S16_ARMS


def as_spec(mode_or_spec) -> ArchSpec:
    """Accept a label (legacy mode or s16 arm) or an ArchSpec."""
    if isinstance(mode_or_spec, ArchSpec):
        mode_or_spec.validate()
        return mode_or_spec
    return resolve_label(mode_or_spec)


def final_ok(spec: ArchSpec) -> bool:
    """Specs final_training can train: binary, no pair context / engagement / shifted control, radius 32, and not the
    development-only shuffled-gap control."""
    return (spec.supervision == "binary" and not spec.pair_context and not spec.engagement
            and not spec.shifted_local and spec.local_radius == 32 and spec.gap_shuffle_seed is None
            and spec.binary_weight_band is None   # I3 A6: final_training has no weighted loss
            and spec.epoch_sample_scale is None   # I3 W3: final_training has no scaled draw budget
            and spec.regression_target is None   # I3 W4: final_training has no regression-only loss
            and spec.level_bins is None   # I3 W5: final_training has no level-bin sampler
            and spec.picture_input is None)   # I8 C: final_training has no picture input


def final_arms() -> tuple[str, ...]:
    return tuple(label for label, spec in S16_ARMS.items() if final_ok(spec))


def spec_from_config(config: dict) -> ArchSpec:
    """Rebuild the spec a checkpoint / config.json was trained with.

    * arms: the stored ``arch_spec`` dict is hashed AS STORED and must equal ``arch_spec_sha256``; the label must be
      in S16_ARMS with an equal spec; ``from_dict`` rejects unknown keys.
    * legacy: ``spec_for_mode(config['mode'])``; if an ``architecture`` key exists it must equal architecture_text.
    """
    label = config.get("mode")
    if "arch_spec" in config:
        stored = config["arch_spec"]
        if dict_sha256(stored) != config.get("arch_spec_sha256"):
            raise RuntimeError(f"stored arch_spec does not hash to arch_spec_sha256 for {label!r}")
        spec = ArchSpec.from_dict(stored)
        if label not in S16_ARMS or S16_ARMS[label] != spec:
            raise RuntimeError(f"config arch_spec for {label!r} is not the registered S16 arm")
        resolve_label(label)  # lock check
        return spec
    if "arch_spec_sha256" in config:
        raise RuntimeError("arch_spec_sha256 without arch_spec")
    spec = spec_for_mode(label)
    if "architecture" in config and config["architecture"] != architecture_text(spec):
        raise RuntimeError(f"config architecture text disagrees with the legacy spec for {label!r}")
    return spec


# ---------------------------------------------------------------------------------------------- text helpers
# Derived from spec FIELDS in the legacy if/elif order of 76d3583 (multitask_oof.py:618-678, 1074-1106,
# final_training.py:146).  Byte-identical for the 15 legacy modes; arms append a module suffix.
def sampler_text(spec: ArchSpec) -> str:
    text = _sampler_text_unscaled(spec)
    if spec.epoch_sample_scale is not None:
        text += (f" [I3 W3: per-epoch draw budget scaled x{spec.epoch_sample_scale} = "
                 f"round({spec.epoch_sample_scale} x canonical training rows), split equally over the states]")
    if spec.level_bins is not None:
        text += (" [I3 W5: the draws are split equally over editing-level bins with edges "
                 + ", ".join(f"{v:g}" for v in spec.level_bins) + " % instead of the 3 states]")
    return text


def _sampler_text_unscaled(spec: ArchSpec) -> str:
    if spec.sampler == _PF:
        states = "absent/high" if spec.supervision == _B else "absent/intermediate/high"
        return (f"equal {states} states; uniform pair then uniform site within pair; "
                "canonical-training-row-sized update budget")
    return "equal ordinal states; stochastic raw-site sample with canonical-training-row-sized update budget"


def final_sampler_text(spec: ArchSpec) -> str:
    if spec.sampler == _PF:
        return "equal high/low; uniform pair then uniform site within pair"   # legacy literal (FT:146)
    return "equal high/low; uniform site within state (row-wise)"            # NEW literal (row-wise finals)


def loss_text(spec: ArchSpec) -> str:
    text = "binary BCE" if spec.supervision == _B else (
        "binary BCE + 0.5 ordinal CE + 0.5 continuous Huber(delta=0.1)")
    if spec.engagement:
        text += " + 0.5 pair edited-fraction Huber(delta=0.1)"
    if spec.binary_weight_band is not None:
        band_lo, band_hi, band_w = spec.binary_weight_band
        text += (f" [binary BCE row weight {band_w} for {band_lo} <= editing_index < {band_hi}, 1 otherwise; "
                 "binary loss = sum(w*bce)/sum(w) over the batch's binary rows]")
    if spec.regression_target is not None:
        level = {"log": "log10(1 + 1000 f) / log10(1001)", "raw": "f = editing_index / 100",
                 "logit": "(logit((100 f + 0.1) / 100.2) / ln(1001) + 1) / 2",
                 "blend": "0.5 x the log level log10(1 + 1000 f) / log10(1001) + 0.5 x f back-transformed from the log-scale output"}[spec.regression_target]
        text = (f"I3 W4 regression only: continuous Huber(delta=0.1) on {level}; binary and ordinal heads "
                "untrained; score = continuous head")
    return text


def module_suffix(spec: ArchSpec) -> str:
    parts = []
    if spec.motif:
        parts.append("M1 motif encoder (6x17 -> 32) at head")
    if spec.cnn_partner_v2:
        parts.append("M2 opposite-base CNN partner anchor")
    if spec.cnn_pp_channels:
        parts.append("M2b +4 pairing-prob/entropy CNN channels (12->16)")
    if spec.m3_node_pp:
        parts.append("M3 node pairing-prob + positional entropy")
    if spec.m3_edge_bpp:
        parts.append(f"M3 GATConv edge_attr bpp (backbone 1.0, self-loop fill {spec.m3_self_loop_fill})")
    if spec.head_scalars:
        parts.append("M6 head scalars (" + ", ".join(spec.head_scalars) + ")")
    if spec.gap_route != "none":
        parts.append(f"M4 gap route {spec.gap_route}")
    if spec.picture_input is not None:   # I8 C
        parts.append(f"I8C picture CNN ({spec.picture_input}, layers {spec.picture_layers})")
    if spec.picture_fix is not None:   # I8 C step 6b
        parts.append(f"I8C picture reader fix {spec.picture_fix}")
    if spec.gap_shuffle_seed is not None:
        parts.append(f"M4 gap SHUFFLED across pairs within tissue (control; seed {spec.gap_shuffle_seed})")
    if spec.competition:
        parts.append("M4c competition on FiLM")
    if spec.m5:
        parts.append("M5 arm geometry")
    if spec.m5w:
        parts.append("M5w window distances")
    if spec.epoch_cap is not None:
        parts.append(f"epoch cap {spec.epoch_cap}")
    return "s16[" + "; ".join(parts) + "]" if parts else ""


def architecture_text(spec: ArchSpec) -> str | None:
    """None == the legacy config has NO 'architecture' key (plain GAT modes)."""
    a = None
    if spec.local_only:
        a = ("CNN-only: target/helix-partner-aligned +/-32 nt dilated local CNN; "
             "GAT global-mean graph branch EXCLUDED from the prediction head")
    elif spec.use_local and spec.local_radius == 7:
        a = ("compact GAT + PROPORTIONAL target/helix-partner-aligned +/-7 nt (width 15) "
             "dilated local CNN; window scaled to keep the release CNN ~10.7% relative "
             "footprint at the cropped ~130 nt length (65/606 at ~600 nt)")
    elif spec.shifted_local:
        a = ("compact GAT + capacity-matched +/-32 nt dilated local CNN centered "
             "96 nt away from the target; nonfocal alignment control")
    elif spec.use_local:
        a = "compact GAT + target/helix-partner-aligned +/-32 nt dilated local CNN"
    if spec.pool == "mean+target":
        a = "compact GAT global mean embedding concatenated with the final focal-node embedding"
    if spec.pool == "mean+anchor":
        a = ("compact GAT global mean embedding concatenated with the final first-node embedding; "
             "matched-capacity negative control for focal-node pooling")
    if spec.pool == "mean+duplicate":
        a = ("compact GAT global mean embedding concatenated with itself; "
             "matched-width negative control for focal-node pooling")
    if spec.pair_context:
        a = (a or "compact GAT") + " + 16-feature fold-standardized substrate context MLP"
    suffix = module_suffix(spec)
    if suffix:
        a = (a or "compact GAT") + " + " + suffix
    return a


def features_text(spec: ArchSpec) -> str:
    """Registry 'features' text (legacy chain: local_only > r7 > shifted > local > pools > engagement > ctx)."""
    if spec.local_only:
        text = ("local CNN ONLY (no graph in head); +/-32 nt target/partner-aligned dilated local CNN; "
                "GAT global-mean branch excluded")
    elif spec.use_local and spec.local_radius == 7:
        text = ("exact compact GAT graph plus PROPORTIONAL target/partner-aligned +/-7 nt (width 15) local CNN; "
                "window scaled to the cropped length to preserve the release CNN ~10.7% relative footprint")
    elif spec.shifted_local:
        text = "exact compact GAT graph plus capacity-matched nonfocal +/-32 nt local CNN shifted 96 nt from target"
    elif spec.use_local:
        text = "exact compact GAT graph plus prespecified target/partner-aligned +/-32 nt local CNN"
    elif spec.pool == "mean+target":
        text = "exact compact GAT graph with global-mean plus focal-node pooling"
    elif spec.pool == "mean+anchor":
        text = "exact compact GAT graph with global-mean plus first-node control pooling"
    elif spec.pool == "mean+duplicate":
        text = "exact compact GAT graph with duplicated global-mean control pooling"
    elif spec.engagement:
        text = "compact GAT plus pair context and engagement auxiliary target"
    elif spec.pair_context:
        text = "compact GAT plus pair context"
    else:
        text = "exact compact GAT graph; richer supervision only"
    suffix = module_suffix(spec)
    return text + " + " + suffix if suffix else text


def arm_config_fields(spec: ArchSpec, *, seed: int, fold_seed: int | None, module_seed: int,
                      feature_stats: dict | None) -> dict:
    """Extra config.json keys written ONLY for s16 arms (legacy configs stay byte-identical)."""
    return {
        "arch_spec": spec.to_dict(),
        "arch_spec_sha256": spec.sha256(),
        "node_layout": spec.node_layout(),
        "head_layout": spec.head_layout(),
        "input_signature_sha256": spec.input_signature_sha256(),
        "feature_version": spec.feature_version,
        "seed": seed,
        "fold_seed": fold_seed,
        "module_seed": module_seed,
        "feature_stats": feature_stats,
    }
