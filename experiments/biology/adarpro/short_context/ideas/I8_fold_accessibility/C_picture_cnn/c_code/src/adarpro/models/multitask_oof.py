"""Grouped OOF comparison of natural-binary and continuous/ordinal multi-task GATs."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    r2_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, global_mean_pool

from adarpro.features.genomic_context import pair_intrinsic_features
from adarpro.models.arch_spec import PICTURE_LAYER_IDX  # I8 C
from adarpro.models.arch_spec import picture_size  # I8 C step 6c
from adarpro.models.arch_spec import (
    FILM_HIDDEN,
    GAP_HEAD_WIDTH,
    MODULE_SEED_OFFSET,
    MOTIF_ENCODER_WIDTH,
    MOTIF_FEATURES,
    MOTIF_SLOTS,
    N_GAT_LAYERS,
    N_LEGACY_NODE_COLUMNS,
    S16_ARMS,
    ArchSpec,
    arm_config_fields,
    architecture_text,
    as_spec,
    features_text,
    is_arm,
    loss_text,
    resolve_label,
    sampler_text,
    spec_from_config,
)
from adarpro.models.baseline_oof import (
    CONTEXTS,
    atomic_save,
    build_graphs,
    choose_threshold,
    configure,
    metric_row,
    restore_rng_state,
    rng_state,
    torch_load,
    upstream_modules,
)
from adarpro.models.graph_builder import (
    FeatureStore,
    build_graph_set,
    build_report_line,
    gap_shuffle_domain,
    gap_shuffle_record,
)
from adarpro.models.residual import matched_recall_threshold, metrics
from adarpro.quarantine import sha256_file
from adarpro.registry import register

MODES = (
    "binary_natural",
    "multitask",
    "binary_natural_local",
    "multitask_local",
    "binary_pair_balanced",
    "multitask_pair_balanced",
    "binary_pair_balanced_local",
    "binary_pair_balanced_local_only",
    "binary_pair_balanced_local_r7",
    "binary_pair_balanced_shifted_local",
    "binary_pair_balanced_target_pool",
    "binary_pair_balanced_anchor_pool",
    "binary_pair_balanced_duplicate_pool",
    "binary_pair_balanced_context",
    "binary_pair_balanced_context_engagement",
)
LOCAL_RADIUS = 32
LOCAL_RADIUS_R7 = 7  # proportional CNN (clone only): width 2*7+1=15 ~= 10.7% of ~130 nt,
                     # matching the release CNN 65/606 ~= 10.7% footprint at ~600 nt.
LOCAL_CONTROL_SHIFT = 96


def local_radius_for_mode(mode: str) -> int:
    """Per-mode local-CNN radius: 32 (width 65) default; 7 (width 15) for _local_r7 (spec lookup)."""
    return resolve_label(mode).local_radius


PAIR_CONTEXT_COLUMNS = (
    "geometry__arm1_length",
    "geometry__arm2_length",
    "geometry__arm_length_abs_difference",
    "geometry__genomic_gap",
    "geometry__genomic_gap_log1p",
    "geometry__genomic_span",
    "geometry__arm1_gc",
    "geometry__arm2_gc",
    "geometry__arm_gc_abs_difference",
    "intrinsic__sequence_length",
    "intrinsic__whole_gc",
    "intrinsic__paired_fraction",
    "intrinsic__base_pair_count",
    "intrinsic__mean_base_pair_span",
    "intrinsic__max_base_pair_span",
    "intrinsic__stem_opening_run_count",
)


def _widen_gat(legacy: GATConv, extra_in: int, edge_dim: int | None, fill_value) -> GATConv:
    """Rebuild a GATConv with `extra_in` more input columns and/or edge_dim, copying the legacy weights into their
    legacy slices (lin.weight[:, :in], att_src, att_dst, bias).  lin_edge / att_edge / extra columns are fresh."""
    if not isinstance(legacy.in_channels, int) or legacy.lin is None or legacy.residual or legacy.edge_dim:
        raise RuntimeError("only a plain legacy GATConv can be widened")
    new = GATConv(
        legacy.in_channels + extra_in,
        legacy.out_channels,
        heads=legacy.heads,
        concat=legacy.concat,
        negative_slope=legacy.negative_slope,
        dropout=legacy.dropout,
        add_self_loops=legacy.add_self_loops,
        edge_dim=edge_dim,
        fill_value=fill_value,
        bias=legacy.bias is not None,
    )
    with torch.no_grad():
        new.lin.weight[:, : legacy.in_channels].copy_(legacy.lin.weight)
        new.att_src.copy_(legacy.att_src)
        new.att_dst.copy_(legacy.att_dst)
        if legacy.bias is not None:
            new.bias.copy_(legacy.bias)
    if not set(legacy.state_dict()) <= set(new.state_dict()):
        raise RuntimeError("widened GATConv lost a legacy parameter")
    return new


def picture_reader(in_layers: int, size: int = 160) -> nn.Sequential:
    """I8 C: the 2D reader that replaces the strip's 1D reader.  Five conv + ReLU + 2x2 max-pool blocks
    (160 -> 80 -> 40 -> 20 -> 10 -> 5), then the 32 x 5 x 5 map FLATTENED (positions kept: the target is at the
    centre) -> Linear(800 -> 64) + ReLU = the strip reader's 64 numbers.  No batch norm (as the strip reader).
    I8 C step 6c: size 256 (the big box) adds ONE more conv(3x3) + ReLU + pool block (256 -> ... -> 4) and flattens
    32 x 4 x 4 = 512 -> Linear(512 -> 64) + ReLU: 77,280 weights vs 86,464.  size 160 is built exactly as before."""
    if size == 160:
        return nn.Sequential(
            nn.Conv2d(in_layers, 16, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 5 * 5, 64), nn.ReLU(),
        )
    if size == 256:   # I8 C step 6c
        return nn.Sequential(
            nn.Conv2d(in_layers, 16, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 4 * 4, 64), nn.ReLU(),
        )
    raise ValueError(f"picture_reader: size must be 160 or 256, got {size}")


def kaiming_picture_reader(reader: nn.Sequential, seed: int) -> None:
    """I8 C step 6b F1: re-draw the reader's weight layers (160 reader: 5 Conv2d + Linear; 256 reader, step 6c:
    6 Conv2d + Linear) Kaiming-normal (fan_in, relu gain sqrt 2) and zero their biases, from a LOCAL CPU generator
    seeded with `seed` (the arm's module_seed), so no other random stream moves."""
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    n = 0
    with torch.no_grad():
        for layer in reader:
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(layer.weight, a=0, mode="fan_in", nonlinearity="relu", generator=g)
                nn.init.zeros_(layer.bias)
                n += 1
    expected = sum(isinstance(layer, (nn.Conv2d, nn.Linear)) for layer in reader)   # 6 (160) or 7 (256)
    if n != expected or n not in (6, 7):
        raise RuntimeError(f"picture reader has {n} weight layers, expected 6 (160) or 7 (256)")


_BIT_SHIFTS = torch.arange(7, -1, -1, dtype=torch.uint8)


def unpack_picture(packed: torch.Tensor, layers: tuple) -> torch.Tensor:
    """I8 C: packed uint8 [B, 7, 160, 20] -> float [B, len(layers), 160, 160]; bit k (MSB first) of byte j is
    pixel 8j + k, = np.unpackbits(axis=-1)."""
    bits = (packed[:, list(layers)].unsqueeze(-1) >> _BIT_SHIFTS.to(packed.device)) & 1
    return bits.reshape(packed.shape[0], len(layers), packed.shape[2], packed.shape[3] * 8).float()


def _widen_conv1d(legacy: nn.Conv1d, extra_channels: int) -> nn.Conv1d:
    new = nn.Conv1d(
        legacy.in_channels + extra_channels,
        legacy.out_channels,
        kernel_size=legacy.kernel_size,
        stride=legacy.stride,
        padding=legacy.padding,
        dilation=legacy.dilation,
        groups=legacy.groups,
        bias=legacy.bias is not None,
        padding_mode=legacy.padding_mode,
    )
    with torch.no_grad():
        new.weight[:, : legacy.in_channels].copy_(legacy.weight)
        if legacy.bias is not None:
            new.bias.copy_(legacy.bias)
    return new


def _widen_linear(legacy: nn.Linear, extra_in: int) -> nn.Linear:
    new = nn.Linear(legacy.in_features + extra_in, legacy.out_features, bias=legacy.bias is not None)
    with torch.no_grad():
        new.weight[:, : legacy.in_features].copy_(legacy.weight)
        if legacy.bias is not None:
            new.bias.copy_(legacy.bias)
    return new


def s16_carrier_mask(x: torch.Tensor, layout: list[str], carriers: list) -> torch.Tensor:
    """[N, k] bool: which entries of the k extra node columns are real values (ARCH carriers, protocol / protocol).  Used by
    the model's standardisation AND by the statistics, so both see exactly the same entries."""
    hub = (
        x[:, layout.index("is_hub")] > 0.5
        if "is_hub" in layout
        else torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
    )
    linker = x[:, 4] > 0.5
    masks = {"letters": ~linker & ~hub, "linker": linker, "hub": hub}
    if "is_end_letter" in layout:
        masks["end"] = x[:, layout.index("is_end_letter")] > 0.5
        masks["end_loop"] = masks["end"] & (x[:, layout.index("has_loop_beyond")] > 0.5)
    every = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
    return torch.stack([every if carrier is None else masks[carrier] for carrier in carriers], dim=1)


def _feature_stat_tensors(spec: ArchSpec, feature_stats: dict | None) -> dict:
    """{block: (mean float32, std float32)} for spec.stat_blocks(); placeholders (0 / 1) when feature_stats is None
    (a loader then overwrites the buffers from the checkpoint).  Non-standardised node columns are fixed at 0 / 1."""
    blocks = spec.stat_blocks()
    if feature_stats is not None and set(feature_stats) != set(blocks):
        raise ValueError(f"feature_stats blocks {sorted(feature_stats)} != spec blocks {sorted(blocks)}")
    carriers = [carrier for _, carrier in spec.node_column_specs()]
    out = {}
    for block, columns in blocks.items():
        if feature_stats is None:
            mean = torch.zeros(len(columns), dtype=torch.float32)
            std = torch.ones(len(columns), dtype=torch.float32)
        else:
            given = feature_stats[block]
            if list(given["columns"]) != list(columns):
                raise ValueError(f"feature_stats[{block!r}] columns {given['columns']} != {columns}")
            mean = torch.tensor(given["mean"], dtype=torch.float32)
            std = torch.tensor(given["std"], dtype=torch.float32)
            if mean.shape != (len(columns),) or std.shape != (len(columns),):
                raise ValueError(f"feature_stats[{block!r}] has the wrong length")
            if not (torch.isfinite(mean).all() and torch.isfinite(std).all() and (std > 0).all()):
                raise ValueError(f"feature_stats[{block!r}] must be finite with std > 0")
        if block == "node":
            for index, carrier in enumerate(carriers):
                if carrier is None and (float(mean[index]) != 0.0 or float(std[index]) != 1.0):
                    raise ValueError(f"node column {columns[index]!r} is a raw flag (mean 0, std 1)")
        out[block] = (mean, std)
    return out


def s16_feature_stats(spec: ArchSpec, graphs: list, row_indices) -> dict | None:
    """Standardisation statistics (protocol) from the given rows' graphs: node columns over their CARRIER nodes, graph
    tensors over rows; every listed row counts once (row-weighted).  float64 accumulate, population std (ddof 0,
    as pair_context); std < 1e-8 -> 1.  Returns None when the spec standardises nothing."""
    blocks = spec.stat_blocks()
    if not blocks:
        return None
    rows = [graphs[int(index)] for index in row_indices]
    if not rows:
        raise RuntimeError("no rows for s16 standardisation statistics")
    out = {}

    def summarise(values: torch.Tensor, columns: list, keep: torch.Tensor | None = None) -> dict:
        means, stds = [], []
        for column in range(values.shape[1]):
            v = values[:, column] if keep is None else values[keep[:, column], column]
            if v.numel() == 0:
                raise RuntimeError(f"no carrier values for standardisation column {columns[column]!r}")
            if not torch.isfinite(v).all():
                raise RuntimeError(f"non-finite value in standardisation column {columns[column]!r}")
            mean = float(v.mean())
            std = float(v.std(unbiased=False))
            means.append(mean)
            stds.append(std if std >= 1e-8 else 1.0)
        mean32 = torch.tensor(means, dtype=torch.float32)
        std32 = torch.tensor(stds, dtype=torch.float32)
        return {"columns": list(columns), "mean": mean32.tolist(), "std": std32.tolist()}

    if "node" in blocks:
        columns = blocks["node"]
        carriers = [carrier for _, carrier in spec.node_column_specs()]
        layout = spec.node_layout()
        x = torch.cat([graph.x for graph in rows], dim=0).double()
        if x.shape[1] != len(layout):
            raise RuntimeError(f"graphs carry {x.shape[1]} node columns; the spec needs {len(layout)}")
        keep = s16_carrier_mask(x, layout, carriers)
        summary = summarise(x[:, N_LEGACY_NODE_COLUMNS:], columns, keep)
        for index, carrier in enumerate(carriers):  # raw flag columns are never standardised
            if carrier is None:
                summary["mean"][index], summary["std"][index] = 0.0, 1.0
        out["node"] = summary
    for block in ("head_scalars", "gap_context"):
        if block in blocks:
            values = torch.cat([getattr(graph, block) for graph in rows], dim=0).double()
            if values.shape != (len(rows), len(blocks[block])):
                raise RuntimeError(f"{block} tensors have shape {tuple(values.shape)}")
            out[block] = summarise(values, blocks[block])
    return out


def assert_feature_stats_match(model: nn.Module, feature_stats: dict | None) -> None:
    """Loader check: the standardisation buffers in a loaded model equal the stats echoed in its config."""
    spec = model.s16_spec
    if spec is None:
        if feature_stats:
            raise RuntimeError("feature_stats echoed for a model without s16 modules")
        return
    names = {"node": ("s16_node_mean", "s16_node_std"), "head_scalars": ("s16_head_mean", "s16_head_std"),
             "gap_context": ("s16_gap_mean", "s16_gap_std")}
    blocks = spec.stat_blocks()
    if set(feature_stats or {}) != set(blocks):
        raise RuntimeError("config feature_stats blocks disagree with the spec")
    if not blocks:
        return
    expected_all = _feature_stat_tensors(spec, feature_stats)
    for block in blocks:
        expected = expected_all[block]
        mean_name, std_name = names[block]
        for buffer, value in ((getattr(model, mean_name), expected[0]), (getattr(model, std_name), expected[1])):
            if buffer.cpu().numpy().tobytes() != value.numpy().tobytes():
                raise RuntimeError(f"model buffer for {block} disagrees with the config echo")


class MultiTaskGAT(nn.Module):
    """Checkpoint-independent copy of the compact GAT encoder with three heads."""

    def __init__(
        self,
        input_dim: int = 8,
        hidden_dim: int = 32,
        heads: int = 4,
        use_local: bool = False,
        local_only: bool = False,
        local_radius: int = LOCAL_RADIUS,
        use_target_pool: bool = False,
        use_anchor_pool: bool = False,
        use_duplicate_pool: bool = False,
        use_pair_context: bool = False,
        pair_context_mean: torch.Tensor | None = None,
        pair_context_std: torch.Tensor | None = None,
        *,
        spec: ArchSpec | None = None,
        feature_stats: dict | None = None,
        module_seed: int | None = None,
    ):
        super().__init__()
        self.use_local = use_local
        self.local_only = local_only
        self.local_radius = local_radius
        self.use_target_pool = use_target_pool
        self.use_anchor_pool = use_anchor_pool
        self.use_duplicate_pool = use_duplicate_pool
        self.use_pair_context = use_pair_context
        if sum((use_target_pool, use_anchor_pool, use_duplicate_pool)) > 1:
            raise ValueError(
                "target, anchor and duplicate pooling are mutually exclusive"
            )
        self.gat_layers = nn.ModuleList(
            [
                GATConv(input_dim, hidden_dim, heads=heads, concat=True),
                GATConv(hidden_dim * heads, hidden_dim, heads=heads, concat=True),
                GATConv(hidden_dim * heads, hidden_dim, heads=heads, concat=True),
            ]
        )
        self.batch_norm_layers = nn.ModuleList(
            [nn.BatchNorm1d(hidden_dim * heads) for _ in range(3)]
        )
        self.dropout = nn.Dropout(0.2)
        embedding_dim = hidden_dim * heads
        if use_target_pool or use_anchor_pool or use_duplicate_pool:
            embedding_dim += hidden_dim * heads
        if use_local:
            self.local_convolution = nn.Sequential(
                nn.Conv1d(12, 32, kernel_size=5, padding=2),
                nn.ReLU(),
                nn.Conv1d(32, 32, kernel_size=5, padding=4, dilation=2),
                nn.ReLU(),
            )
            embedding_dim += 64
        if use_pair_context:
            self.pair_context_encoder = nn.Sequential(
                nn.Linear(len(PAIR_CONTEXT_COLUMNS), 32),
                nn.ReLU(),
                nn.Dropout(0.2),
            )
            self.engagement_head = nn.Linear(32, 1)
            embedding_dim += 32
            mean = (
                torch.zeros(len(PAIR_CONTEXT_COLUMNS))
                if pair_context_mean is None
                else pair_context_mean.float()
            )
            std = (
                torch.ones(len(PAIR_CONTEXT_COLUMNS))
                if pair_context_std is None
                else pair_context_std.float()
            )
            self.register_buffer("pair_context_mean", mean)
            self.register_buffer("pair_context_std", std)
        if local_only:
            if not use_local:
                raise ValueError("local_only requires the local CNN (use_local=True)")
            # CNN-ONLY variant (clone only): the heads see ONLY the 64-d local CNN
            # embedding; the GAT global-mean (and any pool/context) branch is excluded
            # from the head input. 64 == the local contribution added above
            # (the `embedding_dim += 64` guarded by use_local).
            embedding_dim = 64
        self.binary_head = nn.Linear(embedding_dim, 1)
        self.ordinal_head = nn.Linear(embedding_dim, 3)
        self.continuous_head = nn.Linear(embedding_dim, 1)
        # ---- s16 (E2): everything below runs ONLY for a spec with a new module flag on.  The legacy block above is
        # verbatim 76d3583, so with all flags off the state keys / order / values and the post-init RNG are unchanged.
        self.arch_spec = None
        self.s16_spec = None
        if spec is None:
            if feature_stats is not None or module_seed is not None:
                raise ValueError("feature_stats / module_seed need a spec")
            return
        spec = as_spec(spec)
        constructed = dict(
            use_local=use_local, local_only=local_only, local_radius=local_radius,
            use_target_pool=use_target_pool, use_anchor_pool=use_anchor_pool,
            use_duplicate_pool=use_duplicate_pool, use_pair_context=use_pair_context,
        )
        if spec.legacy_kwargs() != constructed:
            raise ValueError("spec disagrees with the legacy constructor arguments")
        if (input_dim, hidden_dim, heads) != (N_LEGACY_NODE_COLUMNS, 32, 4):
            raise ValueError("an ArchSpec model uses the legacy geometry (input 8, hidden 32, heads 4)")
        if embedding_dim != spec.legacy_embedding_dim():
            raise RuntimeError("legacy embedding width disagrees with ArchSpec.legacy_embedding_dim()")
        self.arch_spec = spec
        if not spec.new_flags_on():
            if feature_stats is not None:
                raise ValueError("feature_stats given for a spec with no s16 module")
            return
        if module_seed is None:
            raise ValueError("an s16 module spec needs module_seed (fold_seed + 7,000,000)")
        self._build_s16(spec, feature_stats, int(module_seed))

    def _build_s16(self, spec: ArchSpec, feature_stats: dict | None, module_seed: int) -> None:
        """Build the s16 modules AFTER the legacy heads, inside fork_rng seeded with module_seed (protocol).

        Widened layers are rebuilt and the legacy weights copied into their legacy slices, so legacy slices are
        bit-identical to the flags-off model at the same seed and the global post-init RNG is unchanged.
        Fixed order: (a) sentinel, (b)+(c) GAT layers (node widening on layer 0, edge_dim on all 3 under M3 edges)
        + node buffers, (d) CNN 12->16, (e) motif encoder, (f) head-scalar buffers, (g) gap head, (h) FiLM, (i) heads.

        Only the CPU generator is seeded and forked: the model is always constructed on CPU (create_model moves it
        to the device afterwards), so the CPU generator is the only one init draws from.  torch.manual_seed would
        ALSO reseed every CUDA generator (queued lazily before CUDA initialises) and fork_rng(devices=[]) would not
        restore it, leaving the GPU dropout stream at module_seed instead of the fold seed.  Seeding the CPU
        generator alone leaves every CUDA generator untouched (protocol on the training device).
        """
        stats = _feature_stat_tensors(spec, feature_stats)
        legacy_embedding = self.binary_head.in_features
        node_specs = spec.node_column_specs()
        extra_nodes = len(node_specs)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(module_seed)
            # (a) sentinel: the spec is the only guard for shape-preserving flags (M2)
            self.register_buffer(
                "s16_spec_sha256",
                torch.tensor(list(bytes.fromhex(spec.sha256())), dtype=torch.uint8),
            )
            # (b) node-input widening + (c) M3 edge attributes
            edge_dim = 1 if spec.m3_edge_bpp else None
            fill_value = spec.m3_self_loop_fill if spec.m3_edge_bpp else "mean"
            for index in range(N_GAT_LAYERS):
                extra = extra_nodes if index == 0 else 0
                if extra or edge_dim is not None:
                    self.gat_layers[index] = _widen_gat(
                        self.gat_layers[index], extra, edge_dim, fill_value
                    )
            if extra_nodes:
                self.register_buffer("s16_node_mean", stats["node"][0])
                self.register_buffer("s16_node_std", stats["node"][1])
            # (d) M2b: CNN input 12 -> 16 channels
            if spec.cnn_pp_channels:
                self.local_convolution[0] = _widen_conv1d(
                    self.local_convolution[0], len(spec.cnn_channel_layout()) - 12
                )
            # (e) M1 motif encoder
            if spec.motif:
                self.s16_motif_encoder = nn.Sequential(
                    nn.Linear(MOTIF_SLOTS * MOTIF_FEATURES, MOTIF_ENCODER_WIDTH),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                )
            # (f) M6 head-scalar standardisation buffers
            if spec.head_scalars:
                self.register_buffer("s16_head_mean", stats["head_scalars"][0])
                self.register_buffer("s16_head_std", stats["head_scalars"][1])
            # (g) route 1 gap head / (h) route 4 FiLM (+ M4c competition) and their standardisation buffers
            if spec.gap_context_columns():
                self.register_buffer("s16_gap_mean", stats["gap_context"][0])
                self.register_buffer("s16_gap_std", stats["gap_context"][1])
            if spec.gap_route == "head":
                self.s16_gap_head = nn.Sequential(
                    nn.Linear(1, GAP_HEAD_WIDTH), nn.ReLU(), nn.Dropout(0.2)
                )
            if spec.gap_route == "film":
                width = self.batch_norm_layers[0].num_features
                generator = nn.Sequential(
                    nn.Linear(len(spec.gap_context_columns()), FILM_HIDDEN),
                    nn.ReLU(),
                    nn.Linear(FILM_HIDDEN, N_GAT_LAYERS * 2 * width),
                )
                with torch.no_grad():

                    # decay pulls toward identity rather than toward gamma = 0.
                    generator[2].weight.zero_()
                    generator[2].bias.zero_()
                self.s16_film = generator
            # (i) heads widened: legacy columns + bias copied
            extra_head = spec.head_dim() - legacy_embedding
            if extra_head:
                self.binary_head = _widen_linear(self.binary_head, extra_head)
                self.ordinal_head = _widen_linear(self.ordinal_head, extra_head)
                self.continuous_head = _widen_linear(self.continuous_head, extra_head)
            # (j) I8 C: the picture reader, built LAST so every other module's init equals the comparator's
            if spec.picture_input is not None:
                self.s16_picture_reader = picture_reader(len(PICTURE_LAYER_IDX[spec.picture_layers]),
                                                         size=picture_size(spec.picture_input))   # 6c
                if spec.picture_fix in ("init", "init_nodecay"):   # I8 C step 6b F1 (default init drew first)
                    kaiming_picture_reader(self.s16_picture_reader, module_seed)
        self.s16_spec = spec
        self._s16_carriers = [carrier for _, carrier in node_specs]
        self._s16_layout = spec.node_layout()
        self._s16_hub_column = (
            self._s16_layout.index("is_hub") if "is_hub" in self._s16_layout else None
        )

    # ------------------------------------------------------------------ s16 input handling

    def s16_node_input(self, data) -> torch.Tensor:
        """Legacy 8 columns unchanged + standardised extra columns; non-carrier nodes get 0 after standardisation."""
        x = data.x
        expected = N_LEGACY_NODE_COLUMNS + len(self._s16_carriers)
        if x.dim() != 2 or x.shape[1] != expected:
            raise RuntimeError(
                f"node input has {tuple(x.shape)}; the spec's node layout needs {expected} columns"
            )
        if not self._s16_carriers:
            return x
        standardized = (x[:, N_LEGACY_NODE_COLUMNS:] - self.s16_node_mean) / self.s16_node_std
        standardized = torch.where(
            s16_carrier_mask(x, self._s16_layout, self._s16_carriers),
            standardized,
            torch.zeros_like(standardized),
        )
        return torch.cat([x[:, :N_LEGACY_NODE_COLUMNS], standardized], dim=1)

    def _s16_graph_input(self, data, name: str, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        value = getattr(data, name, None)
        expected = (int(data.num_graphs), mean.shape[0])
        if value is None or tuple(value.shape) != expected:
            raise RuntimeError(
                f"graph tensor {name!r} has {None if value is None else tuple(value.shape)}; expected {expected}"
            )
        return (value - mean) / std

    def _encode_s16(self, data) -> tuple[torch.Tensor, torch.Tensor | None]:
        spec = self.s16_spec
        num_graphs = int(data.num_graphs)
        hub = None
        if spec.gap_route == "hub":

            # Without a hub the gap never reaches the model; a hub first would be read by the anchor pool.
            hub = data.x[:, self._s16_hub_column] > 0.5
            ptr = getattr(data, "ptr", None)
            if ptr is None or not torch.equal(hub.nonzero().view(-1), ptr[1:] - 1):
                raise RuntimeError(
                    "route 2 (hub) needs exactly one hub node per graph, appended last (is_hub rows == ptr[1:] - 1)"
                )
        x = self.s16_node_input(data)
        edge_attr = None
        if spec.m3_edge_bpp:
            edge_attr = getattr(data, "edge_attr", None)
            if edge_attr is None or tuple(edge_attr.shape) != (data.edge_index.shape[1], 1):
                raise RuntimeError("M3 edges need edge_attr [E, 1] aligned with edge_index")
        film = None
        if spec.gap_route == "film":
            gap = self._s16_graph_input(data, "gap_context", self.s16_gap_mean, self.s16_gap_std)
            film = self.s16_film(gap).view(num_graphs, N_GAT_LAYERS, 2, -1)
        for index, (layer, normalization) in enumerate(
            zip(self.gat_layers, self.batch_norm_layers)
        ):
            if edge_attr is None:
                x = layer(x, data.edge_index)
            else:
                x = layer(x, data.edge_index, edge_attr)
            x = normalization(F.relu(x))
            if film is not None:

                x = (1.0 + film[:, index, 0])[data.batch] * x + film[:, index, 1][data.batch]
            x = self.dropout(x)
        if hub is not None:

            letters = ~hub
            embedding = global_mean_pool(x[letters], data.batch[letters], size=num_graphs)
        else:
            embedding = global_mean_pool(x, data.batch)
        if self.use_target_pool:
            target_mask = data.x[:, 7] > 0.5
            target_batch = data.batch[target_mask]
            expected = torch.arange(
                embedding.shape[0], device=target_batch.device, dtype=target_batch.dtype
            )
            if target_batch.shape != expected.shape or not torch.equal(
                target_batch, expected
            ):
                raise RuntimeError(
                    "each graph must contain exactly one ordered target node"
                )
            embedding = torch.cat([embedding, x[target_mask]], dim=1)
        elif self.use_anchor_pool:
            embedding = torch.cat([embedding, x[data.ptr[:-1]]], dim=1)
        elif self.use_duplicate_pool:
            embedding = torch.cat([embedding, embedding], dim=1)
        if self.use_local and spec.picture_input is not None:   # I8 C: the picture replaces the strip (steps 1-2)
            local = self.s16_picture_reader(unpack_picture(data.picture, PICTURE_LAYER_IDX[spec.picture_layers]))
            embedding = local if self.local_only else torch.cat([embedding, local], dim=1)
        elif self.use_local:
            local_map = self.local_convolution(data.local_window)
            local = torch.cat(
                [
                    local_map[:, :, self.local_radius],
                    F.adaptive_max_pool1d(local_map, 1).squeeze(-1),
                ],
                dim=1,
            )
            embedding = local if self.local_only else torch.cat([embedding, local], dim=1)
        engagement = None
        if self.use_pair_context:
            standardized = (
                data.pair_context - self.pair_context_mean
            ) / self.pair_context_std
            pair_embedding = self.pair_context_encoder(standardized)
            engagement = torch.sigmoid(self.engagement_head(pair_embedding).view(-1))
            embedding = torch.cat([embedding, pair_embedding], dim=1)
        extras = []
        if spec.motif:
            motif = getattr(data, "motif", None)
            if motif is None or tuple(motif.shape) != (num_graphs, MOTIF_SLOTS, MOTIF_FEATURES):
                raise RuntimeError("M1 needs motif [B, 6, 17]")
            extras.append(
                self.s16_motif_encoder(motif.reshape(num_graphs, MOTIF_SLOTS * MOTIF_FEATURES))
            )
        if spec.head_scalars:
            extras.append(
                self._s16_graph_input(data, "head_scalars", self.s16_head_mean, self.s16_head_std)
            )
        if spec.gap_route == "head":
            extras.append(
                self.s16_gap_head(
                    self._s16_graph_input(data, "gap_context", self.s16_gap_mean, self.s16_gap_std)
                )
            )
        if extras:
            embedding = torch.cat([embedding, *extras], dim=1)
        return embedding, engagement

    def encode(self, data) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.s16_spec is not None:
            return self._encode_s16(data)
        x = data.x
        for layer, normalization in zip(self.gat_layers, self.batch_norm_layers):
            x = layer(x, data.edge_index)
            x = self.dropout(normalization(F.relu(x)))
        embedding = global_mean_pool(x, data.batch)
        if self.use_target_pool:
            target_mask = data.x[:, 7] > 0.5
            target_batch = data.batch[target_mask]
            expected = torch.arange(
                embedding.shape[0], device=target_batch.device, dtype=target_batch.dtype
            )
            if target_batch.shape != expected.shape or not torch.equal(
                target_batch, expected
            ):
                raise RuntimeError(
                    "each graph must contain exactly one ordered target node"
                )
            embedding = torch.cat([embedding, x[target_mask]], dim=1)
        elif self.use_anchor_pool:
            embedding = torch.cat([embedding, x[data.ptr[:-1]]], dim=1)
        elif self.use_duplicate_pool:
            embedding = torch.cat([embedding, embedding], dim=1)
        if self.use_local:
            local_map = self.local_convolution(data.local_window)
            local = torch.cat(
                [
                    local_map[:, :, self.local_radius],
                    F.adaptive_max_pool1d(local_map, 1).squeeze(-1),
                ],
                dim=1,
            )
            if self.local_only:
                # CNN-ONLY: the head sees ONLY the local embedding; the GAT/global-mean
                # (and any pool/context) branch computed above is intentionally discarded,
                # so no graph signal reaches binary_head/ordinal_head/continuous_head.
                embedding = local
            else:
                embedding = torch.cat([embedding, local], dim=1)
        engagement = None
        if self.use_pair_context:
            standardized = (
                data.pair_context - self.pair_context_mean
            ) / self.pair_context_std
            pair_embedding = self.pair_context_encoder(standardized)
            engagement = torch.sigmoid(self.engagement_head(pair_embedding).view(-1))
            embedding = torch.cat([embedding, pair_embedding], dim=1)
        return embedding, engagement

    def forward(self, data) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embedding, _ = self.encode(data)
        return (
            self.binary_head(embedding).view(-1),
            self.ordinal_head(embedding),
            torch.sigmoid(self.continuous_head(embedding).view(-1)),
        )

    def forward_with_engagement(
        self, data
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        embedding, engagement = self.encode(data)
        if engagement is None:
            raise RuntimeError("engagement output requested without pair context")
        return (
            self.binary_head(embedding).view(-1),
            self.ordinal_head(embedding),
            torch.sigmoid(self.continuous_head(embedding).view(-1)),
            engagement,
        )


def local_window(
    sequence: str, structure: str, target: int, radius: int = LOCAL_RADIUS
) -> torch.Tensor:
    """Encode target and helix-aligned partner windows for a local CNN."""

    base_index = {"A": 0, "G": 1, "C": 2, "T": 3, "U": 3, "N": 4}
    width = 2 * radius + 1
    values = torch.zeros((1, 12, width), dtype=torch.float32)
    values[:, 4, :] = 1.0
    values[:, 10, :] = 1.0
    partners = np.full(len(structure), -1, dtype=np.int64)
    stack = []
    for index, symbol in enumerate(structure):
        if symbol == "(":
            stack.append(index)
        elif symbol == ")" and stack:
            partner = stack.pop()
            partners[index] = partner
            partners[partner] = index
    target_partner = int(partners[target])
    for output_position, offset in enumerate(range(-radius, radius + 1)):
        partner_position = target_partner - offset if target_partner >= 0 else -1
        positions = (target + offset, partner_position)
        for channel_offset, source_position in zip((0, 6), positions):
            if not 0 <= source_position < len(sequence):
                continue
            values[0, channel_offset + 4, output_position] = 0.0
            values[
                0,
                channel_offset + base_index.get(sequence[source_position].upper(), 4),
                output_position,
            ] = 1.0
            values[0, channel_offset + 5, output_position] = float(
                structure[source_position] in "()"
            )
    return values


def shifted_local_position(sequence_length: int, target: int) -> int:
    """Choose a deterministic, nonoverlapping local-control anchor."""

    if not 0 <= target < sequence_length:
        raise ValueError("target outside sequence")
    for candidate in (target + LOCAL_CONTROL_SHIFT, target - LOCAL_CONTROL_SHIFT):
        if 0 <= candidate < sequence_length:
            return candidate
    return 0 if target >= sequence_length - 1 - target else sequence_length - 1


def attach_local_windows(
    graphs: list, table: pd.DataFrame, *, shifted: bool = False, radius: int = LOCAL_RADIUS
) -> None:
    if len(graphs) != len(table):
        raise RuntimeError("local-window graph/table length mismatch")
    for graph, row in zip(graphs, table.itertuples(index=False)):
        target = int(row.local_position)
        anchor = (
            shifted_local_position(len(row.sequence), target) if shifted else target
        )
        graph.local_window = local_window(row.sequence, row.structure, anchor, radius=radius)


def make_training_graphs(
    raw: pd.DataFrame,
    baseline,
    *,
    include_local: bool = True,
    shifted_local: bool = False,
    radius: int = LOCAL_RADIUS,
) -> list:
    graphs = []
    for row in raw.itertuples(index=False):
        graph = baseline.create_rna_graph(
            row.sequence, row.structure, int(row.local_position), 0
        )
        if graph is None:
            raise RuntimeError(f"unbuildable raw graph: {row.example_id}")
        state = 0 if row.editing_index < 1 else 2 if row.editing_index >= 15 else 1
        graph.ordinal_label = torch.tensor([state], dtype=torch.long)
        graph.editing_fraction = torch.tensor(
            [float(row.editing_index) / 100], dtype=torch.float32
        )
        graph.binary_mask = torch.tensor([state != 1], dtype=torch.bool)
        graph.binary_label = torch.tensor([state == 2], dtype=torch.float32)
        if include_local:
            target = int(row.local_position)
            anchor = (
                shifted_local_position(len(row.sequence), target)
                if shifted_local
                else target
            )
            graph.local_window = local_window(row.sequence, row.structure, anchor, radius=radius)
        graphs.append(graph)
    return graphs


def pair_context_table(raw: pd.DataFrame) -> pd.DataFrame:
    pairs = raw.drop_duplicates("pair_id").copy()
    rows = []
    for row in pairs.itertuples(index=False):
        values = pair_intrinsic_features(pd.Series(row._asdict()))
        rows.append({"pair_id": row.pair_id, **values})
    result = pd.DataFrame(rows)
    observed = set(result) - {"pair_id"}
    if observed != set(PAIR_CONTEXT_COLUMNS):
        raise RuntimeError("unexpected pair-context feature schema")
    high_low = raw[(raw["editing_index"] < 1) | (raw["editing_index"] >= 15)].copy()
    high_low["high"] = high_low["editing_index"] >= 15
    engagement = (
        high_low.groupby("pair_id")["high"].mean().rename("engagement_fraction")
    )
    result = result.merge(engagement, on="pair_id", how="left", validate="one_to_one")
    # Pairs containing only intermediate sites are never sampled by a binary
    # mode. Keep their static context buildable while giving the unused
    # auxiliary target a finite placeholder.
    result["engagement_fraction"] = result["engagement_fraction"].fillna(0.0)
    if result[list(PAIR_CONTEXT_COLUMNS)].isna().any().any():
        raise RuntimeError("non-finite pair-context feature")
    return result


def attach_pair_context(
    graphs: list, table: pd.DataFrame, pair_context: pd.DataFrame
) -> None:
    if len(graphs) != len(table):
        raise RuntimeError("pair-context graph/table length mismatch")
    lookup = pair_context.set_index("pair_id")
    missing = set(table["pair_id"]) - set(lookup.index)
    if missing:
        raise RuntimeError(f"missing pair context for {len(missing)} pairs")
    for graph, pair_id in zip(graphs, table["pair_id"]):
        row = lookup.loc[pair_id]
        graph.pair_context = torch.tensor(
            row[list(PAIR_CONTEXT_COLUMNS)].to_numpy(dtype=np.float32)[None, :]
        )
        graph.engagement_fraction = torch.tensor(
            [float(row["engagement_fraction"])], dtype=torch.float32
        )


def create_model(
    device: torch.device,
    mode: str | ArchSpec,
    pair_context_mean: torch.Tensor | None = None,
    pair_context_std: torch.Tensor | None = None,
    *,
    feature_stats: dict | None = None,
    module_seed: int | None = None,
):
    """`mode` is a legacy mode, an s16 arm label or an ArchSpec.  Legacy specs build the 76d3583 model verbatim
    (module_seed is ignored for them); s16 module specs need module_seed (fold_seed + 7,000,000)."""
    spec = as_spec(mode)
    model = MultiTaskGAT(
        **spec.legacy_kwargs(),
        pair_context_mean=pair_context_mean,
        pair_context_std=pair_context_std,
        spec=spec,
        feature_stats=feature_stats,
        module_seed=module_seed if spec.new_flags_on() else None,
    ).to(device)
    if spec.picture_fix in ("nodecay", "init_nodecay"):   # I8 C step 6b F2: no weight decay on the reader only
        named = list(model.named_parameters())
        reader = [p for n, p in named if n.startswith("s16_picture_reader.")]
        rest = [p for n, p in named if not n.startswith("s16_picture_reader.")]
        if not reader:
            raise RuntimeError("picture_fix nodecay: the model has no s16_picture_reader parameters")
        optimizer = torch.optim.Adam([{"params": rest}, {"params": reader, "weight_decay": 0.0}],
                                     lr=1e-3, weight_decay=1e-4)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    return model, optimizer


def load_model(path: Path, device: torch.device, expect: str | ArchSpec | None = None):
    """Rebuild a checkpoint's model from its stored config: spec_from_config -> create_model -> (arms: sentinel
    bytes checked BEFORE loading) -> load_state_dict(strict=True) -> (arms: standardisation buffers == config echo).
    Returns (model, spec, saved)."""
    saved = torch_load(Path(path), device)
    config = saved["config"]
    spec = spec_from_config(config)
    if expect is not None and as_spec(expect) != spec:
        raise RuntimeError(f"{path}: stored spec differs from the expected spec")
    model, _ = create_model(device, spec, module_seed=0)
    state = saved["model_state"]
    if spec.new_flags_on():
        sentinel = state.get("s16_spec_sha256")
        if sentinel is None or bytes(sentinel.cpu().tolist()) != bytes.fromhex(config["arch_spec_sha256"]):
            raise RuntimeError(f"{path}: s16 sentinel does not match the stored spec")
        if config["arch_spec_sha256"] != spec.sha256():
            raise RuntimeError(f"{path}: stored spec hash differs from the rebuilt spec")
    elif "s16_spec_sha256" in state:
        raise RuntimeError(f"{path}: s16 checkpoint without an s16 spec")
    model.load_state_dict(state, strict=True)
    if spec.new_flags_on():
        assert_feature_stats_match(model, config.get("feature_stats"))
    return model, spec, saved


def sample_epoch_indices(
    state_indices: dict[int, np.ndarray],
    sample_size: int,
    mode: str | ArchSpec,
    rng: np.random.Generator,
    pair_values: np.ndarray | None = None,
) -> np.ndarray:
    spec = as_spec(mode)
    states = (tuple(range(len(spec.level_bins) + 1)) if spec.level_bins is not None   # I3 W5: level bins
              else (0, 2) if spec.supervision == "binary" else (0, 1, 2))
    counts = [sample_size // len(states)] * len(states)
    for index in range(sample_size % len(states)):
        counts[index] += 1
    selected = []
    for state, count in zip(states, counts):
        available = state_indices[state]
        if not len(available):
            raise RuntimeError(f"no training observations for ordinal state {state}")
        if spec.sampler != "pair_first":
            selected.append(
                rng.choice(available, size=count, replace=count > len(available))
            )
            continue
        if pair_values is None:
            raise ValueError("pair-balanced sampling requires pair_values")
        available_pairs = pair_values[available]
        unique_pairs = np.unique(available_pairs)
        sampled_pairs = rng.choice(unique_pairs, size=count, replace=True)
        by_pair = {pair: available[available_pairs == pair] for pair in unique_pairs}
        selected.append(
            np.asarray([rng.choice(by_pair[pair]) for pair in sampled_pairs])
        )
    return rng.permutation(np.concatenate(selected))


def weighted_binary_loss(
    binary_logit: torch.Tensor,
    binary_label: torch.Tensor,
    weight: torch.Tensor,
    binary_mask: torch.Tensor,
) -> torch.Tensor:
    """I3 A6: sum(w * bce) / sum(w) over the binary-masked rows (pre-registered normalisation), computed as
    PyTorch's weighted mean sum(w * bce) / n times n / sum(w).  With all weights 1 the factor is exactly 1.0 and the
    weighted mean is the original call's kernel, so loss AND gradient are bit-identical to the unweighted masked
    mean (a plain sum(w*l)/sum(w) is not: its gradient multiplies by 1/n instead of dividing by n).  A batch whose
    binary rows all have w = 0 gives loss 0 and zero gradients (factor 0)."""
    row_weight = weight[binary_mask]
    weighted_mean = F.binary_cross_entropy_with_logits(
        binary_logit[binary_mask], binary_label[binary_mask], weight=row_weight
    )
    rows = binary_mask.sum().to(row_weight.dtype)
    weight_sum = row_weight.sum()
    factor = torch.where(weight_sum > 0, rows / weight_sum, torch.zeros_like(weight_sum))
    return weighted_mean * factor


def train_epoch(
    model: MultiTaskGAT,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    mode: str | ArchSpec,
    device: torch.device,
) -> dict[str, float]:
    spec = as_spec(mode)
    model.train()
    totals = {"loss": [], "binary": [], "ordinal": [], "continuous": []}
    if spec.engagement:
        totals["engagement"] = []
    band_rows = []   # I3 A6: drawn binary rows with weight != 1, per batch (only when binary_weight_band is set)
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        if spec.engagement:
            binary_logit, ordinal_logit, continuous, engagement = (
                model.forward_with_engagement(batch)
            )
            engagement_loss = F.huber_loss(
                engagement,
                batch.engagement_fraction.view(-1),
                delta=0.1,
            )
        else:
            binary_logit, ordinal_logit, continuous = model(batch)
            engagement_loss = torch.zeros((), device=device)
        binary_mask = batch.binary_mask.view(-1).bool()
        if spec.binary_weight_band is None:
            binary_loss = F.binary_cross_entropy_with_logits(
                binary_logit[binary_mask], batch.binary_label.view(-1)[binary_mask]
            )
        else:
            row_weight = batch.loss_w.view(-1)
            binary_loss = weighted_binary_loss(
                binary_logit, batch.binary_label.view(-1), row_weight, binary_mask
            )
            band_rows.append(int((row_weight[binary_mask] != 1).sum()))
        if spec.supervision == "binary":
            ordinal_loss = torch.zeros((), device=device)
            continuous_loss = torch.zeros((), device=device)
            loss = binary_loss + 0.5 * engagement_loss
        else:
            ordinal_loss = F.cross_entropy(ordinal_logit, batch.ordinal_label.view(-1))
            if spec.regression_target is None:
                continuous_loss = F.huber_loss(
                    continuous, batch.editing_fraction.view(-1), delta=0.1
                )
                loss = binary_loss + 0.5 * ordinal_loss + 0.5 * continuous_loss
            else:   # I3 W4: regression only (binary / ordinal losses are logged, not trained)
                continuous_loss = F.huber_loss(
                    continuous, level_target(batch.editing_fraction.view(-1), spec.regression_target), delta=0.1
                )
                if spec.regression_target == "blend":   # I3 W5: + Huber on the raw fraction, back-transformed
                    f_raw = batch.editing_fraction.view(-1)
                    f_hat = (torch.pow(torch.full_like(continuous, 1001.0), continuous) - 1.0) / 1000.0
                    continuous_loss = 0.5 * continuous_loss + 0.5 * F.huber_loss(f_hat, f_raw, delta=0.1)
                loss = continuous_loss
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite multi-task loss")
        loss.backward()
        optimizer.step()
        values = [
            ("loss", loss),
            ("binary", binary_loss),
            ("ordinal", ordinal_loss),
            ("continuous", continuous_loss),
        ]
        if spec.engagement:
            values.append(("engagement", engagement_loss))
        for key, value in values:
            totals[key].append(float(value.detach().cpu()))
    if spec.binary_weight_band is None:
        return {key: float(np.mean(values)) for key, values in totals.items()}
    result = {key: float(np.mean(values)) for key, values in totals.items()}
    result["binary_band_rows"] = int(np.sum(band_rows))
    return result


def level_target(fraction: torch.Tensor, kind: str) -> torch.Tensor:
    """I3 W4: the regression target on the chosen scale (fraction = editing_index / 100)."""
    if kind == "raw":
        return fraction
    if kind in ("log", "blend"):   # blend: the output lives on the log scale (I3 W5)
        return torch.log10(1.0 + 1000.0 * fraction) / float(np.log10(1001.0))
    if kind == "logit":   # I3 W5
        p = (100.0 * fraction + 0.1) / 100.2
        return torch.clamp((torch.log(p / (1.0 - p)) / float(np.log(1001.0)) + 1.0) / 2.0, 0.0, 1.0)
    raise ValueError(f"regression_target {kind!r}")


@torch.no_grad()
def predict_level(
    model: MultiTaskGAT, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """I3 W4: the continuous head's output (sigmoid, in [0, 1]) as the score."""
    model.eval()
    scores, labels = [], []
    for batch in loader:
        batch = batch.to(device)
        _, _, continuous = model(batch)
        scores.extend(continuous.view(-1).cpu().tolist())
        labels.extend(batch.y.view(-1).int().cpu().tolist())
    return np.asarray(scores), np.asarray(labels)


@torch.no_grad()
def predict_level_rows(model: MultiTaskGAT, loader: DataLoader, device: torch.device) -> np.ndarray:
    """I3 W5: the continuous head's output for any rows (no label needed; e.g. the 1-15% band)."""
    model.eval()
    out = []
    for batch in loader:
        batch = batch.to(device)
        _, _, continuous = model(batch)
        out.extend(continuous.view(-1).cpu().tolist())
    return np.asarray(out)


def score_function(spec: ArchSpec):
    return predict_level if spec.regression_target is not None else predict_binary


@torch.no_grad()
def predict_binary(
    model: MultiTaskGAT, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probabilities, labels = [], []
    for batch in loader:
        batch = batch.to(device)
        binary_logit, _, _ = model(batch)
        probabilities.extend(torch.sigmoid(binary_logit).cpu().tolist())
        labels.extend(batch.y.view(-1).int().cpu().tolist())
    return np.asarray(probabilities), np.asarray(labels)


@torch.no_grad()
def predict_binary_and_engagement(
    model: MultiTaskGAT, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    probabilities, labels, engagement_values = [], [], []
    for batch in loader:
        batch = batch.to(device)
        binary_logit, _, _, engagement = model.forward_with_engagement(batch)
        probabilities.extend(torch.sigmoid(binary_logit).cpu().tolist())
        labels.extend(batch.y.view(-1).int().cpu().tolist())
        engagement_values.extend(engagement.cpu().tolist())
    return (
        np.asarray(probabilities),
        np.asarray(labels),
        np.asarray(engagement_values),
    )


def append_history(path: Path, row: dict) -> None:
    write_header = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run_fold(
    canonical: pd.DataFrame,
    canonical_graphs: list,
    raw: pd.DataFrame,
    raw_graphs: list,
    pair_context: pd.DataFrame,
    context: str,
    mode: str,
    outer_fold: int,
    epochs: int,
    batch_size: int,
    checkpoint_every: int,
    seed: int,
    device: torch.device,
    output_dir: Path,
    *,
    spec: ArchSpec | None = None,
) -> pd.DataFrame:
    # `mode` is the LABEL (directory name, outer["mode"], registry); every behaviour reads the spec.
    if spec is None:
        spec = resolve_label(mode)
    elif as_spec(spec) != resolve_label(mode):
        raise ValueError(f"spec passed to run_fold differs from the registered spec of {mode!r}")
    inner_fold = (outer_fold + 1) % 5
    canonical_masks = {
        "train": ~canonical["development_fold"].isin([outer_fold, inner_fold]),
        "selection": canonical["development_fold"] == inner_fold,
        "outer": canonical["development_fold"] == outer_fold,
    }
    raw_train_mask = ~raw["development_fold"].isin([outer_fold, inner_fold])
    pair_sets = {
        "raw_train": set(raw.loc[raw_train_mask, "pair_id"]),
        "selection": set(canonical.loc[canonical_masks["selection"], "pair_id"]),
        "outer": set(canonical.loc[canonical_masks["outer"], "pair_id"]),
    }
    if (
        pair_sets["raw_train"] & pair_sets["selection"]
        or pair_sets["raw_train"] & pair_sets["outer"]
        or pair_sets["selection"] & pair_sets["outer"]
    ):
        raise RuntimeError("pair leakage in multi-task fold")
    selection_indices = np.flatnonzero(canonical_masks["selection"].to_numpy())
    outer_indices = np.flatnonzero(canonical_masks["outer"].to_numpy())
    raw_train_indices = np.flatnonzero(raw_train_mask.to_numpy())
    raw_states = np.where(
        raw["editing_index"].to_numpy() < 1,
        0,
        np.where(raw["editing_index"].to_numpy() >= 15, 2, 1),
    )
    state_indices = {
        state: raw_train_indices[raw_states[raw_train_indices] == state]
        for state in (0, 1, 2)
    }
    guard_strata = raw_states
    if spec.level_bins is not None:   # I3 W5: strata = editing-level bins instead of the 3 states
        guard_strata = np.digitize(raw["editing_index"].to_numpy(dtype=np.float64),
                                   np.asarray(spec.level_bins, dtype=np.float64), right=False)
        state_indices = {b: raw_train_indices[guard_strata[raw_train_indices] == b]
                         for b in range(len(spec.level_bins) + 1)}
    per_epoch_samples = int(canonical_masks["train"].sum())
    epoch_sample_record = None
    if spec.epoch_sample_scale is not None:
        # I3 W3: per-epoch draw budget = round(s x N), N = the canonical training-row count just computed.  The
        # per-state counts follow sample_epoch_indices' rule (equal split, remainder to the first states).
        canonical_train_rows = per_epoch_samples
        per_epoch_samples = int(round(spec.epoch_sample_scale * canonical_train_rows))
        scaled_states = (tuple(range(len(spec.level_bins) + 1)) if spec.level_bins is not None
                         else (0, 2) if spec.supervision == "binary" else (0, 1, 2))
        scaled_counts = [per_epoch_samples // len(scaled_states)] * len(scaled_states)
        for index in range(per_epoch_samples % len(scaled_states)):
            scaled_counts[index] += 1
        epoch_sample_record = {
            "scale": spec.epoch_sample_scale,
            "rule": "per_epoch_samples = round(scale x canonical_train_rows); equal split over the states",
            "canonical_train_rows": canonical_train_rows,
            "per_epoch_samples": per_epoch_samples,
            "states": list(scaled_states),
            "per_state_draws": {f"state{s}": c for s, c in zip(scaled_states, scaled_counts)},
            "binary_baseline_per_state_draws": {
                "state0": canonical_train_rows - canonical_train_rows // 2,
                "state2": canonical_train_rows // 2,
            },
        }
    # S7b guard (CLONE ONLY): pair_mean/pair_std are consumed only by "_context"
    # models -- create_model wires them into the pair-context encoder buffers, which
    # are registered only when use_pair_context is True. For non-context modes they
    # are computed then discarded. run() now sets pair_context=None for those modes,
    # so this eager read would otherwise just relocate the :332 crash to here. Skip
    # it for non-context; the value is provably dead for those modes.
    if spec.pair_context:
        pair_context_indexed = pair_context.set_index("pair_id")
        training_pair_ids = sorted(pair_sets["raw_train"])
        training_pair_values = pair_context_indexed.loc[
            training_pair_ids, list(PAIR_CONTEXT_COLUMNS)
        ].to_numpy(dtype=np.float32)
        pair_mean = torch.tensor(training_pair_values.mean(axis=0), dtype=torch.float32)
        pair_std = torch.tensor(training_pair_values.std(axis=0), dtype=torch.float32)
        pair_std = torch.where(pair_std < 1e-8, torch.ones_like(pair_std), pair_std)
    else:
        pair_mean = None
        pair_std = None
    fold_dir = output_dir / mode / context / f"outer_{outer_fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    # Text fields derived from spec FIELDS in the 76d3583 if/elif order; key insertion order is the legacy one.
    config = {
        "context": context,
        "mode": mode,
        "outer_fold": outer_fold,
        "inner_fold": inner_fold,
        "epochs": epochs,
        "batch_size": batch_size,
        "per_epoch_samples": per_epoch_samples,
        "sampler": sampler_text(spec),
        "loss": loss_text(spec),
        "selection": "canonical inner-fold binary F1 and threshold" + (
            " on the continuous-head score (I3 W4 regression only)" if spec.regression_target is not None else ""),
        "canonical_test_access": False,
    }
    architecture = architecture_text(spec)
    if architecture is not None:
        config["architecture"] = architecture
    if spec.pair_context:
        config["pair_context_columns"] = PAIR_CONTEXT_COLUMNS
        config["pair_context_mean"] = pair_mean.tolist()
        config["pair_context_std"] = pair_std.tolist()
    feature_stats = None
    module_seed = None
    if is_arm(mode):

        # and its hash, layouts and seeds.  Legacy configs gain no key.
        arm_fold_seed = seed + 1000 * CONTEXTS.index(context) + outer_fold
        module_seed = arm_fold_seed + MODULE_SEED_OFFSET
        if spec.new_flags_on():
            stat_rows = raw_train_indices[np.isin(raw_states[raw_train_indices], (0, 2))]
            feature_stats = s16_feature_stats(spec, raw_graphs, stat_rows)
        config.update(
            arm_config_fields(
                spec,
                seed=seed,
                fold_seed=arm_fold_seed,
                module_seed=module_seed,
                feature_stats=feature_stats,
            )
        )
        if spec.gap_shuffle_seed is not None:
            # shuffled-gap control only: the ONE permutation the builder applied (same domain as run(): this
            # context's canonical + raw pair_ids), recorded in full
            config["gap_shuffle"] = gap_shuffle_record(spec, gap_shuffle_domain(context, canonical, raw))
    if spec.binary_weight_band is not None:
        # I3 A6: per-row binary-loss weight on every RAW graph, from the raw table's editing_index (percent).
        band_lo, band_hi, band_w = spec.binary_weight_band
        raw_ei = raw["editing_index"].to_numpy(dtype=np.float64)
        in_band = (raw_ei >= band_lo) & (raw_ei < band_hi)
        if len(raw_graphs) != len(raw):
            raise RuntimeError("binary_weight_band: raw graph / table length mismatch")
        for graph, value, flag in zip(raw_graphs, raw_ei, in_band):
            if abs(float(graph.editing_fraction.view(-1)[0]) * 100 - value) > 1e-3:
                raise RuntimeError("binary_weight_band: raw graph / editing_index row misalignment")
            graph.loss_w = torch.tensor([band_w if flag else 1.0], dtype=torch.float32)
        config["binary_weight_band"] = {
            "lo": band_lo,
            "hi": band_hi,
            "weight": band_w,
            "rule": "lo <= editing_index < hi -> weight, else 1 (raw training rows)",
            "normalisation": "binary loss = sum(w * bce) / sum(w) over the batch's binary rows",
            "raw_rows_in_band": int(in_band.sum()),
            "raw_train_state0_rows": int(len(state_indices[0])),
            "raw_train_state0_rows_in_band": int(in_band[state_indices[0]].sum()),
        }
    if epoch_sample_record is not None:
        config["epoch_sample_scale"] = epoch_sample_record   # I3 W3
    config_path = fold_dir / "config.json"
    serialized = json.dumps(config, indent=2, sort_keys=True) + "\n"
    if config_path.exists() and config_path.read_text() != serialized:
        raise RuntimeError(f"refusing incompatible resume: {config_path}")
    config_path.write_text(serialized)
    selection_loader = DataLoader(
        [canonical_graphs[index] for index in selection_indices],
        batch_size=batch_size,
        shuffle=False,
    )
    outer_loader = DataLoader(
        [canonical_graphs[index] for index in outer_indices],
        batch_size=batch_size,
        shuffle=False,
    )
    # Keep initialization comparable across supervision/sampler variants.
    fold_seed = seed + 1000 * CONTEXTS.index(context) + outer_fold
    configure(fold_seed, threads=8)
    sample_rng = np.random.default_rng(fold_seed + 700_000)
    model, optimizer = create_model(
        device,
        spec,
        pair_mean,
        pair_std,
        feature_stats=feature_stats,
        module_seed=module_seed,
    )
    best_path = fold_dir / "best.pth"
    last_path = fold_dir / "last.pth"
    history_path = fold_dir / "history.csv"
    best = {"f1": -1.0, "epoch": 0, "threshold": None}
    start_epoch = 1
    if last_path.exists():
        saved = torch_load(last_path, device)
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        restore_rng_state(saved["rng_state"])
        sample_rng.bit_generator.state = saved["sample_rng_state"]
        best = saved["best"]
        start_epoch = int(saved["epoch"]) + 1
    for epoch in range(start_epoch, epochs + 1):
        started = time.time()
        sampled = sample_epoch_indices(
            state_indices,
            per_epoch_samples,
            spec,
            sample_rng,
            pair_values=raw["pair_id"].to_numpy(),
        )
        if epoch_sample_record is not None:
            # I3 W3 guard: this epoch's draws per state == the recorded counts (else the record would be false)
            drawn = np.bincount(guard_strata[sampled], minlength=max(3, len(epoch_sample_record["states"]))).tolist()
            want = [epoch_sample_record["per_state_draws"].get(f"state{s}", 0) for s in range(len(drawn))]
            if len(sampled) != per_epoch_samples or drawn != want:
                raise RuntimeError(f"epoch_sample_scale: epoch {epoch} drew {drawn} per state, recorded {want}")
        loader = DataLoader(
            [raw_graphs[index] for index in sampled],
            batch_size=batch_size,
            shuffle=False,
        )
        losses = train_epoch(model, loader, optimizer, spec, device)
        probability, labels = score_function(spec)(model, selection_loader, device)
        threshold, selection_f1 = choose_threshold(labels, probability)
        if selection_f1 > best["f1"] + 1e-6:
            best = {"f1": selection_f1, "epoch": epoch, "threshold": threshold}
            atomic_save(
                {"model_state": model.state_dict(), "best": best, "config": config},
                best_path,
            )
        append_history(
            history_path,
            {
                "epoch": epoch,
                **losses,
                "selection_f1": selection_f1,
                "selection_auroc": roc_auc_score(labels, probability),
                "selection_auprc": average_precision_score(labels, probability),
                "selection_threshold": threshold,
                "best_epoch": best["epoch"],
                "elapsed_sec": time.time() - started,
            },
        )
        if epoch % checkpoint_every == 0 or epoch == epochs:
            atomic_save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "rng_state": rng_state(),
                    "sample_rng_state": sample_rng.bit_generator.state,
                    "best": best,
                    "config": config,
                },
                last_path,
            )
        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            print(
                f"[{mode} {context} outer={outer_fold}] {epoch}/{epochs} "
                f"loss={losses['loss']:.5f} selection_f1={selection_f1:.5f} "
                f"best={best['epoch']}",
                flush=True,
            )
    saved = torch_load(best_path, device)
    model.load_state_dict(saved["model_state"])
    if spec.engagement:
        selection_probability, selection_labels, _ = predict_binary_and_engagement(
            model, selection_loader, device
        )
    else:
        selection_probability, selection_labels = score_function(spec)(
            model, selection_loader, device
        )
    baseline_selection_recall = recall_score(
        selection_labels,
        canonical.loc[canonical_masks["selection"], "baseline_oof_prediction"],
        zero_division=0,
    )
    recall_threshold = matched_recall_threshold(
        selection_labels, selection_probability, baseline_selection_recall
    )
    if spec.engagement:
        probability, labels, predicted_engagement = predict_binary_and_engagement(
            model, outer_loader, device
        )
    else:
        probability, labels = score_function(spec)(model, outer_loader, device)
    threshold = float(saved["best"]["threshold"])
    outer = canonical.iloc[outer_indices][
        [
            "example_id",
            "context",
            "pair_id",
            "pair_local_key",
            "label",
            "development_fold",
            "baseline_oof_probability",
            "baseline_oof_prediction",
        ]
    ].copy()
    if not np.array_equal(outer["label"].to_numpy(), labels):
        raise RuntimeError("multi-task outer prediction order mismatch")
    outer["mode"] = mode
    outer["probability"] = probability
    outer["threshold"] = threshold
    outer["prediction"] = (probability >= threshold).astype(int)
    outer["matched_recall_threshold"] = recall_threshold
    outer["matched_recall_prediction"] = (probability >= recall_threshold).astype(int)
    outer["inner_baseline_recall"] = baseline_selection_recall
    outer["best_epoch"] = int(saved["best"]["epoch"])
    if spec.engagement:
        outer["predicted_engagement"] = predicted_engagement
        engagement_lookup = pair_context.set_index("pair_id")["engagement_fraction"]
        outer["observed_engagement"] = outer["pair_id"].map(engagement_lookup)
    outer.to_parquet(fold_dir / "outer_predictions.parquet", index=False)
    if spec.regression_target is not None:
        raw_outer = np.flatnonzero((raw["development_fold"] == outer_fold).to_numpy())
        all_loader = DataLoader([raw_graphs[i] for i in raw_outer], batch_size=batch_size, shuffle=False)
        allrows = raw.iloc[raw_outer][["example_id", "context", "pair_id", "pair_local_key",
                                       "development_fold", "editing_index"]].copy()
        allrows["mode"] = mode
        allrows["level_score"] = predict_level_rows(model, all_loader, device)
        allrows["best_epoch"] = int(saved["best"]["epoch"])
        allrows.to_parquet(fold_dir / "outer_allrows_predictions.parquet", index=False)
    return outer


def open_feature_store(spec: ArchSpec, feature_root: Path | None):
    """The verified E5 store an arm consumes (protocol), or None for a spec with no s16 module.  An arm without
    --feature-root fails loudly; a flags-off run never opens a store."""
    if not spec.new_flags_on():
        return None
    if feature_root is None:
        raise ValueError(
            "this arm consumes the E5 feature store (feature_version "
            f"{spec.feature_version}): pass --feature-root <.../s16_retrain/features>"
        )
    return FeatureStore.open(feature_root, spec)


def bootstrap_delta(
    predictions: pd.DataFrame, replicates: int, seed: int
) -> pd.DataFrame:
    pairs = predictions["pair_id"].unique()
    values = predictions["pair_id"].to_numpy()
    indices = {pair: np.flatnonzero(values == pair) for pair in pairs}
    rng = np.random.default_rng(seed)
    rows = []
    for replicate in range(replicates):
        sampled = rng.choice(pairs, size=len(pairs), replace=True)
        subset = predictions.iloc[np.concatenate([indices[pair] for pair in sampled])]
        candidate = metrics(
            subset["label"], subset["probability"], subset["prediction"]
        )
        baseline = metrics(
            subset["label"],
            subset["baseline_oof_probability"],
            subset["baseline_oof_prediction"],
        )
        for name in (
            "auroc",
            "auprc",
            "f1",
            "precision",
            "recall",
            "specificity",
            "balanced_accuracy",
            "mcc",
            "brier",
        ):
            rows.append(
                {
                    "replicate": replicate,
                    "metric": name,
                    "difference": candidate[name] - baseline[name],
                }
            )
    return pd.DataFrame(rows)


def run(
    repository: Path,
    site_master_path: Path,
    raw_path: Path,
    context: str,
    mode: str,
    output_dir: Path,
    epochs: int,
    batch_size: int,
    checkpoint_every: int,
    bootstrap_replicates: int,
    seed: int,
    device: torch.device,
    only_fold: int | None = None,
    merge_only: bool = False,
    feature_root: Path | None = None,
) -> dict:
    # The label (`mode`) is resolved to its spec ONCE; every behaviour below reads spec fields.
    spec = resolve_label(mode)
    if spec.epoch_cap is not None and spec.epoch_cap != epochs:
        raise ValueError(f"{mode}: --epochs {epochs} != the arm's epoch_cap {spec.epoch_cap}")
    master = pd.read_parquet(site_master_path)
    if set(master["source_split"].unique()) - {"train", "valid"}:
        raise RuntimeError("multi-task site master contains a sealed split")
    canonical = master[master["context"] == context].copy().reset_index(drop=True)
    if canonical["baseline_oof_probability"].isna().any():
        raise RuntimeError(f"canonical baseline OOF is incomplete for {context}")
    raw = pd.read_parquet(raw_path)
    raw = raw[raw["context"] == context].copy().reset_index(drop=True)
    if set(raw["development_fold"].unique()) != set(range(5)):
        raise RuntimeError("raw multi-task table lacks five development folds")
    # short_context S8/S9 per-fold decomposition (CLONE ONLY):
    #   merge_only  -> skip all graphs/training; assemble the pooled OOF from the five
    #                  per-fold prediction files already on disk and fall through to the
    #                  IDENTICAL finalize/bootstrap/summary/register block below.
    #   only_fold=k -> build graphs, train exactly ONE outer fold as its own job
    #                  (run_fold writes outer_<k>/outer_predictions.parquet) and return.
    # Both keep the authors' numbers bit-identical to the monolithic run: each fold is
    # seeded solely by fold_seed = seed + 1000*ctx_index + outer_fold, and the merge
    # operates on the concatenated per-fold predictions with the same seed+2000/+3000.
    if merge_only:
        predictions = []
        for _k in range(5):
            _fp = output_dir / mode / context / f"outer_{_k}" / "outer_predictions.parquet"
            if not _fp.exists():
                raise RuntimeError(
                    f"merge_only: missing per-fold predictions for outer {_k}: {_fp}"
                )
            predictions.append(pd.read_parquet(_fp))
    else:
        # s16 E4: ONE shared builder (graph_builder.build_graph_set).  Flags off: the 76d3583 functions themselves
        # (build_graphs / attach_local_windows / make_training_graphs).  Arms: + module tensors from the verified E5

        store = open_feature_store(spec, feature_root)
        baseline = upstream_modules(repository)
        print(
            f"[{mode} {context}] building {len(canonical)} canonical and {len(raw)} raw graphs",
            flush=True,
        )
        canonical_report, raw_report = {}, {}
        # shuffled-gap control: ONE permutation domain (this context's canonical + raw pair_ids) for both builds
        shuffle_domain = (
            gap_shuffle_domain(context, canonical, raw) if spec.gap_shuffle_seed is not None else None
        )
        canonical_graphs = build_graph_set(
            canonical, role="labelled", spec=spec, baseline=baseline, store=store, report=canonical_report,
            gap_shuffle_domain=shuffle_domain,
        )
        raw_graphs = build_graph_set(
            raw, role="raw", spec=spec, baseline=baseline, store=store, report=raw_report,
            gap_shuffle_domain=shuffle_domain,
        )
        if store is not None:
            print(build_report_line(mode, context, "canonical", store, canonical_report), flush=True)
            print(build_report_line(mode, context, "raw", store, raw_report), flush=True)
        # S7b guard (CLONE ONLY): the pair-context feature (16-col geometry/intrinsic
        # MLP + engagement auxiliary head) is consumed ONLY by "_context" modes. On the
        # cropped short sequences, pair_intrinsic_features slices arms by PARENT genomic
        # lengths (median 299 nt) out of the cropped sequence (median 131 nt), emptying
        # one arm -> GC("") = NaN -> the :332 guard raises for EVERY mode, before any
        # epoch. Build/attach it only when the mode uses it; non-context modes skip it
        # entirely. See also the matching guard in run_fold (pair_mean/pair_std).
        if spec.pair_context:
            pair_context = pair_context_table(raw)
            attach_pair_context(canonical_graphs, canonical, pair_context)
            attach_pair_context(raw_graphs, raw, pair_context)
        else:
            pair_context = None
        if only_fold is not None:
            run_fold(
                canonical,
                canonical_graphs,
                raw,
                raw_graphs,
                pair_context,
                context,
                mode,
                int(only_fold),
                epochs,
                batch_size,
                checkpoint_every,
                seed,
                device,
                output_dir,
                spec=spec,
            )
            return {
                "scope": "single_fold",
                "context": context,
                "mode": mode,
                "outer_fold": int(only_fold),
            }
        predictions = [
            run_fold(
                canonical,
                canonical_graphs,
                raw,
                raw_graphs,
                pair_context,
                context,
                mode,
                outer_fold,
                epochs,
                batch_size,
                checkpoint_every,
                seed,
                device,
                output_dir,
                spec=spec,
            )
            for outer_fold in range(5)
        ]
    oof = pd.concat(predictions, ignore_index=True)
    destination = output_dir / mode / context
    oof_path = destination / "oof_predictions.parquet"
    oof.to_parquet(oof_path, index=False)
    candidate_metrics = metric_row(oof["label"], oof["probability"], oof["prediction"])
    baseline_metrics = metric_row(
        oof["label"], oof["baseline_oof_probability"], oof["baseline_oof_prediction"]
    )
    bootstrap = bootstrap_delta(oof, bootstrap_replicates, seed + 2000)
    bootstrap.to_parquet(destination / "pair_bootstrap.parquet", index=False)
    ci = (
        bootstrap.groupby("metric")["difference"]
        .quantile([0.025, 0.5, 0.975])
        .unstack()
        .reset_index()
        .rename(columns={0.025: "lower", 0.5: "median", 0.975: "upper"})
    )
    ci.to_csv(destination / "pair_bootstrap_ci.csv", index=False)
    matched_oof = oof.copy()
    matched_oof["prediction"] = matched_oof["matched_recall_prediction"]
    matched_bootstrap = bootstrap_delta(matched_oof, bootstrap_replicates, seed + 3000)
    matched_bootstrap.to_parquet(
        destination / "pair_bootstrap_matched_recall.parquet", index=False
    )
    matched_ci = (
        matched_bootstrap.groupby("metric")["difference"]
        .quantile([0.025, 0.5, 0.975])
        .unstack()
        .reset_index()
        .rename(columns={0.025: "lower", 0.5: "median", 0.975: "upper"})
    )
    matched_ci.to_csv(destination / "pair_bootstrap_matched_recall_ci.csv", index=False)
    summary = {
        "scope": "canonical train+valid outer-fold evaluation; raw development observations used only in non-held-out folds",
        "context": context,
        "mode": mode,
        "canonical_rows": len(canonical),
        "raw_training_pool_rows": len(raw),
        "pairs": int(canonical["pair_id"].nunique()),
        "epochs": epochs,
        "candidate_metrics": candidate_metrics,
        "candidate_matched_recall_metrics": metric_row(
            oof["label"], oof["probability"], oof["matched_recall_prediction"]
        ),
        "development_reference_metrics": baseline_metrics,
        "canonical_test_access": False,
    }
    if "predicted_engagement" in oof:
        pair_predictions = oof[
            ["pair_id", "observed_engagement", "predicted_engagement"]
        ].drop_duplicates("pair_id")
        summary["engagement_metrics"] = {
            "pairs": len(pair_predictions),
            "r2": float(
                r2_score(
                    pair_predictions["observed_engagement"],
                    pair_predictions["predicted_engagement"],
                )
            ),
            "mae": float(
                mean_absolute_error(
                    pair_predictions["observed_engagement"],
                    pair_predictions["predicted_engagement"],
                )
            ),
            "spearman": float(
                spearmanr(
                    pair_predictions["observed_engagement"],
                    pair_predictions["predicted_engagement"],
                ).statistic
            ),
        }
    (destination / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    register(
        repository,
        {
            "run_id": f"{mode}_oof_{context}_seed{seed}_epochs{epochs}_{output_dir.name}",
            "experiment_type": "natural_binary_or_multitask_grouped_oof",
            "context": context,
            "input_hashes": {
                "site_master": sha256_file(site_master_path),
                "raw_development_sites": sha256_file(raw_path),
            },
            "fold_definition": "five global pair folds; outer k; inner (k+1)%5",
            "seed": seed,
            "features": features_text(spec),
            "hyperparameters": {
                "mode": mode,
                "epochs": epochs,
                "batch_size": batch_size,
                "per_epoch_update_budget": (
                    "canonical training rows" if spec.epoch_sample_scale is None
                    else f"round({spec.epoch_sample_scale} x canonical training rows)"   # I3 W3
                ),
                **(
                    {"arch_spec": spec.to_dict(), "arch_spec_sha256": spec.sha256()}
                    if is_arm(mode)
                    else {}
                ),
            },
            "artifact": str(
                oof_path.relative_to(repository)
                if oof_path.is_relative_to(repository)
                else oof_path
            ),
            "metrics": summary,
            "canonical_test_access": False,
        },
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    parser.add_argument(
        "--site-master", type=Path, default=Path("data/derived/site_master.parquet")
    )
    parser.add_argument(
        "--raw-sites",
        type=Path,
        default=Path(
            "data/derived/cross_tissue/development_raw_individual_tissue_sites.parquet"
        ),
    )
    parser.add_argument("--context", choices=CONTEXTS, required=True)
    parser.add_argument("--mode", choices=MODES + tuple(S16_ARMS), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("experiments/runs/richer_supervision")
    )
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260821)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--single-outer-fold",
        type=int,
        default=None,
        choices=range(5),
        help="short_context S8/S9: train ONLY this outer fold as its own job; no merge/register.",
    )
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="short_context S8/S9: skip training; assemble OOF from the five per-fold files and finalize/register.",
    )
    parser.add_argument(
        "--feature-root",
        type=Path,
        default=None,
        help="s16 arms: the E5 features/ directory; the store <feature-root>/<feature_version> is verified (protocol).",
    )
    args = parser.parse_args()
    root = args.repository.resolve()

    def resolve(path: Path) -> Path:
        return path if path.is_absolute() else root / path

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    print(
        json.dumps(
            run(
                root,
                resolve(args.site_master),
                resolve(args.raw_sites),
                args.context,
                args.mode,
                resolve(args.output_dir),
                args.epochs,
                args.batch_size,
                args.checkpoint_every,
                args.bootstrap_replicates,
                args.seed,
                device,
                args.single_outer_fold,
                args.merge_only,
                feature_root=None if args.feature_root is None else resolve(args.feature_root),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
