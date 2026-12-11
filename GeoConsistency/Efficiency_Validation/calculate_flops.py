
import gc
from pathlib import Path
from functools import partial
from collections import defaultdict

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from torch import nn
from torch_geometric.nn import GATConv

from models.R2Former_cpu import R2Former
from models.GAViT_cpu import R2Former as GAViT


# ==============================
# Settings
# ==============================

SEED = 42
THREADS = 4

torch.set_num_threads(THREADS)
torch.set_num_interop_threads(1)

OUTPUT_DIR = Path("results/exp10")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIGS = [
    ("A", "R2Former", R2Former, 500, 5, 6),
    ("A", "GAViT", GAViT, 250, 3, 2),
    ("B", "R2Former", R2Former, 250, 3, 6),
    ("B", "GAViT", GAViT, 250, 3, 2),
]

CANDIDATES = [1, 5, 20, 50, 100]


# ==============================
# Model initialization
# ==============================

def build_model(model_class, n, corr, depth):

    torch.manual_seed(SEED)

    return model_class(
        img_size=(224, 224),
        decoder_embed_dim=32,
        decoder_depth=depth,
        decoder_num_heads=4,
        decoder_mlp_ratio=4.,
        decoder_norm_layer=partial(
            nn.LayerNorm, eps=1e-6
        ),
        embed_dim=32,
        num_classes=2,
        num_patches=2 * n,
        input_dim=256,
        num_corr=corr,
    ).cpu().eval()


def make_inputs(n):

    g = torch.Generator()
    g.manual_seed(SEED)

    x_global = torch.randn(
        1, 256, generator=g
    )

    y_global = torch.randn(
        1, 256, generator=g
    )

    x_local = torch.cat([
        torch.rand(1, n, 3, generator=g),
        torch.randn(1, n, 128, generator=g)
    ], dim=-1)

    y_local = torch.cat([
        torch.rand(1, n, 3, generator=g),
        torch.randn(1, n, 128, generator=g)
    ], dim=-1)

    return x_global, x_local, y_global, y_local


# ==============================
# Arithmetic FLOPs counter
# ==============================

class FLOPsCounter:

    def __init__(self):

        self.counts = defaultdict(int)
        self.details = []
        self.handles = []

    def add(self, name, category, flops, shape):

        flops = int(flops)

        self.counts[category] += flops

        self.details.append({
            "layer": name,
            "category": category,
            "input_shape": str(shape),
            "flops": flops,
        })

    # --------------------------
    # Standard Linear layers
    # --------------------------

    def linear_hook(self, name, category):

        def hook(module, inputs, output):

            x = inputs[0]

            vectors = (
                x.numel() // module.in_features
            )

            flops = (
                2 * vectors
                * module.in_features
                * module.out_features
            )

            self.add(
                name, category,
                flops, tuple(x.shape)
            )

        return hook

    # --------------------------
    # Transformer Attention
    # QK^T and AV only
    #
    # QKV and output projection
    # are counted by Linear hooks.
    # --------------------------

    def attention_hook(self, name):

        def hook(module, inputs, output):

            x = inputs[0]

            b, length, dim = x.shape

            flops = (
                4 * b * length * length * dim
            )

            self.add(
                name,
                "transformer_attention",
                flops,
                tuple(x.shape)
            )

        return hook

    # --------------------------
    # GAT major arithmetic
    # --------------------------

    def gat_hook(self, name):

        def hook(module, inputs, output):

            x = inputs[0]
            edge_index = inputs[1]

            nodes = x.shape[0]
            in_dim = x.shape[-1]

            heads = module.heads
            out_dim = module.out_channels

            edges = edge_index.shape[1]

            if module.add_self_loops:

                non_self = (
                    edge_index[0]
                    != edge_index[1]
                ).sum().item()

                edges = non_self + nodes

            # Linear feature projection
            projection = (
                2 * nodes * in_dim
                * heads * out_dim
            )

            # Source and target attention scores
            attention = (
                4 * nodes * heads * out_dim
                + edges * heads
            )

            # Weighted message aggregation
            aggregation = (
                2 * edges * heads * out_dim
            )

            self.add(
                name + ".projection",
                "gat_projection",
                projection,
                tuple(x.shape)
            )

            self.add(
                name + ".attention",
                "gat_attention",
                attention,
                tuple(x.shape)
            )

            self.add(
                name + ".aggregation",
                "gat_aggregation",
                aggregation,
                tuple(x.shape)
            )

        return hook

    # --------------------------
    # Register hooks
    # --------------------------

    def register(self, model):

        gat_prefixes = [
            name
            for name, module
            in model.named_modules()
            if isinstance(module, GATConv)
        ]

        for name, module in model.named_modules():

            # Avoid double counting GAT projection
            inside_gat = any(
                name.startswith(prefix + ".")
                for prefix in gat_prefixes
            )

            if isinstance(module, GATConv):

                self.handles.append(
                    module.register_forward_hook(
                        self.gat_hook(name)
                    )
                )

            elif isinstance(module, nn.Linear):

                if inside_gat:
                    continue

                category = (
                    "transformer_linear"
                    if name.startswith(
                        ("blocks.", "blocks_2.")
                    )
                    else "other_linear"
                )

                self.handles.append(
                    module.register_forward_hook(
                        self.linear_hook(
                            name, category
                        )
                    )
                )

            elif (
                name.endswith(".attn")
                and hasattr(module, "qkv")
                and hasattr(module, "num_heads")
            ):

                self.handles.append(
                    module.register_forward_hook(
                        self.attention_hook(name)
                    )
                )

    def remove(self):

        for handle in self.handles:
            handle.remove()

        self.handles.clear()


# ==============================
# Profile one configuration
# ==============================

def profile(config):

    group, name, model_class, n, corr, depth = config

    print("\n" + "=" * 60)
    print("Configuration:", group)
    print("Model:", name)

    model = build_model(
        model_class, n, corr, depth
    )

    inputs = make_inputs(n)

    counter = FLOPsCounter()
    counter.register(model)

    try:

        with torch.inference_mode():

            output = model(*inputs)

            assert output[0].shape == (1, 2)
            assert output[1].shape == (1,)
            assert torch.isfinite(output[1]).all()

    finally:

        counter.remove()

    # Local descriptor correlation matrix
    # [N,128] @ [128,N]

    counter.add(
        "local_correlation",
        "local_correlation",
        2 * n * n * 128,
        (1, n, 128)
    )

    categories = [
        "local_correlation",
        "transformer_linear",
        "transformer_attention",
        "gat_projection",
        "gat_attention",
        "gat_aggregation",
        "other_linear",
    ]

    record = {
        "configuration": group,
        "model": name,
        "num_local": n,
        "num_corr": corr,
        "depth": depth,
        "parameters": sum(
            p.numel()
            for p in model.parameters()
        ),
    }

    for category in categories:

        record[category + "_gflops"] = (
            counter.counts[category] / 1e9
        )

    total = sum(
        counter.counts.values()
    )

    record["total_gflops"] = total / 1e9

    record["total_gmacs_equivalent"] = (
        total / 2e9
    )

    details = []

    for item in counter.details:

        details.append({
            "configuration": group,
            "model": name,
            **item,
        })

    print(
        f"Major arithmetic GFLOPs / pair: "
        f"{total / 1e9:.6f}"
    )

    for category in categories:

        print(
            f"  {category}: "
            f"{counter.counts[category] / 1e9:.6f}"
        )

    del model, inputs, output
    gc.collect()

    return record, details


# ==============================
# Main experiment
# ==============================

def main():

    records = []
    details = []

    for config in CONFIGS:

        record, layer_details = profile(config)

        records.append(record)
        details.extend(layer_details)

    df = pd.DataFrame(records)

    df.to_csv(
        OUTPUT_DIR / "flops_per_pair.csv",
        index=False
    )

    pd.DataFrame(details).to_csv(
        OUTPUT_DIR / "layer_details.csv",
        index=False
    )

    # --------------------------
    # Candidate scaling
    # --------------------------

    scaling = []

    for record in records:

        for k in CANDIDATES:

            scaling.append({
                "configuration":
                    record["configuration"],
                "model": record["model"],
                "candidates": k,
                "gflops_per_pair":
                    record["total_gflops"],
                "gflops_per_query":
                    record["total_gflops"] * k,
            })

    scaling_df = pd.DataFrame(scaling)

    scaling_df.to_csv(
        OUTPUT_DIR / "candidate_flops.csv",
        index=False
    )

    # --------------------------
    # Model comparison
    # --------------------------

    comparison = []

    for group in ["A", "B"]:

        sub = df[
            df["configuration"] == group
        ]

        r = sub[
            sub["model"] == "R2Former"
        ]["total_gflops"].iloc[0]

        g = sub[
            sub["model"] == "GAViT"
        ]["total_gflops"].iloc[0]

        comparison.append({
            "configuration": group,
            "R2Former_gflops": r,
            "GAViT_gflops": g,
            "flops_ratio": r / g,
            "reduction_percent":
                (1 - g / r) * 100,
        })

    comparison_df = pd.DataFrame(comparison)

    comparison_df.to_csv(
        OUTPUT_DIR / "comparison.csv",
        index=False
    )

    # --------------------------
    # Figures
    # --------------------------

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "pdf.fonttype": 42,
    })

    components = [
        "local_correlation_gflops",
        "transformer_linear_gflops",
        "transformer_attention_gflops",
        "gat_projection_gflops",
        "gat_attention_gflops",
        "gat_aggregation_gflops",
        "other_linear_gflops",
    ]

    labels = [
        "Local correlation",
        "Transformer linear",
        "Transformer attention",
        "GAT projection",
        "GAT attention",
        "GAT aggregation",
        "Other linear",
    ]

    fig, ax = plt.subplots(
        figsize=(8, 4.5)
    )

    x = np.arange(len(df))
    bottom = np.zeros(len(df))

    for component, label in zip(
        components, labels
    ):

        values = df[component].to_numpy()

        ax.bar(
            x, values,
            bottom=bottom,
            label=label
        )

        bottom += values

    ax.set_xticks(x)

    ax.set_xticklabels([
        "A: R2Former",
        "A: GAViT",
        "B: R2Former",
        "B: GAViT",
    ])

    ax.set_ylabel(
        "Major arithmetic GFLOPs / pair"
    )

    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    fig.tight_layout()

    for ext in ["png", "pdf"]:

        fig.savefig(
            OUTPUT_DIR /
            f"flops_breakdown.{ext}",
            dpi=600,
            bbox_inches="tight"
        )

    plt.close(fig)

    fig, axes = plt.subplots(
        1, 2, figsize=(10, 4)
    )

    for ax, group in zip(axes, ["A", "B"]):

        for name in ["R2Former", "GAViT"]:

            sub = scaling_df[
                (scaling_df["configuration"] == group)
                & (scaling_df["model"] == name)
            ]

            ax.plot(
                sub["candidates"],
                sub["gflops_per_query"],
                marker="o",
                label=name
            )

        ax.set_xlabel("Number of candidates")

        ax.set_ylabel(
            "Major arithmetic GFLOPs / query"
        )

        ax.set_title(
            "A: Historical settings"
            if group == "A"
            else "B: Matched inputs"
        )

        ax.grid(alpha=0.25)
        ax.legend()

    fig.tight_layout()

    for ext in ["png", "pdf"]:

        fig.savefig(
            OUTPUT_DIR /
            f"candidate_flops.{ext}",
            dpi=600,
            bbox_inches="tight"
        )

    plt.close(fig)

    # --------------------------
    # Report
    # --------------------------

    report = (
        "EXPERIMENT 10: FLOPs RECALCULATION\n"
        "Scope: Reranking module only\n"
        "Convention: 1 MAC = 2 FLOPs\n"
        "Input: Synthetic descriptors\n"
        "Weights: Random initialization\n"
        "Linear and attention dimensions: "
        "Captured during forward\n"
        "GAT: Major arithmetic estimate\n"
        "Candidate scaling: Analytical multiplication\n"
        "Feature extraction: Excluded\n"
        "Global retrieval: Excluded\n"
        "kNN search arithmetic: Not counted\n"
        "Sorting and indexing: Not counted\n"
        "Softmax, normalization, activations, "
        "bias additions, pooling and positional "
        "encoding: Not counted\n"
        "This is not an exhaustive operation count.\n"
        "\nFLOPs PER PAIR\n"
        + df.to_string(index=False)
        + "\n\nMODEL COMPARISON\n"
        + comparison_df.to_string(index=False)
        + "\n\nCANDIDATE FLOPs\n"
        + scaling_df.to_string(index=False)
    )

    (OUTPUT_DIR / "summary.txt").write_text(
        report, encoding="utf-8"
    )

    print("\n" + report)
    print("\nExperiment 10 completed.")
    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
