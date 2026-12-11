
import gc
import time
import importlib
from pathlib import Path
from functools import partial
from collections import defaultdict

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from torch import nn

baseline_module = importlib.import_module(
    "models.R2Former_cpu"
)

gavit_module = importlib.import_module(
    "models.GAViT_cpu"
)

# ==============================
# Settings
# ==============================

SEED = 42
THREADS = 4
WARMUP = 20
REPEATS = 100

N = 250
CORR = 3

torch.set_num_threads(THREADS)
torch.set_num_interop_threads(1)

OUTPUT_DIR = Path("results/exp09_components")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIGS = [
    ("R2Former", baseline_module.R2Former, 6),
    ("GAViT", gavit_module.R2Former, 2),
]

# ==============================
# Model and inputs
# ==============================

def build_model(model_class, depth):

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
        num_patches=2 * N,
        input_dim=256,
        num_corr=CORR,
    ).cpu().eval()


def make_inputs():

    g = torch.Generator()
    g.manual_seed(SEED)

    x_global = torch.randn(
        1, 256, generator=g
    )

    y_global = torch.randn(
        1, 256, generator=g
    )

    x_local = torch.cat([
        torch.rand(1, N, 3, generator=g),
        torch.randn(1, N, 128, generator=g),
    ], dim=-1)

    y_local = torch.cat([
        torch.rand(1, N, 3, generator=g),
        torch.randn(1, N, 128, generator=g),
    ], dim=-1)

    return x_global, x_local, y_global, y_local


# ==============================
# Component timer
# ==============================

class ComponentTimer:

    def __init__(self):

        self.times = defaultdict(float)
        self.starts = {}
        self.handles = []

    def reset(self):

        self.times.clear()
        self.starts.clear()

    def register(self, module, category):

        def pre_hook(mod, inputs):

            self.starts[id(mod)] = (
                time.perf_counter_ns()
            )

        def post_hook(mod, inputs, output):

            end = time.perf_counter_ns()

            elapsed = (
                end - self.starts.pop(id(mod))
            ) / 1e6

            self.times[category] += elapsed

        self.handles.append(
            module.register_forward_pre_hook(
                pre_hook
            )
        )

        self.handles.append(
            module.register_forward_hook(
                post_hook
            )
        )

    def remove(self):

        for handle in self.handles:
            handle.remove()

        self.handles.clear()


# ==============================
# Profiling
# ==============================

def profile(config):

    name, model_class, depth = config

    print("\n" + "=" * 60)
    print("Model:", name)

    model = build_model(model_class, depth)
    inputs = make_inputs()

    timer = ComponentTimer()

    # Warm up without profiling hooks
    with torch.inference_mode():

        for _ in range(WARMUP):
            model(*inputs)

    # Register Transformer blocks
    for block in model.blocks:

        timer.register(
            block, "transformer_ms"
        )

    if hasattr(model, "blocks_2"):

        for block in model.blocks_2:

            timer.register(
                block, "transformer_ms"
            )

    # Register GAT layers
    if hasattr(model, "gat_layers"):

        for layer in model.gat_layers:

            timer.register(
                layer, "gat_ms"
            )

    # Measure actual kNN graph construction
    original_knn = gavit_module.knn_graph

    def timed_knn(*args, **kwargs):

        start = time.perf_counter_ns()

        result = original_knn(
            *args, **kwargs
        )

        elapsed = (
            time.perf_counter_ns() - start
        ) / 1e6

        timer.times["knn_ms"] += elapsed

        return result

    if name == "GAViT":

        gavit_module.knn_graph = timed_knn

    records = []

    try:

        with torch.inference_mode():

            for i in range(REPEATS):

                timer.reset()

                start = time.perf_counter_ns()

                output = model(*inputs)

                total = (
                    time.perf_counter_ns() - start
                ) / 1e6

                transformer = timer.times[
                    "transformer_ms"
                ]

                gat = timer.times["gat_ms"]
                knn = timer.times["knn_ms"]

                other = (
                    total - transformer - gat - knn
                )

                records.append({
                    "model": name,
                    "iteration": i + 1,
                    "transformer_ms": transformer,
                    "knn_ms": knn,
                    "gat_ms": gat,
                    "other_ms": other,
                    "total_ms": total,
                })

                if (i + 1) % 20 == 0:

                    print(
                        f"  {i + 1}/{REPEATS}"
                    )

            assert output[0].shape == (1, 2)
            assert output[1].shape == (1,)
            assert torch.isfinite(output[1]).all()

    finally:

        timer.remove()

        gavit_module.knn_graph = original_knn

    del model, inputs, output
    gc.collect()

    return records


# ==============================
# Main
# ==============================

def main():

    records = []

    for config in CONFIGS:

        records.extend(profile(config))

    df = pd.DataFrame(records)

    df.to_csv(
        OUTPUT_DIR / "raw_results.csv",
        index=False
    )

    metrics = [
        "transformer_ms",
        "knn_ms",
        "gat_ms",
        "other_ms",
        "total_ms",
    ]

    mean = df.groupby(
        "model", sort=False
    )[metrics].mean()

    std = df.groupby(
        "model", sort=False
    )[metrics].std()

    mean.to_csv(
        OUTPUT_DIR / "mean_results.csv"
    )

    std.to_csv(
        OUTPUT_DIR / "std_results.csv"
    )

    components = [
        "transformer_ms",
        "knn_ms",
        "gat_ms",
        "other_ms",
    ]

    percentage = mean[components].div(
        mean["total_ms"], axis=0
    ) * 100

    percentage.to_csv(
        OUTPUT_DIR / "percentage.csv"
    )

    # ==============================
    # Stacked bar figures
    # ==============================

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "pdf.fonttype": 42,
    })

    labels = [
        "Transformer",
        "kNN graph",
        "GAT",
        "Other operations",
    ]

    for normalized in [False, True]:

        data = (
            percentage if normalized
            else mean[components]
        )

        fig, ax = plt.subplots(
            figsize=(6.5, 4)
        )

        bottom = np.zeros(len(data))

        for component, label in zip(
            components, labels
        ):

            values = data[
                component
            ].to_numpy()

            ax.bar(
                data.index,
                values,
                bottom=bottom,
                label=label,
                width=0.5,
            )

            bottom += values

        ax.set_ylabel(
            "Runtime proportion (%)"
            if normalized
            else "Runtime (ms / pair)"
        )

        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

        fig.tight_layout()

        filename = (
            "component_percentage"
            if normalized
            else "component_latency"
        )

        fig.savefig(
            OUTPUT_DIR / f"{filename}.png",
            dpi=600,
            bbox_inches="tight"
        )

        fig.savefig(
            OUTPUT_DIR / f"{filename}.pdf",
            bbox_inches="tight"
        )

        plt.close(fig)

    report = (
        "COMPONENT-LEVEL PROFILING\n"
        "Configuration: B (matched inputs)\n"
        "Local patches: 250\n"
        "Num corr: 3\n"
        "Device: CPU\n"
        "Precision: FP32\n"
        "Threads: 4\n"
        "Batch size: 1\n"
        "Warm-up: 20\n"
        "Repetitions: 100\n"
        "Input: Synthetic descriptors\n"
        "Weights: Random initialization\n"
        "Timing: Forward hooks and kNN wrapper\n"
        "Other: Uninstrumented operations and "
        "profiling overhead\n"
        "\nMEAN RESULTS (ms)\n"
        + mean.to_string()
        + "\n\nSTANDARD DEVIATION (ms)\n"
        + std.to_string()
        + "\n\nRUNTIME PERCENTAGE (%)\n"
        + percentage.to_string()
    )

    (OUTPUT_DIR / "summary.txt").write_text(
        report, encoding="utf-8"
    )

    print("\n" + report)
    print("\nComponent profiling completed.")
    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
