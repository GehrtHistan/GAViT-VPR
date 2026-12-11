
import gc
import time
import platform
from pathlib import Path
from functools import partial

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import psutil

from torch import nn
from models.R2Former_cpu import R2Former
from models.GAViT_cpu import R2Former as GAViT


# ==============================
# Experiment settings
# ==============================

SEED = 42
THREADS = 4
WARMUP = 20
REPEATS = 100

torch.set_num_threads(THREADS)
torch.set_num_interop_threads(1)

OUTPUT_DIR = Path("results/exp07")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIGS = [
    ("A", "R2Former", R2Former, 500, 5, 6),
    ("A", "GAViT", GAViT, 250, 3, 2),
    ("B", "R2Former", R2Former, 250, 3, 6),
    ("B", "GAViT", GAViT, 250, 3, 2),
]


# ==============================
# Model initialization
# ==============================

def build_model(model_class, n, corr, depth):

    torch.manual_seed(SEED)

    model = model_class(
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
    )

    return model.cpu().eval()


# ==============================
# Synthetic input generation
# ==============================

def make_inputs(n):

    generator = torch.Generator()
    generator.manual_seed(SEED)

    x_global = torch.randn(
        1, 256, generator=generator
    )

    y_global = torch.randn(
        1, 256, generator=generator
    )

    x_local = torch.cat([
        torch.rand(1, n, 3, generator=generator),
        torch.randn(1, n, 128, generator=generator)
    ], dim=-1)

    y_local = torch.cat([
        torch.rand(1, n, 3, generator=generator),
        torch.randn(1, n, 128, generator=generator)
    ], dim=-1)

    return x_global, x_local, y_global, y_local


# ==============================
# Latency benchmark
# ==============================

def benchmark(config):

    group, name, model_class, n, corr, depth = config

    print("\n" + "=" * 60)
    print("Configuration:", group)
    print("Model:", name)
    print("Patches:", n)
    print("Num corr:", corr)

    model = build_model(
        model_class, n, corr, depth
    )

    inputs = make_inputs(n)

    params = sum(
        p.numel() for p in model.parameters()
    )

    records = []

    with torch.inference_mode():

        print("Warm-up...")

        for _ in range(WARMUP):
            model(*inputs)

        print("Measuring latency...")

        for i in range(REPEATS):

            start = time.perf_counter_ns()

            output = model(*inputs)

            end = time.perf_counter_ns()

            latency = (end - start) / 1e6

            records.append({
                "configuration": group,
                "model": name,
                "num_local": n,
                "num_corr": corr,
                "depth": depth,
                "parameters": params,
                "iteration": i + 1,
                "latency_ms": latency,
            })

            if (i + 1) % 20 == 0:
                print(
                    f"  {i + 1}/{REPEATS}"
                )

        assert output[0].shape == (1, 2)
        assert output[1].shape == (1,)
        assert torch.isfinite(output[0]).all()
        assert torch.isfinite(output[1]).all()

    values = np.array([
        r["latency_ms"] for r in records
    ])

    summary = {
        "configuration": group,
        "model": name,
        "num_local": n,
        "num_corr": corr,
        "depth": depth,
        "parameters": params,
        "mean_ms": np.mean(values),
        "std_ms": np.std(values, ddof=1),
        "median_ms": np.median(values),
        "p95_ms": np.percentile(values, 95),
        "min_ms": np.min(values),
        "max_ms": np.max(values),
    }

    print(f"Mean: {summary['mean_ms']:.3f} ms")
    print(f"Std: {summary['std_ms']:.3f} ms")
    print(f"Median: {summary['median_ms']:.3f} ms")
    print(f"P95: {summary['p95_ms']:.3f} ms")

    del model, inputs, output
    gc.collect()

    return records, summary


# ==============================
# Main experiment
# ==============================

all_records = []
all_summaries = []

for config in CONFIGS:

    records, summary = benchmark(config)

    all_records.extend(records)
    all_summaries.append(summary)

    # Save intermediate results
    pd.DataFrame(all_records).to_csv(
        OUTPUT_DIR / "raw_results.csv",
        index=False
    )

    pd.DataFrame(all_summaries).to_csv(
        OUTPUT_DIR / "summary_results.csv",
        index=False
    )


# ==============================
# Summary statistics
# ==============================

df = pd.DataFrame(all_summaries)

comparison = []

for group in ["A", "B"]:

    sub = df[df["configuration"] == group]

    baseline = sub[
        sub["model"] == "R2Former"
    ].iloc[0]

    proposed = sub[
        sub["model"] == "GAViT"
    ].iloc[0]

    speedup = (
        baseline["mean_ms"] /
        proposed["mean_ms"]
    )

    reduction = (
        1 - proposed["mean_ms"] /
        baseline["mean_ms"]
    ) * 100

    comparison.append({
        "configuration": group,
        "speedup": speedup,
        "latency_reduction_percent": reduction,
    })

comparison_df = pd.DataFrame(comparison)

comparison_df.to_csv(
    OUTPUT_DIR / "comparison.csv",
    index=False
)


# ==============================
# Environment information
# ==============================

environment = (
    f"OS: {platform.platform()}\n"
    f"CPU: {platform.processor()}\n"
    f"RAM GiB: "
    f"{psutil.virtual_memory().total / 1024**3:.2f}\n"
    f"PyTorch: {torch.__version__}\n"
    f"Threads: {THREADS}\n"
    f"Batch size: 1\n"
    f"Warm-up: {WARMUP}\n"
    f"Repetitions: {REPEATS}\n"
    f"Seed: {SEED}\n"
    f"Precision: FP32\n"
    f"Input: Synthetic descriptors\n"
    f"Weights: Random initialization\n"
    f"Scope: Reranking module only\n"
    f"Graph construction: Included\n"
)

(OUTPUT_DIR / "environment.txt").write_text(
    environment, encoding="utf-8"
)


# ==============================
# Figure generation
# ==============================

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "pdf.fonttype": 42,
})

fig, ax = plt.subplots(figsize=(6.5, 4))

x = np.arange(2)
width = 0.32

for i, name in enumerate(["R2Former", "GAViT"]):

    sub = df[df["model"] == name].set_index(
        "configuration"
    ).loc[["A", "B"]]

    ax.bar(
        x + (i - 0.5) * width,
        sub["mean_ms"],
        width,
        yerr=sub["std_ms"],
        capsize=4,
        label=name,
    )

ax.set_xticks(x)
ax.set_xticklabels([
    "A: Historical settings",
    "B: Matched inputs"
])

ax.set_ylabel("Inference latency (ms / pair)")
ax.legend()
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "latency_comparison.png",
    dpi=600,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUT_DIR / "latency_comparison.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ==============================
# Text report
# ==============================

report = (
    environment
    + "\nLATENCY RESULTS\n"
    + df.to_string(index=False)
    + "\n\nCOMPARISON\n"
    + comparison_df.to_string(index=False)
)

(OUTPUT_DIR / "summary.txt").write_text(
    report, encoding="utf-8"
)

print("\n" + report)
print("\nExperiment 07 completed.")
print("Results saved to:", OUTPUT_DIR)
