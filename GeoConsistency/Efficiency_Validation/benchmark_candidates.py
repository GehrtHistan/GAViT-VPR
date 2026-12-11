
import gc
import time
from pathlib import Path
from functools import partial

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from torch import nn

from models.R2Former_cpu import R2Former
from models.GAViT_cpu import R2Former as GAViT


# ==============================
# Experiment settings
# ==============================

SEED = 42
THREADS = 4
WARMUP = 10
REPEATS = 5

CANDIDATES = [1, 5, 20, 50, 100]

torch.set_num_threads(THREADS)
torch.set_num_interop_threads(1)

OUTPUT_DIR = Path("results/exp09")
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


# ==============================
# Synthetic query and candidates
# ==============================

def make_inputs(n):

    g = torch.Generator()
    g.manual_seed(SEED)

    max_candidates = max(CANDIDATES)

    q_global = torch.randn(
        1, 256, generator=g
    )

    q_local = torch.cat([
        torch.rand(1, n, 3, generator=g),
        torch.randn(1, n, 128, generator=g),
    ], dim=-1)

    r_global = torch.randn(
        max_candidates, 256, generator=g
    )

    r_local = torch.cat([
        torch.rand(
            max_candidates, n, 3, generator=g
        ),
        torch.randn(
            max_candidates, n, 128, generator=g
        ),
    ], dim=-1)

    return q_global, q_local, r_global, r_local


# ==============================
# Sequential candidate reranking
# ==============================

def rerank_candidates(model, inputs, k):

    q_global, q_local, r_global, r_local = inputs

    scores = []

    for i in range(k):

        _, final_score = model(
            q_global,
            q_local,
            r_global[i:i+1],
            r_local[i:i+1],
        )

        scores.append(final_score)

    scores = torch.cat(scores)

    ranking = torch.argsort(
        scores, descending=True
    )

    return scores, ranking


# ==============================
# Benchmark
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

    records = []

    with torch.inference_mode():

        print("Warm-up...")

        for _ in range(WARMUP):
            rerank_candidates(model, inputs, 1)

        for k in CANDIDATES:

            print(f"\nCandidates: {k}")

            for trial in range(1, REPEATS + 1):

                start = time.perf_counter_ns()

                scores, ranking = rerank_candidates(
                    model, inputs, k
                )

                end = time.perf_counter_ns()

                elapsed_ms = (end - start) / 1e6

                assert scores.shape == (k,)
                assert ranking.shape == (k,)
                assert torch.isfinite(scores).all()

                records.append({
                    "configuration": group,
                    "model": name,
                    "num_local": n,
                    "num_corr": corr,
                    "depth": depth,
                    "candidates": k,
                    "trial": trial,
                    "query_latency_ms": elapsed_ms,
                    "latency_per_candidate_ms":
                        elapsed_ms / k,
                    "candidates_per_second":
                        k * 1000 / elapsed_ms,
                })

                print(
                    f"  Trial {trial}: "
                    f"{elapsed_ms:.2f} ms"
                )

    del model, inputs
    gc.collect()

    return records


# ==============================
# Main experiment
# ==============================

def main():

    all_records = []

    for config in CONFIGS:

        records = benchmark(config)
        all_records.extend(records)

        pd.DataFrame(all_records).to_csv(
            OUTPUT_DIR / "raw_results.csv",
            index=False
        )

    df = pd.DataFrame(all_records)

    keys = [
        "configuration",
        "model",
        "candidates",
    ]

    metrics = [
        "query_latency_ms",
        "latency_per_candidate_ms",
        "candidates_per_second",
    ]

    grouped = df.groupby(
        keys, sort=False
    )[metrics]

    mean = grouped.mean().reset_index()
    std = grouped.std().reset_index()

    mean.to_csv(
        OUTPUT_DIR / "mean_results.csv",
        index=False
    )

    std.to_csv(
        OUTPUT_DIR / "std_results.csv",
        index=False
    )

    # ==============================
    # Model comparison
    # ==============================

    comparison = []

    for group in ["A", "B"]:

        for k in CANDIDATES:

            sub = mean[
                (mean["configuration"] == group)
                & (mean["candidates"] == k)
            ]

            r = sub[
                sub["model"] == "R2Former"
            ]["query_latency_ms"].iloc[0]

            g = sub[
                sub["model"] == "GAViT"
            ]["query_latency_ms"].iloc[0]

            comparison.append({
                "configuration": group,
                "candidates": k,
                "R2Former_ms": r,
                "GAViT_ms": g,
                "speedup": r / g,
                "latency_reduction_percent":
                    (1 - g / r) * 100,
            })

    comparison_df = pd.DataFrame(comparison)

    comparison_df.to_csv(
        OUTPUT_DIR / "comparison.csv",
        index=False
    )

    # ==============================
    # Candidate scaling
    # ==============================

    scaling = []

    for group in ["A", "B"]:

        for name in ["R2Former", "GAViT"]:

            sub = mean[
                (mean["configuration"] == group)
                & (mean["model"] == name)
            ]

            t5 = sub[
                sub["candidates"] == 5
            ]["query_latency_ms"].iloc[0]

            t100 = sub[
                sub["candidates"] == 100
            ]["query_latency_ms"].iloc[0]

            scaling.append({
                "configuration": group,
                "model": name,
                "latency_5_ms": t5,
                "latency_100_ms": t100,
                "ratio_100_to_5": t100 / t5,
            })

    scaling_df = pd.DataFrame(scaling)

    scaling_df.to_csv(
        OUTPUT_DIR / "candidate_scaling.csv",
        index=False
    )

    # ==============================
    # Figure generation
    # ==============================

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "pdf.fonttype": 42,
    })

    plots = [
        (
            "query_latency_ms",
            "Reranking latency (s / query)",
            "candidate_latency",
            1000,
        ),
        (
            "latency_per_candidate_ms",
            "Latency (ms / candidate)",
            "per_candidate_latency",
            1,
        ),
        (
            "candidates_per_second",
            "Throughput (candidates / s)",
            "candidate_throughput",
            1,
        ),
    ]

    for metric, ylabel, filename, divisor in plots:

        fig, axes = plt.subplots(
            1, 2, figsize=(10, 4)
        )

        for ax, group in zip(axes, ["A", "B"]):

            for name in ["R2Former", "GAViT"]:

                m = mean[
                    (mean["configuration"] == group)
                    & (mean["model"] == name)
                ].sort_values("candidates")

                s = std[
                    (std["configuration"] == group)
                    & (std["model"] == name)
                ].sort_values("candidates")

                ax.errorbar(
                    m["candidates"],
                    m[metric] / divisor,
                    yerr=s[metric] / divisor,
                    marker="o",
                    capsize=3,
                    label=name,
                )

            ax.set_xlabel("Number of candidates")
            ax.set_ylabel(ylabel)
            ax.set_title(
                "A: Historical settings"
                if group == "A"
                else "B: Matched inputs"
            )

            ax.set_xticks([1, 20, 50, 100])
            ax.grid(alpha=0.25)
            ax.legend()

        fig.tight_layout()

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

    # ==============================
    # Report
    # ==============================

    report = (
        "EXPERIMENT 09: CANDIDATE SENSITIVITY\n"
        "Device: CPU\n"
        "Threads: 4\n"
        "Precision: FP32\n"
        "Batch size: 1\n"
        "Warm-up: 10 single-pair forwards\n"
        "Repetitions: 5\n"
        "Candidates: 1, 5, 20, 50, 100\n"
        "Input: Synthetic descriptors\n"
        "Weights: Random initialization\n"
        "Graph construction: Included\n"
        "Final score sorting: Included\n"
        "Feature extraction: Excluded\n"
        "Global retrieval: Excluded\n"
        "Recall evaluation: Not performed\n"
        "\nMEAN RESULTS\n"
        + mean.to_string(index=False)
        + "\n\nSTANDARD DEVIATION\n"
        + std.to_string(index=False)
        + "\n\nMODEL COMPARISON\n"
        + comparison_df.to_string(index=False)
        + "\n\nCANDIDATE SCALING\n"
        + scaling_df.to_string(index=False)
    )

    (OUTPUT_DIR / "summary.txt").write_text(
        report, encoding="utf-8"
    )

    print("\n" + report)
    print("\nExperiment 09 completed.")
    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
