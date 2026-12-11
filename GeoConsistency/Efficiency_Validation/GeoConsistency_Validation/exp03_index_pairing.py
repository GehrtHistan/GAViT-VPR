
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr
from geoconsistency import compute_gc_mae, compute_gc_swin


# ==================================================
# Experiment configuration
# ==================================================

SEED = 42
GRID_H = 15
GRID_W = 20
TOP_K = 100
N_TRIALS = 100

ATTENTION_NOISE = [
    0.0, 0.1, 0.25, 0.5,
    1.0, 2.0, 4.0
]

OUTPUT_DIR = "results/exp03"

os.makedirs(OUTPUT_DIR, exist_ok=True)

rng = np.random.default_rng(SEED)


# ==================================================
# Utility functions
# ==================================================

def indices_to_xy(indices):

    return np.column_stack([
        indices % GRID_W,
        indices // GRID_W
    ]).astype(np.float32)


def compute_ransac_ratio(q_idx, r_idx, seed):

    cv2.setRNGSeed(int(seed))

    matrix, mask = cv2.estimateAffinePartial2D(
        indices_to_xy(q_idx),
        indices_to_xy(r_idx),
        method=cv2.RANSAC,
        ransacReprojThreshold=0.5,
        maxIters=5000,
        confidence=0.99,
        refineIters=0
    )

    if matrix is None or mask is None:
        return 0.0

    return float(mask.mean())


# ==================================================
# Generate fixed trial data
# ==================================================

valid_indices = np.array([
    r * GRID_W + c
    for r in range(1, GRID_H - 2)
    for c in range(1, GRID_W - 2)
])

trial_data = []

for trial in range(N_TRIALS):

    q_idx = rng.choice(
        valid_indices,
        size=TOP_K,
        replace=False
    )

    r_idx = q_idx + GRID_W + 1

    q_scores = rng.normal(
        0, 1, TOP_K
    )

    noise = rng.normal(
        0, 1, TOP_K
    )

    q_random_order = rng.permutation(TOP_K)
    r_random_order = rng.permutation(TOP_K)

    trial_data.append({
        "q_idx": q_idx,
        "r_idx": r_idx,
        "q_scores": q_scores,
        "noise": noise,
        "q_random_order": q_random_order,
        "r_random_order": r_random_order
    })


# ==================================================
# Main experiment
# ==================================================

records = []

print("=" * 60)
print("Experiment 03: Index-based Pairing")
print("=" * 60)

for noise_level in ATTENTION_NOISE:

    for trial, data in enumerate(trial_data):

        q_idx = data["q_idx"]
        r_idx = data["r_idx"]

        q_scores = data["q_scores"]

        r_scores = (
            q_scores
            + noise_level * data["noise"]
        )

        attention_rho, _ = spearmanr(
            q_scores,
            r_scores
        )

        q_rank = np.argsort(
            -q_scores,
            kind="stable"
        )

        r_rank = np.argsort(
            -r_scores,
            kind="stable"
        )

        q_random = data["q_random_order"]
        r_random = data["r_random_order"]

        pairing_methods = {

            "Ground truth": (
                q_idx,
                r_idx
            ),

            "Shared permutation": (
                q_idx[q_random],
                r_idx[q_random]
            ),

            "Attention rank": (
                q_idx[q_rank],
                r_idx[r_rank]
            ),

            "Independent permutation": (
                q_idx[q_random],
                r_idx[r_random]
            )
        }

        for method, (q, r) in pairing_methods.items():

            gc4, total4, pres4 = compute_gc_mae(
                q, r, GRID_H, GRID_W, "4"
            )

            gc8, total8, pres8 = compute_gc_mae(
                q, r, GRID_H, GRID_W, "8"
            )

            swin4, _, _ = compute_gc_swin(
                q, r, GRID_H, GRID_W, "4"
            )

            swin8, _, _ = compute_gc_swin(
                q, r, GRID_H, GRID_W, "8"
            )

            true_ratio = np.mean(
                r == q + GRID_W + 1
            )

            ransac = compute_ransac_ratio(
                q, r, SEED + trial
            )

            records.append({
                "attention_noise": noise_level,
                "trial": trial,
                "method": method,
                "attention_rho": attention_rho,
                "true_inlier_ratio": true_ratio,
                "GC4": gc4,
                "GC8": gc8,
                "Swin4": swin4,
                "Swin8": swin8,
                "RANSAC": ransac,
                "total4": total4,
                "total8": total8,
                "preserved4": pres4,
                "preserved8": pres8
            })

    print(
        f"Completed attention noise: "
        f"{noise_level:.2f}"
    )


# ==================================================
# Save numerical results
# ==================================================

df = pd.DataFrame(records)

df.to_csv(
    os.path.join(
        OUTPUT_DIR, "raw_results.csv"
    ),
    index=False
)

metrics = [
    "attention_rho",
    "true_inlier_ratio",
    "GC4",
    "GC8",
    "Swin4",
    "Swin8",
    "RANSAC"
]

means = df.groupby(
    ["attention_noise", "method"]
)[metrics].mean()

stds = df.groupby(
    ["attention_noise", "method"]
)[metrics].std()

means.to_csv(
    os.path.join(
        OUTPUT_DIR, "mean_results.csv"
    )
)

stds.to_csv(
    os.path.join(
        OUTPUT_DIR, "std_results.csv"
    )
)

print("\nMean results:")
print(means.round(4).to_string())


# ==================================================
# Save summary
# ==================================================

with open(
    os.path.join(OUTPUT_DIR, "summary.txt"),
    "w",
    encoding="utf-8"
) as f:

    f.write("Experiment 03: Index-based Pairing\n")
    f.write("=" * 60 + "\n\n")

    f.write(f"Grid: {GRID_H} x {GRID_W}\n")
    f.write(f"Selected patches: {TOP_K}\n")
    f.write(f"Trials: {N_TRIALS}\n")
    f.write(f"Random seed: {SEED}\n")
    f.write(f"Attention noise: {ATTENTION_NOISE}\n")

    f.write(
        "\nAll methods use the same query "
        "and reference patch sets.\n"
    )

    f.write(
        "Independent permutation is a synthetic "
        "ordering-sensitivity baseline, not an "
        "exact reproduction of torch.topk.\n\n"
    )

    f.write(means.round(4).to_string())


# ==================================================
# Plot 1: Pairing comparison
# ==================================================

plt.figure(figsize=(8, 5))

methods = [
    "Ground truth",
    "Shared permutation",
    "Attention rank",
    "Independent permutation"
]

styles = [
    ("o", "-"),
    ("x", ":"),
    ("s", "-"),
    ("^", "--")
]

for method, (marker, linestyle) in zip(
    methods, styles
):

    m = means.xs(method, level="method")
    sd = stds.xs(method, level="method")

    x = m.index.to_numpy(dtype=float)
    y = m["GC4"].to_numpy(dtype=float)
    error = sd["GC4"].to_numpy(dtype=float)

    line, = plt.plot(
        x, y,
        marker=marker,
        linestyle=linestyle,
        linewidth=1.8,
        label=method
    )

    plt.fill_between(
        x,
        np.clip(y - error, 0, 1),
        np.clip(y + error, 0, 1),
        color=line.get_color(),
        alpha=0.10
    )

plt.xlabel("Attention Score Noise")
plt.ylabel("GeoConsistency (4-neighbor)")
plt.ylim(0, 1.05)
plt.grid(alpha=0.25)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR, "pairing_comparison.png"
    ),
    dpi=600
)

plt.savefig(
    os.path.join(
        OUTPUT_DIR, "pairing_comparison.pdf"
    )
)

plt.close()


# ==================================================
# Plot 2: Attention-rank pairing sensitivity
# ==================================================

rank_results = means.xs(
    "Attention rank",
    level="method"
).sort_values("attention_rho")

plt.figure(figsize=(8, 5))

for metric, marker in [
    ("GC4", "o"),
    ("GC8", "s"),
    ("Swin4", "^"),
    ("Swin8", "v"),
    ("RANSAC", "D"),
    ("true_inlier_ratio", "x")
]:

    plt.plot(
        rank_results["attention_rho"],
        rank_results[metric],
        marker=marker,
        linewidth=1.8,
        label=metric
    )

plt.xlabel("Attention Rank Correlation (Spearman)")
plt.ylabel("Consistency / Inlier Ratio")
plt.xlim(0, 1.05)
plt.ylim(0, 1.05)

plt.grid(alpha=0.25)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR, "attention_rank_sensitivity.png"
    ),
    dpi=600
)

plt.savefig(
    os.path.join(
        OUTPUT_DIR, "attention_rank_sensitivity.pdf"
    )
)

plt.close()

print("\nExperiment completed.")
print("Results saved to:", OUTPUT_DIR)
