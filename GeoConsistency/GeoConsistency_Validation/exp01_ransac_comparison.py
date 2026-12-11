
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

OUTLIER_RATIOS = np.linspace(0, 1, 11)

OUTPUT_DIR = "results/exp01"

os.makedirs(OUTPUT_DIR, exist_ok=True)

rng = np.random.default_rng(SEED)


# ==================================================
# Utility functions
# ==================================================

def indices_to_xy(indices):

    indices = np.asarray(indices)

    x = indices % GRID_W
    y = indices // GRID_W

    return np.column_stack([x, y]).astype(np.float32)


def generate_correspondences(outlier_ratio):

    # Select patches away from image boundaries
    valid_indices = np.array([
        r * GRID_W + c
        for r in range(1, GRID_H - 2)
        for c in range(1, GRID_W - 2)
    ])

    q_idx = rng.choice(
        valid_indices,
        size=TOP_K,
        replace=False
    )

    # Ground-truth translation: (+1, +1)
    r_idx = q_idx + GRID_W + 1

    # Corrupt selected correspondences by permutation
    n_outliers = int(round(TOP_K * outlier_ratio))

    if n_outliers >= 2:

        positions = rng.choice(
            TOP_K,
            size=n_outliers,
            replace=False
        )

        original = r_idx[positions].copy()

        # Cyclic permutation avoids unchanged matches
        r_idx[positions] = np.roll(original, 1)

    return q_idx, r_idx


def compute_ransac_ratio(q_idx, r_idx, seed):

    q_xy = indices_to_xy(q_idx)
    r_xy = indices_to_xy(r_idx)

    cv2.setRNGSeed(int(seed))

    matrix, mask = cv2.estimateAffinePartial2D(
        q_xy,
        r_xy,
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
# Main experiment
# ==================================================

records = []

print("=" * 60)
print("Experiment 01: GeoConsistency vs. RANSAC")
print("=" * 60)

for ratio in OUTLIER_RATIOS:

    for trial in range(N_TRIALS):

        q_idx, r_idx = generate_correspondences(ratio)

        gc4, total4, pres4 = compute_gc_mae(
            q_idx, r_idx, GRID_H, GRID_W, "4"
        )

        gc8, total8, pres8 = compute_gc_mae(
            q_idx, r_idx, GRID_H, GRID_W, "8"
        )

        swin4, _, _ = compute_gc_swin(
            q_idx, r_idx, GRID_H, GRID_W, "4"
        )

        swin8, _, _ = compute_gc_swin(
            q_idx, r_idx, GRID_H, GRID_W, "8"
        )

        ransac = compute_ransac_ratio(
            q_idx, r_idx, SEED + trial
        )

        records.append({
            "outlier_ratio": float(ratio),
            "trial": trial,
            "true_inlier_ratio": float(
                np.mean(r_idx == q_idx + GRID_W + 1)
            ),
            "GC4": gc4,
            "GC8": gc8,
            "Swin4": swin4,
            "Swin8": swin8,
            "RANSAC": ransac,
            "total4": total4,
            "preserved4": pres4,
            "total8": total8,
            "preserved8": pres8
        })

    print(
        f"Completed outlier ratio: "
        f"{ratio:.0%}"
    )


# ==================================================
# Save raw results
# ==================================================

df = pd.DataFrame(records)

df.to_csv(
    os.path.join(OUTPUT_DIR, "raw_results.csv"),
    index=False
)

metrics = [
    "true_inlier_ratio",
    "GC4",
    "GC8",
    "Swin4",
    "Swin8",
    "RANSAC"
]

means = df.groupby("outlier_ratio")[metrics].mean()
stds = df.groupby("outlier_ratio")[metrics].std()

means.to_csv(
    os.path.join(OUTPUT_DIR, "mean_results.csv")
)

stds.to_csv(
    os.path.join(OUTPUT_DIR, "std_results.csv")
)

print("\nMean results:")
print(means.round(4).to_string())


# ==================================================
# Spearman correlation
# ==================================================

correlations = []

print("\nSpearman correlation:")

for metric in ["GC4", "GC8", "Swin4", "Swin8", "RANSAC"]:

    rho_gt, _ = spearmanr(
        df[metric],
        df["true_inlier_ratio"]
    )

    rho_ransac, _ = spearmanr(
        df[metric],
        df["RANSAC"]
    )

    correlations.append({
        "metric": metric,
        "rho_ground_truth": rho_gt,
        "rho_RANSAC": rho_ransac
    })

    print(
        f"{metric:8s} | "
        f"Ground truth: {rho_gt:.4f} | "
        f"RANSAC: {rho_ransac:.4f}"
    )

pd.DataFrame(correlations).to_csv(
    os.path.join(OUTPUT_DIR, "correlations.csv"),
    index=False
)


# ==================================================
# Plot results
# ==================================================

plt.figure(figsize=(8, 5))

styles = {
    "GC4": ("o", "-"),
    "GC8": ("s", "-"),
    "Swin4": ("^", "--"),
    "Swin8": ("v", "--"),
    "RANSAC": ("D", "-.")
}

x = means.index.to_numpy(dtype=float) * 100

for metric, (marker, linestyle) in styles.items():

    y = means[metric].to_numpy(dtype=float)
    sd = stds[metric].to_numpy(dtype=float)

    line, = plt.plot(
        x, y,
        marker=marker,
        linestyle=linestyle,
        linewidth=1.8,
        label=metric
    )

    plt.fill_between(
        x,
        np.clip(y - sd, 0, 1),
        np.clip(y + sd, 0, 1),
        alpha=0.10,
        color=line.get_color()
    )

plt.plot(
    x,
    means["true_inlier_ratio"],
    color="black",
    linestyle=":",
    label="Ground truth"
)

plt.xlabel("Outlier Ratio (%)")
plt.ylabel("Consistency / Inlier Ratio")

plt.xlim(0, 100)
plt.ylim(0, 1.05)

plt.grid(alpha=0.25)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "ransac_comparison.png"),
    dpi=300
)

plt.savefig(
    os.path.join(OUTPUT_DIR, "ransac_comparison.pdf")
)

plt.close()

print("\nExperiment completed.")
print("Results saved to:", OUTPUT_DIR)
