
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from geoconsistency import compute_gc_mae, compute_gc_swin


# ==================================================
# Experiment configuration
# ==================================================

SEED = 42
GRID_H = 15
GRID_W = 20
TOP_K = 100
N_TRIALS = 100

SCALES = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]

OUTPUT_DIR = "results/exp02"

os.makedirs(OUTPUT_DIR, exist_ok=True)

rng = np.random.default_rng(SEED)

CENTER = np.array([
    (GRID_W - 1) / 2,
    (GRID_H - 1) / 2
])


# ==================================================
# Coordinate conversion
# ==================================================

def indices_to_xy(indices):

    indices = np.asarray(indices)

    return np.column_stack([
        indices % GRID_W,
        indices // GRID_W
    ]).astype(np.float32)


def xy_to_indices(xy):

    return (
        xy[:, 1] * GRID_W + xy[:, 0]
    ).astype(int)


# ==================================================
# Generate scaled correspondences
# ==================================================

def generate_scaled_correspondences(q_idx, scale):

    q_xy = indices_to_xy(q_idx)

    # Exact scale transformation
    r_continuous = (
        (q_xy - CENTER) * scale + CENTER
    )

    # Quantize to discrete patch grid
    r_quantized = np.floor(
        r_continuous + 0.5
    ).astype(int)

    quantization_error = np.linalg.norm(
        r_quantized - r_continuous,
        axis=1
    )

    # Remove out-of-bound patches
    valid = (
        (r_quantized[:, 0] >= 0)
        & (r_quantized[:, 0] < GRID_W)
        & (r_quantized[:, 1] >= 0)
        & (r_quantized[:, 1] < GRID_H)
    )

    q_valid = q_idx[valid]
    r_valid = xy_to_indices(r_quantized[valid])

    error_valid = quantization_error[valid]

    n_out_of_bounds = len(q_idx) - len(q_valid)

    # Remove duplicate reference patches.
    # Keep the correspondence with the lowest
    # quantization error for each reference patch.

    order = np.argsort(
        error_valid,
        kind="stable"
    )

    _, first = np.unique(
        r_valid[order],
        return_index=True
    )

    keep = np.sort(order[first])

    q_final = q_valid[keep]
    r_final = r_valid[keep]

    n_duplicates = len(q_valid) - len(q_final)

    mean_error = (
        float(error_valid[keep].mean())
        if len(keep) > 0 else np.nan
    )

    return (
        q_final,
        r_final,
        n_out_of_bounds,
        n_duplicates,
        mean_error
    )


# ==================================================
# RANSAC geometric verification
# ==================================================

def compute_ransac_ratio(q_xy, r_xy, seed):

    if len(q_xy) < 3:
        return np.nan

    cv2.setRNGSeed(int(seed))

    matrix, mask = cv2.estimateAffinePartial2D(
        q_xy.astype(np.float32),
        r_xy.astype(np.float32),
        method=cv2.RANSAC,
        ransacReprojThreshold=0.5,
        maxIters=5000,
        confidence=0.99,
        refineIters=0
    )

    if matrix is None or mask is None:
        return np.nan

    return float(mask.mean())


# ==================================================
# Main experiment
# ==================================================

records = []

# Reuse the same query patches across all scales
query_sets = [
    rng.choice(
        GRID_H * GRID_W,
        size=TOP_K,
        replace=False
    )
    for _ in range(N_TRIALS)
]

print("=" * 60)
print("Experiment 02: Scale Sensitivity")
print("=" * 60)

for scale in SCALES:

    for trial, q_original in enumerate(query_sets):

        (
            q_idx,
            r_idx,
            n_out_of_bounds,
            n_duplicates,
            quantization_error
        ) = generate_scaled_correspondences(
            q_original,
            scale
        )

        gc4, total4, pres4 = compute_gc_mae(
            q_idx, r_idx, GRID_H, GRID_W, "4"
        )

        gc8, total8, pres8 = compute_gc_mae(
            q_idx, r_idx, GRID_H, GRID_W, "8"
        )

        swin4, _, swin_pres4 = compute_gc_swin(
            q_idx, r_idx, GRID_H, GRID_W, "4"
        )

        swin8, _, swin_pres8 = compute_gc_swin(
            q_idx, r_idx, GRID_H, GRID_W, "8"
        )

        q_xy = indices_to_xy(q_idx)
        r_xy = indices_to_xy(r_idx)

        r_continuous = (
            (q_xy - CENTER) * scale + CENTER
        )

        ransac_discrete = compute_ransac_ratio(
            q_xy,
            r_xy,
            SEED + trial
        )

        ransac_continuous = compute_ransac_ratio(
            q_xy,
            r_continuous,
            SEED + trial
        )

        records.append({
            "scale": scale,
            "trial": trial,

            "GC4": gc4,
            "GC8": gc8,
            "Swin4": swin4,
            "Swin8": swin8,

            "RANSAC_discrete": ransac_discrete,
            "RANSAC_continuous": ransac_continuous,

            "initial_patches": TOP_K,
            "retained_patches": len(q_idx),
            "retention_ratio": len(q_idx) / TOP_K,

            "out_of_bounds": n_out_of_bounds,
            "duplicates": n_duplicates,
            "quantization_error": quantization_error,

            "total4": total4,
            "total8": total8,
            "preserved4": pres4,
            "preserved8": pres8,
            "swin_preserved4": swin_pres4,
            "swin_preserved8": swin_pres8,

            "zero_neighbors4": int(total4 == 0),
            "zero_neighbors8": int(total8 == 0)
        })

    print(f"Completed scale: {scale:.2f}")


# ==================================================
# Save numerical results
# ==================================================

df = pd.DataFrame(records)

df.to_csv(
    os.path.join(OUTPUT_DIR, "raw_results.csv"),
    index=False
)

means = df.groupby("scale").mean(numeric_only=True)
stds = df.groupby("scale").std(numeric_only=True)

means = means.drop(columns=["trial"])
stds = stds.drop(columns=["trial"])

means.to_csv(
    os.path.join(OUTPUT_DIR, "mean_results.csv")
)

stds.to_csv(
    os.path.join(OUTPUT_DIR, "std_results.csv")
)

metric_columns = [
    "GC4",
    "GC8",
    "Swin4",
    "Swin8",
    "RANSAC_discrete",
    "RANSAC_continuous"
]

diagnostic_columns = [
    "retained_patches",
    "out_of_bounds",
    "duplicates",
    "quantization_error",
    "total4",
    "total8",
    "zero_neighbors4",
    "zero_neighbors8"
]

print("\nMean consistency results:")
print(
    means[metric_columns].round(4).to_string()
)

print("\nPatch diagnostics:")
print(
    means[diagnostic_columns].round(4).to_string()
)


# ==================================================
# Save experiment summary
# ==================================================

with open(
    os.path.join(OUTPUT_DIR, "summary.txt"),
    "w",
    encoding="utf-8"
) as f:

    f.write("Experiment 02: Scale Sensitivity\n")
    f.write("=" * 60 + "\n\n")

    f.write(f"Grid: {GRID_H} x {GRID_W}\n")
    f.write(f"Initial patches: {TOP_K}\n")
    f.write(f"Trials per scale: {N_TRIALS}\n")
    f.write(f"Random seed: {SEED}\n")
    f.write(f"Scale factors: {SCALES}\n")
    f.write("RANSAC threshold: 0.5 patch\n\n")

    f.write("Duplicate handling:\n")
    f.write(
        "Keep the correspondence with the "
        "lowest quantization error.\n\n"
    )

    f.write("Mean consistency results:\n")
    f.write(
        means[metric_columns]
        .round(4)
        .to_string()
    )

    f.write("\n\nPatch diagnostics:\n")
    f.write(
        means[diagnostic_columns]
        .round(4)
        .to_string()
    )


# ==================================================
# Plot 1: Scale sensitivity
# ==================================================

plt.figure(figsize=(8, 5))

styles = {
    "GC4": ("o", "-"),
    "GC8": ("s", "-"),
    "Swin4": ("^", "--"),
    "Swin8": ("v", "--"),
    "RANSAC_discrete": ("D", "-."),
    "RANSAC_continuous": ("x", ":")
}

x = means.index.to_numpy(dtype=float)

for metric, (marker, linestyle) in styles.items():

    y = means[metric].to_numpy(dtype=float)
    sd = stds[metric].to_numpy(dtype=float)

    line, = plt.plot(
        x,
        y,
        marker=marker,
        linestyle=linestyle,
        linewidth=1.8,
        label=metric.replace("_", " ")
    )

    plt.fill_between(
        x,
        np.clip(y - sd, 0, 1),
        np.clip(y + sd, 0, 1),
        alpha=0.10,
        color=line.get_color()
    )

plt.axvline(
    1.0,
    color="gray",
    linestyle=":",
    alpha=0.6
)

plt.xlabel("Scale Factor")
plt.ylabel("Consistency / Inlier Ratio")

plt.xticks(SCALES)
plt.ylim(0, 1.05)

plt.grid(alpha=0.25)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "scale_sensitivity.png"
    ),
    dpi=600
)

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "scale_sensitivity.pdf"
    )
)

plt.close()


# ==================================================
# Plot 2: Patch retention diagnostics
# ==================================================

plt.figure(figsize=(8, 5))

for metric, label in [
    ("retained_patches", "Retained patches"),
    ("out_of_bounds", "Out-of-bound patches"),
    ("duplicates", "Duplicate patches")
]:

    plt.plot(
        x,
        means[metric],
        marker="o",
        linewidth=1.8,
        label=label
    )

plt.xlabel("Scale Factor")
plt.ylabel("Number of Patches")

plt.xticks(SCALES)
plt.ylim(0, TOP_K + 5)

plt.grid(alpha=0.25)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "patch_retention.png"
    ),
    dpi=600
)

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "patch_retention.pdf"
    )
)

plt.close()

print("\nExperiment completed.")
print("Results saved to:", OUTPUT_DIR)
