
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from geoconsistency import compute_gc_mae, compute_gc_swin


# ==================================================
# Experiment configuration
# ==================================================

SEED = 42
GRID_H = 20
GRID_W = 20
TOP_K = 100
N_TRIALS = 100

OUTPUT_DIR = "results/exp05"

os.makedirs(OUTPUT_DIR, exist_ok=True)

rng = np.random.default_rng(SEED)

TRANSFORMATIONS = [
    "Identity",
    "Translation",
    "Rotation 90",
    "Rotation 180",
    "Rotation 270",
    "Horizontal Flip",
    "Vertical Flip",
    "Diagonal Reflection"
]


# ==================================================
# Coordinate conversion
# ==================================================

def indices_to_xy(indices):

    return np.column_stack([
        indices % GRID_W,
        indices // GRID_W
    ])


def xy_to_indices(xy):

    return (
        xy[:, 1] * GRID_W + xy[:, 0]
    ).astype(int)


# ==================================================
# Exact geometric transformations
# ==================================================

def transform_patches(q_idx, transformation):

    xy = indices_to_xy(q_idx)

    x = xy[:, 0]
    y = xy[:, 1]

    limit = GRID_W - 1

    if transformation == "Identity":

        r_xy = np.column_stack([x, y])

    elif transformation == "Translation":

        r_xy = np.column_stack([
            x + 1,
            y + 1
        ])

    elif transformation == "Rotation 90":

        r_xy = np.column_stack([
            limit - y,
            x
        ])

    elif transformation == "Rotation 180":

        r_xy = np.column_stack([
            limit - x,
            limit - y
        ])

    elif transformation == "Rotation 270":

        r_xy = np.column_stack([
            y,
            limit - x
        ])

    elif transformation == "Horizontal Flip":

        r_xy = np.column_stack([
            limit - x,
            y
        ])

    elif transformation == "Vertical Flip":

        r_xy = np.column_stack([
            x,
            limit - y
        ])

    elif transformation == "Diagonal Reflection":

        r_xy = np.column_stack([
            y,
            x
        ])

    else:

        raise ValueError(transformation)

    # Validate transformed coordinates.

    assert np.all(r_xy[:, 0] >= 0)
    assert np.all(r_xy[:, 0] < GRID_W)
    assert np.all(r_xy[:, 1] >= 0)
    assert np.all(r_xy[:, 1] < GRID_H)

    r_idx = xy_to_indices(r_xy)

    assert len(np.unique(r_idx)) == len(q_idx)

    return r_idx


# ==================================================
# Generate fixed query patch sets
# ==================================================

valid_indices = np.array([
    r * GRID_W + c
    for r in range(1, GRID_H - 1)
    for c in range(1, GRID_W - 1)
])

query_sets = [
    rng.choice(
        valid_indices,
        size=TOP_K,
        replace=False
    )
    for _ in range(N_TRIALS)
]


# ==================================================
# Main experiment
# ==================================================

records = []

print("=" * 60)
print("Experiment 05: Implementation Comparison")
print("=" * 60)

for transformation in TRANSFORMATIONS:

    for trial, q_idx in enumerate(query_sets):

        r_idx = transform_patches(
            q_idx,
            transformation
        )

        gc4, total4, pres4 = compute_gc_mae(
            q_idx, r_idx,
            GRID_H, GRID_W, "4"
        )

        gc8, total8, pres8 = compute_gc_mae(
            q_idx, r_idx,
            GRID_H, GRID_W, "8"
        )

        swin4, total_s4, pres_s4 = compute_gc_swin(
            q_idx, r_idx,
            GRID_H, GRID_W, "4"
        )

        swin8, total_s8, pres_s8 = compute_gc_swin(
            q_idx, r_idx,
            GRID_H, GRID_W, "8"
        )

        assert total4 == total_s4
        assert total8 == total_s8

        # Both implementations use the same
        # query neighborhood relations.

        records.append({
            "transformation": transformation,
            "trial": trial,

            "GC4": gc4,
            "GC8": gc8,
            "Swin4": swin4,
            "Swin8": swin8,

            "difference4": gc4 - swin4,
            "difference8": gc8 - swin8,

            "total4": total4,
            "total8": total8,

            "preserved4": pres4,
            "preserved8": pres8,

            "swin_preserved4": pres_s4,
            "swin_preserved8": pres_s8,

            "diagonal_fraction": (
                (total8 - total4) / total8
                if total8 > 0 else np.nan
            ),

            "zero_neighbors4": int(total4 == 0),
            "zero_neighbors8": int(total8 == 0),

            "true_inlier_ratio": 1.0
        })

    print(f"Completed: {transformation}")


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

means = df.groupby(
    "transformation"
).mean(numeric_only=True)

stds = df.groupby(
    "transformation"
).std(numeric_only=True)

means = means.drop(columns=["trial"])
stds = stds.drop(columns=["trial"])

means = means.loc[TRANSFORMATIONS]
stds = stds.loc[TRANSFORMATIONS]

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

metrics = [
    "GC4",
    "GC8",
    "Swin4",
    "Swin8",
    "difference4",
    "difference8"
]

diagnostics = [
    "total4",
    "total8",
    "diagonal_fraction",
    "zero_neighbors4",
    "zero_neighbors8"
]

print("\nMean consistency results:")
print(
    means[metrics].round(4).to_string()
)

print("\nStandard deviations:")
print(
    stds[metrics[:4]].round(4).to_string()
)

print("\nNeighborhood diagnostics:")
print(
    means[diagnostics].round(4).to_string()
)


# ==================================================
# Save experiment summary
# ==================================================

with open(
    os.path.join(OUTPUT_DIR, "summary.txt"),
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "Experiment 05: Implementation Comparison\n"
    )

    f.write("=" * 60 + "\n\n")

    f.write(f"Grid: {GRID_H} x {GRID_W}\n")
    f.write(f"Selected patches: {TOP_K}\n")
    f.write(f"Trials per transformation: {N_TRIALS}\n")
    f.write(f"Random seed: {SEED}\n")

    f.write(
        "\nAll transformations preserve "
        "ground-truth correspondence.\n"
    )

    f.write(
        "No quantization, duplicates, "
        "or out-of-bound patches.\n"
    )

    f.write(
        "GC4/GC8: adjacency-based implementation.\n"
    )

    f.write(
        "Swin4/Swin8: axis-constrained implementation.\n"
    )

    f.write("\nMean consistency results:\n")

    f.write(
        means[metrics]
        .round(4)
        .to_string()
    )

    f.write("\n\nStandard deviations:\n")

    f.write(
        stds[metrics[:4]]
        .round(4)
        .to_string()
    )

    f.write("\n\nNeighborhood diagnostics:\n")

    f.write(
        means[diagnostics]
        .round(4)
        .to_string()
    )


# ==================================================
# Plot 1: Implementation comparison
# ==================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5),
    sharey=True
)

x = np.arange(len(TRANSFORMATIONS))
width = 0.35

labels = [
    "Identity",
    "Translation",
    "Rot. 90",
    "Rot. 180",
    "Rot. 270",
    "H. Flip",
    "V. Flip",
    "Diag. Ref."
]

for ax, mode in zip(axes, ["4", "8"]):

    metric_a = "GC" + mode
    metric_b = "Swin" + mode

    ax.bar(
        x - width / 2,
        means[metric_a],
        width,
        yerr=stds[metric_a],
        capsize=3,
        label="Adjacency-based"
    )

    ax.bar(
        x + width / 2,
        means[metric_b],
        width,
        yerr=stds[metric_b],
        capsize=3,
        label="Axis-constrained"
    )

    ax.set_title(
        f"{mode}-neighbor GeoConsistency"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        labels,
        rotation=40,
        ha="right"
    )

    ax.set_ylim(0, 1.12)

    ax.grid(
        axis="y",
        alpha=0.25
    )

    ax.legend()

axes[0].set_ylabel("GeoConsistency")

fig.tight_layout()

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "implementation_comparison.png"
    ),
    dpi=600
)

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "implementation_comparison.pdf"
    )
)

plt.close(fig)


# ==================================================
# Plot 2: Score differences
# ==================================================

plt.figure(figsize=(9, 5))

plt.bar(
    x - width / 2,
    means["difference4"],
    width,
    label="4-neighbor"
)

plt.bar(
    x + width / 2,
    means["difference8"],
    width,
    label="8-neighbor"
)

plt.xticks(
    x,
    labels,
    rotation=40,
    ha="right"
)

plt.ylabel(
    "Adjacency-based minus Axis-constrained"
)

plt.ylim(0, 1.1)

plt.grid(
    axis="y",
    alpha=0.25
)

plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "implementation_difference.png"
    ),
    dpi=600
)

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "implementation_difference.pdf"
    )
)

plt.close()

print("\nExperiment completed.")
print("Results saved to:", OUTPUT_DIR)
