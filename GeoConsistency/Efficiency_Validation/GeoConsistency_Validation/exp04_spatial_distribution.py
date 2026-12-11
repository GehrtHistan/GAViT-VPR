
import os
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

OUTLIER_RATIOS = [0.0, 0.1, 0.3, 0.5, 0.7, 1.0]

DISTRIBUTIONS = [
    "Uniform",
    "Random",
    "Clustered"
]

OUTPUT_DIR = "results/exp04"

os.makedirs(OUTPUT_DIR, exist_ok=True)

rng = np.random.default_rng(SEED)


# ==================================================
# Generate spatial distributions
# ==================================================

# Leave room for translation (+1, +1).

valid_indices = np.array([
    r * GRID_W + c
    for r in range(GRID_H - 1)
    for c in range(GRID_W - 1)
])

valid_xy = np.column_stack([
    valid_indices % GRID_W,
    valid_indices // GRID_W
])


def generate_patches(distribution):

    if distribution == "Random":

        return rng.choice(
            valid_indices,
            size=TOP_K,
            replace=False
        )

    elif distribution == "Uniform":

        # Farthest-point sampling:
        # spread selected patches across the grid.

        first = rng.integers(len(valid_indices))

        selected = [first]

        distances = np.sum(
            (valid_xy - valid_xy[first]) ** 2,
            axis=1
        ).astype(float)

        while len(selected) < TOP_K:

            candidates = np.flatnonzero(
                distances == distances.max()
            )

            next_idx = rng.choice(candidates)

            selected.append(next_idx)

            new_distances = np.sum(
                (valid_xy - valid_xy[next_idx]) ** 2,
                axis=1
            )

            distances = np.minimum(
                distances,
                new_distances
            )

        return valid_indices[selected]

    elif distribution == "Clustered":

        # Select patches around a random center.

        center = valid_xy[
            rng.integers(len(valid_xy))
        ]

        distances = np.sum(
            (valid_xy - center) ** 2,
            axis=1
        ).astype(float)

        # Random tie breaking
        distances += rng.uniform(
            0, 0.001, len(distances)
        )

        order = np.argsort(distances)

        return valid_indices[
            order[:TOP_K]
        ]

    else:

        raise ValueError(distribution)


# ==================================================
# Corrupt correspondence
# ==================================================

def corrupt_correspondences(q_idx, ratio):

    r_idx = q_idx + GRID_W + 1

    n_outliers = int(
        round(len(q_idx) * ratio)
    )

    if n_outliers >= 2:

        positions = rng.choice(
            len(q_idx),
            size=n_outliers,
            replace=False
        )

        original = r_idx[positions].copy()

        r_idx[positions] = np.roll(
            original, 1
        )

    return r_idx


# ==================================================
# Spatial statistics
# ==================================================

def spatial_statistics(q_idx):

    xy = np.column_stack([
        q_idx % GRID_W,
        q_idx // GRID_W
    ])

    distances = np.sqrt(
        np.sum(
            (xy[:, None, :] - xy[None, :, :]) ** 2,
            axis=2
        )
    )

    np.fill_diagonal(
        distances,
        np.inf
    )

    mean_nn_distance = np.mean(
        distances.min(axis=1)
    )

    spatial_spread = np.sqrt(
        np.mean(
            np.sum(
                (xy - xy.mean(axis=0)) ** 2,
                axis=1
            )
        )
    )

    return mean_nn_distance, spatial_spread


# ==================================================
# Main experiment
# ==================================================

records = []

print("=" * 60)
print("Experiment 04: Spatial Distribution")
print("=" * 60)

for distribution in DISTRIBUTIONS:

    query_sets = [
        generate_patches(distribution)
        for _ in range(N_TRIALS)
    ]

    for ratio in OUTLIER_RATIOS:

        for trial, q_idx in enumerate(query_sets):

            r_idx = corrupt_correspondences(
                q_idx, ratio
            )

            gc4, total4, pres4 = compute_gc_mae(
                q_idx, r_idx,
                GRID_H, GRID_W, "4"
            )

            gc8, total8, pres8 = compute_gc_mae(
                q_idx, r_idx,
                GRID_H, GRID_W, "8"
            )

            swin4, _, _ = compute_gc_swin(
                q_idx, r_idx,
                GRID_H, GRID_W, "4"
            )

            swin8, _, _ = compute_gc_swin(
                q_idx, r_idx,
                GRID_H, GRID_W, "8"
            )

            nn_distance, spread = spatial_statistics(
                q_idx
            )

            records.append({
                "distribution": distribution,
                "outlier_ratio": ratio,
                "trial": trial,

                "true_inlier_ratio": float(
                    np.mean(
                        r_idx == q_idx + GRID_W + 1
                    )
                ),

                "GC4": gc4,
                "GC8": gc8,
                "Swin4": swin4,
                "Swin8": swin8,

                "total4": total4,
                "total8": total8,

                "preserved4": pres4,
                "preserved8": pres8,

                "mean_degree4": total4 / TOP_K,
                "mean_degree8": total8 / TOP_K,

                "zero_neighbors4": int(total4 == 0),
                "zero_neighbors8": int(total8 == 0),

                "nearest_neighbor_distance": nn_distance,
                "spatial_spread": spread
            })

        print(
            f"Completed {distribution:10s} | "
            f"Outliers: {ratio:.0%}"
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

means = df.groupby(
    ["distribution", "outlier_ratio"]
).mean(numeric_only=True)

stds = df.groupby(
    ["distribution", "outlier_ratio"]
).std(numeric_only=True)

means = means.drop(columns=["trial"])
stds = stds.drop(columns=["trial"])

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

metric_columns = [
    "GC4", "GC8", "Swin4", "Swin8",
    "total4", "total8",
    "zero_neighbors4", "zero_neighbors8"
]

diagnostic_columns = [
    "mean_degree4",
    "mean_degree8",
    "nearest_neighbor_distance",
    "spatial_spread"
]

print("\nMean consistency results:")
print(
    means[metric_columns]
    .round(4)
    .to_string()
)

print("\nStandard deviations:")
print(
    stds[["GC4", "GC8", "Swin4", "Swin8"]]
    .round(4)
    .to_string()
)

diagnostics = means.xs(
    0.0,
    level="outlier_ratio"
)[diagnostic_columns]

print("\nSpatial diagnostics:")
print(
    diagnostics.round(4).to_string()
)


# ==================================================
# Save summary
# ==================================================

with open(
    os.path.join(OUTPUT_DIR, "summary.txt"),
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "Experiment 04: Spatial Distribution\n"
    )

    f.write("=" * 60 + "\n\n")

    f.write(f"Grid: {GRID_H} x {GRID_W}\n")
    f.write(f"Selected patches: {TOP_K}\n")
    f.write(f"Trials per condition: {N_TRIALS}\n")
    f.write(f"Random seed: {SEED}\n")
    f.write(f"Distributions: {DISTRIBUTIONS}\n")
    f.write(f"Outlier ratios: {OUTLIER_RATIOS}\n")

    f.write("\nMean consistency results:\n")

    f.write(
        means[metric_columns]
        .round(4)
        .to_string()
    )

    f.write("\n\nStandard deviations:\n")

    f.write(
        stds[["GC4", "GC8", "Swin4", "Swin8"]]
        .round(4)
        .to_string()
    )

    f.write("\n\nSpatial diagnostics:\n")

    f.write(
        diagnostics.round(4).to_string()
    )


# ==================================================
# Plot 1 and 2: Consistency sensitivity
# ==================================================

for metric in ["GC4", "GC8"]:

    plt.figure(figsize=(8, 5))

    for distribution, marker in zip(
        DISTRIBUTIONS,
        ["o", "s", "^"]
    ):

        m = means.xs(
            distribution,
            level="distribution"
        )

        sd = stds.xs(
            distribution,
            level="distribution"
        )

        x = m.index.to_numpy(
            dtype=float
        ) * 100

        y = m[metric].to_numpy(
            dtype=float
        )

        error = sd[metric].to_numpy(
            dtype=float
        )

        line, = plt.plot(
            x, y,
            marker=marker,
            linewidth=1.8,
            label=distribution
        )

        plt.fill_between(
            x,
            np.clip(y - error, 0, 1),
            np.clip(y + error, 0, 1),
            color=line.get_color(),
            alpha=0.12
        )

    plt.xlabel("Outlier Ratio (%)")
    plt.ylabel(metric)
    plt.ylim(0, 1.05)

    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()

    filename = (
        "distribution_" + metric.lower()
    )

    plt.savefig(
        os.path.join(
            OUTPUT_DIR, filename + ".png"
        ),
        dpi=600
    )

    plt.savefig(
        os.path.join(
            OUTPUT_DIR, filename + ".pdf"
        )
    )

    plt.close()


# ==================================================
# Plot 3: Number of neighborhood relations
# ==================================================

neighbor_data = means.xs(
    0.0,
    level="outlier_ratio"
).loc[DISTRIBUTIONS]

x = np.arange(len(DISTRIBUTIONS))
width = 0.35

plt.figure(figsize=(7, 5))

plt.bar(
    x - width / 2,
    neighbor_data["total4"],
    width,
    label="4-neighbor"
)

plt.bar(
    x + width / 2,
    neighbor_data["total8"],
    width,
    label="8-neighbor"
)

plt.xticks(x, DISTRIBUTIONS)
plt.ylabel("Number of Directed Neighborhood Relations")

plt.legend()
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR, "neighbor_counts.png"
    ),
    dpi=600
)

plt.savefig(
    os.path.join(
        OUTPUT_DIR, "neighbor_counts.pdf"
    )
)

plt.close()


# ==================================================
# Plot 4: Example spatial distributions
# ==================================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(10, 3.5)
)

for ax, distribution in zip(
    axes, DISTRIBUTIONS
):

    q_idx = generate_patches(
        distribution
    )

    grid = np.zeros(
        (GRID_H, GRID_W)
    )

    grid[
        q_idx // GRID_W,
        q_idx % GRID_W
    ] = 1

    ax.imshow(
        grid,
        cmap="Blues",
        vmin=0,
        vmax=1,
        interpolation="nearest"
    )

    ax.set_title(distribution)
    ax.set_xticks([])
    ax.set_yticks([])

fig.tight_layout()

fig.savefig(
    os.path.join(
        OUTPUT_DIR, "distribution_examples.png"
    ),
    dpi=600
)

fig.savefig(
    os.path.join(
        OUTPUT_DIR, "distribution_examples.pdf"
    )
)

plt.close(fig)

print("\nExperiment completed.")
print("Results saved to:", OUTPUT_DIR)
