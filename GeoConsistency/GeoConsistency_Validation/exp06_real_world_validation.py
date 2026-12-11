
import os
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr
from geoconsistency import compute_gc_mae, compute_gc_swin


# ==================================================
# Experiment configuration
# ==================================================

ROOT = Path(
    r"D:\事前研究R2Former\Interpretability"
)

OUTPUT_DIR = Path("results/exp06")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

RANSAC_THRESHOLD = 0.5

MODELS = {
    "DeiT": (15, 20),
    "DINOv2": (17, 22),
    "MAE": (15, 20),
    "Swin": (12, 12)
}


# ==================================================
# Parse historical summary files
# ==================================================

def parse_summary(file_path):

    content = file_path.read_text(
        encoding="utf-8-sig",
        errors="replace"
    )

    q_match = re.search(
        r"^q:\s*(.+)$",
        content,
        re.MULTILINE
    )

    r_match = re.search(
        r"^r:\s*(.+)$",
        content,
        re.MULTILINE
    )

    subtype_match = re.search(
        r"^subtype:\s*(.+)$",
        content,
        re.MULTILINE
    )

    gc4_match = re.search(
        r"4-neighbor:\s*([\d.]+)"
        r"\s*\((\d+)/(\d+)\)",
        content
    )

    gc8_match = re.search(
        r"8-neighbor:\s*([\d.]+)"
        r"\s*\((\d+)/(\d+)\)",
        content
    )

    if q_match is None or r_match is None:
        raise ValueError("Missing image IDs")

    q_id = q_match.group(1).strip()
    r_id = r_match.group(1).strip()

    subtype = (
        subtype_match.group(1).strip()
        if subtype_match else "unknown"
    )

    q_indices = []
    r_indices = []
    scores = []

    for line in content.splitlines():

        parts = line.strip().split(",")

        if len(parts) != 6:
            continue

        try:

            rank = int(parts[0])
            q_local = int(parts[1])
            r_local = int(parts[2])
            score = float(parts[3])
            q_global = int(parts[4])
            r_global = int(parts[5])

        except ValueError:
            continue

        q_indices.append(q_global)
        r_indices.append(r_global)
        scores.append(score)

    if len(q_indices) < 3:
        raise ValueError(
            "Insufficient correspondences"
        )

    def parse_gc(match):

        if match is None:
            return np.nan, np.nan, np.nan

        preserved = int(match.group(2))
        total = int(match.group(3))

        ratio = (
            preserved / total
            if total > 0 else np.nan
        )

        return ratio, preserved, total

    old_gc4, old_pres4, old_total4 = parse_gc(
        gc4_match
    )

    old_gc8, old_pres8, old_total8 = parse_gc(
        gc8_match
    )

    return {
        "q_id": q_id,
        "r_id": r_id,
        "subtype": subtype,

        "q_idx": np.array(
            q_indices, dtype=int
        ),

        "r_idx": np.array(
            r_indices, dtype=int
        ),

        "scores": np.array(scores),

        "original_GC4": old_gc4,
        "original_GC8": old_gc8,

        "original_preserved4": old_pres4,
        "original_preserved8": old_pres8,

        "original_total4": old_total4,
        "original_total8": old_total8
    }


# ==================================================
# Coordinate conversion
# ==================================================

def indices_to_xy(indices, grid_w):

    return np.column_stack([
        indices % grid_w,
        indices // grid_w
    ]).astype(np.float32)


# ==================================================
# RANSAC geometric verification
# ==================================================

def compute_ransac(q_idx, r_idx, grid_w):

    q_xy = indices_to_xy(q_idx, grid_w)
    r_xy = indices_to_xy(r_idx, grid_w)

    cv2.setRNGSeed(SEED)

    matrix, mask = cv2.estimateAffinePartial2D(
        q_xy,
        r_xy,
        method=cv2.RANSAC,
        ransacReprojThreshold=RANSAC_THRESHOLD,
        maxIters=5000,
        confidence=0.99,
        refineIters=0
    )

    if matrix is None or mask is None:
        return np.nan

    return float(mask.mean())


# ==================================================
# Spatial statistics
# ==================================================

def spatial_statistics(indices, grid_w):

    xy = indices_to_xy(
        indices, grid_w
    )

    distances = np.sqrt(
        np.sum(
            (xy[:, None, :] - xy[None, :, :]) ** 2,
            axis=2
        )
    )

    np.fill_diagonal(
        distances, np.inf
    )

    mean_nn_distance = float(
        distances.min(axis=1).mean()
    )

    spread = float(
        np.sqrt(
            np.mean(
                np.sum(
                    (xy - xy.mean(axis=0)) ** 2,
                    axis=1
                )
            )
        )
    )

    return mean_nn_distance, spread


# ==================================================
# Read historical data
# ==================================================

records = []
errors = []

print("=" * 65)
print("Experiment 06: Real-world Validation")
print("=" * 65)

for model, (grid_h, grid_w) in MODELS.items():

    model_dir = ROOT / model / "visualizations"

    files = sorted(
        model_dir.rglob("pair_*_summary.txt")
    )

    print(
        f"\n{model}: {len(files)} files found"
    )

    for file_path in files:

        try:

            data = parse_summary(file_path)

            q_idx = data["q_idx"]
            r_idx = data["r_idx"]

            max_index = grid_h * grid_w

            if (
                np.any(q_idx < 0)
                or np.any(q_idx >= max_index)
                or np.any(r_idx < 0)
                or np.any(r_idx >= max_index)
            ):
                raise ValueError(
                    "Patch index outside grid"
                )

            if (
                len(np.unique(q_idx)) != len(q_idx)
                or len(np.unique(r_idx)) != len(r_idx)
            ):
                raise ValueError(
                    "Duplicate patch indices"
                )

            gc4, total4, pres4 = compute_gc_mae(
                q_idx, r_idx,
                grid_h, grid_w, "4"
            )

            gc8, total8, pres8 = compute_gc_mae(
                q_idx, r_idx,
                grid_h, grid_w, "8"
            )

            axis4, _, axis_pres4 = compute_gc_swin(
                q_idx, r_idx,
                grid_h, grid_w, "4"
            )

            axis8, _, axis_pres8 = compute_gc_swin(
                q_idx, r_idx,
                grid_h, grid_w, "8"
            )

            ransac = compute_ransac(
                q_idx, r_idx, grid_w
            )

            nn_distance, spread = spatial_statistics(
                q_idx, grid_w
            )

            category = file_path.parent.parent.name

            pair_id = (
                data["q_id"]
                + " | "
                + data["r_id"]
            )

            records.append({

                "model": model,
                "category": category,
                "subtype": data["subtype"],

                "pair_id": pair_id,
                "q_id": data["q_id"],
                "r_id": data["r_id"],

                "grid_h": grid_h,
                "grid_w": grid_w,

                "num_correspondences": len(q_idx),

                # Original zero-return convention
                "GC4_zero": gc4,
                "GC8_zero": gc8,

                # Undefined when no neighbors exist
                "GC4": (
                    gc4 if total4 > 0 else np.nan
                ),

                "GC8": (
                    gc8 if total8 > 0 else np.nan
                ),

                "Axis4": (
                    axis4 if total4 > 0 else np.nan
                ),

                "Axis8": (
                    axis8 if total8 > 0 else np.nan
                ),

                "RANSAC": ransac,

                "total4": total4,
                "total8": total8,

                "preserved4": pres4,
                "preserved8": pres8,

                "axis_preserved4": axis_pres4,
                "axis_preserved8": axis_pres8,

                "zero_neighbors4": int(total4 == 0),
                "zero_neighbors8": int(total8 == 0),

                "mean_nn_distance": nn_distance,
                "spatial_spread": spread,

                "original_GC4": data["original_GC4"],
                "original_GC8": data["original_GC8"],

                "original_preserved4":
                    data["original_preserved4"],

                "original_preserved8":
                    data["original_preserved8"],

                "original_total4":
                    data["original_total4"],

                "original_total8":
                    data["original_total8"],

                "source_file": str(file_path)
            })

        except Exception as e:

            errors.append({
                "model": model,
                "file": str(file_path),
                "error": str(e)
            })

if not records:
    raise RuntimeError(
        "No valid historical records found"
    )

df = pd.DataFrame(records)

df.to_csv(
    OUTPUT_DIR / "raw_results.csv",
    index=False
)

pd.DataFrame(
    errors,
    columns=["model", "file", "error"]
).to_csv(
    OUTPUT_DIR / "parse_errors.csv",
    index=False
)


# ==================================================
# Remove duplicate image pairs within each model
# ==================================================

duplicate_mask = df.duplicated(
    subset=["model", "pair_id"],
    keep=False
)

duplicates = df[duplicate_mask].copy()

duplicates.to_csv(
    OUTPUT_DIR / "duplicate_records.csv",
    index=False
)

unique_df = df.drop_duplicates(
    subset=["model", "pair_id"],
    keep="first"
).copy()

unique_df.to_csv(
    OUTPUT_DIR / "unique_results.csv",
    index=False
)


# ==================================================
# Identify common image pairs
# ==================================================

pair_sets = []

for model in MODELS:

    pair_sets.append(
        set(
            unique_df.loc[
                unique_df["model"] == model,
                "pair_id"
            ]
        )
    )

common_pairs = set.intersection(*pair_sets)

common_df = unique_df[
    unique_df["pair_id"].isin(common_pairs)
].copy()

common_df.to_csv(
    OUTPUT_DIR / "common_pair_results.csv",
    index=False
)


# ==================================================
# Dataset diagnostics
# ==================================================

diagnostic_records = []

for model in MODELS:

    raw = df[df["model"] == model]

    unique = unique_df[
        unique_df["model"] == model
    ]

    diagnostic_records.append({

        "model": model,

        "raw_records": len(raw),

        "unique_pairs": len(unique),

        "duplicate_records":
            len(raw) - len(unique),

        "common_pairs": len(common_pairs),

        "mean_correspondences":
            unique["num_correspondences"].mean(),

        "mean_total4":
            unique["total4"].mean(),

        "mean_total8":
            unique["total8"].mean(),

        "zero_neighbor_rate4":
            unique["zero_neighbors4"].mean(),

        "zero_neighbor_rate8":
            unique["zero_neighbors8"].mean(),

        "valid_RANSAC":
            unique["RANSAC"].notna().sum()
    })

diagnostics = pd.DataFrame(
    diagnostic_records
)

diagnostics.to_csv(
    OUTPUT_DIR / "dataset_diagnostics.csv",
    index=False
)


# ==================================================
# Safe Spearman correlation
# ==================================================

def safe_spearman(data, metric_a, metric_b):

    valid = data[
        [metric_a, metric_b]
    ].dropna()

    n = len(valid)

    if (
        n < 3
        or valid[metric_a].nunique() < 2
        or valid[metric_b].nunique() < 2
    ):
        return n, np.nan, np.nan

    rho, p_value = spearmanr(
        valid[metric_a],
        valid[metric_b]
    )

    return n, float(rho), float(p_value)


# ==================================================
# Correlation analysis
# ==================================================

correlation_records = []

for scope, dataset in [

    ("All unique records", unique_df),

    ("Common image pairs", common_df)

]:

    groups = [("All", dataset)]

    groups += [
        (
            model,
            dataset[dataset["model"] == model]
        )
        for model in MODELS
    ]

    for model, group in groups:

        for metric in [
            "GC4",
            "GC8",
            "Axis4",
            "Axis8",
            "original_GC4",
            "original_GC8"
        ]:

            n, rho, p_value = safe_spearman(
                group,
                metric,
                "RANSAC"
            )

            correlation_records.append({

                "scope": scope,
                "model": model,
                "metric": metric,

                "comparison": (
                    "Cross-subset"
                    if metric.startswith("original")
                    else "Same correspondences"
                ),

                "valid_records": n,
                "spearman_rho": rho,

                # Descriptive only:
                # pooled records may be dependent.
                "nominal_p_value": p_value
            })

correlations = pd.DataFrame(
    correlation_records
)

correlations.to_csv(
    OUTPUT_DIR / "correlations.csv",
    index=False
)


# ==================================================
# Aggregate historical GC
# ==================================================

historical_records = []

for model in MODELS:

    group = df[df["model"] == model]

    for mode in ["4", "8"]:

        preserved = group[
            "original_preserved" + mode
        ].sum(min_count=1)

        total = group[
            "original_total" + mode
        ].sum(min_count=1)

        historical_records.append({

            "model": model,
            "neighborhood": mode,

            "preserved": preserved,
            "total": total,

            "micro_average": (
                preserved / total
                if total > 0 else np.nan
            ),

            "macro_average": group[
                "original_GC" + mode
            ].mean()
        })

historical = pd.DataFrame(
    historical_records
)

historical.to_csv(
    OUTPUT_DIR / "historical_gc.csv",
    index=False
)


# ==================================================
# Category statistics
# ==================================================

category_stats = unique_df.groupby(
    "category"
).agg(

    records=("pair_id", "size"),

    GC4=("GC4", "mean"),
    GC8=("GC8", "mean"),

    Axis4=("Axis4", "mean"),
    Axis8=("Axis8", "mean"),

    RANSAC=("RANSAC", "mean"),

    total4=("total4", "mean"),
    total8=("total8", "mean"),

    zero_neighbors4=(
        "zero_neighbors4", "mean"
    ),

    zero_neighbors8=(
        "zero_neighbors8", "mean"
    )

)

category_stats.to_csv(
    OUTPUT_DIR / "category_statistics.csv"
)


# ==================================================
# Plot 1: Same-correspondence comparison
# ==================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(10, 4.5)
)

for ax, metric in zip(
    axes, ["GC4", "GC8"]
):

    valid = unique_df[
        [metric, "RANSAC"]
    ].dropna()

    n, rho, _ = safe_spearman(
        unique_df,
        metric,
        "RANSAC"
    )

    ax.scatter(
        valid["RANSAC"],
        valid[metric],
        s=22,
        alpha=0.4,
        edgecolors="none"
    )

    ax.set_xlabel(
        "RANSAC Inlier Ratio"
    )

    ax.set_ylabel(
        "GC-4N" if metric == "GC4"
        else "GC-8N"
    )

    ax.set_title(
        f"Spearman rho = {rho:.3f}, n = {n}"
    )

    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)

    ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "real_world_ransac.png",
    dpi=600
)

fig.savefig(
    OUTPUT_DIR / "real_world_ransac.pdf"
)

plt.close(fig)


# ==================================================
# Plot 2: Neighborhood availability
# ==================================================

availability = [
    1 - unique_df["zero_neighbors4"].mean(),
    1 - unique_df["zero_neighbors8"].mean()
]

plt.figure(figsize=(5, 4))

bars = plt.bar(
    ["4-neighbor", "8-neighbor"],
    availability,
    width=0.5
)

for bar, value in zip(
    bars, availability
):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.02,
        f"{value:.1%}",
        ha="center"
    )

plt.ylabel(
    "Fraction of Evaluable Records"
)

plt.ylim(0, 1.12)
plt.grid(axis="y", alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "neighbor_availability.png",
    dpi=600
)

plt.savefig(
    OUTPUT_DIR / "neighbor_availability.pdf"
)

plt.close()


# ==================================================
# Plot 3: Historical full-K vs local RANSAC
# ==================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(10, 4.5)
)

for ax, metric in zip(

    axes,

    ["original_GC4", "original_GC8"]

):

    valid = unique_df[
        [metric, "RANSAC"]
    ].dropna()

    n, rho, _ = safe_spearman(
        unique_df,
        metric,
        "RANSAC"
    )

    ax.scatter(
        valid["RANSAC"],
        valid[metric],
        s=22,
        alpha=0.4,
        edgecolors="none"
    )

    ax.set_xlabel(
        "Top-15 RANSAC Inlier Ratio"
    )

    ax.set_ylabel(
        "Historical Full-K GC-4N"
        if metric.endswith("4")
        else "Historical Full-K GC-8N"
    )

    ax.set_title(
        f"Spearman rho = {rho:.3f}, n = {n}"
    )

    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)

    ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "historical_gc_comparison.png",
    dpi=600
)

fig.savefig(
    OUTPUT_DIR / "historical_gc_comparison.pdf"
)

plt.close(fig)


# ==================================================
# Final summary
# ==================================================

pooled_correlations = correlations[
    correlations["model"] == "All"
][[
    "scope",
    "metric",
    "comparison",
    "valid_records",
    "spearman_rho"
]]

summary = []

summary.append(
    "Experiment 06: Real-world Validation"
)

summary.append("=" * 65)

summary.append(
    f"\nParsed records: {len(df)}"
)

summary.append(
    f"Unique model-pair records: {len(unique_df)}"
)

summary.append(
    f"Distinct image pairs: "
    f"{unique_df['pair_id'].nunique()}"
)

summary.append(
    f"Common image pairs: {len(common_pairs)}"
)

summary.append(
    f"Parsing errors: {len(errors)}"
)

summary.append(
    f"RANSAC threshold: "
    f"{RANSAC_THRESHOLD} patch units"
)

summary.append(
    "\nDataset diagnostics:\n"
    + diagnostics.round(4).to_string(index=False)
)

summary.append(
    "\nHistorical full-K GeoConsistency:\n"
    + historical.round(4).to_string(index=False)
)

summary.append(
    "\nPooled correlation results:\n"
    + pooled_correlations.round(4).to_string(
        index=False
    )
)

summary.append(
    "\nPer-model correlation results:\n"
    + correlations[
        correlations["model"] != "All"
    ][[
        "scope",
        "model",
        "metric",
        "valid_records",
        "spearman_rho"
    ]].round(4).to_string(index=False)
)

summary.append(
    "\nCategory statistics:\n"
    + category_stats.round(4).to_string()
)

summary.append(
    "\nImportant limitations:\n"
    "- Saved correspondences are historical "
    "visualization subsets.\n"
    "- Full-K correspondences are unavailable.\n"
    "- Zero-neighborhood GC is treated as undefined "
    "in the primary correlation analysis.\n"
    "- RANSAC uses a partial affine model and "
    "is not ground truth.\n"
    "- RANSAC thresholds are in patch units; "
    "physical image scales may differ.\n"
    "- Historical GC and Top-15 RANSAC use "
    "different correspondence subsets.\n"
    "- Repeated model-pair observations may be "
    "statistically dependent.\n"
    "- Pooled correlations are descriptive."
)

summary_text = "\n".join(summary)

with open(
    OUTPUT_DIR / "summary.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write(summary_text)

print("\n" + summary_text)

print("\nExperiment completed.")
print("Results saved to:", OUTPUT_DIR)
