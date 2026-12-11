
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib import font_manager
from matplotlib.ticker import MultipleLocator
from scipy.stats import spearmanr


# ==================================================
# Configuration
# ==================================================

ROOT = Path(__file__).resolve().parent

RESULTS = ROOT / "results"

OUTPUT = ROOT / "paper_results"

FIGURES = OUTPUT / "figures"
TABLES = OUTPUT / "tables"
SUMMARIES = OUTPUT / "summaries"

for folder in [FIGURES, TABLES, SUMMARIES]:
    folder.mkdir(parents=True, exist_ok=True)


# ==================================================
# Publication style
# ==================================================

available_fonts = {
    font.name
    for font in font_manager.fontManager.ttflist
}

FONT = (
    "Times New Roman"
    if "Times New Roman" in available_fonts
    else "DejaVu Serif"
)

plt.rcParams.update({
    "font.family": FONT,
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.5,
    "lines.markersize": 4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
    "figure.facecolor": "white"
})

COLORS = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#666666"
]

MODELS = ["DeiT", "DINOv2", "MAE", "Swin"]


# ==================================================
# Utility functions
# ==================================================

def load(exp, filename):

    return pd.read_csv(
        RESULTS / exp / filename
    )


def save_figure(fig, name):

    fig.tight_layout(pad=1.2)

    fig.savefig(
        FIGURES / f"{name}.png",
        dpi=600,
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURES / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Generated figure: {name}")


def save_table(df, name):

    df.to_csv(
        TABLES / f"{name}.csv",
        index=False
    )

    df.to_latex(
        TABLES / f"{name}.tex",
        index=False,
        escape=True,
        float_format="%.4f",
        na_rep="--"
    )

    print(f"Generated table: {name}")


def style_axis(ax):

    ax.grid(
        alpha=0.2,
        linewidth=0.5
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def score_axis(ax):

    style_axis(ax)

    ax.set_ylim(-0.02, 1.05)

    ax.yaxis.set_major_locator(
        MultipleLocator(0.2)
    )


def plot_curve(
    ax, x, y, sd=None,
    label=None,
    color=None,
    marker="o",
    linestyle="-"
):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    ax.plot(
        x, y,
        label=label,
        color=color,
        marker=marker,
        linestyle=linestyle
    )

    if sd is not None:

        sd = np.asarray(
            sd, dtype=float
        )

        ax.fill_between(
            x,
            np.clip(y - sd, 0, 1),
            np.clip(y + sd, 0, 1),
            color=color,
            alpha=0.10,
            linewidth=0
        )


def correlation(data, metric):

    valid = data[
        [metric, "RANSAC"]
    ].dropna()

    if (
        len(valid) < 3
        or valid[metric].nunique() < 2
        or valid["RANSAC"].nunique() < 2
    ):
        return np.nan, len(valid)

    rho, _ = spearmanr(
        valid[metric],
        valid["RANSAC"]
    )

    return rho, len(valid)


# ==================================================
# Figure 1: RANSAC comparison
# ==================================================

m = load("exp01", "mean_results.csv")
s = load("exp01", "std_results.csv")

m = m.sort_values("outlier_ratio")
s = s.sort_values("outlier_ratio")

x = m["outlier_ratio"] * 100

fig, axes = plt.subplots(
    1, 2,
    figsize=(7.16, 3.0),
    sharey=True
)

for ax, prefix, title in zip(
    axes,
    ["GC", "Swin"],
    [
        "(a) Adjacency-based",
        "(b) Axis-constrained"
    ]
):

    for mode, color, marker in [
        ("4", COLORS[0], "o"),
        ("8", COLORS[1], "s")
    ]:

        metric = prefix + mode

        plot_curve(
            ax, x,
            m[metric],
            s[metric],
            label=f"GC-{mode}N",
            color=color,
            marker=marker
        )

    plot_curve(
        ax, x,
        m["RANSAC"],
        s["RANSAC"],
        label="RANSAC",
        color=COLORS[2],
        marker="^"
    )

    ax.plot(
        x,
        (1 - m["outlier_ratio"]) ** 2,
        color=COLORS[4],
        linestyle=":",
        label=r"$(1-\epsilon)^2$"
    )

    ax.set_title(title)
    ax.set_xlabel("Outlier ratio (%)")

    score_axis(ax)
    ax.legend(frameon=False)

axes[0].set_ylabel("Consistency / inlier ratio")

save_figure(
    fig,
    "fig01_ransac_comparison"
)

table = m[[
    "outlier_ratio",
    "GC4",
    "GC8",
    "Swin4",
    "Swin8",
    "RANSAC"
]].copy()

table.columns = [
    "Outlier ratio",
    "GC-4N",
    "GC-8N",
    "Axis-GC-4N",
    "Axis-GC-8N",
    "RANSAC"
]

save_table(
    table,
    "tab01_ransac_comparison"
)


# ==================================================
# Figure 2: Scale sensitivity
# ==================================================

m = load("exp02", "mean_results.csv")
s = load("exp02", "std_results.csv")

m = m.sort_values("scale")
s = s.sort_values("scale")

x = m["scale"]

fig, axes = plt.subplots(
    1, 2,
    figsize=(7.16, 3.0)
)

ax = axes[0]

for metric, label, color, marker in [
    ("GC4", "GC-4N", COLORS[0], "o"),
    ("GC8", "GC-8N", COLORS[1], "s"),
    (
        "RANSAC_discrete",
        "RANSAC (discrete)",
        COLORS[2],
        "^"
    ),
    (
        "RANSAC_continuous",
        "RANSAC (continuous)",
        COLORS[4],
        "D"
    )
]:

    plot_curve(
        ax, x,
        m[metric],
        s[metric],
        label=label,
        color=color,
        marker=marker
    )

ax.set_title("(a) Geometric sensitivity")
ax.set_xlabel("Scale factor")
ax.set_ylabel("Consistency / inlier ratio")

score_axis(ax)
ax.legend(frameon=False)

ax = axes[1]

ax.plot(
    x,
    m["retained_patches"],
    marker="o",
    color=COLORS[0],
    label="Retained"
)

ax.plot(
    x,
    m["out_of_bounds"],
    marker="s",
    color=COLORS[1],
    label="Out of bounds"
)

ax.plot(
    x,
    m["duplicates"],
    marker="^",
    color=COLORS[2],
    label="Duplicates removed"
)

ax.set_title("(b) Patch retention")
ax.set_xlabel("Scale factor")
ax.set_ylabel("Number of patches")
ax.set_ylim(0, 105)

style_axis(ax)
ax.legend(frameon=False)

save_figure(
    fig,
    "fig02_scale_sensitivity"
)

save_table(
    m[[
        "scale",
        "GC4",
        "GC8",
        "RANSAC_discrete",
        "RANSAC_continuous",
        "retained_patches",
        "out_of_bounds",
        "duplicates"
    ]],
    "tab02_scale_sensitivity"
)


# ==================================================
# Figure 3: Pairing sensitivity
# ==================================================

m = load("exp03", "mean_results.csv")
s = load("exp03", "std_results.csv")

fig, axes = plt.subplots(
    1, 2,
    figsize=(7.16, 3.0)
)

ax = axes[0]

methods = [
    "Ground truth",
    "Shared permutation",
    "Attention rank",
    "Independent permutation"
]

for i, method in enumerate(methods):

    a = m[
        m["method"] == method
    ].sort_values("attention_noise")

    b = s[
        s["method"] == method
    ].sort_values("attention_noise")

    plot_curve(
        ax,
        a["attention_noise"],
        a["GC4"],
        b["GC4"],
        label=method,
        color=COLORS[i],
        marker=["o", "s", "^", "D"][i],
        linestyle="--" if i == 1 else "-"
    )

ax.set_title("(a) Pairing strategies")
ax.set_xlabel("Attention noise")
ax.set_ylabel("GC-4N")

score_axis(ax)
ax.legend(frameon=False)

ax = axes[1]

a = m[
    m["method"] == "Attention rank"
].sort_values("attention_rho")

for metric, label, color, marker in [
    (
        "true_inlier_ratio",
        "Correct correspondence",
        COLORS[4],
        "D"
    ),
    ("GC4", "GC-4N", COLORS[0], "o"),
    ("GC8", "GC-8N", COLORS[1], "s"),
    ("RANSAC", "RANSAC", COLORS[2], "^")
]:

    plot_curve(
        ax,
        a["attention_rho"],
        a[metric],
        label=label,
        color=color,
        marker=marker
    )

ax.set_title("(b) Rank sensitivity")
ax.set_xlabel("Attention rank correlation")
ax.set_ylabel("Consistency / inlier ratio")
ax.set_xlim(0, 1.03)

score_axis(ax)
ax.legend(frameon=False)

save_figure(
    fig,
    "fig03_pairing_sensitivity"
)

save_table(
    m[[
        "attention_noise",
        "method",
        "attention_rho",
        "true_inlier_ratio",
        "GC4",
        "GC8",
        "RANSAC"
    ]],
    "tab03_pairing_sensitivity"
)


# ==================================================
# Figure 4: Spatial distribution
# ==================================================

m = load("exp04", "mean_results.csv")
s = load("exp04", "std_results.csv")

distributions = [
    "Uniform",
    "Random",
    "Clustered"
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(7.16, 5.6)
)

for ax, metric, title in [
    (axes[0, 0], "GC4", "(a) GC-4N"),
    (axes[0, 1], "GC8", "(b) GC-8N")
]:

    for i, distribution in enumerate(
        distributions
    ):

        a = m[
            m["distribution"] == distribution
        ].sort_values("outlier_ratio")

        b = s[
            s["distribution"] == distribution
        ].sort_values("outlier_ratio")

        plot_curve(
            ax,
            a["outlier_ratio"] * 100,
            a[metric],
            b[metric],
            label=distribution,
            color=COLORS[i],
            marker=["o", "s", "^"][i]
        )

    ax.set_title(title)
    ax.set_xlabel("Outlier ratio (%)")
    ax.set_ylabel("GeoConsistency")

    score_axis(ax)
    ax.legend(frameon=False)

a = m[
    np.isclose(m["outlier_ratio"], 0)
].set_index("distribution").loc[
    distributions
]

x = np.arange(3)
width = 0.34

ax = axes[1, 0]

ax.bar(
    x - width / 2,
    a["total4"],
    width,
    color=COLORS[0],
    label="4N"
)

ax.bar(
    x + width / 2,
    a["total8"],
    width,
    color=COLORS[1],
    label="8N"
)

ax.set_title("(c) Neighborhood availability")
ax.set_xticks(x)
ax.set_xticklabels(distributions)
ax.set_ylabel("Directed neighborhood count")

style_axis(ax)
ax.legend(frameon=False)

b = s[
    np.isclose(s["outlier_ratio"], 0.5)
].set_index("distribution").loc[
    distributions
]

ax = axes[1, 1]

ax.bar(
    x - width / 2,
    b["GC4"],
    width,
    color=COLORS[0],
    label="4N"
)

ax.bar(
    x + width / 2,
    b["GC8"],
    width,
    color=COLORS[1],
    label="8N"
)

ax.set_title("(d) Variability at 50% outliers")
ax.set_xticks(x)
ax.set_xticklabels(distributions)
ax.set_ylabel("Standard deviation")

style_axis(ax)
ax.legend(frameon=False)

save_figure(
    fig,
    "fig04_spatial_distribution"
)

save_table(
    m[[
        "distribution",
        "outlier_ratio",
        "GC4",
        "GC8",
        "total4",
        "total8",
        "zero_neighbors4",
        "zero_neighbors8"
    ]],
    "tab04_spatial_distribution"
)


# ==================================================
# Figure 5: Implementation comparison
# ==================================================

m = load("exp05", "mean_results.csv")
s = load("exp05", "std_results.csv")

order = [
    "Identity",
    "Translation",
    "Rotation 90",
    "Rotation 180",
    "Rotation 270",
    "Horizontal Flip",
    "Vertical Flip",
    "Diagonal Reflection"
]

m = m.set_index(
    "transformation"
).loc[order]

s = s.set_index(
    "transformation"
).loc[order]

labels = [
    "Identity",
    "Translation",
    "Rot. 90",
    "Rot. 180",
    "Rot. 270",
    "H. flip",
    "V. flip",
    "Diag. refl."
]

fig, axes = plt.subplots(
    1, 2,
    figsize=(7.16, 3.2),
    sharey=True
)

x = np.arange(len(order))
width = 0.34

for ax, mode in zip(
    axes, ["4", "8"]
):

    ax.bar(
        x - width / 2,
        m["GC" + mode],
        width,
        color=COLORS[0],
        label="Adjacency-based"
    )

    ax.bar(
        x + width / 2,
        m["Swin" + mode],
        width,
        yerr=s["Swin" + mode],
        capsize=2,
        color=COLORS[1],
        label="Axis-constrained"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        labels,
        rotation=45,
        ha="right"
    )

    ax.set_title(
        f"({'a' if mode == '4' else 'b'}) "
        f"{mode}-neighbor"
    )

    score_axis(ax)
    ax.legend(frameon=False)

axes[0].set_ylabel("GeoConsistency")

save_figure(
    fig,
    "fig05_transformation_sensitivity"
)

table = m[[
    "GC4",
    "GC8",
    "Swin4",
    "Swin8"
]].reset_index()

table.columns = [
    "Transformation",
    "GC-4N",
    "GC-8N",
    "Axis-GC-4N",
    "Axis-GC-8N"
]

save_table(
    table,
    "tab05_transformation_sensitivity"
)


# ==================================================
# Figure 6: Real-world validation
# ==================================================

real = load(
    "exp06",
    "common_pair_results.csv"
)

fig, axes = plt.subplots(
    2, 2,
    figsize=(7.16, 5.6)
)

for ax, model, letter in zip(
    axes.flat,
    MODELS,
    ["a", "b", "c", "d"]
):

    data = real[
        real["model"] == model
    ]

    rho4, n4 = correlation(
        data, "GC4"
    )

    rho8, n8 = correlation(
        data, "GC8"
    )

    for metric, color, marker, rho in [
        ("GC4", COLORS[0], "o", rho4),
        ("GC8", COLORS[1], "^", rho8)
    ]:

        valid = data[
            [metric, "RANSAC"]
        ].dropna()

        ax.scatter(
            valid["RANSAC"],
            valid[metric],
            s=13,
            alpha=0.50,
            color=color,
            marker=marker,
            edgecolors="none",
            label=(
                f"GC-{metric[-1]}N "
                f"(rho={rho:.3f})"
            )
        )

    ax.set_title(
        f"({letter}) {model}"
    )

    ax.set_xlabel(
        "RANSAC inlier ratio"
    )

    ax.set_ylabel(
        "GeoConsistency"
    )

    ax.set_xlim(-0.03, 1.03)

    score_axis(ax)
    ax.legend(frameon=False)

save_figure(
    fig,
    "fig06_real_world_validation"
)


# ==================================================
# Table 6: Real-world correlations
# ==================================================

correlations = load(
    "exp06",
    "correlations.csv"
)

table = correlations[
    (
        correlations["scope"]
        == "Common image pairs"
    )
    &
    (
        correlations["metric"].isin(
            ["GC4", "GC8", "Axis4", "Axis8"]
        )
    )
].copy()

rho_table = table.pivot(
    index="model",
    columns="metric",
    values="spearman_rho"
)

rho_table = rho_table.reindex(
    MODELS + ["All"]
)

rho_table = rho_table[[
    "GC4", "GC8", "Axis4", "Axis8"
]]

rho_table = rho_table.reset_index()

rho_table.columns = [
    "Backbone",
    "GC-4N",
    "GC-8N",
    "Axis-GC-4N",
    "Axis-GC-8N"
]

save_table(
    rho_table,
    "tab06_real_world_correlations"
)

save_table(
    table[[
        "model",
        "metric",
        "valid_records",
        "spearman_rho"
    ]],
    "tab06_real_world_sample_counts"
)


# ==================================================
# Figure 7: Synthetic vs real-world
# ==================================================

synthetic = load(
    "exp01",
    "raw_results.csv"
)

unique_real = load(
    "exp06",
    "unique_results.csv"
)

comparison = []

for synthetic_metric, real_metric, label in [
    ("GC4", "GC4", "GC-4N"),
    ("GC8", "GC8", "GC-8N"),
    ("Swin4", "Axis4", "Axis-GC-4N"),
    ("Swin8", "Axis8", "Axis-GC-8N")
]:

    rho_s, n_s = correlation(
        synthetic,
        synthetic_metric
    )

    rho_r, n_r = correlation(
        unique_real,
        real_metric
    )

    comparison.append({
        "Metric": label,
        "Synthetic": rho_s,
        "Real-world pooled": rho_r,
        "Synthetic records": n_s,
        "Real-world records": n_r
    })

comparison = pd.DataFrame(
    comparison
)

fig, ax = plt.subplots(
    figsize=(5.0, 3.0)
)

x = np.arange(len(comparison))
width = 0.34

ax.bar(
    x - width / 2,
    comparison["Synthetic"],
    width,
    color=COLORS[0],
    label="Synthetic"
)

ax.bar(
    x + width / 2,
    comparison["Real-world pooled"],
    width,
    color=COLORS[1],
    label="Real-world (pooled)"
)

ax.set_xticks(x)

ax.set_xticklabels(
    comparison["Metric"],
    rotation=15
)

ax.set_ylabel(
    "Spearman correlation"
)

score_axis(ax)
ax.legend(frameon=False)

save_figure(
    fig,
    "fig07_synthetic_vs_real"
)

save_table(
    comparison,
    "tab07_synthetic_vs_real"
)


# ==================================================
# Supplementary audit table
# ==================================================

audit = load(
    "audit",
    "aggregation_audit.csv"
)

save_table(
    audit,
    "supp_historical_data_audit"
)

diagnostics = load(
    "exp06",
    "dataset_diagnostics.csv"
)

save_table(
    diagnostics,
    "supp_dataset_diagnostics"
)


# ==================================================
# Consolidated experiment summaries
# ==================================================

summary_sections = []

for exp in [
    "exp01",
    "exp02",
    "exp03",
    "exp04",
    "exp05",
    "exp06",
    "audit"
]:

    path = (
        RESULTS / exp / "summary.txt"
    )

    if path.exists():

        content = path.read_text(
            encoding="utf-8"
        )

        summary_sections.append(
            "\n" + "=" * 70
            + "\n" + exp.upper()
            + "\n" + "=" * 70
            + "\n" + content
        )

with open(
    SUMMARIES / "all_experiment_results.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "\n".join(summary_sections)
    )


# ==================================================
# Methodological limitations
# ==================================================

limitations = """
Methodological notes
====================

1. Experiments 1-5 use controlled synthetic
   patch correspondences.

2. The synthetic experiments do not evaluate
   trained backbone performance.

3. Adjacency-based and axis-constrained
   neighborhood rules are distinguished.

4. GeoConsistency is sensitive to correspondence
   quality, scale, and spatial distribution.

5. A zero-neighborhood score is not evidence
   of incorrect geometry.

6. Real-world analysis uses historical Top-15
   visualization correspondences.

7. Historical full-K correspondence coordinates
   are unavailable.

8. RANSAC uses a partial affine model with a
   threshold of 0.5 patch units.

9. RANSAC inliers are not ground-truth matches.

10. The real-world pooled correlations are
    descriptive and may reflect between-model
    differences.

11. The 288 common model-pair records represent
    72 distinct ordered image pairs.

12. Historical full-K scores cannot be directly
    compared with Top-15 RANSAC as if they used
    identical correspondences.

13. The historical paper values require
    verification against the original manuscript.

14. Historical implementations differ in their
    neighborhood preservation criteria.

15. The theoretical squared-inlier curve is
    an approximation under random corruption.

16. Synthetic and real-world correlation values
    are not directly comparable measures of
    generalization performance.

17. The generated figures are publication
    candidates, not final manuscript selections.
"""

with open(
    SUMMARIES / "methodological_notes.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write(limitations.strip())


# ==================================================
# Finish
# ==================================================

print("\n" + "=" * 60)
print("Paper results generated successfully.")
print("=" * 60)

print("Font:", FONT)

print(
    "PNG figures:",
    len(list(FIGURES.glob("*.png")))
)

print(
    "PDF figures:",
    len(list(FIGURES.glob("*.pdf")))
)

print(
    "LaTeX tables:",
    len(list(TABLES.glob("*.tex")))
)

print("Output directory:", OUTPUT)
