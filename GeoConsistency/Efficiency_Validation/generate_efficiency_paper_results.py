
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager


# ========================================
# Paths
# ========================================

ROOT = Path("results")

OUTPUT = Path("paper_results")

FIGURES = OUTPUT / "figures"
TABLES = OUTPUT / "tables"
SUMMARIES = OUTPUT / "summaries"

for directory in [FIGURES, TABLES, SUMMARIES]:
    directory.mkdir(parents=True, exist_ok=True)


# ========================================
# Load experiment results
# ========================================

latency = pd.read_csv(
    ROOT / "exp07/summary_results.csv"
)

memory = pd.read_csv(
    ROOT / "exp08/mean_results.csv"
)

memory_std = pd.read_csv(
    ROOT / "exp08/std_results.csv"
)

candidates = pd.read_csv(
    ROOT / "exp09/mean_results.csv"
)

candidates_std = pd.read_csv(
    ROOT / "exp09/std_results.csv"
)

components = pd.read_csv(
    ROOT / "exp09_components/mean_results.csv"
)

components_std = pd.read_csv(
    ROOT / "exp09_components/std_results.csv"
)

flops = pd.read_csv(
    ROOT / "exp10/flops_per_pair.csv"
)

candidate_flops = pd.read_csv(
    ROOT / "exp10/candidate_flops.csv"
)


# ========================================
# Paper figure style
# ========================================

available_fonts = {
    f.name for f in font_manager.fontManager.ttflist
}

font = (
    "Times New Roman"
    if "Times New Roman" in available_fonts
    else "DejaVu Serif"
)

plt.rcParams.update({
    "font.family": font,
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

MODELS = ["R2Former", "GAViT"]
GROUPS = ["A", "B"]

COLORS = {
    "R2Former": "#54799B",
    "GAViT": "#D58A52",
}

HATCHES = {
    "R2Former": "",
    "GAViT": "//",
}

GROUP_LABELS = [
    "A: Different input settings",
    "B: Matched inputs",
]


def save_figure(fig, name):

    fig.tight_layout()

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

    print("Created figure:", name)


def save_table(df, name):

    df.to_csv(
        TABLES / f"{name}.csv",
        index=False
    )

    df.to_latex(
        TABLES / f"{name}.tex",
        index=False,
        float_format="%.4f",
        escape=True
    )

    print("Created table:", name)


def select(df, group, model):

    return df[
        (df["configuration"] == group)
        & (df["model"] == model)
    ].iloc[0]


def grouped_bar(
    ax, df, metric, ylabel,
    std_df=None, std_column=None
):

    x = np.arange(2)
    width = 0.32

    for i, model in enumerate(MODELS):

        values = [
            select(df, group, model)[metric]
            for group in GROUPS
        ]

        errors = None

        if std_df is not None:

            errors = [
                select(std_df, group, model)[
                    std_column or metric
                ]
                for group in GROUPS
            ]

        ax.bar(
            x + (i - 0.5) * width,
            values,
            width,
            yerr=errors,
            capsize=3,
            color=COLORS[model],
            hatch=HATCHES[model],
            edgecolor="black",
            linewidth=0.5,
            label=model,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(GROUP_LABELS)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend()


# ========================================
# Fig. 8: Single-pair latency
# ========================================

fig, ax = plt.subplots(figsize=(7, 4))

grouped_bar(
    ax,
    latency,
    "mean_ms",
    "Inference latency (ms / pair)",
    std_df=latency,
    std_column="std_ms",
)

save_figure(
    fig, "fig08_inference_latency"
)


# ========================================
# Fig. 9: Runtime memory
# ========================================

fig, axes = plt.subplots(
    1, 2, figsize=(12, 4)
)

grouped_bar(
    axes[0],
    memory,
    "peak_working_set_mib",
    "Peak process working set (MiB)",
    std_df=memory_std,
)

grouped_bar(
    axes[1],
    memory,
    "peak_increase_mib",
    "Peak increase above baseline (MiB)",
    std_df=memory_std,
)

axes[0].set_title("(a) Peak working set")
axes[1].set_title("(b) Memory increase")

save_figure(
    fig, "fig09_runtime_memory"
)


# ========================================
# Fig. 10: Candidate sensitivity
# ========================================

fig, axes = plt.subplots(
    1, 2, figsize=(10, 4)
)

for ax, group in zip(axes, GROUPS):

    for model in MODELS:

        m = candidates[
            (candidates["configuration"] == group)
            & (candidates["model"] == model)
        ].sort_values("candidates")

        s = candidates_std[
            (candidates_std["configuration"] == group)
            & (candidates_std["model"] == model)
        ].sort_values("candidates")

        ax.errorbar(
            m["candidates"],
            m["query_latency_ms"] / 1000,
            yerr=s["query_latency_ms"] / 1000,
            marker="o" if model == "R2Former" else "s",
            linestyle="-" if model == "R2Former" else "--",
            color=COLORS[model],
            capsize=3,
            label=model,
        )

    ax.set_xlabel("Number of candidates")
    ax.set_ylabel("Reranking latency (s / query)")

    ax.set_title(
        "(a) Different input settings"
        if group == "A"
        else "(b) Matched inputs"
    )

    ax.set_xticks([5, 20, 50, 100])
    ax.grid(alpha=0.2)
    ax.legend()

save_figure(
    fig, "fig10_candidate_sensitivity"
)


# ========================================
# Fig. 11: Component-level profiling
# ========================================

component_columns = [
    "transformer_ms",
    "knn_ms",
    "gat_ms",
    "other_ms",
]

component_labels = [
    "Transformer",
    "kNN graph construction",
    "GAT",
    "Other operations",
]

component_colors = [
    "#54799B",
    "#D9AC60",
    "#649B85",
    "#B4B4B4",
]

data = components.set_index("model").loc[MODELS]

fig, ax = plt.subplots(figsize=(6.5, 4.5))

bottom = np.zeros(len(MODELS))

for column, label, color in zip(
    component_columns,
    component_labels,
    component_colors,
):

    values = data[column].to_numpy()

    ax.bar(
        MODELS,
        values,
        bottom=bottom,
        color=color,
        edgecolor="black",
        linewidth=0.4,
        width=0.5,
        label=label,
    )

    bottom += values

ax.set_ylabel("Runtime (ms / pair)")
ax.legend()
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_figure(
    fig, "fig11_component_profiling"
)


# ========================================
# Fig. 12: FLOPs breakdown
# ========================================

flops_columns = [
    "local_correlation_gflops",
    "transformer_linear_gflops",
    "transformer_attention_gflops",
    "gat_projection_gflops",
    "gat_attention_gflops",
    "gat_aggregation_gflops",
    "other_linear_gflops",
]

flops_labels = [
    "Local correlation",
    "Transformer linear",
    "Transformer attention",
    "GAT projection",
    "GAT attention",
    "GAT aggregation",
    "Other linear",
]

flops_colors = [
    "#B4B4B4",
    "#91B3D2",
    "#416B95",
    "#649B85",
    "#A0C4A8",
    "#C8DCCB",
    "#D9AC60",
]

ordered_flops = pd.DataFrame([
    select(flops, group, model)
    for group in GROUPS
    for model in MODELS
])

fig, ax = plt.subplots(figsize=(8, 4.5))

x = np.arange(4)
bottom = np.zeros(4)

for column, label, color in zip(
    flops_columns,
    flops_labels,
    flops_colors,
):

    values = ordered_flops[column].to_numpy()

    ax.bar(
        x,
        values,
        bottom=bottom,
        color=color,
        edgecolor="black",
        linewidth=0.3,
        label=label,
    )

    bottom += values

ax.set_xticks(x)

ax.set_xticklabels([
    "A: R2Former",
    "A: GAViT",
    "B: R2Former",
    "B: GAViT",
])

ax.set_ylabel(
    "Major arithmetic GFLOPs / pair"
)

ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_figure(
    fig, "fig12_flops_breakdown"
)


# ========================================
# Fig. 13: Candidate FLOPs
# ========================================

fig, axes = plt.subplots(
    1, 2, figsize=(10, 4)
)

for ax, group in zip(axes, GROUPS):

    for model in MODELS:

        sub = candidate_flops[
            (candidate_flops["configuration"] == group)
            & (candidate_flops["model"] == model)
        ].sort_values("candidates")

        ax.plot(
            sub["candidates"],
            sub["gflops_per_query"],
            marker="o" if model == "R2Former" else "s",
            linestyle="-" if model == "R2Former" else "--",
            color=COLORS[model],
            label=model,
        )

    ax.set_xlabel("Number of candidates")

    ax.set_ylabel(
        "Major arithmetic GFLOPs / query"
    )

    ax.set_title(
        "(a) Different input settings"
        if group == "A"
        else "(b) Matched inputs"
    )

    ax.grid(alpha=0.2)
    ax.legend()

save_figure(
    fig, "fig13_candidate_flops"
)


# ========================================
# Tab. 8: Comprehensive efficiency table
# ========================================

records = []

for group in GROUPS:

    for model in MODELS:

        l = select(latency, group, model)
        m = select(memory, group, model)
        f = select(flops, group, model)

        c = candidates[
            (candidates["configuration"] == group)
            & (candidates["model"] == model)
        ]

        t5 = c[
            c["candidates"] == 5
        ]["query_latency_ms"].iloc[0]

        t100 = c[
            c["candidates"] == 100
        ]["query_latency_ms"].iloc[0]

        records.append({
            "Configuration": group,
            "Model": model,
            "Local patches": int(l["num_local"]),
            "Num corr": int(l["num_corr"]),
            "Parameters (K)": l["parameters"] / 1000,
            "GFLOPs / pair": f["total_gflops"],
            "Latency (ms)": l["mean_ms"],
            "Latency std (ms)": l["std_ms"],
            "Peak working set (MiB)":
                m["peak_working_set_mib"],
            "Peak increase (MiB)":
                m["peak_increase_mib"],
            "5 candidates (s)": t5 / 1000,
            "100 candidates (s)": t100 / 1000,
        })

overview = pd.DataFrame(records)

save_table(
    overview,
    "tab08_efficiency_overview"
)


# ========================================
# Tab. 9: Relative changes
# ========================================

metrics = [
    "Parameters (K)",
    "GFLOPs / pair",
    "Latency (ms)",
    "Peak working set (MiB)",
    "Peak increase (MiB)",
    "5 candidates (s)",
    "100 candidates (s)",
]

relative_records = []

for metric in metrics:

    row = {"Metric": metric}

    for group in GROUPS:

        sub = overview[
            overview["Configuration"] == group
        ]

        r = sub[
            sub["Model"] == "R2Former"
        ][metric].iloc[0]

        g = sub[
            sub["Model"] == "GAViT"
        ][metric].iloc[0]

        row[f"Configuration {group} (%)"] = (
            (g / r - 1) * 100
        )

    relative_records.append(row)

relative = pd.DataFrame(relative_records)

save_table(
    relative,
    "tab09_relative_changes"
)


# ========================================
# Detailed supplementary tables
# ========================================

save_table(
    latency,
    "tab10_latency_statistics"
)

save_table(
    memory,
    "tab11_runtime_memory"
)

save_table(
    candidates,
    "tab12_candidate_latency"
)

save_table(
    components,
    "tab13_component_profiling"
)

save_table(
    flops,
    "tab14_flops_breakdown"
)

save_table(
    candidate_flops,
    "tab15_candidate_flops"
)

scaling = pd.read_csv(
    ROOT / "exp09/candidate_scaling.csv"
)

save_table(
    scaling,
    "tab16_candidate_scaling"
)


# ========================================
# Fig. 14: Relative efficiency comparison
# ========================================

fig, ax = plt.subplots(figsize=(8, 5))

y = np.arange(len(relative))
height = 0.32

ax.barh(
    y - height / 2,
    relative["Configuration A (%)"],
    height,
    color="#54799B",
    label="Configuration A",
)

ax.barh(
    y + height / 2,
    relative["Configuration B (%)"],
    height,
    color="#D58A52",
    hatch="//",
    label="Configuration B",
)

ax.set_yticks(y)
ax.set_yticklabels(relative["Metric"])

ax.axvline(
    0, color="black", linewidth=0.8
)

ax.set_xlabel(
    "Relative change of GAViT (%)"
)

ax.invert_yaxis()
ax.grid(axis="x", alpha=0.2)
ax.legend()

save_figure(
    fig, "fig14_relative_efficiency"
)


# ========================================
# Combined experimental report
# ========================================

report_sections = []

for folder in [
    "exp07",
    "exp08",
    "exp09",
    "exp09_components",
    "exp10",
]:

    path = ROOT / folder / "summary.txt"

    report_sections.append(
        "=" * 80
        + "\n"
        + folder.upper()
        + "\n"
        + "=" * 80
        + "\n"
        + path.read_text(encoding="utf-8")
    )

report_sections.append(
    "\nCOMPREHENSIVE EFFICIENCY RESULTS\n"
    + overview.to_string(index=False)
)

report_sections.append(
    "\nRELATIVE CHANGES\n"
    + relative.to_string(index=False)
)

(SUMMARIES / "all_efficiency_results.txt").write_text(
    "\n\n".join(report_sections),
    encoding="utf-8"
)


# ========================================
# Methodological notes
# ========================================

notes = """
EFFICIENCY VALIDATION: METHODOLOGICAL NOTES

1. Experimental environment

CPU: Intel Core i7-10510U
Physical cores: 4
Logical processors: 8
RAM: 7.79 GiB
OS: Windows 10
PyTorch: 2.4.1+cpu
PyTorch Geometric: 2.5.3
Precision: FP32
CPU threads: 4

2. Experimental scope

All experiments evaluate the reranking module only.
Synthetic global and local descriptors are used.
Model weights are randomly initialized.
No training or accuracy evaluation is performed.

The results must not be interpreted as end-to-end
GPU inference measurements.

3. Configuration A

R2Former:
500 local patches, 5 correspondences,
6 global Transformer blocks.

GAViT:
250 local patches, 3 correspondences,
2 Transformer blocks and 2 GAT layers.

These configurations use different input sizes.
Their correspondence to historical trained models
must be verified before describing them as
the original experimental configurations.

4. Configuration B

Both models:
250 local patches and 3 correspondences.

This controls input dimensions but does not
isolate GAT as the only architectural difference.

5. Latency

20 warm-up iterations and 100 timed iterations.
Batch size is 1.
Graph construction is included in GAViT latency.

6. Runtime memory

Three independent processes per configuration.
Windows peak process working set is measured.
This includes Python and runtime library overhead.

The peak increase above baseline is not an exact
measurement of intermediate tensor memory.

7. Candidate sensitivity

Candidate counts: 1, 5, 20, 50 and 100.
Candidates are processed sequentially.
Five repeated measurements per candidate count.

Final score sorting is included.
Feature extraction and global retrieval are excluded.
Recall sensitivity is not evaluated.

8. Component profiling

Forward hooks and a kNN wrapper are used.
Profiling instrumentation introduces overhead.
Other operations include uninstrumented operations
and measurement overhead.

9. FLOPs

Major arithmetic operations are estimated using
actual tensor dimensions captured during forward.

Convention: 1 MAC = 2 FLOPs.

The estimate includes major linear projections,
attention matrix products, local correlations,
and selected GAT arithmetic operations.

kNN search, sorting, indexing, normalization,
softmax, activations, bias additions, pooling,
and positional encoding are not counted.

Candidate FLOPs are analytically scaled from
single-pair estimates.

10. Historical FLOPs

The previously reported 48.50 and 31.00 GFLOPs
must be checked against their original calculation
scope, model settings and counting conventions.

The new reranking-only estimates must not be
treated as directly interchangeable with them.

11. Interpretation

The tested GAViT configuration reduces parameter
count and arithmetic cost under Configuration A.

Under matched inputs, GAViT exhibits higher
arithmetic cost, CPU latency and process memory.

The longer pre-aggregation attention sequence
is a major contributor to the measured runtime
difference.

These findings are specific to the tested
implementations, configurations and CPU environment.

12. Limitations

No GPU benchmark is available.
No trained checkpoint is evaluated.
No end-to-end inference benchmark is performed.
No candidate-dependent Recall is measured.

The benchmark uses fixed execution order and
a resource-constrained personal computer.
Generalization to other hardware is not established.

All generated figure and table numbers are
provisional and may be changed during manuscript
integration.
"""

(SUMMARIES / "methodological_notes.txt").write_text(
    notes.strip(),
    encoding="utf-8"
)


# ========================================
# Finish
# ========================================

print("\n" + "=" * 70)

print("COMPREHENSIVE EFFICIENCY RESULTS")

print(overview.to_string(index=False))

print("\nRELATIVE CHANGES")

print(relative.to_string(index=False))

print("\nEfficiency paper results generated.")

print("Figures:", FIGURES)
print("Tables:", TABLES)
print("Summaries:", SUMMARIES)
