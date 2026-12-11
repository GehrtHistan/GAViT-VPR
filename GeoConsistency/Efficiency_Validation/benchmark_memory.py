
import sys
import gc
import json
import subprocess
from pathlib import Path


OUTPUT_DIR = Path("results/exp08")

CONFIGS = [
    ("A", "R2Former", 500, 5, 6),
    ("A", "GAViT", 250, 3, 2),
    ("B", "R2Former", 250, 3, 6),
    ("B", "GAViT", 250, 3, 2),
]

SEED = 42
THREADS = 4
TRIALS = 3
MIB = 1024 ** 2


# ==============================
# Independent worker process
# ==============================

def worker(index, trial):

    import torch
    import psutil

    from torch import nn
    from functools import partial

    from models.R2Former_cpu import R2Former
    from models.GAViT_cpu import R2Former as GAViT

    group, name, n, corr, depth = CONFIGS[index]

    torch.manual_seed(SEED)
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)

    model_class = (
        R2Former if name == "R2Former"
        else GAViT
    )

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
    ).cpu().eval()

    generator = torch.Generator()
    generator.manual_seed(SEED)

    x_global = torch.randn(
        1, 256, generator=generator
    )

    y_global = torch.randn(
        1, 256, generator=generator
    )

    x_local = torch.cat([
        torch.rand(
            1, n, 3, generator=generator
        ),
        torch.randn(
            1, n, 128, generator=generator
        ),
    ], dim=-1)

    y_local = torch.cat([
        torch.rand(
            1, n, 3, generator=generator
        ),
        torch.randn(
            1, n, 128, generator=generator
        ),
    ], dim=-1)

    inputs = (
        x_global, x_local,
        y_global, y_local
    )

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    parameter_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    )

    input_bytes = sum(
        t.numel() * t.element_size()
        for t in inputs
    )

    process = psutil.Process()

    gc.collect()

    available_before = (
        psutil.virtual_memory().available
    )

    before = process.memory_info()

    baseline_rss = before.rss
    peak_before = before.peak_wset

    # Complete forward, including graph construction
    with torch.inference_mode():

        output = model(*inputs)

        assert output[0].shape == (1, 2)
        assert output[1].shape == (1,)

    after = process.memory_info()

    peak_after = after.peak_wset

    record = {
        "configuration": group,
        "model": name,
        "trial": trial,
        "num_local": n,
        "num_corr": corr,
        "depth": depth,
        "parameters": parameter_count,
        "parameter_memory_mib":
            parameter_bytes / MIB,
        "input_memory_mib":
            input_bytes / MIB,
        "baseline_rss_mib":
            baseline_rss / MIB,
        "peak_before_mib":
            peak_before / MIB,
        "peak_working_set_mib":
            peak_after / MIB,
        "peak_increase_mib":
            max(0, peak_after - baseline_rss) / MIB,
        "new_peak_mib":
            max(0, peak_after - peak_before) / MIB,
        "post_forward_rss_mib":
            after.rss / MIB,
        "available_before_mib":
            available_before / MIB,
    }

    print("RESULT_JSON:" + json.dumps(record))


# ==============================
# Main experiment
# ==============================

def main():

    OUTPUT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    records = []

    for index, config in enumerate(CONFIGS):

        group, name, n, corr, depth = config

        print("\n" + "=" * 60)
        print("Configuration:", group)
        print("Model:", name)

        for trial in range(1, TRIALS + 1):

            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    str(index),
                    str(trial),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            if result.returncode != 0:

                print(result.stdout)
                print(result.stderr)

                raise RuntimeError(
                    "Memory worker failed."
                )

            lines = [
                line for line in
                result.stdout.splitlines()
                if line.startswith("RESULT_JSON:")
            ]

            if not lines:
                raise RuntimeError(
                    "Worker returned no results."
                )

            record = json.loads(
                lines[-1].split(":", 1)[1]
            )

            records.append(record)

            print(
                f"Trial {trial}: "
                f"Peak = "
                f"{record['peak_working_set_mib']:.2f} MiB, "
                f"Increase = "
                f"{record['peak_increase_mib']:.2f} MiB"
            )

            # Save after each completed trial
            (OUTPUT_DIR / "raw_results.json").write_text(
                json.dumps(records, indent=2),
                encoding="utf-8"
            )

    # Import analysis libraries only after workers finish
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    df = pd.DataFrame(records)

    df.to_csv(
        OUTPUT_DIR / "raw_results.csv",
        index=False
    )

    metrics = [
        "parameter_memory_mib",
        "input_memory_mib",
        "baseline_rss_mib",
        "peak_working_set_mib",
        "peak_increase_mib",
        "new_peak_mib",
        "post_forward_rss_mib",
    ]

    grouped = df.groupby(
        ["configuration", "model"],
        sort=False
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
    # Figure generation
    # ==============================

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "pdf.fonttype": 42,
    })

    plots = [
        (
            "peak_working_set_mib",
            "Peak process working set (MiB)",
            "peak_memory"
        ),
        (
            "peak_increase_mib",
            "Peak increase above baseline (MiB)",
            "memory_increase"
        ),
        (
            "parameter_memory_mib",
            "Parameter memory (MiB)",
            "parameter_memory"
        ),
    ]

    for metric, ylabel, filename in plots:

        fig, ax = plt.subplots(
            figsize=(6.5, 4)
        )

        x = np.arange(2)
        width = 0.32

        for i, name in enumerate(
            ["R2Former", "GAViT"]
        ):

            m = mean[
                mean["model"] == name
            ].set_index(
                "configuration"
            ).loc[["A", "B"]]

            s = std[
                std["model"] == name
            ].set_index(
                "configuration"
            ).loc[["A", "B"]]

            ax.bar(
                x + (i - 0.5) * width,
                m[metric],
                width,
                yerr=s[metric],
                capsize=4,
                label=name
            )

        ax.set_xticks(x)

        ax.set_xticklabels([
            "A: Historical settings",
            "B: Matched inputs"
        ])

        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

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

    report = (
        "EXPERIMENT 08: RUNTIME MEMORY\n"
        "Device: CPU\n"
        "Precision: FP32\n"
        "Batch size: 1\n"
        "Threads: 4\n"
        "Independent processes: 3 per configuration\n"
        "Input: Synthetic descriptors\n"
        "Weights: Random initialization\n"
        "Graph construction: Included\n"
        "Memory unit: MiB\n"
        "Metric: Windows process working set\n"
        "Peak includes process initialization.\n"
        "Peak increase is not exact tensor memory.\n"
        "\nMEAN RESULTS\n"
        + mean.to_string(index=False)
        + "\n\nSTANDARD DEVIATION\n"
        + std.to_string(index=False)
    )

    (OUTPUT_DIR / "summary.txt").write_text(
        report, encoding="utf-8"
    )

    print("\n" + report)
    print("\nExperiment 08 completed.")
    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":

    if len(sys.argv) > 1 and sys.argv[1] == "--worker":

        worker(
            int(sys.argv[2]),
            int(sys.argv[3])
        )

    else:

        main()
