# GAViT-VPR

**Graph Attention-based Lightweight Re-ranking for Visual Place Recognition**

Official research implementation of **GAViT**, a lightweight graph attention-based re-ranking approach for Visual Place Recognition (VPR).

This repository accompanies the following research papers:

## Publications

### Conference Paper — MLMI 2026

*Improving Efficiency and Geometric Consistency in Transformer-based Visual Place Recognition*

Yuchen Guo, Masato Taki

2026 International Conference on Machine Learning and Machine Intelligence (MLMI 2026).

**Paper:** [ACM Digital Library](https://dl.acm.org/doi/10.1145/3841358.3841385)

**DOI:** 10.1145/3841358.3841385

### Extended Journal Paper — Under Review

*Lightweight Re-ranking and Geometric Consistency Analysis in Transformer-based Visual Place Recognition*

Yuchen Guo, Masato Taki

An extended version of the MLMI 2026 paper has been submitted to *IEEE Transactions on Artificial Intelligence (TAI)* and is currently under review.

The extended study includes additional runtime efficiency evaluations and systematic validation experiments for the GeoConsistency metric. The corresponding experimental implementations are available in this repository.

## Repository Contents

This repository contains the following research components:

- **GAViT:** Graph Attention Network (GAT)-based lightweight re-ranking for Visual Place Recognition, aiming to reduce computational complexity while maintaining retrieval performance.
- **GeoConsistency:** Evaluation of geometric consistency in Vision Transformer backbones, including DeiT, Swin Transformer, DINOv2, and MAE.
- **Efficiency_Validation:** Additional runtime efficiency experiments, including inference latency, runtime memory consumption, computational complexity, component-level profiling, and sensitivity to the number of re-ranking candidates.
- **GeoConsistency_Validation:** Additional validation experiments investigating the reliability, sensitivity, and limitations of the GeoConsistency metric through controlled experiments and real-world patch correspondence analysis.

## Pretrained Model Weights

Pretrained model weights for GAViT, including different configurations and ablation study variants, are hosted on Hugging Face.

**[Download GAViT Model Weights (Hugging Face)](https://huggingface.co/Gehrthistan33/GAViT-VPR/tree/main)**

The model repository contains `.pth` checkpoints for reproducibility and further research.

## Installation and Usage

GAViT is built upon the original [R2Former](https://github.com/bytedance/R2Former) framework. The overall environment setup, data preparation, training, and evaluation procedures follow the original R2Former implementation.

Please refer to the original R2Former repository for detailed instructions.

### 1. Download the Source Code

Clone the GAViT repository:

```bash
git clone https://github.com/GehrtHistan/GAViT-VPR.git
```

### 2. Select a GAViT Configuration

GAViT provides four configurations: `GAViT_basic_0`, `GAViT_basic_1`, `GAViT_basic_2`, and `GAViT_basic_3`.

To use a specific configuration, replace the original `R2Former/model/R2Former.py` file with the corresponding GAViT implementation.

| GAViT Configuration | Replacement File |
|---|---|
| GAViT_basic_0 | `R2Former_basic_0.py` |
| GAViT_basic_1 | `R2Former_basic_1.py` |
| GAViT_basic_2 | `R2Former_basic_2.py` |
| GAViT_basic_3 | `R2Former_basic_3.py` |

For example, to use `GAViT_basic_1`:

1. Locate `R2Former/model/R2Former.py` in the R2Former framework.
2. Back up the original `R2Former.py` file.
3. Copy `R2Former_basic_1.py` into the same directory.
4. Rename the copied file to `R2Former.py`, replacing the original implementation.

The resulting directory structure should be:

```text
R2Former/
└── model/
    └── R2Former.py  # Replaced with GAViT_basic_1
```

Repeat this procedure with the corresponding implementation file when switching between GAViT configurations.

### 3. Download Pretrained Model Weights

The pretrained model weights, including different GAViT configurations and ablation study variants, are available on Hugging Face:

**[GAViT-VPR Model Weights](https://huggingface.co/Gehrthistan33/GAViT-VPR/tree/main)**

Download the checkpoint (`.pth`) corresponding to the selected GAViT configuration.

**Important:** Ensure that the selected model implementation and checkpoint correspond to the same configuration. For ablation study models, use the matching architecture and checkpoint.

### 4. Training and Evaluation

After replacing the model implementation and selecting the corresponding checkpoint, follow the training and evaluation procedures described in the original R2Former repository.

The overall workflow remains consistent with R2Former, while the re-ranking architecture is modified according to the selected GAViT configuration.

Please refer to the original implementation for dataset preparation, configuration settings, and execution commands.

## Additional Validation Experiments

To support the extended journal study, additional experiments were conducted to evaluate the runtime efficiency of GAViT and further investigate the properties and limitations of the GeoConsistency metric.

These experiments are organized into two separate directories:

```text
GeoConsistency/
├── Efficiency_Validation/
│   ├── models/
│   ├── benchmark_candidates.py
│   ├── benchmark_latency.py
│   ├── benchmark_memory.py
│   ├── calculate_flops.py
│   ├── generate_efficiency_paper_results.py
│   ├── prepare_models.py
│   ├── profile_components.py
│   └── sanity_check.py
│
└── GeoConsistency_Validation/
    ├── exp01_ransac_comparison.py
    ├── exp02_scale_sensitivity.py
    ├── exp03_index_pairing.py
    ├── exp04_spatial_distribution.py
    ├── exp05_implementation_comparison.py
    ├── exp06_real_world_validation.py
    ├── generate_paper_results.py
    └── geoconsistency.py
```

### 1. Runtime Efficiency Validation

Directory: `GeoConsistency/Efficiency_Validation/`

The runtime efficiency experiments complement the theoretical computational complexity analysis by comparing the practical computational characteristics of R2Former and GAViT_basic_1.

#### Experimental Environment

| Item | Configuration |
|---|---|
| Processor | Intel Core i7 (10th Generation) |
| System Memory | Approximately 8 GB |
| Operating System | Windows 10 |
| Framework | PyTorch 2.4.1 |
| Numerical Precision | FP32 |
| CPU Threads | 4 |
| Batch Size | 1 |
| GAViT Configuration | GAViT_basic_1 |

Synthetic input descriptors and randomly initialized model weights are used to isolate the computational characteristics of the re-ranking modules.

Global feature extraction and initial retrieval are excluded, while local correspondence processing, graph construction, and re-ranking score computation are included where applicable.

#### Input Configurations

Two configurations are evaluated:

| Configuration | R2Former | GAViT_basic_1 |
|---|---|---|
| A — Different workloads | 500 patches × 5 correspondences | 250 patches × 3 correspondences |
| B — Matched workloads | 250 patches × 3 correspondences | 250 patches × 3 correspondences |

Configuration A evaluates runtime efficiency under different input workloads, while Configuration B enables an architecture-level comparison under matched input workloads.

#### Experimental Scripts

| Script | Description |
|---|---|
| `prepare_models.py` | Prepares the models used in the efficiency experiments. |
| `sanity_check.py` | Performs basic model and execution checks. |
| `benchmark_latency.py` | Measures inference latency. |
| `benchmark_memory.py` | Evaluates runtime memory consumption. |
| `calculate_flops.py` | Estimates theoretical computational complexity. |
| `profile_components.py` | Profiles component-level computational overhead. |
| `benchmark_candidates.py` | Evaluates sensitivity to the number of re-ranking candidates. |
| `generate_efficiency_paper_results.py` | Processes experimental results for presentation in the paper. |

#### Notes

These experiments focus on the computational characteristics of the re-ranking modules rather than end-to-end VPR performance.

The reported runtime measurements are CPU-based and may vary depending on hardware, software environments, and implementation details. They should not be interpreted as direct measurements of GPU inference performance.

### 2. GeoConsistency Validation

Directory: `GeoConsistency/GeoConsistency_Validation/`

The GeoConsistency validation experiments investigate the behavior, robustness, and limitations of the proposed geometric consistency metric under controlled conditions and real-world patch correspondence data.

#### Experimental Scripts

| Experiment | Script | Description |
|---|---|---|
| Exp. 01 | `exp01_ransac_comparison.py` | Compares GeoConsistency with RANSAC under varying outlier ratios. |
| Exp. 02 | `exp02_scale_sensitivity.py` | Investigates sensitivity to geometric scale transformations. |
| Exp. 03 | `exp03_index_pairing.py` | Examines the effects of patch index pairing and attention perturbations. |
| Exp. 04 | `exp04_spatial_distribution.py` | Evaluates the influence of different spatial distributions of selected patches. |
| Exp. 05 | `exp05_implementation_comparison.py` | Compares different implementations of the GeoConsistency metric. |
| Exp. 06 | `exp06_real_world_validation.py` | Validates GeoConsistency using historical real-world patch correspondence records. |

Additional supporting scripts:

| Script | Description |
|---|---|
| `geoconsistency.py` | Core implementation of the GeoConsistency metric used in the validation experiments. |
| `generate_paper_results.py` | Processes experimental results for presentation in the paper. |

#### Controlled Experiments

Experiments 01–05 use controlled patch correspondence configurations to investigate individual factors affecting GeoConsistency.

The evaluated factors include:

- Outlier ratios ranging from 0% to 100%.
- Geometric scale factors ranging from 0.5 to 2.0.
- Patch index pairing and attention perturbations.
- Uniform, random, and clustered spatial distributions.
- Differences between geometric consistency implementations.

These experiments are designed to characterize the behavior of GeoConsistency rather than establish it as a replacement for conventional geometric verification methods.

#### Real-world Validation

Experiment 06 uses historical patch correspondence records obtained from four Vision Transformer backbones:

- DeiT
- Swin Transformer
- DINOv2
- MAE

After duplicate removal and data alignment, the validation dataset contains:

| Item | Quantity |
|---|---:|
| Original parsed records | 329 |
| Unique model-pair records | 290 |
| Distinct image pairs | 73 |
| Image pairs shared across all four backbones | 72 |
| Common model-pair records | 288 |
| Saved correspondences per record | 15 |

GeoConsistency and RANSAC are evaluated using the same 15 saved patch correspondences to ensure a matched comparison. The recomputed GeoConsistency scores are also compared with historical full-K GeoConsistency scores.

#### Notes on Reproducibility

Experiments 01–05 are based on controlled experimental configurations.

Experiment 06 requires the historical patch correspondence records generated during the original backbone evaluation experiments.

Local input and output paths may need to be adjusted according to the user's environment.

The detailed experimental methodology, quantitative results, and discussion are provided in the extended journal manuscript.

## Acknowledgements

This work builds upon R2Former:

[R2Former GitHub Repository](https://github.com/bytedance/R2Former)

## License

This repository is released under the Apache License 2.0. See [LICENSE.txt](LICENSE.txt) for details.
