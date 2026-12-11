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

### Experimental Environment

The original GAViT training and retrieval evaluation
experiments were conducted using the R2Former framework
in a CUDA-enabled GPU environment.

The recorded environment for the GAViT_basic_1
fine-tuning experiment is summarized below.

| Item | Configuration |
|---|---|
| Computing Device | CUDA-enabled GPUs |
| Number of GPUs | 3 |
| CPU Resources | 12 logical CPUs |
| Framework | PyTorch |
| Training Batch Size | 16 |
| Data Loader Workers | 4 |

The additional CPU-based runtime efficiency experiments
were conducted in a separate environment, as described
in the Additional Validation Experiments section.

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

The extended journal study includes additional experiments
on runtime efficiency and GeoConsistency validation.

### 1. Runtime Efficiency Validation

Directory: [Efficiency_Validation](GeoConsistency/Efficiency_Validation/)

This module compares the computational efficiency of
R2Former and GAViT_basic_1, including:

- Inference latency
- Runtime memory consumption
- Computational complexity (FLOPs)
- Component-level profiling
- Sensitivity to the number of re-ranking candidates

The experiments were conducted on a 10th-generation
Intel Core i7 CPU with approximately 8 GB of RAM,
using Windows 10, PyTorch 2.4.1, FP32 precision,
four CPU threads, and a batch size of one.

Two input configurations are evaluated:

| Configuration | R2Former | GAViT_basic_1 |
|---|---|---|
| A — Different workloads | 500 × 5 | 250 × 3 |
| B — Matched workloads | 250 × 3 | 250 × 3 |

Each configuration specifies the number of local patches
and correspondences per patch.

Synthetic descriptors and randomly initialized model
weights are used to isolate the computational characteristics
of the re-ranking modules. Global feature extraction and
initial retrieval are excluded.

### 2. GeoConsistency Validation

Directory: [GeoConsistency_Validation](GeoConsistency/GeoConsistency_Validation/)

This module investigates the robustness, sensitivity,
and limitations of the GeoConsistency metric through
six validation experiments.

| Experiment | Description |
|---|---|
| Exp. 01 | Comparison with RANSAC |
| Exp. 02 | Scale sensitivity |
| Exp. 03 | Patch index pairing and attention perturbation |
| Exp. 04 | Spatial distribution sensitivity |
| Exp. 05 | Implementation differences |
| Exp. 06 | Real-world validation |

Experiments 01–05 use controlled experimental configurations.
Experiment 06 uses historical patch correspondence records
from DeiT, Swin Transformer, DINOv2, and MAE.

### Reproducibility Notes

The additional experiments are provided separately from
the original R2Former-based training and evaluation pipeline.

Experiment 06 requires historical patch correspondence
records. Local input and output paths may need to be
adjusted according to the user's environment.

Detailed methodologies, experimental results, and discussions
are provided in the extended journal manuscript.

## Acknowledgements

This work builds upon R2Former:

[R2Former GitHub Repository](https://github.com/bytedance/R2Former)

## License

This repository is released under the Apache License 2.0. See [LICENSE.txt](LICENSE.txt) for details.
