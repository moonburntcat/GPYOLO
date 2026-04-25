<div align="center">
  <h1>GPYOLO</h1>
  <p><strong>Real-Time Fish Disease Detection in Complex Aquaculture Scenes with Cloud and Edge Deployment</strong></p>
  <p>
    <a href="README.zh-CN.md">Chinese README</a> |
    <a href="https://github.com/moonburntcat/GPYOLO">GitHub</a>
  </p>
  <p>
    <img src="https://img.shields.io/github/license/moonburntcat/GPYOLO" alt="License">
    <img src="https://img.shields.io/badge/Python-3.8%2B-blue" alt="Python">
    <img src="https://img.shields.io/badge/Framework-Ultralytics%20YOLO11-orange" alt="Framework">
  </p>
</div>

> Paper status: under review at *Computers and Electronics in Agriculture*.

GPYOLO is a YOLOv11-based detector for real-time fish disease recognition in complex aquaculture scenes. It is designed for practical deployment under turbidity, unstable illumination, occlusion, background clutter, blurred lesion boundaries, and resource-constrained edge hardware. This repository contains the modified model definitions, training code, evaluation scripts, and analysis utilities used in our study.

![GPYOLO qualitative results](assets/qualitative_results.jpg)

## Highlights

- Built on YOLOv11 for multi-species and multi-disease fish health monitoring.
- Introduces `C3k2-LSKA` to strengthen lesion-aware feature extraction in degraded underwater scenes.
- Replaces standard neck convolutions with `DSConv` for lightweight deployment.
- Uses `Adaptive Threshold Focal Loss (ATFL)` to improve learning on hard and under-represented disease categories.
- Applies `Masked Generative Distillation (MGD)` to transfer knowledge from GPYOLO-l to GPYOLO-s.
- Supports both centralized cloud-side analysis and low-latency edge-side inspection.

## Main Results

The following headline numbers are reported in the manuscript on our fish disease benchmark:

| Metric | GPYOLO | Gain vs. YOLOv11s |
| --- | ---: | ---: |
| Precision | 97.36% | +4.86% |
| Recall | 91.65% | +7.09% |
| mAP50 | 96.34% | +5.04% |
| Edge speed | 64.3 FPS | Jetson Orin Nano Super |

ATFL especially improves under-represented classes:

| Group | Baseline (w/o ATFL) | GPYOLO (with ATFL) | Gain |
| --- | ---: | ---: | ---: |
| Head (`>120`) | 95.79 | 95.67 | -0.12 |
| Mid (`40-120`) | 94.54 | 95.04 | +0.50 |
| Tail (`<40`) | 91.87 | 93.40 | +1.53 |
| Overall | 94.45 | 95.58 | +1.13 |

<p align="center">
  <img src="grouped_tail_performance.png" width="48%" alt="Grouped ATFL performance">
  <img src="metrice_curve.png" width="48%" alt="Training metrics">
</p>

## Method Overview

GPYOLO combines four core improvements:

1. `C3k2-LSKA`: enlarges the effective receptive field and enhances subtle lesion texture modeling.
2. `DSConv`: reduces computation and memory overhead in the neck while preserving accuracy.
3. `ATFL`: reweights hard diseased samples and suppresses easy healthy samples under long-tailed imbalance.
4. `MGD`: distills knowledge from a larger teacher into a lightweight student model.

These components are tailored for fish disease detection where lesions can be small, partially occluded, weakly contrasted, or visually confused with the surrounding underwater background.

## Dataset Overview

Our dataset contains:

- 2,055 annotated images.
- 11 fish species.
- 22 fine-grained categories.
- Disease phenotypes including EUS, bacterial, fungal, parasitic, and viral diseases.

Species covered in the manuscript include Miichthys miiuy, Yellowtail, Brown croaker, Salmon, Carp, Goldfish, Tilapia, Colisa lalia, Snapper, Selenotoca multifasciata, and Crucian carp.

The manuscript dataset was assembled from previous in-house datasets and public fish disease image resources. This repository provides dataset configuration files such as [`data/NEU-DET.yaml`](data/NEU-DET.yaml), but the raw training images are not bundled in the repository.

## Repository Structure

```text
GPYOLO/
├── assets/                         # README figures
├── data/                           # dataset YAML files
├── heatmap_test-pictures/          # example images for visualization
├── ultralytics/                    # modified Ultralytics codebase
├── train.py                        # training entry script
├── val.py                          # validation example script
├── get_FPS.py                      # latency / FPS benchmark
├── heatmap.py                      # Grad-CAM style visualization
├── MuHuTuiLi.py                    # robustness evaluation script
├── grouped_atfl_results.csv        # grouped ATFL results
├── grouped_tail_performance.png    # ATFL summary plot
└── metrice_curve.png               # training metrics curve
```

## Installation

```bash
git clone https://github.com/moonburntcat/GPYOLO.git
cd GPYOLO

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
# source .venv/bin/activate

pip install -e .
```

If you want to run `heatmap.py`, install the Grad-CAM dependency as well:

```bash
pip install grad-cam
```

## Training

Before training, update the `path` field in [`data/NEU-DET.yaml`](data/NEU-DET.yaml) so it points to your local dataset root.

The repository includes a ready-to-run training script:

```bash
python train.py
```

Equivalent CLI usage:

```bash
yolo detect train \
  model=ultralytics/cfg/models/11/yolo11-C3k2_LSKA+DSConv1.yaml \
  data=data/NEU-DET.yaml \
  epochs=200 \
  imgsz=640 \
  batch=4 \
  device=0
```

## Validation and Inference

Validation:

```bash
yolo detect val \
  model=path/to/best.pt \
  data=data/NEU-DET.yaml \
  split=test \
  imgsz=640 \
  device=0
```

Inference:

```bash
yolo detect predict \
  model=path/to/best.pt \
  source=path/to/images \
  imgsz=640 \
  device=0 \
  save=True
```

## Extra Analysis Tools

- `get_FPS.py`: benchmarks latency and FPS for a given checkpoint.
- `heatmap.py`: generates class activation maps for qualitative analysis.
- `MuHuTuiLi.py`: evaluates performance under multiple simulated turbidity levels.
- `plot_result.py`: reproduces comparison plots from saved CSV results.

Example FPS benchmark:

```bash
python get_FPS.py --weights path/to/best.pt --device 0 --batch 1
```
## Important Notes

- [`data/NEU-DET.yaml`](data/NEU-DET.yaml) currently contains an author-local dataset path. Replace it with your own path before training or validation.
- Some utility scripts still contain hardcoded checkpoint names or local paths such as `3up.pt`, `11s.pt`, or absolute directories. Please edit them to match your environment.
- Raw dataset files and trained GPYOLO checkpoints are not included in the repository.

## Citation

If you find this repository useful, please cite the manuscript:

```bibtex
@article{wang2026gpyolo,
  title   = {GPYOLO for Real-Time Fish Disease Detection in Complex Aquaculture Scenes with Cloud and Edge Deployment},
  author  = {Wang, Duanrui and Ge, Fan and Zheng, Lianghao and Zhang, Chun and Qin, Qiwei and Wang, Shaowen and Shi, Yi and Wu, Chi},
  journal = {Computers and Electronics in Agriculture},
  year    = {2026},
  note    = {Under review}
}
```

## Acknowledgements

This project is built on top of the [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) codebase. We thank the open-source community and the aquaculture experts who contributed to data collection and annotation.
