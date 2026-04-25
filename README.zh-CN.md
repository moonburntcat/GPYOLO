# GPYOLO

**复杂养殖场景下的实时鱼病检测与云端/边端部署**

[English README](README.md)

> 论文状态：正在投稿 / 审稿于 *Computers and Electronics in Agriculture*。

GPYOLO 是一个面向复杂水产养殖场景的 YOLOv11 改进型鱼病检测框架，重点解决浑浊水体、光照不稳定、目标遮挡、背景干扰、病灶边界模糊以及边缘设备算力受限等实际问题。本仓库提供了模型结构定义、训练代码、评估脚本和可视化分析工具。

![GPYOLO 定性结果](assets/qualitative_results.jpg)

## 主要特点

- 基于 YOLOv11，面向多鱼种、多病害类别的鱼病检测任务。
- 引入 `C3k2-LSKA`，增强复杂水下场景中的病灶特征提取能力。
- 在颈部网络中使用 `DSConv`，降低冗余计算，便于轻量化部署。
- 使用 `Adaptive Threshold Focal Loss (ATFL)`，提升长尾类别和困难样本的学习效果。
- 使用 `Masked Generative Distillation (MGD)`，实现从 GPYOLO-l 到 GPYOLO-s 的知识蒸馏。
- 同时支持云端集中分析和边端低时延推理。

## 论文主结果

以下结果来自论文主实验：

| 指标 | GPYOLO | 相比 YOLOv11s 提升 |
| --- | ---: | ---: |
| Precision | 97.36% | +4.86% |
| Recall | 91.65% | +7.09% |
| mAP50 | 96.34% | +5.04% |
| 推理速度 | 64.3 FPS | Jetson Orin Nano Super |

ATFL 对长尾类别的提升如下：

| 分组 | 基线模型（不含 ATFL） | GPYOLO（含 ATFL） | 提升 |
| --- | ---: | ---: | ---: |
| Head（`>120`） | 95.79 | 95.67 | -0.12 |
| Mid（`40-120`） | 94.54 | 95.04 | +0.50 |
| Tail（`<40`） | 91.87 | 93.40 | +1.53 |
| Overall | 94.45 | 95.58 | +1.13 |

<p align="center">
  <img src="grouped_tail_performance.png" width="48%" alt="ATFL grouped performance">
  <img src="metrice_curve.png" width="48%" alt="Training metrics">
</p>

## 方法概述

GPYOLO 的核心改进包括：

1. `C3k2-LSKA`：扩大有效感受野，更好地捕获细粒度病灶纹理。
2. `DSConv`：降低 neck 部分的计算量和内存开销。
3. `ATFL`：缓解健康鱼与患病鱼样本极不平衡带来的训练偏置。
4. `MGD`：通过蒸馏提升轻量模型的精度-效率平衡。

这些设计是针对鱼病检测场景定制的，尤其适用于病灶小、病灶模糊、遮挡严重、对比度低的水下图像。

## 数据集概况

论文数据集包含：

- 2,055 张标注图像。
- 11 个鱼类物种。
- 22 个细粒度类别。
- 包含 EUS、细菌性、真菌性、寄生虫性和病毒性病害。

论文中涉及的鱼类包括 Miichthys miiuy、Yellowtail、Brown croaker、Salmon、Carp、Goldfish、Tilapia、Colisa lalia、Snapper、Selenotoca multifasciata 和 Crucian carp。

仓库中提供了数据配置文件，例如 [`data/NEU-DET.yaml`](data/NEU-DET.yaml)，但原始训练图像没有直接包含在仓库中。

## 仓库结构

```text
GPYOLO/
├── assets/                         # README 图片
├── data/                           # 数据集 YAML 配置
├── heatmap_test-pictures/          # 可视化示例图片
├── ultralytics/                    # 修改后的 Ultralytics 代码
├── train.py                        # 训练脚本
├── val.py                          # 验证脚本示例
├── get_FPS.py                      # 延迟 / FPS 测试
├── heatmap.py                      # Grad-CAM 可视化
├── MuHuTuiLi.py                    # 浑浊退化鲁棒性评估
├── grouped_atfl_results.csv        # ATFL 分组结果
├── grouped_tail_performance.png    # ATFL 图
└── metrice_curve.png               # 训练指标曲线
```

## 环境安装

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

如果你需要运行 `heatmap.py`，还需要安装 Grad-CAM 依赖：

```bash
pip install grad-cam
```

## 训练

训练前请先修改 [`data/NEU-DET.yaml`](data/NEU-DET.yaml) 中的 `path`，改成你自己的本地数据集路径。

仓库自带训练脚本：

```bash
python train.py
```

也可以使用等价的 CLI 命令：

```bash
yolo detect train \
  model=ultralytics/cfg/models/11/yolo11-C3k2_LSKA+DSConv1.yaml \
  data=data/NEU-DET.yaml \
  epochs=200 \
  imgsz=640 \
  batch=4 \
  device=0
```

## 验证与推理

验证：

```bash
yolo detect val \
  model=path/to/best.pt \
  data=data/NEU-DET.yaml \
  split=test \
  imgsz=640 \
  device=0
```

推理：

```bash
yolo detect predict \
  model=path/to/best.pt \
  source=path/to/images \
  imgsz=640 \
  device=0 \
  save=True
```

## 附加分析脚本

- `get_FPS.py`：测试模型延迟和 FPS。
- `heatmap.py`：生成 Grad-CAM 热力图。
- `MuHuTuiLi.py`：评估不同浑浊退化等级下的鲁棒性。
- `plot_result.py`：根据保存的 CSV 结果绘制对比图。

FPS 测试示例：

```bash
python get_FPS.py --weights path/to/best.pt --device 0 --batch 1
```
## 使用注意

- [`data/NEU-DET.yaml`](data/NEU-DET.yaml) 里目前仍保留了作者本地路径，训练前必须改成你自己的路径。
- 部分脚本里仍有硬编码的 checkpoint 名称或本地绝对路径，例如 `3up.pt`、`11s.pt` 等，运行前请先修改。
- 仓库目前未直接附带完整数据集和训练好的 GPYOLO 权重。

## 引用

如果这个仓库对你的研究有帮助，可以引用以下论文条目：

```bibtex
@article{wang2026gpyolo,
  title   = {GPYOLO for Real-Time Fish Disease Detection in Complex Aquaculture Scenes with Cloud and Edge Deployment},
  author  = {Wang, Duanrui and Ge, Fan and Zheng, Lianghao and Zhang, Chun and Qin, Qiwei and Wang, Shaowen and Shi, Yi and Wu, Chi},
  journal = {Computers and Electronics in Agriculture},
  year    = {2026},
  note    = {Under review}
}
```

## 致谢

本项目基于 [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) 代码库开发，也感谢参与数据采集与标注的水产领域专家。
