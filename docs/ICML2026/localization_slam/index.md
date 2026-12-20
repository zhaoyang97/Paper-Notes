---
title: >-
  ICML2026 3D定位与SLAM论文汇总 · 2篇论文解读
description: >-
  2篇ICML2026的 3D 定位与 SLAM 方向论文解读，涵盖图像恢复等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICML2026"
  - "3D 定位与 SLAM"
  - "论文解读"
  - "论文笔记"
  - "图像恢复"
item_list:
  - u: "fs-i2pa_hierarchical_focus-sweep_registration_network_with_dynamically_allocated/"
    t: "FSI2P: A Hierarchical Focus–Sweep Registration Network with Dynamically Allocated Depth"
  - u: "geodesic_flow_matching_for_denoising_high-dimensional_structured_representations/"
    t: "Geodesic Flow Matching for Denoising High-Dimensional Structured Representations"
item_total: 2
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🧭 3D 定位与 SLAM

**🧪 ICML2026** · **2** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (4)](../../ICLR2027/localization_slam/index.md) · [🤖 AAAI2027 (3)](../../AAAI2027/localization_slam/index.md) · [🧠 NeurIPS2026 (1)](../../NeurIPS2026/localization_slam/index.md) · [🎞️ ECCV2026 (10)](../../ECCV2026/localization_slam/index.md) · [📷 CVPR2026 (100)](../../CVPR2026/localization_slam/index.md) · [🔬 ICLR2026 (12)](../../ICLR2026/localization_slam/index.md)

**[FSI2P: A Hierarchical Focus–Sweep Registration Network with Dynamically Allocated Depth](fs-i2pa_hierarchical_focus-sweep_registration_network_with_dynamically_allocated.md)**

:   本文把人类“先扫一眼再逐块细看”的观察过程抽象为 Focus-Sweep 两阶段范式，用 Mamba 替换 Transformer 做图像-点云交互，并用强化学习动态决定每个尺度上的交互层数，在 RGB-D Scenes V2 和 7-Scenes 上拿到 I2P 配准的 SOTA。

**[Geodesic Flow Matching for Denoising High-Dimensional Structured Representations](geodesic_flow_matching_for_denoising_high-dimensional_structured_representations.md)**

:   针对 Vector Symbolic Architecture 里 Spatial Semantic Pointer 这种"被嵌进单位超球面 Clifford 超环面"的高维结构化表示，作者指出标准 Flow Matching 的欧氏直线插值会从球面内部"穿心而过"导致幅值塌缩、相位毁掉，于是用 Log/Exp 映射把流约束在球面上做 **Geodesic Flow Matching (GFM)**，在脉冲神经 SLAM 上把路径误差降低 72%，并让 1500 神经元的路径积分器达到 2500 神经元 baseline 的精度。
