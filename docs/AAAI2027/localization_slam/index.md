---
title: >-
  AAAI2027 3D定位与SLAM论文汇总 · 3篇论文解读
description: >-
  3篇AAAI2027的 3D 定位与 SLAM 方向论文解读，涵盖点云、SLAM、对抗鲁棒等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "3D 定位与 SLAM"
  - "论文解读"
  - "论文笔记"
  - "点云"
  - "SLAM"
  - "对抗鲁棒"
item_list:
  - u: "prism_prompt-queried_rotation-equivariant_representations_for_outdoor_point_clou/"
    t: "PRISM: Prompt-Queried Rotation-Equivariant Representations for Outdoor Point Cloud Registration under Large Rotations"
  - u: "rgb_slam_with_deep_flow_priors_and_per-pixel_planar_gaussian_representations/"
    t: "RGB SLAM with Deep Flow Priors and Per-Pixel Planar Gaussian Representations"
  - u: "structrecon_robust_prior-guided_neural_mapping_under_trajectory-constrained_degr/"
    t: "StructRecon: Robust Prior-Guided Neural Mapping under Trajectory-Constrained Degraded Geometry"
item_total: 3
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🧭 3D 定位与 SLAM

**🤖 AAAI2027** · **3** 篇论文解读

**[PRISM: Prompt-Queried Rotation-Equivariant Representations for Outdoor Point Cloud Registration under Large Rotations](prism_prompt-queried_rotation-equivariant_representations_for_outdoor_point_clou.md)**

:   PRISM 用提示查询提取保留旋转信息的局部几何，从整场、局部块和点三个尺度提出位姿，再用亚体素对应细化配准，在 LaRotNuScenes 和 LaRotKITTI 上分别达到 94.05% 和 80.38% 的严格配准召回率。

**[RGB SLAM with Deep Flow Priors and Per-Pixel Planar Gaussian Representations](rgb_slam_with_deep_flow_priors_and_per-pixel_planar_gaussian_representations.md)**

:   本文从单目 RGB 序列用光流先验跟踪相机，并用逐像素平面高斯建图；所报五组基准的渲染 PSNR 均高于表中的 RGB 基线，但轨迹精度并非处处领先。

**[StructRecon: Robust Prior-Guided Neural Mapping under Trajectory-Constrained Degraded Geometry](structrecon_robust_prior-guided_neural_mapping_under_trajectory-constrained_degr.md)**

:   StructRecon 用结构先验初始化在线稠密建图，再逐射线决定该放松先验还是下调深度监督，在通道主导基准上把组合扰动下的轨迹误差从固定先验的 24.0 cm 降到 9.8 cm。
