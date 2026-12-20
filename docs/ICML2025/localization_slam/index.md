---
title: >-
  ICML2025 3D定位与SLAM论文汇总 · 2篇论文解读
description: >-
  2篇ICML2025的 3D 定位与 SLAM 方向论文解读，涵盖对抗鲁棒、3D 高斯渲染、SLAM等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICML2025"
  - "3D 定位与 SLAM"
  - "论文解读"
  - "论文笔记"
  - "对抗鲁棒"
  - "3D 高斯渲染"
  - "SLAM"
item_list:
  - u: "symmetry-robust_3d_orientation_estimation/"
    t: "Symmetry-Robust 3D Orientation Estimation"
  - u: "vtgaussian-slam_rgbd_slam_for_large_scale_scenes_with_splatting_view-tied_3d_gau/"
    t: "VTGaussian-SLAM: RGBD SLAM for Large Scale Scenes with Splatting View-Tied 3D Gaussians"
item_total: 2
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🧭 3D 定位与 SLAM

**🧪 ICML2025** · **2** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (4)](../../ICLR2027/localization_slam/index.md) · [🤖 AAAI2027 (3)](../../AAAI2027/localization_slam/index.md) · [🧠 NeurIPS2026 (1)](../../NeurIPS2026/localization_slam/index.md) · [🎞️ ECCV2026 (10)](../../ECCV2026/localization_slam/index.md) · [📷 CVPR2026 (100)](../../CVPR2026/localization_slam/index.md) · [🔬 ICLR2026 (12)](../../ICLR2026/localization_slam/index.md)

**[Symmetry-Robust 3D Orientation Estimation](symmetry-robust_3d_orientation_estimation.md)**

:   提出一种对旋转对称性鲁棒的两阶段3D朝向估计流水线：第一阶段通过商回归（quotient regression）将朝向恢复到八面体对称群的等价类内，第二阶段通过分类器预测24个八面体翻转之一以完成精确复原，在ShapeNet上取得SOTA。

**[VTGaussian-SLAM: RGBD SLAM for Large Scale Scenes with Splatting View-Tied 3D Gaussians](vtgaussian-slam_rgbd_slam_for_large_scale_scenes_with_splatting_view-tied_3d_gau.md)**

:   提出视图绑定3D高斯（View-Tied 3D Gaussians），将高斯绑定到深度像素上并简化为球形，大幅节省存储开销，配合仅优化最近视图相关高斯的tracking/mapping策略，实现面向大规模场景的可扩展RGBD SLAM系统。
