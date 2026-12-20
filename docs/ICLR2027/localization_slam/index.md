---
title: >-
  ICLR2027 3D定位与SLAM论文汇总 · 4篇论文解读
description: >-
  4篇ICLR2027的 3D 定位与 SLAM 方向论文解读，涵盖目标跟踪、人体姿态等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "3D 定位与 SLAM"
  - "论文解读"
  - "论文笔记"
  - "目标跟踪"
  - "人体姿态"
item_list:
  - u: "hierarchy-gbp_accelerating_factor_graph_inference_via_abstraction_and_recovery/"
    t: "Hierarchy-GBP: Accelerating Factor Graph Inference via Abstraction and Recovery"
  - u: "trackeverything_long_horizon_dense_tracking_via_de-duplicating_3d_scene_represen/"
    t: "TrackEverything: Long Horizon Dense Tracking via De-Duplicating 3D Scene Representations"
  - u: "ultramatch_transport_path_routing_for_ultra-fast_and_memory-efficient_image_matc/"
    t: "UltraMatch: Transport Path Routing for Ultra-Fast and Memory-Efficient Image Matching"
  - u: "unipose9d_universal_category-agnostic_object_pose_estimation/"
    t: "UniPose9D: Universal Category-Agnostic Object Pose Estimation"
item_total: 4
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🧭 3D 定位与 SLAM

**🔬 ICLR2027** · **4** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (3)](../../AAAI2027/localization_slam/index.md) · [🧠 NeurIPS2026 (13)](../../NeurIPS2026/localization_slam/index.md) · [🎞️ ECCV2026 (77)](../../ECCV2026/localization_slam/index.md) · [📷 CVPR2026 (100)](../../CVPR2026/localization_slam/index.md) · [🔬 ICLR2026 (12)](../../ICLR2026/localization_slam/index.md) · [🧪 ICML2026 (2)](../../ICML2026/localization_slam/index.md)

**[Hierarchy-GBP: Accelerating Factor Graph Inference via Abstraction and Recovery](hierarchy-gbp_accelerating_factor_graph_inference_via_abstraction_and_recovery.md)**

:   提出两层迭代框架 Hierarchy-GBP（H-GBP），将局部低秩粗空间全局误差校正与细粒度同步高斯置信传播（GBP）交替结合，并建立精确矩阵算子与谱半径收敛理论，在大规模位姿图优化（最高 126.6× 加速）和全部光束法平差基准（相对 PowerBA 提速 2.0×–4.7× 且成本更低）上实现显著加速。

**[TrackEverything: Long Horizon Dense Tracking via De-Duplicating 3D Scene Representations](trackeverything_long_horizon_dense_tracking_via_de-duplicating_3d_scene_represen.md)**

:   TrackEverything 将视频表示为世界坐标系下持续演化的去重 3D 场景轨迹，通过滑窗边界体素去重、端点优先于轨迹的动静解耦以及 3D WAFT 特征采样，首次在单卡 40 GB 显存内实现了 1000+ 帧长视频的全帧全点 3D 稠密追踪，在 TAPVid-3D 短片段上领先所有开源全帧稠密方法超 20% APD-P，并在长视频上与稀疏 SOTA 持平。

**[UltraMatch: Transport Path Routing for Ultra-Fast and Memory-Efficient Image Matching](ultramatch_transport_path_routing_for_ultra-fast_and_memory-efficient_image_matc.md)**

:   UltraMatch 通过在粗尺度特征块上执行传输路径路由（Transport Path Routing）与稀疏全局 Dual-Softmax，绕过了传统半稠密匹配器中二次复杂度的全对全 token 相似度矩阵构建，在保持与 SOTA 半稠密方法相当的几何精度的同时，将 MegaDepth-1500 推理延迟降至 32.26 ms、峰值显存压至 0.44 GiB，并在单张 RTX 3090 上扩展至 6K 分辨率推理。

**[UniPose9D: Universal Category-Agnostic Object Pose Estimation](unipose9d_universal_category-agnostic_object_pose_estimation.md)**

:   UniPose9D 提出了一个无需类别标签、CAD 模型、均值形状先验或参考视角的通用类别无关 9D 物体位姿估计模型，通过点对 NOCS 与尺度的联合高斯混合流匹配以及尺度解耦的自适应 N-hop Kabsch-Umeyama 求解器，在 8 个数据集上实现了有竞争力的域内精度与显著领先的跨类别、跨领域泛化能力。
