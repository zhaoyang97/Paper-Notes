---
title: >-
  NeurIPS2025 3D定位与SLAM论文汇总 · 6篇论文解读
description: >-
  6篇NeurIPS2025的 3D 定位与 SLAM 方向论文解读，涵盖人体姿态、点云、动态场景、目标跟踪等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2025"
  - "3D 定位与 SLAM"
  - "论文解读"
  - "论文笔记"
  - "人体姿态"
  - "点云"
  - "动态场景"
  - "目标跟踪"
item_list:
  - u: "rectified_point_flow_generic_point_cloud_pose_estimation/"
    t: "Rectified Point Flow: Generic Point Cloud Pose Estimation"
  - u: "rgb-only_supervised_camera_parameter_optimization_in_dynamic_scenes/"
    t: "RGB-Only Supervised Camera Parameter Optimization in Dynamic Scenes"
  - u: "e-moflow_learning_egomotion_and_optical_flow_from_event_data_via_implicit_regula/"
    t: "E-MoFlow: Learning Egomotion and Optical Flow from Event Data via Implicit Regularization"
  - u: "locality-sensitive_hashing-based_efficient_point_transformer_for_charged_particl/"
    t: "Locality-Sensitive Hashing-Based Efficient Point Transformer for Charged Particle Reconstruction"
  - u: "singref6d_monocular_novel_object_pose_estimation_with_a_single_rgb_reference/"
    t: "SingRef6D: Monocular Novel Object Pose Estimation with a Single RGB Reference"
  - u: "tapip3d_tracking_any_point_in_persistent_3d_geometry/"
    t: "TAPIP3D: Tracking Any Point in Persistent 3D Geometry"
item_total: 6
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🧭 3D 定位与 SLAM

**🧠 NeurIPS2025** · **6** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (4)](../../ICLR2027/localization_slam/index.md) · [🤖 AAAI2027 (3)](../../AAAI2027/localization_slam/index.md) · [🧠 NeurIPS2026 (1)](../../NeurIPS2026/localization_slam/index.md) · [🎞️ ECCV2026 (10)](../../ECCV2026/localization_slam/index.md) · [📷 CVPR2026 (100)](../../CVPR2026/localization_slam/index.md) · [🔬 ICLR2026 (12)](../../ICLR2026/localization_slam/index.md)

🔥 **高频主题：** 人体姿态 ×2

**[Rectified Point Flow: Generic Point Cloud Pose Estimation](rectified_point_flow_generic_point_cloud_pose_estimation.md)**

:   提出 Rectified Point Flow，一种统一的生成式框架，将成对点云配准和多部件形状组装统一为条件生成问题，通过学习连续点级速度场来估计部件位姿。

**[RGB-Only Supervised Camera Parameter Optimization in Dynamic Scenes](rgb-only_supervised_camera_parameter_optimization_in_dynamic_scenes.md)**

:   ROS-Cam 提出仅用单个RGB视频作为监督的动态场景相机参数（焦距+位姿）优化方法，通过Patch-wise跟踪过滤器建立稀疏鲁棒对应关系、Cauchy分布异常值感知联合优化自适应降权运动物体、以及基于Softplus/凸极小分析的两阶段优化策略，在5个数据集上以最少监督实现最优精度和最快速度。

**[E-MoFlow: Learning Egomotion and Optical Flow from Event Data via Implicit Regularization](e-moflow_learning_egomotion_and_optical_flow_from_event_data_via_implicit_regula.md)**

:   提出 E-MoFlow，通过将光流建模为隐式神经表示、自运动建模为连续样条，并利用微分几何约束联合优化两者，在无监督范式下实现事件数据的 6-DoF 自运动和稠密光流联合估计。

**[Locality-Sensitive Hashing-Based Efficient Point Transformer for Charged Particle Reconstruction](locality-sensitive_hashing-based_efficient_point_transformer_for_charged_particl.md)**

:   通过将 LSH 与 Point Transformer 结合，提出 HEPTv2 实现粒子轨迹重建的端到端学习，消除了 DBScan 聚类后处理瓶颈，在保持竞争性追踪效率的同时实现 28.9 倍加速。

**[SingRef6D: Monocular Novel Object Pose Estimation with a Single RGB Reference](singref6d_monocular_novel_object_pose_estimation_with_a_single_rgb_reference.md)**

:   提出SingRef6D，一个仅需单张RGB参考图像的轻量级6D位姿估计流水线，通过token-scaler微调Depth-Anything v2实现鲁棒深度预测，并引入深度感知匹配增强LoFTR的空间推理能力，在透明/反光物体场景中大幅超越现有方法。

**[TAPIP3D: Tracking Any Point in Persistent 3D Geometry](tapip3d_tracking_any_point_in_persistent_3d_geometry.md)**

:   提出TAPIP3D，将视频表示为相机稳定化的时空3D特征点云，通过3D邻域到邻域（N2N）注意力机制在持久3D几何空间中迭代精化多帧点轨迹，显著超越现有3D点跟踪方法。
