---
title: >-
  ECCV2024 3D定位与SLAM论文汇总 · 18篇论文解读
description: >-
  18篇ECCV2024的 3D 定位与 SLAM 方向论文解读，涵盖 SLAM、3D 高斯渲染、点云、对齐/RLHF、目标跟踪、人体姿态等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想。
tags:
  - "ECCV2024"
  - "3D 定位与 SLAM"
  - "论文解读"
  - "论文笔记"
  - "SLAM"
  - "3D 高斯渲染"
  - "点云"
  - "对齐/RLHF"
  - "目标跟踪"
  - "人体姿态"
item_list:
  - u: "a_direct_approach_to_viewing_graph_solvability/"
    t: "A Direct Approach to Viewing Graph Solvability"
  - u: "equi-gspr_equivariant_se3_graph_network_model_for_sparse_point_cloud_registratio/"
    t: "Equi-GSPR: Equivariant SE(3) Graph Network Model for Sparse Point Cloud Registration"
  - u: "3d_congealing_3d-aware_image_alignment_in_the_wild/"
    t: "3D Congealing: 3D-Aware Image Alignment in the Wild"
  - u: "3d_single-object_tracking_in_point_clouds_with_high_temporal_variation/"
    t: "3D Single-Object Tracking in Point Clouds with High Temporal Variation"
  - u: "6dgs_6d_pose_estimation_from_a_single_image_and_a_3d_gaussia/"
    t: "6DGS: 6D Pose Estimation from a Single Image and a 3D Gaussian Splatting Model"
  - u: "cg-slam_efficient_dense_rgb-d_slam_in_a_consistent_uncertainty-aware_3d_gaussian/"
    t: "CG-SLAM: Efficient Dense RGB-D SLAM in a Consistent Uncertainty-Aware 3D Gaussian Field"
  - u: "deep_patch_visual_slam/"
    t: "Deep Patch Visual SLAM"
  - u: "event-based_mosaicing_bundle_adjustment/"
    t: "Event-based Mosaicing Bundle Adjustment"
  - u: "fastcad_real-time_cad_retrieval_and_alignment_from_scans_and_videos/"
    t: "FastCAD: Real-Time CAD Retrieval and Alignment from Scans and Videos"
  - u: "gaussreg_fast_3d_registration_with_gaussian_splatting/"
    t: "GaussReg: Fast 3D Registration with Gaussian Splatting"
  - u: "hyperion_-_a_fast_versatile_symbolic_gaussian_belief_propagation_framework_for_c/"
    t: "Hyperion: A Fast, Versatile Symbolic Gaussian Belief Propagation Framework for Continuous-Time SLAM"
  - u: "i2-slam_inverting_imaging_process_for_robust_photorealistic_dense_slam/"
    t: "I²-SLAM: Inverting Imaging Process for Robust Photorealistic Dense SLAM"
  - u: "omni6d_large-vocabulary_3d_object_dataset_for_category-level_6d_object_pose_esti/"
    t: "Omni6D: Large-Vocabulary 3D Object Dataset for Category-Level 6D Object Pose Estimation"
  - u: "power_variable_projection_for_initialization-free_large-scale_bundle_adjustment/"
    t: "Power Variable Projection for Initialization-Free Large-Scale Bundle Adjustment"
  - u: "scenegraphloc_cross-modal_coarse_visual_localization_on_3d_scene_graphs/"
    t: "SceneGraphLoc: Cross-Modal Coarse Visual Localization on 3D Scene Graphs"
  - u: "sgs-slam_semantic_gaussian_splatting_for_neural_dense_slam/"
    t: "SGS-SLAM: Semantic Gaussian Splatting for Neural Dense SLAM"
  - u: "the_nerfect_match_exploring_nerf_features_for_visual_localization/"
    t: "The NeRFect Match: Exploring NeRF Features for Visual Localization"
  - u: "track_everything_everywhere_fast_and_robustly/"
    t: "Track Everything Everywhere Fast and Robustly"
item_total: 18
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🧭 3D 定位与 SLAM

**🎞️ ECCV2024** · **18** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (4)](../../ICLR2027/localization_slam/index.md) · [🤖 AAAI2027 (3)](../../AAAI2027/localization_slam/index.md) · [🧠 NeurIPS2026 (1)](../../NeurIPS2026/localization_slam/index.md) · [🎞️ ECCV2026 (10)](../../ECCV2026/localization_slam/index.md) · [📷 CVPR2026 (100)](../../CVPR2026/localization_slam/index.md) · [🔬 ICLR2026 (12)](../../ICLR2026/localization_slam/index.md)

🔥 **高频主题：** SLAM ×5 · 3D 高斯渲染 ×3 · 点云 ×2 · 对齐/RLHF ×2 · 目标跟踪 ×2

**[A Direct Approach to Viewing Graph Solvability](a_direct_approach_to_viewing_graph_solvability.md)**

:   本文对视图图（Viewing Graph）可解性问题提出了一种比以往更直接的新形式化方法，引入了新概念用于理解实际 SfM 图的可解性，并给出了更高效的不可解情况检测与分解算法。

**[Equi-GSPR: Equivariant SE(3) Graph Network Model for Sparse Point Cloud Registration](equi-gspr_equivariant_se3_graph_network_model_for_sparse_point_cloud_registratio.md)**

:   提出基于SE(3)等变图神经网络的稀疏点云配准方法Equi-GSPR，通过等变消息传播、低秩特征变换（LRFT）和隐式特征空间相似度匹配，在室内外数据集上以低模型复杂度实现SOTA配准性能。

**[3D Congealing: 3D-Aware Image Alignment in the Wild](3d_congealing_3d-aware_image_alignment_in_the_wild.md)**

:   3D Congealing将一组语义相似的无标注互联网图像对齐到共享的3D canonical空间，通过结合预训练扩散模型的SDS指导获得3D形状 + DINO语义特征匹配估计位姿和坐标映射，无需模板、位姿标注或相机参数。

**[3D Single-Object Tracking in Point Clouds with High Temporal Variation](3d_single-object_tracking_in_point_clouds_with_high_temporal_variation.md)**

:   HVTrack首次探索高时间变化场景下的3D单目标跟踪，通过相对位姿感知记忆模块(RPM)、基础-扩展特征交叉注意力(BEA)和上下文点引导自注意力(CPA)三个模块，分别解决点云形状剧变、相似物体干扰和背景噪声问题，在KITTI-HV 5帧间隔下比SOTA提升11.3%/15.7% Success/Precision。

**[6DGS: 6D Pose Estimation from a Single Image and a 3D Gaussian Splatting Model](6dgs_6d_pose_estimation_from_a_single_image_and_a_3d_gaussia.md)**

:   提出6DGS，通过反转3DGS渲染流程——从椭球体表面均匀发射光线（Ellicell），利用注意力机制将光线与目标图像像素绑定，再用加权最小二乘闭式求解相机位姿，无需迭代和初始位姿，在真实场景上旋转精度提升12%、平移精度提升22%，达到15fps近实时性能。

**[CG-SLAM: Efficient Dense RGB-D SLAM in a Consistent Uncertainty-Aware 3D Gaussian Field](cg-slam_efficient_dense_rgb-d_slam_in_a_consistent_uncertainty-aware_3d_gaussian.md)**

:   提出CG-SLAM,基于一致性和几何稳定性优化的不确定性感知3D高斯场,实现高效稠密RGB-D SLAM,在定位精度和建图质量上均达到SOTA,跟踪速度最高15Hz。

**[Deep Patch Visual SLAM](deep_patch_visual_slam.md)**

:   基于 DPVO 视觉里程计系统，通过高效的邻近回环检测和经典回环检测机制，将其扩展为完整的 SLAM 系统 DPV-SLAM，在单 GPU 上实现实时、高精度、低显存的单目视觉 SLAM。

**[Event-based Mosaicing Bundle Adjustment](event-based_mosaicing_bundle_adjustment.md)**

:   提出 EMBA，首个针对纯旋转事件相机的光度 Bundle Adjustment 方法，利用线性化事件生成模型将问题形式化为正则化非线性最小二乘优化，并利用法方程矩阵的块对角稀疏结构设计高效求解器，同时优化相机旋转轨迹和全景梯度图。

**[FastCAD: Real-Time CAD Retrieval and Alignment from Scans and Videos](fastcad_real-time_cad_retrieval_and_alignment_from_scans_and_videos.md)**

:   提出FastCAD，通过对比学习嵌入空间蒸馏和直接参数预测，实现50ms内完成场景中所有物体的CAD模型检索与对齐，比现有方法快50倍且精度更优。

**[GaussReg: Fast 3D Registration with Gaussian Splatting](gaussreg_fast_3d_registration_with_gaussian_splatting.md)**

:   首次探索3D Gaussian Splatting场景之间的配准问题，提出粗到精的GaussReg框架——粗阶段利用点云配准方法估计初始变换，精阶段通过渲染图像提取体积特征进行精细对齐，速度比HLoc快44倍且精度可比。

**[Hyperion: A Fast, Versatile Symbolic Gaussian Belief Propagation Framework for Continuous-Time SLAM](hyperion_-_a_fast_versatile_symbolic_gaussian_belief_propagation_framework_for_c.md)**

:   本文提出Hyperion，一个基于SymForce符号计算框架自动生成超高效B/Z样条实现的连续时间高斯置信传播（GBP）SLAM框架，在运动跟踪和定位场景中达到与传统NLLS求解器（Ceres）相当的精度，同时天然支持分布式多智能体推理。

**[I²-SLAM: Inverting Imaging Process for Robust Photorealistic Dense SLAM](i2-slam_inverting_imaging_process_for_robust_photorealistic_dense_slam.md)**

:   提出I²-SLAM，将物理成像过程（运动模糊建模+色调映射）集成到视觉SLAM系统中，通过HDR辐射场地图、多虚拟相机运动模糊模拟和可微分色调映射的联合优化，从手持随意拍摄的退化视频中重建出清晰的HDR 3D地图和更精确的相机轨迹。

**[Omni6D: Large-Vocabulary 3D Object Dataset for Category-Level 6D Object Pose Estimation](omni6d_large-vocabulary_3d_object_dataset_for_category-level_6d_object_pose_esti.md)**

:   构建了 **Omni6D**——首个大规模类别级 6DoF 姿态估计 RGBD 数据集，覆盖 **166 个类别、4688 个实例、80 万张图像**，远超现有 NOCS 等数据集（仅 6 类），并提出对称感知评估指标和渐进式微调策略。

**[Power Variable Projection for Initialization-Free Large-Scale Bundle Adjustment](power_variable_projection_for_initialization-free_large-scale_bundle_adjustment.md)**

:   提出 Power Variable Projection (PoVar) 算法，将幂级数展开方法扩展到变量投影（VarPro）框架，并进一步推广到黎曼流形优化，首次实现了无初始化大规模光束法平差（BA）的高效求解。

**[SceneGraphLoc: Cross-Modal Coarse Visual Localization on 3D Scene Graphs](scenegraphloc_cross-modal_coarse_visual_localization_on_3d_scene_graphs.md)**

:   提出 SceneGraphLoc，将查询图像在由多模态 3D 场景图组成的参考地图中进行粗定位，在不依赖大规模图像数据库的前提下，实现了接近 SOTA 图像级方法的定位精度，同时存储需求降低三个数量级。

**[SGS-SLAM: Semantic Gaussian Splatting for Neural Dense SLAM](sgs-slam_semantic_gaussian_splatting_for_neural_dense_slam.md)**

:   提出SGS-SLAM，首个基于Gaussian Splatting的语义视觉SLAM系统，通过多通道优化融合外观、几何和语义特征，在相机姿态估计、地图重建和语义分割方面均达到SOTA。

**[The NeRFect Match: Exploring NeRF Features for Visual Localization](the_nerfect_match_exploring_nerf_features_for_visual_localization.md)**

:   提出NeRFMatch，探索NeRF内部特征作为3D描述子的潜力，建立基于注意力机制的2D-3D匹配网络，在Cambridge Landmarks上实现有竞争力的定位性能，验证了NeRF作为定位场景表示的可行性。

**[Track Everything Everywhere Fast and Robustly](track_everything_everywhere_fast_and_robustly.md)**

:   提出一种高效鲁棒的测试时优化像素跟踪方法，通过引入CaDeX++可逆变形网络、单目深度先验和DINOv2长期语义一致性，将训练速度提升10倍以上，同时显著提高了跟踪精度和鲁棒性。
