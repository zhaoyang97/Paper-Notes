---
title: >-
  ECCV2026 几何匹配与定位论文汇总 · 10篇论文解读
description: >-
  10篇ECCV2026的几何匹配与定位方向论文解读，涵盖目标跟踪、SLAM、压缩/编码、人体姿态、语音、遥感等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ECCV2026"
  - "几何匹配与定位"
  - "论文解读"
  - "论文笔记"
  - "目标跟踪"
  - "SLAM"
  - "压缩/编码"
  - "人体姿态"
  - "语音"
  - "遥感"
item_list:
  - u: "voca_visual_odometry_with_codec_awareness/"
    t: "VOCA: Visual Odometry with Codec Awareness"
  - u: "epo_boosting_3d_foundation_models_with_edge-based_pose_optimization/"
    t: "EPO: Boosting 3D Foundation Models with Edge-based Pose Optimization"
  - u: "anymatch_supercharging_universal_multi-modal_image_matching_with_large-scale_sin/"
    t: "AnyMatch: Supercharging Universal Multi-Modal Image Matching with Large-Scale Single-View Images"
  - u: "audio-visual_camera_pose_estimation_with_passive_scene_sounds_and_in-the-wild_vi/"
    t: "Audio-Visual Camera Pose Estimation with Passive Scene Sounds and In-the-Wild Video"
  - u: "gensp_consistent_spherical_parameterization_via_learning_shape_generative_models/"
    t: "GenSP: Consistent Spherical Parameterization via Learning Shape Generative Models"
  - u: "orthotrack_continuous_6-dof_uav_trajectory_estimation_anchored_in_public_orthoph/"
    t: "OrthoTrack: Continuous 6-DoF UAV Trajectory Estimation Anchored in Public Orthophotos"
  - u: "semcityloc_aerial_6dof_localization_using_semantic_3d_city_models/"
    t: "SemCityLoc: Aerial 6DoF Localization Using Semantic 3D City Models"
  - u: "spectralsplats_robust_differentiable_tracking_via_spectral_moment_supervision/"
    t: "SpectralSplats: Robust Differentiable Tracking via Spectral Moment Supervision"
  - u: "tora_topological_representation_alignment_for_3d_shape_assembly/"
    t: "TORA: Topological Representation Alignment for 3D Shape Assembly"
  - u: "unipr-3d_towards_universal_visual_place_recognition_with_visual_geometry_grounde/"
    t: "UniPR-3D: Towards Universal Visual Place Recognition with Visual Geometry Grounded Transformer"
item_total: 10
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🧭 几何匹配与定位

**🎞️ ECCV2026** · **10** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (4)](../../ICLR2027/localization_slam/index.md) · [🤖 AAAI2027 (3)](../../AAAI2027/localization_slam/index.md) · [🧠 NeurIPS2026 (1)](../../NeurIPS2026/localization_slam/index.md) · [📷 CVPR2026 (100)](../../CVPR2026/localization_slam/index.md) · [🔬 ICLR2026 (12)](../../ICLR2026/localization_slam/index.md) · [🧪 ICML2026 (2)](../../ICML2026/localization_slam/index.md)

🔥 **高频主题：** 目标跟踪 ×2

**[VOCA: Visual Odometry with Codec Awareness](voca_visual_odometry_with_codec_awareness.md)**

:   VOCA利用H.264视频编码过程中内置的运动矢量作为KLT光流跟踪的初始化先验，在Basalt框架上实现了对百倍压缩视频的高精度因果视觉里程计，在EuRoC、TUM-VI和MSD三个数据集上全面超越了现有方法。

**[EPO: Boosting 3D Foundation Models with Edge-based Pose Optimization](epo_boosting_3d_foundation_models_with_edge-based_pose_optimization.md)**

:   提出EPO，一种无需显式特征track的几何优化框架，利用Canny边缘图和距离变换场构造可微的边缘重投影损失，通过两阶段自适应优化精化3D基础模型输出的相机参数和深度，在消费级GPU上以秒级运行时间达到甚至超越传统BA方法的几何精度。

**[AnyMatch: Supercharging Universal Multi-Modal Image Matching with Large-Scale Single-View Images](anymatch_supercharging_universal_multi-modal_image_matching_with_large-scale_sin.md)**

:   AnyMatch 提出一种从海量单视图图像零成本合成多模态多视角匹配数据的框架，通过单目深度估计+3D重投影+扩散补全实现几何一致的视角变换，结合跨模态图像翻译实现红外/深度/法向/事件四种模态生成，并用样本级几何一致性验证（SGCV）过滤生成瑕疵；在 Any-syn 合成数据集上微调 LoFTR/EDM/RoMa 后，跨模态匹配性能大幅超越 MINIMA 等现有合成方法，且在未见医学/遥感模态上展现出强零样本泛化能力。

**[Audio-Visual Camera Pose Estimation with Passive Scene Sounds and In-the-Wild Video](audio-visual_camera_pose_estimation_with_passive_scene_sounds_and_in-the-wild_vi.md)**

:   本文提出首个利用被动场景音频辅助视觉进行相对相机位姿估计的方法，通过到达方向谱与双耳化嵌入组成的空间音频编码器（SAE）与SOTA视觉位姿估计模型Reloc3r进行晚期融合，在真实场景与仿真数据集上均取得显著提升。

**[GenSP: Consistent Spherical Parameterization via Learning Shape Generative Models](gensp_consistent_spherical_parameterization_via_learning_shape_generative_models.md)**

:   GenSP 提出用数据驱动的方法学习一个神经生成模型，将单位球面连续变形到任意 genus-0 形状，从而通过逆映射获得跨形状**一致**且低几何畸变的球面参数化，在 ShapeNet 上比现有方法提升 14× 以上等距畸变、3.6× 以上一致性。

**[OrthoTrack: Continuous 6-DoF UAV Trajectory Estimation Anchored in Public Orthophotos](orthotrack_continuous_6-dof_uav_trajectory_estimation_anchored_in_public_orthoph.md)**

:   OrthoTrack 提出一种免训练的无人机6-DoF连续轨迹估计系统，仅利用公开的正射影像（DOP）和地表模型（DSM），通过"关键帧稠密匹配锚定 + 帧间光流传播"的交替策略，在无需GPS、IMU或后处理对齐的条件下，以实时帧率实现亚米级绝对度量位姿估计，并配套发布了大规模多模态基准 MovingDrone。

**[SemCityLoc: Aerial 6DoF Localization Using Semantic 3D City Models](semcityloc_aerial_6dof_localization_using_semantic_3d_city_models.md)**

:   SemCityLoc 将无人机空中 6DoF 位姿估计重新定义为「基础模型视觉先验（语义分割 + 单目深度）与标准化语义 3D 城市模型之间的结构化表面配准」问题，通过「4D 语义代价体积粗定位 → 粒子滤波联合语义-深度精对齐」的两阶段管线，在无需稠密辐射重建的前提下，将城市峡谷场景的定位召回率从 35.11% 提升至 69.15%（2m-2度阈值），位置误差从 9.89m 降至 2.62m，并同步发布首个厘米级精度真实无人机定位基准 SemCityLockeD。

**[SpectralSplats: Robust Differentiable Tracking via Spectral Moment Supervision](spectralsplats_robust_differentiable_tracking_via_spectral_moment_supervision.md)**

:   把 3DGS 可微跟踪的监督目标从空间域（逐像素光度误差）换成频域（谱矩），配上一套从相位缠绕原理严格推导出来的频率退火调度，让高斯资产即便初始化时和目标完全不重叠也能获得非零的方向梯度、平滑地"流"到正确位姿——从而无需人工对齐或类别先验就能做鲁棒跟踪。

**[TORA: Topological Representation Alignment for 3D Shape Assembly](tora_topological_representation_alignment_for_3d_shape_assembly.md)**

:   TORA 在训练一个基于 flow-matching 的 3D 装配模型时，额外让它对齐一个冻结的预训练 3D 编码器的「点与点之间谁像谁」的关系结构（用 CKA 损失匹配 Gram 矩阵），从而把几何交互先验蒸馏进网络，收敛提速最高 6.9 倍、跨域鲁棒性显著提升，且推理时零额外开销。

**[UniPR-3D: Towards Universal Visual Place Recognition with Visual Geometry Grounded Transformer](unipr-3d_towards_universal_visual_place_recognition_with_visual_geometry_grounde.md)**

:   UniPR-3D 首次将 VGGT 的 3D 几何感知 token 引入视觉位置识别，针对 2D 和 3D token 的不同特性设计定制聚合策略，同时支持单帧和变长序列匹配，在多个基准上超越现有单视图和多视图方法。
