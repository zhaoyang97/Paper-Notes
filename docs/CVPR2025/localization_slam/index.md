---
title: >-
  CVPR2025 3D定位与SLAM论文汇总 · 38篇论文解读
description: >-
  38篇CVPR2025的 3D 定位与 SLAM 方向论文解读，涵盖 3D 高斯渲染、SLAM、对抗鲁棒、三维重建、Agent、人脸/视线等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想。
tags:
  - "CVPR2025"
  - "3D 定位与 SLAM"
  - "论文解读"
  - "论文笔记"
  - "3D 高斯渲染"
  - "SLAM"
  - "对抗鲁棒"
  - "三维重建"
  - "Agent"
  - "人脸/视线"
item_list:
  - u: "vggt_visual_geometry_grounded_transformer/"
    t: "VGGT: Visual Geometry Grounded Transformer"
  - u: "megasam_accurate_fast_and_robust_structure_and_motion_from_casual_dynamic_videos/"
    t: "MegaSaM: Accurate, Fast and Robust Structure and Motion from Casual Dynamic Videos"
  - u: "slam3r_real-time_dense_scene_reconstruction_from_monocular_rgb_videos/"
    t: "SLAM3R: Real-Time Dense Scene Reconstruction from Monocular RGB Videos"
  - u: "inceventgs_pose-free_gaussian_splatting_from_a_single_event_camera/"
    t: "IncEventGS: Pose-Free Gaussian Splatting from a Single Event Camera"
  - u: "mast3r-slam_real-time_dense_slam_with_3d_reconstruction_priors/"
    t: "MASt3R-SLAM: Real-Time Dense SLAM with 3D Reconstruction Priors"
  - u: "cross-view_completion_models_are_zero-shot_correspondence_estimators/"
    t: "Cross-View Completion Models are Zero-shot Correspondence Estimators"
  - u: "doppelgangers_improved_visual_disambiguation_with_geometric_3d_features/"
    t: "Doppelgangers++: Improved Visual Disambiguation with Geometric 3D Features"
  - u: "light3r-sfm_towards_feed-forward_structure-from-motion/"
    t: "Light3R-SfM: Towards Feed-forward Structure-from-Motion"
  - u: "matrix3d_large_photogrammetry_model_all-in-one/"
    t: "Matrix3D: Large Photogrammetry Model All-in-One"
  - u: "must3r_multi-view_network_for_stereo_3d_reconstruction/"
    t: "MUSt3R: Multi-view Network for Stereo 3D Reconstruction"
  - u: "reconstructing_people_places_and_cameras/"
    t: "Reconstructing People, Places, and Cameras"
  - u: "relative_pose_estimation_through_affine_corrections_of_monocular_depth_priors/"
    t: "Relative Pose Estimation through Affine Corrections of Monocular Depth Priors"
  - u: "mne-slam_multi-agent_neural_slam_for_mobile_robots/"
    t: "MNE-SLAM: Multi-Agent Neural SLAM for Mobile Robots"
  - u: "activegamer_active_gaussian_mapping_through_efficient_rendering/"
    t: "ActiveGAMER: Active GAussian Mapping through Efficient Rendering"
  - u: "rdd_robust_feature_detector_and_descriptor_using_deformable_transformer/"
    t: "RDD: Robust Feature Detector and Descriptor Using Deformable Transformer"
  - u: "comatcher_multi-view_collaborative_feature_matching/"
    t: "CoMatcher: Multi-View Collaborative Feature Matching"
  - u: "gaussian_splatting_feature_fields_for_privacy-preserving_visual_localization/"
    t: "Gaussian Splatting Feature Fields for Privacy-Preserving Visual Localization"
  - u: "mac-ego3d_multi-agent_gaussian_consensus_for_real-time_collaborative_ego-motion_/"
    t: "MAC-Ego3D: Multi-Agent Gaussian Consensus for Real-Time Collaborative Ego-Motion and Photorealistic 3D Reconstruction"
  - u: "magic-slam_multi-agent_gaussian_globally_consistent_slam/"
    t: "MAGiC-SLAM: Multi-Agent Gaussian Globally Consistent SLAM"
  - u: "prada_projective_radial_distortion_averaging/"
    t: "PRaDA: Projective Radial Distortion Averaging"
  - u: "4dtam_non-rigid_tracking_and_mapping_via_dynamic_surface_gaussians/"
    t: "4DTAM: Non-Rigid Tracking and Mapping via Dynamic Surface Gaussians"
  - u: "aerialmegadepth_learning_aerial-ground_reconstruction_and_view_synthesis/"
    t: "AerialMegaDepth: Learning Aerial-Ground Reconstruction and View Synthesis"
  - u: "cmmloc_advancing_text-to-pointcloud_localization_with_cauchy-mixture-model_based/"
    t: "CMMLoc: Advancing Text-to-PointCloud Localization with Cauchy-Mixture-Model Based Framework"
  - u: "colabsfm_collaborative_structure-from-motion_by_point_cloud_registration/"
    t: "ColabSfM: Collaborative Structure-from-Motion by Point Cloud Registration"
  - u: "denoising_functional_maps_diffusion_models_for_shape_correspondence/"
    t: "Denoising Functional Maps: Diffusion Models for Shape Correspondence"
  - u: "dense-sfm_structure_from_motion_with_dense_consistent_matching/"
    t: "Dense-SfM: Structure from Motion with Dense Consistent Matching"
  - u: "extreme_rotation_estimation_in_the_wild/"
    t: "Extreme Rotation Estimation in the Wild"
  - u: "floxels_fast_unsupervised_voxel_based_scene_flow_estimation/"
    t: "Floxels: Fast Unsupervised Voxel Based Scene Flow Estimation"
  - u: "framevggt_frame_evidence_rolling_memory_for_streaming_vggt/"
    t: "FrameVGGT: Frame Evidence Rolling Memory for streaming VGGT"
  - u: "metascenes_towards_automated_replica_creation_for_real-world_3d_scans/"
    t: "MetaScenes: Towards Automated Replica Creation for Real-world 3D Scans"
item_total: 38
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🧭 3D 定位与 SLAM

**📷 CVPR2025** · **38** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (4)](../../ICLR2027/localization_slam/index.md) · [🤖 AAAI2027 (3)](../../AAAI2027/localization_slam/index.md) · [🧠 NeurIPS2026 (1)](../../NeurIPS2026/localization_slam/index.md) · [🎞️ ECCV2026 (10)](../../ECCV2026/localization_slam/index.md) · [📷 CVPR2026 (100)](../../CVPR2026/localization_slam/index.md) · [🔬 ICLR2026 (12)](../../ICLR2026/localization_slam/index.md)

🔥 **高频主题：** 3D 高斯渲染 ×6 · SLAM ×5 · 对抗鲁棒 ×4 · 三维重建 ×3 · Agent ×3

**[VGGT: Visual Geometry Grounded Transformer](vggt_visual_geometry_grounded_transformer.md)**

:   VGGT是一个大型前馈Transformer，能在不到一秒内从一张到数百张图像中直接预测相机参数、深度图、点云图和3D点轨迹，无需后处理优化即可超越现有方法。

**[MegaSaM: Accurate, Fast and Robust Structure and Motion from Casual Dynamic Videos](megasam_accurate_fast_and_robust_structure_and_motion_from_casual_dynamic_videos.md)**

:   MegaSaM 通过在深度视觉 SLAM 框架中集成单目深度先验、运动概率图和不确定性感知全局 BA，实现了对日常拍摄的动态视频进行精确、快速且鲁棒的相机参数和深度图估计，在合成和真实数据集上显著优于现有方法。

**[SLAM3R: Real-Time Dense Scene Reconstruction from Monocular RGB Videos](slam3r_real-time_dense_scene_reconstruction_from_monocular_rgb_videos.md)**

:   SLAM3R提出了一个两层级的前馈神经网络系统，通过Image-to-Points(I2P)网络从视频片段直接回归局部3D点图，再通过Local-to-World(L2W)网络渐进式对齐到全局坐标系，全程无需显式求解相机参数，在20+ FPS下实现了SOTA的稠密重建精度和完整度。

**[IncEventGS: Pose-Free Gaussian Splatting from a Single Event Camera](inceventgs_pose-free_gaussian_splatting_from_a_single_event_camera.md)**

:   本文提出 IncEventGS，首个仅用单目事件相机、无需已知位姿即可增量重建 3D 高斯溅射场景的方法，采用跟踪-建图 SLAM 范式联合优化相机运动和场景表示，在新视角合成和位姿估计上均超越现有方法。

**[MASt3R-SLAM: Real-Time Dense SLAM with 3D Reconstruction Priors](mast3r-slam_real-time_dense_slam_with_3d_reconstruction_priors.md)**

:   首个以双视图 3D 重建先验 MASt3R 为基础构建的实时单目稠密 SLAM 系统，通过高效的点图匹配、光线误差跟踪、局部融合、回环检测和二阶全局优化，在无需相机标定的情况下实现 15 FPS 的全局一致位姿估计和稠密几何重建，性能达到 SOTA。

**[Cross-View Completion Models are Zero-shot Correspondence Estimators](cross-view_completion_models_are_zero-shot_correspondence_estimators.md)**

:   揭示跨视图补全（CVC）模型中交叉注意力图（cross-attention map）本质上学到了精确的稠密对应关系，提出ZeroCo在零样本匹配和学习型几何匹配中利用这一发现，显著超越基于编码器/解码器特征的常规用法。

**[Doppelgangers++: Improved Visual Disambiguation with Geometric 3D Features](doppelgangers_improved_visual_disambiguation_with_geometric_3d_features.md)**

:   提出 Doppelgangers++，通过引入多样化的 VisymScenes 日常场景训练数据和利用 MASt3R 多层解码器 3D 感知特征训练 Transformer 分类器，显著提升了 doppelganger（视觉混淆图像对）检测的精度和泛化性，并无缝集成到 COLMAP 和 MASt3R-SfM 管线中改善重复结构场景的 3D 重建质量。

**[Light3R-SfM: Towards Feed-forward Structure-from-Motion](light3r-sfm_towards_feed-forward_structure-from-motion.md)**

:   Light3R-SfM提出了首个前馈式端到端SfM框架，通过可学习的潜在全局对齐模块替代传统的优化式全局对齐，结合基于检索分数的最短路径树构建场景图，在Tanks&Temples 200图设置下仅需33秒完成重建（比MASt3R-SfM快49倍），同时保持相当的精度。

**[Matrix3D: Large Photogrammetry Model All-in-One](matrix3d_large_photogrammetry_model_all-in-one.md)**

:   Matrix3D 提出一个基于多模态扩散 Transformer 的统一摄影测量模型，通过掩码学习策略在单一模型中同时完成位姿估计、深度预测和新视角合成三大任务，在 CO3D 上位姿估计旋转精度达 96.5%，显著超越所有专用方法。

**[MUSt3R: Multi-view Network for Stereo 3D Reconstruction](must3r_multi-view_network_for_stereo_3d_reconstruction.md)**

:   本文提出MUSt3R，将DUSt3R从成对架构扩展为多视图架构：通过对称化解码器（参数减半）+多层memory机制实现任意数量图像在统一坐标系下的高帧率3D重建，同一网络可同时处理离线SfM和在线Visual Odometry场景，在TUM-RGBD无标定VO中ATE仅5.5cm。

**[Reconstructing People, Places, and Cameras](reconstructing_people_places_and_cameras.md)**

:   HSfM 将人体网格估计与传统 SfM 框架统一，通过联合优化人体、场景点云和相机参数，在无标定的稀疏多视角图像上实现度量尺度的世界坐标重建，人体定位误差从 3.59m 降至 0.50m。

**[Relative Pose Estimation through Affine Corrections of Monocular Depth Priors](relative_pose_estimation_through_affine_corrections_of_monocular_depth_priors.md)**

:   本文提出三个新的相对位姿求解器，通过显式建模单目深度预测的仿射（尺度+偏移）模糊性来利用深度先验，并设计混合估计框架将深度感知求解器与经典点求解器结合，在标定和非标定设置下均大幅提升位姿估计精度。

**[MNE-SLAM: Multi-Agent Neural SLAM for Mobile Robots](mne-slam_multi-agent_neural_slam_for_mobile_robots.md)**

:   提出首个完全分布式的多智能体协作神经 SLAM 框架 MNE-SLAM，每个智能体独立运行神经建图与追踪，通过点对点通信进行分层回环检测（内到外）和多子地图融合实现去中心化协作，在 Replica、ScanNet、TUM RGB-D 和自建 INS 数据集上验证；同时发布首个覆盖单/多智能体场景的真实室内神经 SLAM（INS）数据集。

**[ActiveGAMER: Active GAussian Mapping through Efficient Rendering](activegamer_active_gaussian_mapping_through_efficient_rendering.md)**

:   提出 ActiveGAMER，首次将 3D Gaussian Splatting 用于主动建图，通过基于渲染的信息增益模块高效选择最优下一视角，结合粗到细探索、后精修和全局-局部关键帧策略，在 Replica 和 MP3D 数据集上大幅超越 NeRF-based 方法的几何精度和渲染保真度。

**[RDD: Robust Feature Detector and Descriptor Using Deformable Transformer](rdd_robust_feature_detector_and_descriptor_using_deformable_transformer.md)**

:   RDD 提出了一种双分支架构，用卷积网络做关键点检测、用可变形Transformer做描述子提取，通过可变形注意力建模几何不变性和全局上下文，在大视角/尺度变化的稀疏和半稠密特征匹配任务上全面超越现有方法。

**[CoMatcher: Multi-View Collaborative Feature Matching](comatcher_multi-view_collaborative_feature_matching.md)**

:   提出CoMatcher，一种多视角协同特征匹配器，从两视角独立匹配范式转向1-to-N协同匹配范式，利用互补视角的上下文线索和跨视角投影一致性约束来提升复杂场景下的匹配可靠性。

**[Gaussian Splatting Feature Fields for Privacy-Preserving Visual Localization](gaussian_splatting_feature_fields_for_privacy-preserving_visual_localization.md)**

:   提出 Gaussian Splatting Feature Fields (GSFFs)，将 3DGS 的显式几何与隐式特征场结合，通过自监督对比学习训练尺度感知的 3D 特征和 2D 编码器，并利用基于 Delaunay 图的空间聚类将特征转化为分割标签，实现了高精度的非隐私和隐私保护视觉定位。

**[MAC-Ego3D: Multi-Agent Gaussian Consensus for Real-Time Collaborative Ego-Motion and Photorealistic 3D Reconstruction](mac-ego3d_multi-agent_gaussian_consensus_for_real-time_collaborative_ego-motion_.md)**

:   提出 MAC-Ego3D 框架，通过统一的 3D 高斯泼溅（Gaussian Splatting）表示让多个智能体独立构建、对齐和迭代优化局部地图，利用智能体内和智能体间高斯共识机制实现实时协作位姿估计和逼真 3D 重建，达到 15 倍推理加速、位姿误差降低一个数量级、RGB PSNR 提升 4-10 dB。

**[MAGiC-SLAM: Multi-Agent Gaussian Globally Consistent SLAM](magic-slam_multi-agent_gaussian_globally_consistent_slam.md)**

:   提出基于刚性可变形3D高斯场景表示的多智能体SLAM系统MAGiC-SLAM，通过新颖的追踪、地图融合机制和基于DinoV2的回环检测，实现了比CP-SLAM快24倍的处理速度、7倍低的GPU占用，以及更精确的轨迹估计和高保真新视角渲染。

**[PRaDA: Projective Radial Distortion Averaging](prada_projective_radial_distortion_averaging.md)**

:   PRaDA 提出了一种完全在射影空间中工作的径向畸变标定方法，通过将多对图像的畸变估计在函数空间中进行加权平均，无需 3D 点重建或相机位姿估计即可获得高精度的畸变校正，在多个具有严重畸变的数据集上显著超越 COLMAP、GLOMAP 等传统方法。

**[4DTAM: Non-Rigid Tracking and Mapping via Dynamic Surface Gaussians](4dtam_non-rigid_tracking_and_mapping_via_dynamic_surface_gaussians.md)**

:   本文提出了首个基于可微渲染和2D高斯表面基元的4D跟踪与建图方法（4DTAM），通过联合优化相机位姿、场景几何、外观和动态变形场，从单目RGB-D视频流实现非刚性动态场景的实时重建，并发布了全新的合成4D数据集Sim4D用于评估。

**[AerialMegaDepth: Learning Aerial-Ground Reconstruction and View Synthesis](aerialmegadepth_learning_aerial-ground_reconstruction_and_view_synthesis.md)**

:   本文提出AerialMegaDepth数据集生成框架，通过将Google Earth的伪合成航空渲染与MegaDepth的真实地面图像联合配准到统一坐标系中，构建了13.2万张混合高度图像的大规模训练数据，微调DUSt3R后将地空配对的相机旋转估计准确率从5%提升到56%，同时显著改善了新视角合成质量。

**[CMMLoc: Advancing Text-to-PointCloud Localization with Cauchy-Mixture-Model Based Framework](cmmloc_advancing_text-to-pointcloud_localization_with_cauchy-mixture-model_based.md)**

:   提出 CMMLoc，一个基于柯西混合模型（CMM）的不确定性感知文本-点云定位框架，通过将粗检索阶段建模为部分相关检索问题并引入 CMM Transformer 和方位整合模块，在 KITTI360Pose 数据集上实现 SOTA 性能。

**[ColabSfM: Collaborative Structure-from-Motion by Point Cloud Registration](colabsfm_collaborative_structure-from-motion_by_point_cloud_registration.md)**

:   提出ColabSfM范式——通过3D点云配准（而非视觉描述子匹配）来融合分布式SfM重建结果，并构建了专用的SfM配准数据集生成管线和改进的配准模型RefineRoITr。

**[Denoising Functional Maps: Diffusion Models for Shape Correspondence](denoising_functional_maps_diffusion_models_for_shape_correspondence.md)**

:   本文提出 DenoisFM，首次用去噪扩散模型直接预测形状间的功能图（functional map），通过模板匹配降低学习复杂度，并提出无监督方法解决拉普拉斯特征向量符号歧义问题，在人体和动物形状匹配上取得有竞争力的性能。

**[Dense-SfM: Structure from Motion with Dense Consistent Matching](dense-sfm_structure_from_motion_with_dense_consistent_matching.md)**

:   提出 Dense-SfM 框架，通过高斯泼溅进行轨迹扩展解决稠密匹配产生的碎片化轨迹问题，结合基于 Transformer 和高斯过程的多视图核化匹配精炼模块，实现高精度稠密 SfM 重建。

**[Extreme Rotation Estimation in the Wild](extreme_rotation_estimation_in_the_wild.md)**

:   本文提出了一种面向真实互联网图像的极端三维旋转估计方法，构建了ExtremeLandmarkPairs (ELP)基准数据集，通过渐进式学习方案（全景裁剪→FoV+外观增强→真实数据微调）和辅助通道增强的Transformer模型，在无重叠视角的互联网图像对上显著超越现有方法。

**[Floxels: Fast Unsupervised Voxel Based Scene Flow Estimation](floxels_fast_unsupervised_voxel_based_scene_flow_estimation.md)**

:   提出 Floxels，用简单的体素网格替代 MLP 作为场景流的隐式表示，结合多帧距离变换损失和聚类一致性约束，在 Argoverse 2 基准上取得仅次于 EulerFlow 的无监督方法第二名，同时将运行时间从一天缩短到10分钟（60-140倍加速）。

**[FrameVGGT: Frame Evidence Rolling Memory for streaming VGGT](framevggt_frame_evidence_rolling_memory_for_streaming_vggt.md)**

:   提出 FrameVGGT，将流式 VGGT 的 KV 缓存从 token 级保留重组为帧级证据块保留，通过中期记忆库+稀疏锚点的双层有界内存结构，在固定内存预算下保持更连贯的几何支撑，实现长序列3D重建/深度/位姿估计的精度-内存最优权衡。

**[MetaScenes: Towards Automated Replica Creation for Real-world 3D Scans](metascenes_towards_automated_replica_creation_for_real-world_3d_scans.md)**

:   MetaScenes 构建了一个大规模可仿真3D场景数据集（15366个物体, 831类），通过从真实扫描中自动替换物体资产实现 Real-to-Sim 转换，并提出多模态对齐模型 Scan2Sim 实现自动化资产选择，在场景合成和VLN跨域迁移任务上验证了数据集的价值。

**[MP-SfM: Monocular Surface Priors for Robust Structure-from-Motion](mp-sfm_monocular_surface_priors_for_robust_structure-from-motion.md)**

:   将单目深度和法线先验紧密集成到经典增量 SfM 中，通过不确定性传播和交替优化突破三视图轨迹的根本限制，首次实现仅凭两视图轨迹的可靠 3D 重建，在极端低重叠和低视差场景下显著超越所有现有方法。

**[Multi-View Pose-Agnostic Change Localization with Zero Labels](multi-view_pose-agnostic_change_localization_with_zero_labels.md)**

:   提出首个无标签、位姿无关的多视角变化检测方法，通过在 3D Gaussian Splatting 中嵌入变化通道（change-aware 3DGS），融合多视角的特征感知和结构感知变化掩码，在复杂多物体场景中实现 1.7× mIoU 和 1.5× F1 的 SOTA 性能提升，并能为未见视角生成变化掩码。

**[Pano360: Perspective to Panoramic Vision with Geometric Consistency](pano360_perspective_to_panoramic_vision_with_geometric_consistency.md)**

:   提出 Pano360，首个在3D摄影测量空间进行全景拼接的 Transformer 框架，利用预训练 VGGT 骨干获取3D感知的多视角特征对齐 + 多特征联合优化接缝检测，支持2到数百张输入图像，在弱纹理/大视差/重复模式场景下成功率达97.8%。

**[POp-GS: Next Best View in 3D-Gaussian Splatting with P-Optimality](pop-gs_next_best_view_in_3d-gaussian_splatting_with_p-optimality.md)**

:   将经典最优实验设计中的 P-Optimality 理论引入 3D-GS，推导出基于 Hessian 矩阵的通用协方差矩阵，提出对角和块对角两种近似方案，在 D-Optimality 和 T-Optimality 准则下显著超越 FisherRF 的信息增益量化。

**[SCFlow2: Plug-and-Play Object Pose Refiner with Shape-Constraint Scene Flow](scflow2_plug-and-play_object_pose_refiner_with_shape-constraint_scene_flow.md)**

:   SCFlow2 提出了一个即插即用的 6D 物体位姿精修框架，将 3D 场景流的刚体运动嵌入引入基于形状约束的循环匹配网络中，并将深度图作为迭代正则化嵌入端到端训练，在 BOP 基准的 7 个数据集上作为后处理一致地提升了 6 个 SOTA 方法的精度，无需任何重新训练。

**[Stable-SCore: A Stable Registration-Based Framework for 3D Shape Correspondence](stable-score_a_stable_registration-based_framework_for_3d_shape_correspondence.md)**

:   Stable-SCore 重新审视了"配准-对应"范式，通过利用 2D 基础模型（Stable Diffusion + DINO）建立稳健的 2D 字符对应，并提出语义流引导的配准方法（基于 Neural Jacobian Fields）通过可微渲染桥接 2D 对应与 3D 形变，在非等距字符形状对应任务中大幅超越了函数映射系列方法。

**[VarSplat: Uncertainty-aware 3D Gaussian Splatting for Robust RGB-D SLAM](varsplat_uncertainty-aware_3d_gaussian_splatting_for_robust_rgb-d_slam.md)**

:   VarSplat 在 3DGS-SLAM 框架中为每个 Gaussian splat 学习外观方差 $\sigma^2$，通过全方差定律推导出可微分的逐像素不确定性图 $V$，并将其用于 tracking、loop detection 和 registration，在 Replica/TUM/ScanNet/ScanNet++ 四个数据集上取得了更鲁棒的位姿估计和有竞争力的重建质量。

**[WildGS-SLAM: Monocular Gaussian Splatting SLAM in Dynamic Environments](wildgs-slam_monocular_gaussian_splatting_slam_in_dynamic_environments.md)**

:   本文提出 WildGS-SLAM，一个基于 3D Gaussian Splatting 的单目 RGB SLAM 系统，通过 DINOv2 特征驱动的不确定性预测来引导追踪和建图中的动态物体去除，在动态环境下的追踪精度（ATE RMSE 0.46cm）和无伪影的新视角合成质量上大幅超越现有方法。
