---
title: >-
  ECCV2026 重建与渲染论文汇总 · 23篇论文解读
description: >-
  23篇ECCV2026的重建与渲染方向论文解读，涵盖 3D 高斯渲染、动态场景、虚拟人、扩散模型、压缩/编码等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ECCV2026"
  - "重建与渲染"
  - "论文解读"
  - "论文笔记"
  - "3D 高斯渲染"
  - "动态场景"
  - "虚拟人"
  - "扩散模型"
  - "压缩/编码"
item_list:
  - u: "physically_grounded_3d_generative_reconstruction_under_hand_occlusion_using_prop/"
    t: "Physically Grounded 3D Generative Reconstruction under Hand Occlusion using Proprioception and Multi-Contact Touch"
  - u: "progressive_pose-guided_4d_animal_reconstruction_from_monocular_video/"
    t: "Progressive Pose-Guided 4D Animal Reconstruction from Monocular Video"
  - u: "volsplat_rethinking_feed-forward_3d_gaussian_splatting_with_voxel-aligned_predic/"
    t: "VolSplat: Rethinking Feed-Forward 3D Gaussian Splatting with Voxel-Aligned Prediction"
  - u: "monte_carlo_energy_aggregation_for_mobile_3d_gaussian_splatting/"
    t: "Monte Carlo Energy Aggregation for Mobile 3D Gaussian Splatting"
  - u: "one_video_one_world_turning_monocular_video_into_physical_4d_scenes/"
    t: "One Video, One World: Turning Monocular Video into Physical 4D Scenes"
  - u: "raga_real_time_ray_traced_gaussian_shadow_casting_for_3dgs_avatar-scene_interact/"
    t: "RAGA: Real Time Ray Traced Gaussian Shadow Casting for 3DGS Avatar-Scene Interaction"
  - u: "unitrisplat_a_unified_3d_gaussian_splatting_framework_with_uniform_spherical_ras/"
    t: "UniTriSplat: A Unified 3D Gaussian Splatting Framework with Uniform Spherical Rasterization for Universal Cameras"
  - u: "viewsplat_view-adaptive_3d_gaussian_splatting_for_feed-forward_synthesis/"
    t: "ViewSplat: View-Adaptive 3D Gaussian Splatting for Feed-Forward Synthesis"
  - u: "diffusion-based_material_regularization_for_physics-based_inverse_rendering/"
    t: "Diffusion-Based Material Regularization for Physics-Based Inverse Rendering"
  - u: "diffusion_based_material_regularization_for_physics_based_inverse_rendering/"
    t: "Diffusion-Based Material Regularization for Physics-Based Inverse Rendering"
  - u: "geo-id_test-time_geometric_consensus_for_cross-view_consistent_intrinsics/"
    t: "Geo-ID: Test-Time Geometric Consensus for Cross-View Consistent Intrinsics"
  - u: "hat-4d_lifting_monocular_video_for_4d_multi-object_interactions_via_human-agent_/"
    t: "HAT-4D: Lifting Monocular Video for 4D Multi-Object Interactions via Human-Agent Collaboration"
  - u: "improving_sparse-view_3dgs_generalization_via_flat_minima_optimization/"
    t: "Improving Sparse-View 3DGS Generalization via Flat Minima Optimization"
  - u: "megas_thermomechanical_dynamic_gaussian_splatting_for_thermophysical_scene_editi/"
    t: "MeGAS: Thermomechanical Dynamic Gaussian Splatting for Thermophysical Scene Editing"
  - u: "multi4d_high-fidelity_dynamic_gaussian_splatting_via_multi-level_competitive_all/"
    t: "Multi4D: High-Fidelity Dynamic Gaussian Splatting via Multi-Level Competitive Allocation"
  - u: "specsia_stylization_dataset_for_novel-view_enhancement_in_drawing-based_3d_anima/"
    t: "SPECSIA: Stylization Dataset for Novel-View Enhancement in Drawing-based 3D Animation"
  - u: "stereogs_sparse-view_3d_gaussian_splatting_via_stereo_priors/"
    t: "StereoGS: Sparse-View 3D Gaussian Splatting via Stereo Priors"
  - u: "dlgstream_dynamic_language-embedded_guassian_splatting_for_open-vocabulary_enabl/"
    t: "DLGStream: Dynamic Language-embedded Gaussian Splatting for Open-vocabulary Enabled Free-viewpoint Video Streaming"
  - u: "fica_feed-forward_instant_gaussian_codec_avatars_from_a_single_portrait_image/"
    t: "FiCA: Feed-forward Instant Gaussian Codec Avatars from a Single Portrait Image"
  - u: "gausslite_task_conditioned_3dgs_mapping/"
    t: "GaussLite: Online Task-Conditioned 3D Gaussian Splatting for Real-Time Robotic Mapping"
  - u: "gausslite_online_task-conditioned_3d_gaussian_splatting_for_real-time_robotic_mapping/"
    t: "GaussLite：在线任务条件化的 3D 高斯泼溅实时机器人建图"
  - u: "ink3d_sculpting_3d_assets_with_extremely_complex_textures_via_video_generative_m/"
    t: "Ink3D: Sculpting 3D Assets with Extremely Complex Textures via Video Generative Models"
  - u: "sonar-mast3r_real-time_opti-acoustic_fusion_in_turbid_unstructured_environments/"
    t: "Sonar-MASt3R: Real-Time Opti-Acoustic Fusion in Turbid, Unstructured Environments"
item_total: 23
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🧱 重建与渲染

**🎞️ ECCV2026** · **23** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (11)](../../ICLR2027/3d_reconstruction/index.md) · [🤖 AAAI2027 (5)](../../AAAI2027/3d_reconstruction/index.md) · [🧠 NeurIPS2026 (10)](../../NeurIPS2026/3d_reconstruction/index.md) · [📷 CVPR2026 (221)](../../CVPR2026/3d_reconstruction/index.md) · [🔬 ICLR2026 (77)](../../ICLR2026/3d_reconstruction/index.md) · [🧪 ICML2026 (6)](../../ICML2026/3d_reconstruction/index.md)

🔥 **高频主题：** 3D 高斯渲染 ×11 · 动态场景 ×3 · 虚拟人 ×2 · 扩散模型 ×2 · 压缩/编码 ×2

**[Physically Grounded 3D Generative Reconstruction under Hand Occlusion using Proprioception and Multi-Contact Touch](physically_grounded_3d_generative_reconstruction_under_hand_occlusion_using_prop.md)**

:   本文融合单目RGB视觉、本体感知（手部姿态）和多点触觉，在流匹配扩散框架下生成严重手部遮挡下的公制尺度物体SDF，并通过非贯穿与接触一致性两项物理损失同时在训练和推理采样阶段引导形状重建，使输出在物理上可行且位姿隐式估计。

**[Progressive Pose-Guided 4D Animal Reconstruction from Monocular Video](progressive_pose-guided_4d_animal_reconstruction_from_monocular_video.md)**

:   本文提出基于3D高斯溅射的渐进式测试时优化框架，通过解耦骨架运动与非刚体变形，从单目视频中重建高保真4D动物模型，仅需粗粒度形状先验即可泛化到多种物种。

**[VolSplat: Rethinking Feed-Forward 3D Gaussian Splatting with Voxel-Aligned Prediction](volsplat_rethinking_feed-forward_3d_gaussian_splatting_with_voxel-aligned_predic.md)**

:   VolSplat 将前馈 3D Gaussian Splatting 的基元预测范式从逐像素对齐改为逐体素对齐：先将多视图 2D 特征通过深度图反投到 3D 空间形成体素特征网格，经稀疏 3D U-Net 残差精化后逐体素预测高斯参数，从而从根本上解耦 3D 表征与输入图像分辨率的刚性绑定，实现自适应高斯密度分配。

**[Monte Carlo Energy Aggregation for Mobile 3D Gaussian Splatting](monte_carlo_energy_aggregation_for_mobile_3d_gaussian_splatting.md)**

:   Flux-GS 通过蒙特卡洛镜面能量聚合将三阶球谐函数压缩为一阶表示，辅以零推理开销的属性条件增强模块和多视图 alpha 加权致密化/剪枝策略，在移动端骁龙 8 Gen 3 上实现 130+ FPS 的实时高保真新视角合成，同时将存储压缩至 2-5 MB，训练时间从 Mobile-GS 的 80+ 分钟降至 11 分钟。

**[One Video, One World: Turning Monocular Video into Physical 4D Scenes](one_video_one_world_turning_monocular_video_into_physical_4d_scenes.md)**

:   OVOW是首个将单目视频转为实例级、可物理仿真的4D mesh场景的训练无关系统，通过VLM引导场景分解、类别感知网格重建、迭代尺度姿态恢复和物理接地组装四阶段流水线，无需微调即可输出watertight网格实例并直接用于MuJoCo等物理仿真器。

**[RAGA: Real Time Ray Traced Gaussian Shadow Casting for 3DGS Avatar-Scene Interaction](raga_real_time_ray_traced_gaussian_shadow_casting_for_3dgs_avatar-scene_interact.md)**

:   RAGA 提出了一种完全在高斯空间中计算阴影的射线追踪方法——对每条阴影射线做精确的高斯线积分并归一化，得到描述光线"穿过多少"遮挡体的厚度因子，以此驱动阴影透射率；同时引入化身代理（avatar proxy）消除动画中的时序抖动，在 NVIDIA OptiX 上实现约 50 FPS 的交互式阴影投射。

**[UniTriSplat: A Unified 3D Gaussian Splatting Framework with Uniform Spherical Rasterization for Universal Cameras](unitrisplat_a_unified_3d_gaussian_splatting_framework_with_uniform_spherical_ras.md)**

:   把 3D Gaussian Splatting 的光栅化从「针对某一类相机的平面投影」搬到「单位球面上的 HEALPix 等面积网格」，用一套 camera-agnostic 的球面光栅器统一支持透视 / 鱼眼 / 全景相机，既消除了等距柱状投影的极区过采样、又拿到了稳定的跨相机泛化。

**[ViewSplat: View-Adaptive 3D Gaussian Splatting for Feed-Forward Synthesis](viewsplat_view-adaptive_3d_gaussian_splatting_for_feed-forward_synthesis.md)**

:   ViewSplat 给无位姿前馈 3DGS 补上一个「视角自适应」环节——先预测一套基础高斯 + 一套场景条件化的 View MLP，渲染时让这些 MLP 吃目标视角坐标、为每个高斯的全部属性（位置/尺度/旋转/不透明度/颜色）现场算出残差偏移，从而在保持实时渲染（最大骨干仍有 90 FPS）的同时把镜面高光、锐利反射这类静态表示丢失的高频视角相关效果重建出来，刷新了 pose-free NVS 的保真度 SOTA。

**[Diffusion-Based Material Regularization for Physics-Based Inverse Rendering](diffusion-based_material_regularization_for_physics-based_inverse_rendering.md)**

:   本文提出一种将扩散模型预测的 G-buffer（反照率、粗糙度、金属度、法向）作为相似性核来正则化物理解耦逆渲染的方法——不是把扩散预测当目标值去拟合，而是用它定义表面区域间的材质相似度，通过联合双边滤波约束同一材质区域的优化参数趋于一致，从而抑制"光照烘焙进材质"的伪影，在 Stanford-ORB 上显著超越 Neural-PBIR 和 MaterialFusion 等 SOTA 方法。

**[Diffusion-Based Material Regularization for Physics-Based Inverse Rendering](diffusion_based_material_regularization_for_physics_based_inverse_rendering.md)**

:   将扩散模型预测的 G-buffer 不作为目标值而是作为相似性核（similarity kernel），通过联合双边滤波正则化在优化中隐式地对同材质区域聚类，在保持输入图像拟合精度的同时消除烘焙伪影，实现高质量 PBR 资产重建。

**[Geo-ID: Test-Time Geometric Consensus for Cross-View Consistent Intrinsics](geo-id_test-time_geometric_consensus_for_cross-view_consistent_intrinsics.md)**

:   Geo-ID 提出一个无需训练的测试时框架，通过稀疏3D几何对应关系将独立运行的预训练单视图本征扩散模型的预测耦合起来，形成置信度加权的体素级鲁棒共识再反向注入后续扩散采样过程，以仅操作潜在变量的梯度更新方式引导各视图预测趋于一致，在不降低单视图分解质量的前提下实现 albedo / roughness / metallicity 的跨视角一致性提升，并可直接用于下游的可编辑神经场景表示。

**[HAT-4D: Lifting Monocular Video for 4D Multi-Object Interactions via Human-Agent Collaboration](hat-4d_lifting_monocular_video_for_4d_multi-object_interactions_via_human-agent_.md)**

:   HAT-4D 提出首个面向单目视频 4D 多物体交互重建的 agentic 框架：以交互知识图谱（IKG）为因果引擎驱动 3D 生成、空间组合和记忆增强 4D 传播，并通过多层级人在回路（HITL）协同解决深度歧义和遮挡难题，在 MVOIK-4D 基准上全面超越现有单目 4D 基线，且少量人工反馈即可显著提升交互重建质量。

**[Improving Sparse-View 3DGS Generalization via Flat Minima Optimization](improving_sparse-view_3dgs_generalization_via_flat_minima_optimization.md)**

:   本文从平坦极小值（Flat Minima）优化的视角解决稀疏视图 3DGS 的过拟合问题：通过尺度自适应的位置扰动（SAP）+ 随机施加 + 幅度调度 + 周期性非位置参数重初始化，在不改变网络架构的前提下使 3DGS 收敛到更平坦的损失景观区域，在 LLFF 和 Mip-NeRF360 上稀疏视图设定下取得 SOTA 或接近 SOTA 的渲染质量。

**[MeGAS: Thermomechanical Dynamic Gaussian Splatting for Thermophysical Scene Editing](megas_thermomechanical_dynamic_gaussian_splatting_for_thermophysical_scene_editi.md)**

:   MeGAS 将热力学相变动力学（热传导、对流、熔化/凝固）集成进 3D Gaussian Splatting 框架，使真实场景的重建结果能够受控地发生基于物理的热力学形变，并在极端大变形下通过拓扑自适应渲染策略保持光栅化质量。

**[Multi4D: High-Fidelity Dynamic Gaussian Splatting via Multi-Level Competitive Allocation](multi4d_high-fidelity_dynamic_gaussian_splatting_via_multi-level_competitive_all.md)**

:   Multi4D 把动态场景显式拆成「静态结构 + 持久动态几何 + 瞬态外观」三套高斯子集，让它们在共享光栅化下**竞争性地**去解释光度残差，从而同时保住长时运动一致性和高频外观细节，用比 4DGS 少 25× 的动态高斯就拿到 SOTA 渲染质量、实时帧率，还能顺带做到 10× 提速的 4D 分割。

**[SPECSIA: Stylization Dataset for Novel-View Enhancement in Drawing-based 3D Animation](specsia_stylization_dataset_for_novel-view_enhancement_in_drawing-based_3d_anima.md)**

:   本文提出 SPECSIA-15K 成对风格化数据集（14,980 对带伪影投影与干净目标）和轻量即插即用后校正模块 DraViE，通过数据级预训练先验替代样本级逐帧优化，有效消除绘图驱动 3D 动画中新视角下的投影伪影并保持原画风格。

**[StereoGS: Sparse-View 3D Gaussian Splatting via Stereo Priors](stereogs_sparse-view_3d_gaussian_splatting_via_stereo_priors.md)**

:   StereoGS 通过构建虚拟立体相机对、引入立体深度正则化和梯度感知透明度衰减，解决了稀疏视角 3DGS 中单目深度先验固有的尺度模糊与跨视角不一致问题，在 LLFF、DTU、Mip-NeRF360 和 Blender 四个数据集上达到新视角合成的最优水平。

**[DLGStream: Dynamic Language-embedded Gaussian Splatting for Open-vocabulary Enabled Free-viewpoint Video Streaming](dlgstream_dynamic_language-embedded_guassian_splatting_for_open-vocabulary_enabl.md)**

:   DLGStream 提出双透明度语言高斯表示和基于时间特征插值的变形场，在对多视角动态场景进行高质量自由视角视频重建的同时嵌入可流式传输的时空语言特征，以平均 43 KB 的帧大小实现实时 4D 开放词汇查询和帧插值。

**[FiCA: Feed-forward Instant Gaussian Codec Avatars from a Single Portrait Image](fica_feed-forward_instant_gaussian_codec_avatars_from_a_single_portrait_image.md)**

:   FiCA 通过串联 Sapiens 人体基础模型、条件扩散模型和可学习的 UV 精化网络，以纯前馈方式从单张自然肖像照片在 5 秒内生成可实时驱动的、高保真 3D 高斯 Codec Avatar。

**[GaussLite: Online Task-Conditioned 3D Gaussian Splatting for Real-Time Robotic Mapping](gausslite_task_conditioned_3dgs_mapping.md)**

:   GaussLite 提出一种任务驱动的在线 3DGS 建图系统，通过自然语言指令引导高斯密度分配，在相同 Gaussian 预算下将渲染质量集中到任务相关区域，单智能体 ROI PSNR 提升 +2.72 dB，并支持多机器人按体素投票融合各自专化地图。

**[GaussLite：在线任务条件化的 3D 高斯泼溅实时机器人建图](gausslite_online_task-conditioned_3d_gaussian_splatting_for_real-time_robotic_mapping.md)**

:   GaussLite 用自然语言任务描述（如"捡起桌上的物品"）指挥在线 3DGS 建图器把高斯密度和优化预算集中在任务相关区域，在匹配的高斯预算和实时建图速度下 ROI PSNR 比基线高 2-3 dB，并支持多机器人任务专用建图的轻量融合。

**[Ink3D: Sculpting 3D Assets with Extremely Complex Textures via Video Generative Models](ink3d_sculpting_3d_assets_with_extremely_complex_textures_via_video_generative_m.md)**

:   Ink3D将3D纹理生成解耦为"几何优先、纹理其次"的两阶段管线：先用现成3D模型生成白模几何，再通过条件视频生成模型OrbitPainter合成密集轨道扫描视频，最后用TextureOptimizer神经烘焙模块将多视图纹理融合到几何体上，从而借助大规模预训练视频先验实现现有3D生成方法难以企及的极复杂纹理合成。

**[Sonar-MASt3R: Real-Time Opti-Acoustic Fusion in Turbid, Unstructured Environments](sonar-mast3r_real-time_opti-acoustic_fusion_in_turbid_unstructured_environments.md)**

:   Sonar-MASt3R 将 MASt3R 的稠密光学匹配与声纳重建的尺度信息实时融合，在浑浊水体中实现带公尺度的高质量三维重建，经实验验证在 0.5—12 NTU 的浊度范围内均保持鲁棒。
