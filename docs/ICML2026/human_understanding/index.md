---
title: >-
  ICML2026 人体理解论文汇总 · 7篇论文解读
description: >-
  7篇ICML2026的人体理解方向论文解读，涵盖扩散模型、语音、少样本学习、动态场景、重识别、人脸/视线等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICML2026"
  - "人体理解"
  - "论文解读"
  - "论文笔记"
  - "扩散模型"
  - "语音"
  - "少样本学习"
  - "动态场景"
  - "重识别"
  - "人脸/视线"
item_list:
  - u: "discoforcing_a_unified_framework_for_real-time_audio-driven_character_control_wi/"
    t: "DiscoForcing: A Unified Framework for Real-Time Audio-Driven Character Control with Diffusion Forcing"
  - u: "physhandi_physics-based_reconstruction_of_hand-deformable_object_interactions/"
    t: "PhysHanDI: Physics-Based Reconstruction of Hand-Deformable Object Interactions"
  - u: "hoi-page_zero-shot_human-object_interaction_generation_with_part_affordance_guid/"
    t: "HOI-PAGE: Zero-Shot Human-Object Interaction Generation with Part Affordance Guidance"
  - u: "motiongrpo_overcoming_low_intra-group_diversity_in_grpo-based_egocentric_motion_/"
    t: "MotionGRPO: Overcoming Low Intra-Group Diversity in GRPO-Based Egocentric Motion Recovery"
  - u: "scalable_rf_simulation_in_generative_4d_worlds/"
    t: "WaveVerse: Scalable RF Simulation in Generative 4D Worlds"
  - u: "learning_instance-adaptive_low-rank_orthogonal_subspaces_for_clothes-changing_pe/"
    t: "Learning Instance-Adaptive Low-Rank Orthogonal Subspaces for Clothes-Changing Person Re-Identification"
  - u: "efficient_validation-free_intrinsic_quality_estimation_for_large-scale_face_reco/"
    t: "Efficient, Validation-Free Intrinsic Quality Estimation for Large-Scale Face Recognition Datasets"
item_total: 7
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🧑 人体理解

**🧪 ICML2026** · **7** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (2)](../../ICLR2027/human_understanding/index.md) · [🤖 AAAI2027 (3)](../../AAAI2027/human_understanding/index.md) · [🧠 NeurIPS2026 (7)](../../NeurIPS2026/human_understanding/index.md) · [🎞️ ECCV2026 (26)](../../ECCV2026/human_understanding/index.md) · [📷 CVPR2026 (218)](../../CVPR2026/human_understanding/index.md) · [🔬 ICLR2026 (55)](../../ICLR2026/human_understanding/index.md)

**[DiscoForcing: A Unified Framework for Real-Time Audio-Driven Character Control with Diffusion Forcing](discoforcing_a_unified_framework_for_real-time_audio-driven_character_control_wi.md)**

:   DiscoForcing 把"音乐 → 全身舞蹈"的离线生成问题改写成严格因果、有界延迟的流式问题，用一个 VQ-PAE 因果音乐编码器 + 潜空间 Diffusion Forcing + 混合时间噪声调度 + 时间引导采样，把音乐流实时翻译成可直接驱动 Unity 虚拟人和宇树 G1 人形机器人的 30 FPS 全身动作。

**[PhysHanDI: Physics-Based Reconstruction of Hand-Deformable Object Interactions](physhandi_physics-based_reconstruction_of_hand-deformable_object_interactions.md)**

:   本文提出 PhysHanDI，把 MANO 手模型和 Spring-Mass 软体模型耦合起来，用稠密手网格驱动可变形物体的物理仿真，并反向利用物体仿真去精化手的重建，在稀疏视角 RGB-D 视频上同时拿到了手和软物的稠密 3D 重建 SOTA。

**[HOI-PAGE: Zero-Shot Human-Object Interaction Generation with Part Affordance Guidance](hoi-page_zero-shot_human-object_interaction_generation_with_part_affordance_guid.md)**

:   HOI-PAGE 让 LLM 先"想清楚"身体哪个部位该接触物体哪个部件，把推理结果写成一张「部件 affordance 图」(PAG)，再用它去驱动 3D 部件分割、视频扩散和优化求解，从而在零样本、零 4D 训练数据的条件下生成可处理"多人单物 / 单人多物"等复杂场景的 4D 人-物交互序列。

**[MotionGRPO: Overcoming Low Intra-Group Diversity in GRPO-Based Egocentric Motion Recovery](motiongrpo_overcoming_low_intra-group_diversity_in_grpo-based_egocentric_motion_.md)**

:   MotionGRPO 把 head-mounted 设备的第一人称全身动作恢复转化为扩散采样上的 MDP，用 GRPO 配合"轨迹条件感知模型 + 4 个 joint-level 子奖励"的混合奖励做后训练；同时识别出"输入条件太强、组内样本几乎一样导致 advantage 方差消失"这一致命瓶颈，并用 Perlin 噪声注入条件来恢复组内多样性，在 AMASS/RICH 上把 MPJPE 从 EgoAllo 的 124.985 mm 降到 114.207 mm。

**[WaveVerse: Scalable RF Simulation in Generative 4D Worlds](scalable_rf_simulation_in_generative_4d_worlds.md)**

:   WaveVerse 把 LLM 驱动的"4D 室内场景+人体动作"生成与一套保留时空相位相干性的物理光线追踪器拼成一条 prompt 到 RF 信号的流水线，用合成数据显著提升 RF 成像与活动识别下游任务，且性能随仿真量持续上涨而不像已有方法那样饱和。

**[Learning Instance-Adaptive Low-Rank Orthogonal Subspaces for Clothes-Changing Person Re-Identification](learning_instance-adaptive_low-rank_orthogonal_subspaces_for_clothes-changing_pe.md)**

:   把"衣服"这个语义概念显式建模成一个 **实例自适应的低秩子空间**（用 CLIP 文本描述的 SVD 主成分初始化、再靠图像 patch 的 cross-attention 精修），然后用几何约束强制身份特征与该子空间严格正交，从而在不用对抗训练的情况下做到换衣行人重识别的 SOTA（PRCC +5.9% Rank-1）。

**[Efficient, Validation-Free Intrinsic Quality Estimation for Large-Scale Face Recognition Datasets](efficient_validation-free_intrinsic_quality_estimation_for_large-scale_face_reco.md)**

:   提出 Intrinsic Quality (IQ)：用代理模型抽出嵌入后，把"邻域标签一致性 Consis"和"归一化谱熵有效秩 $\tilde{r}_{\mathrm{ent}}$" 加权融合，在不做完整训练、不要干净验证集的前提下给百万级人脸识别数据集打"可训练性"分数，在 WebFace4/12/42M 和注入噪声的设定上与下游 MFR-ALL 验证准确率排名一致性达到 Spearman = 1.0。
