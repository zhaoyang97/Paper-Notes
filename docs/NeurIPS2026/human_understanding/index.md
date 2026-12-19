---
title: >-
  NeurIPS2026 人体理解论文汇总 · 7篇论文解读
description: >-
  7篇NeurIPS2026的人体理解方向论文解读，涵盖人体姿态、个性化生成、推理、机器人、对齐/RLHF、翻译等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想。
tags:
  - "NeurIPS2026"
  - "人体理解"
  - "论文解读"
  - "论文笔记"
  - "人体姿态"
  - "个性化生成"
  - "推理"
  - "机器人"
  - "对齐/RLHF"
  - "翻译"
item_list:
  - u: "anyhand_a_large-scale_synthetic_dataset_for_rgb-d_hand_pose_estimation/"
    t: "AnyHand: A Large-Scale Synthetic Dataset for RGB(-D) Hand Pose Estimation"
  - u: "hope_hand_object_pressure_estimation_from_monocular_videos/"
    t: "HOPE: Hand-Object Pressure Estimation from Monocular Videos"
  - u: "stablehand_quality-aware_flow_matching_for_world-space_dual-hand_motion_estimati/"
    t: "StableHand: Quality-Aware Flow Matching for World-Space Dual-Hand Motion Estimation from Egocentric Video"
  - u: "fashionchameleon_towards_real-time_and_interactive_human-garment_video_customi/"
    t: "FashionChameleon: Towards Real-Time and Interactive Human-Garment Video Customization"
  - u: "humanscore_benchmarking_human_motions_in_generated_videos/"
    t: "HumanScore: Benchmarking Human Motions in Generated Videos"
  - u: "grasp_learning_to_ground_social_reasoning_in_multi-person_non-verbal_interaction/"
    t: "GRASP: Learning to Ground Social Reasoning in Multi-Person Non-Verbal Interactions"
  - u: "lost_in_translation_found_in_embeddings_sign_language_translation_and_alignment/"
    t: "Lost in Translation, Found in Embeddings: Sign Language Translation and Alignment"
item_total: 7
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🧑 人体理解

**🧠 NeurIPS2026** · **7** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (2)](../../ICLR2027/human_understanding/index.md) · [🤖 AAAI2027 (3)](../../AAAI2027/human_understanding/index.md) · [🎞️ ECCV2026 (26)](../../ECCV2026/human_understanding/index.md) · [📷 CVPR2026 (218)](../../CVPR2026/human_understanding/index.md) · [🔬 ICLR2026 (55)](../../ICLR2026/human_understanding/index.md) · [🧪 ICML2026 (7)](../../ICML2026/human_understanding/index.md)

**[AnyHand: A Large-Scale Synthetic Dataset for RGB(-D) Hand Pose Estimation](anyhand_a_large-scale_synthetic_dataset_for_rgb-d_hand_pose_estimation.md)**

:   本文提出包含 250 万单手与 410 万手物交互样本的大规模合成 RGB-D 数据集 AnyHand，通过结合扩散姿态先验、物理抓握仿真、完整 3D 前臂上下文与对齐深度图，在不改动模型架构与训练超参的前提下全面提升 HaMeR 与 WiLoR 等主流模型的域内精度与零样本跨域泛化能力，并结合轻量级双向交叉注意力模块刷新 RGB-D 手部姿态估计 SOTA。

**[HOPE: Hand-Object Pressure Estimation from Monocular Videos](hope_hand_object_pressure_estimation_from_monocular_videos.md)**

:   提出 HOPE 框架，将单目视频中的手物交互物理压力与接触表征为 MANO 手部网格上的连续顶点场，通过统一触觉手套、平面传感器与几何接触监督，并结合接触门控的顶点视频 Transformer，实现了无需触觉传感器即可估计物体交互压力与手部接触。

**[StableHand: Quality-Aware Flow Matching for World-Space Dual-Hand Motion Estimation from Egocentric Video](stablehand_quality-aware_flow_matching_for_world-space_dual-hand_motion_estimati.md)**

:   针对第一人称视频中双手长时间出画与交互遮挡导致的严重跟踪漂移，StableHand 提出了质量感知流匹配框架，通过四通道质量感知前向调度、速度目标调整、AdaLN 调制及质量感知 ODE 初始化，将可靠观测锚定与不可靠通道的动作先验生成无缝统一。

**[FashionChameleon: Towards Real-Time and Interactive Human-Garment Video Customization](fashionchameleon_towards_real-time_and_interactive_human-garment_video_customi.md)**

:   针对传统视频定制化方法推理慢且难以交互换衣的瓶颈，FashionChameleon 将上下文学习引入混合自回归扩散模型，结合上下文教师强制掩码、梯度重加权 DMD 蒸馏以及免训练的 KV Cache 重调度策略，在单张 H200 GPU 上首次实现了 23.8 FPS 的 720p 实时流式生成与多服装交互切换。

**[HumanScore: Benchmarking Human Motions in Generated Videos](humanscore_benchmarking_human_motions_in_generated_videos.md)**

:   本文提出了首个面向 AI 生成视频中人体运动生物力学合理性的系统化评测基准 HumanScore，基于解剖学、运动学和动力学三层架构定义了六项可解释定量指标，在 102 个标准化动作提示上评测了 13 个主流视频生成模型，揭示了当前视频生成模型在像素级视觉逼真度与真实人体生物力学规律之间的显著差距。

**[GRASP: Learning to Ground Social Reasoning in Multi-Person Non-Verbal Interactions](grasp_learning_to_ground_social_reasoning_in_multi-person_non-verbal_interaction.md)**

:   论文提出了首个将高层社交问答与细粒度注视-手势事件联合建模的大规模视频社交推理数据集 GRASP（29 万问答对、4.6 万视频），并提出社交定位奖励（SGR）引导 MLLM 在强化学习思考链中精确对齐交互参与者，显著超越专有模型并消除无依据的思维幻觉。

**[Lost in Translation, Found in Embeddings: Sign Language Translation and Alignment](lost_in_translation_found_in_embeddings_sign_language_translation_and_alignment.md)**

:   本文提出统一手语理解框架，结合轻量级解耦姿态与唇动骨干网络、聚合局部手语词汇语义的 Sliding Perceiver 映射网络，以及联合多任务学习与软解码微调，在 BOBSL 和 How2Sign 上同时刷新手语翻译（SLT）与手语-字幕时间对齐（SSA）的 SOTA。
