---
title: >-
  AAAI2027 视频理解论文汇总 · 6篇论文解读
description: >-
  6篇AAAI2027的视频理解方向论文解读，涵盖目标跟踪、对齐/RLHF、对抗鲁棒、扩散模型、压缩/编码、时序预测等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想。
tags:
  - "AAAI2027"
  - "视频理解"
  - "论文解读"
  - "论文笔记"
  - "目标跟踪"
  - "对齐/RLHF"
  - "对抗鲁棒"
  - "扩散模型"
  - "压缩/编码"
  - "时序预测"
item_list:
  - u: "active_adversarial_perturbation-driven_associative_memory_retrieval_for_rgb-even/"
    t: "Active Adversarial Perturbation-driven Associative Memory Retrieval for RGB-Event Visual Object Tracking"
  - u: "alignment-gated_cross-view_learning_for_reference-guided_skill_assessment/"
    t: "Alignment-Gated Cross-View Learning for Reference-Guided Skill Assessment"
  - u: "beyond_missing_modalities_a_dynamic_target-evidence_degradation_benchmark_and_ob/"
    t: "Beyond Missing Modalities: A Dynamic Target-Evidence Degradation Benchmark and Observability-Tempered State Innovation Diffusion for RGB-T Tracking"
  - u: "cotac_codec-prior-guided_token_triage_and_compression_for_streaming_video_unders/"
    t: "CoTAC: Codec-Prior-Guided Token Triage and Compression for Streaming Video Understanding"
  - u: "motion_prior_conditioning_for_visual_trajectory_forecasting/"
    t: "Motion Prior Conditioning for Visual Trajectory Forecasting"
  - u: "unpaired_video-to-point-cloud_action_recognition_via_topology-guided_relational_/"
    t: "Unpaired Video-to-Point-Cloud Action Recognition via Topology-Guided Relational Alignment"
item_total: 6
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 📹 视频理解

**🤖 AAAI2027** · **6** 篇论文解读

📌 **同领域跨会议浏览：** [🎞️ ECCV2026 (12)](../../ECCV2026/video_understanding/index.md) · [📷 CVPR2026 (187)](../../CVPR2026/video_understanding/index.md) · [🔬 ICLR2026 (48)](../../ICLR2026/video_understanding/index.md) · [🧪 ICML2026 (17)](../../ICML2026/video_understanding/index.md) · [🤖 AAAI2026 (27)](../../AAAI2026/video_understanding/index.md) · [🧠 NeurIPS2025 (39)](../../NeurIPS2025/video_understanding/index.md)

🔥 **高频主题：** 目标跟踪 ×2 · 对齐/RLHF ×2

**[Active Adversarial Perturbation-driven Associative Memory Retrieval for RGB-Event Visual Object Tracking](active_adversarial_perturbation-driven_associative_memory_retrieval_for_rgb-even.md)**

:   APRTrack 在训练中分别模拟整路模态失效和局部遮挡，在跟踪时从历史帧有选择地补充目标线索，在四个 RGB–事件基准上均取得表列最高的中心定位精度（PR）。

**[Alignment-Gated Cross-View Learning for Reference-Guided Skill Assessment](alignment-gated_cross-view_learning_for_reference-guided_skill_assessment.md)**

:   Follow the Pro（FtP）从第三人称专家示范提取潜在阶段，将第一人称学员视频对齐到这些阶段，并按匹配置信度加权跨视角对比学习；在 EgoExoLearn 同有示范与注视输入的设置下，平均排序准确率达 96.59%。

**[Beyond Missing Modalities: A Dynamic Target-Evidence Degradation Benchmark and Observability-Tempered State Innovation Diffusion for RGB-T Tracking](beyond_missing_modalities_a_dynamic_target-evidence_degradation_benchmark_and_ob.md)**

:   RGBT-TED 将观测可用性与证据质量分开评测，OTSID 用证据强度调节时序预测的修正量，在 LasHeR-TED 的 Extreme 条件下保留作者报告的 96.2% 标准成功率。

**[CoTAC: Codec-Prior-Guided Token Triage and Compression for Streaming Video Understanding](cotac_codec-prior-guided_token_triage_and_compression_for_streaming_video_unders.md)**

:   CoTAC 用视频码流的帧比特数决定何时采样，再用纹理与运动向量辅助筛选视觉 token、按类型压缩 KV 缓存，在不训练的情况下让 Qwen3-VL-8B 以 6,000 个缓存 token 在 StreamingBench 和 OVO-Bench 上分别达到 81.96% 和 62.32%。

**[Motion Prior Conditioning for Visual Trajectory Forecasting](motion_prior_conditioning_for_visual_trajectory_forecasting.md)**

:   MPC 用初始图像和当前可用的点运动估计空间先验，在每一步按各点所在位置取样并调制点特征，使同数据同骨干下的三个视频基准均取得更低的 Best-5 轨迹误差。

**[Unpaired Video-to-Point-Cloud Action Recognition via Topology-Guided Relational Alignment](unpaired_video-to-point-cloud_action_recognition_via_topology-guided_relational_.md)**

:   Topo-RA 用同标签但未配对的 RGB 视频教点云分类器对齐动作类别间的相似关系，推理只需点云，并在三个数据集的 8 帧和 16 帧设置下均超过同骨干的 UML 基线。
