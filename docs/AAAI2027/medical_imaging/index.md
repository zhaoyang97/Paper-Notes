---
title: >-
  AAAI2027 医学图像论文汇总 · 5篇论文解读
description: >-
  5篇AAAI2027的医学图像方向论文解读，涵盖医学影像、对齐/RLHF、扩散模型、布局/合成、语义分割、少样本学习等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想。
tags:
  - "AAAI2027"
  - "医学图像"
  - "论文解读"
  - "论文笔记"
  - "医学影像"
  - "对齐/RLHF"
  - "扩散模型"
  - "布局/合成"
  - "语义分割"
  - "少样本学习"
item_list:
  - u: "a-core_an_artifact_coupling_operator_for_accelerated_brain_mri_reconstruction/"
    t: "A-CORE: An Artifact Coupling Operator for Accelerated Brain MRI Reconstruction"
  - u: "adapt_adaptive_discrepancy_alignment_for_pretraining-free_test-time_low-dose_ct_/"
    t: "ADAPT: Adaptive Discrepancy Alignment for Pretraining-Free Test-Time Low-Dose CT Restoration"
  - u: "cross-phase-stable_prefix_anchoring_with_compensatory_suffix_diffusion_for_time-/"
    t: "Cross-Phase-Stable Prefix Anchoring with Compensatory Suffix Diffusion for Time-Conditioned DCE-MRI Synthesis"
  - u: "piad_prior-internalized_adaptive_decomposition_of_motion-semantic_layers_in_x-ra/"
    t: "PIAD: Prior-Internalized Adaptive Decomposition of Motion-Semantic Layers in X-ray Coronary Angiography Videos"
  - u: "sci_style_confounder_intervention_for_cross-domain_few-shot_medical_image_segmen/"
    t: "SCI: Style Confounder Intervention for Cross-Domain Few-Shot Medical Image Segmentation"
item_total: 5
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🏥 医学图像

**🤖 AAAI2027** · **5** 篇论文解读

📌 **同领域跨会议浏览：** [🎞️ ECCV2026 (14)](../../ECCV2026/medical_imaging/index.md) · [📷 CVPR2026 (172)](../../CVPR2026/medical_imaging/index.md) · [🔬 ICLR2026 (86)](../../ICLR2026/medical_imaging/index.md) · [🧪 ICML2026 (28)](../../ICML2026/medical_imaging/index.md) · [🤖 AAAI2026 (75)](../../AAAI2026/medical_imaging/index.md) · [🧠 NeurIPS2025 (77)](../../NeurIPS2025/medical_imaging/index.md)

🔥 **高频主题：** 医学影像 ×5

**[A-CORE: An Artifact Coupling Operator for Accelerated Brain MRI Reconstruction](a-core_an_artifact_coupling_operator_for_accelerated_brain_mri_reconstruction.md)**

:   A-CORE 用局部与全局分支协同修正脑 MRI 欠采样伪影，并在两次重建读出之间回注已采集数据，在未见过的 UKB-T1 20× 加速下达到 35.11 dB。

**[ADAPT: Adaptive Discrepancy Alignment for Pretraining-Free Test-Time Low-Dose CT Restoration](adapt_adaptive_discrepancy_alignment_for_pretraining-free_test-time_low-dose_ct_.md)**

:   ADAPT 不依赖预训练，用相邻低剂量 CT 切片的对齐残差同时修正配准和调节去噪监督；在 AAPM-Mayo 上逐片迁移双网络权重后达到 37.76 dB，固定 32 次更新时则以每个后续切片 0.47 秒达到 36.63 dB。

**[Cross-Phase-Stable Prefix Anchoring with Compensatory Suffix Diffusion for Time-Conditioned DCE-MRI Synthesis](cross-phase-stable_prefix_anchoring_with_compensatory_suffix_diffusion_for_time-.md)**

:   本文从增强前乳腺 MRI 继承固定的粗尺度潜表示，只用扩散模型预测查询时间对应的补偿后缀，在 Duke 留出集的五项指标中四项领先，并在未做适配的 I-SPY2 外部测试中五项领先。

**[PIAD: Prior-Internalized Adaptive Decomposition of Motion-Semantic Layers in X-ray Coronary Angiography Videos](piad_prior-internalized_adaptive_decomposition_of_motion-semantic_layers_in_x-ra.md)**

:   PIAD 按运动机制分解 X 射线冠脉造影视频，以血管先验和可学习的网络宽度约束逐视频拟合；在 XACV 上，SSCVS 处理背景抑制后的影像时，clDice 从 74.15% 提高到 76.86%。

**[SCI: Style Confounder Intervention for Cross-Domain Few-Shot Medical Image Segmentation](sci_style_confounder_intervention_for_cross-domain_few-shot_medical_image_segmen.md)**

:   SCI 用浅层风格混杂库、特征级风格干预和因果表征对齐减少医学图像分割对成像外观的依赖，在从 AMOS-CT 迁移到三个目标数据集的 1-way 1-shot 评测中，将数据集级 Dice 提高了 2.02–4.36 个百分点（相对表 1 各目标域的最强对照）。
