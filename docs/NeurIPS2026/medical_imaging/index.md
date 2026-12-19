---
title: >-
  NeurIPS2026 医学图像论文汇总 · 7篇论文解读
description: >-
  7篇NeurIPS2026的医学图像方向论文解读，涵盖医学影像、人脸/视线、动态场景、多模态、布局/合成等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2026"
  - "医学图像"
  - "论文解读"
  - "论文笔记"
  - "医学影像"
  - "人脸/视线"
  - "动态场景"
  - "多模态"
  - "布局/合成"
item_list:
  - u: "brainworld_a_structural_prior_conditioned_generative_model_for_whole_brain_4d_fm/"
    t: "BrainWorld: A Structural-Prior-Conditioned Generative Model for Whole-Brain 4D fMRI Dynamics"
  - u: "u-bench_a_comprehensive_understanding_of_u-net_through_100-variant_benchmarking/"
    t: "U-Bench: A Comprehensive Understanding of U-Net through 100-Variant Benchmarking"
  - u: "neuroatlas_benchmarking_foundation_models_for_clinical_eeg_and_brain-computer_in/"
    t: "NeuroAtlas: Benchmarking Foundation Models for Clinical EEG and Brain-Computer Interfaces"
  - u: "aligning_llms_with_biomedical_knowledge_using_balanced_fine-tuning/"
    t: "Aligning LLMs with Biomedical Knowledge using Balanced Fine-Tuning"
  - u: "leaf_language-eeg_aligned_foundation_model_for_brain-computer_interfaces/"
    t: "LEAF: Language-EEG Aligned Foundation Model for Brain-Computer Interfaces"
  - u: "mirage_adaptive_multimodal_gating_for_whole_brain_fmri_encoding/"
    t: "MIRAGE: Adaptive Multimodal Gating for Whole-Brain fMRI Encoding"
  - u: "xdecomposer_learning_prior-free_set_decomposition_for_multiphase_x-ray_diffracti/"
    t: "XDecomposer: Learning Prior-Free Set Decomposition for Multiphase X-ray Diffraction"
item_total: 7
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🏥 医学图像

**🧠 NeurIPS2026** · **7** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (4)](../../ICLR2027/medical_imaging/index.md) · [🤖 AAAI2027 (5)](../../AAAI2027/medical_imaging/index.md) · [💬 EMNLP2026 (1)](../../EMNLP2026/medical_imaging/index.md) · [🎞️ ECCV2026 (14)](../../ECCV2026/medical_imaging/index.md) · [📷 CVPR2026 (181)](../../CVPR2026/medical_imaging/index.md) · [🔬 ICLR2026 (86)](../../ICLR2026/medical_imaging/index.md)

🔥 **高频主题：** 医学影像 ×3 · 人脸/视线 ×2

**[BrainWorld: A Structural-Prior-Conditioned Generative Model for Whole-Brain 4D fMRI Dynamics](brainworld_a_structural_prior_conditioned_generative_model_for_whole_brain_4d_fm.md)**

:   BrainWorld 将 4D 全脑 fMRI 动态序列生成形式化为结构先验条件引导的时空生成扩散任务，利用冻结的 sMRI 编码作为解耦的解剖背景，在两阶段潜空间扩散架构下实现 400 帧自回归推演，并评估脑区级预测表现与下游表征迁移。

**[U-Bench: A Comprehensive Understanding of U-Net through 100-Variant Benchmarking](u-bench_a_comprehensive_understanding_of_u-net_through_100-variant_benchmarking.md)**

:   针对医学图像分割领域十年来U-Net变体激增但缺乏系统评测的问题，U-Bench在10大模态28个数据集上评测了100种U-Net变体，提出了兼顾分割精度与推理效率的统一评价指标U-Score，并通过统计检验与Advisor智能体揭示了当前变体在域内改进上的瓶颈及临床选型规律。

**[NeuroAtlas: Benchmarking Foundation Models for Clinical EEG and Brain-Computer Interfaces](neuroatlas_benchmarking_foundation_models_for_clinical_eeg_and_brain-computer_in.md)**

:   NeuroAtlas 构建了涵盖 42 个数据集与约 26 万小时脑电记录的临床 EEG 与脑机接口综合基准，在统一冻结特征线性探测框架下评测 20 种代表性模型，揭示出脑电专用大模型相较通用时序大模型优势微弱、受非神经伪影严重干扰以及常规机器学习指标与临床真实效用脱节等核心瓶颈。

**[Aligning LLMs with Biomedical Knowledge using Balanced Fine-Tuning](aligning_llms_with_biomedical_knowledge_using_balanced_fine-tuning.md)**

:   针对生物医学文本中密集低置信度区间富集关键实体与因果链的特有不确定性结构，本文提出双尺度平衡微调（BFT），通过局部组归一化 token 重加权与序列级极值困难样本调度，在保持训练稳定性的同时充分保留领域知识，为下游稀疏奖励强化学习与生物表征构建提供了强鲁棒初始化。

**[LEAF: Language-EEG Aligned Foundation Model for Brain-Computer Interfaces](leaf_language-eeg_aligned_foundation_model_for_brain-computer_interfaces.md)**

:   LEAF 提出了一种面向脑机接口的语言-脑电对齐基础模型，通过自监督谱时空联合重构（STR）捕捉频带与双向/因果时序动力学，并借助指令条件 Q-Former（IQF）引入任务提示词与文本原型语义对齐，在 16 个跨范式 BCI 数据集上全面刷新 SOTA。

**[MIRAGE: Adaptive Multimodal Gating for Whole-Brain fMRI Encoding](mirage_adaptive_multimodal_gating_for_whole_brain_fmri_encoding.md)**

:   提出全脑 fMRI 神经编码框架 MIRAGE，利用冻结的多模态基础模型 Qwen3-Omni 提取原生融合特征，并通过可学习隐式查询跨注意力门控自适应聚合各模态层级表征，结合时序 Transformer 编码器显著刷新 Algonauts 2025 全脑预测与分布外泛化 SOTA。

**[XDecomposer: Learning Prior-Free Set Decomposition for Multiphase X-ray Diffraction](xdecomposer_learning_prior-free_set_decomposition_for_multiphase_x-ray_diffracti.md)**

:   针对真实材料合成中多相粉末X射线衍射（PXRD）严重峰重叠与未知组分难题，XDecomposer将多相分析建模为集合预测盲源分离任务，通过自监督全局预训练、相位查询引导调制与物理一致性连续掩码重构，无需任何候选相先验即可一阶段解耦单相信号与组分比例。
