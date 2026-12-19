---
title: >-
  ICCV2025 因果推理论文汇总 · 2篇论文解读
description: >-
  2篇ICCV2025的因果推理方向论文解读，涵盖布局/合成、推理等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICCV2025"
  - "因果推理"
  - "论文解读"
  - "论文笔记"
  - "布局/合成"
  - "推理"
item_list:
  - u: "social_debiasing_for_fair_multi-modal_llms/"
    t: "Social Debiasing for Fair Multi-modal LLMs"
  - u: "a_visual_leap_in_clip_compositionality_reasoning_through_gen/"
    t: "A Visual Leap in CLIP Compositionality Reasoning through Generation of Counterfactual Sets"
item_total: 2
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🔗 因果推理

**📹 ICCV2025** · **2** 篇论文解读

📌 **同领域跨会议浏览：** [📷 CVPR2026 (4)](../../CVPR2026/causal_inference/index.md) · [🔬 ICLR2026 (63)](../../ICLR2026/causal_inference/index.md) · [💬 ACL2026 (7)](../../ACL2026/causal_inference/index.md) · [🧪 ICML2026 (19)](../../ICML2026/causal_inference/index.md) · [🤖 AAAI2026 (7)](../../AAAI2026/causal_inference/index.md) · [🧠 NeurIPS2025 (20)](../../NeurIPS2025/causal_inference/index.md)

**[Social Debiasing for Fair Multi-modal LLMs](social_debiasing_for_fair_multi-modal_llms.md)**

:   本文构建了包含 18 种社会概念的大规模反事实数据集 CMSC，并提出反刻板印象去偏策略 ASD（含偏差感知数据重采样 + Social Fairness Loss），在四种 MLLM 架构上有效降低了社会偏见，同时几乎不损害通用多模态能力。

**[A Visual Leap in CLIP Compositionality Reasoning through Generation of Counterfactual Sets](a_visual_leap_in_clip_compositionality_reasoning_through_gen.md)**

:   提出基于block-based diffusion的反事实图文对自动生成方法，将图像实体视为"拼图块"进行独立生成与组装，配合集合内/集合间双层损失函数微调CLIP（LoRA），在ARO、Winoground、sDCI等多个组合推理benchmark上以10K-300K合成数据超越使用3M手标数据的SOTA方法。
