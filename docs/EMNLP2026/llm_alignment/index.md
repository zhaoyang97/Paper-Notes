---
title: >-
  EMNLP2026 对齐与后训练论文汇总 · 1篇论文解读
description: >-
  1篇EMNLP2026的对齐与后训练方向论文解读，收录 PAPO等。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "EMNLP2026"
  - "对齐与后训练"
  - "论文解读"
  - "论文笔记"
item_list:
  - u: "papo_stabilizing_rubric_integration_training_via_decoupled_advantage_normalizati/"
    t: "PAPO: Stabilizing Rubric Integration Training via Decoupled Advantage Normalization"
item_total: 1
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# ⚖️ 对齐与后训练

**💬 EMNLP2026** · **1** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (12)](../../ICLR2027/llm_alignment/index.md) · [🧠 NeurIPS2026 (16)](../../NeurIPS2026/llm_alignment/index.md) · [📷 CVPR2026 (12)](../../CVPR2026/llm_alignment/index.md) · [🔬 ICLR2026 (102)](../../ICLR2026/llm_alignment/index.md) · [💬 ACL2026 (38)](../../ACL2026/llm_alignment/index.md) · [🧪 ICML2026 (37)](../../ICML2026/llm_alignment/index.md)

**[PAPO: Stabilizing Rubric Integration Training via Decoupled Advantage Normalization](papo_stabilizing_rubric_integration_training_via_decoupled_advantage_normalizati.md)**

:   针对基于结果奖励（ORM）的 GRPO 训练在推理后期出现的信号耗尽与质量不可分问题，以及直接引入评判标准过程奖励（PRM）带来的严重长度作弊与精度崩溃，本文提出 PAPO，在优势层将全样本二值结果优势与仅在正确子集内归一化的过程优势解耦相加，彻底阻断了错误样本利用评判标准套利的作弊路径，并在全对样本组中持续提供有效梯度，在 5 种模型配置和 6 大基准上均取得显著提升。
