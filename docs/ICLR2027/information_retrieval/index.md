---
title: >-
  ICLR2027 信息检索/RAG论文汇总 · 2篇论文解读
description: >-
  2篇ICLR2027的信息检索/RAG 方向论文解读，涵盖 RAG等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "信息检索/RAG"
  - "论文解读"
  - "论文笔记"
  - "RAG"
item_list:
  - u: "lean_finder_v2_semantic_search_for_mathlib_that_disambiguates_user_queries/"
    t: "Lean Finder V2: Semantic Search for Mathlib That Disambiguates User Queries"
  - u: "spark_adaptive_parametric_knowledge_participation_for_faithful_retrieval-augment/"
    t: "SPARK: Adaptive Parametric Knowledge Participation for Faithful Retrieval-Augmented Generation"
item_total: 2
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🔍 信息检索/RAG

**🔬 ICLR2027** · **2** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (10)](../../AAAI2027/information_retrieval/index.md) · [🧠 NeurIPS2026 (25)](../../NeurIPS2026/information_retrieval/index.md) · [💬 EMNLP2026 (87)](../../EMNLP2026/information_retrieval/index.md) · [🎞️ ECCV2026 (8)](../../ECCV2026/information_retrieval/index.md) · [🔬 ICLR2026 (81)](../../ICLR2026/information_retrieval/index.md) · [💬 ACL2026 (73)](../../ACL2026/information_retrieval/index.md)

**[Lean Finder V2: Semantic Search for Mathlib That Disambiguates User Queries](lean_finder_v2_semantic_search_for_mathlib_that_disambiguates_user_queries.md)**

:   本文提出面向 Lean 4 Mathlib 的语义检索框架 Lean Finder V2，通过检索器引导的对抗强化学习生成 60 万+ 条带标注的简短歧义查询，并在模型侧对比微调与输入侧 GEPA 查询重写提示优化两个层面协同消歧，在 MathlibQR 上将 Recall@10 相对此前最佳语义搜索引擎提升 14%，并把 Claude Code 在 FATE-H 上的定理证明通过率提升至 39.3%。

**[SPARK: Adaptive Parametric Knowledge Participation for Faithful Retrieval-Augmented Generation](spark_adaptive_parametric_knowledge_participation_for_faithful_retrieval-augment.md)**

:   SPARK 冻结大语言模型骨干参数，仅引入不到 0.01% 的逐层前馈网络（FFN）参与度门控参数，并通过基于忠实度奖励的 GRPO 强化学习动态衰减或放大参数化知识贡献，在 MRQA 基准上相对最强基线最高提升 3.49% F1，同时几乎不损失 MMLU 通用能力。
