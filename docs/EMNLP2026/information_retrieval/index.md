---
title: >-
  EMNLP2026 信息检索/RAG论文汇总 · 9篇论文解读
description: >-
  9篇EMNLP2026的信息检索/RAG 方向论文解读，涵盖 RAG、推理、对话系统、推荐系统、多模态、LLM等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想。
tags:
  - "EMNLP2026"
  - "信息检索/RAG"
  - "论文解读"
  - "论文笔记"
  - "RAG"
  - "推理"
  - "对话系统"
  - "推荐系统"
  - "多模态"
  - "LLM"
item_list:
  - u: "towards_ai_assisted_research_writing_benchmarking_citation_verification_and/"
    t: "Towards AI-Assisted Research Writing: Benchmarking Citation Verification and Claim Grounding"
  - u: "authority_bias_in_conversational_search_engines_for_sensitive_to/"
    t: "Authority Bias in Conversational Search Engines for Academic Paper Recommendation"
  - u: "concise_and_sufficient_sub_sentence_citations_for_retrieval_augmented_generat/"
    t: "Concise and Sufficient Sub-Sentence Citations for Retrieval-Augmented Generation"
  - u: "core_t_coherent_retrieval_of_tables_for_text_to_sql/"
    t: "CORE-T: COherent REtrieval of Tables for Text-to-SQL"
  - u: "evirank_structured_relevance_evidence_for_multimodal_image_re_ranking/"
    t: "EviRank: Structured Relevance Evidence for Multimodal Image Re-ranking"
  - u: "from_sufficiency_to_reflection_reinforcement_guided_thinking_quality_in_retrieva/"
    t: "From Sufficiency to Reflection: Reinforcement-Guided Thinking Quality in Retrieval-Augmented Reasoning for LLMs"
  - u: "repair_resolving_long_tail_confusion_in_scientific_retrievers_/"
    t: "REPAIR: Resolving Long-Tail Confusion in Scientific Retrievers via Fact-Verified Iterative Refinement"
  - u: "the_magnitude_mirage_rethinking_confidence_for_reasoning_intensive_retrieval/"
    t: "The Magnitude Mirage: Rethinking Confidence for Reasoning-Intensive Retrieval"
  - u: "understanding_reliability_in_llm_based_human_behavior_simulation/"
    t: "Understanding Reliability in LLM-based Human Behavior Simulation"
item_total: 9
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🔍 信息检索/RAG

**💬 EMNLP2026** · **9** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (2)](../../ICLR2027/information_retrieval/index.md) · [🤖 AAAI2027 (10)](../../AAAI2027/information_retrieval/index.md) · [🧠 NeurIPS2026 (5)](../../NeurIPS2026/information_retrieval/index.md) · [🎞️ ECCV2026 (2)](../../ECCV2026/information_retrieval/index.md) · [🔬 ICLR2026 (81)](../../ICLR2026/information_retrieval/index.md) · [💬 ACL2026 (76)](../../ACL2026/information_retrieval/index.md)

🔥 **高频主题：** RAG ×2 · 推理 ×2

**[Towards AI-Assisted Research Writing: Benchmarking Citation Verification and Claim Grounding](towards_ai_assisted_research_writing_benchmarking_citation_verification_and.md)**

:   本文构建了首个面向大语言模型科学引言生成（SciIG）的大规模基准数据集与评估框架，提出覆盖 3,900 篇顶会论文端到端数据流水线与 30 项多维度指标，揭示了当前前沿模型在多源文献引证、叙事连贯性与事实溯源上的真实边界。

**[Authority Bias in Conversational Search Engines for Academic Paper Recommendation](authority_bias_in_conversational_search_engines_for_sensitive_to.md)**

:   本文提出首个针对大语言模型对话式学术论文推荐的受控反事实因果审计框架，在冻结标题与摘要的前提下操纵多维权威元数据，揭示出高达 39.2% 的推荐决策受声望驱动发生翻转，且证实顶会声望主导偏见、前沿模型在温和去偏提示下发生反噬并存在显著的“言行差距”。

**[Concise and Sufficient Sub-Sentence Citations for Retrieval-Augmented Generation](concise_and_sufficient_sub_sentence_citations_for_retrieval_augmented_generat.md)**

:   针对现有检索增强生成系统段落/句子级引用冗长或缺失前置主语导致用户核查负担重的问题，提出子句级精准引用标准并构建双重标注基准，通过“规则校验+打分器过滤”生成高质量合成数据配合两阶段微调，在保持极低阅读长度的同时显著提升了引用的精准度与自包含性。

**[CORE-T: COherent REtrieval of Tables for Text-to-SQL](core_t_coherent_retrieval_of_tables_for_text_to_sql.md)**

:   针对真实跨数据库多表 Text-to-SQL 中稠密检索存在高干扰且破坏连接路径的瓶颈，CORE-T 提出了离线意图富化与键值约束兼容性缓存机制，在线通过单次大模型连贯子集选择与两阶段加性调整，在显著压缩候选表规模与大模型 Token 消耗的同时大幅提升多表 SQL 执行准确率。

**[EviRank: Structured Relevance Evidence for Multimodal Image Re-ranking](evirank_structured_relevance_evidence_for_multimodal_image_re_ranking.md)**

:   针对多模态图像重排序中黑盒嵌入表征模糊与自由形式思维链易遗漏/幻觉细粒度约束的瓶颈，EviRank将查询显式解析为包含实体、属性、动作、关系、场景与细节等六大语义槽位的正/反/忽略三元证据包，结合确定性评分准则与列表级精排实现免训练重排，并支持蒸馏出高效学生重排器。

**[From Sufficiency to Reflection: Reinforcement-Guided Thinking Quality in Retrieval-Augmented Reasoning for LLMs](from_sufficiency_to_reflection_reinforcement_guided_thinking_quality_in_retrieva.md)**

:   本文针对检索增强推理（RAG Reasoning）中强化学习仅依靠最终结果奖励导致推理链逻辑缺陷、过早停止检索及答案不一致等核心问题，提出了融合“思考-检索-反思”范式与多维过程奖励（充分性、思维质量、反思奖励）的 TIRESRAG-R1 框架，在 3B 基础模型上取得显著性能提升并有效避免训练崩溃。

**[REPAIR: Resolving Long-Tail Confusion in Scientific Retrievers via Fact-Verified Iterative Refinement](repair_resolving_long_tail_confusion_in_scientific_retrievers_.md)**

:   针对科学检索中长尾实体极端稀疏与事实高度敏感导致的结构性幻觉，REPAIR 提出自诊断低间隔查询、外部权威 API 事实扩展与模型感知难负例区分的三阶段自演化框架，仅用 4M 事实校验数据在九项材料与生物医学基准上全面超越 19 个强基线。

**[The Magnitude Mirage: Rethinking Confidence for Reasoning-Intensive Retrieval](the_magnitude_mirage_rethinking_confidence_for_reasoning_intensive_retrieval.md)**

:   论文揭示了生产级 RAG 系统中基于相似度绝对分值阈值进行拒答的普遍做法在复杂推理场景下会发生系统性崩溃（“幅值幻象”），并证明利用免推理、免重训的零成本 Top-$k$ 分数分布指标（如 Score Gap 与 LSMV）能有效恢复检索置信度校准，在 BRIGHT 基准 10% 覆盖率下使端到端下游生成准确率平均提升 8.3 个百分点。

**[Understanding Reliability in LLM-based Human Behavior Simulation](understanding_reliability_in_llm_based_human_behavior_simulation.md)**

:   提出了三层生成解耦评估框架 ReliMap，从模型容量、画像完备度与群体覆盖度三维系统审计人类行为模拟，揭示了个体准确率与群体分布对齐解耦以及覆盖度仅降方差不减系统性偏差等关键可靠性规律。
