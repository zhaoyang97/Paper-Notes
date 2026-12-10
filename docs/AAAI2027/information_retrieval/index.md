---
title: >-
  AAAI2027 信息检索/RAG论文汇总 · 10篇论文解读
description: >-
  10篇AAAI2027的信息检索/RAG 方向论文解读，涵盖 RAG、LLM、扩散模型等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "信息检索/RAG"
  - "论文解读"
  - "论文笔记"
  - "RAG"
  - "LLM"
  - "扩散模型"
item_list:
  - u: "beyond_pointwise_learning_global_ranking_preferences_for_efficient_llm_reranking/"
    t: "Beyond Pointwise: Learning Global Ranking Preferences for Efficient LLM Reranking"
  - u: "chunkingvdr_bridging_page-level_and_token-level_visual_document_retrieval_with_s/"
    t: "ChunkingVDR: Bridging Page-Level and Token-Level Visual Document Retrieval with Structured Page Chunks"
  - u: "does_more_retrieved_evidence_help_visual_retrieval-augmented_generation_with_dif/"
    t: "Does More Retrieved Evidence Help Visual Retrieval-Augmented Generation with Diffusion Language Models?"
  - u: "efficient_yet_effective_visual_document_retrieval_via_plug-and-play_reconstructi/"
    t: "Efficient yet Effective: Visual Document Retrieval via Plug-and-Play Reconstructive Late Interaction"
  - u: "local-to-global_sentence-level_graph_reranking_for_scientific_synthesis/"
    t: "Local-to-Global Sentence-Level Graph Reranking for Scientific Synthesis"
  - u: "pera_polarity-aware_example_retrieval-augmented_framework_for_peer_review_rebutt/"
    t: "PERA: Polarity-Aware Example Retrieval-Augmented Framework for Peer Review Rebuttal Generation"
  - u: "qs-graph_query-shot_augmentation_and_graph_hyperlink_expansion_for_large-scale_t/"
    t: "QS-Graph: Query-Shot Augmentation and Graph Hyperlink Expansion for Large-Scale Tool Retrieval"
  - u: "reranking_misses_the_bridge_diagnosing_multi-hop_rag_failures_with_grounded-brid/"
    t: "Reranking Misses the Bridge: Diagnosing Multi-Hop RAG Failures with Grounded-Bridge Reranking"
  - u: "unbind_edit_then_rebind_on_adaptive_editing_for_composed_image_retrieval/"
    t: "Unbind, Edit, Then Rebind: On Adaptive Editing for Composed Image Retrieval"
  - u: "wikisetrisk_bounded_graph-conditioned_evidence-set_retrieval_for_llm-compiled_wi/"
    t: "WikiSetRisk: Bounded Graph-Conditioned Evidence-Set Retrieval for LLM-Compiled Wikis"
item_total: 10
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🔍 信息检索/RAG

**🤖 AAAI2027** · **10** 篇论文解读

📌 **同领域跨会议浏览：** [🎞️ ECCV2026 (2)](../../ECCV2026/information_retrieval/index.md) · [🔬 ICLR2026 (81)](../../ICLR2026/information_retrieval/index.md) · [💬 ACL2026 (73)](../../ACL2026/information_retrieval/index.md) · [🧪 ICML2026 (26)](../../ICML2026/information_retrieval/index.md) · [🤖 AAAI2026 (21)](../../AAAI2026/information_retrieval/index.md) · [🧠 NeurIPS2025 (25)](../../NeurIPS2025/information_retrieval/index.md)

🔥 **高频主题：** RAG ×3 · LLM ×2

**[Beyond Pointwise: Learning Global Ranking Preferences for Efficient LLM Reranking](beyond_pointwise_learning_global_ranking_preferences_for_efficient_llm_reranking.md)**

:   GloP 在训练时用 RankNet 约束同一查询下的逐点分数差，在推理时仍独立打分，让 Qwen3-4B 在 TREC-DL 上将平均 NDCG@10 从 68.52 提升至 73.40，同时在 2019 年轨道维持 0.68 秒/查询的重排延迟。

**[ChunkingVDR: Bridging Page-Level and Token-Level Visual Document Retrieval with Structured Page Chunks](chunkingvdr_bridging_page-level_and_token-level_visual_document_retrieval_with_s.md)**

:   ChunkingVDR 用一张整页图和 14 个结构化裁剪表示每页，在 ViDoRe v3 上把 8B 页级基线的平均 NDCG@10 从 58.99 提到 61.09，同时仅使用最强词元级对手 1.99% 的嵌入存储。

**[Does More Retrieved Evidence Help Visual Retrieval-Augmented Generation with Diffusion Language Models?](does_more_retrieved_evidence_help_visual_retrieval-augmented_generation_with_dif.md)**

:   扩大检索池能提高答案页召回，但不宜把所有候选交给扩散语言模型；ECF 用空白对照下的首步答案块熵和检索顺位筛选证据，在三种模型和五个基准上比逐项最强的固定 top-k 平均高 2.62 个百分点。

**[Efficient yet Effective: Visual Document Retrieval via Plug-and-Play Reconstructive Late Interaction](efficient_yet_effective_visual_document_retrieval_via_plug-and-play_reconstructi.md)**

:   ReLI 用稀疏索引筛选文档页，再按需重建候选页的词元向量并重排序，在 ViDoRe 的八个主干与套件组合上把 nDCG@5 与无压缩基线的差距控制在 1.24 分以内。

**[Local-to-Global Sentence-Level Graph Reranking for Scientific Synthesis](local-to-global_sentence-level_graph_reranking_for_scientific_synthesis.md)**

:   LoG-Reranker 先按查询意图给候选句打分，再用跨段句图重排并补齐邻句，既提高了文献证据的排序质量，也让同一个生成器在七项科学问答与综合任务上取得更高的任务分数和引用 F1。

**[PERA: Polarity-Aware Example Retrieval-Augmented Framework for Peer Review Rebuttal Generation](pera_polarity-aware_example_retrieval-augmented_framework_for_peer_review_rebutt.md)**

:   PERA 根据历史审稿评分变化标记答辩样例，再按评分格局、论文主题和具体审稿疑问检索；用样例辅助生成的答辩在五种骨干上均提高了 BLEU，但人工评测显示其证据有效性仍明显低于真实作者回复。

**[QS-Graph: Query-Shot Augmentation and Graph Hyperlink Expansion for Large-Scale Tool Retrieval](qs-graph_query-shot_augmentation_and_graph_hyperlink_expansion_for_large-scale_t.md)**

:   QS-Graph 把查询样例和工具关系都编入离线索引，不微调嵌入模型即可在 ToolBench 的小候选预算下超过监督检索基线，并用合成样例提升 ToolRex 三个领域的检索表现。

**[Reranking Misses the Bridge: Diagnosing Multi-Hop RAG Failures with Grounded-Bridge Reranking](reranking_misses_the_bridge_diagnosing_multi-hop_rag_failures_with_grounded-brid.md)**

:   Grounded-Bridge Reranking（GBR）在固定候选池内用引用链找到桥接实体，再通过实体索引补选证据，在论文所有多跳「检索器 × 基准」组合上取得最高 recall@5。

**[Unbind, Edit, Then Rebind: On Adaptive Editing for Composed Image Retrieval](unbind_edit_then_rebind_on_adaptive_editing_for_composed_image_retrieval.md)**

:   REBIND 把参考图像的整体向量拆成潜在分量，在文本引导下选择性编辑，再合回整体空间检索，在 Fashion-IQ 和 CIRR 上报告了优于表中基线的综合召回成绩。

**[WikiSetRisk: Bounded Graph-Conditioned Evidence-Set Retrieval for LLM-Compiled Wikis](wikisetrisk_bounded_graph-conditioned_evidence-set_retrieval_for_llm-compiled_wi.md)**

:   WikiSetRisk 在读取公开 Wiki 正文之前先选出一组证据页，只在初选集合内部链接稀疏时请求一次图感知替代方案，在前瞻性 MuSiQue 评估中将页面证据完整率从 58.29% 提高到 62.86%。
