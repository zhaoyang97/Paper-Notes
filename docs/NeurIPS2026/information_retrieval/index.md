---
title: >-
  NeurIPS2026 信息检索/RAG论文汇总 · 5篇论文解读
description: >-
  5篇NeurIPS2026的信息检索/RAG 方向论文解读，收录 LeanSearch v2、Diagnosing and Repairing Citat、Semantic Search over 9 Million等。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想。
tags:
  - "NeurIPS2026"
  - "信息检索/RAG"
  - "论文解读"
  - "论文笔记"
item_list:
  - u: "leansearch_v2_global_premise_retrieval_for_lean_4_theorem_proving/"
    t: "LeanSearch v2: Global Premise Retrieval for Lean 4 Theorem Proving"
  - u: "diagnosing_and_repairing_citation_failures_in_generative_engine_optimization/"
    t: "Diagnosing and Repairing Citation Failures in Generative Engine Optimization"
  - u: "semantic_search_over_9_million_mathematical_theorems/"
    t: "Semantic Search over 9 Million Mathematical Theorems"
  - u: "gisa_a_benchmark_for_general_information_seeking_assistant/"
    t: "GISA: A Benchmark for General Information Seeking Assistant"
  - u: "from_topology_to_retrieval_decoding_embedding_spaces_with_unified_signatures/"
    t: "From Topology to Retrieval: Decoding Embedding Spaces with Unified Signatures"
item_total: 5
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🔍 信息检索/RAG

**🧠 NeurIPS2026** · **5** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (2)](../../ICLR2027/information_retrieval/index.md) · [🤖 AAAI2027 (10)](../../AAAI2027/information_retrieval/index.md) · [💬 EMNLP2026 (9)](../../EMNLP2026/information_retrieval/index.md) · [🎞️ ECCV2026 (2)](../../ECCV2026/information_retrieval/index.md) · [🔬 ICLR2026 (81)](../../ICLR2026/information_retrieval/index.md) · [💬 ACL2026 (76)](../../ACL2026/information_retrieval/index.md)

**[LeanSearch v2: Global Premise Retrieval for Lean 4 Theorem Proving](leansearch_v2_global_premise_retrieval_for_lean_4_theorem_proving.md)**

:   针对 Lean 4 形式化证明中跨模块前提检索难题，提出包含标准模式（基于层次化非形式化语料与重排）与推理模式（基于草图-检索-反思循环）的 LeanSearch v2，大幅提升全局前提召回率及下游证明成功率。

**[Diagnosing and Repairing Citation Failures in Generative Engine Optimization](diagnosing_and_repairing_citation_failures_in_generative_engine_optimization.md)**

:   本文将生成式引擎优化（GEO）从通用重写转向“失败诊断与靶向修复”，提出涵盖抓取、解析与生成全链路的引用失败分类法与 AgentGEO 智能体系统，仅修改 5% 的页面内容即可实现超过 40% 的相对引用率提升。

**[Semantic Search over 9 Million Mathematical Theorems](semantic_search_over_9_million_mathematical_theorems.md)**

:   针对现有学术检索工具仅停留在论文级而无法定位具体数学命题的痛点，构建了涵盖 920 万条定理语句的最大规模非形式化数学定理库，提出利用 LLM 生成自然语言标语（slogan）表征并结合两阶段向量检索架构，在专业数学家评测集上将定理级 Hit@20 提升至 45.0%。

**[GISA: A Benchmark for General Information Seeking Assistant](gisa_a_benchmark_for_general_information_seeking_assistant.md)**

:   针对现有搜索智能体评测中“由答案逆向构题”、“缺乏纵深与广度结合”、“静态答案易受预训练污染”及“LLM打分不稳定”等痛点，提出由人类正向构建的通用信息搜索基准 GISA，涵盖四种结构化答案格式与动态实时子集，并提供完整人类真实搜索轨迹以支持过程级监督。

**[From Topology to Retrieval: Decoding Embedding Spaces with Unified Signatures](from_topology_to_retrieval_decoding_embedding_spaces_with_unified_signatures.md)**

:   本文提出统一拓扑特征（UTS），通过整合多尺度持续同调、内蕴维度、多样性、各向同性及聚类等几何描述符构建特征向量，实现了对文本嵌入空间的精细刻画，在无需标注数据下精准预测稠密检索下游性能与文档可检索性偏差，并证伪了基于模型规模的全局表征收敛假设。
