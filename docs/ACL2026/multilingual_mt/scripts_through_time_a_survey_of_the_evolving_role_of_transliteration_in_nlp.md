---
title: >-
  [论文解读] Scripts Through Time: A Survey of the Evolving Role of Transliteration in NLP
description: >-
  [ACL 2026 Findings][多语言/翻译][音译] 本文系统综述了音译（transliteration）在跨语言 NLP 中的演变角色，提出五大动机分类（命名实体/OOV处理、代码混合、跨文字相似性利用、英语中心迁移、统一预处理），比较了六种整合方式的优劣，并在现代 LLM 语境下讨论了音译是否仍然必要。
tags:
  - "ACL 2026 Findings"
  - "多语言/翻译"
  - "音译"
  - "跨文字迁移"
  - "罗马化"
  - "脚本壁垒"
  - "多语言语言模型"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2026/multilingual_mt/scripts_through_time_a_survey_of_the_evolving_role_of_transliteration_in_nlp/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2026/multilingual_mt/scripts_through_time_a_survey_of_the_evolving_role_of_transliteration_in_nlp/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Scripts Through Time: A Survey of the Evolving Role of Transliteration in NLP

**会议**: ACL 2026 Findings  
**arXiv**: [2604.18722](https://arxiv.org/abs/2604.18722)  
**代码**: 无  
**领域**: 推荐系统  
**关键词**: 音译, 跨文字迁移, 罗马化, 脚本壁垒, 多语言语言模型  
**网页版**: [https://papernotes.org/ACL2026/multilingual_mt/scripts_through_time_a_survey_of_the_evolving_role_of_transliteration_in_nlp/](https://papernotes.org/ACL2026/multilingual_mt/scripts_through_time_a_survey_of_the_evolving_role_of_transliteration_in_nlp/)  

## 一句话总结

本文系统综述了音译（transliteration）在跨语言 NLP 中的演变角色，提出五大动机分类（命名实体/OOV处理、代码混合、跨文字相似性利用、英语中心迁移、统一预处理），比较了六种整合方式的优劣，并在现代 LLM 语境下讨论了音译是否仍然必要。

## 研究背景与动机

**领域现状**：跨语言迁移是多语言 NLP 的核心驱动力，但"脚本壁垒"——不同书写系统之间缺乏词汇重叠——严重阻碍了语言间的知识迁移。音译作为将一种书写系统转换为另一种的技术，已成为缓解跨脚本不兼容性的实用方案。

**现有痛点**：(1) 音译研究分散在不同动机和方法论之间，缺乏统一的分类框架；(2) 何时音译有益、何时有害（如中文等表意文字转拉丁化会丢失语义信息）尚无系统性总结；(3) 在 LLM 时代，大规模预训练是否已经使音译变得不必要需要重新审视。

**核心矛盾**：音译通过增加词汇重叠来促进迁移，但同时可能丢失语义、语态等重要信息。需要明确在什么条件下音译利大于弊。

**本文目标**：提供一个全面的分类框架，指导研究者根据语言、任务和资源条件选择最适合的音译策略。

**切入角度**：按动机（why）和方法（how）两个维度构建分类体系，追溯从统计MT时代到LLM时代的技术演变。

**核心 idea**：音译不仅是一种预处理技术，更是连接不同书写系统间知识迁移的桥梁。其有效性取决于语言亲缘性、脚本类型和下游任务的交互作用。

## 方法详解

### 整体框架

综述覆盖 50+ 篇论文，按以下结构组织：(1) 五大动机分类——为什么使用音译；(2) 六种整合方式——如何将音译融入NLP流水线；(3) 条件分析——何时音译有益；(4) LLM 时代的定位——现代大模型是否需要音译。

### 关键设计

**1. 五大动机分类体系：按"为什么用音译"而非方法或任务来组织文献**

以往综述大多按方法或下游任务切分，结果是同一种音译技术散落在各处，看不出它在领域里角色的演变。本文改以动机为轴，归出五类：命名实体与 OOV 处理（最早期的应用，把外来人名地名转写过来）、代码混合文本处理（同一句里多脚本混用时先统一书写系统）、跨脚本语言相似性利用（印地语/乌尔都语这种亲缘语言却用不同脚本书写时，转写后能对齐）、英语中心迁移（借英语为中心的预训练模型做跳板）、统一预处理（把多语言统一成一种脚本以压缩词表）。这五类大致也是一条时间线，串起来正好揭示了音译从"哪里不通就补哪里"的修补手段，逐渐变成预处理流水线里的系统设计选择。

**2. 六种整合方式的比较：从"怎么把音译塞进流水线"给出可查表的选型**

光知道为什么用还不够，实践者更关心怎么接进现有系统。本文把整合方式排成从激进到保守的六档：完全替换为音译语料、音译增强（保留原文再追加音译版本）、词汇表增强、嵌入层拼接/融合、提示策略（在 ICL 上下文里加音译）、以及多编码器/多集成架构。它们在实现复杂度、效果上限和适用条件上差异极大——直接整体替换往往最简单也可能最有效，但同时风险最高（表意文字一替换就丢语义），而音译增强这类"原文+音译"双语料的做法更稳，是更安全的默认选项。

**3. LLM 时代的重新审视：反驳"大模型已经让音译多余"的直觉**

一个自然的怀疑是：大规模预训练之后，音译是不是已经没必要了？本文给出三条反例说明瓶颈仍在。其一，tokenizer 对低资源脚本的覆盖依旧很差，一个词常被切成 10+ 个 token，碎片化严重；其二，把低资源语言罗马化能把 token 数压下 2–5 倍，直接改善推理效率和成本；其三，对那些训练数据极少的脚本，音译至今仍是最实用的接入方案。结论是别陷入"LLM 解决一切"的误解——tokenization 瓶颈在多语言 LLM 里并没有消失，音译反而获得了新的、面向效率的存在理由。

### 损失函数 / 训练策略

综述论文，不涉及训练。

## 实验关键数据

### 主实验

综述不包含自身实验，但总结了以下关键发现：

| 条件 | 音译效果 | 原因 |
|------|---------|------|
| 相关语言+不同脚本 | 强正面 | 最大化词汇重叠增益 |
| 表意文字（中文等） | 负面 | 音译丢失语义信息 |
| 代码混合文本 | 正面 | 统一脚本减少分布不匹配 |
| LLM tokenizer 覆盖差 | 正面 | 减少 token 碎片化 |

### 关键发现

- 音译最有效的场景是相关语言使用不同脚本（如天城文印地语→拉丁化后与乌尔都语对齐）
- 罗马化在 LLM 推理效率方面有实际价值——将低资源语言罗马化可减少 token 数量 2-5 倍
- 音译的主要风险是信息丢失——尤其是声调语言和表意文字
- 音译+原始文本的双语料增强通常比纯替换更安全

## 亮点与洞察

- 按动机的时间演变组织综述是一个有启发性的视角——从"补丁"到"系统设计"的演变揭示了领域的成熟过程
- 关于 LLM 时代音译仍然必要的论证非常有说服力——tokenization 瓶颈是一个容易被忽视但影响实际的问题
- 具体的实践建议是综述的重要价值——研究者可以直接根据语言、任务和资源条件查表选策略

## 局限与展望

- 综述范围侧重于罗马化/拉丁化，非拉丁目标脚本的讨论较少
- 对音译质量（工具选择、错误影响）的讨论不够深入
- 缺少定量的 meta-analysis

## 相关工作与启发

- **vs 多语言预训练综述**: 关注模型架构和训练策略，本文关注数据/输入层面的音译干预
- **vs 代码混合综述**: 覆盖代码混合的完整现象，本文聚焦跨脚本转换这一正交维度

## 评分

- 新颖性: ⭐⭐⭐ 综述本身的组织框架有价值，但不涉及新方法
- 实验充分度: ⭐⭐⭐ 综述论文无自身实验
- 写作质量: ⭐⭐⭐⭐ 分类体系清晰，表格总结有用
- 价值: ⭐⭐⭐⭐ 对多语言NLP研究者有实用参考价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] BhashaSutra: A Task-Centric Unified Survey of Indian NLP Datasets, Corpora, and Resources](bhashasutra_a_task-centric_unified_survey_of_indian_nlp_datasets_corpora_and_res.md)
- [\[ACL 2026\] SERM: Self-Evolving Relevance Model with Agent-Driven Learning from Massive Query Streams](serm_self-evolving_relevance_model_with_agent-driven_learning_from_massive_query.md)
- [\[AAAI 2026\] NADIR: Differential Attention Flow for Non-Autoregressive Transliteration in Indic Languages](../../AAAI2026/multilingual_mt/nadir_differential_attention_flow_for_non-autoregressive_transliteration_in_indi.md)
- [\[ACL 2026\] SteerEval: Inference-time Interventions Strengthen Multilingual Generalization in Neural Summarization Metrics](steereval_inference-time_interventions_strengthen_multilingual_generalization_in.md)
- [\[ACL 2026\] Why Low-Resource NLP Needs More Than Cross-Lingual Transfer: Lessons Learned from Luxembourgish](why_low-resource_nlp_needs_more_than_cross-lingual_transfer_lessons_learned_from.md)

</div>

<!-- RELATED:END -->
