---
title: >-
  [论文解读] What is Stigma Attributed to? A Theory-Grounded, Expert-Annotated Interview Corpus for Demystifying Mental-Health Stigma
description: >-
  [ACL 2025 (Oral, SAC Highlight)][心理健康污名] 基于归因理论构建了一个专家标注的心理健康污名访谈语料库（4,141 条片段、684 名参与者），涵盖 7 种细粒度污名类型和社会文化背景信息，并以此为基准评测了多种 SOTA 神经模型在污名检测任务上的表现与挑战。 领域现状：心理健康污名是一个…
tags:
  - "ACL 2025 (Oral, SAC Highlight)"
  - "心理健康污名"
  - "语料库构建"
  - "归因理论"
  - "专家标注"
  - "文本分类"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/others/what_is_stigma_attributed_to_a_theory-grounded_expert-annotated_interview_corpus/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/others/what_is_stigma_attributed_to_a_theory-grounded_expert-annotated_interview_corpus/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# What is Stigma Attributed to? A Theory-Grounded, Expert-Annotated Interview Corpus for Demystifying Mental-Health Stigma

**会议**: ACL 2025 (Oral, SAC Highlight)  
**arXiv**: [2505.12727](https://arxiv.org/abs/2505.12727)  
**代码**: [https://github.com/HanMeng2004/Mental-Health-Stigma-Interview-Corpus](https://github.com/HanMeng2004/Mental-Health-Stigma-Interview-Corpus)  
**领域**: 其他  
**关键词**: 心理健康污名、语料库构建、归因理论、专家标注、文本分类  
**网页版**: [https://papernotes.org/ACL2025/others/what_is_stigma_attributed_to_a_theory-grounded_expert-annotated_interview_corpus/](https://papernotes.org/ACL2025/others/what_is_stigma_attributed_to_a_theory-grounded_expert-annotated_interview_corpus/)  

## 一句话总结

基于归因理论构建了一个专家标注的心理健康污名访谈语料库（4,141 条片段、684 名参与者），涵盖 7 种细粒度污名类型和社会文化背景信息，并以此为基准评测了多种 SOTA 神经模型在污名检测任务上的表现与挑战。

## 研究背景与动机

**领域现状**：心理健康污名是一个普遍的社会问题，阻碍患者寻求治疗和康复。NLP 领域已有一些尝试用计算方法检测网络文本中的污名化表达，但可用的训练数据严重不足。

**现有痛点**：现有的污名检测数据集主要来源于社交媒体帖子或合成数据，存在两个关键问题：(1) 缺乏理论基础——标注体系往往是临时定义的，没有对应成熟的心理学理论框架；(2) 数据来源单一且噪声大——社交媒体文本风格随意，缺少参与者的人口统计学背景信息，无法分析污名的社会文化成因。

**核心矛盾**：心理健康污名是一个高度复杂、细粒度的社会心理现象——同一句话可能在一种文化中被视为污名化，在另一种文化中却被视为关心。没有扎实的理论基础和专家判断，很难构建出对实际应用有帮助的检测系统。

**本文目标**：(1) 构建一个基于成熟心理学理论的、经专家标注的、包含参与者社会文化背景的污名语料库；(2) 在该语料库上评测当前 SOTA 模型的能力和局限。

**切入角度**：采用 Corrigan (2000) 的归因理论（Attribution Theory）作为理论框架，该理论将心理健康污名分为 7 个维度：责任归因（Responsibility）、社会距离（Social Distance）、愤怒（Anger）、帮助意愿（Helping）、同情（Pity）、强制隔离（Coercive Segregation）和恐惧（Fear）。通过设计结构化的人机访谈收集自然表达的污名态度。

**核心 idea**：用聊天机器人引导参与者讨论一个关于抑郁症患者的情景短文（vignette），在结构化访谈中自然地引出参与者的污名化态度，然后由心理学专家按归因理论的 7 个维度进行标注。

## 方法详解

### 整体框架

研究流程分为三个阶段：(1) 数据收集——设计聊天机器人引导 684 名参与者进行结构化访谈，收集他们对抑郁症患者的态度；(2) 专家标注——由受过培训的心理学领域标注员将访谈片段标注为 7 种污名类型之一或"非污名"；(3) 基准评测——在标注好的语料库上训练和评测多种文本分类模型。

### 关键设计

1. **基于归因理论的标注体系**:

    - 功能：提供细粒度、理论驱动的污名分类框架
    - 核心思路：将 Corrigan 归因理论的 7 个污名维度作为标签体系。每个访谈片段被标注为 8 类之一：非污名（53.9%）、责任归因（9.5%）、社会距离（9.2%）、恐惧（8.9%）、愤怒（7.2%）、强制隔离（6.5%）、帮助意愿（3.8%）和同情（1.0%）。标注过程中引入了详细的标注指南和多轮培训，标注者间一致性通过 Krippendorff's $\alpha$ 评估。
    - 设计动机：与以往 "污名/非污名" 的二分类不同，基于理论的细粒度分类能揭示污名的不同维度和成因，为后续的针对性干预提供依据。比如"恐惧"类型的污名需要通过科普教育消除，而"责任归因"类型需要通过强调疾病的非自愿性来纠正。

2. **人机结构化访谈收集范式**:

    - 功能：在受控条件下引出参与者的自然污名态度表达
    - 核心思路：设计一个聊天机器人，向参与者展示一个关于"张某患有抑郁症"的情景短文，然后通过一系列引导性问题（如"你觉得这是他自己的问题吗？""你愿意和他做邻居吗？"）让参与者自然表达态度。问题设计覆盖归因理论的所有 7 个维度。同时收集参与者的年龄、性别、教育背景、文化背景等社会人口学信息。
    - 设计动机：相比社交媒体数据，访谈方式能确保每个参与者都有机会表达对各维度的态度，数据分布更均衡；同时结构化设计保证了不同参与者之间的可比性。聊天机器人的使用降低了社会期望偏差（社会期望效应在面对人类访谈者时更强）。

3. **社会文化背景元数据**:

    - 功能：支持污名态度与社会文化因素的关联分析
    - 核心思路：为每位参与者记录详细的人口统计信息，包括年龄、性别、教育程度、国籍、宗教信仰、是否有心理健康相关经历等。这些信息与污名标注一起作为数据集的一部分发布，使研究者能分析"哪些社会文化因素预测更强的污名态度"。
    - 设计动机：污名并非普遍均匀分布——不同文化背景的人可能对心理疾病持有截然不同的态度。提供背景元数据使这个数据集不仅能训练分类模型，还能支持社会科学研究。

### 训练策略

在基准评测中，使用标准的分类训练：将数据集按 70/15/15 分为训练/验证/测试集，微调各模型在 8 分类任务上的表现，评测指标包括 Macro-F1、Weighted-F1 和每类 F1。

## 实验关键数据

### 主实验

| 模型 | Macro-F1 | Weighted-F1 | 非污名 F1 | 责任 F1 | 恐惧 F1 |
|------|----------|-------------|-----------|---------|---------|
| RoBERTa-base | 42.3 | 58.2 | 74.1 | 38.5 | 35.2 |
| RoBERTa-large | 45.8 | 61.7 | 76.3 | 41.2 | 38.1 |
| LLaMA-2-7B (zero-shot) | 28.5 | 39.4 | 52.8 | 22.1 | 19.6 |
| LLaMA-2-7B (few-shot) | 36.2 | 48.9 | 63.5 | 31.8 | 27.4 |
| Mistral-7B (zero-shot) | 31.2 | 42.7 | 56.1 | 24.8 | 22.3 |
| Mixtral-8x7B (few-shot) | 39.8 | 53.6 | 68.2 | 35.6 | 31.0 |
| GPT-4 (few-shot) | 48.3 | 63.5 | 78.6 | 43.7 | 40.5 |

### 消融实验

| 实验配置 | Macro-F1 | 说明 |
|---------|----------|------|
| 8 类细粒度分类 | 45.8 | 完整任务 |
| 2 类（污名 vs 非污名） | 72.4 | 简化为二分类后大幅提升 |
| 去掉"同情"类（最少数据） | 47.2 | 移除极少数类后略有提升 |
| 加入背景信息作为输入 | 47.1 | 参与者背景信息略有帮助 |
| 仅使用英文参与者数据 | 46.5 | 文化多样性影响不大但存在 |

### 关键发现

- 细粒度污名分类极具挑战性：即使是 GPT-4 在 8 分类任务上 Macro-F1 也不到 50%，说明不同类型的污名表达在文本层面高度相似且微妙
- 类别不平衡是核心难点："同情"（1.0%）和"帮助"（3.8%）类的 F1 远低于"非污名"（53.9%）类
- 微调的中等规模模型（RoBERTa-large）与 few-shot 的大模型（GPT-4）性能接近，说明该任务需要领域知识而非单纯的规模扩展
- 加入参与者背景信息有一定帮助，暗示污名表达与社会文化因素相关

## 亮点与洞察

- **理论驱动的数据集设计**是这篇论文最大的亮点——不是先有数据再定义标签，而是先有成熟的心理学理论框架，再据此设计数据收集和标注流程。这保证了数据集的科学性和可解释性
- **人机访谈范式**巧妙地结合了结构化和自然性：聊天机器人确保问题覆盖所有维度，同时低于面对面访谈的社会期望偏差，参与者更愿意表达真实态度
- 该数据集的价值远超 NLP 分类任务——它同时支持社会科学研究（分析文化因素与污名的关系）和对话系统开发（训练更有同理心的聊天机器人）

## 局限与展望

- 数据量相对有限（4,141 条），对于训练大型模型可能不够充分
- 情景短文只设计了"抑郁症"一种心理疾病，其他疾病（如精神分裂症、双相障碍）的污名模式可能不同
- 访谈是通过聊天机器人进行的，参与者的回复可能比自然对话更短更受限
- 标注只覆盖了类别标签，没有标注污名表达的具体文本 span，限制了解释性分析的可能

## 相关工作与启发

- **vs SBIC (Social Bias Inference Corpus)**: SBIC 关注社交媒体中的广泛社会偏见，本文聚焦心理健康污名这一特定领域，理论基础更扎实，数据收集方式更受控
- **vs HateXplain**: HateXplain 提供仇恨言论检测和解释标注，但其来源是社交媒体，缺乏参与者背景信息和理论框架
- **vs 合成数据方法**: 使用 LLM 生成污名文本进行数据增强，但合成数据难以捕捉真实人类表达的微妙和多样性

## 评分

- 新颖性: ⭐⭐⭐⭐ 首个基于归因理论的心理健康污名访谈语料库，填补重要空白
- 实验充分度: ⭐⭐⭐⭐ 评测了多种模型，分析角度多样（类别分布、文化因素等）
- 写作质量: ⭐⭐⭐⭐⭐ 跨学科工作写作清晰，理论部分和技术部分衔接流畅
- 价值: ⭐⭐⭐⭐ 数据集公开发布且 ACL Oral，对 NLP 和社会科学交叉研究有重要推动

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] ACORD: An Expert-Annotated Retrieval Dataset for Legal Contract Clause Retrieval](acord_an_expert-annotated_retrieval_dataset_for_legal_contract_drafting.md)
- [\[ACL 2025\] VAQUUM: Are Vague Quantifiers Grounded in Visual Data?](vaquum_are_vague_quantifiers_grounded_in_visual_data.md)
- [\[ACL 2025\] CoAM: Corpus of All-Type Multiword Expressions](coam_corpus_of_all-type_multiword_expressions.md)
- [\[ACL 2025\] LAQuer: Localized Attribution Queries in Content-grounded Generation](laquer_localized_attribution.md)
- [\[CVPR 2025\] Foundations of the Theory of Performance-Based Ranking](../../CVPR2025/others/foundations_of_the_theory_of_performance-based_ranking.md)

</div>

<!-- RELATED:END -->
