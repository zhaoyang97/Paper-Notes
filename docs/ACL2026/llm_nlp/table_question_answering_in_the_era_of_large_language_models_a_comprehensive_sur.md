---
title: >-
  [论文解读] Table Question Answering in the Era of Large Language Models: A Comprehensive Survey
description: >-
  [ACL 2026][LLM 其他][表格问答] 全面综述了 LLM 时代表格问答（TQA）研究，从五个维度（表格格式、问题复杂度、答案格式、模态、领域）系统化分类任务设置，按核心挑战（表格理解、复杂查询、大输入、数据异构、知识集成）组织建模方法，覆盖 277 篇论文，并前瞻性讨论了强化学习、可解释性等新兴方向。
tags:
  - "ACL 2026"
  - "LLM 其他"
  - "表格问答"
  - "LLM"
  - "综述"
  - "表格理解"
  - "复杂推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2026/llm_nlp/table_question_answering_in_the_era_of_large_language_models_a_comprehensive_sur/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2026/llm_nlp/table_question_answering_in_the_era_of_large_language_models_a_comprehensive_sur/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Table Question Answering in the Era of Large Language Models: A Comprehensive Survey

**会议**: ACL 2026  
**arXiv**: [2510.09671](https://arxiv.org/abs/2510.09671)  
**代码**: 无  
**领域**: LLM 其他  
**关键词**: 表格问答, LLM, 综述, 表格理解, 复杂推理  
**网页版**: [https://papernotes.org/ACL2026/llm_nlp/table_question_answering_in_the_era_of_large_language_models_a_comprehensive_sur/](https://papernotes.org/ACL2026/llm_nlp/table_question_answering_in_the_era_of_large_language_models_a_comprehensive_sur/)  

## 一句话总结
全面综述了 LLM 时代表格问答（TQA）研究，从五个维度（表格格式、问题复杂度、答案格式、模态、领域）系统化分类任务设置，按核心挑战（表格理解、复杂查询、大输入、数据异构、知识集成）组织建模方法，覆盖 277 篇论文，并前瞻性讨论了强化学习、可解释性等新兴方向。

## 研究背景与动机

**领域现状**：表格问答（TQA）旨在基于表格数据回答自然语言问题，是 LLM 时代最广泛研究的表格任务之一。任务设置多样，涵盖文本表格/图像表格、单表/多表、简单检索/复杂推理等多种变体。

**现有痛点**：现有综述要么仅关注文本表格忽略图像表格，要么聚焦表格表示而不讨论建模方法，或仅强调 Agent 设置而忽略微调方法。没有综述提供系统的 TQA 任务分类框架，也未覆盖 LLM 时代的新兴方向如强化学习和新型评估范式。

**核心矛盾**：TQA 研究快速增长但缺乏系统性的组织框架——不同论文关注不同子问题，使用不同的评估方式，导致研究者难以全面理解领域现状和开放问题。

**本文目标**：提供一个综合性的 TQA 综述，从任务分类、建模方法、评估方式和新兴方向四个层面系统化现有研究。

**切入角度**：按"挑战驱动"组织方法分类——将建模方法按其试图解决的核心挑战分组，而非按技术路线分组。

**核心 idea**：构建二维分类框架——任务维度从五个角度描述"做什么"，方法维度从五个挑战描述"怎么做"，形成研究全景图。

## 方法详解

### 整体框架
综述从四个维度组织：(1) 任务设置与资源——按表格格式/结构/数量、问题复杂度、答案格式、模态、领域五个角度分类现有基准；(2) 建模方法——按五大挑战（表格理解、复杂查询、大输入处理、数据异构、知识集成）分组；(3) 评估方法——覆盖传统指标和新型 LLM-as-judge；(4) 新兴方向——强化学习、可解释性等。

### 关键设计

**1. 五维任务分类法：用五个正交角度刻画"TQA 到底在做什么"**

现有综述往往只从一两个维度切入，无法捕捉 TQA 任务的全部多样性。本文给任务空间搭了一个五维坐标：(a) 表格维度——文本表格 vs 图像表格、平坦 vs 层次、单表 vs 多表；(b) 问题维度——检索型 vs 推理型；(c) 答案维度——短跨度 vs 自由形式；(d) 模态维度——纯表格 vs 表格叠加文本/图像/知识图谱；(e) 领域维度——开放域 vs 封闭域。五个角度相互正交，任何一个基准都能被定位到这套坐标里，于是原本散落、各说各话的数据集就有了统一的"做什么"标签，方便横向对照。

**2. 挑战驱动的方法分类：按"要解决哪个核心难题"而非技术路线来组织文献**

研究者通常是带着一个具体痛点来找方法的，所以按技术路线（"基于 prompt 的方法" vs "微调方法"）分组并不好用。本文改成按五大挑战归类建模工作：(a) 表格理解——视觉表格建模 + 文本表格表示；(b) 复杂查询处理——又分微调路线（RL、蒸馏、课程学习）和无微调路线（Agent 工作流、ReAct 提示、代码生成）；(c) 大输入处理——表格压缩、分块检索；(d) 数据异构——跨模态融合；(e) 知识集成——外部知识增强。这样组织后，读者带着"我的表太大放不进上下文"或"我要做多模态融合"这类具体问题，能直接翻到对应挑战下看别人怎么解，比按技术分组实用得多。

**3. 新兴方向前瞻分析：标出高价值但尚未拥挤的研究空白**

综述的另一层价值是帮人找到值得下注的方向，本文专门梳理了三块尚未充分探索的机会：(a) 强化学习在 TQA 中的应用，包括过程奖励模型、GRPO 等；(b) 可解释性，关注思维链推理的可验证性；(c) 新型评估范式，如 LLM-as-judge、不确定性感知评估。这部分是首个系统覆盖 RL 在 TQA 中应用的整理，相当于给想入场的研究者一张"高潜力、低竞争"的地图。

### 损失函数 / 训练策略
综述论文不涉及具体训练。文中总结了微调方法中常用的策略：SFT 在合成数据上、RL 使用 GRPO/PPO 优化、过程奖励模型训练等。

## 实验关键数据

### 主实验
文中未包含原创实验，但系统整理了各方法在主要基准上的比较。以 WikiTableQuestions 为例：

| 方法类型 | 代表方法 | 准确率范围 |
|---------|---------|-----------|
| 微调 + 代码生成 | TableLlama, CABINET | 55-68% |
| 无微调 Agent | ReAct + 代码工具 | 60-72% |
| RL 增强 | GRPO + 过程奖励 | 70-78% |
| 商业 API | GPT-4 + 少样本 | 65-74% |

### 消融实验
文中总结的表格表示格式比较：

| 表示格式 | 优势 | 劣势 |
|---------|------|------|
| Markdown | 紧凑、LLM 友好 | 大表格截断 |
| JSON | 结构清晰 | Token 消耗大 |
| SQL 数据库 | 精确查询 | 需要预定义 schema |
| 电子表格 | 灵活、支持公式 | 格式复杂 |

### 关键发现
- 没有单一的表格表示格式在所有数据集和模型上最优——Markdown 和 JSON 在不同场景各有优势
- 视觉表格理解仍显著难于文本表格理解，即使 OCR 管线也不如直接在表格图像上微调的模型
- RL 方法（如 GRPO + 过程奖励模型）是近期最有前景的方向，在复杂推理任务上显著优于 SFT
- Agent 工作流 + 代码执行是无微调场景下最有效的策略，但依赖强大的基座模型

## 亮点与洞察
- 挑战驱动的分类框架是本综述最大的贡献——让研究者可以快速定位"我面对的问题别人怎么解决的"。这种组织方式比按技术路线分组（如"基于 prompt 的方法"vs"微调方法"）更实用
- 首次系统覆盖 RL 在 TQA 中的应用——包括 GRPO、过程奖励模型、Best-of-N 选择等，为该方向的研究者提供了全面的起点
- 对评估方法的反思很有价值——指出传统精确匹配指标无法评估自由形式答案，LLM-as-judge 是必要但需谨慎使用的替代

## 局限与展望
- 综述截止时间限制，可能遗漏最新工作（特别是 2026 年的快速发展）
- 缺少系统性的定量比较实验——由于不同工作使用不同设置，直接比较困难
- 对多语言 TQA 和特定领域（如金融、医疗）TQA 的覆盖有限
- 未来方向：多表推理的统一框架、表格+代码+推理的端到端 RL 优化

## 相关工作与启发
- **vs Dong et al. (2022)**: 早期综述仅覆盖预 LLM 时代的方法，本文全面覆盖 LLM 时代的微调、Agent、RL 等新范式
- **vs Wu et al. (2025)**: 该综述聚焦表格表示，本文同时覆盖表示和建模方法，且引入挑战驱动的分类

## 评分
- 新颖性: ⭐⭐⭐ 综述本身不含原创方法，但分类框架有创新
- 实验充分度: ⭐⭐⭐ 无原创实验，但文献覆盖全面（277 篇）
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰，分类图表直观，可读性强
- 价值: ⭐⭐⭐⭐ 为 TQA 研究者提供了一站式参考，特别是新兴方向的前瞻分析有很高价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] It's High Time: A Survey of Temporal Question Answering](it39s_high_time_a_survey_of_temporal_question_answering.md)
- [\[ACL 2026\] The Imperfective Paradox in Large Language Models](the_imperfective_paradox_in_large_language_models.md)
- [\[ACL 2025\] BQA: Body Language Question Answering Dataset for Video Large Language Models](../../ACL2025/llm_nlp/bqa_body_language_question_answering_dataset_for_video_large_language_models.md)
- [\[ACL 2026\] AdapTime: Enabling Adaptive Temporal Reasoning in Large Language Models](../llm_reasoning/adaptime_enabling_adaptive_temporal_reasoning_in_large_language_models.md)
- [\[ACL 2026\] ASTRA: Adaptive Semantic Tree Reasoning Architecture for Complex Table Question Answering](../llm_reasoning/astra_adaptive_semantic_tree_reasoning_architecture_for_complex_table_question_a.md)

</div>

<!-- RELATED:END -->
