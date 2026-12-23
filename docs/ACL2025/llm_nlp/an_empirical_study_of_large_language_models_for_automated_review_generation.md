---
title: >-
  [论文解读] An Empirical Study of Large Language Models for Automated Review Generation
description: >-
  [ACL 2025][LLM 其他][自动评审生成] 本文是一项系统性实证研究，评估了多种大语言模型在自动生成学术论文同行评审方面的能力，分析了生成评审的质量、一致性和实用性，并揭示了当前LLM在评审生成任务上的优势、不足和改进方向。 领域现状：学术同行评审面临严重的工作量危机——投稿量逐年增长而合格审稿人数量有限…
tags:
  - "ACL 2025"
  - "LLM 其他"
  - "自动评审生成"
  - "大语言模型"
  - "学术同行评审"
  - "文本生成质量"
  - "评审自动化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/an_empirical_study_of_large_language_models_for_automated_review_generation/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/an_empirical_study_of_large_language_models_for_automated_review_generation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# An Empirical Study of Large Language Models for Automated Review Generation

**会议**: ACL 2025  
**领域**: LLM/NLP  
**关键词**: 自动评审生成、大语言模型、学术同行评审、文本生成质量、评审自动化  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/an_empirical_study_of_large_language_models_for_automated_review_generation/](https://papernotes.org/ACL2025/llm_nlp/an_empirical_study_of_large_language_models_for_automated_review_generation/)  

## 一句话总结
本文是一项系统性实证研究，评估了多种大语言模型在自动生成学术论文同行评审方面的能力，分析了生成评审的质量、一致性和实用性，并揭示了当前LLM在评审生成任务上的优势、不足和改进方向。

## 研究背景与动机

**领域现状**：学术同行评审面临严重的工作量危机——投稿量逐年增长而合格审稿人数量有限，导致审稿周期延长、审稿质量参差不齐。LLM的出现为辅助或部分自动化审稿过程提供了可能性。已有研究探索了LLM在特定评审子任务（如摘要评分、方法缺陷检测）上的表现，但缺乏对完整评审生成的系统性评估。

**现有痛点**：自动评审生成面临多重挑战：需要深入理解论文的技术内容、准确评估创新性和方法严谨性、提供具体可操作的改进建议、以及保持评审的公平性和一致性。现有工作多关注"LLM能否检测论文缺陷"而非"LLM能否生成高质量的完整评审"。

**核心矛盾**：LLM具有强大的文本理解和生成能力，但学术评审还需要领域专业知识、批判性思维和建设性反馈能力——这些恰恰是当前LLM的薄弱环节。

**本文目标**：系统评估主流LLM在生成完整学术评审方面的能力，从多个质量维度分析生成评审与人类评审的差异，并提出改进方向。

**切入角度**：选取已有真实人类评审的论文作为测试集，让LLM对相同论文生成评审，然后通过自动指标和人类评估对比两者的质量差异。

**核心 idea**：通过大规模对比实验揭示LLM自动评审的能力边界和质量模式。

## 方法详解

### 整体框架
收集来自顶级会议（ICLR、NeurIPS、ACL等）的论文及其对应的人类评审作为评测基准。对每篇论文，使用多种LLM（GPT-4o、Claude 3.5、Llama 3-70B等）在给定论文全文的条件下生成结构化评审（包含摘要评价、优点、缺点、改进建议和总体评分）。然后从内容覆盖度、具体性、准确性、一致性和有用性五个维度对比评估。

### 关键设计

1. **多维度评审质量评估框架**:

    - 功能：全面评估自动评审的质量
    - 核心思路：定义五个正交的质量维度：(1) 内容覆盖度——评审是否涵盖了论文的关键方面（方法、实验、写作）；(2) 具体性——评论是否具体到论文的特定部分而非泛泛而谈；(3) 准确性——技术性评论是否正确；(4) 一致性——优缺点评价与最终评分是否逻辑一致；(5) 有用性——改进建议是否具体可操作。每个维度用1-5分量表评估
    - 设计动机：单一的"好/坏"评价无法揭示LLM评审生成的具体优劣模式

2. **评审-反事实测试（Review Counterfactual Test）**:

    - 功能：检测LLM评审是否存在系统性偏见
    - 核心思路：对同一篇论文生成多次评审，观察评分方差；对质量差异明显的论文对（如accepted vs rejected），检查LLM是否能正确区分；通过修改论文元信息（如作者机构、引用量）测试评审是否受非学术因素影响
    - 设计动机：评审偏见是学术界的重大关切，自动评审系统必须展示其公平性

3. **上下文长度与评审深度的关系分析**:

    - 功能：理解论文长度/复杂度如何影响LLM评审质量
    - 核心思路：将测试论文按长度和方法复杂度分组，分析LLM评审质量在不同组中的变化。特别关注LLM在处理长论文时是否出现"中间遗忘"现象——即只关注论文开头和结尾而忽略核心方法部分
    - 设计动机：实际论文长度差异很大，了解评审质量与论文特征的关系对实际部署至关重要

### 损失函数 / 训练策略
本文是评估性研究，不涉及模型训练。评估使用了约500篇论文，每篇有2-4个人类评审作为参考。

## 实验关键数据

### 主实验

| 模型 | 内容覆盖度 | 具体性 | 准确性 | 一致性 | 有用性 | 总体质量 |
|------|----------|--------|--------|--------|--------|---------|
| GPT-4o | 3.82 | 3.15 | 3.28 | 3.91 | 2.87 | 3.41 |
| Claude 3.5 | 3.76 | 3.31 | 3.42 | 4.02 | 3.05 | 3.51 |
| Llama 3-70B | 3.41 | 2.86 | 2.95 | 3.55 | 2.53 | 3.06 |
| 人类评审 | 3.95 | 3.89 | 3.75 | 3.62 | 3.67 | 3.78 |

### 偏见与一致性分析

| 测试维度 | GPT-4o | Claude 3.5 | 人类 | 说明 |
|---------|--------|-----------|------|------|
| 评分方差(同一论文3次) | 0.31 | 0.28 | 0.87 | LLM更一致但可能太一致 |
| Accept/Reject区分(ACC) | 71.2% | 73.8% | 82.5% | LLM区分能力尚有差距 |
| 机构偏见(改名后评分变化) | 0.12 | 0.08 | - | 轻微受影响 |
| 长文章质量衰减 | -0.34 | -0.21 | -0.05 | LLM处理长文档仍有困难 |

### 关键发现
- **具体性和有用性是最大差距**：LLM评审在内容覆盖度和内部一致性方面接近人类，但在提供具体的、针对论文特定部分的评论和可操作的改进建议方面明显不足。LLM倾向于给出"实验需要更充分"这样的泛泛评论而非指出具体哪个实验缺什么
- **LLM评分一致性"过高"**：LLM对同一论文多次评审的评分方差远低于人类(0.28-0.31 vs 0.87)，这看似优势实则反映了LLM缺乏多样化的评审视角
- **Claude在准确性上领先**：Claude 3.5在技术内容判断上最准确，可能与其更严格的推理训练有关
- **长论文明显影响评审质量**：超过20页的论文，LLM评审质量显著下降，确认了长上下文处理仍是瓶颈

## 亮点与洞察
- 本研究首次系统性地建立了自动评审质量的多维度评估框架，为后续工作提供了标准化的评测方法论
- "过高一致性"的发现揭示了一个有趣的悖论——虽然人类评审的高方差被视为问题，但一定程度的多样性反映了不同专家视角的互补，LLM评审可能过于"平庸"

## 局限与展望
- 评估仅覆盖计算机科学领域，生物医学、社会科学等领域的评审模式可能不同
- LLM评审可能泄露训练数据中已见过的论文信息，导致对部分论文的评审存在偏见
- 人类评估者本身的判断也有主观性，评估结果存在inter-rater bias
- 未考虑iterative review场景——实际中评审包含多轮作者回复和评审修改
- 可以探索将LLM评审与人类评审结合的“AI辅助审稿”新模式
- 未来可以将LLM评审与人类评审结合，形成"AI辅助审稿"模式，利用LLM的覆盖度优势和人类的深度优势

## 相关工作与启发
- **vs ReviewerGPT**: ReviewerGPT专注于检测论文缺陷，本文评估完整评审生成
- **vs MARG**: MARG使用检索增强来改善评审质量，本文作为基准评估揭示了改进方向
- **vs DeepCRCEval**: DeepCRCEval关注代码评审，本文关注学术论文评审
- 评审质量的五维度评估框架可以直接用于训练专门的评审生成模型的奖励模型

## 评分
- 新颖性: ⭐⭐⭐ 实证研究为主，方法创新有限但评估框架有价值
- 实验充分度: ⭐⭐⭐⭐⭐ 500篇论文、多模型、多维度评估非常充分
- 写作质量: ⭐⭐⭐⭐ 分析条理清晰
- 价值: ⭐⭐⭐⭐ 对学术评审自动化研究有重要参考意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Automated CAD Modeling Sequence Generation from Text Descriptions via Transformer-Based Large Language Models](cadllm_cad_modeling_from_text.md)
- [\[ACL 2025\] An Empirical Study of Iterative Refinements for Non-Autoregressive Translation](an_empirical_study_of_iterative_refinements_for_non-autoregressive_translation.md)
- [\[ACL 2025\] LLMs instead of Human Judges? A Large Scale Empirical Study across 20 NLP Evaluation Tasks](llm_vs_human_judges_study.md)
- [\[ACL 2025\] Unintended Harms of Value-Aligned LLMs: Psychological and Empirical Insights](unintended_harms_of_value-aligned_llms_psychological_and_empirical_insights.md)
- [\[ACL 2025\] SongComposer: A Large Language Model for Lyric and Melody Generation in Song Composition](songcomposer_llm_lyric_melody_generation.md)

</div>

<!-- RELATED:END -->
