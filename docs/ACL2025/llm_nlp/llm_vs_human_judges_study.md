---
title: >-
  [论文解读] LLMs instead of Human Judges? A Large Scale Empirical Study across 20 NLP Evaluation Tasks
description: >-
  [ACL 2025][LLM 其他][LLM-as-a-Judge] 构建包含20个NLP数据集（7万+实例）的 Judge-Bench 基准，系统评估11个LLM作为评判者与人类标注的一致性，发现模型在不同任务/属性/标注者专业水平上表现差异巨大，建议部署前必须针对特定任务做人类标注验证。 LLM-as-a-Judge 趋…
tags:
  - "ACL 2025"
  - "LLM 其他"
  - "LLM-as-a-Judge"
  - "人类评估"
  - "评估基准"
  - "NLP评估"
  - "Judge-Bench"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/llm_vs_human_judges_study/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/llm_vs_human_judges_study/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LLMs instead of Human Judges? A Large Scale Empirical Study across 20 NLP Evaluation Tasks

**会议**: ACL 2025  
**arXiv**: [2406.18403](https://arxiv.org/abs/2406.18403)  
**代码**: [github.com/dmg-illc/JUDGE-BENCH](https://github.com/dmg-illc/JUDGE-BENCH)  
**领域**: LLM/NLP  
**关键词**: LLM-as-a-Judge, 人类评估, 评估基准, NLP评估, Judge-Bench  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/llm_vs_human_judges_study/](https://papernotes.org/ACL2025/llm_nlp/llm_vs_human_judges_study/)  

## 一句话总结

构建包含20个NLP数据集（7万+实例）的 Judge-Bench 基准，系统评估11个LLM作为评判者与人类标注的一致性，发现模型在不同任务/属性/标注者专业水平上表现差异巨大，建议部署前必须针对特定任务做人类标注验证。

## 研究背景与动机

**LLM-as-a-Judge 趋势兴起**：越来越多研究用LLM替代人类进行NLP模型评估，声称成本低且跨轮次一致性更好，但其有效性缺乏大规模系统验证。

**已有结论相互矛盾**：部分工作报告LLM评判与人类高度相关（Liu et al., 2023; Zheng et al., 2024），另一些则揭示显著偏差（Koo et al., 2024; Zeng et al., 2024），分歧源于数据集和模型覆盖不足。

**闭源模型可复现性风险**：GPT 系列等闭源模型随时可能更新或下线，导致评估结果无法复现，对科学研究构成严重威胁。

**偏差类型多样**：LLM可能存在与人类不同的系统性偏差，如对自身生成文本的正向偏好、对敏感话题的过度拒绝等。

**覆盖维度单一**：先前工作通常仅关注少量数据集和少数模型，缺乏对评估属性（流畅性、连贯性、毒性等）、标注者类型（专家/众包）、数据来源（人类/机器生成）的交叉分析。

**核心研究问题**：在多大范围内、何种条件下，LLM能可靠地替代人类评判者？需要一个统一的大规模基准来回答。

## 方法详解

### 整体框架

构建 **Judge-Bench** 基准：收集20个包含人类标注的NLP评估数据集（共7万+实例），覆盖分类标注和等级标注两大类型，用统一schema格式化后，让11个LLM对相同实例生成判断，通过与人类标注的一致性度量来评估LLM作为评判者的可靠性。

### 模块一：数据集构建与分类体系

- **数据来源二分法**：区分被评判文本是**人类生成**（如语法判断CoLa、毒性检测ToxicChat）还是**模型生成**（如机器翻译WMT、对话生成），以检验LLM是否对机器生成内容存在正向偏差
- **标注类型**：分类标注（Categorical，如二元语法可接受性）使用 Cohen's $\kappa$ 度量；等级标注（Graded，如1-5 Likert量表）使用 Spearman's $\rho$ 度量
- **评估属性覆盖**：流畅性（fluency）、连贯性（coherence）、事实一致性（consistency）、可接受性（acceptability）、冗余度（verbosity）、参与感（engagingness）、毒性（toxicity）等
- **标注者类型**：记录每个数据集的标注者是专家还是众包非专家，保留所有个体标注用于上界估计

### 模块二：模型选择与提示设计

- **11个模型**：涵盖闭源（GPT-4o, Gemini-1.5）和开源（LLaMA-3.1-8B/70B, Mixtral-8x7B/8x22B, Command R/R+, OLMo, Starling-7B, Mistral）
- **提示策略**：优先使用数据集原始标注指南作为 prompt，追加输出约束 `"Answer with one of {}. Do not explain your answer."`；无原始指南时根据论文描述构造 prompt
- **替代策略实验**：测试 Chain-of-Thought、few-shot、prompt 改写，但均未带来系统性改善

### 模块三：评估协议

- **无效响应处理**：模型拒绝回答（如敏感话题触发安全机制）时，用随机采样的标注值替代，确保各模型判断数量一致
- **度量指标**：分类标注计算 Cohen's $\kappa$（人-LLM一致性），等级标注计算 Spearman's $\rho$（人-LLM相关性）
- **人类上界（Upper Bound）**：对有多个标注者的数据集，计算 bootstrap 单标注者与聚合标注的平均一致性，作为LLM性能的参考天花板

### 训练/微调

本文为纯评估工作，**不涉及模型训练或微调**，所有LLM均以 zero-shot 或 few-shot 推理方式使用。

---

## 实验

### 表1：分类与等级标注主结果

| 模型 | 分类标注 Avg $\kappa$ | 等级标注 Avg $\rho$ |
|------|----------------------|---------------------|
| GPT-4o | $0.28 \pm 0.32$ | $0.50 \pm 0.21$ |
| LLaMA-3.1-70B | $0.28 \pm 0.30$ | $0.43 \pm 0.22$ |
| Mixtral-8x22B | $0.24 \pm 0.30$ | $0.44 \pm 0.19$ |
| Gemini-1.5 | $0.22 \pm 0.28$ | $0.43 \pm 0.21$ |
| Mixtral-8x7B | $0.21 \pm 0.28$ | $0.38 \pm 0.22$ |
| Command R+ | $0.10 \pm 0.18$ | $0.30 \pm 0.17$ |

- GPT-4o 综合最优，但开源模型 LLaMA-3.1-70B 和 Mixtral-8x22B 差距较小
- 开源模型在部分任务上超越 GPT-4o（如 CoLa 语法判断、SummEval 摘要质量）
- 模型间标准差 $\sigma$ 在0.02–0.23之间，反映任务难度差异大

### 表2：关键维度交叉分析

| 分析维度 | 核心发现 |
|---------|---------|
| 专家 vs 非专家 | 所有模型与**非专家**标注的相关性更高（图2），可能因非专家依赖表面特征，与LLM模式更匹配 |
| 人类文本 vs 机器文本 | LLM评判**人类生成文本**时与人类一致性更高（图4），评判机器生成文本时存在正向偏差 |
| 属性差异 | 可接受性/冗余度：闭源模型最优；连贯性/一致性：Mixtral 系列最优；参与感（engagingness）：所有模型均低 |
| 毒性/安全 | DICES、Medical-safety 上 $\kappa$ 甚至为负值，模型倾向拒绝回答或给出解释而非判断 |

### 关键发现

1. **无单一最优模型**：不同评估属性由不同模型最佳覆盖，质疑了仅用 GPT 系列做 LLM-as-a-Judge 的普遍做法
2. **CoT 无系统性改善**：Chain-of-Thought 等提示策略在部分任务有帮助但整体不稳定，与 Sprague et al. (2025) 一致
3. **安全/毒性任务失效**：模型 guardrails 严重干扰判断能力，有效响应率低且一致性差
4. **人类上界差距大**：除 QAGS、Recipe-generation、NewsRoom 外，多数数据集上模型远低于人类上界
5. **指令遵循和数学推理最可靠**：LLMBar-natural ($\kappa=0.84$)、ROSCOE-GSM8K ($\rho=0.83$) 是LLM评判最可靠的场景

---

## 亮点

- **规模空前**：20个数据集、11个模型、7万+实例的交叉评估，是 LLM-as-a-Judge 领域最全面的实证研究
- **多维度分析**：系统区分标注类型、数据来源、标注者专业度、评估属性，揭示了此前单一维度研究忽略的重要趋势
- **开源可扩展**：Judge-Bench 采用统一 data schema，支持社区持续添加新任务和数据集
- **实用建议明确**：不是简单的"能/不能用"结论，而是指出在哪些条件下可信、哪些需要验证

## 局限

- **仅关注一致性度量**：用相关性/kappa衡量LLM与人类的对齐，但两者可能因相同偏差而"虚假一致"
- **未考虑 pairwise preference 评估方式**（如 PairEval、Prometheus 2），仅覆盖直接判断
- **几乎仅限英语**：除机器翻译外其他任务均为英语，多语言泛化未知
- **数据泄漏风险**：使用已有公开数据集，闭源模型可能在训练时已见过部分数据
- **未评估最新模型**：如 GPT-4o 之后的模型、Claude 系列等未纳入

## 相关工作

- **LLM-as-a-Judge 有效性**：Zheng et al. (2024) MT-Bench/Chatbot Arena、Liu et al. (2023) G-Eval、Gilardi et al. (2023) ChatGPT 标注优于众包
- **LLM评判偏差**：Wang et al. (2024) 位置偏差、Xu et al. (2024) 自我偏好偏差、Stureborg et al. (2024) 推理偏差
- **Pairwise评估**：Park et al. (2024) PairEval、Kim et al. (2024) Prometheus 2、Tan et al. (2025) JudgeBench
- **评估标准化**：Freitag et al. (2021) WMT人类评估规范、Fabbri et al. (2021) SummEval 摘要评估统一框架

---

## 评分

| 维度 | 分数 | 说明 |
|------|------|------|
| 新颖性 | ⭐⭐⭐ | 方法层面无创新，核心贡献是大规模实证分析 |
| 实验充分度 | ⭐⭐⭐⭐⭐ | 20任务×11模型×多属性，交叉分析极为全面 |
| 实用价值 | ⭐⭐⭐⭐⭐ | Judge-Bench 为社区提供了统一验证 LLM-as-a-Judge 的标准工具 |
| 写作质量 | ⭐⭐⭐⭐ | 结构清晰，图表丰富，多作者协作但风格统一 |

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] An Empirical Study of Large Language Models for Automated Review Generation](an_empirical_study_of_large_language_models_for_automated_review_generation.md)
- [\[ACL 2025\] Conversational Quality Assessment: A Large-Scale Corpus and Comprehensive Study](conversational_quality_assessment_a_large-scale_corpus_and_comprehensive_study.md)
- [\[ACL 2025\] An Empirical Study of Iterative Refinements for Non-Autoregressive Translation](an_empirical_study_of_iterative_refinements_for_non-autoregressive_translation.md)
- [\[ACL 2025\] A Large-Scale Real-World Evaluation of an LLM-Based Virtual Teaching Assistant](a_large-scale_real-world_evaluation_of_llm-based_virtual_teaching_assistant.md)
- [\[ACL 2025\] Unintended Harms of Value-Aligned LLMs: Psychological and Empirical Insights](unintended_harms_of_value-aligned_llms_psychological_and_empirical_insights.md)

</div>

<!-- RELATED:END -->
