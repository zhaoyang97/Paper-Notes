---
title: >-
  [论文解读] Internal and External Impacts of Natural Language Processing Papers
description: >-
  [ACL 2025][LLM 其他][scientometrics] 从内部（学术引用）和外部（专利、媒体、政策文档）两个维度系统分析 1979-2024 年 ACL/EMNLP/NAACL 论文的影响力，发现语言建模主题影响力最广，伦理公平主题在政策文档中影响力突出但学术引用较低，且多维外部影响力可高效预测内部高被引论文。
tags:
  - "ACL 2025"
  - "LLM 其他"
  - "scientometrics"
  - "impact measurement"
  - "NLP research"
  - "citation analysis"
  - "external impact"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/internal_and_external_impacts_of_natural_language_processing_papers/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/internal_and_external_impacts_of_natural_language_processing_papers/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Internal and External Impacts of Natural Language Processing Papers

**会议**: ACL 2025  
**arXiv**: [2505.16061](https://arxiv.org/abs/2505.16061)  
**代码**: 无  
**领域**: LLM/NLP  
**关键词**: scientometrics, impact measurement, NLP research, citation analysis, external impact  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/internal_and_external_impacts_of_natural_language_processing_papers/](https://papernotes.org/ACL2025/llm_nlp/internal_and_external_impacts_of_natural_language_processing_papers/)  

## 一句话总结

从内部（学术引用）和外部（专利、媒体、政策文档）两个维度系统分析 1979-2024 年 ACL/EMNLP/NAACL 论文的影响力，发现语言建模主题影响力最广，伦理公平主题在政策文档中影响力突出但学术引用较低，且多维外部影响力可高效预测内部高被引论文。

## 研究背景与动机

**领域现状**：NLP 领域快速发展，顶级会议（ACL、EMNLP、NAACL）每年发表大量论文，但这些论文的影响力如何被学术界内部和外部公众所感知，缺乏系统性研究。

**现有痛点**：传统科学计量学主要关注学术引用（内部影响力），忽视了论文在专利、媒体和政策文档等外部渠道的消费情况。现有研究（如 Yin et al. 2022）仅使用二值化指标（是否被引用），无法量化引用强度差异。

**核心矛盾**：NLP 社区正经历从语言学基础到大规模语言模型的转型，但哪些研究主题真正被广泛消费——无论是在学术界内部还是在技术、社会和政策领域——仍不清楚。

**本文目标** 系统量化 NLP 不同研究主题在内部和外部领域的影响力差异，揭示跨领域影响力的相关性和互补性。

**切入角度**：利用 OpenAlex、Reliance on Science、Altmetric、Overton 四个数据源，构建覆盖引用、专利、媒体、政策文档的多维影响力指标。

**核心 idea**：将 NLP 论文影响力从单一学术引用扩展到专利、媒体、政策文档四维度，以归一化影响力指标揭示不同主题在不同领域的消费模式差异。

## 方法详解

### 整体框架

本文是一项大规模科学计量学分析研究。整体流程为：（1）从 ACL Anthology 收集 1979-2024 年 24,821 篇论文；（2）链接到 OpenAlex 获取引用数据（成功映射 21,104 篇）；（3）分别从 Reliance on Science（专利）、Altmetric（媒体）、Overton（政策文档）获取外部引用数据；（4）用 GPT-4o 对论文进行 25 类主题标注；（5）计算各主题在各领域的归一化影响力指标并进行相关性分析。

### 关键设计

1. **归一化影响力指标 Impact(t|d)**:

    - 功能：量化特定主题 $t$ 在特定领域 $d$ 中的影响力
    - 核心思路：$\text{Impact}(t|d) = \frac{\sum_{p \in \mathcal{P}_t} \#\text{citation}(p|d) / |\mathcal{P}_t|}{\sum_{p \in \mathcal{P}} \#\text{citation}(p|d) / |\mathcal{P}|}$，即该主题的平均被引次数除以所有论文的平均被引次数
    - 设计动机：通过归一化消除不同领域绝对引用量差异，使跨领域比较成为可能。相比 Yin et al. 2022 的二值化方法，保留了引用强度信息

2. **多源数据融合**:

    - 功能：整合四个数据源覆盖内部和外部影响力
    - 核心思路：内部用 OpenAlex 学术引用，外部用专利（Reliance on Science, 20,218 条链接）、媒体（Altmetric, 18,586 条链接）、政策文档（Overton, 1,223 条链接）
    - 设计动机：不同外部领域反映不同类型的公众消费需求——专利关注实用技术，媒体关注模型行为，政策文档关注社会影响

3. **GPT-4o 主题标注与质量验证**:

    - 功能：将每篇论文分类到 ACL 2025 CFP 中的 25 个提交主题之一
    - 核心思路：使用 GPT-4o 预测每篇论文的最相关主题 $t_p \in \mathcal{T}$，再通过人工评估验证质量，Human evaluators 之间达到"substantial agreement"（Fleiss' kappa）
    - 设计动机：借助 LLM 实现大规模自动标注，同时用人工评估保证可靠性

4. **高被引预测实验**:

    - 功能：通过实验验证外部影响力与内部影响力的正相关性
    - 核心思路：考察被外部领域引用（至少一次）的论文是否更可能是 top-1% 高被引论文。随机 baseline 命中率为 1%，若被专利引用则为 5.46%，被媒体引用则为 9.26%，被政策文档引用则为 18.29%，三者同时引用则高达 71.88%
    - 设计动机：提供定量证据证明外部影响力可作为内部影响力的预测信号

## 实验关键数据

### 主实验

| 主题 | 引用 Impact | 专利 Impact | 媒体 Impact | 政策文档 Impact |
|------|------------|------------|------------|---------------|
| Language Modeling | >1（最高） | >1（最高） | >1（最高） | >1（第二） |
| Ethics, Bias, Fairness | <1 | 最低 | >1 | >1（最高） |
| Linguistic Foundations | <1 | <1 | <1 | <1 |

### 跨领域相关性分析

| 外部领域 | 与 Citation 的 Pearson 相关系数 |
|---------|-------------------------------|
| Patent | 0.654 |
| Media | 0.725 |
| PolicyDocument | 0.247（去除 Ethics 后 0.599） |

### 高被引预测命中率

| 外部领域组合 | 命中率 |
|-------------|-------|
| 无外部信号（baseline） | 1.00% |
| {Patent} | 5.46% |
| {Media} | 9.26% |
| {PolicyDocument} | 18.29% |
| {Patent, Media} | 26.72% |
| {Patent, Media, PolicyDocument} | 71.88% |

### 关键发现
- 语言建模是唯一在所有内外部领域都过度代表（Impact > 1）的主题
- 伦理/公平主题在政策文档中影响力最高，但在专利中排名最后——形成显著的"外部维度分化"
- 语言学基础（音韵、形态、心理语言学）在所有维度均表现低迷
- 专利偏好实用 NLP 技术（IR、MT、语音），媒体和政策更关注模型行为与社会影响
- 不同外部领域之间存在互补性而非替代性（Patent 和 PolicyDocument 的 Pearson 相关为 -0.140）

## 亮点与洞察
- 首次从多维外部影响力视角系统评估 NLP 论文，揭示了仅看引用数无法捕捉的影响力分化现象，为 NLP 社区的战略方向提供数据支撑
- 高被引预测实验极具说服力——三维外部信号联合使用可将 1% 的随机命中率提升到 71.88%，为论文影响力的早期预测提供了新思路

## 局限与展望
- 外部数据源不完整，不涵盖所有 NLP 论文可能影响的公共渠道
- GPT-4o 主题标注可能存在误差，尽管人工评估表明质量可靠
- 缺乏因果解释——无法确定是学术界引领公众还是公众需求引导学术
- 无法进行时序分析，因部分外部数据源不提供引用时间戳

## 相关工作与启发
- **vs Yin et al. 2022**: 同样研究科学论文的公共使用，但本文使用实际引用次数而非二值化指标，且聚焦 NLP 领域的细粒度主题分析
- **vs Cao et al. 2023**: 只关注专利引用 HCI 论文，本文扩展到专利、媒体、政策文档三个外部领域
- **vs Zhang et al. 2024**: 该综述关注科学 LLM 的应用，本文从科学计量学角度分析 NLP 论文本身的影响力

## 评分
- 新颖性: ⭐⭐⭐⭐ 多维外部影响力分析视角新颖，但方法论本身（归一化引用计数 + 相关性分析）较为直接
- 实验充分度: ⭐⭐⭐⭐ 数据规模大（24K 论文、四个数据源），分析全面，但缺乏因果机制探讨
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑清晰，7 个观察点层层递进，图表直观
- 价值: ⭐⭐⭐⭐ 为 NLP 社区的自我反思和战略规划提供了有价值的数据支持

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Enhancing Transformation from Natural Language to Signal Temporal Logic Using LLMs with Diverse External Knowledge](enhancing_transformation_from_natural_language_to_signal_temporal_logic_using_ll.md)
- [\[ACL 2025\] Natural Language Processing in Support of Evidence-based Medicine: A Scoping Review](natural_language_processing_in_support_of_evidence-based_medicine_a_scoping_revi.md)
- [\[ACL 2025\] Cooperating and Competing Through Natural Language](cooperating_and_competing_through_natural_language.md)
- [\[ACL 2025\] LLM×MapReduce: Simplified Long-Sequence Processing using Large Language Models](llm_mapreduce_simplified_long_sequence_processing.md)
- [\[ACL 2025\] What Makes a Good Natural Language Prompt?](good_natural_language_prompt.md)

</div>

<!-- RELATED:END -->
