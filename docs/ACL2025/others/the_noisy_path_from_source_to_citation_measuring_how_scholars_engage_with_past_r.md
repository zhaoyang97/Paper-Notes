---
title: >-
  [论文解读] The Noisy Path from Source to Citation: Measuring How Scholars Engage with Past Research
description: >-
  [ACL 2025][citation fidelity] 构建大规模计算流水线量化学术引用的忠实度（fidelity），分析 1300 万引用句对揭示了影响引用忠实度的关键因素，并通过准因果实验证实了"电话效应"——低忠实度中间引用会导致后续引用进一步失真。 领域现状：学术引用被广泛用于评估研究影响力和追踪知识流动…
tags:
  - "ACL 2025"
  - "citation fidelity"
  - "telephone effect"
  - "bibliometrics"
  - "scientific information change"
  - "knowledge transmission"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/others/the_noisy_path_from_source_to_citation_measuring_how_scholars_engage_with_past_r/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/others/the_noisy_path_from_source_to_citation_measuring_how_scholars_engage_with_past_r/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# The Noisy Path from Source to Citation: Measuring How Scholars Engage with Past Research

**会议**: ACL 2025  
**arXiv**: [2502.20581](https://arxiv.org/abs/2502.20581)  
**代码**: [hongcchen/citation](https://github.com/hongcchen/citation)  
**领域**: 计量文献学 / 科学引用分析  
**关键词**: citation fidelity, telephone effect, bibliometrics, scientific information change, knowledge transmission  
**网页版**: [https://papernotes.org/ACL2025/others/the_noisy_path_from_source_to_citation_measuring_how_scholars_engage_with_past_r/](https://papernotes.org/ACL2025/others/the_noisy_path_from_source_to_citation_measuring_how_scholars_engage_with_past_r/)  

## 一句话总结

构建大规模计算流水线量化学术引用的忠实度（fidelity），分析 1300 万引用句对揭示了影响引用忠实度的关键因素，并通过准因果实验证实了"电话效应"——低忠实度中间引用会导致后续引用进一步失真。

## 研究背景与动机

**领域现状**：学术引用被广泛用于评估研究影响力和追踪知识流动。研究者通常依赖原始引用计数，隐含假设所有引用在性质上是相似的。然而大量文献已经显示引用在类型和忠实度上存在显著差异——引用可能转述、概括甚至歪曲原始研究发现。

**现有痛点**：(1) 已有引用分析主要聚焦于引用意图/功能分类（如 Jurgens et al. 2018; Cohan et al. 2019），而非引用对原始信息的保真程度；(2) 少量引用忠实度研究依赖人工标注，规模受限（如 Cobb et al. 2024 仅检查 3347 条引用声明，发现约 19% 存在误表述）；(3) 测量引用忠实度超越了标准语义相似度——需要捕捉抽象层次、不确定性和上下文适当性等科学文本特有的细微差别。一个典型案例：1980 年一封关于住院患者阿片类药物成瘾率的简短文献被后续反复引用为"阿片类处方安全"的证据，到 2017 年已被引用 600+ 次，但仅不到 20% 的引用提及了原始研究的关键限定条件。

**核心矛盾**：学术界普遍使用引用计数作为研究评价和知识流动的核心指标，但引用本身的信息保真度参差不齐——如果引用普遍存在信息丢失或歪曲，那么基于引用计数的评价体系和知识追踪机制的可靠性就值得质疑。

**本文目标** (1) 构建可大规模运行的引用忠实度计算流水线，克服人工标注的规模限制；(2) 系统揭示哪些因素（时间距离、学科距离、可及性、团队特征）影响引用忠实度；(3) 通过准因果实验检验"电话效应"——中间引用是否会导致后续引用对原始信息的进一步失真。

**切入角度**：将引用忠实度概念化为作者对被引文献"参与深度"（engagement）的反映，利用 Wright et al. (2022) 的科学信息变化度量模型在句子级别量化引用与原始声明之间的信息保真程度，并通过精确匹配的准实验设计建立因果推断。

**核心 idea**：大规模量化引用忠实度并揭示其系统性差异——近距离、高可及性引用更忠实，中间引用的"电话效应"会传播和放大信息失真。

## 方法详解

### 整体框架

端到端引用忠实度计算流水线：(1) 从 S2ORC 语料库（1.36 亿篇论文元数据、4200 万篇全文）中提取引用句对——施引论文的报告性引用句 + 被引论文的对应声明句；(2) 使用句子级别科学信息变化度量评估每个引用句对的忠实度（1-5 分）；(3) 通过回归分析揭示影响忠实度的系统性因素；(4) 通过约 50K 论文对的精确匹配准因果实验检验"电话效应"假设。最终生成约 1300 万个引用句对用于分析。

### 关键设计

1. **引用句对构建流水线**:
    - 功能：从大规模全文语料中自动提取高质量的引用-声明句对
    - 核心思路：从施引论文中筛选单源引用（句末括号引用）→ 用 SciBERT 微调的分类器识别背景引用（F1=0.81）→ 从被引论文中用 RoBERTa 微调的分类器提取结果/结论句（F1=0.92）→ 使用 upper-bound 方法匹配（取施引句与被引论文所有声明句的最高忠实度分数作为该引用对的忠实度代理值）
    - 设计动机：聚焦于报告性背景引用（最可能转述原始发现的引用类型），upper-bound 匹配确保捕捉最佳情况下的忠实度

2. **科学信息变化度量**:
    - 功能：在句子级别量化两个语义相似句子描述同一科学声明的程度
    - 核心思路：采用 Wright et al. (2022) 的模型，基于 MPNet 微调，1-5 分评分。不同于标准语义相似度，该度量专为科学文本设计，捕获主题对齐、抽象程度变化、不确定性表达和上下文适当性等维度
    - 设计动机：标准 NLI 或 STS 模型无法区分"合理概括"与"信息丢失/歪曲"——科学信息变化度量更精确匹配引用忠实度的需求

3. **"电话效应"准因果实验设计**:
    - 功能：检验中间引用是否因果性地导致后续引用信息失真
    - 核心思路：找到约 50K 论文对 (C, D)——都引用原始论文 A 的同一声明，但 C 额外引用了中间论文 B（也引用 A），D 仅引用 A。按发表年份和学科领域精确匹配 C 和 D，比较两组对 A 的引用忠实度
    - 设计动机：精确匹配控制混淆因素，以"引用中间论文"作为"受中间论文影响"的代理变量

### 损失函数 / 训练策略

- SciBERT 引用功能分类器：二分类交叉熵损失（背景引用 vs 非背景引用），F1=0.81
- RoBERTa 话语分类器：五分类交叉熵损失（方法/背景/目标/结果/结论），F1=0.92
- 科学信息变化模型（MPNet 微调）：句子嵌入点积上的交叉熵损失，MSE=0.489，Pearson=76.48

## 实验关键数据

### 主实验：引用忠实度影响因素（回归分析，~1300 万引用句对）

| 因素 | 对引用忠实度的影响 | 效应方向 |
|------|-------------------|---------|
| 自引 vs 非自引 | 自引忠实度显著更高 | **正相关** |
| 领域内 vs 跨领域 | 领域内引用忠实度更高 | **正相关** |
| 开放获取 vs 非开放获取 | 开放获取被引论文忠实度更高 | **正相关** |
| 发表时间间隔 | 间隔越短忠实度越高 | **负相关** |
| 第一作者 H-index | 资历越高忠实度越低 | **负相关** |
| 末位作者 H-index | 无显著相关 | 不显著 |
| 团队规模 | 中等规模团队忠实度最高 | **倒U型** |

### "电话效应"准因果实验（~50K 论文对）

| 实验组 | 对原始论文 A 的引用忠实度 | 差异 |
|--------|------------------------|------|
| 对照组（仅引用 A） | 基线 | - |
| 处理组（引用 A + 中间论文 B） | **低 0.06** | 显著下降 |
| 处理组·B 对 A 高忠实度（>4分） | 最小下降 | 微弱效应 |
| 处理组·B 对 A 中忠实度（3-4分） | 中等下降 | 中等效应 |
| 处理组·B 对 A 低忠实度（<3分） | **最大下降** | 强效应 |

### 关键发现

- 引用忠实度分布近似正态，多数集中在 **3.5 左右**（1-5 分尺度），说明大多数引用存在一定程度的信息变化
- 距离越近（时间、学科、作者自身）的引用忠实度越高，支持了"参与深度"假说
- 第一作者资历增加反而降低忠实度（**显著负相关**），可能反映资深研究者更依赖经验启发式而非直接阅读原文
- 电话效应实验证实了 **H1**（中间源降低忠实度，下降 0.06 分）和 **H2**（中间源忠实度越低，后续失真越严重）

## 亮点与洞察

- 将科学引用忠实度从小规模定性讨论提升为 1300 万句对的大规模定量度量
- 准因果实验设计巧妙地揭示了引用链中的信息衰减机制——"电话游戏"效应
- 研究发现对学术评价体系（不应仅看引用数量）和科学传播实践有重要启示
- 发现"第一作者资历越高引用忠实度反而越低"是反直觉但重要的洞察

## 局限与展望

- 仅使用单句作为引用上下文窗口，实际引用可能跨越多句或仅为简短从句
- upper-bound 匹配方法可能高估忠实度（最高分不一定是作者实际引用的声明）
- 忠实度评分是聚合度量，无法区分合理概括、选择性报告与实质性误表述
- 分析基于英语论文（S2ORC），跨语言和学科特异性未充分覆盖
- 以"引用中间论文"作为"阅读中间论文"的代理，但引用不等于阅读

## 相关工作与启发

- **引用分类**：Teufel et al. 2006; Jurgens et al. 2018; Cohan et al. 2019 — 引用功能/意图分析
- **引用误用**：Greenberg 2009（假说通过肯定性引用链转变为"事实"）、Simkin & Roychowdhury 2005（70-90% 引用是复制的）
- **科学信息变化度量**：Wright et al. 2022 — 本文核心度量模型的来源
- **启发**：该流水线思路可迁移到检测 LLM 生成文本中引用幻觉（hallucination）的场景

## 评分

| 维度 | 分数 |
|------|------|
| 新颖性 | ⭐⭐⭐⭐⭐ |
| 技术深度 | ⭐⭐⭐⭐ |
| 实验充分度 | ⭐⭐⭐⭐⭐ |
| 写作质量 | ⭐⭐⭐⭐ |
| 实用价值 | ⭐⭐⭐⭐ |

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] CiteEval: Principle-Driven Citation Evaluation for Source Attribution](citeeval_principle-driven_citation_evaluation_for_source_attribution.md)
- [\[ACL 2025\] Research Borderlands: Analysing Writing Across Research Cultures](research_borderlands_analysing_writing_across_research_cultures.md)
- [\[ACL 2025\] Using Source-Side Confidence Estimation for Reliable Translation into Unfamiliar Languages](using_source-side_confidence_estimation_for_reliable_translation_into_unfamiliar.md)
- [\[ACL 2025\] MIR: Methodology Inspiration Retrieval for Scientific Research Problems](mir_methodology_inspiration_retrieval_for_scientific_research_problems.md)
- [\[ACL 2025\] Mapping the Podcast Ecosystem with the Structured Podcast Research Corpus](mapping_the_podcast_ecosystem_with_the_structured_podcast_research_corpus.md)

</div>

<!-- RELATED:END -->
