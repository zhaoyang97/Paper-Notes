---
title: >-
  [论文解读] PRISM: A Framework for Producing Interpretable Political Bias Embeddings with Political-Aware Cross-Encoder
description: >-
  [ACL 2025][信息检索/RAG][政治偏见嵌入] 提出 PRISM 框架，首次将政治偏见嵌入建模为可解释任务：自动从弱标注新闻语料中挖掘争议性话题及左/右偏见指标作为嵌入维度，再用政治感知交叉编码器为文章在每个话题维度上打分，生成稀疏且语义透明的政治偏见嵌入向量，在 NewsSpectrum 分类准确率达 86.1%（领先 POLITICS 34.8%），同时支持多样化检索。
tags:
  - "ACL 2025"
  - "信息检索/RAG"
  - "政治偏见嵌入"
  - "可解释嵌入"
  - "交叉编码器"
  - "偏见分类"
  - "多样化检索"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/information_retrieval/prism_political_bias_embeddings/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/information_retrieval/prism_political_bias_embeddings/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# PRISM: A Framework for Producing Interpretable Political Bias Embeddings with Political-Aware Cross-Encoder

**会议**: ACL 2025  
**arXiv**: [2505.24646](https://arxiv.org/abs/2505.24646)  
**代码**: [https://github.com/dukesun99/ACL-PRISM](https://github.com/dukesun99/ACL-PRISM)  
**领域**: 信息检索  
**关键词**: 政治偏见嵌入、可解释嵌入、交叉编码器、偏见分类、多样化检索  
**网页版**: [https://papernotes.org/ACL2025/information_retrieval/prism_political_bias_embeddings/](https://papernotes.org/ACL2025/information_retrieval/prism_political_bias_embeddings/)  

## 一句话总结

提出 PRISM 框架，首次将政治偏见嵌入建模为可解释任务：自动从弱标注新闻语料中挖掘争议性话题及左/右偏见指标作为嵌入维度，再用政治感知交叉编码器为文章在每个话题维度上打分，生成稀疏且语义透明的政治偏见嵌入向量，在 NewsSpectrum 分类准确率达 86.1%（领先 POLITICS 34.8%），同时支持多样化检索。

## 研究背景与动机

**领域现状**：语义文本嵌入（Semantic Text Embedding）是 NLP 的基础任务，能将文本编码为向量并通过向量距离度量语义相似性。当前主流嵌入模型（如 SimCSE、AnglE）在通用检索、聚类等任务上表现优异，但它们只编码"内容说了什么"而忽略"立场是什么"——同一事件的两篇报道可能语义高度相似，但政治立场截然相反。

**现有痛点**：针对政治偏见分析，现有方法分为三类，各自存在明显缺陷。POLITICS 等领域专用模型虽然能捕捉偏见信号，但产出的嵌入是黑箱的，无法解释每个维度编码了什么信息。指令跟随模型（InstructOR、InBedder）通过提示词引导嵌入方向，但在政治偏见这类高度主观的任务上效果有限。可解释嵌入方法（CQG-MBQA）用 yes/no 问题作为维度，但无法处理政治观点的复杂性和多维性。

**核心矛盾**：政治偏见分析面临三重困难——(1) 维度复杂性：政治议题不是简单的左/右二分，涉及经济、社会、外交等多个维度，难以人工穷举；(2) 标注稀缺：细粒度的政治立场标注成本极高、主观性强，大规模高质量标注几乎不可行；(3) 黑箱问题：现有偏见模型无法说明"为什么判定某文章右倾"，缺乏透明度。

**本文目标** 设计一个无需细粒度人工标注、能自动发现政治话题并为每个嵌入维度赋予明确语义含义的政治偏见嵌入框架。

**切入角度**：作者观察到新闻语料天然带有弱标注信息——媒体的整体偏见评分（如 AllSides 评级）可以作为远程监督信号。通过聚类+方差分析自动定位争议性话题，再用 LLM 总结每个话题的左/右立场描述作为偏见指标，就可以构建出语义明确的嵌入维度。

**核心 idea**：用"争议性话题 + 左右偏见指标"作为可解释嵌入维度，通过交叉编码器计算文章与每个偏见指标的对齐得分生成稀疏政治偏见嵌入。

## 方法详解

### 整体框架

PRISM 分为两个阶段：第一阶段从弱标注新闻语料中自动挖掘争议性话题及其左/右偏见指标（Controversial Topic Bias Indicator Mining）；第二阶段以挖掘出的话题为嵌入维度，训练政治感知交叉编码器为每篇文章生成结构化偏见向量（Cross-Encoder Political Bias Embedding）。输入是新闻文章原文，输出是稀疏的可解释偏见向量，每个非零维度对应一个具体政治话题，正值表示右倾、负值表示左倾。

### 关键设计

1. **争议性话题挖掘（Controversial Topic Mining）**:

    - 功能：从大规模弱标注新闻语料中自动发现具有意识形态争议的政治话题，并为每个话题生成左/右偏见指标描述
    - 核心思路：先用预训练语义编码器将所有文章编码为向量，再用 k-means 聚类将报道相似话题的文章分组。对每个簇计算 Bias Dispersion（簇内文章偏见评分的方差 $\text{BD}(\bm{R}) = \frac{1}{n}\sum_{i=1}^{n}(r_i - \bar{r})^2$），方差高于阈值 $\tau$ 且文章数超过 $p$ 的簇被识别为争议性话题。最后用 LLM 对簇内样本文章生成中性话题摘要和左/右偏见指标（如"医疗保健改革"话题的左倾指标为"支持扩大公共医疗资助"，右倾指标为"优先削减政府支出"）
    - 设计动机：利用媒体级偏见评分（AllSides）作为弱监督避免人工标注，用方差度量自动筛选真正有争议的话题而非冗余的中性话题

2. **重要话题检索（Important Topic Retrieval）**:

    - 功能：为每篇文章从所有话题中选出最相关且最具偏见区分度的 top-m 个话题，确保嵌入稀疏且聚焦
    - 核心思路：对每个话题计算重要性分数 $\text{Score}(i) = \lambda(\bm{x} \cdot \bm{t}_i) + (1-\lambda)|\bm{x} \cdot \bm{r}_i - \bm{x} \cdot \bm{l}_i|$，其中第一项衡量文章与话题的语义相关度，第二项衡量文章在该话题上左右偏见得分的分歧程度。取分数最高的 top-m 个话题作为该文章的激活维度
    - 设计动机：不是所有政治话题都与每篇文章相关，全维度激活会引入噪声。通过兼顾相关性和偏见区分度的评分函数，只保留真正有信息量的维度，提升嵌入质量和可解释性

3. **政治感知交叉编码器嵌入（Political-Aware Cross-Encoder Embedding）**:

    - 功能：学习文章与偏见指标之间的对齐关系，为每篇文章生成最终的可解释政治偏见向量
    - 核心思路：训练一个交叉编码器 $f_\theta(\bm{a}, \bm{b}) \in (0,1)$，输入文章和偏见指标对，输出对齐得分。使用弱标签训练——文章与同簇匹配立场的偏见指标配对标签为 1，不匹配为 0，跨簇随机话题为负样本标签 0。推理时，对每个激活话题 $i$，计算最终嵌入值 $e_i = s_i^r - s_i^l$（右偏得分减左偏得分），正值表示右倾、负值表示左倾、零值表示中立或无关
    - 设计动机：交叉编码器能捕捉文章与偏见指标之间的细粒度交互（相比双塔编码器），差值设计使嵌入维度具有直观的语义含义，用户可以直接通过非零维度理解文章的立场分布

### 损失函数 / 训练策略

交叉编码器使用 MSE 损失训练，监督信号来自弱标签：同簇匹配立场为正样本（标签 1），同簇不匹配立场和跨簇随机话题为负样本（标签 0）。这种弱监督策略完全绕过了细粒度人工标注的需求，仅依赖媒体级偏见评分即可训练。

## 实验关键数据

### 主实验

在两个大规模新闻数据集上评估政治偏见分类性能，使用嵌入向量训练 SVM 分类器：

| 模型 | 类型 | NewsSpectrum Acc↑ | NewsSpectrum F1-Ma↑ | BigNews Acc↑ | BigNews F1-Ma↑ |
|------|------|------------------|--------------------|--------------|--------------------|
| AnglE | 通用嵌入 | 48.4 | 48.2 | 69.0 | 69.0 |
| InstructOR | 指令嵌入 | 47.9 | 47.7 | 63.7 | 63.7 |
| InBedder | 指令嵌入 | 50.2 | 49.8 | 64.6 | 64.6 |
| CQG-MBQA | 可解释嵌入 | 45.1 | 44.9 | 61.0 | 61.0 |
| POLITICS | 政治专用 | 51.3 | 51.1 | **85.7** | **85.7** |
| **PRISM** | **可解释+政治** | **86.1** | **86.2** | 73.5 | 74.0 |

### 参数敏感性分析

| 参数 | 实验设置 | 发现 |
|------|---------|------|
| 聚类数 $k$ | 10 → 5000 | 性能随 $k$ 增加稳步提升，$k=1000$ 左右达到峰值，之后略有下降 |
| top-m 话题数 | $m=1$ → $m=9+$ | F1-macro 从 $m=1$ 到 $m=9$ 稳步上升，之后趋于平稳 |
| 话题粒度 | 太少 vs 太多 | 太少限制话题多样性，太多引入噪声和冗余 |
| 稀疏激活 vs 全激活 | top-m vs 全部话题 | top-m 检索显著优于使用全部话题，验证选择性激活的必要性 |

### 关键发现

- **通用嵌入完全失效**：AnglE、InstructOR 等通用模型在 NewsSpectrum 上准确率仅 ~48-50%，接近随机猜测，说明政治偏见信号与通用语义几乎正交，需要专门建模
- **PRISM 泛化能力远超 POLITICS**：在 NewsSpectrum（非训练数据）上 PRISM 以 86.1% 大幅领先 POLITICS 的 51.3%（+34.8%）。POLITICS 在 BigNews 上表现更好是因为测试集与训练数据重叠
- **可解释性不以牺牲性能为代价**：PRISM 在保持每个维度语义透明的同时，分类和检索性能均超越黑箱模型，打破了"可解释 = 弱性能"的刻板印象
- **多样化检索双赢**：在 DiversiNews 检索实验中，PRISM 在相同政治多样性水平下保持更高的内容相关性，在相同相关性水平下提供更大的意识形态多样性

## 亮点与洞察

- **弱监督话题挖掘的巧妙设计**：用聚类方差（Bias Dispersion）自动筛选争议性话题是一个简洁有效的策略——高方差自然意味着同一话题存在多种立场，无需任何人工定义。这个思路可迁移到任何需要从弱标注数据中发现对立观点话题的场景
- **差值嵌入的直觉设计**：$e_i = s_i^r - s_i^l$ 这个简单的差值操作将文章在每个话题上的立场编码为一个实数值，正负直接对应左右，零表示无关。这种设计让非技术用户也能直观理解嵌入含义
- **选择性激活保证稀疏性**：通过 top-m 话题检索机制，只有与文章真正相关且具有偏见区分度的维度被激活，其余为零。这既提高了计算效率，也增强了可解释性——用户只需关注少量非零维度

## 局限与展望

- **效率瓶颈**：两阶段设计（话题挖掘 + 交叉编码器逐对打分）计算成本高于标准嵌入模型，尤其是交叉编码器需要对每个激活话题分别计算对齐得分，难以处理超大规模实时场景
- **话题独立性假设**：每个话题维度被视为独立轴，忽略了话题间的依赖关系（如"医疗改革"和"政府开支"高度相关），可能导致嵌入空间中的冗余
- **英语/美国中心**：仅在英语新闻和美国政治光谱上评估，政治维度在不同文化背景下差异巨大（如欧洲多党制），框架的跨文化迁移需要验证
- **话题与立场纠缠**：当前聚类可能将话题内容和意识形态框架混合在一起，未来可通过多视图表示学习或因式分解嵌入显式解耦

## 相关工作与启发

- **vs POLITICS**：POLITICS 通过在 BigNews 上微调 RoBERTa 学习政治偏见特征，但嵌入是黑箱的且严重过拟合训练数据。PRISM 通过显式构建话题维度同时解决了可解释性和泛化两个问题
- **vs CQG-MBQA**：CQG-MBQA 用 yes/no 问题构建可解释嵌入维度，但预定义问题无法覆盖政治偏见的动态复杂性。PRISM 用数据驱动的话题挖掘替代人工设计问题，更适合开放域场景
- **vs 媒体框架分析**：SLAP4SLIP 等工作侧重于概念发现和框架分析，建模意识形态极化但不产出嵌入。PRISM 将框架分析的思路（识别争议话题 + 刻画立场差异）转化为可操作的嵌入生成框架

## 评分

- 新颖性: ⭐⭐⭐⭐ 首次将政治偏见嵌入形式化为可解释任务，话题挖掘+交叉编码器嵌入的组合设计有原创性，但各组件（聚类、交叉编码器、弱监督）本身并非新技术
- 实验充分度: ⭐⭐⭐⭐ 在两个大规模数据集上与5类基线对比，包含分类、检索、case study、参数敏感性分析，但缺少消融实验拆解各组件贡献
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义清晰、动机推导严谨、case study直观有力，整体叙事逻辑性强
- 实用价值: ⭐⭐⭐⭐ 可直接用于新闻偏见分析和多样化推荐系统，但计算效率和跨文化迁移限制了大规模部署

## 亮点

- 首次定义"政治偏见嵌入"任务并提供完整技术框架，每个维度语义明确可解释。
- 完全无需细粒度标注——仅使用媒体级弱标签（AllSides评分）即可学习细粒度话题偏见。
- 在NewsSpectrum上从POLITICS的51.3%提升到86.1%，展示了框架的巨大优势。
- 嵌入满足两个关键可解释性质：选择性激活（仅相关话题非零）和显式偏见表示（正/负值直接对应左/右倾向）。
- 话题挖掘完全自动化，新话题可随新闻语料更新而持续发现。

## 局限性

- 方法依赖于现有的媒体偏见评分（AllSides），而这些评分本身可能存在偏差。
- 目前仅适用于美国左-右政治光谱，多党制或非西方政治体系需重新设计。
- 话题挖掘阶段的聚类数量k和偏见分散度阈值τ需要人工设定。
- 交叉编码器的推理成本高于bi-encoder，大规模新闻流的实时编码可能受限。
- 仅评估了英语新闻语料，跨语言政治偏见嵌入有待探索。

## 相关工作

- **政治偏见分析**: 从二分类 (Iyyer et al., 2014) 到多维度方法 (Kim & Johnson, 2022; Liu et al., 2023)，但缺乏可解释嵌入方案。
- **领域特定嵌入**: 生物医学 (Lee et al., 2020)、金融、科学等领域已有专用模型，POLITICS (Liu et al., 2022) 微调RoBERTa用于政治文本。
- **可解释嵌入**: CQG-MBQA (Sun et al., 2025) 等使用Q&A对作为维度，但不适用于政治偏见的复杂主观性。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] LDIR: Low-Dimensional Dense and Interpretable Text Embeddings with Relative Representations](ldir_low-dimensional_dense_and_interpretable_text_embeddings_with_relative_repre.md)
- [\[ACL 2025\] Evaluation of Attribution Bias in Generator-Aware Retrieval-Augmented Large Language Models](evaluation_of_attribution_bias_in_generator-aware_retrieval-augmented_large_lang.md)
- [\[ACL 2025\] Cross-Lingual Relevance Transfer for Document Retrieval](cross-lingual_relevance_transfer_for_document_retrieval.md)
- [\[ACL 2025\] Enhancing Lexicon-Based Text Embeddings with Large Language Models](enhancing_lexicon-based_text_embeddings_with_large_language_models.md)
- [\[ACL 2025\] Redundancy, Isotropy and Intrinsic Dimensionality of Prompt-Based Text Embeddings](redundancy_isotropy_and_intrinsic_dimensionality_of_prompt-based_text_embeddings.md)

</div>

<!-- RELATED:END -->
