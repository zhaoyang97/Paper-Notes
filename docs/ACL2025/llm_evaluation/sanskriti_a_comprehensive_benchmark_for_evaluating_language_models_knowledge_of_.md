---
title: >-
  [论文解读] SANSKRITI: A Comprehensive Benchmark for Evaluating Language Models' Knowledge of Indian Culture
description: >-
  [ACL 2025][LLM评测][文化基准测试] 构建了覆盖印度全部 36 个行政区域、16 类文化属性、21,853 道 MCQ 的大规模文化知识基准 SANSKRITI，在 11 个 LLM/SLM/ILM 上的零样本评测揭示模型文化知识存在严重的地域和属性不均衡。 领域现状：语言模型在语法和语义层面已非常成熟…
tags:
  - "ACL 2025"
  - "LLM评测"
  - "文化基准测试"
  - "印度文化"
  - "语言模型评测"
  - "多文化NLP"
  - "知识评估"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_evaluation/sanskriti_a_comprehensive_benchmark_for_evaluating_language_models_knowledge_of_/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_evaluation/sanskriti_a_comprehensive_benchmark_for_evaluating_language_models_knowledge_of_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SANSKRITI: A Comprehensive Benchmark for Evaluating Language Models' Knowledge of Indian Culture

**会议**: ACL 2025  
**arXiv**: [2506.15355](https://arxiv.org/abs/2506.15355)  
**代码**: 有 (HuggingFace: 13ari/Sanskriti)  
**领域**: LLM评测  
**关键词**: 文化基准测试, 印度文化, 语言模型评测, 多文化NLP, 知识评估  
**网页版**: [https://papernotes.org/ACL2025/llm_evaluation/sanskriti_a_comprehensive_benchmark_for_evaluating_language_models_knowledge_of_/](https://papernotes.org/ACL2025/llm_evaluation/sanskriti_a_comprehensive_benchmark_for_evaluating_language_models_knowledge_of_/)  

## 一句话总结

构建了覆盖印度全部 36 个行政区域、16 类文化属性、21,853 道 MCQ 的大规模文化知识基准 SANSKRITI，在 11 个 LLM/SLM/ILM 上的零样本评测揭示模型文化知识存在严重的地域和属性不均衡。

## 研究背景与动机

**领域现状**：语言模型在语法和语义层面已非常成熟，但其在教育、治理、医疗等场景中的实际效用取决于对用户所在社会文化语境的理解程度。现有评估基准如 TyDi QA 和 XQUAD 主要聚焦多语言能力——衡量模型能否"读懂不同语言"，但几乎不检验模型是否"理解不同文化"。

**现有痛点**：印度拥有 28 个邦和 8 个联邦属地，各自承载着截然不同的传统、节日、美食、舞蹈和历史叙事。基于全球数据训练的模型往往无法捕捉区域特有的文化细微差别（如喀拉拉邦的 Kathakali 表演或比哈尔邦的 Madhubani 绘画），在涉及区域文化的问答中频繁出错。已有的 DOSA 数据集虽然尝试填补这一空白，但规模较小且未覆盖所有邦和联邦属地。

**核心矛盾**：缺乏一个系统化、大规模、全覆盖的文化知识基准来定量揭示模型在哪些区域和文化维度上存在知识盲区。没有这样的基准，就无法有针对性地改进模型的文化理解能力。

**本文目标** (1) 如何构建一个覆盖印度全部行政区域和多种文化维度的高质量基准？(2) 不同规模和类型的语言模型在文化知识上的表现差距有多大？(3) 模型的文化知识盲区具体分布在哪些区域和属性上？

**切入角度**：作者将"文化理解"操作化为 16 个可量化的文化属性维度（仪式、历史、旅游、美食、舞蹈与音乐等），并设计四种问题类型来从不同角度探测模型的文化知识——从而将模糊的"文化理解"转化为可评测的 MCQ 基准。

**核心 idea**：通过大规模多标注员协作构建覆盖全印度 36 个行政区 × 16 个文化属性的 21K+ MCQ 基准，系统评测并暴露语言模型的文化知识盲区。

## 方法详解

### 整体框架

SANSKRITI 的构建遵循"多源数据收集 → 结构化整理 → 分类型标注 → 交叉验证 → 最终审查"的五阶段流程。输入是来自五个可靠公开平台的原始文化内容，输出是 21,853 道标准化的四选一 MCQ，每道题关联"邦/联邦属地 × 文化属性 × 问题类型"三个维度标签。评测时采用零样本设置，模型直接从选项的输出概率中取最高者作为预测。

### 关键设计

1. **多源结构化数据收集**:

    - 功能：从五个互补的公开平台抓取覆盖印度所有行政区域的文化内容，保障数据的权威性和多样性
    - 核心思路：选取 Wikipedia（经验证的跨领域知识）、Ritiriwaz（地区风俗习惯）、Holidify（文化与地理的关联）、Google Arts & Culture（多媒体文化深度）、Times of India（当代文化视角）五个数据源。采集后的数据按 `"邦名": "属性": "相关内容"` 的三级结构组织，使后续问题生成能够精确对齐区域和属性维度
    - 设计动机：单一数据源容易导致偏差（如 Wikipedia 偏历史、Holidify 偏旅游），五个互补源的交叉覆盖能更全面地捕捉印度文化的多面性，同时结构化存储使标注员能系统性地遍历所有"区域×属性"组合

2. **四类问题类型设计**:

    - 功能：从四个认知角度系统探测模型的文化知识深度和广度
    - 核心思路：将问题分为关联预测（给定文化描述判断所指文化实体）、国家预测（根据文化特征判断所属国家）、通识问答（事实性文化知识问答）和邦预测（根据文化线索定位到具体邦）。四类问题的难度递进——国家预测最容易（粒度粗），邦预测最难（需要精细的区域知识）。每道题四个选项，包含精心设计的干扰项
    - 设计动机：单一问题类型无法全面评估文化理解。国家预测测试"知道这是印度的"，关联预测测试"知道这和什么有关"，通识问答测试"知道具体事实"，邦预测测试"知道属于哪个区域"——四类组合构成从粗到细的评测金字塔

3. **40 人分组标注与交叉验证**:

    - 功能：确保 21K+ 问题的质量、一致性和文化敏感性
    - 核心思路：40 名具有语言学或印度文化专业背景的标注员被分为 4 个子团队（每组 10 人），每组专注一种问题类型。标注完成后，各子团队的输出由另一个子团队交叉验证，最后进行统一终审。标注员接受了题目标准、文化属性定义和文化敏感性的统一培训，75% 为印度本地语言母语者，80% 在其主要语言地区生活超过 15 年
    - 设计动机：专人专类可以提高标注效率和题目质量，交叉验证机制能有效发现歧义和错误。标注员的文化背景保障了题目的地道性和敏感性，避免了刻板印象和文化误读

### 评测设置

所有模型均采用零样本评测，开源模型使用 FP16 精度加贪婪解码，闭源模型通过 API 访问。评估指标为准确率（accuracy），通过比较各选项的输出概率取最高者作为预测。

## 实验关键数据

### 主实验：11 个模型整体表现

| 模型 | 类型 | 参数量 | 平均准确率 |
|------|------|--------|-----------|
| GPT-4o | LLM | 闭源 | **0.87** |
| Llama-3.1-70B-Instruct | LLM | 70B | 0.86 |
| Qwen2.5-72B-Instruct | LLM | 72B | 0.84 |
| Phi-3-medium-4k-Instruct | LLM | 14B | 0.77 |
| Qwen2-1.5B-Instruct | SLM | 1.5B | 0.74 |
| Mistral-7B-Instruct | LLM | 7B | 0.70 |
| Llama-3.2-3B-Instruct | SLM | 3B | 0.52 |
| Gemma-2-2B-Instruct | SLM | 2B | 0.48 |
| Navarasa-2.0 | ILM | - | 0.40 |
| OpenHathi-7B-Instruct | ILM | 7B | 0.32 |
| SmolLM-1.7B-Instruct | SLM | 1.7B | 0.16 |

### 按问题类型的细粒度表现

| 问题类型 | GPT-4o | Llama-3.1-70B | Qwen2.5-72B | Phi-3-medium | Qwen2-1.5B | SmolLM-1.7B |
|---------|--------|---------------|------------|-------------|------------|-------------|
| Association | 0.82 | **0.85** | 0.80 | 0.71 | 0.75 | 0.18 |
| State Prediction | 0.80 | 0.78 | 0.72 | 0.70 | 0.51 | 0.18 |
| GK Prediction | **0.96** | 0.93 | 0.94 | 0.85 | 0.82 | 0.16 |
| Country Prediction | 0.93 | 0.88 | 0.92 | 0.84 | 0.90 | 0.13 |

### 关键发现

- **LLM 全面领先但内部差距显著**：GPT-4o（0.87）和 Llama-3.1-70B（0.86）几乎并驾齐驱，但 Mistral-7B 仅 0.70，说明参数量不是文化知识的唯一决定因素，训练数据中文化内容的覆盖度更关键。
- **SLM 的惊喜**：Qwen2-1.5B 仅 15 亿参数却达到 0.74 准确率，超过了 7B 的 Mistral，表明小模型在特定领域知识上可以超越大模型。尤其在 Country Prediction 上 Qwen2-1.5B（0.90）几乎追平 GPT-4o（0.93）。
- **印度本土模型（ILM）表现最差**：Navarasa-2.0（0.40）和 OpenHathi（0.32）远低于通用 SLM，说明"本土化开发"不等于"文化知识丰富"，可能是训练数据质量或规模不足。
- **地域偏差明显**：模型对东北部邦（锡金、阿鲁纳恰尔邦、特里普拉邦）和比哈尔邦、贾坎德邦表现不佳，但对德里、马哈拉施特拉邦等国际知名地区表现较好。拥有全球知名城市的邦更容易被模型"记住"。
- **属性维度不均衡**：宗教、医药、常识类准确率普遍较高，但服饰、美食、艺术类问题挑战更大——这些属性更依赖区域特异性知识。
- **问题类型难度阶梯**：GK 类最高（粗粒度事实）→ Country 类（国家级判断）→ Association 类（语义关联）→ State 类最低（需要精细区域知识），验证了四类问题的难度递进设计。

## 亮点与洞察

- **规模与系统性**：21,853 个问答对覆盖全部 36 个行政区域和 16 个文化维度，是同类数据集中规模最大、覆盖最全的。这种系统性使得研究者可以做"区域 × 属性 × 问题类型"的三维分析，精确定位模型的文化知识短板。
- **参与式标注设计**：借鉴 HCI 中的参与式研究方法，采用 Taboo 游戏变体来激发标注员提供更深层的文化知识，而非只生成表面事实题。这一思路可迁移到其他文化基准的构建。
- **GPT-4o 错误分析的启发性**：作者分析了 GPT-4o 答对和答错的案例，发现模型依赖关键词与文化实体的强语义关联来作答。当文化线索模糊（如"拉达克的主要生计"）或选项存在语义重叠（如"喜马拉雅之地" vs "众神寓所"）时模型失败——这为改进模型的文化推理能力指明了方向。

## 局限与展望

- **仅英语问答**：印度拥有 22 种官方语言，许多文化概念在本地语言中有更自然的表达。纯英语问答可能低估了模型在对应语言中的文化理解，也忽略了代码混合场景
- **MCQ 的固有局限**：四选一格式只测试识别能力而非生成能力，模型可能通过排除法或关键词匹配蒙对答案，难以真正评估深层文化理解
- **部分区域数据量偏少**：查谟和克什米尔等地的题目数量有限（约 300 题），影响评估的统计置信度
- **缺乏视觉维度**：印度文化中有大量视觉元素（舞蹈姿态、服饰图案、建筑风格），纯文本 MCQ 无法评测多模态文化理解
- 未来可构建多语言版本和 VQA 版本以弥补上述不足

## 相关工作与启发

- **vs DOSA**：同样聚焦印度文化评测，但 DOSA 规模较小且未覆盖全部行政区域。SANSKRITI 在规模（21K vs 数千）和地理覆盖（36 区 vs 部分）上全面超越，但 DOSA 更关注社会产物的深层语义，而 SANSKRITI 偏事实性问答
- **vs CVQA**：CVQA 是跨文化多语言视觉问答基准，覆盖多国但每个文化的深度有限。SANSKRITI 放弃了视觉和多国覆盖，换取对单一文化的极致深度
- **vs LoFTI**：LoFTI 评估模型对印度本地化事实的准确性，侧重翻译和本地化场景；SANSKRITI 更侧重文化维度的系统性覆盖

## 评分

| 维度 | 分数 (1-5) | 理由 |
|------|-----------|------|
| 新颖性 | ⭐⭐⭐ | 数据集的规模和覆盖面是核心贡献，但"构建 MCQ 基准 + 跑模型"的范式本身较常规 |
| 实验充分度 | ⭐⭐⭐⭐ | 11 个模型 × 4 类问题 × 36 区域 × 16 属性的多维分析比较系统，错误分析也有启发性 |
| 写作质量 | ⭐⭐⭐⭐ | 结构清晰，数据呈现丰富，但 Related Work 部分可以更紧凑 |
| 价值 | ⭐⭐⭐⭐ | 填补了印度文化知识评测的重要空白，数据集已公开，对后续研究有直接推动作用 |

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] EvoWiki: Evaluating LLMs on Evolving Knowledge](evowiki_evaluating_llms_on_evolving_knowledge.md)
- [\[ACL 2025\] ELABORATION: A Comprehensive Benchmark on Human-LLM Competitive Programming](elaboration_competitive_programming.md)
- [\[ACL 2025\] Batayan: A Filipino NLP Benchmark for Evaluating Large Language Models](batayan_a_filipino_nlp_benchmark_for_evaluating_large_language_models.md)
- [\[ACL 2025\] PhysReason: A Comprehensive Benchmark towards Physics-Based Reasoning](physreason_a_comprehensive_benchmark_towards_physics-based_reasoning.md)
- [\[ACL 2025\] CFBench: A Comprehensive Constraints-Following Benchmark for LLMs](cfbench_a_comprehensive_constraints-following_benchmark_for_llms.md)

</div>

<!-- RELATED:END -->
