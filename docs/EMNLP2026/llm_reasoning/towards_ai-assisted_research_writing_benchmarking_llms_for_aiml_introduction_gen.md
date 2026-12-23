---
title: >-
  [论文解读] Towards AI-Assisted Research Writing: Benchmarking LLMs for AI/ML Introduction Generation
description: >-
  [EMNLP 2026][Reasoning][科学引言生成] 本文提出了首个系统化评估大语言模型学术论文引言生成能力的大规模基准 SciIG，构建了涵盖 NAACL 2025 和 ICLR 2025 共 3,900 篇论文的高质量双语评估语料，并设计包含公式指标、LLM 裁判和人工评估的 30 项多维评测体系，揭示了 LLaMA 4-Maverick 与多样本提示在学术引言生成中的核心优势与局限。
tags:
  - "EMNLP 2026"
  - "Reasoning"
  - "科学引言生成"
  - "学术写作基准"
  - "多输入生成"
  - "引文忠实度"
  - "LLM评估"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/llm_reasoning/towards_ai-assisted_research_writing_benchmarking_llms_for_aiml_introduction_gen/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/llm_reasoning/towards_ai-assisted_research_writing_benchmarking_llms_for_aiml_introduction_gen/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Towards AI-Assisted Research Writing: Benchmarking LLMs for AI/ML Introduction Generation

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1288/)  
**代码**: [https://kgarg8.github.io/emnlp26-sciig/](https://kgarg8.github.io/emnlp26-sciig/)  
**领域**: LLM推理  
**关键词**: 科学引言生成, 学术写作基准, 多输入生成, 引文忠实度, LLM评估  
**网页版**: [https://papernotes.org/EMNLP2026/llm_reasoning/towards_ai-assisted_research_writing_benchmarking_llms_for_aiml_introduction_gen/](https://papernotes.org/EMNLP2026/llm_reasoning/towards_ai-assisted_research_writing_benchmarking_llms_for_aiml_introduction_gen/)  

## 一句话总结

本文提出了首个系统化评估大语言模型学术论文引言生成能力的大规模基准 SciIG，构建了涵盖 NAACL 2025 和 ICLR 2025 共 3,900 篇论文的高质量双语评估语料，并设计包含公式指标、LLM 裁判和人工评估的 30 项多维评测体系，揭示了 LLaMA 4-Maverick 与多样本提示在学术引言生成中的核心优势与局限。

## 研究背景与动机

随着生成式人工智能和大型语言模型（LLM）的迅猛发展，利用模型辅助学术研究与写作已成为研究者提升生产力的重要探索方向。尤其是在人工智能与机器学习领域，论文产出量呈现出前所未有的指数级爆发——以 2026 至 2027 年的学术周期为例，AAAI 2027 投稿量突破 50,000 篇，EMNLP 2026 超过 17,000 篇，ICLR 2026 达 19,000 篇，而 NeurIPS 2026 更是超过 40,000 篇。在如此庞大的学术生产规模下，研究人员在撰写论文引言时面临着巨大的心智负担，不仅需要精准阐明研究动机、边界与核心贡献，更必须遵循严谨的学术论证范式，并将自身工作精确锚定于最新文献脉络之中。

然而，现存的学术文本生成与多文档摘要（MDS）研究往往局限于单一文档总结、全景综述梳理（如 SurveyGen、AutoSurvey）或人机交互式草稿润色，缺乏针对“科研引言”这一高度约束性文类的独立且可复现的评测基准。现有 LLM 在实际起草学术引言时，经常出现事实脱靶、叙事断裂、行文缺乏学术规范以及引文幻觉与上下文误配等致命缺陷。更关键的是，过往公开学术生成数据集（如 Multi-XScience、LDKP）收录的论文大多早于主流 LLM 的预训练时间截点，极易引发严重的数据污染与记忆作弊；而网络上充斥的写作提示经验帖亦普遍缺乏严格的实验控制与高阶评测。

为了打破这一僵局，科学引言生成（Scientific Introduction Generation, SciIG）任务亟需一套严格控制时间截点、输入边界明确、并能全面覆盖微观字面匹配与宏观逻辑严谨性的评测框架。**本文的核心 idea 是：将科学引言生成形式化为基于论文标题、摘要与结构化相关工作元数据的条件生成任务，构建时间截点后由 3,900 篇顶会论文组成的 SciIG 基准，并通过涵盖 30 项表面字面、高阶语义、引文准确度及 LLM 评判的多维评测体系，系统解构主流模型在多层级提示策略下的学术写作边界。**

## 方法详解

### 整体框架

科学引言生成（SciIG）被严格形式化为一个多输入条件文本生成问题。给定目标论文的标题 $T$、摘要 $A$ 以及 $k$ 篇相关工作构成的集合 $R = \{r_1, r_2, \dots, r_k\}$（其中每项 $r_i$ 包含该引文的标题、摘要与作者列表），模型的目标是学习条件映射 $f: (T, A, R) \mapsto I$，生成符合学术规范的连贯引言 $I$。输入要素严格对应 Swales 的 CARS 经典学术引言修辞模型：相关文献 $R$ 支撑“建立研究领地”与“识别文献空白”，摘要 $A$ 承载“提出核心贡献”，而标题 $T$ 则界定“研究主题框架”。评测流程由端到端数据集构建管线（数据抓取、Grobid 解析、引文提取映射、Semantic Scholar 元数据增强）、多层级提示策略生成，以及涵盖 30 项指标的综合评测体系紧密协同驱动。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    subgraph DataPipeline["三阶段数据集构建与元数据增强"]
        direction TB
        A["顶会论文 PDF 采集<br/>NAACL 2025 & ICLR 2025"] --> B["Grobid 解析与引文抽取<br/>TEI-XML 解析 + 正则定位引用串"]
        B --> C["引文映射与两阶段 API 补全<br/>LLaMA4 匹配文献 + S2 API 补全摘要作者"]
    end
    DataPipeline --> D["结构化输入三元组 (T, A, R)<br/>标题 + 摘要 + JSON 关联文献元数据"]
    subgraph PromptingEng["分层提示策略空间设计"]
        direction TB
        E["指令级提示<br/>Short / Medium / Elaborate / AutoCoT"]
        F["少样本提示<br/>Zero-Shot / 1-Shot / 2-Shot / 3-Shot"]
    end
    D --> PromptingEng
    PromptingEng --> G["SOTA 模型推理生成<br/>LLaMA4-Maverick / Gemma-3 / Mistral / DeepSeek / GPT-4o"]
    G --> H["三位一体多维综合评估体系<br/>公式指标 + LLM-as-a-Judge + 盲审人工评测"]
    H --> I["引言生成质量报告与写作边界洞察"]
```

### 关键设计

**1. 三阶段数据集构建管线：解决大规模学术论文引文上下文自动化解析与对齐难题**

直接从学术 PDF 中提取高保真引言与对应文献存在排版杂乱、引文格式非标等工程障碍。论文设计了包含五个离散步骤的三阶段构建管线：第一阶段通过 S2ORC grobid2json 工具将官方录用与 arXiv PDF 解析为 TEI-XML 结构化 JSON；第二阶段采用针对 “Author et al., Year” 句式的正则表达式从引言初稿中抽取上下文引用串，随后利用 LLaMA 4-Maverick 依据参考文献表进行高精度 JSON 匹配（将引用缩写对齐至完整参考文献条目）；第三阶段针对解析出的引用标题，串联非官方 Semantic Scholar 端点（支持标题大小写与标点符号标准化）与官方 Graph API（设定标题相似度阈值 $\ge 0.85$ 兜底过滤），补全每篇引文的摘要与作者列表。该管线从 59,619 次引用检索中实现了高达 94.0% 的引用对齐率，为 3,900 篇高质量论文提供了完整的结构化输入。

**2. 层次化提示策略空间：系统解构指令复杂度与示例数量对学术生成的权衡**

为探索模型在学术写作中对指导性约束的响应规律，论文横跨两套范式设计了七种差异化提示策略：指令层级包含 Minimal 引导的 Short 提示、侧重空白与文献整合的 Medium 提示、强制执行严格四段论（100–150词/段，依次递进：领域全景、文献空白、本文贡献、价值总结）的 Elaborate 提示，以及通过单次前向自主推理中间子任务（背景提炼、难点推演、贡献规划）的 AutoCoT 提示；示例层级则基于独立留出集构建 Zero-Shot、One-Shot、Two-Shot 与 Three-Shot 设定。该设计将结构化模板约束与少样本上下文学习解耦，使评测能够精确剥离格式驱动、逻辑链驱动与范例驱动的边际收益。

**3. 三位一体多维评估体系：融合确定性公式指标、LLM 裁判与双盲人工评审**

单一评估指标无法兼顾微观词汇保真度与宏观论证科学性。评估框架涵盖七大维度共 30 项指标：在字面重合度（ROUGE-1/2/L、BLEU、METEOR）之外，语义相似度引入基于 Longformer 嵌入掩码均值池化的上下文相关性指标（Contextual Relevance）：

$$\text{Contextual Relevance} = \frac{1}{n}\sum_{i=1}^{n}\frac{\mathbf{g}\cdot \mathbf{c}_i}{|\mathbf{g}||\mathbf{c}_i|} + \epsilon$$

其中 $\mathbf{g}$ 为生成引言嵌入向量，$\mathbf{c}_i$ 分别为标题、摘要及各篇参考文献的文本嵌入向量。内容覆盖度细分为匹配真实引言的参考依赖覆盖率（RBC）与仅匹配输入上下文的无参考覆盖率（RFC）；忠实度与一致性通过基于 KeyBERT 提取 Porter 词干匹配的实体短语比率计算；引文准确度由 LLaMA 4 提取引用串计算精确率（Precision）与召回率（Recall）；最后，叙述流畅度由 GPT-2 计算困惑度（Perplexity），并结合 GPT-4o 裁判（输出 0–1 得分与结构化理由）及作者团队在 80 份产出上的 10 项定性盲审评分，形成全链路闭环验证。

### 评估基准与实验设计

基准精选自 NAACL 2025（800 篇，平均引言 597.1 词）与 ICLR 2025（3,100 篇，平均引言 771.1 词）两大会议。评测对象涵盖 5 款兼具开源与闭源特性的代表性模型：LLaMA 4-Maverick (17B-128E MoE，具备 1M 上下文)、DeepSeek-V3-0324 (671B MoE)、Mistral-Small-3.1-24B、Gemma-3-12B-it 与 GPT-4o。所有解码实验统一部署核采样生成（Temperature $T=0.7$，Top-$p=0.95$），并固定随机种子以剥离采样方差。人工评审在 20 篇代表作对应的 80 篇生成结果上，对忠实度、一致性、逻辑流、抗幻觉、文献语境、动机明晰度、贡献凝练度等 10 项细粒度准则进行 1–5 星级独立打分。

## 实验关键数据

### 主实验

各模型在 NAACL 2025 与 ICLR 2025 测试集上基于 Elaborate 提示策略的性能表现如下表所示（困惑度 Perplexity 越低越优）：

| 数据集 | 评测模型 | ROUGE-1 | ROUGE-L | Contextual Relevance | RBC (引用覆盖) | Citation Precision | Perplexity (↓) | LLM-as-a-Judge 叙述质量 |
|---|---|---|---|---|---|---|---|---|
| **NAACL 2025** | DeepSeek-V3 | 0.4161 | 0.1649 | 0.9691 | 0.4435 | 0.8819 | 28.5031 | 0.8892 |
| | Gemma-3-12B | 0.4361 | 0.1725 | 0.9684 | 0.4513 | 0.9049 | 32.3897 | 0.8888 |
| | **LLaMA 4-Maverick** | **0.4402** | **0.1765** | **0.9694** | **0.4845** | 0.8889 | **18.4870** | **0.9001** |
| | Mistral-Small-3.1 | 0.4388 | 0.1754 | 0.9696 | 0.4692 | **0.9097** | 25.6458 | 0.8928 |
| | GPT-4o | 0.4282 | 0.1531 | 0.9687 | 0.4713 | 0.8686 | 21.8494 | **0.9004** |
| **ICLR 2025** | DeepSeek-V3 | 0.3863 | 0.1700 | 0.9696 | 0.4461 | 0.8965 | 36.9546 | 0.8835 |
| | Gemma-3-12B | **0.4342** | 0.1715 | 0.9700 | 0.4732 | 0.8822 | 29.1004 | 0.8899 |
| | **LLaMA 4-Maverick** | 0.4298 | 0.1689 | 0.9707 | **0.4794** | 0.8942 | **21.1194** | **0.8986** |
| | Mistral-Small-3.1 | 0.4326 | **0.1894** | **0.9713** | 0.4725 | **0.9357** | 29.2585 | 0.8907 |
| | GPT-4o | 0.4154 | 0.1830 | 0.9729 | 0.4697 | 0.9238 | 22.0046 | **0.9006** |

### 消融实验

针对前序表现最优的 LLaMA 4-Maverick，在 NAACL 2025 数据集上对输入元数据组件（仅标题、标题+摘要、标题+摘要+相关工作）以及提示策略进行系统消融：

| 提示策略 | 输入配置 | ROUGE-1 | BERTScore | Contextual Relevance | RBC (引用覆盖) | Citation Recall | Citation Precision | Perplexity (↓) |
|---|---|---|---|---|---|---|---|---|
| **Elaborate** | 仅 Title | 0.3545 | 0.8324 | 0.9651 | 0.3918 | 0.0918 | 0.2399 | **14.5978** |
| | Title + Abstract | 0.4093 | 0.8408 | 0.9657 | 0.4805 | 0.1199 | 0.3610 | 19.9132 |
| | **T + A + Related** | **0.4402** | **0.8448** | **0.9684** | **0.4845** | **0.5574** | **0.9357** | 18.4870 |
| **Medium** | 仅 Title | 0.3356 | 0.8235 | 0.9633 | 0.3878 | 0.0001 | 0.0012 | **16.6799** |
| | Title + Abstract | 0.3949 | 0.8320 | 0.9650 | 0.4715 | 0.0039 | 0.0175 | 20.7426 |
| | **T + A + Related** | **0.4513** | **0.8471** | **0.9690** | **0.4697** | **0.6193** | **0.8548** | 26.2687 |
| **Few-Shot (T+A+R)**| Zero-Shot (Elaborate) | 0.4402 | 0.8448 | **0.9684** | 0.4845 | 0.5574 | 0.9357 | **18.4870** |
| | One-Shot | 0.4418 | 0.8486 | 0.9677 | 0.4935 | 0.5930 | 0.9506 | 19.1426 |
| | Two-Shot | 0.4440 | **0.8496** | 0.9674 | 0.4913 | **0.6083** | 0.9470 | 23.0976 |
| | **Three-Shot** | **0.4460** | 0.8492 | 0.9681 | **0.4985** | 0.6076 | **0.9515** | 19.6214 |

### 关键发现

- **相关文献输入的决定性作用**：输入配置消融显示，引入相关文献元数据（Related Works）使引文召回率发生量级跃迁（Elaborate 下由 0.1199 暴增至 0.5574），引文精确率从 0.3610 激增至 0.9357，证明 LLM 必须依赖显式提供的外部文献元数据才能准确锚定学术共同体上下文，否则无法仅凭摘要凭空推测关联工作。
- **少样本学习的边际效用递减**：少样本提示分析表明，Three-Shot 提示在字面重叠度和无参考覆盖度上稳定超越少于 3 个样本的设置，人工评测亦显示其在思维逻辑流（4.60 分）与方法论阐述（4.25 分）上表现最佳；然而指标增益在 Two-Shot 之后显著趋缓，体现了示例注入的饱和效应。
- **AutoCoT 推理的流畅度代价**：思维链推理（AutoCoT）大幅提升了关键短语忠实度（0.3610），但显著抬高了困惑度并降低了人工评测中的总体得分（忠实度 4.11 vs. 3-shot 4.70），表明模型在单次生成中强行推导内部推理链容易破坏学术叙事的连贯性。
- **结构化归纳的局限与结论化倾向**：人工定性评审与个案分析揭示，无论开源模型还是闭源 GPT-4o，在缺少正文具体实验与方法章节支撑时，生成的引言末段普遍退化为“结论式套话”（Conclusion-like text），且无法自行反演作者在正文中针对特定研究问题（Research Questions）设立的细粒度论证脉络。

## 亮点与洞察

- **构建首个 post-cutoff 学术引言专门评测基准**：严格限定 NAACL 2025 与 ICLR 2025 论文源，从物理层面规避了评估主流 LLM 时的潜在训练集数据泄露与记忆作弊问题，为学术辅助写作提供了高可信基准测试床。
- **Swales CARS 修辞模型与元数据管道的高效映射**：巧妙地将学术引言修辞理论分解为 (Title, Abstract, Related Work) 最小完备输入三元组，不仅将每篇测试样本的 token 消耗控制在可扩展范围内，更系统验证了文献元数据对抑制引文幻觉的决定性价值。
- **多渠道评估一致性相关分析**：通过系统计算 Spearman 秩相关系数，量化了公式指标、LLM-as-a-Judge 与专家人工评分的收敛程度与分歧点（如引文质量在公式与 LLM 判定上呈弱负相关 $\rho=-0.19$），明确指出了单纯依靠字面重合度评测学术论述的局限性。

## 局限与展望

- **输入上下文缺失细粒度实验与图表支撑**：作者坦承基准仅输入标题、摘要和相关工作，未包含完整的 Method 与 Results 章节信息，导致模型在生成贡献总结时普遍缺乏具体的实验数值指标，容易产出宽泛的结论式陈述；未来可探索输入自动提取的方法/结果关键短语作为补充。
- **非自然科学图表生成能力的缺失**：学术引言首图（如架构图、动机示意图）往往是论文逻辑立论的核心视觉载体，但多模态模型生成高度抽象且准确的学术流程图仍面临严峻挑战，当前基准仅限于纯文本叙事层面的评估。
- **商业模型隐私顾虑与私有部署权衡**：尽管 GPT-4o 在人工评测中展现出更强的上下文流畅度，但将未发表研究手稿上传至第三方商业商业闭源接口存在严重的隐私、专利与保密风险，推动轻量级高性能开源本地模型（如 LLaMA 4-Maverick）在学术写作中的部署与调优是至关重要的研究演进路径。

## 相关工作与启发

- **vs Multi-Document Summarization (PRIMERA, Nandy & Bandyopadhyay 2025)**: 传统多文档摘要旨在无差别压缩与归纳多源文本的信息密度；而科学引言生成不仅要求提炼相关文献，更核心在于以目标论文的“研究空白”与“新颖贡献”为圆心，进行高度立场化的修辞论证与语境锚定。
- **vs Scientific Survey Generation (AutoSurvey, SurveyGen)**: 自动化综述生成任务侧重于全景式长篇大论的主题覆盖与文献分类体系编排；SciIG 任务则强约束在 600–800 词内，要求以紧凑凝练的学术论述在极短篇幅内完成从领域全貌到本文切入点的精准递进。
- **vs Interactive AI-Assisted Authoring (Liebling et al. 2025)**: 交互式系统关注人机协同循环中引文候选推荐与局部润色修正；本文将 SciIG 形式化为完全解耦、固定输入的独立离线生成基准，建立了标准化、零先验偏差的自动化模型性能度量底座。

## 评分

- 新颖性: ⭐⭐⭐⭐ [首次系统形式化科学引言生成基准，构建 post-cutoff 顶会数据集]
- 实验充分度: ⭐⭐⭐⭐⭐ [跨越 5 大主流模型、7 种提示范式、30 项自动/大模型/人工多维指标全面交叉验证]
- 写作质量: ⭐⭐⭐⭐⭐ [论文论证清晰严谨，评测公式推导详尽，个案分析与消融设计扎实深入]
- 价值: ⭐⭐⭐⭐⭐ [为学术研究助手的设计、提示工程规范与模型能力边界提供了高度可复现的评测指南]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[EMNLP 2026\] From AI Reviewers to Evidence Assistants: Quantifying the Human-AI Responsibility Boundary in Peer Review](from_ai_reviewers_to_evidence_assistants_quantifying_the_human-ai_responsibility.md)

</div>

<!-- RELATED:END -->
