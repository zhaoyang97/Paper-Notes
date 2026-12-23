---
title: >-
  [论文解读] Minimal Pair-Based Evaluation of Code-Switching
description: >-
  [ACL 2025][代码切换] 本文提出基于最小对（minimal pairs）的代码切换（code-switching, CS）评估方法，为11个语言对各收集最多1000个最小对，发现双语者和大规模LLM都倾向于自然出现的CS句子，且模型越大偏好越一致，封闭类词的操纵产生最大概率差异。 领域现状：代码切换（Code-Sw…
tags:
  - "ACL 2025"
  - "代码切换"
  - "最小对"
  - "双语评估"
  - "语言模型"
  - "语言学理论"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/others/minimal_pair-based_evaluation_of_code-switching/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/others/minimal_pair-based_evaluation_of_code-switching/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Minimal Pair-Based Evaluation of Code-Switching

**会议**: ACL 2025  
**arXiv**: [2506.01840](https://arxiv.org/abs/2506.01840)  
**代码**: 无  
**领域**: 其他  
**关键词**: 代码切换、最小对、双语评估、语言模型、语言学理论  
**网页版**: [https://papernotes.org/ACL2025/others/minimal_pair-based_evaluation_of_code-switching/](https://papernotes.org/ACL2025/others/minimal_pair-based_evaluation_of_code-switching/)  

## 一句话总结

本文提出基于最小对（minimal pairs）的代码切换（code-switching, CS）评估方法，为11个语言对各收集最多1000个最小对，发现双语者和大规模LLM都倾向于自然出现的CS句子，且模型越大偏好越一致，封闭类词的操纵产生最大概率差异。

## 研究背景与动机

**领域现状**：代码切换（Code-Switching, CS）是双语者在同一话语中交替使用两种语言的现象，是多语言NLP的重要研究对象。评估LLM是否能像真实双语者一样理解和处理CS，是衡量模型多语言能力的关键维度。

**现有痛点**：现有CS评估方法存在三大不足：(1) 语言覆盖面窄，通常只针对英语-西班牙语等少数语言对；(2) 未能覆盖CS的多样现象（如句法约束、封闭类词与开放类词的不同切换模式）；(3) 不可扩展——人工标注CS质量成本极高，且主观性强。当前缺乏一种可扩展、语言覆盖面广、且有语言学理论支撑的评估框架。

**核心矛盾**：高质量CS评估需要双语者标注，但这不可扩展；自动评估方法又缺乏语言学理论保障。如何在可扩展性和评估有效性之间取得平衡？

**本文目标**：设计一种基于最小对的CS评估方法，通过最小化操纵（minimal manipulation）自动构建评估对，同时通过人类实验验证其有效性。

**切入角度**：受语言学中最小对（minimal pair）方法论的启发——只改变一个因素观察其效果。对自然CS句子做最小化修改（如将某个切换位置的词语换回原语言），构成"自然 vs 操纵"的对比对。

**核心 idea**：如果一个CS句子是自然的，最小化破坏某个切换模式后，双语者和好的语言模型都应该更偏好原始版本。这种偏好程度可以作为CS理解能力的指标。

## 方法详解

### 整体框架

方法分三步：(1) 从多语言社交媒体（Twitter/X）收集自然CS语料；(2) 对每个CS句子自动生成最小对变体——将某个code-switch点的词替换回主语言等价词，使其不再发生切换；(3) 用双语者实验验证最小对的有效性，再用LLM做概率评估。输入是一个CS句子的最小对（自然版 + 操纵版），输出是模型对两者的概率（或困惑度）。

### 关键设计

1. **最小对构建策略**:

    - 功能：为每个自然CS句子生成一个最小化修改的变体
    - 核心思路：识别句子中的code-switch点，将嵌入语（embedded language）的词替换为基底语（matrix language）的翻译等价词。例如，英-西CS句子"I went to the tienda yesterday"中，将"tienda"替换回"store"。操纵类型涵盖开放类词（名词、动词等）和封闭类词（冠词、介词等）的切换
    - 设计动机：最小对方法的精髓在于只改变一个变量，这样偏好差异可以直接归因于CS的自然性，而非其他语义因素

2. **多语言对覆盖与数据收集**:

    - 功能：确保评估不局限于少数语言对，获得广泛语言覆盖
    - 核心思路：覆盖11个语言对，包括英语与西班牙语、印地语、他加禄语、阿拉伯语等的组合，每个语言对收集最多1000个最小对。数据来源为Twitter/X上的自然双语用户推文，通过语言识别工具筛选含CS的推文
    - 设计动机：CS模式因语言对而异（受语法结构影响），广泛覆盖才能得出通用结论

3. **人类验证 + LLM概率评估**:

    - 功能：建立评估方法的ground truth，并测试LLM的CS理解能力
    - 核心思路：人类实验中，邀请各语言对的双语者对最小对进行偏好判断。LLM评估中，计算模型在自然CS句子和操纵变体上的token级概率，比较两者的对数概率之和。如果模型给自然CS句子更高概率，说明模型捕获了CS的自然模式
    - 设计动机：人类判断作为gold standard验证最小对方法本身的有效性；LLM概率评估则不需要模型生成CS文本（避免了生成质量问题），直接衡量模型的语言知识

### 损失函数 / 训练策略

本文为评估框架研究，不涉及模型训练。核心评估指标为：对每个最小对，比较模型赋予自然CS句子和操纵变体的对数概率 $\log P(s_{natural})$ vs $\log P(s_{manipulated})$，统计模型偏好自然版本的比率。

## 实验关键数据

### 人类偏好实验

| 语言对 | 双语者偏好自然CS的比率 | 样本数 |
|--------|----------------------|--------|
| 英-西 (en-es) | >70% | ~1000 |
| 英-印地 (en-hi) | >65% | ~1000 |
| 英-他加禄 (en-tl) | >65% | ~800 |
| 英-阿拉伯 (en-ar) | >60% | ~600 |
| 各语言对平均 | **一致偏好自然CS** | 11对 |

### LLM偏好实验（按模型规模）

| 模型 | 规模 | 偏好自然CS比率 | 封闭类词差异 |
|------|------|---------------|-------------|
| 小模型 (~1B) | 小 | ~55% | 低 |
| 中等模型 (~7B) | 中 | ~62% | 中 |
| 大模型 (~70B+) | 大 | ~70%+ | **最大** |

### 关键发现

- **所有11个语言对**中，双语者都一致偏好自然CS句子，验证了最小对方法的有效性
- **模型越大，偏好自然CS的一致性越高**，呈现明显的缩放规律（scaling law），说明CS理解能力随模型规模增长
- **封闭类词的操纵产生最大的概率差异**——这与语言学理论（Myers-Scotton的Matrix Language Frame模型）一致：封闭类词（冠词、介词等）在CS中通常来自基底语，改变它们会严重违反CS语法约束
- 开放类词（名词等）的切换更灵活，操纵后的概率差异相对较小

## 亮点与洞察

- **方法论创新**：将语言学中经典的最小对方法系统化地应用于CS评估，巧妙避免了让模型生成CS文本的困难（只需比较概率），同时有理论支撑。这一思路可推广到其他语言现象的评估
- **缩放规律的发现**：CS理解能力随模型规模提升，这暗示CS知识是在大规模预训练中自然习得的，而非需要专门训练。这对多语言模型的设计有重要启示
- **与语言学理论的对接**：封闭类词结果验证了Matrix Language Frame理论，说明LLM在某种程度上学到了CS的句法约束，而非仅靠表面统计

## 局限与展望

- **数据来源偏向社交媒体**：Twitter/X上的CS可能不代表口语CS的完整模式，如缺少语音层面的切换线索
- **最小对构建依赖翻译质量**：自动翻译替换可能引入不自然的表达，特别是在句法差异大的语言对中
- **仅评估理解/判别能力**：模型能识别自然CS不代表能生成自然CS，生成层面的评估仍是空白
- **11个语言对仍有限**：低资源语言对（如非洲语言组合）的CS评估是重要方向
- 未来可结合最小对方法评估LLM的CS生成能力，或研究不同预训练数据配比对CS理解的影响

## 相关工作与启发

- **vs LinCE (Aguilar et al. 2020)**: LinCE是最常用的CS基准，但主要基于序列标注任务，不直接衡量CS偏好。本文的最小对方法提供了更接近语言学测试的评估视角
- **vs BLI/字典方法**: 这些方法通过词级翻译对评估跨语言能力，但忽略了CS的句法层面。本文在句子级别操作，能捕获更丰富的语言现象
- 这种最小对评估思路可以推广到评估LLM的方言理解、语体切换等其他社会语言学现象

## 评分

- 新颖性: ⭐⭐⭐⭐ 将语言学方法论系统应用于LLM评估，框架新颖且有理论深度
- 实验充分度: ⭐⭐⭐⭐ 11语言对覆盖面广，人类实验验证严谨，多模型规模对比
- 写作质量: ⭐⭐⭐⭐ 逻辑清晰，语言学和NLP视角兼顾
- 价值: ⭐⭐⭐⭐ 填补了CS评估的方法论空白，为多语言模型评估提供了新范式

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Code-Switching and Syntax: A Large-Scale Experiment](code-switching_and_syntax_a_large-scale_experiment.md)
- [\[ACL 2025\] Tuna: Comprehensive Fine-grained Temporal Understanding Evaluation on Dense Dynamic Videos](tuna_temporal_understanding.md)
- [\[ACL 2025\] Towards Better Evaluation for Generated Patent Claims](patclaimeval_patent_evaluation.md)
- [\[ACL 2025\] Evaluating the Evaluation of Diversity in Commonsense Generation](evaluating_the_evaluation_of_diversity_in_commonsense_generation.md)
- [\[ACL 2025\] CiteEval: Principle-Driven Citation Evaluation for Source Attribution](citeeval_principle-driven_citation_evaluation_for_source_attribution.md)

</div>

<!-- RELATED:END -->
