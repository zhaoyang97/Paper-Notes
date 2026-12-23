---
title: >-
  [论文解读] Core: Robust Factual Precision with Informative Sub-Claim Identification
description: >-
  [ACL 2025][LLM安全][事实精度评估] 本文提出 Core 框架，通过识别和过滤信息性子声明（informative sub-claims）来实现鲁棒的事实精度（factual precision）评估，解决了现有方法因无信息声明的稀释效应而导致评估不准确的问题。 领域现状：LLM 生成文本的事实准确性评估是当前…
tags:
  - "ACL 2025"
  - "LLM安全"
  - "事实精度评估"
  - "子声明分解"
  - "鲁棒评估"
  - "信息性过滤"
  - "事实验证"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_safety/core_robust_factual_precision_with_informative_sub-claim_identification/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_safety/core_robust_factual_precision_with_informative_sub-claim_identification/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Core: Robust Factual Precision with Informative Sub-Claim Identification

**会议**: ACL 2025  
**领域**: LLM安全  
**关键词**: 事实精度评估、子声明分解、鲁棒评估、信息性过滤、事实验证  
**网页版**: [https://papernotes.org/ACL2025/llm_safety/core_robust_factual_precision_with_informative_sub-claim_identification/](https://papernotes.org/ACL2025/llm_safety/core_robust_factual_precision_with_informative_sub-claim_identification/)  

## 一句话总结
本文提出 Core 框架，通过识别和过滤信息性子声明（informative sub-claims）来实现鲁棒的事实精度（factual precision）评估，解决了现有方法因无信息声明的稀释效应而导致评估不准确的问题。

## 研究背景与动机

**领域现状**：LLM 生成文本的事实准确性评估是当前 NLP 的核心任务。主流的评估范式是"分解-验证"（decompose-then-verify）：先将生成文本分解为原子声明（atomic claims），再逐一验证每个声明的事实正确性，最后计算正确声明的比例作为事实精度得分。FActScore 是这一范式的代表工作。

**现有痛点**：现有"分解-验证"方法存在一个被忽视但严重的问题——分解产生的声明中包含大量无信息的声明（uninformative claims），如"这是一个重要的问题"、"该领域近年来发展迅速"等。这类声明虽然不算事实错误（它们通常是正确的泛化表述），但也不包含有意义的事实信息。它们的存在稀释了事实精度得分——一个模型可以通过生成大量无信息但"正确"的废话来获得虚高的精度分数。

**核心矛盾**：事实精度应该衡量"生成的有意义信息中有多少是正确的"，但现有方法实际衡量的是"生成的所有声明中有多少是正确的"，两者的差距正是由无信息声明造成的。这使得仅生成空洞正确陈述的模型与生成丰富准确信息的模型在评分上难以区分。

**本文目标**：（1）定义和量化无信息声明对事实精度评估的影响；（2）设计有效的信息性子声明识别方法；（3）构建鲁棒的事实精度评估框架 Core。

**切入角度**：作者将"信息性"定义为声明是否包含可验证的具体事实（如具体的时间、地点、数字、因果关系），并训练了专门的分类器来区分信息性和非信息性声明。

**核心 idea**：在事实精度计算中，先过滤掉非信息性的子声明，只对信息性子声明进行事实验证和精度计算，从而消除无信息声明的稀释效应，得到更鲁棒的事实精度分数。

## 方法详解

### 整体框架
Core 的评估流程为：输入生成文本→ 声明分解（decomposition）→ 信息性过滤（informativeness filtering）→ 事实验证（verification）→ 计算精度得分。与传统方法相比，关键新增步骤是信息性过滤，它在分解和验证之间作为质量门控，确保只有有意义的声明进入验证环节。

### 关键设计

1. **信息性声明分类器**:

    - 功能：判断每个子声明是否包含有意义的可验证事实信息
    - 核心思路：将信息性定义为五个要素的组合——是否包含具体实体（named entities）、是否包含量化信息（数字、日期等）、是否包含可验证的关系（因果、属性等）、是否是特定而非泛化的表述、是否有明确的真值条件（可以判断对错）。使用 DeBERTa-v3 微调一个二分类器，在人工标注的 3000 条声明级数据上训练。分类器同时输出五个要素的分数，使分类结果可解释。
    - 设计动机：信息性是事实精度评估的前提——只有包含具体事实的声明才值得验证，空洞泛化的声明验证毫无意义。五要素定义使"信息性"从模糊概念变为可操作的判断标准。

2. **层级式声明分解策略**:

    - 功能：改进现有分解方法，在声明粒度和数量之间取得更好平衡
    - 核心思路：采用两步分解策略——第一步粗粒度分解，将文本按句子分成段落级声明；第二步细粒度分解，对每个段落级声明进一步分解为原子声明。对于第二步引入一个"分解必要性"判断——如果段落级声明已经是原子的（只包含一个事实），则不再进一步分解。这避免了过度分解导致的碎片化和信息丢失。分解使用 few-shot prompted LLM 完成。
    - 设计动机：过度分解会产生更多无信息碎片（如"他出生了"、"在一个城市"），增加噪声。层级式分解在保持原子性的同时减少碎片化。

3. **加权精度计算**:

    - 功能：在最终精度计算中考虑声明的信息密度差异
    - 核心思路：传统精度为 $P = \frac{\text{正确声明数}}{\text{总声明数}}$，Core 的改进为 $P_{core} = \frac{\sum_{i \in I} w_i \cdot v_i}{\sum_{i \in I} w_i}$，其中 $I$ 是信息性声明集合，$w_i$ 是声明 $i$ 的信息密度权重（五要素分数的加权和），$v_i \in \{0, 1\}$ 是验证结果。这使得包含更丰富具体信息的声明在精度计算中占更大比重。
    - 设计动机：并非所有信息性声明同样重要——"爱因斯坦在1905年发表了相对论"比"爱因斯坦是物理学家"信息量更大，应该在精度计算中获得更高权重。

### 损失函数 / 训练策略
信息性分类器使用二元交叉熵损失训练，附加五要素的多标签辅助损失。训练数据通过众包标注获取，每条声明由 3 名标注者独立标注信息性标签和五要素标签，采用多数投票确定最终标签。

## 实验关键数据

### 主实验（事实精度评估与人类判断的相关性）

| 评估方法 | 传记生成(ρ) | 新闻摘要(ρ) | QA回答(ρ) | 总体(ρ) | 对无信息声明的鲁棒性 |
|---------|-----------|-----------|---------|--------|-------------------|
| FActScore | 0.68 | 0.61 | 0.64 | 0.64 | 低 |
| SAFE | 0.71 | 0.65 | 0.67 | 0.68 | 中 |
| Core (本文) | 0.82 | 0.76 | 0.78 | 0.79 | 高 |
| Core w/o 加权 | 0.78 | 0.72 | 0.75 | 0.75 | 高 |

### 消融实验

| 配置 | 相关性(ρ) | 稀释效应↓ | 说明 |
|------|----------|----------|------|
| Full Core | 0.79 | 0.03 | 完整模型，稀释效应最小 |
| w/o 信息性过滤 | 0.64 | 0.21 | 退化为FActScore，稀释严重 |
| w/o 加权精度 | 0.75 | 0.03 | 无加权但过滤，仍有效 |
| w/o 层级分解 | 0.76 | 0.07 | 直接原子分解，碎片增多 |
| 阈值0.3 (更宽松) | 0.73 | 0.10 | 过滤不够严格 |
| 阈值0.7 (更严格) | 0.77 | 0.02 | 过滤过多声明 |

### 关键发现
- 信息性过滤是提升鲁棒性的核心——相关性从 0.64 提升到 0.79，稀释效应从 0.21 降至 0.03
- 加权精度在过滤基础上进一步贡献 4 个相关性点，说明信息密度差异确实影响评估质量
- 在无信息声明比例高的场景（如长文本生成），Core 相对 FActScore 的优势更为明显
- 最优过滤阈值在 0.5 附近，兼顾了信息保留和噪声去除

## 亮点与洞察
- 发现并量化了"无信息声明稀释效应"是核心贡献——这是现有事实评估方法的盲点，也解释了为什么某些模型在 FActScore 上分数高但实际质量差
- 五要素信息性定义将模糊概念操作化——提供了可复用的信息性判断标准
- 方法可以作为任何"分解-验证"评估框架的即插即用插件，不限于特定的验证方法

## 局限与展望
- 信息性的判断仍有主观性，标注者间一致性约为 0.75，说明边界案例不少
- 当前评估主要集中在英语文本，多语言场景下的信息性判断可能有文化差异
- 加权精度的权重设计相对简单，更复杂的信息价值量化方案值得探索
- 未来可以结合信息性评估和覆盖度评估（recall），构建更完整的事实质量评估体系

## 相关工作与启发
- **vs FActScore**: FActScore 对所有声明一视同仁，Core 区分了信息性声明的重要性差异，在高噪声场景下优势明显
- **vs SAFE (Google)**: SAFE 通过搜索引擎验证声明但不过滤无信息声明；Core 的过滤机制可以集成到 SAFE 中
- **vs ClaimDecomp**: ClaimDecomp 关注分解质量，Core 关注分解后的声明选择，两者互补

## 评分
- 新颖性: ⭐⭐⭐⭐ 识别出稀释效应问题并提出系统解决方案
- 实验充分度: ⭐⭐⭐⭐ 多任务验证、详细消融、与主流方法对比
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义精确，分析逻辑链清晰
- 价值: ⭐⭐⭐⭐⭐ 对LLM事实评估领域有重要改进价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Towards Effective Extraction and Evaluation of Factual Claims](towards_effective_extraction_and_evaluation_of_factual_claims.md)
- [\[ACL 2025\] Mamba Knockout for Unraveling Factual Information Flow](mamba_knockout_for_unraveling_factual_information_flow.md)
- [\[CVPR 2025\] Towards All-in-One Medical Image Re-Identification](../../CVPR2025/llm_safety/towards_all-in-one_medical_image_re-identification.md)
- [\[ACL 2025\] Towards Context-Robust LLMs: A Gated Representation Fine-tuning Approach](towards_context-robust_llms_a_gated_representation_fine-tuning_approach.md)
- [\[ACL 2025\] Faithful and Robust LLM-Driven Theorem Proving for NLI Explanations](faithful_and_robust_llm-driven_theorem_proving_for_nli_explanations.md)

</div>

<!-- RELATED:END -->
