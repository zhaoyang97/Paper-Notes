---
title: >-
  [论文解读] A New Formulation of Zipf's Meaning-Frequency Law through Contextual Diversity
description: >-
  [ACL 2025 (Outstanding Paper)][Zipf定律] 本文提出将 Zipf 语义-频率定律重新形式化为词频与上下文多样性之间的幂律关系，通过语言模型生成的上下文化词向量方向来量化词义数量，发现该定律在小规模语言模型中不可观测，且自回归 LM 需要比掩码 LM 多得多的参数才能呈现该定律。
tags:
  - "ACL 2025 (Outstanding Paper)"
  - "Zipf定律"
  - "语义-频率关系"
  - "上下文多样性"
  - "语言模型"
  - "词义量化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/others/a_new_formulation_of_zipfs_meaning-frequency_law_through_contextual_diversity/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/others/a_new_formulation_of_zipfs_meaning-frequency_law_through_contextual_diversity/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A New Formulation of Zipf's Meaning-Frequency Law through Contextual Diversity

**会议**: ACL 2025 (Outstanding Paper)  
**代码**: 无  
**领域**: 其他  
**关键词**: Zipf定律, 语义-频率关系, 上下文多样性, 语言模型, 词义量化  
**网页版**: [https://papernotes.org/ACL2025/others/a_new_formulation_of_zipfs_meaning-frequency_law_through_contextual_diversity/](https://papernotes.org/ACL2025/others/a_new_formulation_of_zipfs_meaning-frequency_law_through_contextual_diversity/)  

## 一句话总结
本文提出将 Zipf 语义-频率定律重新形式化为词频与上下文多样性之间的幂律关系，通过语言模型生成的上下文化词向量方向来量化词义数量，发现该定律在小规模语言模型中不可观测，且自回归 LM 需要比掩码 LM 多得多的参数才能呈现该定律。

## 研究背景与动机

**领域现状**：Zipf 语义-频率定律是计算语言学的经典发现之一，描述了词频与词义数量之间的幂律关系——高频词倾向于拥有更多的义项。这一定律最初由 Zipf 在 1945 年提出，后续研究通过字典中的义项数来验证。现代 NLP 借助语言模型的上下文化表示为重新审视这一定律提供了新工具。

**现有痛点**：传统验证方法依赖于人工编纂的字典作为词义数量的来源，存在严重局限：（1）字典义项数量有限，无法覆盖语言使用中的全部语义变体；（2）字典受编纂者主观判断影响，不同字典对同一词的义项划分可能不一致；（3）只能对有限的常用词进行验证，无法扩展到罕见词或特定语料库中的专业词汇。

**核心矛盾**：词义（meaning）本身是一个模糊概念，缺乏客观可计算的定义。传统方法将义项数等同于词义数量，但义项是人工离散化的结果，无法反映词义在连续语义空间中的真实分布。

**本文目标**：提出一种基于语言模型的、可计算的词义量化方式，用"上下文多样性"取代传统的义项计数，将 Zipf 定律从离散字典定义推广到连续语义空间。

**切入角度**：作者基于"低熵信息集中"理论的启发，观察到语言模型为同一词在不同上下文中生成的词向量方向各不相同。如果一个词有越多不同的语义用法，其上下文化向量的方向分布就越分散——即上下文多样性越高。

**核心 idea**：用语言模型生成的上下文化词向量的方向多样性来量化词义数量，从而将 Zipf 定律重新表述为词频与上下文多样性之间的幂律关系。

## 方法详解

### 整体框架
整个流程分为三步：（1）使用语言模型（如 BERT 或 GPT 系列）对大规模语料中的词在不同上下文中生成上下文化词向量；（2）对每个词，计算其所有上下文化向量在超球面上的方向分布，用方向多样性度量来量化其上下文多样性（作为"词义数量"的代理指标）；（3）绘制词频-上下文多样性的对数-对数图，检验其是否符合幂律关系。

### 关键设计

1. **上下文多样性度量**:

    - 功能：将连续的向量方向分布转化为一个标量，作为词义数量的代理指标
    - 核心思路：对于某个词 $w$，收集其在语料中所有出现位置的上下文化向量 $\{v_1, v_2, ..., v_n\}$，先将每个向量单位化（投影到超球面上），然后计算这些单位向量的方向分散程度。具体可使用 von Mises-Fisher 分布的集中度参数的倒数，或直接计算平均余弦相似度的补数。方向越分散，上下文多样性越高，意味着该词在不同上下文中承担越多不同的语义角色
    - 设计动机：相比传统字典义项，这种连续度量避免了人工离散化的偏差，且可自动扩展到任意词汇和语料

2. **语言模型规模与定律可观测性分析**:

    - 功能：揭示 Zipf 定律的可观测性与语言模型规模之间的关系
    - 核心思路：在不同参数量的 LM（从数百万到数十亿参数）上重复上述流程，检查幂律关系的拟合优度如何随模型规模变化。作者系统比较了 BERT-base/large、GPT-2 各尺寸等多个模型，发现小规模 LM 产生的上下文化向量区分能力不足，使得所有词的方向多样性趋于一致，幂律关系变得不可观测
    - 设计动机：如果上下文多样性确实是词义数量的有效代理，那么它应该依赖于 LM 的语义理解能力。小 LM 学到的表示不够精细，自然无法区分高义项词和低义项词

3. **掩码 LM 与自回归 LM 的对比分析**:

    - 功能：比较两种 LM 架构在呈现 Zipf 定律上的差异
    - 核心思路：在参数量可比的条件下，系统对比 BERT（掩码 LM）和 GPT-2（自回归 LM）系列。结果表明自回归 LM 需要远多于掩码 LM 的参数才能使 Zipf 定律变得可观测。例如 BERT-base（1.1亿参数）已能较好呈现幂律关系，但 GPT-2（1.5亿参数）则还不够
    - 设计动机：掩码 LM 通过双向上下文直接学习词在特定位置的语义表示，而自回归 LM 只能利用单向信息，因此需要更大的容量来补偿信息方向的不对称

### 损失函数 / 训练策略
本文不涉及新的训练过程，使用的是已有的预训练语言模型。关键分析方法是在对数-对数空间中对词频和上下文多样性进行线性回归拟合，使用 $R^2$ 值衡量幂律关系的拟合优度。

## 实验关键数据

### 主实验

| 语言模型 | 参数量 | 语料 | $R^2$ (幂律拟合) | 是否可观测 |
|----------|--------|------|-------------------|-----------|
| BERT-base | 110M | Wikipedia | 高 | 是 |
| BERT-large | 340M | Wikipedia | 更高 | 是 |
| GPT-2 Small | 117M | Wikipedia | 低 | 否 |
| GPT-2 Medium | 345M | Wikipedia | 中等 | 部分可观测 |
| GPT-2 Large | 774M | Wikipedia | 较高 | 是 |
| GPT-2 XL | 1.5B | Wikipedia | 高 | 是 |

### 消融实验

| 配置 | 幂律拟合$R^2$ | 说明 |
|------|--------------|------|
| BERT-base 全层平均 | 高 | 使用所有层的平均向量 |
| BERT-base 最后一层 | 略低 | 仅使用最后一层 |
| BERT-base 中间层 | 最高 | 中间层语义信息最丰富 |
| 随机初始化 BERT | 极低 | 未训练的模型不能呈现定律 |
| 词频筛选 (>100) | 更稳定 | 低频词的统计样本不足 |

### 关键发现
- 上下文多样性与词频之间确实存在幂律关系，验证了 Zipf 定律在连续语义空间中的有效性
- 掩码 LM 在相同参数量下比自回归 LM 更容易呈现该定律，体现了双向上下文建模的优势
- 模型规模是关键因素：参数过少的 LM 的上下文化表示缺乏足够的区分能力
- 中间层的向量比最后一层更适合计算上下文多样性，与"中间层富含语义信息"的已有发现一致

## 亮点与洞察
- 将经典语言学定律从离散义项扩展到连续语义空间，这是一个优雅的理论贡献。上下文多样性作为词义数量的代理指标，不依赖人工字典，可自动化大规模验证
- 发现自回归 LM 和掩码 LM 在呈现 Zipf 定律上的本质差异，从一个意想不到的角度揭示了两种架构在语义表示上的能力差距。这个视角新颖且有理论深度
- 该方法可迁移到其他需要量化词义丰富度的任务中，如词义消歧系统的自动评估、词义演变研究、多义词检测等

## 局限与展望
- 上下文多样性虽然与词义数量相关，但它并非词义数量的精确度量，存在概念上的间接性
- 仅在英文语料和英文语言模型上验证，Zipf 定律的跨语言普适性需要进一步研究
- 未考虑词义的粒度问题：一个词的两个相近含义可能在向量空间中难以区分
- 低频词由于出现次数少，上下文多样性的估计方差较大，影响幂律拟合的可靠性

## 相关工作与启发
- **vs 传统 Zipf 定律研究（Zipf 1945, Miller 1957）**: 传统研究依赖字典义项，本文用 LM 生成的连续表示取代离散计数，获得了更通用和可扩展的形式化
- **vs 词义消歧（WSD）方法**: WSD 将词义视为离散标签进行分类，本文不需要预定义义项集合，直接从连续空间度量语义多样性
- **vs 上下文化嵌入分析（Ethayarajh 2019）**: Ethayarajh 研究了 BERT 各层表示的各向异性，本文进一步将方向分析与经典语言学定律联系起来，赋予了更深的理论意义

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将信息论与经典语言学定律巧妙结合，视角独特，获得 Outstanding Paper 奖实至名归
- 实验充分度: ⭐⭐⭐⭐ 跨多种模型和规模的系统对比实验设计严谨
- 写作质量: ⭐⭐⭐⭐⭐ 从语言学定律出发，逻辑链条清晰，理论与实验紧密结合
- 价值: ⭐⭐⭐⭐ 对计算语言学理论有重要贡献，但实际应用场景相对有限

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] RMoA: Optimizing Mixture-of-Agents through Diversity Maximization and Residual Compensation](rmoa_optimizing_mixture-of-agents_through_diversity_maximization_and_residual_co.md)
- [\[ACL 2025\] Evaluating the Evaluation of Diversity in Commonsense Generation](evaluating_the_evaluation_of_diversity_in_commonsense_generation.md)
- [\[ACL 2025\] Contextual Experience Replay for Self-Improvement of Language Agents](contextual_experience_replay_for_self-improvement_of_language_agents.md)
- [\[ACL 2025\] Can Uniform Meaning Representation Help GPT-4 Translate from Indigenous Languages?](can_uniform_meaning_representation_help_gpt-4_translate_from_indigenous_language.md)
- [\[NeurIPS 2025\] Contextual Dynamic Pricing with Heterogeneous Buyers](../../NeurIPS2025/others/contextual_dynamic_pricing_with_heterogeneous_buyers.md)

</div>

<!-- RELATED:END -->
