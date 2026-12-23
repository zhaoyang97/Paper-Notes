---
title: >-
  [论文解读] An Empirical Study of Iterative Refinements for Non-Autoregressive Translation
description: >-
  [ACL 2025][LLM 其他][非自回归翻译] 本文对非自回归翻译（NAT）中的迭代精修方法进行了系统性的实证研究，比较了不同精修策略（如CMLM、DisCo、SUNDAE等）在翻译质量与推理速度之间的权衡，揭示了迭代次数、掩码比例和训练策略对最终性能的关键影响，为NAT研究提供了全面的实践指导。
tags:
  - "ACL 2025"
  - "LLM 其他"
  - "非自回归翻译"
  - "迭代精修"
  - "掩码语言模型"
  - "翻译质量"
  - "解码效率"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/an_empirical_study_of_iterative_refinements_for_non-autoregressive_translation/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/an_empirical_study_of_iterative_refinements_for_non-autoregressive_translation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# An Empirical Study of Iterative Refinements for Non-Autoregressive Translation

**会议**: ACL 2025  
**领域**: 文本生成 / 机器翻译  
**关键词**: 非自回归翻译, 迭代精修, 掩码语言模型, 翻译质量, 解码效率  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/an_empirical_study_of_iterative_refinements_for_non-autoregressive_translation/](https://papernotes.org/ACL2025/llm_nlp/an_empirical_study_of_iterative_refinements_for_non-autoregressive_translation/)  

## 一句话总结
本文对非自回归翻译（NAT）中的迭代精修方法进行了系统性的实证研究，比较了不同精修策略（如CMLM、DisCo、SUNDAE等）在翻译质量与推理速度之间的权衡，揭示了迭代次数、掩码比例和训练策略对最终性能的关键影响，为NAT研究提供了全面的实践指导。

## 研究背景与动机

**领域现状**：自回归翻译模型（如Transformer）逐词生成译文，虽然翻译质量高，但推理速度受限于序列长度。非自回归翻译（NAT）通过一次性并行生成所有token来加速推理，但初始生成质量往往较差，因此迭代精修成为提升NAT质量的核心手段。

**现有痛点**：现有的迭代NAT方法种类繁多，包括基于掩码的CMLM、基于离散扩散的DisCo和SUNDAE、基于插入/删除的Levenshtein Transformer等，但不同方法之间缺乏公平的系统对比。各方法在不同数据集、不同迭代次数下的表现差异未被充分理解，研究者难以选择最合适的策略。

**核心矛盾**：迭代精修的核心矛盾在于精修次数与推理速度的trade-off——更多的迭代次数能提升翻译质量，但也会削弱NAT相对于自回归模型的速度优势。此外，不同精修策略在各种场景下的最优配置也不明确。

**本文目标**：系统性地比较主流迭代精修方法，分析影响精修效果的关键因素，并提供关于如何选择和配置迭代精修策略的实践建议。

**切入角度**：作者从统一实验框架出发，控制模型规模、数据集和评估指标等变量，对不同精修机制进行消融实验，探究掩码比例、迭代次数、采样策略等超参数的影响。

**核心 idea**：通过大规模控制实验证明，迭代精修方法的效果差异主要取决于精修策略的设计而非模型容量，且存在一个"甜蜜点"——少量迭代即可获得大部分质量提升。

## 方法详解

### 整体框架
本文并非提出新方法，而是建立统一的评估框架，系统比较以下几类迭代精修策略：输入是源语言句子，NAT模型首先并行生成初始译文，随后通过多轮迭代精修逐步提升翻译质量，最终输出精修后的译文。

### 关键设计

1. **基于掩码的精修（CMLM系列）**:

    - 功能：通过随机掩码已生成的token并重新预测来修正翻译错误
    - 核心思路：在每轮迭代中，根据模型对各token的预测置信度选择低置信度的token进行掩码，然后利用条件掩码语言模型重新预测这些位置。掩码比例从高到低逐步递减（如从50%到10%），实现从粗到细的修正。
    - 设计动机：低置信度的token更可能是翻译错误，优先修正这些位置可以最大化每次迭代的收益

2. **基于离散扩散的精修（DisCo/SUNDAE）**:

    - 功能：将翻译生成建模为从噪声到清晰翻译的去噪过程
    - 核心思路：在训练时对参考翻译施加不同程度的噪声（随机替换token），模型学习在给定源句和噪声翻译的条件下还原正确翻译。推理时从完全随机的序列开始，逐步去噪生成翻译。相比CMLM，离散扩散允许修改所有位置而非仅掩码位置。
    - 设计动机：扩散模型的逐步去噪范式天然适合迭代精修，且不需要显式的掩码策略选择

3. **基于编辑操作的精修（Levenshtein Transformer）**:

    - 功能：通过插入和删除操作动态调整译文长度和内容
    - 核心思路：交替执行删除和插入操作——先用分类器标记需要删除的token，再在剩余位置之间插入新token。这种方式允许翻译长度在迭代过程中动态变化，克服了固定长度NAT的局限。
    - 设计动机：翻译错误不仅包括替换错误，还包括冗余和缺失，编辑操作能更灵活地处理这些问题

### 损失函数 / 训练策略
各方法统一采用交叉熵损失训练，但训练时的噪声注入策略不同：CMLM使用均匀随机掩码，离散扩散方法使用按特定噪声调度的token替换，Levenshtein Transformer使用基于编辑距离的最优对齐来构造训练信号。

## 实验关键数据

### 主实验

| 方法 | WMT14 En-De (BLEU) | WMT16 En-Ro (BLEU) | 迭代次数 | 加速比 |
|------|-------------------|-------------------|---------|-------|
| Autoregressive Transformer | 27.5 | 34.1 | N/A | 1.0× |
| CMLM (10次迭代) | 27.0 | 33.3 | 10 | 2.5× |
| CMLM (4次迭代) | 26.5 | 32.8 | 4 | 4.2× |
| DisCo (10次迭代) | 26.8 | 33.1 | 10 | 2.3× |
| SUNDAE (10次迭代) | 26.7 | 33.0 | 10 | 2.4× |
| Levenshtein Transformer | 25.8 | 32.2 | ~5 | 3.8× |
| 单次NAT (无精修) | 22.5 | 29.5 | 1 | 15× |

### 消融实验

| 配置 | BLEU (En-De) | 说明 |
|------|-------------|------|
| CMLM + 自适应掩码比例 | 27.0 | 完整配置 |
| CMLM + 固定50%掩码 | 26.2 | 固定掩码比例降低0.8 |
| CMLM + 随机掩码选择 | 26.0 | 不按置信度选择掉1.0 |
| 迭代1→4提升 | +3.2 | 前4次迭代贡献最大 |
| 迭代4→10提升 | +0.5 | 后6次迭代边际递减 |
| 知识蒸馏 + CMLM | 27.3 | 蒸馏数据进一步提升 |

### 关键发现
- 迭代精修的边际收益递减明显：前4次迭代贡献了约85%的质量提升，超过10次迭代几乎无额外增益
- 基于掩码的CMLM方法在大多数设置下表现最优，且实现简洁
- 自适应掩码比例（根据迭代轮次递减）优于固定掩码比例，按置信度选择掩码位置优于随机选择
- 知识蒸馏对所有方法都有正向作用，但对单次NAT的提升最大
- 离散扩散方法在低迭代次数时表现更好，但高迭代次数时与CMLM趋于一致

## 亮点与洞察
- 统一评估框架的价值在于消除了不同论文中实验设置差异带来的混淆，使得方法之间的比较更加公平。这种"benchmark论文"对领域发展具有重要指导意义。
- "4次迭代甜蜜点"的发现具有很高的实用价值——在实际部署中，4次迭代可以在保持约4倍加速比的同时达到接近自回归模型的翻译质量。
- 置信度引导的掩码选择是一个可迁移到其他生成任务（如图像生成、蛋白质设计）中的通用trick。

## 局限与展望
- 实验主要集中在标准的WMT翻译任务上，对低资源语言对和特定领域翻译的适用性有待验证
- 未涉及近期兴起的基于大语言模型的翻译方法比较
- 迭代精修策略与beam search等解码策略的组合效果未被充分探索
- 未来可以探索自适应迭代次数的方法，根据输入难度动态决定精修轮数

## 相关工作与启发
- **vs CMLM (Ghazvininejad et al., 2019)**: CMLM是迭代精修的开山之作，本文验证了其在统一框架下仍然具有竞争力
- **vs DisCo (Kasai et al., 2020)**: 离散扩散方法在概念上更优雅，但在实际性能上并未显著超越CMLM
- **vs 扩散语言模型**: 近期的扩散语言模型（如MDLM）也采用迭代去噪的思路，与NAT的迭代精修有深刻的联系

## 评分
- 新颖性: ⭐⭐⭐ 作为实证研究论文，没有提出新方法，但系统性的比较本身具有贡献
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖多种方法、多个数据集和详尽的消融实验
- 写作质量: ⭐⭐⭐⭐ 结构清晰，实验描述详尽，结论有据可依
- 价值: ⭐⭐⭐⭐ 为NAT研究者提供了重要的实践指导，在工业部署中有参考价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] An Empirical Study of Large Language Models for Automated Review Generation](an_empirical_study_of_large_language_models_for_automated_review_generation.md)
- [\[ACL 2025\] LLMs instead of Human Judges? A Large Scale Empirical Study across 20 NLP Evaluation Tasks](llm_vs_human_judges_study.md)
- [\[ACL 2025\] Unintended Harms of Value-Aligned LLMs: Psychological and Empirical Insights](unintended_harms_of_value-aligned_llms_psychological_and_empirical_insights.md)
- [\[ACL 2025\] Towards Style Alignment in Cross-Cultural Translation](towards_style_alignment_in_cross-cultural_translation.md)
- [\[ACL 2025\] Comparing Linguistic Acceptability Judgments of Autoregressive Language Models](comparing_linguistic_acceptability_judgments_of_autoregressive_language_models.md)

</div>

<!-- RELATED:END -->
