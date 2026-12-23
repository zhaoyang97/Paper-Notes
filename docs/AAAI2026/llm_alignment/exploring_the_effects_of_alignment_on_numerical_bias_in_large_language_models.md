---
title: >-
  [论文解读] Exploring the Effects of Alignment on Numerical Bias in Large Language Models
description: >-
  [AAAI 2026][LLM对齐][数值偏差] 系统揭示了LLM对齐过程（指令调优+偏好调优）是LLM评估器产生数值偏差的根本原因，并验证分数范围调整是最有效的缓解策略。 领域现状：LLM-as-a-Judge范式已在翻译质量评估、语法纠错评估等多种任务上展示了有效性，逐渐被接受为人工标注的替代方案。然而研究者们注意到…
tags:
  - "AAAI 2026"
  - "LLM对齐"
  - "数值偏差"
  - "LLM-as-a-Judge"
  - "对齐副作用"
  - "峰度分析"
  - "评估鲁棒性"
  - "分数范围调整"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/llm_alignment/exploring_the_effects_of_alignment_on_numerical_bias_in_large_language_models/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/llm_alignment/exploring_the_effects_of_alignment_on_numerical_bias_in_large_language_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Exploring the Effects of Alignment on Numerical Bias in Large Language Models

**会议**: AAAI 2026  
**arXiv**: [2601.16444](https://arxiv.org/abs/2601.16444)  
**代码**: 暂无  
**领域**: LLM对齐 / LLM评估  
**关键词**: 数值偏差, LLM-as-a-Judge, 对齐副作用, 峰度分析, 评估鲁棒性, 分数范围调整  
**网页版**: [https://papernotes.org/AAAI2026/llm_alignment/exploring_the_effects_of_alignment_on_numerical_bias_in_large_language_models/](https://papernotes.org/AAAI2026/llm_alignment/exploring_the_effects_of_alignment_on_numerical_bias_in_large_language_models/)  

## 一句话总结

系统揭示了LLM对齐过程（指令调优+偏好调优）是LLM评估器产生数值偏差的根本原因，并验证分数范围调整是最有效的缓解策略。

## 研究背景与动机

**领域现状**：LLM-as-a-Judge范式已在翻译质量评估、语法纠错评估等多种任务上展示了有效性，逐渐被接受为人工标注的替代方案。然而研究者们注意到，LLM评估器在打分时存在一个普遍现象——数值偏差（numerical bias），即某些分数值被不合比例地高频生成，导致评分分布严重偏斜。

**现有痛点**：先前工作（如Stureborg等人）虽然识别了LLM评估器中存在偏好低困惑度文本、扩大分数范围会降低准确率等偏差，但都没有追溯数值偏差产生的根源。大家只是在"缓解症状"，而未真正理解"病因"。

**核心矛盾**：对齐（alignment）是让LLM成为合格评估器的前提——没有对齐，模型无法正确理解评估指令。但对齐本身又会压缩输出多样性，可能正是数值偏差的诱因。这构成了一个两难困境：不对齐→不能评估，对齐→评估有偏差。

**本文目标**：围绕两个核心研究问题展开——RQ1: 对齐如何影响数值偏差？RQ2: 如何缓解对齐后模型的数值偏差？

**切入角度**：使用峰度（kurtosis）这一统计量来量化评分分布的集中程度，通过对比同一模型系列的对齐前后版本在三个回归评估任务上的表现，建立对齐与偏差之间的因果联系。

**核心 idea**：对齐引入的过度一致性是数值偏差的根源，而评分范围应被视为一个可调超参数而非固定设计选择。

## 方法详解

### 整体框架

研究分为两阶段：首先是对齐影响分析（RQ1），对比4个模型系列的对齐前后版本在MTQE、GECQE、LCP三类回归评估任务上的评分分布和评估性能；然后是偏差缓解（RQ2），探索温度缩放、分布校准、分数范围调整三种策略。

使用的模型包括：Gemma-7B、Mistral-7B-v0.1、Llama-3-8B、Qwen2-7B，每个都有对齐前（base）和对齐后（instruct）版本。

### 关键设计

**评分生成流程**：对每个输入样本，LLM使用固定prompt模板生成10次评分（max_token=5），过滤掉非数值输出，对超出范围的值做裁剪，最终取平均值作为该样本的评分。

**峰度作为偏差度量**：选择峰度而非方差或四分位距，原因是峰度能更好地捕捉分布在特定值上的局部集中现象。峰度越高，说明评分越集中在某几个特定数值上，偏差越严重。

**分布校准方法**：借鉴Jiang等人的生成式校准方法，通过重新加权来修正评分边际分布。具体而言，用采样1000次来估计模型分布 $p(y)$，用Beta分布拟合真实分布 $q(y)$，然后对每个样本的10次评分做加权平均：$\hat{y} = \sum_{i=1}^{n} w_i y_i$，其中 $w_i \propto q(y_i)/p(y_i)$。

**分数范围调整**：通过在prompt中修改评分范围（1-5、0-9、1-100），直接改变可能的输出token集合，从而影响偏差程度和评估性能。

### 损失函数 / 训练策略

本文不涉及模型训练，核心方法均在推理阶段完成。温度参数在RQ1中固定为0.7，在RQ2的温度实验中取{0.4, 0.7, 1.0, 1.3}。

## 实验关键数据

### 主实验：对齐前后峰度与Pearson相关系数对比（MTQE任务）

| 语言对 | 模型 | Gold峰度 | 对齐前峰度 | 对齐后峰度 | 对齐前 $r$ | 对齐后 $r$ |
|--------|------|----------|-----------|-----------|-----------|-----------|
| En-De | Gemma | 1.48 | 0.27 | **128.17** | 0.33 | 0.08 |
| En-De | Mistral | 1.48 | 0.41 | **52.92** | 0.11 | 0.20 |
| En-De | Llama | 1.48 | 2.53 | **21.05** | 0.33 | 0.35 |
| En-De | Qwen | 1.48 | 0.53 | **21.05** | 0.33 | 0.38 |
| Ne-En | Gemma | 0.97 | −0.34 | 0.45 | 0.21 | 0.37 |
| Ne-En | Llama | 0.97 | −0.64 | −0.95 | 0.32 | 0.45 |
| Si-En | Gemma | −0.72 | −0.37 | 1.97 | 0.24 | 0.38 |
| Si-En | Qwen | −0.72 | 0.48 | −0.85 | 0.45 | 0.48 |

### 消融实验：三种缓解策略效果对比（MTQE En-De）

| 模型 | 原始峰度 | 校准后峰度 | 范围1-5峰度 | 范围1-100峰度 | 原始 $r$ | 校准后 $r$ | 范围1-5 $r$ | 范围1-100 $r$ |
|------|---------|-----------|------------|-------------|---------|-----------|------------|-------------|
| Gemma | 128.17 | 47.93 | 71.79 | 87.45 | 0.08 | 0.08 | 0.05 | **0.14** |
| Mistral | 52.92 | 3.39 | 11.95 | 42.00 | 0.20 | 0.15 | **0.22** | 0.21 |
| Llama | 21.05 | 11.89 | 10.19 | 23.96 | **0.35** | 0.38 | 0.27 | 0.33 |
| Qwen | 4.21 | 2.70 | 6.87 | 5.28 | **0.38** | 0.38 | 0.34 | 0.37 |

### 关键发现

- **对齐显著放大数值偏差**：几乎所有模型在对齐后峰度都大幅上升。Gemma在En-De上峰度从0.27飙升到128.17，是gold分布的86倍。对齐后模型评分高度集中在8分附近，无论输入内容如何变化。
- **偏差强度因模型而异**：Gemma偏差最严重，Mistral次之，Llama和Qwen相对较轻。这表明不同模型的对齐方式对数值偏差的影响程度不同。
- **高资源语言偏差更强**：En-De、En-Zh等高资源语言对的偏差远大于Ne-En、Si-En等低资源语言对。推测是因为低资源语言在对齐训练数据中出现较少，受对齐副作用的影响也较小。
- **峰度与评估准确率呈负相关**：在MTQE和GECQE上，峰度与Pearson相关系数的相关性为−0.60，说明偏差越强，评估越不准确。
- **分数范围调整最有效**：对比三种缓解策略，温度缩放能降低峰度但不一定提升相关性，分布校准效果不稳定，而分数范围调整在部分场景下能同时降低偏差并提升准确率（如Gemma MTQE从0.08提升到0.14）。
- **输入特征影响偏差强度**：流畅度越高（困惑度越低）的句子越容易产生偏差；在GECQE中，编辑幅度越大（词重叠率越低）偏差越强。

## 亮点与洞察

- **首次建立因果联系**：不是简单观察到偏差现象，而是通过控制变量实验（同系列模型的对齐前后版本）建立了对齐→偏差的因果关系。
- **实用性强的发现**：提出将评分范围作为可调超参数的观点，对LLM-as-Judge的实际使用者有直接指导意义——不要默认使用0-10评分范围，而应根据任务和模型探索最优范围。
- **峰度作为模型选择代理指标**：在没有gold数据的情况下，可以用峰度来筛选评估器——高峰度的模型评估准确率通常更低。

## 局限与展望

- 使用的开源模型对齐方法和数据不透明，无法深入分析具体哪种对齐操作（SFT vs DPO vs RLHF）是偏差的主要来源。
- 只考察了数值评分类任务，对齐对自然语言标签评估和ranking评估的影响尚未探讨。
- 分数范围调整仍是启发式方法，最优范围依赖任务和模型，缺乏理论指导。
- 实验模型规模集中在7-8B，更大模型（70B+）的偏差特征可能不同。
- 未探索在对齐训练阶段直接减轻偏差的方法（如修改对齐数据集的分布）。

## 相关工作与启发

- **Stureborg et al. (2024)**：识别了LLM评估中的三种偏差（低困惑度偏好、范围敏感性、先前评估影响），但未追溯数值偏差的根因。
- **Santurkar et al. (2023)**：发现对齐会降低模型输出多样性，为本文假设提供了理论基础。
- **Jiang et al. (2023)**：提出的生成式校准方法被本文采用为分布校准策略。
- **启发**：这项工作提醒我们，对齐虽然是必要的，但其副作用值得系统研究。类似的思路可以推广到其他对齐副作用的研究，如创造力下降、观点趋同等。

## 评分

- 新颖性: ⭐⭐⭐⭐ 首次系统量化对齐与数值偏差之间的关系
- 实验充分度: ⭐⭐⭐⭐ 4个模型系列×3类任务×7种语言对，覆盖面广
- 写作质量: ⭐⭐⭐⭐ 研究问题清晰、实验设计规范、分析逻辑严谨
- 实用价值: ⭐⭐⭐⭐ 对LLM-as-Judge使用者有直接指导价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] Mitigating Selection Bias in Large Language Models via Permutation-Aware GRPO](../../ACL2026/llm_alignment/mitigating_selection_bias_in_large_language_models_via_permutation-aware_grpo.md)
- [\[AAAI 2026\] Align to Structure: Aligning Large Language Models with Structural Information](align_to_structure_aligning_large_language_models_with_struc.md)
- [\[AAAI 2026\] BiasJailbreak: Analyzing Ethical Biases and Jailbreak Vulnerabilities in Large Language Models](biasjailbreakanalyzing_ethical_biases_and_jailbreak_vulnerabilities_in_large_lan.md)
- [\[ICML 2026\] Towards Context-Invariant Safety Alignment for Large Language Models](../../ICML2026/llm_alignment/towards_context-invariant_safety_alignment_for_large_language_models.md)
- [\[AAAI 2026\] EASE: Practical and Efficient Safety Alignment for Small Language Models](ease_practical_and_efficient_safety_alignment_for_small_language_models.md)

</div>

<!-- RELATED:END -->
