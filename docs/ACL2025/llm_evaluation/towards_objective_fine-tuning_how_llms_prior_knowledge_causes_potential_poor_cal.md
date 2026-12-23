---
title: >-
  [论文解读] Towards Objective Fine-tuning: How LLMs' Prior Knowledge Causes Potential Poor Calibration?
description: >-
  [ACL 2025][LLM评测][校准] 揭示LLM的先验知识在微调过程中会导致校准退化（已知数据引发过度自信，未知数据反而有利于校准），提出CogCalib认知感知校准框架，在训练中根据知识偏差动态应用不同学习策略，在保持任务性能的同时平均降低57%的ECE。 微调后的LLM通常表现出较差的校准性（calibration…
tags:
  - "ACL 2025"
  - "LLM评测"
  - "校准"
  - "先验知识"
  - "微调"
  - "知识偏差"
  - "过度自信"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_evaluation/towards_objective_fine-tuning_how_llms_prior_knowledge_causes_potential_poor_cal/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_evaluation/towards_objective_fine-tuning_how_llms_prior_knowledge_causes_potential_poor_cal/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Towards Objective Fine-tuning: How LLMs' Prior Knowledge Causes Potential Poor Calibration?

**会议**: ACL 2025  
**arXiv**: [2505.20903](https://arxiv.org/abs/2505.20903)  
**代码**: 无  
**领域**: LLM评测  
**关键词**: 校准, 先验知识, 微调, 知识偏差, 过度自信  
**网页版**: [https://papernotes.org/ACL2025/llm_evaluation/towards_objective_fine-tuning_how_llms_prior_knowledge_causes_potential_poor_cal/](https://papernotes.org/ACL2025/llm_evaluation/towards_objective_fine-tuning_how_llms_prior_knowledge_causes_potential_poor_cal/)  

## 一句话总结

揭示LLM的先验知识在微调过程中会导致校准退化（已知数据引发过度自信，未知数据反而有利于校准），提出CogCalib认知感知校准框架，在训练中根据知识偏差动态应用不同学习策略，在保持任务性能的同时平均降低57%的ECE。

## 研究背景与动机

微调后的LLM通常表现出较差的校准性（calibration），即模型的置信度分数与实际准确率不一致，主要表现为过度自信。这在医学诊断、安全关键等高风险场景尤为危险。

现有校准研究的局限：
- **传统研究聚焦从零训练的模型**：如ResNet等简单模型中NLL过拟合被认为是校准退化的关键因素，但这些研究不考虑模型的先验知识。
- **LLM微调的特殊性**：微调数据通常包含与预训练语料重叠的已知知识和新的领域知识，这种知识偏差（knowledge bias）对校准的影响尚未被研究。
- **事后校准方法的不足**：现有方法（如Bayesian LoRA、温度缩放）在微调后引入额外模块重建输出与概率的映射，增加了部署开销，且未解决根本原因。

本文的核心发现：**LLM的先验知识是校准退化的根源**——与先验知识一致的数据（已知数据）诱导过度自信，而新知识数据反而有助于更好的校准。这是因为模型快速消化已知数据后，置信度持续增长而准确率已经饱和，形成了准确率-置信度的不同步拟合。

## 方法详解

### 整体框架

CogCalib（Cognition-aware Calibration）是一个实时微调校准框架，包含三个核心组件：
1. 知识偏差评估
2. 自适应学习策略
3. 风格适应过程

### 关键设计

1. **知识偏差评估（Knowledge Bias Evaluation）**：

    - 核心思路：使用负对数似然（NLL）作为知识偏差的在线指标。已知数据与预训练先验一致，NLL较低；未知数据偏离先验知识，NLL较高。
    - 通过阈值t判断数据是否为已知：NLL ≤ t 则为已知数据（I=1），否则为未知数据（I=0）。
    - **自适应阈值更新**：训练过程中模型知识分布不断变化，阈值需要动态调整。使用校准集，通过网格搜索找到最大化 TPR+TNR 的最优阈值t*。
    - NLL判别的准确率在多选题任务上达到98-99%（例如OBQA上99.44%），在开放式任务上也达到83-84%（例如HotpotQA上83.64%）。

2. **自适应学习策略（Adaptive Learning Strategy）**：

    - 对已知数据（低偏差）：施加校准正则项抑制置信度过度拟合。
    - 对未知数据（高偏差）：使用标准交叉熵损失保持正常学习动态。
    - 校准项可以灵活选择：Label Smoothing（CoLS）、Margin-based Label Smoothing（CoMbLS）或 Entropy Confidence Penalty（CoECP）。

3. **风格适应过程（Style Adaptation）**：

    - 问题：LLM的语言风格和标签格式与下游任务不同，直接用NLL无法准确评估知识偏差。
    - 解决：在正式训练前让模型经历短暂的风格适应过程，让其快速适应下游任务的语法模式，然后基于适应后的模型计算初始阈值t₀。

### 损失函数 / 训练策略

总损失：
$$\mathcal{L} = \mathcal{L}_{CE} + I(p,q) \cdot \alpha \cdot \mathcal{L}_{cal}$$

其中 I(p,q)=1 时为已知数据，触发校准正则项；I(p,q)=0 时为未知数据，仅使用交叉熵。α控制正则化强度。

## 实验关键数据

### 主实验

Llama3-8B在5个多选题数据集上的ID表现（LoRA微调）：

| 数据集 | 指标 | Vanilla SFT | TS | CoLS (ΔTS) | CoMbLS (ΔTS) | CoECP (ΔTS) |
|--------|------|------------|-----|------------|-------------|-------------|
| OBQA | ECE↓ | 11.20 | 9.90 | **2.50** (-7.4) | 3.70 (-6.2) | 7.30 (-2.6) |
| OBQA | ACC↑ | 84.80 | 84.80 | 85.60 (+0.8) | **86.20** (+1.4) | **86.20** (+1.4) |
| ARC-C | ECE↓ | 16.50 | 12.30 | 4.80 (-7.5) | **4.20** (-8.1) | 7.40 (-4.9) |
| WG-M | ECE↓ | 14.80 | 11.50 | 4.10 (-7.4) | 3.10 (-8.4) | **1.00** (-10.5) |
| BoolQ | ECE↓ | 9.54 | 7.70 | **1.97** (-5.7) | 2.36 (-5.3) | 7.68 (0.0) |

### 消融实验

知识偏差比例实验（OBQA，unknown:known数据比例）：

| 比例(unknown:known) | 关键指标 | 说明 |
|---------------------|---------|------|
| 5:0（纯未知） | 最佳校准 | 无已知数据时校准最优 |
| 4:1 | 校准开始退化 | 少量已知数据即可触发退化 |
| 0:5（纯已知） | 最差校准 | 完全已知数据导致最严重过度自信 |

OOD泛化（OBQA训练→MMLU测试）：

| 方法 | Business ECE | Culture ECE | History ECE | Psychology ECE |
|------|-------------|-------------|-------------|----------------|
| Vanilla SFT | 18.40 | 17.61 | 19.22 | 23.38 |
| TS | 16.10 | 16.70 | 17.40 | 21.30 |
| CoECP | **3.80** (-12.3) | **3.46** (-13.2) | **6.27** (-11.1) | **9.51** (-11.8) |

### 关键发现

- **已知数据是过度自信的根源**：即使只有少量已知数据（4:1比例），校准就开始退化。已知数据准确率在200步就饱和，但置信度持续攀升。
- **未知数据有益的双重效果**：未知数据不仅改善校准，还对准确率有正面影响（与学习新知识增强任务性能的发现一致）。
- **NLL是有效的知识偏差指标**：在多选题上判别准确率99%以上，在开放式任务上也达83%+。
- **CogCalib全面有效**：在7个任务、3个LLM系列（Llama3-8B、Llama2-13B、Mistral-7B、Qwen2.5-7B）上均显著改善校准且保持或提升任务性能。
- **OOD泛化强**：在分布偏移较大的MMLU主题上，ECE降低11-13个百分点，泛化能力出色。
- **零额外部署开销**：与事后校准方法不同，CogCalib在训练阶段完成，推理时无任何额外计算。

## 亮点与洞察

- **揭示被忽视的因果关系**：首次系统揭示LLM先验知识对微调校准的负面影响机理——准确率与置信度的异步拟合。
- **从观察到解决**：观察到已知/未知数据的不同拟合动力学特性后，自然推导出针对性的学习策略。
- **NLL复用巧妙**：训练过程中NLL本就会被计算，用其作为知识偏差指标几乎零额外成本。
- **校准方法的通用接口**：CogCalib不是一种新的校准方法，而是将现有校准正则项进行认知感知化的框架，灵活且可扩展。

## 局限与展望

- 风格适应步骤的长度和策略可能因任务而异，缺乏自动化调优机制。
- 在开放式QA任务上NLL的知识偏差判别准确率（~83%）低于多选题（~99%），开放式场景仍有提升空间。
- 校准集的构建和阈值更新的频率（如每个epoch）可能影响效果，但未进行充分的敏感性分析。
- 仅删除已知数据的简单方法在不同数据集上效果不一致（OBQA改善但ARC-C退化），说明知识选择问题更复杂。
- 未来可探索将CogCalib应用于RLHF或偏好对齐等训练阶段。

## 相关工作与启发

本文将校准问题从传统的"模型架构/训练学习率" 视角拓展到"知识偏差"视角，建立了LLM预训练知识与微调校准之间的因果链。Gekhman等人的SliCK框架提供了知识分类基础，而CogCalib则将其推进到训练时的实时应用。对于所有涉及LLM微调的应用场景（特别是医学、法律等高风险领域），本文的方法都有直接应用价值。

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ 首次揭示先验知识对LLM校准的因果机理，洞察深刻
- 实验充分度: ⭐⭐⭐⭐⭐ 7任务×4模型×多种微调方式，实验覆盖全面
- 写作质量: ⭐⭐⭐⭐⭐ 从现象观察到分析到方案的逻辑链条清晰，图表精美
- 价值: ⭐⭐⭐⭐⭐ 对LLM微调实践有直接指导意义，特别是高风险应用场景

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] On the Robustness Tradeoff in Fine-Tuning](../../ICCV2025/llm_evaluation/on_the_robustness_tradeoff_in_fine-tuning.md)
- [\[ACL 2025\] EvoWiki: Evaluating LLMs on Evolving Knowledge](evowiki_evaluating_llms_on_evolving_knowledge.md)
- [\[ACL 2025\] Atomic Calibration of LLMs in Long-Form Generations](atomic_calibration_of_llms_in_long-form_generations.md)
- [\[NeurIPS 2025\] Hyperbolic Fine-Tuning for Large Language Models](../../NeurIPS2025/llm_evaluation/hyperbolic_fine-tuning_for_large_language_models.md)
- [\[ACL 2025\] Influences on LLM Calibration: A Study of Response Agreement, Loss Functions, and Prompt Styles](influences_on_llm_calibration_a_study_of_response_agreement_loss_functions_and_p.md)

</div>

<!-- RELATED:END -->
