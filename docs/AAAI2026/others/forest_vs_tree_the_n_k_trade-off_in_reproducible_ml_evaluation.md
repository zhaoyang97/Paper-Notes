---
title: >-
  [论文解读] Forest vs Tree: The (N, K) Trade-off in Reproducible ML Evaluation
description: >-
  [AAAI 2026][可复现性] 本文研究机器学习评估中样本数量 $N$ 和每个样本标注者数量 $K$ 之间的最优权衡：在固定预算 $N \times K$ 下，通过分析多类别标注数据集和模拟分布，发现考虑标注者分歧时 $K > 10$ 通常是最优的，且所需的总预算 $N \times K$ 往往不超过 1000。
tags:
  - "AAAI 2026"
  - "可复现性"
  - "人工标注"
  - "标注者分歧"
  - "评估可靠性"
  - "最优预算分配"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/others/forest_vs_tree_the_n_k_trade-off_in_reproducible_ml_evaluation/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/others/forest_vs_tree_the_n_k_trade-off_in_reproducible_ml_evaluation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Forest vs Tree: The (N, K) Trade-off in Reproducible ML Evaluation

**会议**: AAAI 2026  
**arXiv**: [2508.03663](https://arxiv.org/abs/2508.03663)  
**代码**: 无  
**领域**: 其他  
**关键词**: 可复现性, 人工标注, 标注者分歧, 评估可靠性, 最优预算分配  
**网页版**: [https://papernotes.org/AAAI2026/others/forest_vs_tree_the_n_k_trade-off_in_reproducible_ml_evaluation/](https://papernotes.org/AAAI2026/others/forest_vs_tree_the_n_k_trade-off_in_reproducible_ml_evaluation/)  

## 一句话总结

本文研究机器学习评估中样本数量 $N$ 和每个样本标注者数量 $K$ 之间的最优权衡：在固定预算 $N \times K$ 下，通过分析多类别标注数据集和模拟分布，发现考虑标注者分歧时 $K > 10$ 通常是最优的，且所需的总预算 $N \times K$ 往往不超过 1000。

## 研究背景与动机

**领域现状**：可复现性是科学验证的基石，也是其赋予结果权威性的基础。在机器学习评估中，真实标签（ground truth）通常来自人类标注者。然而，标注者之间的分歧十分普遍，评估文献中令人惊讶地缺乏对"有效忽略标注者分歧"这一做法的影响研究。

**现有痛点**：（1）收集人工标注评估数据的预算有限——增加每个样本的标注者数量 $K$ 会大幅增加每项的标注成本；（2）大多数 ML 评估使用多数投票或单一标注作为"真实标签"，完全忽略了标注者之间的分歧信息；（3）缺乏系统性的指导来帮助实践者决定如何在"更多样本"和"更多标注者/样本"之间分配预算。

**核心矛盾**：固定预算下，增加样本数 $N$（更广的覆盖但每项标注少）和增加每项标注者数 $K$（更可靠的标签但覆盖窄）之间存在根本性的权衡。过去的直觉倾向于最大化 $N$，但这忽略了标注者分歧带来的噪声。

**本文目标**：（1）系统研究 $(N, K)$ 权衡；（2）在不同评估指标下找到最优的 $(N, K)$ 配置；（3）提供实用指导帮助 ML 实践者优化评估预算分配。

**切入角度**：作者分析了多个包含多标注者标注的真实数据集以及拟合这些数据集的模拟分布，在可靠对比两个 ML 模型性能这一核心任务上系统探索最优的 $(N, K)$。

**核心 idea**：在 ML 评估中，"更多标注者/样本"往往比"更多样本"更有效——$K > 10$ 的配置在大多数情况下优于 $K = 1$ 的最大 $N$ 配置。

## 方法详解

### 整体框架

研究框架包含三个阶段：（1）收集多个真实多标注者数据集；（2）在每个数据集上系统实验不同的 $(N, K)$ 配置，评估模型对比的可复现性；（3）分析最优 $(N, K)$ 配置随评估指标、数据集特性的变化规律。

### 关键设计

1. **可复现性度量框架**:

    - 功能：量化评估结论（模型 A 优于模型 B）的可重复性。
    - 核心思路：对于给定的 $(N, K)$ 配置，从完整数据集中进行多次抽样，每次抽样 $N$ 个样本并随机选择 $K$ 个标注者。在每次抽样上计算两个模型的评估指标并比较。可复现性定义为多次抽样中得出相同结论（即同一个模型更好）的比例。高可复现性意味着评估结论稳定可靠。
    - 设计动机：ML 论文中常报告的显著性测试假设标签是确定的，但当标签来自标注者且存在分歧时，传统显著性测试可能给出不可复现的结论。

2. **多评估指标的系统比较**:

    - 功能：揭示不同评估指标对 $(N, K)$ 权衡的敏感度差异。
    - 核心思路：比较多种常用指标——准确率（使用多数投票标签）、加权F1、AUC 以及对完整标注分布敏感的指标（如 cross-entropy、Jensen-Shannon divergence）。不同指标对标注者分歧的敏感度不同：准确率完全忽略少数意见，而分布敏感指标保留了全部分歧信息。
    - 设计动机：最优 $(N, K)$ 很可能因指标而异。对分布敏感的指标理论上应该更受益于高 $K$，因为它们利用了更多的标注者信息。

3. **真实数据+模拟的双重验证**:

    - 功能：确保发现的鲁棒性和普适性。
    - 核心思路：在多个领域的真实多标注者数据集上进行实验（包括 NLP、计算机视觉、社会科学等），同时用参数化的模拟分布（拟合真实数据的统计特性）生成大规模数据以验证在连续参数空间中的规律。
    - 设计动机：真实数据集数量有限且规模受限，模拟数据可以探索更广泛的条件。但仅用模拟可能不反映真实场景，两者结合最为可靠。

### 损失函数 / 训练策略

不适用（本文为评估方法论研究，不涉及模型训练）。

## 实验关键数据

### 主实验

| 发现 | 详情 | 说明 |
|------|------|------|
| 最优 $K$ | $K > 10$ 几乎总是更优 | 在几乎所有数据集和指标上 |
| 总预算 $N \times K$ | ≤ 1000 通常就够 | 大多数情况远低于1000 |
| 指标依赖性 | 分布敏感指标更受益于高$K$ | 准确率对$K$不太敏感 |
| $(N, K)$权衡存在性 | 取决于评估指标 | 某些指标下$N$和$K$之间确实有权衡 |

### 消融实验

| 配置 | 可复现性 | 说明 |
|------|---------|------|
| 高$N$低$K$ (如 N=500, K=2) | 中等 | 多样本但标签噪声大 |
| 低$N$高$K$ (如 N=50, K=20) | 高 | 更可靠的标签补偿了样本少 |
| 平衡配置 (如 N=100, K=10) | 最优or接近 | 在多数场景下接近最优 |
| $K=1$ 极端 (多数投票) | 最低 | 忽略分歧导致结论不稳定 |

### 关键发现

- **核心发现**：考虑人类标注者分歧时，最优预算分配需要的 $N \times K$ 不超过 1000（通常更少），且几乎总是在 $K > 10$ 时达到最优。
- 分布敏感指标（如 cross-entropy）比精度类指标更受益于高 $K$，因为它们能利用完整的标注分布信息。
- $(N, K)$ 权衡的性质（甚至是否存在）取决于评估指标——某些指标下单调偏好高 $K$，某些指标下确实存在最优平衡点。
- 方法可以直接被 ML 实践者用于规划评估数据收集预算。

## 亮点与洞察

- **实用价值极高**：论文的直接产出是一套方法论，帮助 ML 研究者在收集评估数据时做出更明智的预算决策。
- **挑战了"最大化N"的直觉**：传统观念认为样本越多越好，本文证明在许多场景下增加标注者数量比增加样本数更有效。
- **标注者分歧不是噪声而是信号**：论文间接论证了保留标注者分歧信息（而非简化为多数投票）对评估可靠性的重要性。

## 局限与展望

- 研究聚焦于分类任务的标签标注，对回归任务、排序任务等其他评估场景的适用性有待验证。
- 假设标注者质量均匀，未考虑标注者能力差异对最优 $(N, K)$ 的影响。
- 未探索标注者分歧可以被建模为数据不确定性以改进模型训练（而非仅评估）的场景。
- 可以与主动学习框架结合——如果某些样本的标注分歧更大，或许应该为这些样本分配更多标注者。

## 相关工作与启发

- **vs 标准评估实践**: 标准做法是 $K=1$（或 $K=3$ 多数投票），本文的分析表明这远非最优。
- **vs 标注聚合方法（如 Dawid-Skene）**: 标注聚合方法处理给定标注的最优聚合，本文关注的是"应该收集多少标注"的上游问题。
- **vs 统计功效分析**: 经典功效分析假设确定性标签，本文将标注不确定性纳入考量，更贴近ML评估现实。

## 评分

- 新颖性: ⭐⭐⭐⭐ (N,K)权衡的系统研究是新颖视角，挑战了主流直觉
- 实验充分度: ⭐⭐⭐⭐ 多数据集+模拟的双重验证，覆盖多种指标
- 写作质量: ⭐⭐⭐⭐ 问题定义清晰，分析严谨
- 价值: ⭐⭐⭐⭐⭐ 对ML评估实践有直接且广泛的指导意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] On the Complexity-Faithfulness Trade-off of Gradient-Based Explanations](../../ICCV2025/others/on_the_complexity-faithfulness_trade-off_of_gradient-based_explanations.md)
- [\[ICML 2026\] Position: Evaluation of ML Resource Utilization Requires Model Life Cycle Assessment](../../ICML2026/others/evaluation_of_ml_resource_utilization_requires_model_life_cycle_assessment.md)
- [\[AAAI 2026\] Extreme Value Monte Carlo Tree Search for Classical Planning](extreme_value_monte_carlo_tree_search_for_classical_planning.md)
- [\[AAAI 2026\] DFDT: Dynamic Fast Decision Tree for IoT Data Stream Mining on Edge Devices](dfdt_dynamic_fast_decision_tree_for_iot_data_stream_mining_on_edge_devices.md)
- [\[CVPR 2026\] More Than Meets the Eye: A Unified Image Fusion Framework via Semantic-Pixel Entropy Trade-off for Zero-Shot Generalization](../../CVPR2026/others/more_than_meets_the_eye_a_unified_image_fusion_framework_via_semantic-pixel_entr.md)

</div>

<!-- RELATED:END -->
