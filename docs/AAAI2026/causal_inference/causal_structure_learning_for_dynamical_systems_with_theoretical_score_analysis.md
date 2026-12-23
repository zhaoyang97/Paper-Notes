---
title: >-
  [论文解读] CaDyT: Causal Structure Learning for Dynamical Systems with Theoretical Score Analysis
description: >-
  [AAAI 2026 Oral][因果推理][因果发现] 提出 CaDyT，结合高斯过程连续时间动力学建模（Adams-Bashforth 积分器实现精确推断）和 MDL 最小描述长度原则进行结构搜索，同时解决不规则采样和因果结构识别两个挑战，在双质点弹簧/菱形图/Rössler 振荡器上大幅超越所有基线（AUPRC 0.79 vs 次优 0.39）。
tags:
  - "AAAI 2026 Oral"
  - "因果推理"
  - "因果发现"
  - "高斯过程"
  - "MDL原则"
  - "动力系统"
  - "不规则采样"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/causal_inference/causal_structure_learning_for_dynamical_systems_with_theoretical_score_analysis/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/causal_inference/causal_structure_learning_for_dynamical_systems_with_theoretical_score_analysis/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# CaDyT: Causal Structure Learning for Dynamical Systems with Theoretical Score Analysis

**会议**: AAAI 2026 Oral  
**arXiv**: [2512.14361](https://arxiv.org/abs/2512.14361)  
**代码**: 附录提供  
**领域**: 因果推理 / 动力系统  
**关键词**: 因果发现, 高斯过程, MDL原则, 动力系统, 不规则采样  
**网页版**: [https://papernotes.org/AAAI2026/causal_inference/causal_structure_learning_for_dynamical_systems_with_theoretical_score_analysis/](https://papernotes.org/AAAI2026/causal_inference/causal_structure_learning_for_dynamical_systems_with_theoretical_score_analysis/)  

## 一句话总结
提出 CaDyT，结合高斯过程连续时间动力学建模（Adams-Bashforth 积分器实现精确推断）和 MDL 最小描述长度原则进行结构搜索，同时解决不规则采样和因果结构识别两个挑战，在双质点弹簧/菱形图/Rössler 振荡器上大幅超越所有基线（AUPRC 0.79 vs 次优 0.39）。

## 研究背景与动机

### 领域现状

**领域现状**：真实世界动力系统按连续时间演化，因果发现需要从观测时间序列推断变量间的依赖关系。现有方法要么假设离散时间（DBN方法有离散化误差），要么无法处理不规则采样。

**现有痛点**：(1) DyNoTears、VARLiNGAM 等假设均匀采样间隔；(2) PC-MCI+ 虽处理不规则数据但无法区分因果方向；(3) 缺乏结构搜索的理论评分保证。

**核心矛盾**：连续时间建模和因果结构识别此前被独立研究，未被统一。

**本文目标** 在统一框架中同时处理不规则采样和因果结构学习。

**切入角度**：GP 精确推断 + Adams-Bashforth 多步积分器（处理连续时间）+ MDL 评分（结构搜索的理论保证）。

**核心 idea**：用 GP+AB 积分器做连续时间建模，用 MDL 得分做因果结构搜索，理论上可证明是 BIC 类正则化对数似然。

## 方法详解

### 整体框架
对每个变量 $X_i$ 的 ODE 分量 $\dot{X}_i = F_i(Pa_i)$，用 GP 建模 $F_i$。通过 MDL 得分贪心搜索因果图：前向加边→反向剪枝。三阶段搜索：(1) 边评分；(2) 前向添加（no-hypercompression 检验）；(3) 后向剪枝冗余边。

### 关键设计

1. **GP + Adams-Bashforth 积分器**：阶数 $s \in \{1,2,3\}$，自定义核函数 $K(\bar{X}^{(n)}, \bar{X}^{(m)}) = \mathbf{b}_n^\top k(\bar{X}^{[n:n+s]}, \bar{X}^{[m:m+s]}) \mathbf{b}_m$，实现连续时间精确推断。高阶积分器对循环系统更鲁棒。

2. **MDL 评分函数**：总描述长度 $L(\mathcal{T}, M) = L(M) + \sum_i L(\nu_i)$，模型复杂度通过 SVD 核矩阵编码，噪声通过最大似然方差编码。**定理 2**证明此得分是有效的正则化对数似然，渐近类似 BIC。

3. **三阶段贪心搜索**：前向阶段计算增益 $\Gamma_{ij}$（加边后描述长度减少量），反向阶段剪除冗余边。复杂度 $O(N^3 D^3 \log D)$。

### 损失函数 / 训练策略
无需训练——GP 超参数通过边际似然优化，结构搜索通过 MDL 贪心算法。

## 实验关键数据

### 主实验

| 方法 | 双质点弹簧 AUPRC↑ | 双线性 AUPRC↑ | Rössler AUPRC↑ |
|------|------------------|--------------|----------------|
| DyNoTears | 0.22 | 0.59 | 0.34 |
| PC-MCI+ | 0.24 | 0.30 | 0.22 |
| VARLiNGAM | 0.39 | 0.44 | 0.30 |
| **CaDyT** | **0.79** | **0.79** | **0.55** |

### 消融/分析
- **独立数据健全性检查**：CaDyT(AB3) 在 10 个独立 ODE 图上发现 0 条虚假边；VARLiNGAM 30%、PC-MCI+ 60%、DyNoTears 100% 假阳性
- **积分阶数**：AB3 在循环图上显著优于 AB1，AB2/AB3 对不规则采样更鲁棒
- 多项式核在部分场景优于 RBF（菱形图 AUPRC 0.925 vs 0.866）

### 关键发现
- CaDyT 在所有基准上大幅超越所有基线（AUPRC 差距 0.21-0.55）
- 独立数据上零假阳性——对比基线 30-100% FPR
- 不规则采样仅轻微影响性能，CaDyT 维持最大优势
- MDL 得分被理论证明为有效的 BIC 类上界

## 亮点与洞察
- **GP+MDL 的组合既有理论保证又有实际效果**——MDL 的 BIC 类上界保证了模型选择的一致性
- **零假阳性**的健全性检查结果非常有说服力——基线方法的高 FPR 暴露了它们的根本缺陷

## 局限与展望
- $O(N^3)$ 的 GP 推断复杂度限制了大规模数据的应用
- 仅在物理动力系统上验证，对生物/社会系统的适用性未测试
- 需要选择核函数类型（RBF vs 多项式），自动核选择可改进

## 相关工作与启发
- **vs DyNoTears**: 连续优化方法，无法处理不规则采样且假阳性率高
- **vs PCMCI+**: 基于条件独立性测试，无法识别因果方向

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ GP+AB积分器+MDL的统一框架有强理论贡献
- 实验充分度: ⭐⭐⭐⭐ 多个物理系统+健全性检查+积分阶数消融
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导严谨，定理证明完整
- 价值: ⭐⭐⭐⭐ 对连续时间因果发现领域有重要推进

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] Sparse Additive Model Pruning for Order-Based Causal Structure Learning](sparse_additive_model_pruning_for_order-based_causal_structure_learning.md)
- [\[CVPR 2026\] A Polynomial Chaos Framework for Causal Discovery in Nonlinear Uncertain Systems](../../CVPR2026/causal_inference/a_polynomial_chaos_framework_for_causal_discovery_in_nonlinear_uncertain_systems.md)
- [\[NeurIPS 2025\] Differentiable Structure Learning and Causal Discovery for General Binary Data](../../NeurIPS2025/causal_inference/differentiable_structure_learning_and_causal_discovery_for_general_binary_data.md)
- [\[ICML 2026\] Unveiling the Structure of Do-Calculus Reasoning via Derivation Graphs](../../ICML2026/causal_inference/unveiling_the_structure_of_do-calculus_reasoning_via_derivation_graphs.md)
- [\[AAAI 2026\] Learning Subgroups with Maximum Treatment Effects without Causal Heuristics](learning_subgroups_with_maximum_treatment_effects_without_causal_heuristics.md)

</div>

<!-- RELATED:END -->
