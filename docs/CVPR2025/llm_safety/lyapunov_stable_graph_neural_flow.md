---
title: >-
  [论文解读] Lyapunov Stable Graph Neural Flow
description: >-
  [CVPR 2025][安全][图神经网络] 将 Lyapunov 稳定性理论（整数阶和分数阶）与图神经流集成，通过可学习 Lyapunov 函数和投影机制将 GNN 特征动态约束在稳定空间中，首次为图神经流提供可证明的对抗鲁棒性保证，且与对抗训练正交可叠加。 领域现状 领域现状：领域现状：基于动力系统的 GNN（如 G…
tags:
  - "CVPR 2025"
  - "安全"
  - "图神经网络"
  - "对抗鲁棒性"
  - "Lyapunov稳定性"
  - "分数阶微分方程"
  - "控制理论"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/llm_safety/lyapunov_stable_graph_neural_flow/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/llm_safety/lyapunov_stable_graph_neural_flow/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Lyapunov Stable Graph Neural Flow

**会议**: CVPR 2025  
**arXiv**: [2603.12557](https://arxiv.org/abs/2603.12557)  
**代码**: 无  
**领域**: 安全  
**关键词**: 图神经网络, 对抗鲁棒性, Lyapunov稳定性, 分数阶微分方程, 控制理论  
**网页版**: [https://papernotes.org/CVPR2025/llm_safety/lyapunov_stable_graph_neural_flow/](https://papernotes.org/CVPR2025/llm_safety/lyapunov_stable_graph_neural_flow/)  

## 一句话总结
将 Lyapunov 稳定性理论（整数阶和分数阶）与图神经流集成，通过可学习 Lyapunov 函数和投影机制将 GNN 特征动态约束在稳定空间中，首次为图神经流提供可证明的对抗鲁棒性保证，且与对抗训练正交可叠加。

## 研究背景与动机

### 领域现状

**领域现状**：领域现状**：基于动力系统的 GNN（如 GRAND、GREAD、FROND）将节点特征更新建模为微分方程演化，但仍然脆弱于对抗扰动

**现有痛点**：传统防御（对抗训练、数据净化）计算开销大且缺乏理论保证；现有动力系统视角的鲁棒性分析（如 Hamiltonian 能量守恒）仅提供启发式稳定性而非严格证明

**核心矛盾**：GNN 在对抗样本上失败的根本原因是忽略了保持底层稳定性结构——模型动态可能在扰动下偏离稳定平衡点

**本文目标**：能否用 Lyapunov 稳定性理论为图神经流提供严格的理论稳定性保证？

**切入角度**：Lyapunov 直接法——构造正定且递减的 Lyapunov 函数即可判定系统稳定，无需显式求解微分方程

**核心 idea**：用可学习的 Lyapunov 函数 + 投影机制将图神经流的动态约束到稳定流形上

## 方法详解

### 整体框架
节点特征演化建模为整数阶或分数阶 ODE：$\frac{d\mathbf{U}(t)}{dt} = \mathcal{F}(t, \mathbf{U}(t); \mathbf{W})$ 或 $D_t^\beta \mathbf{U}(t) = \mathcal{F}(t, \mathbf{U}(t); \mathbf{W})$。Lyapunov 稳定性模块将基础动态投影到满足 Lyapunov 直接法条件的稳定空间。平衡点分离分类层最大化不同类别平衡点间距。

### 关键设计

1. **可学习 Lyapunov 函数**:

    - 功能：构造满足 Lyapunov 稳定性条件的能量函数
    - 核心思路：用输入凸神经网络（ICNN）实现 Lyapunov 函数 $V(t, \mathbf{U})$，保证正定性（$V(\mathbf{U}^*) = 0$, $V > 0$ elsewhere）和递减性（$\dot{V} \leq -cV$）。ICNN 结构天然保证凸性，通过投影权重非负约束实现
    - 设计动机：手工设计 Lyapunov 函数难以适应复杂图数据，可学习的方式兼顾理论保证和灵活性

2. **稳定性投影机制**:

    - 功能：将基础图神经流的动态投影到满足 Lyapunov 条件的稳定流形
    - 核心思路：给定基础动态 $\mathcal{F}$，如果当前方向违反 Lyapunov 条件（$\dot{V} > -cV$），则投影修正为最接近的满足条件的方向 $\hat{\mathcal{F}}$。投影保证系统在对抗扰动下仍收敛到稳定平衡点
    - 设计动机：硬约束比软正则化更能保证稳定性——正则化可能被其他损失淹没，投影则始终满足

3. **平衡点分离分类层**:

    - 功能：最大化不同类别平衡点之间的距离
    - 核心思路：设计特殊分类层使每个类别的平衡点 $\mathbf{U}^*$ 在特征空间中充分分离
    - 设计动机：如果不同类别的平衡点太近，即使系统稳定也容易被跨类扰动影响

### 训练策略
- Lyapunov 稳定性模块作为硬约束嵌入 ODE 求解过程，与标准交叉熵损失联合训练
- 方法与对抗训练正交，可叠加使用
- ICNN 权重通过 ReLU 投影保证非负性，每步 forward 后 clamp
- ODE 积分步数 T=1.0，使用 Dormand-Prince (dopri5) 自适应求解器
- 分数阶版本使用 Grünwald-Letnikov 离散化，阶数 $\beta \in (0,1)$ 作为可学习参数
- 稳定性常数 $c$ 通过验证集调优，典型值在 0.1-1.0 范围

## 实验关键数据

### 主实验（对抗攻击下的节点分类）

| 方法 | 清洁准确率 | Metattack | DICE | 说明 |
|------|---------|----------|------|------|
| GCN | 基线 | 大幅下降 | 大幅下降 | 无防御 |
| GRAND | 中等 | 中等下降 | 中等下降 | 动力系统基线 |
| HANG | 中等 | 略好 | 略好 | 能量守恒 |
| **IL-GNN (Ours)** | **高** | **显著更好** | **显著更好** | 整数阶Lyapunov |
| **FL-GNN (Ours)** | **高** | **最好** | **最好** | 分数阶Lyapunov |

### 消融实验

| 配置 | 说明 |
|------|------|
| 基础流 (无Lyapunov) | 对抗攻击下显著退化 |
| + Lyapunov 投影 | 鲁棒性大幅提升 |
| + 平衡点分离 | 进一步改善类间区分 |
| + 对抗训练叠加 | 效果累积，实现最优鲁棒性 |

### 关键发现
- 整数阶和分数阶 Lyapunov 稳定模块都显著提升鲁棒性，分数阶略优（记忆效应捕捉历史状态更好）
- 方法与对抗训练正交——叠加后效果累积而非替代，这是因为 Lyapunov 约束和对抗训练作用在不同层面
- 在黑盒/白盒、毒化/逃避等多种攻击场景下一致有效
- 清洁准确率接近甚至超过基线——稳定性约束不损害正常性能

## 亮点与洞察
- **控制理论+图学习的桥梁**非常优雅：Lyapunov 理论本质上就是关于"系统在扰动下是否回到平衡"的数学框架，与对抗鲁棒性天然契合
- **硬约束 vs 软正则**：投影机制保证稳定性条件始终满足，不像损失项权重可能被淹没
- **分数阶扩展**有理论深度：从整数阶推广到分数阶的 Mittag-Leffler 稳定性判据
- **正交性**是重要实用属性：可以作为插件增强任何现有防御

## 局限与展望
- ICNN 的表达能力受限于凸性约束——可能无法建模某些复杂 Lyapunov 面
- 投影机制增加 ODE 求解的计算开销
- 仅在节点分类任务上验证，图分类/链接预测等任务未涉及
- 分数阶 ODE 的数值求解本身计算量较大
- 平衡点分离分类层的设计较启发式，缺少理论分析

## 相关工作与启发
- **vs HANG**: 同为能量/动力系统视角，但HANG用Hamiltonian能量守恒，本文用Lyapunov能量递减——递减比守恒更直接对应稳定性
- **vs 对抗训练**: 数据增强层面 vs 动态约束层面，正交互补
- **vs FROND**: 基础分数阶流模型，本文在其上增加Lyapunov稳定性保证
- **更广泛启发**：Lyapunov框架可推广到其他基于ODE的网络（如Neural ODE、持续正则化流），为连续深度模型提供通用鲁棒性工具

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将Lyapunov直接法引入GNN，理论创新显著
- 实验充分度: ⭐⭐⭐⭐ 多攻击场景+叠加实验，但数据集较标准
- 写作质量: ⭐⭐⭐⭐ 数学严谨，但对非控制论背景读者门槛高
- 价值: ⭐⭐⭐⭐ 为GNN鲁棒性提供了新的理论基础

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Influence Functions for Edge Edits in Non-Convex Graph Neural Networks](../../NeurIPS2025/llm_safety/influence_functions_for_edge_edits_in_non-convex_graph_neural_networks.md)
- [\[ICLR 2026\] ATEX-CF: Attack-Informed Counterfactual Explanations for Graph Neural Networks](../../ICLR2026/llm_safety/atex-cf_attack-informed_counterfactual_explanations_for_graph_neural_networks.md)
- [\[NeurIPS 2025\] Robust Graph Condensation via Classification Complexity Mitigation](../../NeurIPS2025/llm_safety/robust_graph_condensation_via_classification_complexity_mitigation.md)
- [\[AAAI 2026\] FairGSE: Fairness-Aware Graph Neural Network without High False Positive Rates](../../AAAI2026/llm_safety/fairgse_fairness-aware_graph_neural_network_without_high_false_positive_rates.md)
- [\[NeurIPS 2025\] Dual-Flow: Transferable Multi-Target, Instance-Agnostic Attacks via In-the-wild Cascading Flow Optimization](../../NeurIPS2025/llm_safety/dual-flow_transferable_multi-target_instance-agnostic_attacks_via_in-the-wild_ca.md)

</div>

<!-- RELATED:END -->
