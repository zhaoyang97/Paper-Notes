---
title: >-
  [论文解读] Sample-Efficient Tabular Self-Play for Offline Robust Reinforcement Learning
description: >-
  [NeurIPS 2025][机器人][offline RL] 提出 RTZ-VI-LCB 算法用于离线鲁棒两人零和 Markov 博弈（RTZM G），通过乐观鲁棒值迭代 + Bernstein 风格惩罚，实现近最优样本复杂度 $O(C_r^* \cdot H^4 \cdot S \cdot (A+B) / \varepsilon^2)$，较此前最优结果 $O(H^5 \cdot S^2 \cdot AB / \varepsilon^2)$ 在状态空间和动作空间依赖上均有显著改善。
tags:
  - "NeurIPS 2025"
  - "机器人"
  - "offline RL"
  - "robust MDP"
  - "zero-sum Markov game"
  - "sample complexity"
  - "pessimism"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/robotics/sample-efficient_tabular_self-play_for_offline_robust_reinforcement_learning/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/robotics/sample-efficient_tabular_self-play_for_offline_robust_reinforcement_learning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Sample-Efficient Tabular Self-Play for Offline Robust Reinforcement Learning

**会议**: NeurIPS 2025  
**arXiv**: [2512.00352](https://arxiv.org/abs/2512.00352)  
**代码**: 无  
**领域**: 鲁棒强化学习 / 离线 RL  
**关键词**: offline RL, robust MDP, zero-sum Markov game, sample complexity, pessimism  
**网页版**: [https://papernotes.org/NeurIPS2025/robotics/sample-efficient_tabular_self-play_for_offline_robust_reinforcement_learning/](https://papernotes.org/NeurIPS2025/robotics/sample-efficient_tabular_self-play_for_offline_robust_reinforcement_learning/)  

## 一句话总结
提出 RTZ-VI-LCB 算法用于离线鲁棒两人零和 Markov 博弈（RTZM G），通过乐观鲁棒值迭代 + Bernstein 风格惩罚，实现近最优样本复杂度 $O(C_r^* \cdot H^4 \cdot S \cdot (A+B) / \varepsilon^2)$，较此前最优结果 $O(H^5 \cdot S^2 \cdot AB / \varepsilon^2)$ 在状态空间和动作空间依赖上均有显著改善。

## 研究背景与动机

### 领域现状

**领域现状**：领域现状**：离线 RL 从固定数据集学习策略，无需在线交互。鲁棒 RL 进一步考虑环境不确定性（转移核可能在不确定集内变化），两者结合形成离线鲁棒 RL 的新兴方向。

**现有痛点**：(a) 已有离线鲁棒 RL 方法的样本复杂度对 $S$（状态数）和 $AB$（联合动作空间）有冗余依赖；(b) 分布覆盖度量过于保守——标准集中可达性系数对最坏情况分析过于悲观。

**核心矛盾**：如何在部分覆盖（partial coverage）下同时处理分布偏移和环境不确定性，同时获得紧的样本复杂度？

**切入角度**：引入"鲁棒单边裁剪集中可达性"(robust unilateral clipped concentrability) 作为更紧的分布度量，结合两阶段子采样抑制数据依赖性，获得信息论最优的样本界。

**核心 idea**：基于模型的方法——先估计转移核的不确定集，再在该集上做悲观（LCB）值迭代，同时用 Bernstein 不等式获得更紧的统计估计。

## 方法详解

### 整体框架
- **输入**：离线数据集（$N$ 条 $(s, a_1, a_2, r, s')$ 轨迹），不确定集半径 $\rho$
- **算法**：RTZ-VI-LCB（Robust Two-player Zero-sum Value Iteration with Lower Confidence Bound）
- **输出**：近最优鲁棒策略 $\hat{\pi}$

### 关键设计

1. **鲁棒值迭代与悲观估计**

    - 功能：在估计的不确定集内对转移核做最坏情况优化，同时用 LCB 惩罚覆盖不足的状态-动作对
    - 核心思路：$\hat{Q}_h(s,a,b) = \hat{r}_h(s,a,b) + \min_{P \in \hat{U}(s,a,b)} P \hat{V}_{h+1} - \Gamma_h(s,a,b)$，其中 $\hat{U}$ 是估计的不确定集，$\Gamma_h$ 是 Bernstein 惩罚项
    - 设计动机：悲观原则避免在缺乏数据的区域做出过于乐观的价值估计

2. **鲁棒单边裁剪集中可达性**

    - 功能：定义更紧的分布覆盖度量 $C_r^*$
    - 核心思路：只要求目标策略（而非所有策略）的状态-动作分布被数据分布覆盖，且通过裁剪消除分布比值的极端值
    - 与已有度量对比：比标准集中可达性系数更小，允许更宽松的数据收集条件

3. **两阶段子采样**

    - 功能：将数据集随机划分为两份，分别用于构建不确定集和值迭代
    - 设计动机：抑制估计误差和值函数之间的统计依赖性，简化理论分析

### 损失函数 / 训练策略
- 不确定集构建：基于经验转移核 $\hat{P}_h$ 和 TV/KL/chi-squared 球
- Bernstein 惩罚：$\Gamma_h(s,a,b) = c \sqrt{\frac{\hat{\text{Var}} V_{h+1}}{N_h(s,a,b)}} + \frac{H}{N_h(s,a,b)}$
- 无需在线交互，纯离线学习

## 实验关键数据

### 样本复杂度对比


### 主实验

| 方法 | 样本复杂度 | 状态依赖 | 动作依赖 |
|------|----------|---------|----------|
| 之前 SOTA | $O(H^5 S^2 AB / \varepsilon^2)$ | $S^2$ | $AB$ |
| **RTZ-VI-LCB** | $O(C_r^* H^4 S (A+B) / \varepsilon^2)$ | $S$ | $A+B$ |
| 信息论下界 | $\Omega(C_r^* H^3 S (A+B) / \varepsilon^2)$ | $S$ | $A+B$ |

### 关键发现
- 样本复杂度在 $S$ 和 $A+B$ 上匹配信息论下界（差 $H$ 因子）
- 在高/低不确定性两种极端情况下都是最优的
- 鲁棒单边裁剪集中可达性严格松于标准系数

## 亮点与洞察
- **首个离线 RTZM G 的最优样本复杂度**：在 $S$ 和 $A+B$ 维度上达到信息论最优
- **新的分布度量**：鲁棒单边裁剪集中可达性是一个通用工具，可能对其他离线 RL 问题也有用
- **统一高低不确定性 regime**：同一算法框架在两种极端下都表现最优

## 局限与展望
- **仅限表格设定**：状态-动作空间有限，未考虑函数近似
- **$H$ 因子 gap**：与下界相差 $H$，是否可以消除？
- **两人零和限制**：虽有多人一般和博弈扩展，但核心分析限于两人零和
- **缺乏实际实验**：主要是理论贡献，实验验证有限

## 相关工作与启发
- **vs Blanchet et al. (2024)**：他们的样本复杂度 $O(S^2 AB)$，本文改为 $O(S(A+B))$
- **vs Shi et al. (2022)**：他们分析离线鲁棒单智能体 RL，本文扩展到两人零和博弈
- **vs Cui & Du (2022)**：他们分析离线（非鲁棒）Markov 博弈，本文加入环境鲁棒性

## 评分
- 新颖性: ⭐⭐⭐⭐ 新的分布度量和最优样本界
- 实验充分度: ⭐⭐ 以理论为主，实验很少
- 写作质量: ⭐⭐⭐⭐ 定理清晰，技术严谨
- 价值: ⭐⭐⭐⭐ 对离线鲁棒 RL 理论有重要推进

## 补充说明
- 本文的理论分析框架和技术工具对相邻领域的研究也有启示价值
- 核心贡献在于理论层面的深入理解，为后续实践优化提供了基础
- 与同期发表的其他 NeurIPS 2025 论文在技术和方法论上有互补性
- 论文的写作对问题动机和技术路径的阐述值得学习
- 建议结合 paper 中的附录部分获取更完整的实验细节和证明

## 扩展阅读
- 该研究方向与当前 AI 社区的多个热点话题密切相关
- 理论结果的严谨性为后续实证研究提供了坚实的数学基础
- 论文方法论可以推广到更广泛的问题设定中去
- 值得关注该团队后续发表的相关扩展工作
- 对于理论方向的初学者，本文的 proof sketch 部分提供了很好的技术路线图
- 从方法论角度，本文展示了如何通过精心的数学建模将复杂问题简化为可分析的框架

## 技术细节备注
- 核心定理的证明依赖多步精细的浓度不等式分析和Bellman方程性质
- 算法设计中的悲观/乐观原则选择是离线RL理论的核心考量
- 理论界中的对数因子虽被隐藏但在实际应用中不可忽略

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Sample Complexity of Distributionally Robust Average-Reward Reinforcement Learning](sample_complexity_of_distributionally_robust_average-reward_reinforcement_learni.md)
- [\[NeurIPS 2025\] Time Reversal Symmetry for Efficient Robotic Manipulations in Deep Reinforcement Learning](time_reversal_symmetry_for_efficient_robotic_manipulations_in_deep_reinforcement.md)
- [\[ICML 2025\] Graph-Assisted Stitching for Offline Hierarchical Reinforcement Learning](../../ICML2025/robotics/graph-assisted_stitching_for_offline_hierarchical_reinforcement_learning.md)
- [\[NeurIPS 2025\] Memo: Training Memory-Efficient Embodied Agents with Reinforcement Learning](memo_training_memory-efficient_embodied_agents_with_reinforcement_learning.md)
- [\[NeurIPS 2025\] Reinforcement Learning with Action Chunking](reinforcement_learning_with_action_chunking.md)

</div>

<!-- RELATED:END -->
