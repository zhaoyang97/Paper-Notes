---
title: >-
  [论文解读] Online Two-Stage Submodular Maximization
description: >-
  [NeurIPS 2025][优化/理论][submodular maximization] 首次提出在线两阶段子模最大化（O2SSM）问题，针对加权阈值势函数（WTP）设计了 RAOCO 算法，通过分数松弛+随机管道舍入实现多项式时间运行下的次线性 $(1-1/e)^2$-regret 保证，同时改进了离线问题的近似比。
tags:
  - "NeurIPS 2025"
  - "优化/理论"
  - "submodular maximization"
  - "online learning"
  - "two-stage optimization"
  - "regret minimization"
  - "matroid constraints"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/optimization/online_two-stage_submodular_maximization/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/optimization/online_two-stage_submodular_maximization/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Online Two-Stage Submodular Maximization

**会议**: NeurIPS 2025  
**arXiv**: [2510.19480](https://arxiv.org/abs/2510.19480)  
**代码**: [GitHub](https://github.com/jasonNikolaou/online-two-stage-sub-max)  
**领域**: 优化 / 子模函数 / 在线学习  
**关键词**: submodular maximization, online learning, two-stage optimization, regret minimization, matroid constraints  
**网页版**: [https://papernotes.org/NeurIPS2025/optimization/online_two-stage_submodular_maximization/](https://papernotes.org/NeurIPS2025/optimization/online_two-stage_submodular_maximization/)  

## 一句话总结
首次提出在线两阶段子模最大化（O2SSM）问题，针对加权阈值势函数（WTP）设计了 RAOCO 算法，通过分数松弛+随机管道舍入实现多项式时间运行下的次线性 $(1-1/e)^2$-regret 保证，同时改进了离线问题的近似比。

## 研究背景与动机
**领域现状**：两阶段子模最大化（2SSM）是 Balkanski et al. (2016) 提出的经典问题——第一阶段选择受限基集 S，第二阶段在 S 上最大化随机选取的子模目标函数。应用场景包括推荐系统（缓存预取 ℓ 个物品，用户到达后从中推荐 k 个）、数据摘要、词典学习等

**现有痛点**：现有工作假设目标函数集合 $\mathcal{F}$ 已知（离线设置）。当 $\mathcal{F}$ 未知、目标函数序列在线到达时，问题更具挑战性

**核心矛盾**：O2SSM 面临双重困难——(1) 第一阶段目标函数 $F(\cdot)$ 不是子模的，不能直接用现有在线子模最大化技术；(2) 即使函数已知，计算 $F(\cdot)$ 本身是 NP-hard 的，无法假设有 oracle 访问

**切入角度**：将目标限制在 WTP 函数子类上，构造凹连续松弛使问题可被在线凸优化（OCO）求解

**核心 idea**：对 WTP 目标构造可高效计算的凹松弛 + 随机管道舍入，将 O2SSM 化归为 OCO 问题

## 方法详解

### 整体框架
RAOCO 算法每一轮：(1) 用 OCO 策略（FTRL/OGA）在分数域 $\tilde{\mathcal{X}}_\ell$ 上计算分数受限基集 $\tilde{x}_t$；(2) 用随机管道舍入（Randomized Pipage Rounding）将分数解转为整数基集 $x_t$；(3) 观察到目标函数 $f_t$ 后构造凹松弛 $\tilde{F}_t$，供下一轮 OCO 使用。

### 关键设计

1. **凹松弛的构造与性质**：

    - 功能：将 NP-hard 的离散奖励函数 $F(x) = \max_{y \in \mathcal{Y}(x)} f(y)$ 松弛为可处理的连续优化问题
    - 核心思路：对 WTP 函数 $f(y) = \sum_j c_j \min\{b_j, y \cdot w_j\}$，域松弛到 $[0,1]^n$ 后天然是凹的。松弛后的 $\tilde{F}(\tilde{x}) = \max_{\tilde{y} \in \tilde{\mathcal{Y}}(\tilde{x})} \tilde{f}(\tilde{y})$ 也是凹的且 Lipschitz 连续，超梯度可通过求解线性规划在多项式时间计算
    - 设计动机：凹性+可计算超梯度使得 FTRL/OGA 可直接应用，绕过了目标函数非子模且 NP-hard 的双重障碍

2. **随机管道舍入的近似保证**：

    - 功能：将分数解无损（期望意义）地转为整数解
    - 核心思路：证明管道舍入产生的分布满足子模支配性质，可应用竞争解析方案（CRS）获得近似保证：$\mathbb{E}[F(\Xi(\tilde{x}))] \geq c_\mathcal{M} \cdot (1-1/e) \cdot \tilde{F}(\tilde{x})$
    - 设计动机：标准 CRS 要求坐标独立采样，管道舍入不满足此条件，但子模支配性质提供了替代保证

3. **α-Regret 框架**：

    - 与预知全部函数序列的最优 α-近似离线算法比较，而非与精确最优比较
    - 主定理：RAOCO 对一般 matroid 约束达到 $(1-1/e)^2$-regret $= O(\ell GM^2\sqrt{nT})$；对 rank-k 均匀 matroid 达到更好的 $(1-1/e)(1-e^{-k}k^k/k!)$-regret

## 实验关键数据

### 主实验（7个数据集）

| 数据集 | n | ℓ | k | 说明 |
|--------|---|---|---|------|
| Wikipedia | 407 | 20 | 5 | 文章代表性选择 |
| Images | 150 | 20 | 5 | 图像集合摘要 |
| MovieRec | 1000 | 10 | 4 | 电影推荐 |
| Influence | 34 | 8 | 3 | 影响力最大化 |
| HotpotQA | 111,140 | 150 | 4 | QA语料摘要 |

在所有数据集上，RAOCO 的三种变体（OGA, FTRL-L2, FTRL-H）均优于或匹配一阶段基线（1S-OGA），在 Influence、Images 和 Coverage 数据集上优势尤为显著。Coverage 数据集上 RAOCO 几乎达到 1S-OGA 两倍的平均奖励。

### 消融/对比

| 方法 | 类型 | 说明 |
|------|------|------|
| RAOCO-OGA/FTRL | 在线两阶段 | 本文方法，一致最优 |
| 1S-OGA | 在线一阶段 | 忽略两阶段结构，性能次优 |
| OFLN-CO | 离线 | Balkanski et al. (2016)，需 k>1 |
| OFLN-RGR | 离线 | Stan et al. (2017)，所有数据集上与 OPT 重合 |
| Random | 在线 | 随机选取，下界参考 |

### 关键发现
- 两阶段感知的在线算法显著优于一阶段在线算法，验证了两阶段结构建模的价值
- RAOCO 的在线性能接近离线最优算法（OFLN-RGR），展示了凹松弛+舍入策略的有效性
- 三种 OCO 策略（OGA, FTRL-L2, FTRL-H）性能相近，算法对策略选择不敏感

## 亮点与洞察
- **理论贡献扎实**：首次为 O2SSM 提供了多项式时间算法和次线性 regret 保证，同时改进了离线 2SSM 在基数约束下的近似比
- **凹松弛的构造巧妙**：WTP 函数的 min-sum 结构使得域松弛天然保持凹性，避开了一般子模函数松弛不凹的困难
- **子模支配性在舍入分析中的应用新颖**：绕过了 CRS 对坐标独立性的要求
- **理论-实践一致性好**：实验结果与理论保证吻合，在线算法确实逼近离线最优

## 局限与展望
- 限制在 WTP 函数类上，无法处理一般单调子模函数
- 假设全信息反馈（每轮观察完整目标函数），扩展到 bandit 反馈是开放问题
- 实验规模中等（最大 n=111,140），更大规模场景的可扩展性需验证

## 相关工作与启发
- **vs Balkanski et al. (2016)**：他们的离线算法用基础随机舍入，本文用管道舍入+CRS 改进了近似比
- **vs Stan et al. (2017)**：他们提出了一般 matroid 约束下的离线算法（近似比 0.43），本文在线版本达到 0.40，非常接近
- **vs Si Salem et al. (2024)**：他们解决了一阶段在线 WTP 最大化，本文推广到两阶段
- 对推荐系统中的预取/缓存策略设计有直接应用价值

## 评分
- 新颖性: ⭐⭐⭐⭐ 首次定义并解决 O2SSM 问题，理论工具组合新颖
- 实验充分度: ⭐⭐⭐⭐ 7个数据集覆盖多种应用，含对比和变体分析
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义清晰，理论推导严谨，符号使用一致
- 价值: ⭐⭐⭐⭐ 对在线组合优化和推荐系统有理论和实践价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] A Unified Approach to Submodular Maximization Under Noise](a_unified_approach_to_submodular_maximization_under_noise.md)
- [\[NeurIPS 2025\] Train with Perturbation, Infer after Merging: A Two-Stage Framework for Continual Learning](train_with_perturbation_infer_after_merging_a_two-stage_framework_for_continual_.md)
- [\[NeurIPS 2025\] Effective Policy Learning for Multi-Agent Online Coordination Beyond Submodular Objectives](effective_policy_learning_for_multi-agent_online_coordination_beyond_submodular_.md)
- [\[ICML 2026\] A General Framework for Dynamic Consistent Submodular Maximization](../../ICML2026/optimization/a_general_framework_for_dynamic_consistent_submodular_maximization.md)
- [\[ICML 2026\] Budget-Feasible Mechanisms for Submodular Welfare Maximization in Procurement Auctions](../../ICML2026/optimization/budget-feasible_mechanisms_for_submodular_welfare_maximization_in_procurement_au.md)

</div>

<!-- RELATED:END -->
