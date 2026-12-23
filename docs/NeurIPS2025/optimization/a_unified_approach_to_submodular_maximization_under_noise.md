---
title: >-
  [论文解读] A Unified Approach to Submodular Maximization Under Noise
description: >-
  [NeurIPS 2025][优化/理论][子模最大化] 本文提出一个统一的元算法框架，能将任何满足"鲁棒性"条件的精确子模最大化算法作为黑盒，自动转换为持久噪声值预言机下保持近似比（仅损失 $o(1)$）的算法，首次实现了非单调子模函数在拟阵约束和无约束设置下的最优近似比。 领域现状：子模最大化是机器学习、组合优化和经济学…
tags:
  - "NeurIPS 2025"
  - "优化/理论"
  - "子模最大化"
  - "噪声值预言机"
  - "元算法"
  - "近似算法"
  - "拟阵约束"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/optimization/a_unified_approach_to_submodular_maximization_under_noise/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/optimization/a_unified_approach_to_submodular_maximization_under_noise/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Unified Approach to Submodular Maximization Under Noise

**会议**: NeurIPS 2025  
**arXiv**: [2510.21128](https://arxiv.org/abs/2510.21128)  
**代码**: 无  
**领域**: 组合优化 / 理论  
**关键词**: 子模最大化, 噪声值预言机, 元算法, 近似算法, 拟阵约束  
**网页版**: [https://papernotes.org/NeurIPS2025/optimization/a_unified_approach_to_submodular_maximization_under_noise/](https://papernotes.org/NeurIPS2025/optimization/a_unified_approach_to_submodular_maximization_under_noise/)  

## 一句话总结

本文提出一个统一的元算法框架，能将任何满足"鲁棒性"条件的精确子模最大化算法作为黑盒，自动转换为持久噪声值预言机下保持近似比（仅损失 $o(1)$）的算法，首次实现了非单调子模函数在拟阵约束和无约束设置下的最优近似比。

## 研究背景与动机

**领域现状**：子模最大化是机器学习、组合优化和经济学中的基础问题。子模函数具有边际递减性质，广泛出现在特征选择、影响力传播、推荐系统等场景中。标准模型假设有精确值预言机来查询 $f(S)$，在此假设下已有丰富的近似算法：单调+基数约束的贪心算法达到最优 $(1-1/e)$-近似比，非单调无约束的double greedy达到最优 $1/2$-近似比。

**现有痛点**：现实中精确值预言机往往不存在。例如在机器学习中，我们无法访问真实总体分布的损失函数，只能获得噪声估计。Hassidim等人(2017)引入了一个持久噪声（persistent noise）模型：对同一个集合的多次查询总返回相同的噪声值，因此不能通过重复采样来去噪。他们证明了标准贪心算法在此模型下只能获得 $o(1)$-近似——噪声完全摧毁了原始算法的保证。

**核心矛盾**：先前工作针对每种具体问题（基数约束、拟阵约束）分别设计专门的算法和分析。Hassidim(2017)只处理了单调+基数约束；Huang(2022)扩展到一般拟阵但近似比有2倍gap（$(1-1/e)/2$ 而非 $(1-1/e)$）；非单调情况完全空白。每种新设置都需要从头设计算法，缺乏统一理论。

**本文目标** (1) 能否设计一个通用框架，直接复用已有精确算法来解决噪声问题？(2) 能否在拟阵约束下达到最优 $(1-1/e)$-近似比？(3) 能否首次处理非单调子模函数的噪声最大化？

**切入角度**：先前工作使用*确定性*代理函数来平滑噪声，但确定性代理不能在所有情况下保证对真实函数的良好近似。本文的关键洞察是使用*随机*代理函数——通过随机采样平滑集，在期望意义下实现对真实函数的统一近似。

**核心 idea**：构造一个随机代理函数来去噪，然后将任何"鲁棒"的精确值算法作为黑盒在去噪后的代理函数上运行，自动继承原算法的近似保证。

## 方法详解

### 整体框架

元算法（Algorithm 1）的流程：输入是噪声预言机 $\tilde{f}$ 和拟阵约束 $\mathcal{I}$。(1) 选取一个拟阵基 $B_0$；(2) 从 $B_0$ 中随机均匀采样大小为 $h$ 的子集 $H$（平滑集）；(3) 构造代理函数 $F^{H,t}(S) = \mathbb{E}_{H' \sim \binom{H}{t}}[f(S \cup H')]$，用采样近似其噪声版本；(4) 在收缩拟阵 $\mathcal{I}_H$ 上运行任意鲁棒算法 $\mathcal{A}$ 来最大化近似噪声代理函数；(5) 返回 $S_H \cup H'$，其中 $H'$ 是 $H$ 的随机大小为 $t$ 的子集。

### 关键设计

1. **随机代理函数（Random Surrogate Function）**:

    - 功能：将噪声值预言机转化为对真实函数的近似预言机
    - 核心思路：给定平滑集 $H$ 和参数 $t$，代理函数定义为 $F^{H,t}(S) = \frac{1}{\binom{h}{t}} \sum_{H' \in \binom{H}{t}} f(S \cup H')$，即对 $H$ 的所有大小 $t$ 的子集取并集后求平均。因为每个 $f(S \cup H')$ 对应不同的集合查询，噪声之间独立，所以取平均能降低方差。参数 $t$ 的选择是关键：$t$ 足够大使得 $\binom{h}{t}$ 够多以保证去噪效果，但 $t$ 不能太大否则在非单调情况下会因为添加元素而降低函数值
    - 设计动机：Hassidim(2017)使用了确定性代理函数（取 $H$ 的所有子集），但这需要针对具体算法做定制分析。随机选择 $H$ 使得代理函数与原函数在期望上只差一个依赖于 $h/r$ 的因子，从而实现对算法的黑盒使用

2. **鲁棒性条件（Robustness Condition）**:

    - 功能：定义什么样的精确算法可以被元算法使用
    - 核心思路：算法 $\mathcal{A}$ 对 $\varepsilon$-近似预言机 $\hat{f}$（满足 $|\hat{f}(S) - f(S)| \leq \varepsilon$ 对所有查询集）是 $\beta(\varepsilon)$-鲁棒的，如果使用近似预言机时解的质量至多退化 $\beta(\varepsilon)$。关键是这是一个"接口条件"：只需验证现有算法满足此条件，无需修改算法本身
    - 设计动机：将噪声处理（元算法负责）与优化逻辑（已有算法负责）解耦。论文验证了measured continuous greedy和double greedy两个经典算法都满足鲁棒性条件

3. **平滑引理（Smoothing Lemma）**:

    - 功能：证明随机代理函数的最优值与原函数最优值之间的关系
    - 核心思路：利用拟阵的基交换性质，证明 $\mathbb{E}_H[\max_{S \in \mathcal{I}_H} F^{H,t}(S)] \geq (1 - h/(r-h) - t/(h-t)) f(O^*)$（非单调情况），单调情况可去掉 $t/(h-t)$ 项。这保证了在收缩拟阵上最大化代理函数不会与原问题的最优值偏离太多
    - 设计动机：这是元算法理论保证的核心。当 $h = o(r)$ 时，近似比趋近1，保证了元算法输出的解接近最优

### 参数选择与查询复杂度

参数设定为 $m \geq O(\nu^2 f_{max}^2 / \varepsilon^2 \cdot (n + \log(1/\delta)))$，$t \geq \log_2(4m)$，$h = t^2$。总查询次数为 $m \cdot Q(\mathcal{A})$，其中 $Q(\mathcal{A})$ 是原算法的查询复杂度。噪声分布假设为亚指数分布（包含有界、高斯、指数分布等大类）。

## 实验关键数据

### 主要理论结果

| 子模函数 | 约束 | 先前最佳 | 本文结果 | 备注 |
|----------|------|----------|----------|------|
| 单调 | 基数约束 | $(1-1/e)$ [Hassidim 2017] | $(1-1/e)$ | 最优，匹配先前 |
| 单调 | 拟阵约束 | $(1-1/e)/2$ [Huang 2022] | **$(1-1/e)$** | 2倍提升，达到最优 |
| 非单调 | 无约束 | 无结果 | **$1/2$** | 首个结果，且最优 |
| 非单调 | 拟阵约束 | 无结果 | **$1/e$** | 首个结果 |

### 消融实验（理论层面）

| 变体 | 效果 | 说明 |
|------|------|------|
| 确定性代理 → 随机代理 | 消除了算法特定分析的需要 | 核心贡献 |
| 取 $H$ 所有子集 vs 大小 $t$ 子集 | 后者对非单调情况必须 | 控制添加元素对非单调函数的损害 |
| $h,t$ 增大 | 去噪效果更好但近似因子变差 | $h = o(r)$ 时两者平衡 |

### 关键发现

- **统一性革命**：同一个元算法+不同的黑盒内核 = 覆盖所有四种设置（单调/非单调 × 基数/拟阵/无约束），不再需要为每种问题单独设计算法
- **紧致性**：所有达到的近似比在无噪声时也是最优的（信息论下界），噪声仅引入 $o(1)$ 损失
- **鲁棒性验证是关键工匠活**：元算法的通用性依赖于验证具体算法的鲁棒性。论文仔细验证了measured continuous greedy和double greedy的鲁棒性，这部分技术性很强

## 亮点与洞察

- **"黑盒还原"的优雅设计**：元算法完全不需要知道内部算法的工作原理，只需要它满足鲁棒性条件。这种设计使得未来任何新的精确算法都可以自动获得噪声版本，极大增强了理论的可扩展性
- **随机代理函数的巧妙性**：用随机化绕过了确定性代理的固有局限——确定性代理需要对每个算法做定制分析，而随机代理只需要在期望层面证明一个统一的平滑引理
- **实用启示**：在机器学习中，我们几乎总是面对噪声估计的子模优化（如特征选择中的交叉验证估计）。本文的框架意味着可以放心使用标准贪心等算法的现有实现，只需在前端加一层代理函数去噪

## 局限与展望

- **查询复杂度高**：元算法的查询复杂度为 $m \cdot Q(\mathcal{A})$，其中 $m = \tilde{O}(n^5/\varepsilon^2)$。对于大规模问题（$n$ 很大），这可能不实际。降低查询复杂度是重要的开放问题
- **持久噪声假设**：模型假设噪声是持久的（同一集合多次查询返回相同值）。某些应用中噪声可能非持久，此时问题变得更简单（可直接重复采样去噪），本文的技术不直接适用
- **亚指数噪声假设**：需要噪声分布的参数 $(\nu, \alpha)$ 已知。在实际中这些参数可能需要估计，引入额外的不确定性
- **纯理论贡献**：没有实验验证。虽然这对理论论文是标准的，但缺乏对实际应用场景（如budget-constrained feature selection, social influence maximization）的实证评估

## 相关工作与启发

- **vs Hassidim et al. (2017)**: 他们为单调+基数约束设计了专门的去噪贪心算法，达到了 $(1-1/e)$。本文的元算法在此设置下匹配其结果，但额外覆盖了所有其他设置
- **vs Huang et al. (2022)**: 他们使用局部搜索算法+确定性代理处理拟阵约束，但只达到 $(1-1/e)/2$。本文通过随机代理+measured continuous greedy达到最优 $(1-1/e)$，消除了2倍gap
- **vs 近似子模优化 (Horel & Singer)**: 那条线研究的是函数本身近似子模（对抗性噪声），本文研究的是函数是精确子模但值预言机有噪声（随机噪声）。两者问题设置根本不同——对抗性噪声下指数下界使问题更难
- **vs 在线子模最大化**: 在线设置中也需要"鲁棒"算法来处理不确定性，方法论上有相似之处。两个方向可能有更深层的统一

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ 随机代理函数+黑盒还原的框架优雅且强大，统一了此前碎片化的结果
- 实验充分度: ⭐⭐⭐ 纯理论工作，理论结果紧致，但缺乏实验验证
- 写作质量: ⭐⭐⭐⭐⭐ 论文结构清晰，动机自然，技术呈现严谨，证明思路易于跟随
- 价值: ⭐⭐⭐⭐ 对子模优化理论社区有重要意义，统一了分散的结果并开辟了非单调的新领域

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Online Two-Stage Submodular Maximization](online_two-stage_submodular_maximization.md)
- [\[ICML 2026\] A General Framework for Dynamic Consistent Submodular Maximization](../../ICML2026/optimization/a_general_framework_for_dynamic_consistent_submodular_maximization.md)
- [\[ICML 2026\] On the Interaction of Batch Noise, Adaptivity, and Compression, under $(L_0,L_1)$-Smoothness: An SDE Approach](../../ICML2026/optimization/on_the_interaction_of_batch_noise_adaptivity_and_compression_under_l_0l_1-smooth.md)
- [\[NeurIPS 2025\] Second-Order Optimization Under Heavy-Tailed Noise: Hessian Clipping and Sample Complexity](second-order_optimization_under_heavy-tailed_noise_hessian_clipping_and_sample_c.md)
- [\[ICML 2025\] A Unified View on Learning Unnormalized Distributions via Noise-Contrastive Estimation](../../ICML2025/optimization/a_unified_view_on_learning_unnormalized_distributions_via_noise-contrastive_esti.md)

</div>

<!-- RELATED:END -->
