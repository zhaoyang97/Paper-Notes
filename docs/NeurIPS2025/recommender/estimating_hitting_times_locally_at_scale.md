---
title: >-
  [论文解读] Estimating Hitting Times Locally At Scale
description: >-
  [NeurIPS 2025][推荐系统][命中时间] 提出两种局部（亚线性）算法估计图上的命中时间——基于相遇时间的 Algorithm 1 和基于谱截断的 Algorithm 3，无需全图访问仅通过以 $u,v$ 为中心的短随机游走完成估计，在合成和真实图上相对误差 <1.4%，并证明了游走采样的最优样本复杂度下界。
tags:
  - "NeurIPS 2025"
  - "推荐系统"
  - "命中时间"
  - "局部算法"
  - "随机游走"
  - "亚线性复杂度"
  - "谱方法"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/recommender/estimating_hitting_times_locally_at_scale/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/recommender/estimating_hitting_times_locally_at_scale/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Estimating Hitting Times Locally At Scale

**会议**: NeurIPS 2025  
**arXiv**: [2511.04343](https://arxiv.org/abs/2511.04343)  
**代码**: [https://github.com/tkhar/hitting-time-at-scale](https://github.com/tkhar/hitting-time-at-scale)  
**领域**: 图算法 / 随机游走  
**关键词**: 命中时间, 局部算法, 随机游走, 亚线性复杂度, 谱方法  
**网页版**: [https://papernotes.org/NeurIPS2025/recommender/estimating_hitting_times_locally_at_scale/](https://papernotes.org/NeurIPS2025/recommender/estimating_hitting_times_locally_at_scale/)  

## 一句话总结
提出两种局部（亚线性）算法估计图上的命中时间——基于相遇时间的 Algorithm 1 和基于谱截断的 Algorithm 3，无需全图访问仅通过以 $u,v$ 为中心的短随机游走完成估计，在合成和真实图上相对误差 <1.4%，并证明了游走采样的最优样本复杂度下界。

## 研究背景与动机

**领域现状**：命中时间 $H_G(u,v)$ 是随机游走从 $u$ 到 $v$ 的期望步数，广泛用于图聚类、链接预测和推荐系统。精确计算需要 $O(n^3)$（求解线性系统/矩阵求逆），大规模图不可行。

**现有痛点**：朴素的蒙特卡罗方法（模拟到达的随机游走）方差巨大且无理论保证；全局谱方法需要特征值分解 $O(n^3)$；没有方法能从局部子图高效估计命中时间。

**核心矛盾**：命中时间本质上是全局量（依赖图的全局结构），但大规模场景只能做局部计算。能否仅用以 $u,v$ 为中心的短游走得到有保证的估计？

**本文目标** 设计亚线性时间的局部算法估计命中时间，给出理论误差保证和最优性证明。

**切入角度**：关键洞察——命中时间可以通过两个独立随机游走（分别从 $u$ 和 $v$ 出发）的相遇时间来截断和估计。

**核心 idea**：从 $u,v$ 各发出 $\ell$ 条随机游走，利用相遇时间截断命中时间估计，避免全图遍历，运行时间仅依赖混合时间和平稳分布。

## 方法详解

### 整体框架
两种算法：**Algorithm 1**（主要）——从 $u,v$ 各启动 $\ell$ 条随机游走，步进推进，游走相遇时消除并累积命中时间估计。**Algorithm 3**（谱截断）——将命中时间展开为矩阵幂级数，截断到谱间隙决定的项数，每项用短随机游走估计。

### 关键设计

1. **相遇时间截断（Algorithm 1）**:

    - 功能：利用两组游走的相遇事件截断无穷期望
    - 核心思路：Lemma 3.4 证明 $H_G(u,v) = E[\sum_{t<T}(\frac{1}{2}[Y_t=v] - \frac{1}{2}[X_t=v])]$，其中 $T$ 是从 $u,v$ 出发的两个游走的相遇时间。初始化 $\ell$ 对游走，逐步推进，相遇则消除该对并累积贡献 $\tilde{H}_{uv} \leftarrow \tilde{H}_{uv} + (y_v - x_v)/(\ell \cdot \pi(v))$
    - 设计动机：在 Kronecker 积图 $G \times G$ 上的 Markov 链 Chernoff 界保证集中性；相遇时间的集中性（Lemma 3.1）使截断误差可控
    - 复杂度：$O(t_{mix}^3 / (\|\pi\|_2^6 \cdot \pi^2(v) \cdot \varepsilon^2) \cdot \log^3(n/(\pi(u)\pi(v))))$

2. **谱截断算法（Algorithm 3）**:

    - 功能：利用谱分解将命中时间表示为截断幂级数
    - 核心思路：$H_G(u,v) = \sum_{i=0}^{\infty} (\mathbb{1} - \frac{1}{\pi(v)}\mathbb{1}_v)^T W^i \chi_{uv}$，找截断点 $\ell$ 使尾部和 $\leq \varepsilon/2$（由谱间隙 $\lambda$ 决定），每项用 $r$ 条长度为 $i$ 的随机游走估计
    - 设计动机：理论上更清晰但实践中不如 Algorithm 1

3. **最优性证明**:

    - 功能：证明游走采样的样本复杂度下界
    - 核心思路：Theorem 5.1-5.2 证明任何基于游走的局部算法需要 $\Omega(t_{mix}^2 / (\pi^2(v) \varepsilon^2))$ 次游走，Algorithm 1 接近此下界
    - 设计动机：确认算法是（近）最优的

### 损失函数 / 训练策略
- 无训练——纯算法
- 参数：$t_{max} = 100 t_{mix} \ln(n/(\pi(u)\pi(v)))/\|\pi\|_2^2$，$\ell = 2t_{max}^2 \ln(n) / (\pi^2(v) \varepsilon^2)$

## 实验关键数据

### 主实验

| 图 | Algorithm 1 误差 | 采样方法误差 |
|----|-----------------|------------|
| Barabási-Albert | <0.014 | — |
| Erdős-Rényi | <0.014 | — |
| Football (真实) | 0.012±0.009 | 0.025±0.019 |
| Facebook (真实) | — | — |
| Twitter (真实) | 0.002±0.001 | 0.022±0.016 |

### 算法对比

| 算法 | 误差 | 方差 | 适用场景 |
|------|------|------|---------|
| Algorithm 1 (相遇) | 最优 | 最低 | 通用 |
| Algorithm 3 (谱截断) | 较高 | 较高 | 理论分析 |
| 朴素采样 | 最高 | 最高 | 仅参考 |

### 关键发现
- Algorithm 1 在所有图类型上一致优于 Algorithm 3 和朴素采样
- Twitter 等大规模图上误差极低（0.002），说明大图的混合时间特性有利于局部算法
- 不同的节点对采样策略（均匀/度正比/PageRank 正比）对 Algorithm 1 影响极小（<2%）
- 无需知道全局混合时间——附录 F 提出通过二分搜索局部估计

## 亮点与洞察
- **局部算法估计全局量**：命中时间本质上依赖全局结构，但相遇时间截断使得局部短游走就能给出高质量估计
- **理论完备**：给出了近最优的样本复杂度下界，证明算法不能本质上更快
- **实用性强**：真实社交网络上误差 <1.5%，可直接用于推荐系统的相关性度量

## 局限与展望
- 混合时间大的图效率较低（任何局部方法都有此限制）
- 需要连通且非周期的马尔可夫链
- 精度 $\varepsilon$ 越小所需样本越多

## 相关工作与启发
- **vs 有效电阻**: 有效电阻可局部估计（对称），但命中时间不对称（$H(u,v) \neq H(v,u)$），更难
- **vs PersonalizedPageRank**: PPR 也通过局部游走估计，但命中时间需要截断而非收敛

## 评分
- 新颖性: ⭐⭐⭐⭐ 首个有理论保证的局部命中时间估计算法
- 实验充分度: ⭐⭐⭐⭐ 合成+真实图+最优性下界
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导严谨清晰
- 价值: ⭐⭐⭐⭐ 为图上的局部计算提供了新的理论框架

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] ASAP: An Agentic Solution to Auto-Optimize Performance of Large-Scale LLM Training](asap_an_agentic_solution_to_auto-optimize_performance_of_large-scale_llm_trainin.md)
- [\[ICML 2025\] How to Set AdamW's Weight Decay as You Scale Model and Dataset Size](../../ICML2025/recommender/how_to_set_adamws_weight_decay_as_you_scale_model_and_dataset_size.md)
- [\[AAAI 2026\] TraveLLaMA: A Multimodal Travel Assistant with Large-Scale Dataset and Structured Reasoning](../../AAAI2026/recommender/travellama_a_multimodal_travel_assistant_with_large-scale_dataset_and_structured.md)
- [\[ICLR 2026\] C2AL: Cohort-Contrastive Auxiliary Learning for Large-scale Recommendation Systems](../../ICLR2026/recommender/c2al_cohort-contrastive_auxiliary_learning_for_large-scale_recommendation_system.md)
- [\[ICLR 2026\] Adaptive Regularization for Large-Scale Sparse Feature Embedding Models](../../ICLR2026/recommender/adaptive_regularization_for_large-scale_sparse_feature_embedding_models.md)

</div>

<!-- RELATED:END -->
