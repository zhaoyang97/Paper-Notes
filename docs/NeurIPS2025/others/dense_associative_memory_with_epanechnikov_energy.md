---
title: >-
  [论文解读] Dense Associative Memory with Epanechnikov Energy
description: >-
  [NeurIPS 2025 Spotlight][associative memory] 提出基于 Epanechnikov 核的 log-sum-ReLU（LSR）能量函数替代传统的 log-sum-exp（LSE），在 Dense Associative Memory 中首次实现了"精确记忆所有模式 + 同时涌现新的创造性局部极小"的共存，且保持指数级记忆容量。
tags:
  - "NeurIPS 2025 Spotlight"
  - "associative memory"
  - "Hopfield network"
  - "energy function"
  - "Epanechnikov kernel"
  - "emergent memory"
  - "ReLU"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/others/dense_associative_memory_with_epanechnikov_energy/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/others/dense_associative_memory_with_epanechnikov_energy/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Dense Associative Memory with Epanechnikov Energy

**会议**: NeurIPS 2025 Spotlight  
**arXiv**: [2506.10801](https://arxiv.org/abs/2506.10801)  
**代码**: 无  
**领域**: 其他  
**关键词**: associative memory, Hopfield network, energy function, Epanechnikov kernel, emergent memory, ReLU  
**网页版**: [https://papernotes.org/NeurIPS2025/others/dense_associative_memory_with_epanechnikov_energy/](https://papernotes.org/NeurIPS2025/others/dense_associative_memory_with_epanechnikov_energy/)  

## 一句话总结
提出基于 Epanechnikov 核的 log-sum-ReLU（LSR）能量函数替代传统的 log-sum-exp（LSE），在 Dense Associative Memory 中首次实现了"精确记忆所有模式 + 同时涌现新的创造性局部极小"的共存，且保持指数级记忆容量。

## 研究背景与动机
**领域现状**：Dense Associative Memory（DenseAM / Modern Hopfield Network）使用能量函数存储模式。LSE 能量（对应高斯核）是主流选择，可实现指数级记忆容量 $M^* \sim \exp(d)$。

**现有痛点**：LSE 能量存在"记忆与泛化的矛盾"——精确恢复所有原始模式时（$\beta \to \infty$），不会产生新的局部极小；而产生新模式时（有限 $\beta$），原始模式的恢复不再精确。即 LSE 无法同时实现精确记忆和创造性涌现。

**核心矛盾**：传统观点认为完美记忆化（零训练损失/精确检索）与泛化能力相矛盾。类比深度学习中的"双下降"现象，能否在 AM 中找到既能精确存储又能产生有意义新模式的能量函数？

**本文目标** 寻找一种能量函数，使 DenseAM 同时具备精确记忆和涌现性。

**切入角度**：能量函数与概率密度函数的对偶关系——$\exp[-E(\mathbf{x})]$ 是核密度估计。在 KDE 理论中，Epanechnikov 核比高斯核有更优的估计效率，对应 $F(x) = \text{ReLU}(1+x)$。

**核心 idea**：用最优 KDE 核（Epanechnikov/ReLU）替代高斯核（exp）作为分离函数，得到同时支持精确记忆和涌现的 LSR 能量。

## 方法详解

### 整体框架
在 DenseAM 的通用能量框架 $E_\beta(\mathbf{x}) = -Q[\sum_\mu F(\beta S(g(\mathbf{x}), \boldsymbol{\xi}_\mu))]$ 中，用 $F(x) = \text{ReLU}(1+x)$ 和 $Q(x) = \log x$ 定义 LSR 能量，分析其记忆检索、容量和涌现性质。

### 关键设计

1. **LSR 能量函数定义**:

    - 功能：定义新的能量函数 $E_\beta^{\text{LSR}}(\mathbf{x}) = -\frac{1}{\beta}\log(\epsilon + \sum_\mu \text{ReLU}(1 - \frac{\beta}{2}\|\mathbf{x} - \boldsymbol{\xi}_\mu\|^2))$
    - 核心思路：ReLU 的有限支撑使得每个记忆只影响半径 $\sqrt{2/\beta}$ 内的区域。当一个查询点 $\mathbf{x}$ 只落在一个记忆的支撑内时，梯度精确指向该记忆（精确检索）；当落在多个记忆的支撑交叉区域时，梯度指向这些记忆的质心（涌现记忆）
    - 设计动机：LSE 的高斯核有无限支撑，每个点都受所有记忆影响，导致精确检索需要 $\beta \to \infty$，但此时新模式消失。ReLU 的有限支撑使精确检索和涌现可以在同一 $\beta$ 值下共存

2. **精确检索与指数容量（Theorem 1 & 2）**:

    - 功能：证明在适当 $\beta$ 下，所有原始记忆都可精确检索，且单步梯度下降即可完成
    - 核心思路：设最小记忆间距为 r，取 $\beta = 2/(r-\Delta)^2$，则每个记忆周围 $\Delta$ 半径内的任何查询都精确收敛到该记忆。容量为 $M^* = \Theta(\exp(\alpha d))$
    - 设计动机：与 LSE 的"近似"检索（梯度只是近似为零）不同，LSR 在有限 $\beta$ 下梯度精确为零，这是 ReLU 有限支撑的直接结果

3. **全局涌现性（Global Emergence）**:

    - 功能：定义并证明 LSR 能量具有"全局涌现"——所有原始记忆是局部极小，同时存在新的局部极小（涌现记忆）
    - 核心思路：涌现记忆的形式为 $\mathbf{x}^* = \frac{1}{|B(\mathbf{x}^*)|} \sum_{\mu \in B(\mathbf{x}^*)} \boldsymbol{\xi}_\mu$，即落在多个支撑球交叉区域的点收敛到这些记忆的质心。涌现记忆数量可达 $O(\exp(MVd/V \cdot (2/\beta)^{d/2} \cdot \log(...)))$
    - 设计动机：LSE 被证明不满足全局涌现（Proposition 1）——三种情况下都不能同时满足"所有原始记忆可检索"+"存在新局部极小"

### 理论贡献总结
- **Theorem 1**: LSR 能量下，每个记忆有精确的吸引盆，单步梯度下降即可检索
- **Theorem 2**: LSR 同时具有指数级容量和指数级涌现记忆数
- **Proposition 1**: LSE 能量不满足全局涌现（三种情况分析）
- **Proposition 3**: 网格设计下涌现记忆的精确阶为 $\Theta((M^{1/d} - \lambda^{1/d} + 1)^d)$

## 实验关键数据

### 涌现记忆数量分析

| 维度 | 存储模式数 M | 最大涌现记忆数 | 增长比例 |
|------|------------|---------------|---------|
| d=2 | 5-20 | 数百级 | ~10-50× |
| d=4 | 5-20 | 数千级 | ~100-1000× |
| d=8 | 5-20 | 数万级 | ~1000×+ |

### 生成质量对比（混合高斯密度估计）

| 指标 | LSR | LSE |
|------|-----|-----|
| 平均 log-likelihood | **可比或略优** | 基线 |
| 唯一样本数 | **显著多（数量级差距）** | 少（收敛到少数记忆） |
| 原始记忆保留率 | 高 | 高 |

### 图像生成实验

| 数据集 | 效果 |
|--------|------|
| MNIST (10D VAE) | 涌现记忆为原始数字的有意义混合（如 4+9 的融合）|
| TinyImagenet (256D VAE) | 全局涌现可实现，涌现图像视觉上合理但较模糊 |

### 关键发现
- 在临界 $\beta$ 值下，LSR 可产生比存储模式数多几个数量级的新记忆
- LSR 的涌现记忆在已知真实分布时达到与 LSE 相当的 log-likelihood，但多样性远超 LSE（LSE 的 500 个查询收敛到约 10 个记忆）
- 涌现记忆的机制非常简单——它们是近邻记忆子集的质心，但在语义潜空间中解码后呈现出看似"创造性"的新模式

## 亮点与洞察
- **KDE 理论指导 AM 设计**：从最优核密度估计出发选择分离函数，优雅地连接了统计学和联想记忆两个领域
- **ReLU 有限支撑的意外好处**：有限支撑不仅在 KDE 中降低方差，在 AM 中更带来了精确检索（梯度精确为零）和涌现共存的独特性质
- **记忆与泛化不矛盾**：类比深度学习中"过拟合却泛化好"的现象，LSR 证明在 AM 中完美记忆化和创造性生成可以和谐共存
- **涌现与幻觉的类比**：作者指出涌现记忆与 LLM 幻觉有哲学上的相似性——都是从训练数据中"创造出"不存在的内容

## 局限与展望
- **涌现记忆质量有限**：作为近邻质心，涌现记忆在像素空间中往往模糊，在高保真生成任务中不够理想
- **$\beta$ 选择敏感**：全局涌现只在特定 $\beta$ 范围内出现，实际应用中需要精心调优
- **与 Transformer attention 的连接未充分探索**：LSR 梯度对应的不是 softmax 而是稀疏加权平均，但未在实际 attention 实现中验证

## 相关工作与启发
- **vs LSE/Modern Hopfield Network**: LSE 的无限支撑使其在精确检索下无法涌现；LSR 的有限支撑使两者共存
- **vs 稀疏化 softmax 方法（Hu et al. 2023）**: 它们从计算效率角度稀疏化；本文从统计最优性角度得到了自然的稀疏化（ReLU 的零值区域）

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在 AM 中实现精确记忆与涌现的共存，ReLU 能量函数的引入非常优雅
- 实验充分度: ⭐⭐⭐⭐ 理论+数值+图像实验全面，但缺少大规模和高维验证
- 写作质量: ⭐⭐⭐⭐⭐ 理论动机链条清晰（KDE→能量→AM），定义和定理组织严谨
- 价值: ⭐⭐⭐⭐⭐ 对联想记忆理论和 Transformer 理解都有深远影响

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2025\] Modern Methods in Associative Memory](../../ICML2025/others/modern_methods_in_associative_memory.md)
- [\[ICLR 2026\] Dynamical properties of dense associative memory](../../ICLR2026/others/dynamical_properties_of_dense_associative_memory.md)
- [\[NeurIPS 2025\] Fixed-Point RNNs: Interpolating from Diagonal to Dense](fixed-point_rnns_interpolating_from_diagonal_to_dense.md)
- [\[NeurIPS 2025\] Recurrent Self-Attention Dynamics: An Energy-Agnostic Perspective from Jacobians](recurrent_self-attention_dynamics_an_energy-agnostic_perspective_from_jacobians.md)
- [\[ACL 2025\] If Attention Serves as a Cognitive Model of Human Memory Retrieval, What is the Plausible Memory Representation?](../../ACL2025/others/if_attention_serves_as_a_cognitive_model_of_human_memory_retrieval_what_is_the_p.md)

</div>

<!-- RELATED:END -->
