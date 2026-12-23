---
title: >-
  [论文解读] Do Neural Networks Need Gradient Descent to Generalize? A Theoretical Study
description: >-
  [NeurIPS 2025][优化/理论][generalization] 本文在矩阵分解（神经网络理论的经典测试平台）上证明了 Guess & Check（随机抽参数直到拟合训练集）的泛化能力随宽度增加而退化（首次证明存在 G&C 可证明劣于梯度下降的典范情况），但随深度增加而改善，揭示了宽度和深度对泛化的截然不同作用。
tags:
  - "NeurIPS 2025"
  - "优化/理论"
  - "generalization"
  - "volume hypothesis"
  - "Guess & Check"
  - "matrix factorization"
  - "implicit bias"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/optimization/do_neural_networks_need_gradient_descent_to_generalize_a_theoretical_study/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/optimization/do_neural_networks_need_gradient_descent_to_generalize_a_theoretical_study/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Do Neural Networks Need Gradient Descent to Generalize? A Theoretical Study

**会议**: NeurIPS 2025  
**arXiv**: [2506.03931](https://arxiv.org/abs/2506.03931)  
**代码**: 无  
**领域**: 学习理论 / 泛化理论  
**关键词**: generalization, volume hypothesis, Guess & Check, matrix factorization, implicit bias  
**网页版**: [https://papernotes.org/NeurIPS2025/optimization/do_neural_networks_need_gradient_descent_to_generalize_a_theoretical_study/](https://papernotes.org/NeurIPS2025/optimization/do_neural_networks_need_gradient_descent_to_generalize_a_theoretical_study/)  

## 一句话总结
本文在矩阵分解（神经网络理论的经典测试平台）上证明了 Guess & Check（随机抽参数直到拟合训练集）的泛化能力随宽度增加而退化（首次证明存在 G&C 可证明劣于梯度下降的典范情况），但随深度增加而改善，揭示了宽度和深度对泛化的截然不同作用。

## 研究背景与动机
**领域现状**：过参数化神经网络通过梯度下降训练后通常具有良好泛化能力，传统观点将此归因于梯度下降的隐式偏差（implicit bias），即 GD 倾向于找到特定性质的解（如低秩、低范数）。

**现有痛点**：近期"体积假说"（volume hypothesis）挑战了传统观点——该假说认为好泛化性并非来自 GD 的特殊偏好，而是因为泛化好的权重设置本身在参数空间中占据更大"体积"。如果体积假说成立，则 Guess & Check（从先验分布随机抽样直到拟合训练数据）也能达到和 GD 相当的泛化。

**核心矛盾**：实验证据相互矛盾——Chiang et al. 认为 G&C 与 GD 表现相当且宽度有利，Peleg et al. 则发现 G&C 劣于 GD 且宽度无益。这些均为纯实验工作，存在混淆因素，缺乏理论分析。

**切入角度**：选择矩阵分解（matrix factorization）作为理论可控的经典测试平台，允许同时研究宽度和深度的影响，排除实验中的混淆因素。

**核心 idea**：增加宽度使 G&C 的泛化退化到和不拟合训练数据一样差（Theorem 1），但增加深度使 G&C 的泛化趋于完美（Theorem 2）——宽深的作用截然相反。

## 方法详解

### 整体框架
- **问题设定**：低秩矩阵感知（low rank matrix sensing），即从线性测量中恢复低秩矩阵 $W^*$
- **矩阵分解参数化**：$W = W_d \sigma(W_{d-1} \sigma(\cdots \sigma(W_1)))$，宽度 $k$，深度 $d$，激活函数 $\sigma$
- **两种优化器对比**：
    - 梯度下降（GD）：从小随机初始化开始迭代
    - Guess & Check（G&C）：从先验分布反复抽样，直到训练损失小于阈值

### 关键设计

1. **Theorem 1：宽度增加 → G&C 泛化退化**

    - 功能：证明对反对称激活函数（如 linear、tanh、sine），G&C 的泛化随宽度趋于无穷而退化到"随机猜测"水平
    - 核心思路：利用深度网络的 NNGP（Neural Network Gaussian Process）收敛——当宽度 $k \to \infty$ 时，矩阵分解的输出收敛到一个随机矩阵 $W_{\text{iid}}$，其条目独立同分布。此时训练损失和泛化损失统计独立，条件化训练数据拟合不提供关于泛化的任何信息
    - 关键条件：激活函数反对称 $\sigma(-\alpha) = -\sigma(\alpha)$，保证列之间的独立性
    - 有限宽度界：当先验为高斯时，后验概率与先验概率的差为 $O(1/\sqrt{k})$

2. **Theorem 2：深度增加 → G&C 泛化改善**

    - 功能：证明对线性激活和归一化高斯先验，G&C 的泛化随深度趋于无穷而趋于完美
    - 核心思路：深层矩阵分解 $W = W_d W_{d-1} \cdots W_1$ 的归一化先验产生强烈的低秩偏好。当 $d \to \infty$ 时，$W$ 的奇异值分布集中到只有一个非零奇异值（即秩为 1），使得参数空间中"低秩"解的体积远大于"高秩"解
    - 隐式正则化解释：深度本身通过先验的几何效应实现了秩最小化，不需要 GD 的隐式偏差

3. **实验验证**

    - 功能：在矩阵分解上实现 G&C（通过 MCMC 采样后验）和 GD，验证理论预测
    - 观察：G&C 的泛化随宽度增加而剧烈退化（验证 Theorem 1），随深度增加而显著改善（验证 Theorem 2）；GD 在所有宽度和深度下都保持良好泛化

### 损失函数 / 训练策略
- 训练损失：$\mathcal{L}_{\text{train}}(W) = \frac{1}{n} \sum_{i=1}^n (\langle A_i, W \rangle - y_i)^2$
- 泛化损失：$\mathcal{L}_{\text{gen}}(W) = \frac{1}{|\mathcal{B}|} \sum_{A \in \mathcal{B}} (\langle A, W \rangle - \langle A, W^* \rangle)^2$
- G&C 等价于从后验 $\mathcal{P}(\cdot | \mathcal{L}_{\text{train}} < \epsilon)$ 中采样
- 先验分布：Kaiming 缩放（$1/\sqrt{m_j}$）+ 可选归一化（保持乘积范数为 1）

## 实验关键数据

### 主实验（矩阵分解，不同宽度/深度）

| 设定 | 宽度变化 | 深度变化 | GD 泛化 | G&C 泛化 |
|------|---------|---------|--------|---------|
| 线性激活 | 增加 → G&C 退化 | 增加 → G&C 改善 | 始终好 | 宽度↑差/深度↑好 |
| tanh 激活 | 增加 → G&C 退化 | 增加 → G&C 改善 | 始终好 | 同上 |

### 消融实验

| 配置 | 关键发现 |
|------|---------|
| 反对称 vs 非反对称激活 | 反对称（tanh, sine, linear）满足 Theorem 1；ReLU（非反对称）行为可能不同 |
| 有无归一化 | 归一化对深度改善效果至关重要 |
| 有限宽度收敛速率 | 高斯先验下 $O(1/\sqrt{k})$ 收敛，实验验证一致 |

### 关键发现
- **首次理论证明** G&C（在常规先验下）可证明劣于 GD 的经典情况存在
- 宽度和深度对 G&C 泛化的影响截然相反——这解释了文献中矛盾的实验结果
- GD 的隐式偏差确实在宽网络中不可替代，但在深网络中，架构本身的几何效应可能足够

## 亮点与洞察
- **宽度-深度的对称破缺**：直觉上认为过参数化总是好的，但本文揭示宽度过参数化和深度过参数化对 G&C 的泛化有完全相反的效果——宽度增加让参数空间更"同质"（好解和坏解体积比趋于恒定），深度增加让"低秩"解的体积指数级增长
- **NNGP 收敛的新应用**：将无限宽度网络的高斯过程收敛结果从预测函数分析转用于泛化理论中训练/测试损失的独立性证明
- **对实践的启示**：在 G&C 或贝叶斯方法（本质相似）中，深度比宽度更有助于泛化。这为"深而窄"vs"宽而浅"的架构选择提供了理论指导

## 局限与展望
- **仅限矩阵分解**：虽然是经典测试平台，但推广到全连接/卷积网络需要额外工作
- **Theorem 1 要求反对称激活**：ReLU 不满足此条件，而 ReLU 是实践中最常用的激活函数
- **Theorem 2 仅限线性激活**：非线性激活的深度效应是开放问题
- **G&C 的实际可行性不高**：在高维参数空间中 G&C 几乎不可能实际执行（采样到拟合训练数据的概率极小），因此结论更多是理论层面的
- **未考虑正则化**：实际训练中常用显式正则化（如 weight decay），可能改变 G&C 的行为

## 相关工作与启发
- **vs Chiang et al. (2023)**：他们实验发现 G&C ≈ GD 且宽度有利，但实验设计有混淆因素；本文理论证明 G&C 在宽网络中退化
- **vs Peleg et al. (2024)**：他们实验发现 G&C < GD 且深度不利（后者可能也有混淆因素）；本文理论证明深度实际上改善 G&C
- **vs 隐式偏差理论（Soudry, Gunasekar 等）**：他们证明 GD 有特殊偏好，本文从另一角度证实这种偏好在宽网络中确实不可或缺

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次理论证明 G&C 可证明劣于 GD，且揭示宽度/深度的对称破缺
- 实验充分度: ⭐⭐⭐ 实验主要验证理论预测，规模有限
- 写作质量: ⭐⭐⭐⭐⭐ 定理陈述清晰，proof sketch 很好地传达了核心思路
- 价值: ⭐⭐⭐⭐ 对泛化理论社区有重要意义，回答了一个基本的开放问题

## 补充说明
- 本文的理论分析框架和技术工具对相邻领域的研究也有启示价值
- 核心贡献在于理论层面的深入理解，为后续实践优化提供了基础
- 与同期发表的其他 NeurIPS 2025 论文在技术和方法论上有互补性
- 论文的写作对问题动机和技术路径的阐述值得学习
- 建议结合 paper 中的附录部分获取更完整的实验细节和证明

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Understanding the Generalization of Stochastic Gradient Adam in Learning Neural Networks](understanding_the_generalization_of_stochastic_gradient_adam_in_learning_neural_.md)
- [\[ICLR 2026\] Directional Convergence, Benign Overfitting of Gradient Descent in leaky ReLU two-layer Neural Networks](../../ICLR2026/optimization/directional_convergence_benign_overfitting_of_gradient_descent_in_leaky_relu_two.md)
- [\[NeurIPS 2025\] Learning Provably Improves the Convergence of Gradient Descent](learning_provably_improves_the_convergence_of_gradient_descent.md)
- [\[ICML 2025\] How Transformers Learn Regular Language Recognition: A Theoretical Study on Training Dynamics and Implicit Bias](../../ICML2025/optimization/how_transformers_learn_regular_language_recognition_a_theoretical_study_on_train.md)
- [\[NeurIPS 2025\] Emergence and Scaling Laws in SGD Learning of Shallow Neural Networks](emergence_and_scaling_laws_in_sgd_learning_of_shallow_neural_networks.md)

</div>

<!-- RELATED:END -->
