---
title: >-
  [论文解读] A Square Peg in a Square Hole: Meta-Expert for Long-Tailed Semi-Supervised Learning
description: >-
  [ICML 2025][预训练][长尾半监督学习] 提出 Meta-Expert 算法，通过动态专家分配（DEA）模块根据样本的类别归属（头/中/尾）自动选择最擅长的专家生成伪标签，并利用多深度特征融合（MFF）模块缓解模型对头类的偏向，实现"方枘方凿"——让每个专家处理它最擅长的样本区间。 领域现状 长尾半监督学习（LTS…
tags:
  - "ICML 2025"
  - "预训练"
  - "长尾半监督学习"
  - "多专家集成"
  - "动态专家分配"
  - "多深度特征融合"
  - "伪标签"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICML2025/llm_pretraining/a_square_peg_in_a_square_hole_meta-expert_for_long-tailed_semi-supervised_learni/)  
📖 在 [papernotes.org](https://papernotes.org/ICML2025/llm_pretraining/a_square_peg_in_a_square_hole_meta-expert_for_long-tailed_semi-supervised_learni/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Square Peg in a Square Hole: Meta-Expert for Long-Tailed Semi-Supervised Learning

**会议**: ICML 2025  
**arXiv**: [2505.16341](https://arxiv.org/abs/2505.16341)  
**代码**: [有](https://github.com/yaxinhou/Meta-Expert)  
**领域**: 半监督学习  
**关键词**: 长尾半监督学习, 多专家集成, 动态专家分配, 多深度特征融合, 伪标签  
**网页版**: [https://papernotes.org/ICML2025/llm_pretraining/a_square_peg_in_a_square_hole_meta-expert_for_long-tailed_semi-supervised_learni/](https://papernotes.org/ICML2025/llm_pretraining/a_square_peg_in_a_square_hole_meta-expert_for_long-tailed_semi-supervised_learni/)  

## 一句话总结

提出 Meta-Expert 算法，通过动态专家分配（DEA）模块根据样本的类别归属（头/中/尾）自动选择最擅长的专家生成伪标签，并利用多深度特征融合（MFF）模块缓解模型对头类的偏向，实现"方枘方凿"——让每个专家处理它最擅长的样本区间。

## 研究背景与动机

### 领域现状

长尾半监督学习（LTSSL）是近年来备受关注的研究方向。在真实场景中（如医学诊断），标注数据往往呈长尾分布（常见疾病样本多、罕见疾病样本少），且未标注数据的分布可能与标注数据不一致（可能是长尾、均匀或逆长尾分布），这被称为"分布失配"问题。

### 痛点分析

现有方法如 ACR 仅使用单个分类器生成伪标签，性能有限。CPE 虽然引入了三个专家（长尾、均匀、逆长尾）来处理不同分布的未标注数据，但存在两个关键缺陷：

**训练阶段**：同时使用三个专家生成伪标签，会引入更多错误伪标签

**测试阶段**：仅使用均匀专家进行预测，忽略了不同专家的特长

### 核心观察

作者发现不同专家擅长处理不同类别区间的样本：
- **长尾专家**：擅长头类样本（CIFAR-10-LT 上头类准确率 94.67%），但尾类表现差（38.73%）
- **均匀专家**：擅长中间类样本（77.30%），各区间较均衡
- **逆长尾专家**：擅长尾类样本（68.47%），但头类极差（3.57%）

### 核心 idea

"方枘方凿"——为每个样本动态分配最适合的专家，让长尾专家处理头类、均匀专家处理中间类、逆长尾专家处理尾类，充分利用各专家的特长。同时发现浅层特征虽然判别力弱但偏向性小，深层特征判别力强但严重偏向头类，通过融合不同深度特征来缓解偏向问题。

## 方法详解

### 整体框架

Meta-Expert 基于 FixMatch 框架，包含以下核心组件：
1. 一个共享编码器 $g$
2. 三个专家分类器 $E_1$（长尾）、$E_2$（均匀）、$E_3$（逆长尾），通过不同的 logit 调整强度 $\tau_k$ 训练
3. 动态专家分配（DEA）模块：估计样本类别归属，分配最佳专家
4. 多深度特征融合（MFF）模块：融合不同深度的特征，缓解头类偏向
5. 聚合器（Aggregator）：根据 DEA 输出加权整合三个专家的 logits

训练分为两阶段：先用基础损失 $L_{base}$ 热身 18 个 epoch，然后联合优化整体损失。

### 关键设计

#### 1. 动态专家分配（DEA）模块

**功能**：估计每个样本属于头类、中间类还是尾类的概率，据此分配最合适的专家。

**核心思路**：DEA 采用 MLP 架构，输入为编码器特征 $v$ 和三个专家的 logits $z_1, z_2, z_3$，输出软类别归属：

$$w = DEA([v, z_1, z_2, z_3])$$

其中 $w = [w_1, w_2, w_3]$ 表示分配各专家的概率。DEA 损失为：

$$L_{dea} = \frac{1}{B_l}\sum_{i=1}^{B_l}\ell(w_i^l, s_i) + \frac{1}{B_u}\sum_{j=1}^{B_u}\ell(w_j^u, \hat{s}_j)\mathbb{I}$$

其中 $s_i$ 是标注样本的真实类别归属，$\hat{s}_j$ 是未标注样本的伪类别归属。

**设计动机**：实验表明用真实类别归属（Upper-E）选择专家可大幅提升伪标签质量和预测准确率，因此需要一个模块来准确估计这个归属关系。

#### 2. 聚合器（Aggregator）

**功能**：基于 DEA 估计的权重，加权整合三个专家的预测结果。

**核心思路**：

$$y_m = \sigma\left(\sum_{k=1}^{Q} w_k z_k\right)$$

其中 $\sigma(\cdot)$ 是 softmax 函数。这保证了头类样本由长尾专家主导、中间类由均匀专家主导、尾类由逆长尾专家主导。

**设计动机**：软加权方式（而非硬选择）可以让不同专家相互促进学习。实验表明在某些情况下软加权甚至优于使用真实类别归属的硬选择方案。

#### 3. 多深度特征融合（MFF）模块

**功能**：融合网络不同深度的特征，学习既均衡又有判别力的表示。

**核心思路**：对浅层特征 $v_1$、中层特征 $v_2$、深层特征 $v_3$，先通过 MLP 对齐维度，然后逐层相加融合：

$$MFF(v_1, v_2, v_3) \longmapsto v$$

**设计动机**：通过 K-means 聚类实验发现：
- 浅层特征：整体准确率 30.30%，头尾差距仅 1.67pp，偏向小但判别力弱
- 深层特征：整体准确率 71.00%，头尾差距达 35.67pp，判别力强但严重偏向头类

融合多深度特征可以在偏向性和判别力之间取得良好平衡。

### 损失函数 / 训练策略

**总损失**由三部分组成：

$$L_{overall} = L_{base} + L_{dea} + L_{meta}$$

- $L_{base}$：基础 SSL 损失，包含有标注数据的监督分类损失和无标注数据的一致性正则化损失（三个专家各自计算）
- $L_{dea}$：DEA 模块的类别归属估计损失
- $L_{meta}$：基于聚合器输出的整体分类损失

**训练策略**：
1. 前 18 个 epoch 仅用 $L_{base}$ 热身
2. 之后联合优化 $L_{overall}$
3. 使用 WRN-28-2 架构，SGD 优化器（lr=3e-2, momentum=0.9, weight_decay=5e-4）
4. 置信度阈值 $t = 0.95$

### 理论分析

作者给出了泛化误差界：

$$R(\hat{f}) - R(f^*) \leq 2U\epsilon + 4\sqrt{2}\rho\sum_{y=1}^{C}\mathcal{R}_O(\mathcal{H}_y) + 2U\sqrt{\frac{\log\frac{2}{\delta}}{2O}}$$

关键在于整体伪标签错误率 $\epsilon$ 的比较：
- CPE：$\epsilon_{CPE} = \frac{1}{Q^2}\sum_{i}\sum_{j}\epsilon_{i,j}$（所有专家交叉计算误差）
- Meta-Expert：$\epsilon_{Ours} = \frac{1}{Q}\sum_{i}\sum_{j}\mathbb{I}_{i=j}\epsilon_{i,j}$（每个专家只对其擅长的区间计算误差）

理论上证明了选择性地利用专家特长会产生更小的泛化误差界。

## 实验关键数据

### 主实验

| 数据集 | 设置 | Meta-Expert | 之前 SOTA (CPE) | 提升 |
|--------|------|-------------|-----------------|------|
| CIFAR-10-LT | $\gamma_l=\gamma_u=200$, $N_1=500$ | **74.39** | 67.45 | +6.94pp |
| CIFAR-10-LT | $\gamma_l=200, \gamma_u=1$ | **83.90** | 83.46 | +0.44pp |
| CIFAR-10-LT | $\gamma_l=200, \gamma_u=1/200$ | **85.75** | 84.07 (ACR: 81.23) | +1.68pp |
| CIFAR-10-LT | $\gamma_l=150, \gamma_u=1/150$ | **86.78** | 85.52 | +1.26pp |
| STL-10-LT | $\gamma_l=20, N_1=150$ | **71.19** | 68.01 | +3.18pp |
| STL-10-LT | $\gamma_l=15, N_1=450$ | **79.98** | 78.71 | +1.27pp |
| SVHN-LT | $\gamma_l=150, \gamma_u=1$ | **94.66** | 94.14 | +0.52pp |

### 消融实验

| 配置 | CIFAR-10 ($\gamma_u=200$) | CIFAR-10 ($\gamma_u=1$) | CIFAR-10 ($\gamma_u=1/200$) | 说明 |
|------|--------------------------|------------------------|---------------------------|------|
| CPE baseline | 78.57 | 83.47 | 84.40 | 基线 |
| + DEA | 79.22 (+0.65) | 83.61 (+0.14) | 84.58 (+0.18) | 专家分配贡献 |
| + MFF | 79.83 (+1.26) | 83.89 (+0.42) | 83.10 (-1.30) | 特征融合贡献 |
| + DEA + MFF | **81.67** (+3.10) | **83.96** (+0.49) | **85.75** (+1.35) | 协同效果 |

**特征组合策略消融**：

| 策略 | $\gamma_u=200$ | $\gamma_u=1$ | $\gamma_u=1/200$ |
|------|---------------|-------------|-----------------|
| 拼接 (concat) | 80.32 | 83.38 | 84.65 |
| 相加 (add) | **81.67** | **83.96** | **85.75** |

### 关键发现

1. **DEA 模块有效估计类别归属**：可视化结果显示，DEA 准确地将头类样本分配给长尾专家（$w_1$ 最大）、中间类分配给均匀专家（$w_2$ 最大）、尾类分配给逆长尾专家（$w_3$ 最大）
2. **伪标签质量显著提升**：在一致分布下，整体伪标签错误率从 CPE 的 30.07% 降至 21.17%；未标注数据利用率从 84.86% 升至 95.31%
3. **软加权优于硬选择**：在部分设置下 Meta-Expert 甚至超过使用真实类别归属的 Upper-E（如一致分布下 F1 score 更高）
4. **计算开销可控**：参数量增加 13.3%（1.5M→1.7M），epoch 时间增加 6.4%，但准确率提升 3.5pp
5. **MFF 在逆分布下的特殊表现**：单独使用 MFF 在 $\gamma_u=1/200$ 时反而降低性能，但与 DEA 结合后效果释放，说明 DEA 减少错误伪标签是 MFF 发挥作用的前提

## 亮点与洞察

1. **"方枘方凿"的直觉非常精妙**：不同专家擅长不同区间这一观察简单但有效，Upper-E 实验有力地验证了这一假设
2. **多深度特征偏向性的发现新颖**：首次系统性地揭示了浅层特征偏向小但判别力弱、深层特征偏向大但判别力强的规律，这一发现对其他长尾学习任务也有启发
3. **理论分析扎实**：给出了泛化误差界的理论证明，并通过实验验证了 Meta-Expert 的伪标签错误率确实更低
4. **软加权整合策略**：相比简单的硬选择（Upper-E），软加权让专家之间相互促进，在某些设置下甚至超过使用真实标签的上界方案

## 局限与展望

1. **数据集规模较小**：仅在 CIFAR-10、STL-10、SVHN 上验证，缺少 CIFAR-100-LT 或 ImageNet-LT 等更大规模数据集的验证
2. **类别数有限**：三个数据集都是 10 类，在类别数更多的场景下，头/中/尾三区间划分是否足够？可能需要更细粒度的区间划分
3. **三专家固定设计**：专家数量固定为 3（长尾/均匀/逆长尾），是否可以自适应地确定专家数量？
4. **DEA 模块依赖预定义的类别归属**：头/中/尾的划分依赖于预设（如前 2 类为头，最后 6 类为尾），不够灵活
5. **SVHN 上提升有限**：在 SVHN-LT 上与 BaCon、SimPro 差距不大，甚至在逆分布下被 SimPro 超越（94.24 vs 94.76）
6. **MFF 的加法融合策略较简单**：可以探索注意力机制等更复杂的融合方式

## 相关工作与启发

- **CPE (AAAI 2024)**：本文的直接前驱，训练三个专家处理不同分布，但未充分利用各专家特长。Meta-Expert 在此基础上提出动态分配策略
- **ACR (CVPR 2023)**：提出自适应 logit 调整处理分布失配，但只用单分类器
- **FixMatch (NeurIPS 2020)**：SSL 基线方法，Meta-Expert 的基础框架
- **BaCon (AAAI 2024)**：通过平衡特征对比学习提升不平衡半监督性能
- **SimPro (ICML 2024)**：概率框架处理长尾半监督学习
- **思路启发**：将"不同专家擅长不同分布"的思想推广到其他任务（如多域泛化、联邦学习）可能会有价值

## 评分

- 新颖性: ⭐⭐⭐⭐ 核心观察（不同专家擅长不同区间）直觉清晰，多深度特征偏向性发现具有新颖性，但整体方法是在 CPE 基础上的自然改进
- 实验充分度: ⭐⭐⭐⭐ 消融实验全面，伪标签质量分析详细，有理论分析；但数据集规模和类别数偏小
- 写作质量: ⭐⭐⭐⭐⭐ 论文以"方枘方凿"为核心比喻贯穿全文，动机→观察→设计的逻辑链清晰，图表丰富直观
- 价值: ⭐⭐⭐⭐ 在 LTSSL 领域推进了 SOTA，DEA 和 MFF 的设计思想对其他长尾学习任务有参考意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2025\] Density Ratio Estimation-based Bayesian Optimization with Semi-Supervised Learning](density_ratio_estimation-based_bayesian_optimization_with_semi-supervised_learni.md)
- [\[CVPR 2025\] A Unified Framework for Heterogeneous Semi-supervised Learning](../../CVPR2025/llm_pretraining/a_unified_framework_for_heterogeneous_semi-supervised_learning.md)
- [\[NeurIPS 2025\] Mouse-Guided Gaze: Semi-Supervised Learning of Intention-Aware Representations for Reading Detection](../../NeurIPS2025/llm_pretraining/mouse-guided_gaze_semi-supervised_learning_of_intention-aware_representations_fo.md)
- [\[ICML 2025\] Algebra Unveils Deep Learning -- An Invitation to Neuroalgebraic Geometry](algebra_unveils_deep_learning_--_an_invitation_to_neuroalgebraic_geometry.md)
- [\[ICML 2025\] On the Role of Label Noise in the Feature Learning Process](on_the_role_of_label_noise_in_the_feature_learning_process.md)

</div>

<!-- RELATED:END -->
