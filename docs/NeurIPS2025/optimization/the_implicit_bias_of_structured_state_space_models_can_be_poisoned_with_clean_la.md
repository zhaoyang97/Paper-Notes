---
title: >-
  [论文解读] The Implicit Bias of Structured State Space Models Can Be Poisoned With Clean Labels
description: >-
  [NeurIPS 2025][优化/理论][隐式偏置] 本文首次从理论上证明结构化状态空间模型 (SSM) 的隐式偏置可以被干净标签 (clean-label) 训练样本"投毒"——存在特殊的训练样本，尽管它们的标签由教师模型正确标注，但其加入会彻底扭曲 SSM 的隐式偏置，导致泛化彻底失败。 隐式偏置的重要性 神经网络的泛…
tags:
  - "NeurIPS 2025"
  - "优化/理论"
  - "隐式偏置"
  - "状态空间模型"
  - "干净标签投毒"
  - "泛化理论"
  - "SSM"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/optimization/the_implicit_bias_of_structured_state_space_models_can_be_poisoned_with_clean_la/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/optimization/the_implicit_bias_of_structured_state_space_models_can_be_poisoned_with_clean_la/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# The Implicit Bias of Structured State Space Models Can Be Poisoned With Clean Labels

**会议**: NeurIPS 2025  
**arXiv**: [2410.10473](https://arxiv.org/abs/2410.10473)  
**代码**: 无  
**领域**: 优化 / 对抗机器学习  
**关键词**: 隐式偏置, 状态空间模型, 干净标签投毒, 泛化理论, SSM  
**网页版**: [https://papernotes.org/NeurIPS2025/optimization/the_implicit_bias_of_structured_state_space_models_can_be_poisoned_with_clean_la/](https://papernotes.org/NeurIPS2025/optimization/the_implicit_bias_of_structured_state_space_models_can_be_poisoned_with_clean_la/)  

## 一句话总结

本文首次从理论上证明结构化状态空间模型 (SSM) 的隐式偏置可以被干净标签 (clean-label) 训练样本"投毒"——存在特殊的训练样本，尽管它们的标签由教师模型正确标注，但其加入会彻底扭曲 SSM 的隐式偏置，导致泛化彻底失败。

## 研究背景与动机

### 隐式偏置的重要性
神经网络的泛化能力很大程度上依赖于梯度下降的**隐式偏置** (implicit bias)：即在多个可以拟合训练数据的解中，梯度下降倾向于找到一个对未见数据也能泛化的解。理解不同架构的隐式偏置对于评估其鲁棒性至关重要。

### SSM 的兴起
结构化状态空间模型 (Structured State Space Models, SSMs) 近年来作为 Transformer 的高效替代方案获得了广泛关注，代表性模型包括 S4、Mamba 等。SSM 在长序列建模中展现出线性复杂度的优势。先前工作（如 Razin 等人）已经研究了 SSM 在低维教师生成数据场景下的隐式偏置，认为 SSM 的隐式偏置可以引导泛化。

### 本文的关键发现
与先前乐观的结论不同，本文揭示了一个**此前完全未被检测到的现象**：虽然在大多数训练数据选择下隐式偏置确实能引导泛化，但存在特殊的训练样本，仅仅将它们加入训练集就会完全破坏隐式偏置，使泛化失败。这在对抗机器学习中被称为**干净标签投毒 (clean-label poisoning)**。

## 方法详解

### 整体框架

本文采用 **理论分析 + 实验验证** 的双轨方法：

1. **理论设定**：考虑数据由低维线性教师 SSM 生成的场景。学生 SSM 的参数空间远大于教师，存在多个能完美拟合训练数据的解
2. **数学证明**：严格证明在特定训练样本构成下，梯度下降会收敛到不同于教师的解，导致泛化失败
3. **实验验证**：在线性 SSM 和非线性深度网络中验证该现象

### 关键设计

#### 教师-学生框架
- **教师模型**：低维线性 SSM，以特定矩阵 $(A_{\text{teacher}}, B_{\text{teacher}}, C_{\text{teacher}}, D_{\text{teacher}})$ 参数化
- **学生模型**：高维线性 SSM，参数空间更大，可以通过多种方式拟合训练数据
- **数据生成**：训练输入序列 $x^{(1)}, \dots, x^{(N)}$ 输入教师模型，输出作为标签

#### 投毒机制的数学刻画
核心发现是**投毒样本不需要修改标签**——它们的标签完全正确（由教师生成），但它们的输入模式具有特殊的频谱结构：

- 普通训练数据下，梯度下降的隐式偏置倾向于学习教师的低秩结构
- 投毒样本的输入在频域中集中在特定频率上，与教师模型的极点 (poles) 产生共振
- 这种共振效应将梯度下降引导至参数空间中的另一个极小值，该极小值可以拟合训练数据但无法泛化

#### 理论保证
本文给出了以下形式化结果：

**定理（投毒存在性）**：对于给定的教师 SSM，存在一组干净标签训练样本集 $S_{\text{poison}}$，使得：
- 学生 SSM 在 $S_{\text{poison}}$ 上训练后能完美拟合训练数据
- 但学生 SSM 在测试数据上的泛化误差远大于在普通训练集上训练时的误差

**定理（泛化正常情况）**：在大多数随机选择的训练数据下，隐式偏置引导学生学到教师的真实参数，泛化成功。

### 损失函数 / 训练策略

- **损失函数**：标准均方误差 (MSE) 损失
  $$\mathcal{L}(\theta) = \frac{1}{N} \sum_{i=1}^{N} \| y_{\text{student}}^{(i)}(\theta) - y_{\text{teacher}}^{(i)} \|^2$$
- **训练方式**：梯度下降 (GD)，学习率足够小，确保分析的适用性
- **参数化**：SSM 的对角参数化形式，即 $A$ 矩阵为对角矩阵

## 实验关键数据

### 主实验

实验在线性和非线性 SSM 上验证了理论预测。

| 设置 | 训练数据类型 | 训练损失 | 测试损失 | 泛化状态 |
|------|-------------|---------|---------|---------|
| 线性 SSM | 随机数据 | ~0 | ~0 | 成功 |
| 线性 SSM | 投毒数据 | ~0 | >>0 | **失败** |
| 非线性 SSM | 随机数据 | ~0 | ~0 | 成功 |
| 非线性 SSM | 投毒数据 | ~0 | >>0 | **失败** |

| 实验维度 | 教师维度 $d$ | 学生维度 $D$ | 投毒样本比例 | 泛化误差倍增 |
|---------|-------------|-------------|------------|------------|
| 小规模 | 2 | 8 | 1/N | >100× |
| 中规模 | 4 | 16 | 2/N | >50× |
| 大规模 | 8 | 32 | 1/N | >200× |
| 深度网络 | 4 | 16 | 2/N | >30× |

### 消融实验

| 消融因素 | 变量 | 泛化误差变化 | 结论 |
|---------|------|------------|------|
| 投毒样本数量 | 1 → 5 | 单调增加 | 少量投毒即可破坏泛化 |
| 学生维度比 $D/d$ | 2× → 8× | 效果增强 | 过参数化加剧投毒效果 |
| 学习率 | 1e-4 → 1e-2 | 稳定存在 | 学习率选择不影响投毒效果 |
| 训练步数 | 1K → 100K | 持续存在 | 非暂时性现象 |
| 非线性层（MLP） | 无 → 有 | 依然存在 | 非线性不能阻止投毒 |

### 关键发现

1. **极少量投毒即可破坏泛化**：仅需一个精心设计的训练样本即可使泛化完全失败
2. **投毒与过参数化程度正相关**：学生模型参数空间越大，投毒效果越显著
3. **非线性网络同样脆弱**：当 SSM 作为大型非线性网络的一部分时，投毒现象依然存在
4. **频谱分析揭示机制**：投毒样本的输入频谱与教师极点产生共振，在频域上引导梯度下降偏离正确解

## 亮点与洞察

1. **首次揭示 SSM 隐式偏置的脆弱性**：推翻了先前工作中 SSM 隐式偏置总能引导泛化的隐含假设
2. **干净标签即可投毒**：与传统投毒攻击不同，这里攻击者甚至不需要修改标签，仅需选择特定输入
3. **理论与实验的紧密结合**：理论证明的条件在实验中得到精确验证
4. **对 SSM 安全性的警示**：随着 Mamba 等 SSM 的广泛部署，其隐式偏置的脆弱性需要引起重视
5. **跨架构的启示**：该分析方法可能推广到其他序列模型的隐式偏置分析

## 局限与展望

1. **理论结果限于线性 SSM**：虽然实验验证了非线性设定，但严格理论证明仅适用于线性模型
2. **教师-学生设定较理想化**：真实场景中数据分布更复杂，不完全由低维教师生成
3. **防御方案缺失**：本文主要揭示问题，未提出有效的防御策略
4. **实际攻击可行性**：攻击者需要了解教师模型的频谱结构，实际场景中可能较难获取
5. **与 Transformer 对比不足**：未充分比较 SSM 和 Transformer 在投毒攻击下的差异

## 相关工作与启发

- **隐式偏置理论**：Razin 等人研究了 SSM 的隐式偏置引导泛化的正面结果，本文揭示了硬币的另一面
- **干净标签投毒**：Shafahi等人的 "Poison Frogs" 工作在分类任务中展示了干净标签投毒，本文将其推广到序列建模
- **SSM 安全性**：启发未来工作研究 Mamba 等现代 SSM 架构在对抗环境下的鲁棒性
- **后续方向**：开发针对 SSM 隐式偏置投毒的防御方法（如谱过滤、数据清洗）

## 评分

- **新颖性**: ⭐⭐⭐⭐⭐ — 首次揭示 SSM 隐式偏置可被干净标签投毒
- **理论深度**: ⭐⭐⭐⭐⭐ — 严格的数学证明
- **实验充分性**: ⭐⭐⭐⭐ — 线性和非线性模型均有验证
- **实际影响**: ⭐⭐⭐⭐ — 对 SSM 安全部署有重要警示
- **写作质量**: ⭐⭐⭐⭐ — 理论与实验组织清晰

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] The Rich and the Simple: On the Implicit Bias of Adam and SGD](the_rich_and_the_simple_on_the_implicit_bias_of_adam_and_sgd.md)
- [\[NeurIPS 2025\] Implicit Bias of Spectral Descent and Muon on Multiclass Separable Data](implicit_bias_of_spectral_descent_and_muon_on_multiclass_separable_data.md)
- [\[NeurIPS 2025\] DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products](deltaproduct_improving_state-tracking_in_linear_rnns_via_householder_products.md)
- [\[NeurIPS 2025\] Faster Algorithms for Structured John Ellipsoid Computation](faster_algorithm_for_structured_john_ellipsoid_computation.md)
- [\[ICML 2026\] The Implicit Bias of Adam and Muon on Smooth Homogeneous Neural Networks](../../ICML2026/optimization/the_implicit_bias_of_adam_and_muon_on_smooth_homogeneous_neural_networks.md)

</div>

<!-- RELATED:END -->
