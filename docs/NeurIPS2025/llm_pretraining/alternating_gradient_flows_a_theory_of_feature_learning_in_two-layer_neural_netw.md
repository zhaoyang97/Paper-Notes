---
title: >-
  [论文解读] Alternating Gradient Flows: A Theory of Feature Learning in Two-layer Neural Networks
description: >-
  [NeurIPS 2025][预训练][特征学习] 提出交替梯度流（AGF）理论框架解释神经网络的逐步"鞍到鞍"特征学习动力学——将训练建模为休眠神经元的效用最大化和活跃神经元的代价最小化的交替过程，统一了对角线性网络、注意力模型和模块加法的特征选择分析，预测与实际梯度流高度一致。 领域现状 领域现状：神经网络训练中经验性地…
tags:
  - "NeurIPS 2025"
  - "预训练"
  - "特征学习"
  - "鞍点动力学"
  - "交替梯度流"
  - "休眠神经元"
  - "两层网络"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_pretraining/alternating_gradient_flows_a_theory_of_feature_learning_in_two-layer_neural_netw/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_pretraining/alternating_gradient_flows_a_theory_of_feature_learning_in_two-layer_neural_netw/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Alternating Gradient Flows: A Theory of Feature Learning in Two-layer Neural Networks

**会议**: NeurIPS 2025  
**arXiv**: [2506.06489](https://arxiv.org/abs/2506.06489)  
**代码**: [https://github.com/danielkunin/alternating-gradient-flows](https://github.com/danielkunin/alternating-gradient-flows)  
**领域**: 深度学习理论  
**关键词**: 特征学习, 鞍点动力学, 交替梯度流, 休眠神经元, 两层网络  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_pretraining/alternating_gradient_flows_a_theory_of_feature_learning_in_two-layer_neural_netw/](https://papernotes.org/NeurIPS2025/llm_pretraining/alternating_gradient_flows_a_theory_of_feature_learning_in_two-layer_neural_netw/)  

## 一句话总结
提出交替梯度流（AGF）理论框架解释神经网络的逐步"鞍到鞍"特征学习动力学——将训练建模为休眠神经元的效用最大化和活跃神经元的代价最小化的交替过程，统一了对角线性网络、注意力模型和模块加法的特征选择分析，预测与实际梯度流高度一致。

## 研究背景与动机

### 领域现状

**领域现状**：神经网络训练中经验性地观察到"鞍到鞍"动力学——损失先在鞍点附近停滞，然后突然下降，反复交替。这暗示网络逐步学习不同特征。

**现有痛点**：(a) NTK 理论忽略特征学习——线性化近似不解释鞍点逃逸；(b) 均场理论过于复杂难以提取直觉；(c) 特征学习的数学框架需要统一不同架构（线性网络、Transformer、MLP）。

**核心矛盾**：特征学习的逐步性（一次学一个特征）与梯度下降的连续性（所有参数同时更新）之间似乎矛盾——为什么连续优化产生离散的学习步骤？

**本文目标** 提供统一的数学框架解释不同架构中的逐步特征学习。

**切入角度**：将神经元分为"休眠"（权重接近零）和"活跃"（权重大）两类，训练过程是两类神经元的交替优化——休眠神经元寻找最有价值的新特征（效用最大化），活跃神经元调整权重以最小化残差（代价最小化）。

**核心 idea**：休眠神经元效用最大化（定向动力学，找特征方向）+ 活跃神经元代价最小化（径向动力学，调权重大小）= 逐步的鞍到鞍特征学习。

## 方法详解

### 整体框架
效用函数 $\mathcal{U}_i(\theta; r) = E_x[\langle f_i(x;\theta), r(x) \rangle]$——神经元 $i$ 的几何对残差 $r(x)$ 的贡献。**定向动力学**: $\frac{d\theta_i}{dt} = \eta\|\theta_i\|^{\kappa-2} P^\perp_{\theta_i} \nabla \mathcal{U}_i$——在超球面上寻找最高效用方向。**径向动力学**: $\frac{d\|\theta_i\|}{dt} = \eta\kappa\|\theta_i\|^{\kappa-1} \mathcal{U}_i$——效用正则大、负则缩。**跳跃时间**: $\tau_i = \inf\{t > 0 | \mathcal{S}_i(t) > c_i/\eta\}$ 累积效用超过阈值时休眠神经元激活

### 关键设计

1. **交替优化框架**:

    - 功能：解释逐步特征学习
    - 核心思路：在鞍点处，活跃神经元已收敛，休眠神经元缓慢积累效用。当某个休眠神经元的累积效用超过阈值时，它突然"醒来"学习新特征→新的鞍点→重复
    - 设计动机：解释了为什么连续梯度下降产生离散的学习步骤——阈值机制创造了休眠→激活的相变

2. **效用函数的统一性**:

    - 功能：用同一框架覆盖不同架构
    - 核心思路：对角线性网络、二次网络、注意力层都可以定义效用函数——新神经元对当前残差的贡献。不同架构的效用函数形式不同但框架相同
    - 设计动机：统一处理：线性网络→贪心低秩学习，模块加法→傅里叶频率按幅度排序学习

3. **收敛证明（Theorem 3.1）**:

    - 功能：证明 AGF 在 $\alpha \to 0$ 时精确收敛到梯度流
    - 核心思路：AGF 是梯度流的交替近似，当交替步长趋零时收敛
    - 设计动机：理论保证 AGF 不是启发式而是梯度流的严格极限

### 损失函数 / 训练策略
- 纯理论工作 + 实验验证
- 对角线性网络、模块加法（GSM8K）的实验验证

## 实验关键数据

### 主实验

| 设置 | AGF 预测 | 实际梯度流 | 一致性 |
|------|---------|----------|--------|
| 对角线性网络 | 贪心低秩学习 | 完全匹配 | 优秀 |
| 模块加法（二次网络） | 傅里叶频率降序学习 | 匹配 | 优秀 |
| GSM8K (Llama 3.1%) | 损失阶梯下降 | 匹配 | 良好 |

### 关键发现
- AGF 预测与梯度流在对角线性网络上完全一致（Figure 3）
- 模块加法中网络确实按傅里叶频率幅度降序学习——AGF 精确预测了学习顺序
- 框架统一了之前关于线性网络和注意力层的多个独立分析结果

## 亮点与洞察
- **休眠/活跃交替是统一的学习范式**：不同架构的鞍到鞍动力学都可以用这个框架解释
- **效用最大化解释了特征选择**：新神经元不是随机激活的，而是选择对当前残差贡献最大的方向
- **从理论到实际**：GSM8K 上的 Llama 3.1 损失曲线也符合预测——框架不限于玩具模型

## 局限与展望
- 仅限两层网络——深层网络的分析待扩展
- 在自然数据（CIFAR-10）上，宽度增大后阶梯结构变平滑而非离散
- 复杂设置的许多证明细节在附录中

## 相关工作与启发
- **vs NTK 理论**: NTK 忽略特征学习，AGF 专门分析特征是"如何"被学到的
- **vs 均场理论**: 均场太复杂，AGF 提供了更直观的交替优化视角
- **vs 增量学习**: AGF 的逐步特征学习与增量/课程学习有自然联系

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 交替梯度流是全新的理论框架
- 实验充分度: ⭐⭐⭐⭐ 对角网络+二次网络+注意力+Llama 多架构验证
- 写作质量: ⭐⭐⭐⭐⭐ 理论直觉清晰，图示优秀
- 价值: ⭐⭐⭐⭐⭐ 统一了多个架构的特征学习理论，深度学习理论的重要进展

### 方法补充说明
- **效用函数的直觉解释**：$\mathcal{U}_i(\theta; r) = E_x[\langle f_i(x;\theta), r(x) 
angle]$ 衡量的是"如果激活神经元 $i$（在方向 $\theta$），能减少多少当前残差"——类似贪心特征选择
- **跳跃时间 $\tau_i$ 的物理意义**：休眠神经元需要累积足够的"证据"（效用积分超过阈值 $c_i/\eta$）才能激活——类似神经科学中的动作电位阈值
- **定向 vs 径向动力学的分离**：定向动力学在超球面上搜索最佳方向（$P^\perp_\theta 
abla \mathcal{U}$——在 $\theta$ 的正交补空间中投影），径向动力学决定权重大小（效用正→增长，效用负→衰减）
- **与 Lottery Ticket Hypothesis 的联系**：LTH 说存在好的子网络，AGF 解释了"好"的含义——高效用神经元会被自动选中
- **对 Transformer 训练的启示**：AGF 预测注意力层也逐步学习特征（频率降序），这与 Llama 3.1 在 GSM8K 上的损失阶梯一致——理论照进现实
- **局限性细化**：在自然数据（CIFAR-10）上，宽度增大后阶梯结构变平滑——因为特征空间更连续，离散跳跃被平滑化。这暗示 AGF 是窄网络的精确描述，宽网络的近似
- **与信息论的联系**：效用最大化类似于信息增益——新特征的"有用性"可以用互信息来度量

- **对正则化的影响**：AGF的自动压缩可视为隐式正则化
- **与课程学习的自然联系**：AGF预测网络先学简单特征再学复杂特征——与先易后难原则一致
- **可能的应用场景**：网络架构搜索自动确定最优深度、迁移学习压缩表征更容易迁移、联邦学习较少活跃层减少通信
- **未来方向**：将AGF扩展到残差网络不仅是两层的情况需要处理中间鞍点的级联效应
- **与scaling law的潜在联系**：AGF的逐步特征学习可能是scaling law中突变式能力涌现的微观机制
- **对Transformer训练的启示**：注意力层也逐步学习特征，与Llama3.1在GSM8K上的损失阶梯一致
- **理论局限的明确化**：AGF是窄网络的精确描述，宽网络的近似——因为宽网络的特征空间更连续离散跳跃被平滑化
- **与信息论视角的统一**：效用最大化类似于信息增益新特征的有用性可以用互信息来度量
- **对深度学习课程设计的启示**：理解鞍到鞍动力学有助于设计更好的学习率调度策略

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Neural Collapse under Gradient Flow on Shallow ReLU Networks for Orthogonally Separable Data](neural_collapse_under_gradient_flow_on_shallow_relu_networks_for_orthogonally_se.md)
- [\[NeurIPS 2025\] Generalization Bounds for Rank-sparse Neural Networks](generalization_bounds_for_rank-sparse_neural_networks.md)
- [\[NeurIPS 2025\] Learning to Flow from Generative Pretext Tasks for Neural Architecture Encoding](learning_to_flow_from_generative_pretext_tasks_for_neural_architecture_encoding.md)
- [\[ICML 2025\] On the Role of Label Noise in the Feature Learning Process](../../ICML2025/llm_pretraining/on_the_role_of_label_noise_in_the_feature_learning_process.md)
- [\[ICML 2025\] Inductive Gradient Adjustment for Spectral Bias in Implicit Neural Representations](../../ICML2025/llm_pretraining/inductive_gradient_adjustment_for_spectral_bias_in_implicit_neural_representatio.md)

</div>

<!-- RELATED:END -->
