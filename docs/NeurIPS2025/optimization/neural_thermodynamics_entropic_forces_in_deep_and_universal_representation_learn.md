---
title: >-
  [论文解读] Neural Thermodynamics: Entropic Forces in Deep and Universal Representation Learning
description: >-
  [NeurIPS 2025][优化/理论][熵力] 建立一套"神经热力学"理论，证明 SGD 训练中由随机性和离散时间更新产生的涌现**熵力**会系统性地打破神经网络参数的连续对称性并保留离散对称性，导致类似热力学能量均分的**梯度平衡**现象，从而 (a) 首次理论证明 Platonic 表征假说（不同模型学到相似表征），(b) 调和深度学习优化中"趋向尖锐"与"趋向平坦"的矛盾观察。
tags:
  - "NeurIPS 2025"
  - "优化/理论"
  - "熵力"
  - "SGD动力学"
  - "参数对称性"
  - "Platonic表征假说"
  - "梯度平衡"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/optimization/neural_thermodynamics_entropic_forces_in_deep_and_universal_representation_learn/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/optimization/neural_thermodynamics_entropic_forces_in_deep_and_universal_representation_learn/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Neural Thermodynamics: Entropic Forces in Deep and Universal Representation Learning

**会议**: NeurIPS 2025  
**arXiv**: [2505.12387](https://arxiv.org/abs/2505.12387)  
**代码**: 无  
**领域**: 优化理论 / 表征学习  
**关键词**: 熵力, SGD动力学, 参数对称性, Platonic表征假说, 梯度平衡  
**网页版**: [https://papernotes.org/NeurIPS2025/optimization/neural_thermodynamics_entropic_forces_in_deep_and_universal_representation_learn/](https://papernotes.org/NeurIPS2025/optimization/neural_thermodynamics_entropic_forces_in_deep_and_universal_representation_learn/)  

## 一句话总结

建立一套"神经热力学"理论，证明 SGD 训练中由随机性和离散时间更新产生的涌现**熵力**会系统性地打破神经网络参数的连续对称性并保留离散对称性，导致类似热力学能量均分的**梯度平衡**现象，从而 (a) 首次理论证明 Platonic 表征假说（不同模型学到相似表征），(b) 调和深度学习优化中"趋向尖锐"与"趋向平坦"的矛盾观察。

## 研究背景与动机

**领域现状**：深度学习和大语言模型中不断涌现各种令人惊讶的现象——不同架构、不同数据训练的模型最终学到近似相同的内部表征（Platonic 表征假说，Huh et al. 2024 提出但仅有经验观察），SGD 既表现出趋向平坦最小值的行为（隐式正则化、损失地形偏好）又在某些实验中趋向尖锐区域。这些现象缺乏统一的理论解释。

**现有痛点**：(1) Platonic 表征假说作为经验观察受到广泛关注，但无人给出严格的数学证明或机制解释；(2) 关于 SGD 寻找平坦还是尖锐最小值的争论持续多年——SAM 等方法显式优化平坦性，但实验中 SGD 有时确实收敛到尖锐区域，两方各有证据但无统一框架；(3) 信息论和统计力学视角的分析大多做了过强假设（如将 SGD 近似为连续时间朗之万动力学），忽略了离散时间步长效应——而本文证明恰恰是离散性产生了关键的熵力。

**核心矛盾**：神经网络参数空间中存在大量由对称性导致的等价参数配置——例如将一层权重乘以 $\alpha$、下一层除以 $\alpha$ 不改变网络功能（rescaling 对称性）。SGD 在训练过程中如何在这些等价配置中选择特定的一个，以及为什么这种选择方式是跨模型一致的，目前缺乏理论理解。

**本文目标** (1) 建立描述 SGD 在离散时间、有限学习率下训练动力学的严格熵力理论；(2) 通过对称性破缺机制解释为什么不同模型都收敛到相似的表征；(3) 统一解释 SGD 在参数空间不同方向上的 sharp/flat 行为。

**切入角度**：作者从统计物理出发，将 SGD 的随机梯度噪声类比为热涨落，将参数空间中的对称性视为自由度。核心洞察：在离散时间步下（而非连续时间近似），SGD 产生的"力"不仅包含梯度力（$-\nabla L$），还包含一个来自参数空间几何结构的**涌现熵力**。这个力的本质来源于参数空间中不同区域的"体积"差异——类似统计力学中的自由能 $F = E - TS$。

**核心 idea**：SGD 的离散随机性产生熵力，熵力通过选择性地打破连续对称性而保留离散对称性，使不同模型被推向参数空间的同一"典型"区域，导致表征收敛。

## 方法详解

### 整体框架
本文是理论驱动的工作，不提出新算法。整体逻辑链为：(1) 定义"熵损失景观"——在标准损失之上叠加由参数空间体积因子决定的熵项；(2) 推导 SGD 在此景观上的有效动力学方程，证明熵力的数学形式；(3) 分析熵力对两类参数对称性（连续 vs 离散）的不同效应；(4) 从对称性破缺推导出梯度平衡定理；(5) 应用梯度平衡到两个核心问题——表征对齐和 sharp/flat 选择。

### 关键设计

1. **熵损失景观（Entropic Loss Landscape）**:

    - 功能：将 SGD 的隐式正则化效果显式编码为损失景观的修正
    - 核心思路：对于具有参数对称性的网络，多组不同的参数 $\theta$ 可以实现相同的输入-输出映射 $f_\theta$。传统损失 $\mathcal{L}(\theta)$ 只关注映射质量，而"熵损失"额外考虑了映射到各参数区域的"体积"：$\mathcal{L}_{\text{entropic}}(\theta) = \mathcal{L}(\theta) - T \cdot S(\theta)$，其中 $T$ 与学习率和噪声强度相关，$S(\theta)$ 是参数空间的微观态数（熵项）。体积大的区域对 SGD 有更强的吸引力——因为随机游走更容易"找到"体积大的区域
    - 设计动机：连续时间近似（朗之万动力学）下 SGD 的噪声效应可以被精确抵消（detailed balance），但在**离散时间步**下这种抵消不成立——离散性使得熵项不可忽略，成为驱动涌现现象的关键

2. **对称性破缺机制——连续 vs 离散**:

    - 功能：解释为什么不同模型学到相似表征，以及哪些参数自由度被约束
    - 核心思路：神经网络参数空间存在两类对称性。**连续对称性**如层间 weight rescaling（$W_1 \to \alpha W_1, W_2 \to W_2/\alpha$，任意 $\alpha > 0$ 都不改变网络功能），构成一个连续的等价类。**离散对称性**如神经元排列置换（交换两个隐藏神经元的所有连接权重不改变网络功能），只有有限个等价配置。作者证明：熵力**打破连续对称性**——在 rescaling 等价类中选择特定的 $\alpha$ 值（体积最大/熵最高的那个），但**保留离散对称性**——不会自发选择某个特定的神经元排列。打破连续对称性意味着在函数等价类中选择了一个"典型"的参数配置——如果不同模型的训练都被同样的熵力推向同一种典型配置，表征的收敛就是自然结果
    - 设计动机：这个"选择性破缺"机制是理论的核心——它解释了为什么表征对齐发生在特定的规范化维度上，而不是在所有维度上

3. **梯度平衡定理（Gradient Balance / Equipartition）**:

    - 功能：提供可观测、可验证的预测，将抽象理论落地为可测量的量
    - 核心思路：类比热力学中的能量均分定理（每个二次型自由度平均分配 $kT/2$ 能量），作者推导出 SGD 训练的平稳态中，如果两层 $W_1, W_2$ 之间存在 rescaling 对称性 $W_1 \to \alpha W_1, W_2 \to W_2/\alpha$，则训练终态时这两层的梯度范数满足特定平衡关系：$\|\nabla_{W_1}\mathcal{L}\|^2 \propto \|\nabla_{W_2}\mathcal{L}\|^2$。更一般地，对于任意连续对称性，沿对称性方向的梯度在平衡态时为零——这就是"梯度均分"
    - 设计动机：理论的可证伪性——如果梯度平衡在实验中不成立，整个熵力框架就需要修正。作者在多种架构上验证了这个预测

### 损失函数 / 训练策略
本文不提出新的训练方法。核心贡献是证明：标准 SGD 训练隐式地优化了 $\mathcal{L}_{\text{entropic}} = \mathcal{L}_{\text{standard}} - T \cdot S(\theta)$，其中 $T$ 由学习率 $\eta$ 和梯度噪声协方差 $\Sigma$ 共同决定。当 $\eta \to 0$ 时 $T \to 0$，熵力消失，理论退化为标准梯度下降。

## 实验关键数据

### 主实验

| 验证内容 | 模型/设置 | 理论预测 | 实验观察 | 一致性 |
|----------|----------|---------|---------|--------|
| 梯度平衡 | MLP, CNN, ResNet, Transformer | 相邻层梯度范数 ratio → 1.0 | ratio ≈ 1.0 | ✓ |
| 连续对称性破缺 | 2层线性网络 rescaling | weight norm 收敛到理论值 | 与理论吻合 | ✓ |
| 离散对称性保留 | 神经元排列对称性 | 排列不被自发破坏 | 未自发选择排列 | ✓ |
| 表征对齐 | 不同初始化同架构 | CKA 相似度趋近 1 | CKA > 0.9 | ✓ |

### 消融实验

| 学习率 $\eta$ | 梯度平衡程度 | 表征对齐度 (CKA) | 说明 |
|--------------|------------|-----------------|------|
| 大 ($\eta = 0.1$) | 强 | 高 | 熵力强，对称性破缺彻底 |
| 中 ($\eta = 0.01$) | 中 | 中 | 中等熵力效应 |
| 小 ($\eta = 0.001$) | 弱 | 低 | 熵力弱，接近连续时间极限 |
| 连续时间极限 ($\eta \to 0$) | 不存在 | 随机 | 熵力消失，理论退化 |

### 关键发现
- **梯度平衡是普遍现象**：在 MLP、CNN、ResNet、Transformer 等不同架构上都观测到了相邻层梯度范数趋于平衡，支持"神经热力学"的类比。这不是特定架构的巧合，而是 SGD+对称性的普遍后果
- **学习率是控制旋钮**：学习率越大，有效温度 $T$ 越高，熵力越强，表征对齐越明显。这解释了一个经验观察——大学习率训练的模型倾向于学到更"通用"的表征。同时也暗示：学习率调度本质上是在控制"参数空间的探索温度"
- **Sharp vs Flat 的统一解释**：在连续对称性方向（如 rescaling 方向），SGD 被熵力推向高体积区域（即"平坦"方向）；在功能不等价方向（即改变网络输出的方向），SGD 被梯度力推向低损失区域（可能是"尖锐"处）。两者并不矛盾——它们发生在参数空间的不同子空间中
- **Platonic 表征假说获得理论支持**：如果所有用 SGD 训练的模型都被相同的熵力推向参数空间中"体积最大"的等价类代表，那么不同模型学到相似表征就是对称性破缺的必然结果

## 亮点与洞察
- **理论优雅性极强**：用统计力学的语言统一了多个看似无关的深度学习涌现现象（表征对齐、sharp/flat、批量归一化的效果等）。一个框架解释多个现象的理论具有极高的学术价值和可扩展性
- **Platonic 表征假说的首个理论证明**：将"不同模型学到相似表征"这个经验观察从猜想升级为数学定理——其逻辑核心是：SGD + 参数对称性 → 熵力 → 选择性对称性破缺 → 所有模型收敛到同一个典型配置
- **离散性是关键的理论洞察**：大量先前工作用连续时间近似分析 SGD，本文证明这恰恰丢掉了最重要的项——熵力。这提醒理论研究者：离散时间 SGD 不等于朗之万动力学，差别在于涌现现象级别
- **对称性分析框架可迁移**：识别参数空间对称性 → 分析熵力对不同对称性的影响 → 预测训练行为。这个分析范式可以应用到新架构的设计（如有意引入或打破对称性来控制表征学习方向）

## 局限与展望
- **理论推导依赖二阶展开近似**：在参数更新的泰勒展开中取到二阶，对极深网络或学习率非常大的情况可能不够精确
- **实验验证规模偏小**：梯度平衡等预测主要在相对小的模型上验证（MLP、小 ResNet），在 LLM 级别的模型上缺少充分验证——而 Platonic 表征假说恰恰是在大模型上观测到的
- **仅分析 SGD 及简单变体**：Adam、AdaGrad 等自适应优化器通过预条件化改变了参数空间的几何，熵力的形式和效果可能完全不同，但本文未涉及
- **排列对称性的实用意义不清**：理论预测离散对称性被保留（不同模型的神经元排列不同），但实践中不同模型的表征对齐需要先解决排列对应——如何将这个理论洞察转化为更好的 model stitching 方法还不明确

## 相关工作与启发
- **vs Platonic Representation Hypothesis (Huh et al., 2024)**: 该工作首次提出假说并提供经验证据，本文给出了基于熵力和对称性破缺的数学证明，是该方向的重要推进
- **vs SAM (Sharpness-Aware Minimization)**: SAM 显式地寻找平坦最小值，本文证明 SGD 本身就有这种倾向（通过熵力），但仅在连续对称性方向上。这提示 SAM 和熵力可能在做类似的事——沿对称性方向推向平坦
- **vs Gromov (2024) 等对称性分析工作**: 先前的对称性分析大多关注特定对称性（如 BatchNorm 引入的尺度不变性），本文提供了一个统一框架来分析任意参数对称性的命运

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 统计力学视角统一多个深度学习涌现现象，理论原创性极强
- 实验充分度: ⭐⭐⭐ 实验以理论验证为主，缺乏大规模模型验证
- 写作质量: ⭐⭐⭐⭐ 理论叙述严谨，但物理背景要求较高，非统计力学读者需额外努力
- 价值: ⭐⭐⭐⭐⭐ 为理解深度学习提供了全新的理论框架，首次证明 Platonic 表征假说，具有长远影响力

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Entropic Confinement and Mode Connectivity in Overparameterized Neural Networks](../../ICLR2026/optimization/entropic_confinement_and_mode_connectivity_in_overparameterized_neural_networks.md)
- [\[NeurIPS 2025\] Learning Quadratic Neural Networks in High Dimensions: SGD Dynamics and Scaling Laws](learning_quadratic_neural_networks_in_high_dimensions_sgd_dynamics_and_scaling_l.md)
- [\[NeurIPS 2025\] Learning to Insert for Constructive Neural Vehicle Routing Solver](learning_to_insert_for_constructive_neural_vehicle_routing_solver.md)
- [\[NeurIPS 2025\] VIKING: Deep Variational Inference with Stochastic Projections](viking_deep_variational_inference_with_stochastic_projections.md)
- [\[NeurIPS 2025\] Emergence and Scaling Laws in SGD Learning of Shallow Neural Networks](emergence_and_scaling_laws_in_sgd_learning_of_shallow_neural_networks.md)

</div>

<!-- RELATED:END -->
