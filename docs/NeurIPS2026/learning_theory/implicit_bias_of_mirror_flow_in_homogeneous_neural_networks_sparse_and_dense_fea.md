---
title: >-
  [论文解读] Implicit Bias of Mirror Flow in Homogeneous Neural Networks: Sparse and Dense Feature Learning
description: >-
  [NeurIPS 2026][学习理论][镜像流 (Mirror Flow)] 本文通过凸对偶理论为齐次神经网络中的镜像流建立了守恒的对偶平衡方程，提出了由凸共轭势函数界定的 Q-margin，证明了方向迭代向视界函数诱导的最大间隔 KKT 点收敛，并揭示了镜像映射在特征学习中诱导稀疏与稠密表征的几何机理。
tags:
  - "NeurIPS 2026"
  - "学习理论"
  - "镜像流 (Mirror Flow)"
  - "隐式偏置 (Implicit Bias)"
  - "齐次神经网络"
  - "最大间隔 (Max-Margin)"
  - "特征学习 (Feature Learning)"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/learning_theory/implicit_bias_of_mirror_flow_in_homogeneous_neural_networks_sparse_and_dense_fea/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/learning_theory/implicit_bias_of_mirror_flow_in_homogeneous_neural_networks_sparse_and_dense_fea/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Implicit Bias of Mirror Flow in Homogeneous Neural Networks: Sparse and Dense Feature Learning

**会议**: NeurIPS 2026  
**arXiv**: [2605.19458](https://arxiv.org/abs/2605.19458)  
**领域**: 学习理论  
**关键词**: 镜像流 (Mirror Flow), 隐式偏置 (Implicit Bias), 齐次神经网络, 最大间隔 (Max-Margin), 特征学习 (Feature Learning)  
**网页版**: [https://papernotes.org/NeurIPS2026/learning_theory/implicit_bias_of_mirror_flow_in_homogeneous_neural_networks_sparse_and_dense_fea/](https://papernotes.org/NeurIPS2026/learning_theory/implicit_bias_of_mirror_flow_in_homogeneous_neural_networks_sparse_and_dense_fea/)  

## 一句话总结
本文通过凸对偶理论为齐次神经网络中的镜像流建立了守恒的对偶平衡方程，提出了由凸共轭势函数界定的 Q-margin，证明了方向迭代向视界函数诱导的最大间隔 KKT 点收敛，并揭示了镜像映射在特征学习中诱导稀疏与稠密表征的几何机理。

## 研究背景与动机
理解深度学习中基于梯度的优化算法为何具备优异的泛化能力，是深度学习理论的核心问题之一。在过参数化机制下，经验损失通常存在大量全局极小值点，但优化算法并不会收敛到任意极小点，而是表现出强烈的隐式正则化倾向。针对齐次神经网络与指数衰减类损失函数，先驱性工作（如 Lyu & Li, ICLR 2020）已经证明，标准欧氏梯度流在可分数据集上收敛于 $L_2$ 最大间隔分类器的方向。然而，标准梯度流仅对应欧氏空间几何，在现代深度学习中，大量重参数化方法、非负性约束、模型剪枝与稀疏训练算法本质上对应非欧氏几何的镜像流（Mirror Flow）。

尽管镜像流在线性可分模型或浅层特定结构中已有关于隐式偏置的初步讨论，但在多层非线性齐次神经网络中，一套通用的镜像流隐式偏置理论长期处于空白状态。核心困难在于：多层非线性齐次网络中，不同层之间的参数范数如何耦合？当使用非齐次、不可分离或不同阶数的强凸镜像势函数时，欧氏范数的对称守恒律不再成立，应当如何定义合理的分类间隔度量？此外，损失驱动至零要求网络参数发散，在非欧氏度量下如何严格刻画参数方向向最大间隔 KKT 点的渐近收敛性？

为了攻克上述理论障碍，本文从凸分析的对偶性质切入，利用 Fenchel-Young 恒等式建立了镜像流下通用的逐层对偶守恒律。**核心 idea：利用强凸镜像势函数的凸共轭势导出层间守恒的平衡方程，以此定义非欧几何下的 Q-margin，并证明镜像流在渐近大尺度下由视界函数（horizon function）支配，进而通过选择不同齐次阶数的镜像势在同一理论框架内统一解释稀疏与稠密特征学习。**

## 方法详解

### 整体框架
本文考虑具备 $L$-齐次激活函数（如 ReLU、线性激活）的多层神经网络分类器 $f(\theta, x) = W_1 \sigma(W_2 \cdots \sigma(W_L x))$，输入样本满足二分类指数损失 $\mathcal{L}(\theta) = \sum_{i=1}^K \exp(-y_i f(\theta, x_i))$。在镜像流动力学下，参数在对偶空间中根据强凸势函数 $R(\theta)$ 的梯度演化：$\frac{d}{dt}\nabla R(\theta_t) \in -\partial^\circ \mathcal{L}(\theta_t)$。

整体理论框架由四个递进阶段构成：首先，借助网络前向传播对于层间尺度放缩的几何不变性与 Legendre 变换对偶性，推导出层间平衡方程，确立凸共轭函数 $Q(y) = R^*(y)$ 作为正则化尺度的核心桥梁；其次，将欧氏范数间隔泛化为基于对偶势复合的 Q-margin 及其平滑代理 Q-soft margin，利用指数损失结构证明软间隔单调递增并与真实间隔渐近对齐；第三，构造大参数尺度下的渐近视界函数 $\phi_\alpha(\theta)$，严格证明归一化参数方向收敛至约束优化问题的 KKT 点；第四，分析非齐次平滑超参数 $\lambda$ 对参数发散与间隔对齐速度的指数级阻尼效应，并在两层网络下推导有效神经元数量的稀疏-稠密相变。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["齐次网络输入与指数损失<br/>f(c*theta, x) = c^L * f(theta, x)"] --> B["逐层对偶平衡方程<br/>Fenchel-Young 对偶与守恒量"]
    B --> C["Q-margin 与 Q-soft margin<br/>建立动力学与边界间隔单调对齐"]
    C --> D["视界函数与 KKT 极限定理<br/>渐近几何支配最大间隔方向"]
    D --> E["特征学习相变与对齐阻尼<br/>alpha=1 稀疏 vs alpha>=2 稠密表示"]
```

### 关键设计

**1. 逐层对偶平衡方程：基于凸对偶性的守恒量**

在标准梯度流中，相邻网络层权重的 Frobenius 范数之差保持恒定，这一性质直接支撑了 $L_2$ 间隔分析。然而对于非欧氏度量下的镜像流，欧氏范数差不再守恒。针对这一痛点，本文提出在逐层可分镜像势 $R(\theta) = \sum_{i=1}^L R_i(W_i)$ 下，利用对偶势 $Q_i = R_i^*$ 建立恒等的守恒量。因为对于任意层对变换 $(W_i, W_{i+1}) \mapsto (e^s W_i, e^{-s} W_{i+1})$，网络输出 $f(\theta, x)$ 恒定不变，故对 $s$ 在 $s=0$ 处微分必有 $\langle W_i, \nabla_i \mathcal{L}(\theta) \rangle_F = \langle W_{i+1}, \nabla_{i+1} \mathcal{L}(\theta) \rangle_F$。结合对偶映射梯度性质 $\nabla Q_i(\nabla_i R_i(W_i)) = W_i$ 与镜像流动力学 $d(\nabla_i R_i(W_i)) = -\nabla_i \mathcal{L} dt$，直接抵消了损失梯度的驱动项，从而得到镜像流的核心守恒律：

$$Q_i(\nabla_i R_i(W_{i,t})) - Q_{i+1}(\nabla_{i+1} R_{i+1}(W_{i+1,t})) = \lambda_{0,i} = \text{const}$$

该方程揭示了在镜像流中，各层权重的对偶能量 $Q_i(\nabla_i R_i(W_i))$ 保持同步等差增长，从而确立了以复合量 $Q(\nabla R(\theta))$ 作为统领网络各层尺度的天然几何基准。

**2. Q-margin 与平滑 Q-soft margin：控制间隔单调增长与收敛**

为了刻画非欧度量下的分类间隔，针对渐近 $\alpha$-齐次的镜像势，本文定义了 Q-margin：$\gamma_Q := \min_i \frac{y_i f(\theta, x_i)}{(\alpha Q(\nabla R(\theta)))^{L/\alpha}}$。由于离散最小值难以直接同微分动力学对接，本文进一步引入基于 Log-Sum-Exp 思想的平滑代理 Q-soft margin：

$$\tilde{\gamma}_Q := \frac{\log(1 / \mathcal{L}(\theta))}{(\alpha Q(\nabla R(\theta)))^{L/\alpha}}$$

基于 Euler 齐次函数恒等式 $\langle \theta_t, \nabla \mathcal{L}(\theta_t) \rangle \le -L \mathcal{L}(\theta_t) \log(1/\mathcal{L}(\theta_t))$ 以及假设条件 $\alpha Q(\nabla R(\theta)) \ge \|\theta\|_{\nabla^2 R}^2$，证明了对任意时间 $t > t_0$ 均有 $\frac{d}{dt}\tilde{\gamma}_Q(\theta_t) \ge 0$。随着时间发散、损失趋向于 0，对偶势 $Q \to \infty$，Q-soft margin 与真实 Q-margin 之间的加性误差以 $\mathcal{O}((\alpha Q)^{-L/\alpha})$ 的速率收敛到零，保证了流轨迹驱动间隔向理论极限单调最大化。

**3. 视界函数与渐近最大间隔 KKT 定理**

针对实际训练中常用的非纯齐次势函数（例如加入平滑正则项以保证强凸性与良态原-对偶映射），参数的几何形态在大尺度下会发生渐近演化。本文引入视界函数 $\phi_\alpha(\theta) := \lim_{\eta \to 0} \eta (\alpha Q(\nabla R(\theta / \eta)))^{1/\alpha}$。对于平滑齐次势 $R(\theta) = \frac{1}{p}\|\theta\|_p^p + \frac{\lambda}{2}\|\theta\|_2^2$（$p \ge 2$），其视界函数为 $(p-1)^{1/p}\|\theta\|_p$；对于双曲熵势（hyperbolic entropy），视界函数为 $L_1$ 范数 $\|\theta\|_1$。

定理证明，当 $\alpha = p \ge 2$ 时，归一化参数方向 $\bar{\theta}_t = \theta_t / \|\theta_t\|_2$ 渐近收敛于非线性流形上的带约束极小化问题的一阶 KKT 点：

$$\min_{\theta \in \mathbb{R}^n} \frac{1}{2} \phi_\alpha^2(\theta) \quad \text{s.t.} \quad y_i f(\theta, x_i) \ge 1, \; \forall i \in [K]$$

对于双曲熵（$\alpha = 1$），论文通过将其与两齐次重参数化 $u \odot v$ 建立等价关联，证明其参数方向收敛至由 $\phi_1(\theta) = \|\theta\|_1$ 所统领的最大间隔 KKT 条件，为非齐次镜像流提供了首个严格的非线性网络极限定理。

**4. 特征学习相变与对齐阻尼：稀疏与稠密表征的几何机制**

在两层全连接网络 $f((a, w), x) = \sum_{j=1}^N a_j \sigma(w_j^T x)$ 中，利用层间平衡方程消除自由度，上述优化问题被等价重构为神经元有效权重 $\tilde{a}_j = a_j \|w_j\|_{L_\alpha}$ 的紧凑形式：$\min \sum_{j=1}^N |\tilde{a}_j|^{\alpha/2}$ 且满足 $\|\tilde{w}_j\|_{L_\alpha} = 1$。
- 当采用双曲熵（$\alpha = 1$）时，目标函数体现为极小化非凸拟范数 $\sum_j |\tilde{a}_j|^{1/2}$，强力惩罚非零神经元的数量，驱动网络自动发生神经元级别的极度稀疏化（仅保留与教师信号对齐的少数活跃神经元）；
- 当采用平滑齐次势（$p \ge 2$ 且 $\alpha = p$）时，指数 $\alpha / 2 \ge 1$ 转化为凸松弛惩罚，鼓励各个隐层神经元均匀分担预测负载，促使所有神经元协同激活，产生稠密（dense）特征学习。

同时，理论分析发现了非齐次超参数 $\lambda$ 带来的对齐阻尼阻碍：从实际 Q-margin 演化到纯视界函数间隔，所需时间下界为 $\Omega(\exp((\sqrt{\lambda} n)^L))$（双曲熵）或 $\Omega(\exp((\frac{1}{2} p \lambda n)^{L/p}))$（平滑齐次）。当 $\lambda$ 取值偏大时，动态收敛时间会发生指数级爆炸，使得在有限训练预算下模型表征退化并停留在欧氏梯度下降的弥散状态。

### 损失函数 / 训练策略
训练采用指数损失 $\mathcal{L}(\theta) = \sum_{i=1}^K \exp(-y_i f(\theta, x_i))$，连续动力学通过可逆对偶度量张量更新参数：$\dot{\theta} = -(\nabla^2 R(\theta))^{-1} \nabla \mathcal{L}(\theta)$。在离散化实验实现中，为了保证数值稳定性和层间尺度的自适应，作者引入了基于网络宽度的逆度量张量归一化：
- 双曲熵逆度量：$(\nabla^2 R_{\text{hyp}})^{-1}(\theta) = \frac{\sqrt{\theta^2 \cdot \text{width} + \lambda}}{\sqrt{1+\lambda}}$
- 平滑齐次逆度量：$(\nabla^2 R_{\text{hom}})^{-1}(\theta) = \frac{\lambda}{|\theta|^{p-2} \cdot \text{width}^{(2-p)/2} + \lambda}$

在合成数据实验中引入时间重标度技术（当 $\mathcal{L} < 0.1$ 时将学习率重设为 $\eta \cdot 0.1 / \mathcal{L}$），加速轨迹深入后期最大间隔极限。

## 实验关键数据

### 主实验
论文在两层/三层前馈神经网络的 Student-Teacher 设置（隐层宽度 100，教师神经元数 3）以及 CIFAR-10 上的 VGG-16 架构上对不同镜像势进行了系统评估。下表展示了 3 层学生网络在时间重标度优化后达到的不同阶数间隔 $\gamma$：

| 优化算法 / 镜像势 | $L_1$ 间隔 ($\times 10^{-8}$) | $L_2$ 间隔 ($\times 10^{-4}$) | $L_3$ 间隔 ($\times 10^{-3}$) | 特征表征形态 |
|---|---|---|---|---|
| 双曲熵 (Hyperbolic, $\alpha=1$) | **4.01 ± 0.34** | 0.621 ± 0.072 | 0.103 ± 0.026 | 极度稀疏（少量活跃神经元） |
| 标准梯度下降 (GD, $\alpha=2$) | 0.113 ± 0.007 | **1.10 ± 0.00** | 1.73 ± 0.07 | 弥散分布（中等活跃度） |
| 平滑齐次势 (Homogeneous, $p=3$) | 0.0239 ± 0.008 | 0.936 ± 0.040 | **3.42 ± 0.06** | 稠密激活（全神经元激活） |

在无 Batch Normalization、无权重衰减、无动量的标准参数化（SP）VGG-16 CIFAR-10 图像分类任务中，双曲熵镜像流在保持高稀疏性的同时取得了最优的泛化测试精度：

| 优化器配置 | 验证集准确率 (%) | 结构化权值分布特性 | 剪枝抗退化能力 (Pruning Robustness) |
|---|---|---|---|
| 梯度下降 (GD) | 81.26 ± 0.15 | 连续平滑弥散 | 中等 |
| 平滑齐次势 ($p=10$) | 81.26 ± 0.12 | 模长高度集中稠密 | 极差（对权重裁剪高度敏感） |
| 双曲熵 (Hyperbolic) | **81.96 ± 0.41** | 零点尖锐脉冲，少量大权重 | **最优（大幅幅值剪枝下性能几乎不降）** |

### 消融实验
针对超参数 $\lambda$ 对边缘到达速率与表征形态的影响，在 2 层学生网络（$T=10000$ 轮）中对不同 $\lambda$ 取值进行了详细消融实验：

| 镜像算法配置 | 超参数 $\lambda$ 取值 | $L_1$ 间隔 ($\times 10^{-5}$) | $L_2$ 间隔 ($\times 10^{-4}$) | 关键现象说明 |
|---|---|---|---|---|
| 双曲熵 (Hyp.) | $\lambda = 1.0$ | 0.937 ± 0.114 | **2.48 ± 0.15** | $\lambda$ 偏大导致表征退化，呈现类似 GD 的分布 |
| 双曲熵 (Hyp.) | $\lambda = 0.1$ | 1.21 ± 0.075 | 2.29 ± 0.209 | $L_1$ 间隔显著回升，$L_2$ 间隔逐步下降 |
| 双曲熵 (Hyp.) | $\lambda = 0.01$ | **1.55 ± 0.123** | 2.20 ± 0.258 | 成功摆脱欧氏几何束缚，接近纯视界函数极值 |
| 平滑齐次 ($p=3$) | $\lambda = 10.0$ | - | **2.24 ± 0.035** ($L_2$) | 陷入欧氏停滞，即使训练时间延长 10 倍形态仍不改 |
| 平滑齐次 ($p=3$) | $\lambda = 1.0$ | - | 1.43 ± 0.0135 ($L_3$) | 稠密程度增强，$L_3$ 间隔快速上升 |
| 平滑齐次 ($p=3$) | $\lambda = 0.1$ | - | **1.43 ± 0.0146** ($L_3$) | 达到最优 $L_3$ 最大间隔几何解 |

### 关键发现
- **非齐次超参数的指数阻尼墙**：当 $\lambda$ 取较大值时（如 $\lambda=10$），即使将训练迭代步数扩增 10 倍（从 10,000 步延长至 100,000 步），权重向量在参数空间中的分布形态几乎完全固化，依旧维持与欧氏梯度下降高度相似的弥散形态，数值实验强有力地印证了 Lemma 4.10 中关于时间下界以 $\exp(\mathcal{O}((\lambda n)^L))$ 爆炸的理论结论。
- **镜像几何调控表征与下游剪枝**：双曲熵引导的权重高度集中在零点附近并伴随极少数强特征权重，赋予模型极强的非结构化幅值剪枝容忍度；相反，平滑齐次势促使网络权重大致均匀分布在非零同一尺度，对剪枝极度脆弱，但该特性为低比特后量化（PTQ）提供了极低量化误差的天然良态权重结构。
- **深度与参数化机制的影响**：在多层架构中，标准参数化（SP）会导致最后一层因为梯度流尺度效应丧失特征学习能力，三个算法在最后一层的模长分布趋同；但在特征学习主导的前置卷积/隐藏层，镜像流能够彻底重塑参数分布。

## 亮点与洞察
- **将 Fenchel-Young 恒等式转变为多层网络的动力学守恒量**：传统文献多利用网络层间齐次性直接构造二次对称守恒差，本文敏锐地利用了 Legendre 变换下导数算子的自逆性，将看似不对称的非欧度量统一到了对偶势守恒框架下，构思极其纯粹优美。
- **破除“所有隐式正则化最终都等价于最小欧氏范数”的认知局限**：证明了神经网络中特征学习的稀疏性与稠密性并不需要显式的正则化惩罚项（如 Lasso 或权重衰减），仅仅改变优化流所处的内积度量张量，就能在终局诱导出完全不同维度的内在几何结构。
- **指导超参数设计的可操作法则**：明确给出了使非齐次平滑势函数能够在多项式时间内收敛到渐近最大间隔的缩放阶数要求（例如双曲熵需满足 $\lambda \le \mathcal{O}(1/n^2)$），为工程中设计新型可微稀疏优化器提供了清晰的超参数设置红线。

## 局限与展望
- **收敛证明对齐次阶数的限制**：目前主定理关于向 KKT 点收敛的严格分析依赖于 $\alpha \ge 2$ 的可微凸分析技巧；对于 $\alpha < 2$ 的非凸极度稀疏区域（除双曲熵可借用二次重参数化特殊证明外），一般的非齐次低阶势函数缺乏通用的 KKT 极限证明。
- **连续时间流与离散步长的鸿沟**：全文理论全部建立在连续时间极限的镜像流（ODE / 微分包含）之上。在实际大模型微调或随机小批量训练中，有限学习率与动量机制可能引发“稳定性边缘”（Edge of Stability）效应，破坏纯镜像流的守恒量。
- **仅限于二分类指数损失与齐次架构**：研究假设了无偏置（除首层输入外）的齐次激活与指数尾部二分类损失，未来工作需进一步拓展至多分类交叉熵、包含 LayerNorm / 门控注意力的非齐次现代 Transformer 架构。

## 相关工作与启发
- **vs Lyu & Li (ICLR 2020)**: 该开创性工作证明了标准梯度流在齐次网络下收敛于 $L_2$ 最大间隔，但仅限于欧氏几何；本文通过凸共轭与视界函数将其完备推广到了任意强凸势函数的镜像流族中。
- **vs Sun et al. (2023) & Pesme et al. (NeurIPS 2024)**: 这些工作首次建立了镜像流在线性可分模型下的最大间隔性质；本文突破了单层线性分类器的假设瓶颈，成功攻克了非线性深度齐次网络的层间耦合与方向收敛难题。
- **vs Jacobs & Burkholz (ICLR 2025)**: 先前工作探讨了基于重参数化的双曲熵对稀疏训练的经验提升；本文从第一性原理上给出了这一现象的双曲熵镜像流 $L_1$ 隐式偏置形式化证明，并揭示了稀疏-稠密相变的统一光谱。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将多层齐次神经网络隐式偏置理论完整推广至广义镜像流，对偶平衡方程构思新颖深刻。
- 实验充分度: ⭐⭐⭐⭐☆ 理论证明极其严谨厚实，附录推导详实，数值实验覆盖了从合成机制验证到 CIFAR-10 视觉基准。
- 写作质量: ⭐⭐⭐⭐⭐ 数学符号逻辑严密，定理递进清晰，动机剖析与几何直觉深入浅出。
- 价值: ⭐⭐⭐⭐⭐ 为深度网络隐式正则化、特征学习几何机理以及新型非欧优化器设计提供了坚实完备的理论基石。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Feature Learning Dynamics in Infinite-Depth Neural Networks](https://papernotes.org/NeurIPS2026/learning_theory/feature_learning_dynamics_in_infinite_depth_neural_networks/)
- [\[NeurIPS 2026\] Learning Sparse Compositional Functions with Norm-Constrained Neural Networks](https://papernotes.org/NeurIPS2026/learning_theory/learning_sparse_compositional_functions_with_norm_constrained_neural_networ/)
- [\[NeurIPS 2026\] Does Your Neural Network Extrapolate? Feature Engineering as Identifiability Bias for OOD Generalization](https://papernotes.org/NeurIPS2026/learning_theory/does_your_neural_network_extrapolate_feature_engineering_as_identifiability_bias/)
- [\[ICLR 2026\] Implicit bias produces neural scaling laws in learning curves, from perceptrons to deep networks](../../ICLR2026/learning_theory/implicit_bias_produces_neural_scaling_laws_in_learning_curves_from_perceptrons_t.md)
- [\[NeurIPS 2026\] Neural Networks With Dense Weights Are Not Universal Approximators](https://papernotes.org/NeurIPS2026/learning_theory/neural_networks_with_dense_weights_are_not_universal_approximators/)

</div>

<!-- RELATED:END -->
