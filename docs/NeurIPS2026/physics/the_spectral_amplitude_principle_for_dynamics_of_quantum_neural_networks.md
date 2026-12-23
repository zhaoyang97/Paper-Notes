---
title: >-
  [论文解读] The Spectral Amplitude Principle for Dynamics of Quantum Neural Networks
description: >-
  [NeurIPS 2026][物理/科学计算][量子神经网络] 揭示并严格证明了量子神经网络（QNN）训练中的“谱振幅优先原理”（Spectral Amplitude Priority），指出 QNN 的拟合优先级由信号振幅决定而非频率阶次，从而打破了经典深度神经网络固有的低频谱偏置，为量子机器学习在高频强非线性任务中的表达优势提供了动力学解释。
tags:
  - "NeurIPS 2026"
  - "物理/科学计算"
  - "量子神经网络"
  - "谱振幅优先原理"
  - "频域梯度动力学"
  - "量子神经正切核"
  - "离散对数问题"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/physics/the_spectral_amplitude_principle_for_dynamics_of_quantum_neural_networks/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/physics/the_spectral_amplitude_principle_for_dynamics_of_quantum_neural_networks/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# The Spectral Amplitude Principle for Dynamics of Quantum Neural Networks

**会议**: NeurIPS 2026  
**arXiv**: [2409.06682](https://arxiv.org/abs/2409.06682)  
**论文**: [arXiv](https://arxiv.org/abs/2409.06682)  
**领域**: 物理与科学计算  
**关键词**: 量子神经网络, 谱振幅优先原理, 频域梯度动力学, 量子神经正切核, 离散对数问题  
**网页版**: [https://papernotes.org/NeurIPS2026/physics/the_spectral_amplitude_principle_for_dynamics_of_quantum_neural_networks/](https://papernotes.org/NeurIPS2026/physics/the_spectral_amplitude_principle_for_dynamics_of_quantum_neural_networks/)  

## 一句话总结
揭示并严格证明了量子神经网络（QNN）训练中的“谱振幅优先原理”（Spectral Amplitude Priority），指出 QNN 的拟合优先级由信号振幅决定而非频率阶次，从而打破了经典深度神经网络固有的低频谱偏置，为量子机器学习在高频强非线性任务中的表达优势提供了动力学解释。

## 研究背景与动机
量子机器学习（QML）通常以参数化量子电路（PQC）为载体构建量子神经网络（QNN）。近年来，学界围绕复杂度、表达能力、泛化界和可训练性广泛探索量子优势，但 QNN 的训练动力学机制仍未得到充分阐明。除广为人知的贫瘠高原（Barren Plateaus）优化困境之外，一个更根本却长期未决的问题在于：量子神经网络究竟以何种轨迹学习输入数据的频谱分量？模型在何种条件下能够捕捉高频特征，这一特性与经典深度模型有何本质不同？

在经典深度神经网络（DNN）中，训练动力学受到众所周知的“谱偏置”（Spectral Bias，亦称频率原则）主导。由于连续激活函数的平滑性约束，经典网络在反向传播时的梯度模长随频率阶次迅速衰减（例如常见按 $1/k^2$ 衰减），导致网络天然倾向于优先拟合低频轮廓，对高频细节的学习极度迟缓甚至完全失效。尽管诸如傅里叶特征网络（FFN）等经典方案尝试通过高维随机映射缓解低频偏置，但其高度依赖超参数的手工缩放调节，极易出现欠拟合或频谱混叠。而在量子领域，先前研究多停留在分析 PQC 输出傅里叶级数的频谱表达容量（即“能表达哪些频率”），未曾触及频率分量在训练演化中的先后收敛规律（即“以何种顺序学习”）。

针对这一理论空白，本文从频域梯度分解与量子神经正切核（QNTK）动力学切入，探索 QNN 在拟合不同频段信号时的内在演化机制。**核心 idea：量子神经网络的训练动力学并不取决于频率指标的高低，而是由对应频段的残差振幅大小主导（谱振幅优先原理）；只要高频分量具备足够显著的频谱能量，QNN 即可自适应且以指数速率优先拟合高频信号，从根本上克服经典网络的低频偏置瓶颈。**

## 方法详解

### 整体框架
本文基于广泛应用的数据重上传（Data Re-uploading）架构构建多层单变量及多变量量子神经网络。通过将数据交替嵌入至编码电路块与可微变分电路块，QNN 的输出期望值在数学上严格等价于一个截断的有限傅里叶级数。在此基础上，论文构建了频域损失梯度分析体系，并将其扩展至无限宽/惰性训练状态下的频域量子神经正切核（QNTK），推导频域残差动力学微分方程，从而系统性刻画了训练过程中各频率分量的演化轨迹。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["输入数据 x"] --> Enc["数据重上传拟设<br/>交替嵌入编码块 S(x) 与参数块 W(θ)"]
    Enc --> D1["1. 频域梯度分解与谱中性架构<br/>推导偏导无频偏，梯度与残差幅值 A(k) 成正比"]
    D1 --> D2["2. 频域 QNTK 残差动力学<br/>建立频域核演化，证明高幅值残差呈指数衰减"]
    D2 --> D3["3. 变分量子核对齐与高频任务适配<br/>优化参数化量子核对齐度，高效求解高频 DLP"]
    D3 --> Out["输出预测与收敛分析"]
```

### 关键设计

**1. 频域梯度分解与谱中性架构：打破经典低频偏置**
经典深度神经网络由于链式法则逐层累积以及光滑激活函数的作用，高频分量的损失梯度往往被剧烈压制。为了解构 QNN 在频域中的微观驱动力，论文考虑 $L$ 层数据重上传线路 $U(x, \boldsymbol{\theta}) = W_{\theta_{(L)}} S(x) \cdots W_{\theta_{(1)}} S(x)$，其中编码块为 $S(x) = e^{-ixH}$。由测量算符 $M$ 得到的输出函数可展开为傅里叶级数：
$$f(x, \boldsymbol{\theta}) = \sum_{\omega \in \Omega} C(\omega, \boldsymbol{\theta}) e^{i \omega x}$$
其中可达频率集 $\Omega$ 严格由数据编码块哈密顿量 $H$ 决定，而展开系数 $C(\omega, \boldsymbol{\theta})$ 则由线路变分参数 $\boldsymbol{\theta}$ 决定。定义频域残差为网络频谱与目标谱的差值 $\hat{\varepsilon}(k, \boldsymbol{\theta}) = \hat{f}(k, \boldsymbol{\theta}) - \hat{y}(k) = A(k) e^{i\phi(k)}$，损失函数对参数 $\theta_j$ 的频域梯度闭式展开为：
$$\frac{\partial\hat{L}(k)}{\partial\theta_j} = A(k) \left[ e^{i\phi(k)} \sum_{\omega \in \Omega} \frac{\partial C^\dagger(\omega, \boldsymbol{\theta})}{\partial\theta_j} \delta_{k, \omega} + h.c. \right]$$
与经典网络关键的不同点在于：偏导数项 $\partial \hat{f} / \partial \theta$ 完全取决于线路拓扑和参数演化，在可达频谱集合 $\Omega$ 内具有“谱中性”（Spectrally Neutral），绝不随频率指数 $k$ 的增大而衰减。因此，梯度幅值在各频率处的强弱完全正比于该频率当前的残差振幅 $A(k)$。梯度下降优化器因而自发地将最大的更新量分配给残差振幅最高的频率分量，形成了独立于频率绝对位置的“谱振幅优先原理”。

**2. 频域 QNTK 残差动力学：高振幅分量指数衰减的理论保证**
为了超越单步梯度的局部视角、建立跨越整个优化进程的严格收敛预测，论文引入了惰性训练体制（Lazy Training Regime）下的量子神经正切核。当学习率 $\eta$ 足够小时，线路参数保持在初始化的微小邻域内，QNTK 可以近似为不随时间演化的核算子 $\overline{\mathcal{K}}(x_{i'}, x_i)$。对其进行二维离散傅里叶变换，可将实空间残差更新方程转换至频域：
$$\Delta\varepsilon(k) = -\sum_{k'} \eta \overline{\mathcal{K}}(k, k') \varepsilon(k')$$
由此建立线性微分方程系统，其连续时间演化给出了残差向量的封闭解析解：
$$\varepsilon(t) = e^{-\eta \overline{\mathcal{K}} t} \varepsilon(0)$$
该解析解从数学上证明了残差按核算子的特征谱衰减，其宏观表现为：目标函数中具有显著频谱振幅的模式（在初始化时残差绝对值 $\varepsilon(0)$ 最大），在极小的学习率下呈现严格的指数级快速衰减。对于低振幅分量，尽管初期解析预测与实际轨迹存在轻微数值偏差，但由于其幅值比主导模式小多个数量级，整体训练演化依旧高度符合解析预测，验证了谱振幅驱动全局收敛的主导地位。

**3. 变分量子核自适应对齐：高频离散对数问题的量子优势赋能**
为了证明谱振幅优先原理在具备可证明量子优势任务中的实用价值，论文进一步考察了乘法群 $\mathbb{Z}_p^*$ 上的离散对数问题（DLP）。DLP 满足模幂运算 $\alpha^x \equiv \beta \pmod p$，由于其极端剧烈的非线性扰动，信号在频域中不具备任何低频平滑连续结构，绝大多数频谱能量散落于离散高频区域。经典 DNN 在面对该任务时被低频偏置死死锁死，性能等价于随机猜测。论文采用数据重上传参数化拟设构建变分量子态 $|\psi(x)\rangle = U(x, \boldsymbol{\theta})|0\rangle^{\otimes n}$，由此导出参数化量子核矩阵 $K_{ij} = |\langle \psi(x_i) | \psi(x_j) \rangle|^2$。在训练下游支持向量机（SVM）之前，首先通过最大化核-目标对齐度（Kernel-Target Alignment）自适应优化变分参数 $\boldsymbol{\theta}$。由于 QNN 具备谱振幅优先性，优化器能准确锚定 DLP 谱图中幅值突出的高频峰值并快速降解其残差，使量子模型能够在多项式时间内精准拟合离散对数分类超平面。

### 一个完整示例
以单变量高频主导目标函数 $f_H(x) = 0.1\sin(x) + 0.1\sin(3x) + 0.9\sin(8x)$ 为例，该函数的离散傅里叶变换具有三个特征频率峰值：基频（freq idx 对应 $x$ 处幅值 0.1）、中频（对应 $3x$ 处幅值 0.1）和高频（对应 $8x$ 处幅值 0.9）。
1. **初始化**：4 量子比特、20 层数据重上传线路随机初始化于 $[0, 2\pi]$，可达谱集覆盖各离散频率。此时输出谱全为零或噪声，频域残差模长直接由目标函数谱决定：基频残差 $A(\text{low}) \approx 0.1$，高频残差 $A(\text{high}) \approx 0.9$。
2. **频域梯度反向更新**：依据梯度展开式，高频处由于 $A(\text{high})$ 占据总能量的 81% 以上，计算出的损失梯度模长为基频处的近 9 倍。
3. **动态拟合轨迹**：迭代初期（如 50 步内），高频 $8x$ 分量的相对误差迅速从 1.0 暴跌至 0.05 以下；中低频次要分量则在后续微调阶段逐步被同化拟合。这与经典神经网络耗费数万轮迭代仍卡死在低频平滑近似的现象形成了极其鲜明的对比。

### 损失函数 / 训练策略
在连续函数拟合任务中，优化目标为均方误差损失（MSE）：
$$\mathcal{L}(\boldsymbol{\theta}) = \frac{1}{N} \sum_{i=1}^N \left( f(x_i, \boldsymbol{\theta}) - y_i \right)^2$$
梯度采用解析量子梯度计算，在 4 量子比特、20 层的架构（共 160 个参数）上设定学习率 $\eta = 0.01$；经典 DNN 采用 Adam 优化器训练 10,000 个 Epoch，QNN 模拟训练仅需 200 个 Epoch 即可完成高频收敛。在 DLP 分类实验中，先通过网格或梯度最大化核对齐度 $\mathcal{A}(K, Y) = \frac{\langle K, Y Y^T \rangle_F}{\sqrt{\langle K, K \rangle_F \langle Y Y^T, Y Y^T \rangle_F}}$，再接入经典软间隔支持向量机完成二分类。

## 实验关键数据

### 主实验
为了公平对比量子网络与经典模型的频域学习能力，论文在最具挑战性的高频主导函数 $f_H(x)$ 上对不同规模的经典深度神经网络进行了细致的结构遍历（Sweep），并与仅有 160 个参数的 QNN 进行对标。准确率定义为 $1 - \mathcal{L}(\boldsymbol{\theta})$。

| 模型架构 (隐藏层配置) | 参数量 | 训练集准确率 | 测试集准确率 | 说明 |
|-----------------------|--------|--------------|--------------|------|
| DNN [200, 200, 200, 100] | 100,300 | 0.99 | 0.75 | 经典候选中的最佳泛化基准，但仍存在明显过拟合 |
| DNN [50, 50] | 2,600 | 0.63 | 0.62 | 浅层小网络，无法有效捕捉高频能量 |
| DNN [100, 100] | 10,200 | 0.61 | 0.60 | 中等浅层网络，高频测试准确率停滞 |
| DNN [300, 300, 300] | 180,600 | 0.64 | 0.56 | 盲目增加宽度导致泛化恶化，测试准确率大幅下跌 |
| DNN [500, 500, 500, 500] | 751,000 | 0.87 | 0.70 | 极端过参数化网络，训练集拟合但测试表现不及最佳配置 |
| **QNN (4 经典量子比特, 20 层)** | **160** | **0.99** | **0.96** | **参数量缩减近 3 个数量级，高频泛化性能显著胜出** |

### 消融与基准对比
论文进一步在经典傅里叶特征网络（FFN）、不同目标频率谱（$f_L, f_M, f_H$）以及具备量子优势的 DLP 和 Iris 数据集上进行了跨架构机制对比。

| 任务 / 评估场景 | 模型配置 | 参数规模 | 频域优化机制 | 核心性能与超参鲁棒性 |
|----------------|----------|----------|--------------|----------------------|
| 高频拟合 $f_H(x)$ | 傅里叶特征网络 (FFN) | ~10^4 | 依赖高斯随机投影超参 $\sigma$ | 测试 MSE 对 $\sigma$ 呈剧烈 U 型敏感（$\sigma=0.01$ 欠拟合，$\sigma=5.0$ 混叠严重） |
| 高频拟合 $f_H(x)$ | **QNN (4-qubit, 20-layer)** | **160** | **谱振幅优先（自适应梯度分配）** | **测试 MSE 保持平稳低谷，对频率缩放超参具有内在免疫性** |
| 低频函数拟合 $f_L(x)$ | 经典 DNN [200,200,200,100] | 100,300 | 经典低频谱偏置 | 训练 0.99 / 测试 0.98，处于经典舒适区 |
| 低频函数拟合 $f_L(x)$ | **QNN (4-qubit, 20-layer)** | **160** | **谱振幅优先（基频幅值大优先收敛）** | **训练 0.99 / 测试 0.97，与经典低频表现持平** |
| Iris 真实分类任务 | QNN (2-qubit, 6-layer) | 12 | 谱能量峰值驱动残差下降 | 相对误差在幅值最大的主导特征频率处优先归零 |
| 离散对数问题 (DLP) | 变分量子核 (8-qubit, 24-layer) | 192 | 谱振幅优先 + 核目标对齐 | 40 个样本下快速解构高频谱峰，多项式时间高精度分类 |
| 离散对数问题 (DLP) | 经典神经网络基准 | 多项式容量 | 经典谱偏置阻断离散高频学习 | 理论证明无法学习分类规则，表现等同于随机猜测（准确率 0.50） |

### 关键发现
- **过参数化无法打破经典谱偏置**：将经典 DNN 参数量从 2,600 堆叠到 751,000，高频函数的测试准确率始终受限于 0.70 上下。经典模型倾向于利用参数量机械记忆训练点，但在点与点之间的插值上严重缺失高频归纳偏置；而 QNN 仅用 160 个参数即可完美泛化，证明 QNN 的优势源于动力学归纳偏置而非单纯的容量冗余。
- **超参数敏感性的本质差异**：FFN 虽然能靠强行引入高频基底拟合 $f_H(x)$，但其性能对特征缩放因子 $\sigma$ 极度敏感。相比之下，QNN 的数据重上传机制与变分酉算子内在形成了自适应的傅里叶合成能力，无需在训练前预知信号的先验频率跨度。
- **QNTK 动力学预测的高度拟合**：在 $f_L, f_M, f_H$ 上，理论解析导出的 $\varepsilon(t) = e^{-\eta \overline{\mathcal{K}} t} \varepsilon(0)$ 与真实数值模拟演化高度吻合；虽然次要低振幅分量在初期存在微弱扰动，但主导能量成分的指数衰减轨迹与理论推导完全一致。

## 亮点与洞察
- **从“静态谱表达”到“动态谱学习”的视角跃迁**：以往 QML 频域研究大多集中在刻画 PQC 能逼近哪些傅里叶模式，本文首次给出了 QNN 在反向传播过程中频率分量的收敛动力学方程，确立了“谱振幅优先原理”。
- **谱中性梯度的解析美感**：通过将损失函数梯度投影到傅里叶空间，揭示了量子酉算子对频率指标 $k$ 的无偏性（Spectrally Neutral），证明了梯度模长完全被残差振幅 $A(k)$ 支配，从数学机制上阐明了量子模型为何天生擅长捕捉突变与高频信息。
- **离散对数任务的频域诠释**：首次从傅里叶频谱能量分布的角度，为经典网络在 DLP 任务上的彻底失效与 QNN 的量子优势提供了动力学层面的直观物理图像。

## 局限与展望
- **理想无噪声电路假设**：本工作所有理论证明与数值仿真均基于无噪声、无门误差及全连通的理想酉演化。在近时期含噪声中等规模量子（NISQ）硬件上，退相干、串扰与读出噪声可能重塑谱动力学，噪声诱发的谱展宽仍需未来硬件实验核验。
- **仅局限于基于梯度的优化体制**：谱振幅优先性是在经典反向传播与梯度动力学框架下推导的。对于非梯度优化算法（如 Nelder-Mead、SPSA、无导数贝叶斯优化）或高阶动量优化器，该原理是否依然严格成立仍待进一步探索。
- **高维多变量频率扩展**：目前主要解析推导聚焦于单变量函数重上传，高维输入下的多频组合存在维度灾难与频率混叠风险，需进一步结合稀疏量子频域选择算法进行扩展。

## 相关工作与启发
- **vs. 经典谱偏置 / 频率原则 (Xu, 2018; Rahaman et al., 2019)**：经典工作证明 DNN 梯度随频率 $k$ 衰减，必然优先学习平滑低频轮廓；本文证明 QNN 的梯度在可达谱内是谱中性的，优先拟合的是大振幅分量，高频只要能量大便能优先收敛。
- **vs. 量子傅里叶可表达性 (Schuld et al., 2021; Casas & Cervera-Lierta, 2023)**：先前工作证明了数据重上传 PQC 可被视为傅里叶级数并确定了频率上限 $\Omega$；本文在其静态表示论基础上，进一步通过 QNTK 推导了动态学习速率与时间演化闭式解。
- **vs. 可学习频率量子模型 (Jaderberg et al., 2024; Poppel et al., 2025)**：先前方法尝试引入可学习缩放参数或频率剪枝算法来人工对齐目标谱；本文指出标准 QNN 架构本身就内在具备谱振幅优先动力学，无需额外复杂的频率调节超参。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从动力学和 QNTK 视角提出并证明了量子神经网络的谱振幅优先原理，概念清晰且极具洞察力。
- 实验充分度: ⭐⭐⭐⭐☆ 涵盖一维多频合成曲线、网络结构遍历、FFN 敏感性分析、Iris 以及经典理论量子优势任务 DLP，虽缺真机噪声实测但仿真完备。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导严密自洽，图表设计与动力学论证脉络清晰，数理表达精确。
- 价值: ⭐⭐⭐⭐⭐ 为理解量子神经网络的表达优势与归纳偏置提供了里程碑式的频域理论基石，有望启发新型量子算法设计。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Spectral-Guided Physical Dynamics Distillation](../../ICLR2026/physics/spectral-guided_physical_dynamics_distillation.md)
- [\[ICLR 2026\] Accelerating Inference for Multilayer Neural Networks with Quantum Computers](../../ICLR2026/physics/accelerating_inference_for_multilayer_neural_networks_with_quantum_computers.md)
- [\[CVPR 2025\] ATP: Adaptive Threshold Pruning for Efficient Data Encoding in Quantum Neural Networks](../../CVPR2025/physics/atp_adaptive_threshold_pruning_for_efficient_data_encoding_in_quantum_neural_net.md)
- [\[ICML 2025\] Compact Matrix Quantum Group Equivariant Neural Networks](../../ICML2025/physics/compact_matrix_quantum_group_equivariant_neural_networks.md)
- [\[NeurIPS 2025\] Neuro-Spectral Architectures for Causal Physics-Informed Networks](../../NeurIPS2025/physics/neuro-spectral_architectures_for_causal_physics-informed_networks.md)

</div>

<!-- RELATED:END -->
