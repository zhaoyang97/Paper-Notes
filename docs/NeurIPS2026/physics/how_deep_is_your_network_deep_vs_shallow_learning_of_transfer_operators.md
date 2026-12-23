---
title: >-
  [论文解读] How deep is your network? Deep vs. shallow learning of transfer operators
description: >-
  [NeurIPS 2026][物理/科学计算][转移算子] 本文提出了基于随机神经网络与变分原理的动力系统转移算子学习框架 RaNNDy，固定隐层随机特征权重并仅训练输出层，将谱分解与本征函数学习转化为解析特征值求解，在保持与深度 VAMPnets 相当精度的同时实现了两到三个数量级的训练加速。 动力系统中的转移算子（如 K…
tags:
  - "NeurIPS 2026"
  - "物理/科学计算"
  - "转移算子"
  - "Koopman算子"
  - "随机神经网络"
  - "变分原理"
  - "谱分解"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/physics/how_deep_is_your_network_deep_vs_shallow_learning_of_transfer_operators/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/physics/how_deep_is_your_network_deep_vs_shallow_learning_of_transfer_operators/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# How deep is your network? Deep vs. shallow learning of transfer operators

**会议**: NeurIPS 2026  
**arXiv**: [2509.19930](https://arxiv.org/abs/2509.19930)  
**领域**: 物理与科学计算  
**关键词**: 转移算子, Koopman算子, 随机神经网络, 变分原理, 谱分解  
**网页版**: [https://papernotes.org/NeurIPS2026/physics/how_deep_is_your_network_deep_vs_shallow_learning_of_transfer_operators/](https://papernotes.org/NeurIPS2026/physics/how_deep_is_your_network_deep_vs_shallow_learning_of_transfer_operators/)  

## 一句话总结
本文提出了基于随机神经网络与变分原理的动力系统转移算子学习框架 RaNNDy，固定隐层随机特征权重并仅训练输出层，将谱分解与本征函数学习转化为解析特征值求解，在保持与深度 VAMPnets 相当精度的同时实现了两到三个数量级的训练加速。

## 研究背景与动机
动力系统中的转移算子（如 Koopman 算子与 Perron–Frobenius 算子）以及量子系统中的薛定谔算子，是刻画概率密度演化、观测物理量传递和波函数动力学的经典数学工具。通过分析这些无穷维线性算子的谱分解（本征值与本征函数），研究人员能够无需精确解析动力学模型而直接揭示复杂物理系统的全局宏观行为，例如分子动力学中的亚稳态转化、流体力学中的拟序结构以及量子系统的束缚态能级。为了从轨迹或采样数据中近似这些算子，传统数据驱动方法（如 EDMD、核化 EDMD）高度依赖人工预设的固定基函数，但高维或复杂几何系统下的最优字典选择始终是一个未解难题。

为了克服人工字典表达能力的瓶颈，以 VAMPnets 为代表的深度学习字典方法被引入，通过神经网络全连接参数学习并基于变分原理最大化 VAMP 评分来拟合最优基函数。然而，基于误差反向传播训练深度神经网络在转移算子学习任务中带来了显著的计算瓶颈与训练不稳定问题：随着隐层深度和神经元数目增加，梯度更新耗时剧增、易陷入局部极小与鞍点、容易出现梯度消失或爆炸，并且模型对学习率等超参数极为敏感。此外，黑盒深度模型难以对拟合的算子谱性质给出可靠的不确定性量化。

本文的切入点是重新审视随机神经网络（如极端学习机 ELM、随机向量函数链接网络 RVFL）在算子近似中的独特优势，结合转移算子的变分原理消除迭代反向传播的沉重代价。**核心 idea：提出基于随机神经网络与变分原理的 RaNNDy 框架，冻结隐层随机非线性特征映射，将自伴算子本征函数及非自伴算子奇异函数的求解直接推导为输出层权重的封闭形式广义特征值问题，并利用集成学习实现空间依赖的谱不确定性量化。**

## 方法详解

### 整体框架
RaNNDy 针对动力系统或量子系统的数据驱动算子近似任务，设计了浅层随机化表征管道。输入为动力系统时序快照对 $(X, Y) = (X_t, X_{t+\tau})$ 或量子力学网格采样点。数据首先通过具有固定随机权重和偏置的单层或多层全连接隐藏层，利用非线性激活函数映射至高维随机特征空间（Random Feature Map, RFM）。随后，针对自伴算子（如细致平衡下的可逆马尔可夫过程 Koopman 算子、薛定谔算子）与非自伴算子（如不可逆动力系统或流体传输算子），分别基于 Rayleigh 商变分原理和奇异值分解变分原理构建输出层。最终通过解析求解经验交叉协方差矩阵的广义特征值问题直接输出本征函数或奇异函数，完全规避了反向传播迭代。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["动力学采样数据<br/>X, Y 或网格采样点"] --> B["隐藏层随机非线性特征映射<br/>R(x) = σ(Wx + b) 固定权重"]
    B --> C["经验协方差矩阵构造<br/>C00, C01, C11 矩估计"]
    C -->|自伴算子/可逆动力学| D["自伴变分解析求解<br/>C00⁺ C01 Wo = Wo Λ"]
    C -->|非自伴算子/不可逆动力学| E["非自伴奇异值解析求解<br/>C00⁺ C01 C11⁺ C10 Wo = Wo Λ²"]
    D --> F["显式本征函数与谱特征<br/>φ_i(x) = Wo^{(i)⊤} R(x)"]
    E --> F
    F --> G["多重随机初始化集成学习<br/>多基学习器均值预测与方差不确定性评估"]
```

### 关键设计

**1. 隐藏层随机特征映射：构建免反向传播的高维富表达随机字典**

传统 EDMD 依赖经验多项式或径向基函数，面临维数灾难与字典完备性缺失；而深度网络微调所有隐层参数又面临极高训练开销与超参数不稳定性。RaNNDy 借鉴极端学习机与随机向量函数链接网络的普适逼近理论，采用随机采样的隐层参数构建随机特征基底。对于输入样本 $x \in \mathbb{R}^d$，隐藏层计算 $R(x) = \sigma(W x + b)$，其中随机权重 $W \in \mathbb{R}^{N \times d}$ 与偏置 $b \in \mathbb{R}^N$ 在初始化时从特定分布（如高斯分布或均匀分布）中一次性采样并在训练全程保持固定不变。该设计将输入空间非线性投影至高维特征空间 $\mathbb{R}^N$，由这组随机特征向量作为扩展动态模态分解的非线性基函数字典 $\psi(x) = R(x)$，将非凸的非线性特征学习问题转化为凸线性拟合问题。

**2. 自伴算子变分解析求解：直接获得本征函数的输出层封闭解**

针对满足细致平衡条件的可逆随机过程（Koopman 算子自伴）及薛定谔算子，求解主导本征模式对应于 Rayleigh 商的极值化。设输出层映射为 $\varphi(x) = W_o^\top R(x)$，要求寻找 $n$ 个相互正交且使 Rayleigh 商最大的输出权重 $W_o \in \mathbb{R}^{N \times n}$。其带约束优化问题可表述为：
$$
\max_{W_o \in \mathbb{R}^{N \times n}} \text{tr}\left(W_o^\top C_{01} W_o\right) \quad \text{s.t.} \quad W_o^\top C_{00} W_o = I
$$
其中协方差矩阵由数据经验估计得到：$\widehat{C}_{00} = \frac{1}{m} \Psi_0 \Psi_0^\top$，$\widehat{C}_{01} = \frac{1}{m} \Psi_0 \Psi_1^\top$，数据特征矩阵为 $\Psi_0 = R(X)$，$\Psi_1 = R(Y)$（或对于薛定谔算子为哈密顿量作用后的 $\mathcal{H} R(X)$）。构造拉格朗日函数并对 $W_o$ 求导，直接推导出广义特征值问题：
$$
\widehat{C}_{00}^+ \widehat{C}_{01} W_o = W_o \Lambda
$$
解出的特征向量矩阵 $W_o$ 直接构成了输出层权重，其前 $n$ 个主特征向量线性组合随机特征即为对应主导本征值 $\lambda_i$ 的本征函数 $\varphi_i(x) = (w^{(i)})^\top R(x)$。无需任何迭代优化即实现全局最优封闭解。

**3. 非自伴算子奇异分解推广：不可逆与非平衡动力系统的奇异函数解析推导**

对于具有不可逆漂移或外场驱动的非可逆动力系统（如 Bickley 喷流等流体输运系统），转移算子为非自伴算子，其本征值通常为复数。针对重加权 Perron–Frobenius 算子 $\mathcal{T}^\tau$ 和 Koopman 算子 $\mathcal{K}^\tau$ 构成的双向算子 $\mathcal{F}^\tau = \mathcal{K}^\tau \mathcal{T}^\tau$，RaNNDy 扩展变分 SVD 原理，定义左、右奇异函数基底 $f(x) = W_o^\top R(x)$ 与 $g(y) = W_o'^\top R(y)$，联立双重单位范数约束拉格朗日乘子：
$$
\max_{W_o, W_o' \in \mathbb{R}^{N \times n}} \text{tr}\left(W_o^\top C_{01} W_o'\right) \quad \text{s.t.} \quad W_o^\top C_{00} W_o = I, \; W_o'^\top C_{11} W_o' = I
$$
根据一阶极值条件分别消去 $W_o'$，最终导出仅含右奇异向量 $W_o$ 的广义平方特征值问题：
$$
\widehat{C}_{00}^+ \widehat{C}_{01} \widehat{C}_{11}^+ \widehat{C}_{10} W_o = W_o \Lambda^2
$$
其中 $\widehat{C}_{11} = \frac{1}{m} \Psi_1 \Psi_1^\top$。该式与典范相关分析（CCA）及 VAMP-2 评分在理论上一脉相承，但此处输出层右奇异向量完全通过单步伪逆与矩阵特征分解直接解出，用于高保真度识别非平衡流动的拟序集（Coherent Sets）。

**4. 多随机基集成学习：空间自适应的谱不确定性量化**

单次随机抽样的隐层特征可能由于权重分布的局部退化而导致矩阵病态或边界震荡。RaNNDy 引入集成学习机制（Ensemble Learning），通过并行独立抽取 $K$ 组隐层随机参数 $\{(W^{(k)}, b^{(k)})\}_{k=1}^K$ 构建 $K$ 个基学习器。每个基学习器分别独立求解封闭特征值系统得到主导谱与本征函数估计 $\varphi_i^{(k)}(x)$。最终以各基学习器的均值作为宏观本征模式预测，并以点态方差 $\text{Var}[\varphi_i(x)]$ 显式量化估计置信度。实验表明，该方差能精准反映动力学相空间的数据密度与动力学混乱度：在轨迹密集采样区（如势阱内部、稳定折叠构象）不确定性极低，而在稀疏过渡态、高维去折叠非平衡态及边界区不确定性显著放大，为物理算子数据驱动拟合提供了可信的误差感知能力。

### 损失函数 / 训练策略
除上述直接求解特征值问题的“本征函数解析逼近器”（Eigenfunction Approximator，默认变体）外，论文还提出了“最优基逼近器”（Optimal Basis Approximator）变体作为与 VAMPnets 的对比过渡：该变体中输出层维度设为目标基函数个数 $n$，以 Rayleigh 商或 VAMP-2 分数的迹为优化目标：
$$
\max_{W_o} \text{tr}\left(\widehat{C}_{00}(W_o)^+ \widehat{C}_{01}(W_o)\right) \iff \max_{W_o} \text{tr}\left(\widehat{A}(W_o)\right)
$$
在此变体下仅对输出层权重 $W_o$ 执行梯度更新。然而，由于随机特征变体中将输出层直接拓展为主特征基空间时存在前述解析广义特征值解，实际应用中绝大多数任务均采用 Algorithm 1 所示的封闭解求解流程：一次性前向投影计算 $\Psi_0, \Psi_1$，组装经验矩阵后通过截断奇异值分解计算伪逆 $\widehat{C}_{00}^+$ 并求解特征系统，耗时通常不足 1 秒。

## 实验关键数据

### 主实验
论文在随机动力系统（过阻尼朗之万方程）、量子谐振子薛定谔算子、高维生物分子蛋白质折叠（Chignolin、NuG2）以及非平衡流体力学（Bickley Jet）等典型测试基准上对 RaNNDy 与深度 VAMPnets 进行了系统测试。硬件平台采用配置 12th Gen Intel Core i7 与 32 GB RAM 的 CPU 笔记本，神经网络均基于 JAX/Flax 实现，网络隐层结构保持一致（3 层密集隐层，神经元数分别为 256、512、256），VAMPnets 训练 100 个 epoch。

在过阻尼朗之万方程基准上，计算时间对比展示出显著差异（表 2）：

| 系统 | RaNNDy 耗时 (s) | VAMPnets 耗时 (100 epochs, s) | 加速比 | 精度吻合度 |
|---|---|---|---|---|
| Ornstein–Uhlenbeck (OU) 过程 | 0.32 | 121.35 | 379.2× | 前4个本征值与解析解完全一致 |
| 柠檬切片势 (Lemon-slice, 5井) | 0.33 | 117.65 | 356.5× | 成功分离5个宏观势阱簇 |
| 三势阱 (Triple-well) 系统 | 0.65 | 125.70 | 193.4× | 谱分布与势阱轮廓高度吻合 |

在超长分子动力学轨迹蛋白质折叠任务中，RaNNDy 在准确重现折叠/去折叠态构象划分的同时，大幅降低了计算开销（表 3）：

| 蛋白质分子 | 状态帧数总计 | RaNNDy 耗时 (s) | VAMPnets 耗时 (s) | RaNNDy 折叠帧 | VAMPnets 折叠帧 | RaNNDy 去折叠帧 | VAMPnets 去折叠帧 |
|---|---|---|---|---|---|---|---|
| Chignolin (CLN025) | 10,694 | 0.52 | 60.44 | 8282 | 8296 | 2412 | 2398 |
| NuG2 (Protein G) | 18,585 | 1.34 | 139.98 | 11398 | 11393 | 7187 | 7192 |

### 消融实验与分析
针对模型稳定性和不确定性量化，论文对 Triple-well 势能系统和 NuG2 蛋白质分子执行了 100 个基学习器的集成学习分析：

| 集成模型配置 | 评估对象 | 观测现象 / 误差特性 | 物理/数学机理解释 |
|---|---|---|---|
| 100 模型集成 | Triple-well $\lambda_1, \lambda_2, \lambda_3$ | 主特征值方差极小；较小特征值（快时间尺度）方差增大 | 慢过程宏观运动在数据中支持充分，快过程衰减快且易受噪声干扰 |
| 100 模型集成 | 空间本征函数 $\varphi_2, \varphi_3$ | 势阱底部采样点密集区方差接近0，势垒与相空间边界方差显著增大 | 采样密度直接决定随机特征投影矩阵的局部覆盖精度 |
| 100 模型集成 | NuG2 第二主导本征函数 | 折叠态结构方差极低；去折叠态（Unfolded）区域方差显著偏高 | 去折叠状态构象空间极为庞大混乱、波动剧烈，固有物理熵高 |

### 关键发现
- 在计算效率方面，RaNNDy 在各类连续动力系统和高维蛋白质体系上将求解耗时由百秒级缩短至 0.3~1.3 秒，取得 100~380 倍的速度提升，彻底摆脱了反向传播在批量训练时的算力限制。
- 在状态辨识精度方面，对于 Chignolin 和 NuG2 分子，RaNNDy 划分的折叠态与非折叠态帧数与经深度网络精细调优的 VAMPnets 误差小于 0.2%（例如 Chignolin 折叠帧数分别为 8282 与 8296，NuG2 分别为 11398 与 11393），且生成的接触图谱（Contact maps）在残基尺度上表现出一致的几何拓扑结构。
- 在量子算子与拟序集识别方面，RaNNDy 成功高精度解析出量子谐振子的基态能级与激发态波函数，并在 Bickley Jet 非定常流动中根据前 9 个主导右奇异向量准确聚类出了 9 个随流体平流保持形状的拟序涡旋集。

## 亮点与洞察
- **将随机化特征与变分算子理论无缝整合**：巧妙地将机器学习中的随机权重前馈网络与动力系统的 Rayleigh 变分原理以及 VAMP 变分 SVD 理论相结合，直接推导出了本征函数与奇异函数的全封闭矩阵特征值解。
- **免反向传播避免深度学习痼疾**：完全摆脱了学习率衰减、梯度弥散、局部极小值捕获等优化陷阱，在笔记本单 CPU 架构上数秒内即可完成万级数据点的流体力学与蛋白质折叠谱分析。
- **天然契合不确定性量化的轻量集成框架**：因为单个基学习器的生成与求解极快，系统可以在数秒内堆叠数十到上百个随机模型，从而以极低代价获得传统深度网络难以企及的空间分辨不确定性方差估计。

## 局限与展望
- **作者承认的局限**：随机隐层权重和偏置的先验分布选择对算子经验矩阵的条件数具有显著影响；若采样分布选择不当，易导致构造的经验协方差矩阵病态，从而影响高阶谱的数值稳定性。此外，对于高度极端非线性或极度稀疏的复杂相空间，完全固定的随机基可能不如具备自适应表征学习能力的深度端到端网络灵活。
- **实际存在的局限**：经验矩阵组装与广义特征值分解的计算复杂度随隐层神经元数 $N$ 呈立方级增长（$\mathcal{O}(N^3)$），当需要超大规模特征基底（如 $N > 10^4$）来支撑极高维流场时，直接特征值分解可能会面临内存和线性代数求解瓶颈。
- **改进与拓展思路**：结合随机傅里叶特征（Random Fourier Features）与核方法理论建立对随机权重先验分布的最优采样指导；探索利用 Krylov 子空间迭代法（如 Lanczos / Arnoldi 算法）在大规模随机特征矩阵下加速主导谱提取，避免全矩阵求逆。

## 相关工作与启发
- **vs VAMPnets**: VAMPnets 通过全参数反向传播优化神经网络表征，具备完全自适应的字典调整灵活性，但训练耗时动辄数分钟且极度依赖学习率等超参数；RaNNDy 冻结隐藏层、解析求解输出层，计算耗时仅为几分之一秒，在绝大多数物理基准上保持了与 VAMPnets 相当的谱逼近精度。
- **vs EDMD / kEDMD**: 经典 EDMD 依赖人工指定的简单单项式或高斯核字典，基函数选择高度依赖先验知识且容易维度爆炸；RaNNDy 利用非线性激活函数的随机神经网络隐层天然生成具备普适逼近能力的自适应混合基，极大拓展了基底的几何表达丰富度。
- **vs 储层计算 (Reservoir Computing)**: 储层计算通过循环动力学系统构建随机时序特征基底；RaNNDy 则专注于静态映射配合严格的算子变分原理与广义特征值封闭解，不仅数学物理形式更加简洁，而且可无缝扩展至量子薛定谔算子及不可逆系统的变分奇异值分解。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ (巧妙结合随机特征网络与变分算子理论，导出全解析闭式本征解)
- 实验充分度: ⭐⭐⭐⭐⭐ (覆盖过阻尼朗之万方程、2D多势阱、量子谐振子、真实蛋白质折叠及不可逆喷流系统)
- 写作质量: ⭐⭐⭐⭐⭐ (数学推导严密清晰，问题表述从自伴到非自伴层层推进)
- 价值: ⭐⭐⭐⭐⭐ (为复杂动力系统宏观行为提取与快慢时间尺度分析提供了极快且实用的工业/科研级替代工具)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Deep Learning for Subspace Regression](../../ICLR2026/physics/deep_learning_for_subspace_regression.md)
- [\[ICLR 2026\] Advancing Universal Deep Learning for Electronic-Structure Hamiltonian Prediction of Materials](../../ICLR2026/physics/advancing_universal_deep_learning_for_electronic-structure_hamiltonian_predictio.md)
- [\[ICML 2026\] Quantum latent distributions in deep generative models](../../ICML2026/physics/quantum_latent_distributions_in_deep_generative_models.md)
- [\[NeurIPS 2025\] Toward Complete Merger Identification at Cosmic Noon with Deep Learning](../../NeurIPS2025/physics/toward_complete_merger_identification_at_cosmic_noon_with_deep_learning.md)
- [\[ICML 2025\] Rethink the Role of Deep Learning towards Large-scale Quantum Systems](../../ICML2025/physics/rethink_the_role_of_deep_learning_towards_large-scale_quantum_systems.md)

</div>

<!-- RELATED:END -->
