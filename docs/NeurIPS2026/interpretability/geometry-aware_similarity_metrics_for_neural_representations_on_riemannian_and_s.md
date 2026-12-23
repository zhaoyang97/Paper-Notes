---
title: >-
  [论文解读] Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds
distinctions: [Best Paper, Oral]
description: >-
  [NeurIPS 2026][可解释性][神经网络表示相似度] 本文提出度规相似度分析（Metric Similarity Analysis, MSA），在流形假设下借助拉回度规、Fisher-Rao 信息度规与广义特征值谱比率比较神经表征的内蕴几何，在静态前馈网络、非线性动力系统与扩散模型上有效解耦真实计算机制与外在嵌入伪影。
tags:
  - "NeurIPS 2026"
  - "可解释性"
  - "神经网络表示相似度"
  - "黎曼几何"
  - "内蕴几何"
  - "拉回度规"
  - "谱比率"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/interpretability/geometry-aware_similarity_metrics_for_neural_representations_on_riemannian_and_s/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/interpretability/geometry-aware_similarity_metrics_for_neural_representations_on_riemannian_and_s/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds

**会议**: NeurIPS 2026  
**arXiv**: [2603.28764](https://arxiv.org/abs/2603.28764)  
**OpenReview**: [https://openreview.net/forum?id=evbVz4WWXN](https://openreview.net/forum?id=evbVz4WWXN)  
**论文**: [https://arxiv.org/abs/2603.28764](https://arxiv.org/abs/2603.28764)  
**领域**: 可解释性  
**关键词**: 神经网络表示相似度, 黎曼几何, 内蕴几何, 拉回度规, 谱比率  
**网页版**: [https://papernotes.org/NeurIPS2026/interpretability/geometry-aware_similarity_metrics_for_neural_representations_on_riemannian_and_s/](https://papernotes.org/NeurIPS2026/interpretability/geometry-aware_similarity_metrics_for_neural_representations_on_riemannian_and_s/)  

## 一句话总结
本文提出度规相似度分析（Metric Similarity Analysis, MSA），通过拉回度规、Fisher-Rao 信息度规与广义特征值谱比率直接度量神经表征的内蕴几何，在 Rich/Lazy 前馈网络、RNN/SSM 动力系统及 StableDiffusionXL 扩散模型上准确区分了现有外在相似度方法容易混淆的底层计算机制。

## 研究背景与动机
在机械可解释性研究中，比较不同神经网络隐藏层表征的相似度是揭示模型内部计算机制的核心手段。即便两个网络在任务准确率上相近，初始化方差、架构差异或学习范式（如 Rich 特征学习与 Lazy 核机制）的微小变化仍可能导致截然不同的内部表征几何，进而深刻影响泛化能力。为此，研究者广泛使用线性回归、Procrustes 分析、居中核对齐（CKA）、典型相关分析（CCA）及表征相似性分析（RSA）等度量，它们通常在有限输入样本上提取激活点云，并在高维状态空间中通过旋转对齐或相关性比较点云的几何形状。

然而，这类方法只盯着表征在环境状态空间中的外在嵌入几何（Extrinsic Geometry），未能显式利用「流形假设」——即输入数据位于低维流形之上，而神经网络逐层或随时间对该流形实施光滑扭曲。外在嵌入与流形本身的内蕴几何（Intrinsic Geometry）可能存在剧烈背离：例如，一块二维平面被平铺嵌入与被卷成瑞士卷后，流形表面所有局部夹角和测地距离完全一致，但 Procrustes 和 RSA 会给出极高的相异度；反过来，两种采用不同计算策略的网络，其激活点云在状态空间中的全局包络可能极为相似，导致外在度量误判为高度一致，却掩盖了流形局部拉伸与扭曲方式的根本差异。

要摆脱状态空间嵌入方式与有限样本点云的干扰，就必须转向直接比较网络作为流形映射所诱导的内蕴几何。**核心 idea：利用微分几何中的拉回度规（及其在概率生成模型中对应的 Fisher-Rao 信息度规）精确刻画网络在输入或条件流形各点处的局部几何形变，并在对称正定矩阵锥上提出有界的广义特征值谱比率伪距离，经全流形体积积分构造出同时满足状态空间旋转不变性与局部坐标不变性的内蕴相似度度量框架 MSA。**

## 方法详解

### 整体框架
MSA 将神经网络视为把 $m$ 维输入流形 $\mathcal{M}$ 光滑映射到隐藏层激活空间的几何变换 $\mathcal{M} \xrightarrow{\psi} \mathbb{R}^{n_{\mathrm{in}}} \xrightarrow{\varphi} \mathbb{R}^{n} \xrightarrow{\zeta} \mathbb{R}^{n_{\mathrm{out}}}$，不再对离散样本点云做外在对齐，而是直接比较两个网络在同一流形上诱导的黎曼度规张量场。整体流程依次包含四个核心环节：对静态前馈网络先执行**局部拉回度规构建**，对时序网络与概率生成模型则通过**动力与统计流形拓展**得到对应的时空拉回度规或 Fisher-Rao 信息度规；随后用**广义特征值谱比率**逐点衡量两个对称正定（SPD）度规矩阵的局部差异；最后通过**全流形积分与不变性**机制在流形体积形式下完成归一化聚合，输出取值于 $[0, 1]$ 的内蕴几何相似度 $1 - d_{\mathrm{MSA}}$。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入流形 M<br/>数据或条件参数流形"] -->|静态前馈网络| B["局部拉回度规构建<br/>推前雅可比诱导 G(p)"]
    A -->|动力与概率模型| C["动力与统计流形拓展<br/>时空拉回 / Fisher-Rao"]
    B --> D["广义特征值谱比率<br/>极值特征值比得 d_SR"]
    C --> D
    D --> E["全流形积分与不变性<br/>体积归一化与双重不变"]
    E --> F["输出内蕴相似度<br/>1 - d_MSA 取值 [0, 1]"]
```

### 关键设计

**1. 局部拉回度规构建：用推前雅可比剥离外在嵌入并刻画内蕴形变**

传统点云度量将隐藏层激活当作欧氏空间中的离散坐标集合，因此无法区分真正的流形形变与环境空间的弯曲折叠。MSA 改用微分几何中的拉回度规（Pullback Metric）刻画函数 $\varphi \circ \psi$ 的内蕴几何：在流形任意点 $p \in \mathcal{M}$ 处，推前映射 $(\varphi \circ \psi)_*$ 将切空间 $T_p\mathcal{M}$ 中的切向量映至隐藏层状态空间 $\mathbb{R}^n$，再借用隐藏层的标准欧氏内积定义回切空间 $T_p\mathcal{M}$ 上的内积。这样一来，输入流形便直接继承了其在隐藏层像集上的全部内蕴长度与夹角结构，彻底剥离了外在嵌入形态。

在局部坐标系下，推前映射由复合映射 $\varphi \circ \psi$ 在 $p$ 点的雅可比矩阵 $J(p) \in \mathbb{R}^{n \times m}$ 表示，局部拉回度规写成如下 $m \times m$ 矩阵：

$$G(p) = J(p)^\top J(p) \in \mathbb{R}^{m \times m}$$

只要推前映射是单射（即表征流形构成浸入，immersion），$G(p)$ 就严格是对称正定（SPD）矩阵。该矩阵完整编码了隐藏层在点 $p$ 处沿不同切向的局部拉伸、压缩与剪切特性，使得比较两个网络 $\varphi^1$ 与 $\varphi^2$ 的计算机制转化为在同一流形上逐点比较它们的 SPD 度规场 $G^{\varphi^1}(p)$ 与 $G^{\varphi^2}(p)$。

**2. 动力与统计流形拓展：统一覆盖时序动力系统与概率扩散模型**

仅定义静态输入流形上的确定性拉回度规，尚不足以分析随时间演化的循环动力学或输出概率分布的生成模型。针对非线性动力系统（如 RNN 与 SSM），作者将时间 $t$ 显式并入坐标体系，把二维输入流形（如工作记忆任务中的二维环面 $\mathcal{M} = \mathbb{T}^2 = \mathbb{S}^1 \times \mathbb{S}^1$）扩展为三维输入-时间流形 $\mathcal{M}'$，并构造相应的 $3 \times 3$ 拉回度规。这种处理让 MSA 得以在同一个几何框架内同时比较空间表征与时间流形扭曲，既能跨模型架构对比，也能在单一模型内部比较不同时间点 $t$ 与 $t'$ 的动态几何变化。

针对概率生成模型与潜空间扩散模型，作者将 $\mathcal{M}$ 推广为由控制变量 $\boldsymbol{\pi} \in \mathcal{M}$（如文本条件嵌入）参数化的统计流形，每个点对应一个生成概率密度 $p_{\boldsymbol{\pi}}(\mathbf{x})$。对固定样本 $\mathbf{x}$，对数似然映射 $\boldsymbol{\pi} \mapsto \log p_{\boldsymbol{\pi}}(\mathbf{x})$ 的局部拉回度规为 $J_p(\boldsymbol{\pi})^\top J_p(\boldsymbol{\pi})$（其中 $J_p(\boldsymbol{\pi}) = (\nabla_{\boldsymbol{\pi}} \log p_{\boldsymbol{\pi}}(\mathbf{x}))^\top$）；再对样本分布 $\mathbf{x} \sim p_{\boldsymbol{\pi}}$ 取期望，便自然恢复出信息几何中的 Fisher-Rao 度规（Fisher 信息矩阵）：

$$F(\boldsymbol{\pi}) = \mathbb{E}_{\mathbf{x} \sim p_{\boldsymbol{\pi}}}\left[\nabla_{\boldsymbol{\pi}} \log p_{\boldsymbol{\pi}}(\mathbf{x}) \otimes \nabla_{\boldsymbol{\pi}} \log p_{\boldsymbol{\pi}}(\mathbf{x})\right] \in \mathbb{R}^{m \times m}$$

由于 $F(\boldsymbol{\pi})$ 同样是 SPD 矩阵，后续的谱比率比较与流形积分无需任何改动即可直接用于刻画扩散模型反向 SDE 概率流的信息几何演化。

**3. 广义特征值谱比率：在 SPD 矩阵锥上构造有界伪距离**

要逐点量化两个 SPD 度规矩阵 $G, G' \in \mathbb{R}^{m \times m}$ 的差异，经典的仿射不变黎曼度规（AIRM）虽具备优良几何性质，但其取值无界，不易直接转化为归一化的表征相似度。为此，作者基于广义特征值方程 $G\mathbf{v}_i = \lambda_i G'\mathbf{v}_i$（将正特征值按降序排列为 $\lambda_1 \ge \dots \ge \lambda_m > 0$），提出谱比率（Spectral Ratio, SR）伪距离：

$$d_{\mathrm{SR}}(G, G') = 1 - \sqrt{\frac{\lambda_m}{\lambda_1}} \in [0, 1]$$

直观上，$\lambda_m / \lambda_1$ 衡量了两个度规在所有切方向上相对拉伸比例的各向异性程度：若两者相等或仅相差全局标量缩放，则 $\lambda_m = \lambda_1$，距离为 $0$、对应相似度 $1 - d_{\mathrm{SR}} = 1$；若两者秩不匹配，则相似度退化为 $0$。论文在附录 A1 中借助左乘 $(G')^{-1}$ 的广义特征值不变性与 Rayleigh 商上下界，严格证明了 $d_{\mathrm{SR}}$ 满足分离性、对称性与三角不等式（Proposition 2.2），因此是 SPD 矩阵锥上合法且天然有界的伪距离（同时也指出，框架本身也兼容替换为 AIRM 等一般仿射不变距离）。

**4. 全流形积分与不变性：全局归一化并严格保证旋转与坐标不变**

将局部谱比率沿输入流形 $\mathcal{M}$ 依参考度规 $g$ 诱导的体积形式 $\mathrm{dvol}_g$ 进行积分，并用流形总体积 $\mathrm{Vol}_g(\mathcal{M})$ 归一化，即可得到两个网络表征之间的全局 MSA 距离：

$$d_{\mathrm{MSA}}(\varphi^1, \varphi^2) = \frac{1}{\mathrm{Vol}_g(\mathcal{M})} \int_{\mathcal{M}} d_{\mathrm{SR}}\!\left(G_p^{\varphi^1}, G_p^{\varphi^2}\right) \mathrm{dvol}_g(p)$$

相应地，$1 - d_{\mathrm{MSA}}(\varphi^1, \varphi^2) \in [0, 1]$ 定义了全局内蕴相似度。由积分线性性与逐点 $d_{\mathrm{SR}}$ 的伪距离公理可直接推知，$d_{\mathrm{MSA}}$ 在黎曼度规空间上同样满足分离性、对称性与三角不等式（Proposition 2.4）。MSA 作为纯后验分析工具不引入额外训练损失；在多模型或跨时间点对比时，对两两 MSA 距离矩阵做双中心化特征分解（即基于 MSA 距离的多维尺度分析 MDS），还可直接可视化表征几何的层级结构与演化轨迹。

更关键的是，论文在第 4 节严格证明了 MSA 的两项核心不变性：其一为**状态空间旋转不变性**（Proposition 4.1），即使两网络隐藏层维度 $n_1 \neq n_2$，各自施加任意正交变换 $Q_i \in O(n_i)$（乃至更一般的逐点欧氏等距变换）后，因 $Q_i^\top Q_i = I$ 使拉回度规保持不变，故 $d_{\mathrm{MSA}}(Q_1 \circ \varphi^1, Q_2 \circ \varphi^2) = d_{\mathrm{MSA}}(\varphi^1, \varphi^2)$；其二为**流形局部坐标不变性**（Proposition 4.2），在任意两个光滑图卡 $(U_j, \phi_j)$ 与 $(U_k, \phi_k)$ 间做微分同胚坐标变换 $f$ 时，虽然拉回度规本身会按 $\tilde{G}^{\varphi^i} = J_{kj}^\top G^{\varphi^i} J_{kj}$ 改变，但在广义特征值方程中可逆转置雅可比 $J_{kj}^\top$ 在等式两侧相消，所有广义特征值保持严格不变，从而保证 $d_{\mathrm{MSA}}(\varphi^1 \circ \psi \circ f, \varphi^2 \circ \psi \circ f) = d_{\mathrm{MSA}}(\varphi^1, \varphi^2)$，确保度量真正刻画无坐标依赖的内蕴几何。

## 实验关键数据

原文第 3 节的所有数值实验均以相似度热力图、MDS 低维嵌入图和柱状对比图呈现（Figs. 5–8），**未提供精确数值表格**。下面两张表严格基于原文文字与图注忠实整理三类实验配置及各相似度方法在关键诊断场景下的实证表现，不编造原文未给出的小数数值。

### 主实验

| 实验场景 | 输入/参数流形与度规 | 对比模型与训练设定 | 对比基线 | 核心实验结论（原文图示） |
|---|---|---|---|---|
| **Rich vs. Lazy 学习机制**（Figs. 5–6） | 二维方形平面流形 $\mathcal{M} = [-1, 1]^2$；确定性 $2 \times 2$ 拉回度规 | 单隐藏层 $\tanh$ MLP（$\mathbf{z}=\tanh(W_1\mathbf{x}),\,\mathbf{y}=W_2\mathbf{z}$），交叉熵分类按极角 $\theta=\mathrm{atan2}(\mathbf{x})$ 划分的 $k \in \{2, 5\}$ 个扇区类别；小方差初始化（Rich）vs. 大方差初始化（Lazy），并跨种子与未训练模型做层级对照 | Procrustes、RSA/CKA（均值中心化等价，Williams 2024）、CCA | PCA 外在点云看似高度相似，但拉回度规测地网格显著不同（Fig. 5b,c）；Procrustes 误判 Rich 与 Lazy 几乎完全一致，而 MSA 清晰区分二者并准确还原跨种子→学习范式→任务类别→未训练的层级结构（Figs. 5d, 6a,b） |
| **非线性动力系统工作记忆**（Fig. 7） | 二维输入环面 $\mathcal{M} = \mathbb{T}^2 = \mathbb{S}^1 \times \mathbb{S}^1$（编码双角度 $\theta_1, \theta_2$），并入时间坐标扩为三维输入-时间流形 $\mathcal{M}'$；$3 \times 3$ 拉回度规 | 可变延时序列工作记忆任务（3 维输入含 $\cos/\sin$ 角度脉冲与 Go 信号）；对比高斯初始化 Vanilla RNN 与两块 $\tanh$ 串联、HiPPO-LegS 确定性初始化的结构化 SSM（均含训练与未训练及多种子） | RSA（仅几何）、DSA（仅动力学） | MSA 按架构聚合同类多种子且清晰区分训练/未训练状态，MDS 嵌入忠实反映架构与训练双维超参（Fig. 7c,d）；MSA 随架构和训练阶段同步变化，而 RSA 无法区分训练态与未训练态 SSM，DSA 灵敏度更弱；模型内跨时间点 MSA 揭示仅 RNN 在延时期保持高自相似性（Fig. 7e,f） |
| **大规模文本到图像扩散模型**（Fig. 8） | 由 4 个基文本嵌入双线性插值构成的二维条件统计流形 $\mathcal{M}$；Fisher-Rao 信息度规 $F(\boldsymbol{\pi})$ | StableDiffusionXL 反向 SDE 潜空间扩散动力学（VAE 解码至图像空间）；分析扩散时间步两两演化，并对比不同无分类器引导（CFG）强度 $\gamma$ 与无引导基线（$\gamma = 1$） | 自身跨时间点对比及与无引导基线（$\gamma = 1$）对照 | 跨时间点 MSA 热力图与 MDS 轨迹揭示扩散流中信息几何的动态演变（Fig. 8d,e）；无引导（$\gamma = 1$）会导致潜空间几何塌缩，且当 $\gamma$ 超过某一阈值后（尤其临近 $t=0$）流形几何反而重新向无引导模型靠拢，提示存在使信息几何差异最大的最优引导区间（Fig. 8f） |

### 对比与层级分析

下表汇总了原文 Figs. 5–7 中 MSA 与现有主流方法（Procrustes、RSA/CKA、CCA、DSA；注：原文 Fig. 6 指出在均值中心化条件下 RSA 与 CKA 数学等价，见 Williams 2024）在五大核心诊断对比中的定性与边界行为（`—` 表示原文未在该诊断场景展示对应基线）。

| 诊断对比场景 | 真实计算机制关系 | Procrustes | RSA / CKA | CCA | DSA | MSA（本文） |
|---|---|---|---|---|---|---|
| **同范式 / 同架构跨随机种子**（如 Rich S1 vs. Rich S2；同架构 RNN 或 SSM 多种子；Figs. 5d, 6a, 7c） | 相同任务与计算机制，仅随机初始化种子不同 | 给出高相似度，但与 Rich vs. Lazy 几乎无区分度 | 在前馈网络中无法清晰捕获层级结构；在动力系统中可区分同架构与异架构 | 未能捕获跨超参层级结构（Fig. 6a） | 比 RSA 更不敏感，难以拉开模型间差异（Fig. 7e） | 给出相对高相似度，且能将相同架构的不同种子紧密聚类 |
| **Rich vs. Lazy 学习范式切换**（同 2D 输入与分类任务；Figs. 5d, 6a） | 截然不同的学习机制（结构化特征学习 vs. 过拟合核机制） | 报告**接近完美**的伪高相似度，无法区分二者 | 无法区分 Rich、Lazy 乃至未训练模型 | 未能按超参层级清晰解耦 | — | 相比同范式跨种子给出明显**低相似度**，准确解耦两种计算策略 |
| **任务类别数变化**（2 类 vs. 5 类扇区分类；Fig. 6a,b） | 决策流形拓扑与任务计算结构根本不同 | — | 报告**中等程度**的虚高相似度 | 报告**中等程度**的虚高相似度 | — | 报告**零相似度**，准确反映任务机制差异 |
| **训练模型 vs. 未训练模型**（MLP 对照；Fig. 6a） | 已学习任务表示 vs. 随机初始化基线 | — | 报告**中等程度**的虚高相似度，甚至无法与 Rich/Lazy 区分 | 报告**中等程度**的虚高相似度 | — | 报告**零相似度**，严格排除了随机表征的伪相关 |
| **训练态 RNN vs. 训练/未训练 SSM**（序列工作记忆；Fig. 7c–e） | 不同动力机制（连续吸引子 vs. 偏向非正规旋转动力学）及不同训练阶段 | — | 能分开两种已训练架构，但对训练阶段不敏感：**训练 RNN vs. 未训练 SSM 与训练 RNN vs. 训练 SSM 得分相同** | — | 比 RSA **更不敏感**，难以拉开模型差异 | 相似度同时随**架构差异与训练阶段**单调合理变化 |

### 关键发现
- **外在相似性陷阱与层级分辨力**：在 Rich 与 Lazy MLP 实验中，PCA 状态空间可视化显示两类网络的外在激活包络十分相近（Fig. 5b），诱使 Procrustes 给出近乎完美的相似度，RSA 则连 Rich、Lazy 与未训练模型都混为一谈；而拉回度规下的测地网格暴露了内蕴几何的实质分歧（Fig. 5c），使 MSA 成为唯一能随「种子 → 学习范式 → 任务类别 → 未训练」层级平滑递减、并在极端差异对（训练 vs. 未训练、2 类 vs. 5 类）上准确归零的度量（Figs. 5d, 6a,b）。
- **时序工作记忆中的吸引子与非正规动力学分化**：把时间作为第三维坐标构造三维流形 $\mathcal{M}'$ 后，MSA 不仅在跨模型对比上同时超越仅看几何的 RSA 与仅看动力学的 DSA（Fig. 7e），还通过模型内跨时间点分析发现**只有 RNN 在整个延时期维持高度自相似的内蕴几何**，而 SSM 的几何随时间发生偏移（Fig. 7f），印证了块状结构偏置下的非正规旋转动力学可能因剪切效应扭曲表征几何。
- **扩散模型 CFG 引导的非单调几何效应**：在 StableDiffusionXL 的二维文本嵌入统计流形上，无引导（$\gamma = 1$）出现潜空间几何塌缩；随引导强度 $\gamma$ 增大，模型与无引导基线的 MSA 距离先拉大，但在超过某一 $\gamma$ 后（尤其在临近生成终点 $t = 0$ 时）信息几何反而再度靠近无引导模型（Fig. 8f）。这一非单调现象提示存在信息几何分化最充分的最优 $\gamma$ 区间，为理解 CFG 在图像多样性与提示对齐之间的权衡提供了几何视角。
- **MDS 低维嵌入的可解释可视化**：对两两 MSA 距离矩阵做双中心化特征分解得到的 MDS 嵌入，在动力系统中清晰分离出架构与训练阶段簇结构（Fig. 7d），在扩散模型中刻画出反向扩散过程连续的信息几何演化路径（Fig. 8e），证明 MSA 不仅可输出标量分数，还适合作为全局结构探索工具。

## 亮点与洞察
- **从离散点云外在对齐跃迁到连续流形内蕴度规比较**：MSA 不再把隐藏层激活看作欧氏空间中的有限样本集合，而是把神经网络视作作用于低维流形的微分映射，直接比较其诱导的黎曼度规张量场。这一视角转变从根源上消除了瑞士卷式弯曲嵌入和环境空间坐标旋转带来的失真，让微细却决定计算机制的几何差异浮出水面。
- **以广义特征值谱比率构建有界、免矩阵对数的 SPD 伪距离**：在 SPD 矩阵锥上，作者没有直接沿用无界的经典 AIRM，而是利用最大与最小广义特征值之比构造出天然落在 $[0, 1]$ 的伪距离 $d_{\mathrm{SR}}$。它既严格满足距离三公理、具备清晰的各向异性拉伸几何意义，又凭借广义特征值方程对可逆左乘的相抵性自动确保了局部坐标变换不变性。
- **单一几何框架贯通静态网络、非线性动力系统与扩散生成模型**：通过将时间吸收为流形坐标、以及将确定性拉回度规推广为对数似然拉回的期望（即 Fisher-Rao 信息度规），同一套 MSA 公式无须魔改即可分析前馈 MLP、RNN/SSM 连续动力流乃至 StableDiffusionXL 这类大规模潜空间扩散模型，为跨范式可解释性提供了统一语言。

## 局限与展望
- **依赖显式或稠密采样的输入流形表征**：MSA 需要已知输入流形的参数化结构，或在数据足够稠密时先用参数化流形学习模型拟合数据流形。对于流形未知且样本稀疏的场景（例如部分神经科学实验记录），Procrustes 和 CCA 等基于采样的度量仍具优势；作者指出，引入面向数据采样过程的概率模型是将其拓展到低样本场景的自然方向。
- **未刻画下游读取层与解码器零空间的影响**：MSA 孤立地评估单个隐藏层的内蕴几何，并不感知后续网络层或最终解码器如何使用（或忽略）这些几何特征。当下游解码器秩亏或维度较低时，MSA 检出的部分几何差异可能恰好落在解码器零空间中、对最终输出并无影响；相比之下，部分形状度量已建立与线性解码能力的理论联系（Harvey et al., 2024），未来需将内蕴几何与下游解码分析相结合。
- **当前分析仍属相关性而非因果性结论**：与绝大多数表征相似度度量一样，MSA 本身只提供解读神经计算的几何显微镜，并不能直接给出因果机制证明。不过作者展望，结合 MSA 识别不同解空间的能力（参考 Qian & Pehlevan, 2025），未来有望进一步主动调控网络的表征几何，以设计性能更强或鲁棒性更高的模型。

## 相关工作与启发
- **vs Procrustes / CKA / RSA / CCA**：这些主流度量先在有限输入上采样激活点云，再在环境状态空间中比较点云的外在嵌入几何，极易被环境弯曲或全局包络主导（如误判 Rich 与 Lazy 高度相似、对训练与未训练模型给出中等相似度）；MSA 不做点云采样，直接对函数诱导的内蕴拉回度规求积分距离，对状态空间旋转与流形局部坐标均严格不变，但在稀疏采样且流形未知的数据上不如点云法直接。
- **vs DSA / Koopman 算子与向量场微分同胚对齐**：DSA（Ostrow et al., 2023）、KoopSTD 与 Dform 等方法专门面向动力系统，通过对齐 Koopman 模态或学习向量场间的微分同胚来比较动力学；MSA 虽非专为动力学定制，却通过将时间并入输入流形实现了几何与动力学的联合对比，在工作记忆实验中展现出比 DSA 更高的敏感度，且支持跨模型类别统一分析。
- **vs 其他黎曼几何与信息几何表征分析**：既有工作将 AIRM 用于比较表征协方差矩阵的 RSA 变体（Shahbazi et al., 2021），或利用信息几何在模型输出预测空间比较概率模型（Mao et al., 2024）；MSA 是首个在**隐藏层表征流形**上定义严格黎曼内蕴相似度度量、并提出有界谱比率伪距离的框架（同时自然兼容替换为 AIRM）。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在流形假设下将拉回度规、Fisher-Rao 信息度规与有界广义特征值谱比率结合为严格满足距离公理与双重不变性的内蕴表征相似度框架。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 Rich/Lazy 前馈机制、RNN/SSM 连续动力系统及 StableDiffusionXL 大规模扩散模型三类迥异范式，但原文仅以可视化图示呈现结果、缺乏数值汇总表且未评测自然高维非参数数据流形。
- 写作质量: ⭐⭐⭐⭐⭐ 从瑞士卷几何直觉到严密的伪距离与不变性证明逻辑丝滑，概念辨析清晰，理论与三类实证环环相扣。
- 价值: ⭐⭐⭐⭐⭐ 为机械可解释性提供了超越外在点云对齐的新几何范式，对深度学习表征分析、计算神经科学与生成模型诊断均具长远启发。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Geometry-Aware Similarity Metrics for Neural Representations on Riemannian Manifolds](https://papernotes.org/NeurIPS2026/interpretability/geometry_aware_similarity_metrics_for_neural_representations_on_riemannian_and_s/)
- [\[NeurIPS 2026\] Positional versus Symbolic Attention Heads: Learning Dynamics, RoPE Geometry, and Length Generalization](https://papernotes.org/NeurIPS2026/interpretability/positional_versus_symbolic_attention_heads_learning_dynamics_rope_geometry_and_l/)
- [\[NeurIPS 2026\] Improving LLM Final Representations with Inter-Layer Geometry](https://papernotes.org/NeurIPS2026/interpretability/improving_llm_final_representations_with_inter_layer_geometry/)
- [\[NeurIPS 2026\] Concept Frustration: Aligning Human Concepts and Machine Representations](https://papernotes.org/NeurIPS2026/interpretability/concept_frustration_aligning_human_concepts_and_machine_representations/)
- [\[ICLR 2026\] On The Geometry and Topology of Representations: the Manifolds of Modular Addition](../../ICLR2026/interpretability/on_the_geometry_and_topology_of_representations_the_manifolds_of_modular_additio.md)

</div>

<!-- RELATED:END -->
