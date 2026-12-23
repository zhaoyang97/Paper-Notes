---
title: >-
  [论文解读] Identifiability Guarantees for Drivers and Dynamics of Delayed Physical Systems
description: >-
  [ICLR 2027][物理/科学计算][随机时滞微分方程] 本文提出基于松弛 $L_0$ 输入门控的神经时滞微分方程方法 $L_0$-NDDE，在较宽松的物理正则与遍历性假设下，从总体和有限样本两个层面首次证明了随机时滞微分方程（SDDE）瞬时与时滞结构驱动因子及漂移项的可辨识性，并在 CausalDynamics 因果结构发现（SHD/AUROC/AUPRC 平均排名均居第一）与 40 个 Dysts 混沌系统长期统计重构上优于现有特征选择与因果发现方法。
tags:
  - "ICLR 2027"
  - "物理/科学计算"
  - "随机时滞微分方程"
  - "可辨识性"
  - "$L_0$ 正则化"
  - "神经微分方程"
  - "混沌动力系统"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/physics/identifiability_guarantees_for_drivers_and_dynamics_of_delayed_physical_systems/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/physics/identifiability_guarantees_for_drivers_and_dynamics_of_delayed_physical_systems/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Identifiability Guarantees for Drivers and Dynamics of Delayed Physical Systems

**会议**: ICLR 2027  
**arXiv**: [2609.37944](https://arxiv.org/abs/2609.37944)  
**OpenReview**: [https://openreview.net/forum?id=ky1FGkigql](https://openreview.net/forum?id=ky1FGkigql)  
**代码**: [https://anonymous.4open.science/r/ODEDriverIdentifiability-C325/README.md](https://anonymous.4open.science/r/ODEDriverIdentifiability-C325/README.md)  
**领域**: 物理/科学计算  
**关键词**: 随机时滞微分方程, 可辨识性, $L_0$ 正则化, 神经微分方程, 混沌动力系统  
**网页版**: [https://papernotes.org/ICLR2027/physics/identifiability_guarantees_for_drivers_and_dynamics_of_delayed_physical_systems/](https://papernotes.org/ICLR2027/physics/identifiability_guarantees_for_drivers_and_dynamics_of_delayed_physical_systems/)  

## 一句话总结
本文提出基于松弛 $L_0$ 输入门控的神经时滞微分方程方法 $L_0$-NDDE，在较宽松的物理正则与遍历性假设下，从总体和有限样本两个层面首次证明了随机时滞微分方程（SDDE）瞬时与时滞结构驱动因子及漂移项的可辨识性，并在 CausalDynamics 因果结构发现（SHD/AUROC/AUPRC 平均排名均居第一）与 40 个 Dysts 混沌系统长期统计重构上优于现有特征选择与因果发现方法。

## 研究背景与动机
气候系统（如厄尔尼诺-南方涛动 ENSO）、生态演化与神经群体动力学等众多自然物理系统，其状态演化不仅取决于当前时刻，还依赖历史时刻的时滞反馈，形式上需由随机时滞微分方程（SDDE）而非马尔可夫型的随机微分方程（SDE）刻画。这类时滞耦合往往诱发振荡与兼具遍历性（长期统计量与初值无关）和混沌性（微小初值扰动指数发散）的复杂行为。然而，现有科学机器学习方法主要聚焦于无时滞 SDE：神经常微分方程（NODE）及其时滞扩展虽能从观测中拟合局部导数，却往往无法保持混沌系统的长期不变分布，导致长程预测轨迹失真；物理信息神经网络（PINN）与符号回归虽能改善泛化，但分别依赖已知参数化形式或预定义基函数库且计算开销大。

为了同时获得可解释的物理驱动结构与忠实的长期动力学，模型必须保证真实驱动因子与漂移函数可从观测数据中唯一恢复（即可辨识）。现有时间序列因果发现方法（如 PCMCI+、DYNOTEARS、VARLiNGAM、NGC、CUTS+）大多在离散时间框架下建模，常依赖无环性或无瞬时连接等强假设，而连续时间物理系统天然存在双向反馈与瞬时耦合；另一路线是在神经微分方程中引入稀疏正则化以做输入特征选择（如基于自适应组套索 AGL 或 $L_1$ 惩罚的 C-NODE），但已有可辨识性证明仅限于马尔可夫 SDE，且对网络权重施加范数惩罚会抑制网络对复杂非线性漂移的拟合能力，进而在混沌系统长程统计指标上产生明显退化。

本文的切入点在于：如果直接用 $L_0$ 惩罚开关输入特征而不压制神经网络本身的权重，既可在理论上免去 AGL 对初始一致估计量的依赖、并借助段空间（segment space）上的时滞耗散条件将遍历性与指数混合性质推广到非马尔可夫 SDDE，又能在实践中让网络在选定驱动集上充分拟合漂移函数。**核心 idea：提出带 Hard-Concrete 松弛 $L_0$ 门控、梯度标准化与推理期外域线性恢复约束的 $L_0$-NDDE，并系统证明了遍历混沌 SDDE 的强解存在唯一性、总体与有限样本 $L_0$ 精确支撑恢复定理，以及学习系统的条件/构造遍历性保证。**

## 方法详解

### 整体框架
本文建模具有 $q$ 个已知有序时滞 $0 < \tau_1 < \dots < \tau_q$（记最大时滞 $\tau_{\max}=\tau_q$）的 $D$ 维连续时间 SDDE：

$$
dX_t = G(X_t, X_{t-\tau_1}, \dots, X_{t-\tau_q})\,dt + \Sigma\,dW_t,\quad G_j(x_0,\dots,x_q) = f_j(m_j^0 \odot x_0, \dots, m_j^q \odot x_q)
$$

其中 $M \in \{0,1\}^{D \times D \times (q+1)}$ 是刻画瞬时（$a=0$）与各时滞步长（$a=1,\dots,q$）结构驱动关系的二值张量，$f_j$ 为第 $j$ 维的非线性漂移函数，$\Sigma$ 为可逆扩散矩阵。整体流程先对单条离散观测轨迹构造时滞状态并按估计梯度均值和标准差做维度标准化；随后通过松弛 $L_0$ 输入门控矩阵筛选每个目标维度的瞬时与时滞输入，将其送入以 $\tanh$ 为激活函数的轻量 MLP 预测漂移并用欧拉积分拟合状态增量，同时在训练中结合梯度惩罚与热身-固定掩码微调策略；最后在推理阶段于包含训练数据的超立方体外部施加线性恢复力，确保有界网络在长程自回归模拟中满足耗散与遍历稳定性。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["观测轨迹 X_t<br/>构造时滞状态 Z_t"] --> B["梯度标准化与<br/>松弛 L0 输入门控"]
    B --> C["时滞漂移 MLP<br/>欧拉积分预测增量"]
    C --> D["SDDE 总体与有限样本<br/>L0 可辨识性理论"]
    D -->|训练收敛并固定二值掩码| E["推理期外域<br/>线性恢复约束"]
    E --> F["可辨识驱动矩阵 M<br/>与稳定长程轨迹"]
```

### 关键设计

**1. 梯度标准化与松弛 $L_0$ 输入门控：只开关特征而不损伤网络拟合能力**

在混沌动力学重构中，若像 AGL、C-NODE 或 PathReg 那样对神经网络权重施加范数惩罚，会连带压制网络表达能力，导致训练误差偏高、长程吸引子统计量退化；同时，若各状态维度的变化速率差异悬殊，平滑维度容易被模型直接预测为常数均值从而错误关掉所有驱动边。为此，$L_0$-NDDE 首先按各维估计梯度的均值和标准差进行标准化，避免低梯度维度被静默剪枝；其次采用 Louizos 等人的 Hard-Concrete 分布对二值驱动矩阵 $M$ 做连续可微松弛，用低温参数 $\beta=0.33$ 在 $[-0.1, 1.1]$ 上采样并截断至 $[0,1]$（使绝大多数采样直接落到精确的 0 或 1），在推理阶段以 0.5 阈值固化为硬二值掩码。

这种设计将“结构稀疏选择”与“非线性漂移拟合”彻底解耦：$L_0$ 惩罚只作用于门控 logits，不施加权重衰减，因此被选中的驱动变量输入轻量 $\tanh$-MLP 后可以无阻力地高精度逼近真实非线性漂移；而在训练中额外引入梯度惩罚（gradient penalty）约束网络 Lipschitz 常数，既呼应理论中的正则假设，又有效抑制了低样本下对伪相关边的过拟合。

**2. SDDE 总体与有限样本 $L_0$ 可辨识性理论：在宽松物理假设下保证精确支撑恢复**

已有神经图形模型的可辨识性证明仅适用于马尔可夫 SDE，无法处理依赖历史路径段的非马尔可夫 SDDE。本文通过在历史段空间 $\mathcal{C} = C([-\tau_{\max}, 0]; \mathbb{R}^D)$ 上引入段过程 $X_t^{\mathrm{seg}}$ 将系统转化为无限维马尔可夫过程，并仅施加局部 Lipschitz、径向 Khasminskii 防爆条件、非退化可逆噪声与有限能量等宽松物理假设，先用步进法（method of steps）证明 SDDE 存在全局唯一不爆炸强解，再利用 Cameron-Martin 空间控制论证证明联合占据测度 $\bar{\mu}_T^q$ 在 $\mathbb{R}^{D(q+1)}$ 上具有全支撑。由此在总体层面证明：当每条真实驱动边具有非零信号强度 $s_{\min} = \min_{M_{ij}^a=1}\|G_j - \Pi_{-(i,a)} G_j\|_{L^2(\bar{\mu}_T^q)} > 0$ 且惩罚系数满足 $0 < \lambda < (T-\tau_{\max})s_{\min}^2 / d_{\max}$ 时，最小化 $L_0$ 惩罚风险

$$
J_\lambda(\widetilde{G}, \tilde{M}) = \mathcal{R}_T(\widetilde{G}) + \lambda \sum_{a=0}^q \|\tilde{M}^a\|_0
$$

可唯一恢复真实驱动掩码 $\tilde{M}=M$ 与全局漂移 $\widetilde{G}=G$，无需预先知道图稀疏度，也不像 AGL 那样依赖额外的初始一致估计量。

进一步地，为了从单条有限长离散轨迹给出统计恢复保证，本文提出时滞适配的耗散条件（Assumption 6）：在远场要求当前状态的恢复速率 $\beta_0$ 严格主导所有时滞项的去稳定系数之和 $B = \sum_{a=1}^q(\beta_a+\varepsilon_a) < \beta_0$，而在近场允许任意混沌振荡。在此条件下证明了段过程存在唯一不变概率测度并以指数速率收敛（几何遍历性），进而推导出指数 $\beta$-混合与局部覆盖数下的经验过程一致偏差界 $\varepsilon_n(\delta;\rho,\epsilon)$：只要误差界小于客观间隔 $\gamma(\lambda) = \min\{\lambda, T_\circ s_{\min}^2 - \lambda d_{\max}\}$，最小化欧拉离散经验 $L_0$ 目标就能以至少 $1-\delta$ 的概率实现精确支撑恢复与 $L^2(\mu_\infty^q)$ 漂移逼近。

**3. 推理期外域线性恢复约束：弥合有界网络与无界耗散理论的鸿沟**

理论上的有限样本可辨识性与遍历性定理要求漂移函数在无穷远处满足耗散性（即无界增长的向心恢复力），但实践中采用 $\tanh$ 激活函数且无跳跃连接的 MLP 输出全局有界，既无法在全空间一致逼近无界耗散漂移，也可能导致长程自回归模拟在偶发离群后无法拉回吸引子。为在不限制训练期表达能力的前提下满足理论耗散条件，本文提出推理期外域线性恢复修正：

$$
\widetilde{G}_{\theta, R}(z) = \widetilde{f}_\theta(z) - K \cdot \bigl(u - \Pi_{R, c}(u)\bigr),\quad u = x_0 - c
$$

其中 $\Pi_{R, c}$ 是向以 $c$ 为中心、半边长为 $R$ 的超立方体的投影，$K=\mathrm{diag}(\kappa_1,\dots,\kappa_D)$ 为正对角阻尼矩阵。只要选取足够大的半径 $R$ 覆盖全部训练观测（取 $c=0$），该修正项在数据支撑盒内部恒为零、完全不改变训练学到的动力学，仅当长程模拟轨迹越界时施加线性向心拉力，从而在理论上由构造保证学习系统满足 Assumption 6 并拥有唯一不变测度与几何遍历性（Proposition 2），同时可进一步给出真实与学习不变测度之间的全变差距离上界（Proposition 3）。

### 损失函数 / 训练策略
离散规则采样下的经验优化目标结合欧拉增量均方误差、松弛 $L_0$ 稀疏惩罚与梯度惩罚：对每个批次采样 3 次 Hard-Concrete 掩码求期望以平滑梯度，使用 Adam 优化器（学习率 $10^{-3}$，批大小 128），每个 $f_j$ 为 2 层、每层 8 单元的 $\tanh$ 激活 MLP。训练分阶段进行：先经历无稀疏惩罚的热身阶段（CausalDynamics 中为 100 步；Dysts 上经搜索选为 0 步），再开启 $L_0$ 惩罚直至连续 200 步无下降；在 Dysts 动力学重构基准上，收敛后会固定二值掩码 $\tilde{M}$ 并继续对 MLP 精调 `n_iter_after_convergence` 步（$L_0$-NDDE 为 200 步）以进一步压低漂移拟合误差。全部实验因系统维度低、网络轻量，均在 CPU 上完成。

## 实验关键数据

### 主实验
在 **CausalDynamics 基准**（涵盖 14,000+ 个模拟动力系统，含 Simple 3D 混沌系统、3-10 维 Coupled MLP 系统与 MAOOAM/ENSO 两个气候模型；超参仅在 Lorenz84 上调优后迁移全集）上，$L_0$-NDDE 在 SHD、AUROC 和 AUPRC 三项指标上的平均排名均为全场最佳（表 1）：

| 方法 | Simple Default (SHD / AUROC / AUPRC) | Coupled Default (SHD / AUROC / AUPRC) | Coupled Time-lag (SHD / AUROC / AUPRC) | Climate MAOOAM (SHD / AUROC / AUPRC) | Climate ENSO (SHD / AUROC / AUPRC) | 平均排名 (SHD / AUROC / AUPRC) |
|------|--------------------------------------|---------------------------------------|----------------------------------------|--------------------------------------|------------------------------------|--------------------------------|
| PCMCI+ | 41.04 / .52 / .71 | 224.80 / .67 / .25 | 327.72 / .58 / .24 | 80.00 / .69 / .88 | 529.36 / .57 / .70 | 7.30 / 4.10 / 5.25 |
| F-PCMCI | 35.30 / .51 / .70 | 192.90 / .67 / .27 | 350.61 / .59 / .24 | 130.00 / .50 / .81 | 530.27 / .57 / .70 | 5.80 / 4.80 / 6.05 |
| NGC | 28.91 / .50 / .69 | 840.95 / .50 / .15 | 793.67 / .50 / .20 | 31.00 / .50 / .81 | 337.09 / .50 / .67 | 7.90 / 9.85 / 10.90 |
| AGL | 26.60 / .52 / .71 | 319.04 / .53 / .33 | 315.54 / .52 / .35 | 30.00 / .56 / .86 | 337.09 / .54 / .69 | 5.55 / 5.80 / 4.35 |
| C-NODE ($L_1$) | 24.07 / .64 / .79 | 253.91 / .64 / .43 | 273.57 / .59 / .43 | 42.00 / .88 / .97 | 335.36 / .49 / .66 | 4.50 / 3.45 / 3.35 |
| **$L_0$-NDDE (Ours)** | **26.42 / .64 / .80** | **205.35 / .64 / .43** | **222.34 / .60 / .43** | **40.00 / .86 / .96** | **325.54 / .58 / .75** | **2.50 / 1.75 / 2.10** |

在 **Dysts 混沌动力系统基准**（40 个带精确 Jacobian 的低维混沌系统，5 个用于超参搜索、35 个用于测试；单条 50 Lyapunov 步含噪轨迹训练，3 条 250 Lyapunov 步测试）上，报告各指标的中位数与平均分数排名（表 2）：

| 方法 | NRMSE ↓ (Med. / Rank) | VLPT ↑ (Med. / Rank) | FLEE ↓ (Med. / Rank) | $D_{KY}$ ↓ (Med. / Rank) | LSD ↓ (Med. / Rank) | $D_{stsp}$ ↓ (Med. / Rank) | SHD ↓ (Med. / Rank) |
|------|-----------------------|----------------------|----------------------|--------------------------|---------------------|----------------------------|---------------------|
| AGL | 1.15 / 2.69 | 2.85 / 3.14 | 0.25 / 3.47 | 0.88 / 3.82 | 14.71 / 2.82 | 3e6 / 4.37 | 0.44 / 4.46 |
| PathReg | 1.19 / 2.49 | 4.33 / 3.24 | 0.25 / 3.78 | 0.89 / 3.90 | 16.99 / 3.02 | 3e6 / 4.62 | 0.22 / 2.70 |
| C-NODE | 1.53 / 4.05 | 4.61 / 3.39 | 0.20 / 3.00 | 0.72 / 3.17 | 37.79 / 4.08 | 34.60 / 2.86 | 0.17 / 2.67 |
| NODE | 1.20 / 2.94 | 5.12 / 2.63 | 0.16 / 2.51 | 0.076 / 2.17 | 13.99 / 2.57 | 4.29 / 1.62 | 0.22 / 2.70 |
| **$L_0$-NDDE (Ours)** | **1.19 / 2.83** | **6.54 / 2.60** | **0.16 / 2.25** | **0.075 / 1.94** | **14.75 / 2.50** | **2.50 / 1.54** | **0.11 / 2.45** |

### 消融实验
附录 D.5 对 CausalDynamics 上梯度惩罚（gradient penalty）的作用进行了专项消融（表 5）：

| 配置 | Simple Confounder (SHD / AUROC / AUPRC) | Coupled Default (SHD / AUROC / AUPRC) | Coupled Time-lag (SHD / AUROC / AUPRC) | Climate MAOOAM (SHD / AUROC / AUPRC) | Climate ENSO (SHD / AUROC / AUPRC) | 说明 |
|------|-----------------------------------------|---------------------------------------|----------------------------------------|--------------------------------------|------------------------------------|------|
| Full model ($L_0$-NDDE) | 16.25 / .58 / .66 | 205.35 / .64 / .43 | 222.34 / .60 / .43 | 40.00 / .86 / .96 | 325.54 / .58 / .75 | 完整模型（梯度惩罚系数 100） |
| w/o Gradient Penalty | 18.21 / .58 / .65 | 215.08 / .63 / .42 | 233.58 / .59 / .41 | 49.00 / .85 / .96 | 341.27 / .52 / .68 | 去掉梯度惩罚后绝大多数子集 SHD 上升、ENSO 的 AUROC 下降 0.06 |

### 关键发现
- **解耦稀疏选择与权重拟合是长程物理一致性的关键**：Kendall-$\tau$ 相关性分析（Figure 3）表明，吸引子维数误差 $D_{KY}$、不变分布散度 $D_{stsp}$ 与有效预测时间 VLPT 均与 SHD 和训练 MSE 显著相关。AGL、PathReg 与 C-NODE 因直接惩罚网络权重而抬高了训练误差，导致长期分布严重失真（AGL 和 PathReg 的中位 $D_{stsp}$ 高达 $3\times 10^6$）；无正则的 NODE 虽能压低训练误差却无法识别稀疏驱动（SHD 为 0.22）；$L_0$-NDDE 不惩罚权重、仅开关输入特征，因而同时拿下最低 SHD（0.11）和最优的 6 项排名（含 VLPT 6.54、$D_{KY}$ 0.075、$D_{stsp}$ 2.50）。
- **梯度惩罚在结构发现中有效抑制伪相关**：在 CausalDynamics 的 10 个子集中，加入梯度惩罚使 9 个子集的 SHD 降低（仅 Coupled Noise 略升，144.20 vs 142.67），在气候模型 ENSO 上尤为显著（SHD 从 341.27 降至 325.54，AUROC 从 0.52 提升至 0.58）；但在 Dysts 动力学重构中，超参搜索自动为 $L_0$-NDDE 选择了 0 梯度惩罚，说明追求长程轨迹保真时无需额外压制网络斜率。
- **跨系统超参迁移存在密度偏差**：CausalDynamics 中所有方法仅在 Lorenz84 上调优稀疏系数 $\lambda$，导致 $L_0$-NDDE 在更高维的 Coupled 系统上预测图偏密，部分子集 SHD 高于 RCD/GRaSP 等专门剪枝方法，但排序质量（AUROC/AUPRC）仍整体领先。

## 亮点与洞察
- **完整的非马尔可夫 SDDE 理论链条**：从步进法强解存在唯一性、Cameron-Martin 全支撑引理，到总体 $L_0$ 精确支撑恢复、时滞耗散几何遍历性，最终落到基于指数 $\beta$-混合的有限样本恢复界，把连续时间动力系统理论与统计学习界严谨串通，为时滞物理系统建模奠定了清晰理论基础。
- **“只门控输入、不惩罚权重”的实证洞察**：通过对比 $L_0$-NDDE 与 AGL/C-NODE/PathReg 并做 Kendall-$\tau$ 归因分析，清晰揭示了为什么 $L_1$/组套索类特征选择在混沌系统上会破坏吸引子几何与长期不变测度——权重收缩与高精度非线性漂移拟合存在根本冲突，而硬门控式 $L_0$ 正好绕开了这一矛盾。
- **推理期外域线性恢复力的轻量构造**：不改动训练期任何网络结构与优化目标，仅在训练数据支撑盒外附加线性阻尼项即可严格满足耗散与几何遍历性条件。这一思路可直接迁移到各类基于神经 ODE/SDE 的气候模拟器、流体代理模型或机器人动力学模型中，用于防止长程自回归 rollout 漂移发散。

## 局限与展望
- **优化松弛与理论假设的间隙**：所有可辨识性定理均假设存在能求得非凸组合 $L_0$ 目标全局最优解的优化 oracle，而实际训练依赖 Hard-Concrete 连续松弛与 Adam 局部优化；同时有限样本界 $\varepsilon_n$ 包含 $1/\delta$ 及随观测时长增长的局部包络项，本质上属于定性一致性结论而非紧致样本复杂度界。
- **延迟已知、维度扩展性与确定性漂移限制**：理论与方法假设候选时滞 $\tau_1,\dots,\tau_q$ 已知且位于离散采样网格内，未涉及未知连续时滞的联合学习；驱动矩阵大小随系统维度 $D$ 呈二次增长（$O(D^2(q+1))$），高维物理场需与可辨识降维方法结合；当前学得的漂移是确定性的，尚未对长期自回归中的扩散噪声与认知不确定性进行概率化建模。
- **基准以无时滞 SDE 为主**：作者坦承现有公开综合基准（包括 Dysts 与 CausalDynamics 的大部分子集）主要测试无时滞 SDE/ODE 系统，缺少面向真实高维时滞物理系统的系统性评测，未来构建专门的 SDDE 物理一致性基准是重要方向。

## 相关工作与启发
- **vs AGL (Bellot et al., 2022; Wu et al., 2024)**: Bellot 等人基于自适应组套索证明了马尔可夫 SDE 的局部一致性并由 Wu 等人经验性地推广至 SDDE（无理论保证），但其依赖额外的初始一致估计量且权重惩罚会损害拟合精度；本文采用 $L_0$ 惩罚直接免去初始估计量，将可辨识性与几何遍历性严格扩展至非马尔可夫 SDDE，且在 CausalDynamics 与 Dysts 上全面领先。
- **vs C-NODE (Aliee et al., 2025) & PathReg (Aliee et al., 2022)**: C-NODE 使用 $L_1$ 惩罚约束输入权重，既无正式可辨识性证明，神经网络也可通过放大后续层权重来补偿微小输入权重；PathReg 虽用 $L_0$ 正则化连续深度网络，但稀疏的是输入-输出路径而非输入特征本身，无法直接做驱动因子识别。本文在输入门控层面直接施加 $L_0$，同时实现了驱动识别与高保真动力学重构。
- **vs 离散时间因果发现方法 (PCMCI+, DYNOTEARS, NGC, CUTS+)**: 传统因果发现方法多在离散时间上建模并依赖无环性或无瞬时边等假设，在连续时间反馈混沌系统上常出现退化（如 AUROC 接近 0.50）；本文在连续时间 SDDE 框架下允许瞬时双向耦合与自环，对物理系统假设更宽松。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次建立随机时滞微分方程（SDDE）在总体与有限样本下的 $L_0$ 可辨识性与几何遍历性理论体系，并给出简洁有效的实践方案。
- 实验充分度: ⭐⭐⭐⭐☆ 在 14,000+ 系统的 CausalDynamics 与 40 个 Dysts 混沌系统上评测全面且有统计显著性检验与归因分析，但真实时滞物理基准与高维系统验证仍相对有限。
- 写作质量: ⭐⭐⭐⭐⭐ 理论结构极其清晰（配证明依赖图），假设的物理解释直观到位，理论与实验之间的衔接和局限讨论都非常坦诚。
- 价值: ⭐⭐⭐⭐⭐ 为科学机器学习中“既要可解释因果驱动、又要长程物理统计一致”的核心难题提供了坚实的理论工具与实用基线。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Spectral-Guided Physical Dynamics Distillation](../../ICLR2026/physics/spectral-guided_physical_dynamics_distillation.md)
- [\[ICLR 2026\] RealPDEBench: A Benchmark for Complex Physical Systems with Real-World Data](../../ICLR2026/physics/realpdebench_a_benchmark_for_complex_physical_systems_with_real-world_data.md)
- [\[ICML 2025\] Erwin: A Tree-based Hierarchical Transformer for Large-scale Physical Systems](../../ICML2025/physics/erwin_a_tree-based_hierarchical_transformer_for_large-scale_physical_systems.md)
- [\[ICLR 2027\] Test-Time Forecasting: Recurrent Depth Enables In-Context Dynamics Prediction](test-time_forecasting_recurrent_depth_enables_in-context_dynamics_prediction.md)
- [\[ICLR 2027\] Langevin Flow Maps: Efficient Molecular Dynamics and Transition Path Sampling](langevin_flow_maps_efficient_molecular_dynamics_and_transition_path_sampling.md)

</div>

<!-- RELATED:END -->
