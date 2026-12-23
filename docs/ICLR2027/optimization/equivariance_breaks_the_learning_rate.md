---
title: >-
  [论文解读] Equivariance Breaks the Learning Rate
description: >-
  [ICLR 2027][优化/理论][等变神经网络] 本文揭示了 $O(3)$ 等变线性层中不可约表示（irrep）块在 Adam 优化下存在随模型宽度增长的有效步长失配，并提出不引入额外超参的谱范数与 RMS 块归一化，在不放松等变约束的前提下显著提升 Adam 在分子力场、QM9 与粒子动力学上的性能并缩小与 Muon 的差距。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "等变神经网络"
  - "块归一化"
  - "谱范数"
  - "学习率失配"
  - "矩阵优化器"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/equivariance_breaks_the_learning_rate/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/equivariance_breaks_the_learning_rate/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Equivariance Breaks the Learning Rate

**会议**: ICLR 2027  
**arXiv**: [2609.08381](https://arxiv.org/abs/2609.08381)  
**OpenReview**: [https://openreview.net/forum?id=nWCmIrlhFN](https://openreview.net/forum?id=nWCmIrlhFN)  
**领域**: 优化/理论  
**关键词**: 等变神经网络, 块归一化, 谱范数, 学习率失配, 矩阵优化器  
**网页版**: [https://papernotes.org/ICLR2027/optimization/equivariance_breaks_the_learning_rate/](https://papernotes.org/ICLR2027/optimization/equivariance_breaks_the_learning_rate/)  

## 一句话总结
本文揭示了 $O(3)$ 等变线性层中不可约表示（irrep）块在 Adam 优化下存在随模型宽度增长的有效步长失配，并提出不引入额外超参的谱范数与 RMS 块归一化，在不放松等变约束的前提下显著提升 Adam 在分子力场、QM9 与粒子动力学上的性能并缩小与 Muon 的差距。

## 研究背景与动机
等变神经网络将已知的几何对称性（如三维旋转与反射群 $O(3)$）直接编码进网络结构，在分子性质预测、原子间势能面（interatomic potentials）和物理仿真等科学计算任务中具有极强的归纳偏置。然而，严格的等变约束往往带来不利的损失几何，使模型在训练时难以优化，甚至在规模扩大后落后于约束更弱的模型。过去大多数工作将这一现象归因于“等变性本身难训”，因而通过软先验、渐进松弛或近似等变去修改网络架构，却很少审视优化器与等变参数结构之间的耦合。

近期经验研究表明，以 Muon 为代表的矩阵结构化优化器在等变与几何模型上常常优于长期作为默认选择的 Adam，但这一优势的底层机理尚不清楚。本文拆解 $O(3)$ 等变线性层的参数共享结构后发现，等变层内部存在两个截然不同的优化效应：其一是同一阶数 $l$ 的通道混合矩阵 $W_l$ 会在 $2l+1$ 个分量上共享，导致反向传播对梯度求和，在 SGD 下直接放大高阶块的更新尺度；其二是更隐蔽的矩阵级问题——虽然 Adam 通过逐元素二阶矩自适应基本抵消了 $2l+1$ 的标量梯度放大，但它完全无视 irrep 块的矩阵边界，也不控制整个块的矩阵范数，致使同一层内不同 irrep 块在单一学习率下获得差异巨大的有效步长，且这种失配在受控实验中会随模型宽度不断加剧。

基于这一诊断，本文从优化器视角切入而非放松等变约束，直接回答“让全局学习率显式控制每个 irrep 块的有效步长是否能改善训练”。**核心 idea：保持基础优化器（如 Adam 或 SGD）的矩估计与更新方向不变，在每步更新中将展平参数拆回各自的 irrep 块矩阵，并以单一标量（谱范数或其高阶 Schatten 近似，或更轻量的 RMS 范数）对每个非零块更新做独立归一化，使学习率直接决定各块的有效步长。**

## 方法详解

### 整体框架
本文提出的块归一化（Block Normalization）是一个即插即用的优化器后处理包装层，不改变网络前向计算与严格等变性，也不修改基础优化器的动量或二阶矩更新规则。在每个优化步中，先由基础优化器（Adam 或 SGD）像往常一样计算参数更新，再依据等变线性层的 irrep 指令边界将每个层的展平更新拆分成若干独立的 irrep 块矩阵 $U_l^{(t)}$，随后对每个非零块计算矩阵范数（精确/近似谱范数或 RMS 范数）并用全局学习率 $\eta_t$ 重新缩放，最后拼回参数完成权重更新。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["等变层梯度与优化器状态"] --> B["基础优化器提出更新<br/>Adam 逐元素矩估计 / SGD"]
    B --> C["按 irrep 边界拆分块矩阵<br/>拆出各阶通道混合块"]
    C --> D["块更新范数归一化<br/>谱范数 / Schatten-16 / RMS"]
    D --> E["统一学习率缩放并写回<br/>每块有效步长对齐学习率"]
```

### 关键设计

**1. 按 irrep 边界拆分块矩阵：区分梯度累积缩放与矩阵级步长失配**

在 $O(3)$ 等变网络（如基于 e3nn 的实现）中，特征按不可约表示的阶数 $l$ 与宇称组织，每阶具有 $2l+1$ 个协同变换的分量。根据 Schur 引理，等变线性层只混合相同阶数与宇称的通道，对每阶学习一个通道混合矩阵 $W_l \in \mathbb{R}^{m_l^{\mathrm{out}} \times m_l^{\mathrm{in}}}$，并在所有 $2l+1$ 个分量上共享，展开后的线性算子为块对角矩阵 $\bigoplus_l (W_l \otimes I_{2l+1})$。实际框架常把多个 $W_l$ 展平拼成单一参数向量，使普通优化器看不到块边界。

由于 $W_l$ 共享于 $2l+1$ 个分量，反向传播会把各分量的外积梯度相加。若各分量贡献相近，SGD 的梯度和更新幅度会被放大 $2l+1$ 倍；而在 Adam 中，一阶矩放大 $2l+1$ 倍、二阶矩放大 $(2l+1)^2$ 倍，只要数值稳定项 $\varepsilon$ 可忽略，这一标量倍数在分子分母中近似抵消。但问题并未结束：对任意矩阵范数 $\lVert\cdot\rVert_\star$，更新步长满足 $\lVert \Delta W_l^{(t)} \rVert_\star = \eta_t \lVert U_l^{(t)} \rVert_\star$。Adam 仅逐元素缩放，导致同层不同 irrep 块的提议更新范数相差悬殊；调小学习率以稳住最大更新块会拖慢其他块，调大则令最大块发散。通过解析层的 `instructions` 将展平更新按 `path_shape` 还原为各自矩阵 $U_l^{(t)}$，才使后续按块统一控制步长成为可能。

**2. 块更新范数归一化：谱范数、Schatten-16 近似与 RMS 变体**

拆出各 irrep 块提议更新 $U_l^{(t)}$ 后，本文对每个非零块乘以单一标量，将其范数对齐为当前学习率 $\eta_t$，同时保留更新方向与奇异值之比：

$$
\Delta W_l^{(t)} = -\eta_t \frac{U_l^{(t)}}{\lVert U_l^{(t)} \rVert_\star}, \qquad \star \in \{2, \mathrm{RMS}\}
$$

第一种选择是**谱范数归一化**（$\lVert U \rVert_2 = \sigma_{\max}(U)$），它直接将每个块更新的最大奇异值锁定为 $\eta_t$，从而约束该块更新对输出特征扰动的上界（$\lVert \Delta W_l X_l \rVert_{\mathrm{F}} \le \lVert \Delta W_l \rVert_2 \lVert X_l \rVert_{\mathrm{F}}$）。对小块矩阵（如 NequIP）可在 float64 下直接用精确 SVD 计算；对较宽的矩阵（如 GotenNet），逐块 SVD 开销高达每步 470.2 ms，因此本文改用 Gram 矩阵 $B = U^\top U$（或更小的 $U U^\top$）连续平方两次，得到 Schatten-16 范数作为高效上界近似：

$$
\widehat{\sigma}(U) = \lVert B^4 \rVert_{\mathrm{F}}^{1/8} = \left(\sum_i \sigma_i(U)^{16}\right)^{1/16}
$$

对秩为 $r$ 的矩阵，该近似满足 $\lVert U \rVert_2 \le \widehat{\sigma}(U) \le r^{1/16}\lVert U \rVert_2$，将 GotenNet 单步耗时从 470.2 ms 降至 12.8 ms，与 Muon 的五步 Newton-Schulz 迭代（11.8 ms）相当。

第二种选择是**RMS 归一化**（$\lVert U \rVert_{\mathrm{RMS}} = \lVert U \rVert_{\mathrm{F}} / \sqrt{mn}$），无需计算奇异值，直接把 $m \times n$ 块更新的元素均方根尺度固定为 $\eta_t$，在 GotenNet 上每步仅需 3.3 ms。两者与 Muon 的本质区别在于：Muon 通过极分解（或 Newton-Schulz 近似）把动量矩阵的所有奇异值拉平为 $\eta_t$，从而改变了更新方向；而块归一化只做标量缩放，完全保留基础优化器（如 Adam）给出的奇异值比例与更新方向。这也解释了为什么 RMS 归一化虽未完全拉平谱范数，却依然能显著收缩不同块之间的步长差异。

### 损失函数 / 训练策略
本文不引入任何新的损失项或超参数。所有对比实验统一采用余弦学习率衰减至 0、无 warmup、无 weight decay，并在验证集上挑选学习率、动量/矩系数及最佳检查点。具体任务损失分别为：合成任务、QM9（12 项分子性质联合预测）和带电粒子动力学使用 MSE；rMD17 与 MD22 原子间势能任务采用能量与力联合损失 $\mathrm{MSE}(E) + 10\,\mathrm{MSE}(F)$，其中力通过能量对原子坐标求负梯度获得。

## 实验关键数据

### 主实验
在受控 $SO(3)$ 合成任务中，作者用首步隐藏层块更新最大/最小谱范数之比 $R = \max_b \lVert \Delta W_b^{(t)} \rVert_2 / \min_b \lVert \Delta W_b^{(t)} \rVert_2$ 量化步长失配：在宽度从 16 增至 256 时，等变模型的 $R$ 持续攀升，而隐藏维度匹配的普通稠密 MLP 的 $R$ 几乎保持常数。表 1 显示，随着模型变宽，谱范数块归一化的优势迅速扩大，从宽度 128 起反超 Muon；配合调节后的矩系数后，宽度 256 的测试损失降至 0.121，仅为 Adam（0.230）和 Muon（0.224）的约一半。

| 宽度 ($m$) | Adam | + Spectral | + Transferred Mom. | + Both | Muon |
|-----------|------|------------|--------------------|--------|------|
| 16 | $0.675 \pm 0.021$ | $\underline{0.654 \pm 0.031}$ | $0.705 \pm 0.028$ | $0.674 \pm 0.017$ | $\mathbf{0.634 \pm 0.022}$ |
| 32 | $0.557 \pm 0.022$ | $0.564 \pm 0.031$ | $0.554 \pm 0.019$ | $\underline{0.537 \pm 0.022}$ | $\mathbf{0.513 \pm 0.017}$ |
| 64 | $0.449 \pm 0.014$ | $0.419 \pm 0.019$ | $0.479 \pm 0.031$ | $\mathbf{0.376 \pm 0.017}$ | $\underline{0.394 \pm 0.022}$ |
| 128 | $0.330 \pm 0.017$ | $\underline{0.279 \pm 0.014}$ | $0.399 \pm 0.021$ | $\mathbf{0.225 \pm 0.006}$ | $0.300 \pm 0.018$ |
| 192 | $0.265 \pm 0.019$ | $\underline{0.220 \pm 0.017}$ | $0.257 \pm 0.015$ | $\mathbf{0.156 \pm 0.008}$ | $0.249 \pm 0.009$ |
| 256 | $0.230 \pm 0.008$ | $\underline{0.178 \pm 0.014}$ | $0.220 \pm 0.008$ | $\mathbf{0.121 \pm 0.004}$ | $0.224 \pm 0.010$ |

在真实分子力场预测（rMD17 与 MD22，3 种子测试集力 MAE，单位 kcal/mol/Å，越低越好）中，块归一化在 NequIP 与 GotenNet 两种架构上均稳定优于 Adam，但最优归一化变体随架构反转：NequIP 上 RMS 全面优于 Spectral 并在 MD22 上超过 Muon；GotenNet 上则是 Spectral 普遍优于 RMS，但 Muon 仍保持全面领先。下表汇总关键代表分子结果：

| 模型 / 数据集 | 指标 | Adam | Spectral | RMS | Muon |
|--------------|------|------|----------|-----|------|
| NequIP / rMD17 ethanol | Force MAE ($\downarrow$) | $0.366 \pm 0.006$ | $0.375 \pm 0.002$ | $\underline{0.319 \pm 0.009}$ | $\mathbf{0.262 \pm 0.001}$ |
| NequIP / rMD17 benzene | Force MAE ($\downarrow$) | $0.159 \pm 0.006$ | $0.135 \pm 0.004$ | $\underline{0.118 \pm 0.002}$ | $\mathbf{0.094 \pm 0.003}$ |
| NequIP / rMD17 aspirin | Force MAE ($\downarrow$) | $0.817 \pm 0.034$ | $0.824 \pm 0.002$ | $\underline{0.735 \pm 0.005}$ | $\mathbf{0.679 \pm 0.005}$ |
| NequIP / MD22 Ac-Ala3-NHMe | Force MAE ($\downarrow$) | $1.008 \pm 0.090$ | $0.962 \pm 0.005$ | $\mathbf{0.867 \pm 0.019}$ | $\underline{0.878 \pm 0.003}$ |
| NequIP / MD22 stachyose | Force MAE ($\downarrow$) | $1.782 \pm 0.055$ | $1.478 \pm 0.009$ | $\mathbf{1.386 \pm 0.016}$ | $\underline{1.419 \pm 0.020}$ |
| GotenNet / rMD17 ethanol | Force MAE ($\downarrow$) | $0.194 \pm 0.001$ | $\underline{0.152 \pm 0.005}$ | $0.165 \pm 0.004$ | $\mathbf{0.092 \pm 0.001}$ |
| GotenNet / rMD17 aspirin | Force MAE ($\downarrow$) | $0.432 \pm 0.025$ | $\underline{0.365 \pm 0.012}$ | $0.376 \pm 0.002$ | $\mathbf{0.280 \pm 0.004}$ |
| GotenNet / MD22 Ac-Ala3-NHMe | Force MAE ($\downarrow$) | $0.753 \pm 0.018$ | $0.598 \pm 0.020$ | $\underline{0.596 \pm 0.012}$ | $\mathbf{0.398 \pm 0.005}$ |
| GotenNet / MD22 stachyose | Force MAE ($\downarrow$) | $1.589 \pm 0.033$ | $\underline{1.245 \pm 0.012}$ | $1.266 \pm 0.025$ | $\mathbf{0.960 \pm 0.013}$ |
| GotenNet / QM9 (12 目标均值) | Norm. MAE $\times 100$ ($\downarrow$) | $1.704 \pm 0.044$ | $\underline{1.633 \pm 0.021}$ | $\mathbf{1.619 \pm 0.023}$ | - |

### 消融实验
作者在 NequIP（rMD17 aspirin）上测试了基础优化器替换（SGD vs Adam），并在 RTX 5090（batch size 32, float32）上测量了单步优化器耗时，同时在 GotenNet（rMD17 aspirin）上做了参数冻结消融与 $(\beta_1, \beta_2)$ 网格敏感性分析：

| 配置 / 对比维度 | rMD17 aspirin Force MAE ($\downarrow$) | NequIP 单步耗时 (ms) | GotenNet 单步耗时 (ms) | 说明 |
|----------------|----------------------------------------|---------------------|-----------------------|------|
| Adam（无归一化） | $0.817 \pm 0.034$ | 0.2 | 0.6 | 基线；训练全程块谱范数比值持续偏高 |
| Adam + Spectral | $0.824 \pm 0.002$ | 31.4 (精确 SVD) / 2.9 (平方近似) | 470.2 (精确 SVD) / 12.8 (平方近似) | 精确 SVD 成本高，Schatten-16 近似与 Muon 相当 |
| Adam + RMS | $0.735 \pm 0.005$ | 0.9 | 3.3 | 最轻量，NequIP 上显著优于 Adam 与 Spectral |
| SGD（无归一化） | $1.534 \pm 0.019$ | - | - | 受 $2l+1$ 梯度累加放大影响，误差远高于 Adam |
| SGD + Spectral | $0.800 \pm 0.008$ | - | - | 误差几乎减半，追平甚至略优于原生 Adam |
| SGD + RMS | $0.761 \pm 0.008$ | - | - | 误差减半，接近 Adam + RMS 水平 |
| Muon | $0.679 \pm 0.005$ | 2.3 | 11.8 | 5 步 Newton-Schulz 与精确 SVD 极分解（0.684）几乎无差 |

### 关键发现
- **共享导致的梯度放大与矩阵步长失配是两回事**：给 SGD 加上块归一化后，rMD17 aspirin 的力误差从 1.534 骤降至 0.800（Spectral）和 0.761（RMS），直接抹平了它与 Adam 的巨大鸿沟，验证了块归一化可消除参数共享带来的 $2l+1$ 梯度缩放；而 Adam 自身已基本抵消该缩放，却仍因块级有效步长失配落后于块归一化与 Muon。
- **显著拓宽稳定超参区间**：在 GotenNet（rMD17 aspirin）的 $(\beta_1, \beta_2)$ 与学习率扫描中，Spectral 和 RMS 在每一组测试的矩系数下都优于 Adam，并且在多组使 Adam 全部学习率发散的配置下依然可以稳定训练。
- **参数冻结消融揭示 Muon 剩余优势的来源**：在 GotenNet 上冻结普通标量矩阵（含注意力投影和读出层）后，各优化器的相对差距几乎不变；若进一步冻结除 irrep 块和读出层外的全部参数（包括缩放可操控特征的标量网络、原子嵌入和特征归一化），RMS 块归一化的平均误差已追平 Muon，说明 Muon 在完整模型上的额外优势很可能是通过 irrep 块与注意力/门控等其他组件的联合优化 dynamics 产生的。
- **跨任务泛化与收敛特性差异**：在 QM9 12 项分子性质上，块归一化在全部 12 个目标上都拿到最低误差（RMS 多数目标最佳，但 $\langle R^2 \rangle$ 上 Spectral 降误差至 0.462 而 RMS 反升至 0.563）；在 5 体带电粒子动力学上，RMS 前期收敛更快，但 Spectral 最终取得最低验证与测试 MSE。

## 亮点与洞察
- **把“等变难训”重新定性为“架构与优化器的失配”**：过去工作普遍通过破坏或放松严格等变性来换取好训，本文证明仅在优化器侧识别 irrep 块边界并对齐步长，就能在不牺牲任何对称性保证的前提下大幅改善训练。这为科学计算中的几何模型打开了“架构-优化器协同设计”的新思路。
- **干净地解耦了 Muon 的两个机制**：Muon 同时做“统一奇异值尺度”和“正交化/拉平奇异值谱”。本文用纯标量缩放的谱范数归一化固定最大奇异值但保留奇异值比例，作为精准对照探针，证明仅解决块步长失配就能解释 Muon 对 Adam 的一大部分增益，而剩余差距则指向奇异值均衡及跨组件耦合。
- **Schatten-16 近似兼具理论界与工程速度**：用两次 Gram 矩阵平方计算 $\lVert B^4 \rVert_{\mathrm{F}}^{1/8}$，不仅给出紧致的上界保证 $r^{1/16}$，还将宽矩阵的单步谱范数计算从 470.2 ms 压到 12.8 ms，这种无 SVD 谱范数估计可直接迁移到其他需要逐块控制步长的结构化参数网络（如分组卷积、MoE 专家权重或低秩适配器）。

## 局限与展望
- **仅覆盖 $O(3)$ 群与等步长假设**：本文实验局限于 $O(3)/SO(3)$ 等变模型，且强行把所有阶数的 irrep 块对齐到同一个标量步长 $\eta_t$。实际上高阶张量特征与标量特征的敏感度不同，未来值得探索按阶数 $l$ 或通道宽度自适应分配目标步长。
- **最优归一化依赖架构且尚未完全解释**：在 NequIP 上 RMS 一致优于 Spectral，而在 GotenNet 上恰恰相反，论文尚未给出预测“哪种架构该选哪种范数”的理论判据；同时，对 Muon 在完整 GotenNet 上仍领先块归一化的深层机制也留作未来工作。
- **与极分解、现代自适应优化器的结合**：块归一化目前仅作为标量缩放层加在 Adam/SGD 之上，未来可与 PolarAdamW 等结合谱控制与规范等变性的更新规则融合，并扩展到其他对称群（如置换群、空间群）或更一般的参数共享结构。

## 相关工作与启发
- **vs 近似/松弛等变方法（Wang et al., 2022; Pertigkiozoglou et al., 2024; Manolache et al., 2025）**：它们通过软先验或约束松弛修改模型架构以改善优化地形，但会牺牲精确对称性；本文保留严格 $O(3)$ 等变性，从优化器更新尺度入手直接缓解训练困难，两者在需要严格物理守恒的场景下差异显著。
- **vs Muon 与 PolarAdamW（Jordan et al., 2024; Harari et al., 2026; Zhang, 2026）**：Muon 在等变模型上表现强劲但会改变矩阵更新方向（拉平奇异值）；本文用极简的块标量归一化拆解出“块有效步长一致”这一独立贡献，既解释了 Muon 的部分成功来源，也提供了零额外超参、易接入现有 Adam 训练管线的轻量替代。
- **vs LARS / LAMB / Modular Norm（You et al., 2017, 2020; Yang et al., 2024; Large et al., 2024）**：这些方法按层或全网范数控制矩阵更新规模，未考虑等变层内部把多个 irrep 块打包进同一层的共享结构；本文把粒度细化到单个 irrep 块，精准命中了等变网络的特有瓶颈。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 精准指出等变层内部“梯度累加缩放 vs 块级有效步长失配”两个机制，并提出简洁无超参的块归一化方案。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖受控宽度缩放、两种主流势能架构（NequIP/GotenNet）、rMD17/MD22/QM9 与粒子动力学，并配有 SGD 对比、超参敏感性与参数冻结消融。
- 写作质量: ⭐⭐⭐⭐⭐ 问题切入极其清晰，数学推导克制直白，实验设计紧扣四个研究问题展开，可读性很强。
- 价值: ⭐⭐⭐⭐☆ 对等变网络训练具有直接的实用价值和诊断意义，纠正了“等变模型难训只能靠放松对称性”的常见误区。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Convex Dominance in Deep Learning I: A Scaling Law of Loss and Learning Rate](../../ICLR2026/optimization/convex_dominance_in_deep_learning_i_a_scaling_law_of_loss_and_learning_rate.md)
- [\[NeurIPS 2025\] From Information to Generative Exponent: Learning Rate Induces Phase Transitions in SGD](../../NeurIPS2025/optimization/from_information_to_generative_exponent_learning_rate_induces_phase_transitions_.md)
- [\[ICLR 2026\] Seesaw: Accelerating Training by Balancing Learning Rate and Batch Size Scheduling](../../ICLR2026/optimization/seesaw_accelerating_training_by_balancing_batch_size_and_learning_rate_schedulin.md)
- [\[NeurIPS 2025\] Functional Scaling Laws in Kernel Regression: Loss Dynamics and Learning Rate Schedules](../../NeurIPS2025/optimization/functional_scaling_laws_in_kernel_regression_loss_dynamics_and_learning_rate_sch.md)
- [\[ICLR 2026\] Weight Decay May Matter More Than µP for Learning Rate Transfer in Practice](../../ICLR2026/optimization/weight_decay_may_matter_more_than_µp_for_learning_rate_transfer_in_practice.md)

</div>

<!-- RELATED:END -->
