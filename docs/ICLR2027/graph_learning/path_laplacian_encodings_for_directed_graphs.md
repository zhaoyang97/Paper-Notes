---
title: >-
  [论文解读] Path Laplacian Encodings for Directed Graphs
description: >-
  [ICLR 2027][图学习][有向图] 本文提出基于有向路径复形拉普拉斯算子的实值谱位置编码 PathLapPE 及边级不变编码器 EdgeSPE，无需调节复相位超参数即可同时提供节点级和边级高阶有向结构特征，在多个节点级与图级有向图基准上稳定超越或持平磁拉普拉斯等现有谱位置编码。 引文网络、网页超链接、模拟电路与程序中…
tags:
  - "ICLR 2027"
  - "图学习"
  - "有向图"
  - "路径拉普拉斯"
  - "位置编码"
  - "图神经网络"
  - "谱图理论"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/graph_learning/path_laplacian_encodings_for_directed_graphs/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/graph_learning/path_laplacian_encodings_for_directed_graphs/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Path Laplacian Encodings for Directed Graphs

**会议**: ICLR 2027  
**arXiv**: [2610.04657](https://arxiv.org/abs/2610.04657)  
**OpenReview**: [https://openreview.net/forum?id=VqlLg2Hug1](https://openreview.net/forum?id=VqlLg2Hug1)  
**领域**: 图学习  
**关键词**: 有向图, 路径拉普拉斯, 位置编码, 图神经网络, 谱图理论  
**网页版**: [https://papernotes.org/ICLR2027/graph_learning/path_laplacian_encodings_for_directed_graphs/](https://papernotes.org/ICLR2027/graph_learning/path_laplacian_encodings_for_directed_graphs/)  

## 一句话总结
本文提出基于有向路径复形拉普拉斯算子的实值谱位置编码 PathLapPE 及边级不变编码器 EdgeSPE，无需调节复相位超参数即可同时提供节点级和边级高阶有向结构特征，在多个节点级与图级有向图基准上稳定超越或持平磁拉普拉斯等现有谱位置编码。

## 研究背景与动机
引文网络、网页超链接、模拟电路与程序中间表示图等大量真实关系系统本质上都是有向图，边的方向承载着核心语义。然而，主流图神经网络（如 GCN、GAT、GIN）在默认设定下往往假定图是无向的，或直接将有向边对称化处理，这会破坏下游任务依赖的方向信息。近年来虽然出现了按入边与出边分别聚合的双向消息传递框架（如 Dir-GNN），以及面向有向图的位置与结构编码（如游走剖面与磁拉普拉斯位置编码 MagLapPE），但有向位置编码整体仍不成熟。

当前最具代表性的有向谱位置编码基于复数厄米特算子——磁拉普拉斯（Magnetic Laplacian），通过复相位参数 $q$ 编码边方向。然而这种做法存在明显矛盾：其表现对相位参数 $q$ 高度敏感，想要获得有竞争力的方向表达能力，往往必须精细调参，或把多个不同 $q$ 对应的复特征分解结果拼接成 Multi-$q$-MagLapPE。多 $q$ 堆叠虽然缓解了单一相位的局限，却带来多次复数谱分解、编码维度膨胀以及在部分图级任务上训练不稳定的问题。另一方面，已有基于路径复形的高阶图学习方法（如将图提升到路径复形再做高阶消息传递）虽能捕获有向高阶结构，却要付出昂贵的高阶张量计算代价。

本文选择绕开复相位参数和高阶消息传递，直接从代数拓扑中的有向路径复形提取实值谱特征，让标准图神经网络在原始图上就能利用有向高阶结构。**核心 idea：利用有向图路径复形的 0 阶与 1 阶路径拉普拉斯构造无需调参的实值节点/边位置编码 PathLapPE，给出 $\Omega_2$ 空间闭式正交规范基以高效计算边级高阶算子，并提出 EdgeSPE 实现边级谱特征的符号与基不变编码。**

## 方法详解

### 整体框架
PathLapPE 的目标是为任意无自环有向图 $G=(V,\vec{E})$ 生成兼顾边方向与高阶有向 2-路径结构的实值位置编码，并无缝接入标准或双向 GNN。整体流程分为三个阶段：先在图上构造至多 $p=2$ 阶的有向路径复形，利用闭式正交规范基高效组装节点拉普拉斯 $\mathbf{L}_0$ 与边拉普拉斯 $\mathbf{L}_1$；再对两个实对称算子各做一次特征分解，取前 $k$ 个特征对分别送入节点级 SPE 与本文提出的边级 EdgeSPE，消除谱特征的符号与基模糊性；最后将节点编码拼入初始节点表示，并将边编码输入支持边特征的下游网络（如 BiGINE 或本文设计的边门控双向网络 BiGCNE）完成预测。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入有向图 G=(V, E)<br/>移除自环"] --> B["路径拉普拉斯构造<br/>闭式正交规范基组装 L0 与 L1"]
    B --> C["实对称谱分解<br/>取前 k 个特征对"]
    C -->|节点特征对| D["节点级 SPE<br/>输出节点位置编码"]
    C -->|边特征对| E["EdgeSPE 边级不变编码器<br/>对角与前驱/后继核聚合"]
    D --> F["BiGCNE 与双向 GNN<br/>边门控调制入/出边消息"]
    E --> F
    F --> G["节点级 / 图级预测输出"]
```

### 关键设计

**1. 路径拉普拉斯构造：用 0/1 阶路径复形算子编码方向与有向 2-路径模体**

磁拉普拉斯依赖人工设定的复相位 $q$ 来区分边方向，且只在节点层面上运作。PathLapPE 转而采用有向图的路径复形（Grigor'yan 等）：令 $\mathcal{A}_p$ 表示所有允许 $p$-路径（即沿有向边连续行走的长度为 $p$ 的顶点序列）张成的空间，其边界映射 $\partial_p(v_0\dots v_p)=\sum_{k=0}^{p}(-1)^k v_0\dots v_{k-1}v_{k+1}\dots v_p$ 不一定把允许路径映回允许路径，因此取 $\partial$-不变子空间 $\Omega_p=\{\sigma\in\mathcal{A}_p:\partial_p(\sigma)\in\mathcal{A}_{p-1}\}$ 形成链复形。本文截断到 $p\le 2$，得到实对称的 0 阶节点算子 $\mathbf{L}_0$ 与 1 阶边算子 $\mathbf{L}_1$：

$$\mathbf{L}_0 = \mathbf{D} - (\mathbf{A}+\mathbf{A}^\top), \qquad \mathbf{L}_1 = \mathbf{B}_2\mathbf{B}_2^\top + \mathbf{B}_1^\top\mathbf{B}_1$$

其中 $\mathbf{B}_p$ 是受限边界映射 $\partial_p:\Omega_p\to\Omega_{p-1}$ 在正交规范基下的矩阵表示。$\mathbf{L}_0$ 在无双向边时退化为对称化图的组合拉普拉斯，提供节点级全局几何；真正的方向与高阶信息来自 $\mathbf{L}_1$——其下项 $\mathbf{B}_1^\top\mathbf{B}_1$ 捕获边与顶点的有向关联，上项 $\mathbf{B}_2\mathbf{B}_2^\top$ 则编码边与三类 $\Omega_2$ 有向 2-路径模体（有向三角形、双箭头以及共享起止点的有向四边形）的关联。这样无需预定义模体集合，也无需引入任何相位超参数，就自然获得了实值的高阶有向边特征。

为避免对大矩阵求核空间基的高额开销，本文在 Theorem 1 中给出了 $\Omega_2=\ker\partial_2^{\mathcal{D}}$ 的显式闭式正交规范基。每条允许 2-路径 $v_0v_1v_2$ 的非允许边界分量至多只有 $-v_0v_2$ 一项：若 $(v_0,v_2)$ 本身是图中的有向边或 $v_0=v_2$（对应有向三角形与双箭头），该路径直接成为基向量；否则按相同的非允许 1-路径 $\tau=v_0v_2$ 将对应允许 2-路径分组为 $\sigma_1,\dots,\sigma_m$，对每组（$m>1$）直接构造 $m-1$ 个赫尔默特式正交规范差向量：

$$\mathbf{h}_\ell = \frac{1}{\sqrt{\ell(\ell+1)}}\left(\sum_{q=1}^{\ell}\sigma_q - \ell\sigma_{\ell+1}\right), \quad \ell=1,\dots,m-1$$

相比 Grigor'yan 等人原有的非正交生成集，这一闭式正交规范基使 Gram 矩阵 $\mathbf{M}_2=\mathbf{I}$，省去了额外的数值正交化或 $\mathbf{M}_2^{-1}$ 修正，直接用稀疏矩阵乘法 $\mathbf{B}_2\mathbf{B}_2^\top$ 即可高效构建 $\mathbf{L}_1$。

**2. EdgeSPE 边级不变编码器：消除边谱特征的符号与特征基模糊性**

与节点拉普拉斯特征向量一样，$\mathbf{L}_1$ 的特征向量也存在符号翻转与重特征值子空间基选择模糊的问题；在多图归纳式任务中，直接对原始边特征向量做线性映射会导致跨图表示不稳定。现有的 SPE（Stable and Expressive Positional Encodings）仅针对节点编码设计，无法直接处理定义在有向边集合上的谱核。

为此，本文提出 EdgeSPE。设 $\mathbf{U}\in\mathbb{R}^{|E|\times d}$ 与 $\lambda^{(1)}\in\mathbb{R}^d$ 为 $\mathbf{L}_1$ 的前 $d$ 个特征向量与特征值，利用 $m$ 个置换等变函数 $\phi_i$ 对特征值做可学习软划分，构造边级谱核 $\mathbf{K}_i = \mathbf{U}\,\mathrm{diag}(\phi_i(\lambda^{(1)}))\,\mathbf{U}^\top \in \mathbb{R}^{|E|\times|E|}$。对每条有向边 $e$，按有向首尾连接定义其后继边集合 $\mathcal{S}(e)=\{f:\mathrm{tail}(f)=\mathrm{head}(e)\}$ 与前驱边集合 $\mathcal{P}(e)=\{f:\mathrm{head}(f)=\mathrm{tail}(e)\}$，分别提取对角自相似、后继核聚合与前驱核聚合三组通道特征：

$$\mathbf{h}_i^{\mathrm{diag}}(e)=\mathbf{K}_i(e,e),\quad \mathbf{h}_i^{\mathrm{succ}}(e)=\sum_{f\in\mathcal{S}(e)}\mathbf{K}_i(e,f),\quad \mathbf{h}_i^{\mathrm{pred}}(e)=\sum_{f\in\mathcal{P}(e)}\mathbf{K}_i(f,e)$$

将三组特征拼接后经 MLP 映射即得最终边编码 $\mathrm{EdgeSPE}(e)$。由于每个核 $\mathbf{K}_i$ 都可改写为特征子空间投影矩阵的加权和，EdgeSPE 在理论上严格满足符号与基不变性，同时通过区分前驱与后继边把有向流拓扑保留在边表示中。

**3. BiGCNE 边门控双向网络：将边级 PathLapPE 融入有向消息传递**

传统 GCN 忽略边方向且无法原生使用边特征，而经典 Dir-GNN 仅用固定的全局标量 $\alpha$ 混合入边与出边聚合，难以充分利用每条边上精细的方向与高阶位置编码。为了让边级 PathLapPE 在消息传递中发挥作用并与其他节点级编码公平对比，本文在 Dir-GNN 基础上提出 BiGCNE。

具体地，节点级编码拼接到初始节点特征中；在每一层，BiGCNE 分别计算入边 $(j,i)$ 与出边 $(i,j)$ 的可学习标量门控 $\gamma_{ji}^{\mathrm{in}}=\sigma((\mathbf{w}_{g,\mathrm{in}})^\top \mathbf{p}_{ji}^{\mathrm{edge}} + b_{g,\mathrm{in}})$ 与 $\gamma_{ij}^{\mathrm{out}}$，用门控系数逐边调制邻居消息后再分别做均值聚合，最后将自身隐状态与入、出两路聚合结果拼接过线性变换、ReLU、Dropout 及残差连接。相比把边编码简单聚合后拼到节点特征上，边门控机制允许模型依据每条边的局部 2-路径角色动态调节信息流强度。

### 损失函数 / 训练策略
PathLapPE 作为即插即用的位置编码，在预计算阶段移除自环、当特征对数量 $k$ 超过节点或边数时补零，并在大图（如 Roman-Empire）上采用 SciPy 稀疏 shift-invert 特征求解器降低显存占用。下游任务采用标准监督损失与对应基准的常规配置：节点分类（WebKB、Roman-Empire）使用交叉熵损失，图级回归（OCB、HLS）使用 MSE 损失；所有节点级谱位置编码统一经过广义 SPE 处理，边级 PathLapPE 分别测试直接线性映射与 EdgeSPE 两种变体。

## 实验关键数据

### 主实验
在 3 个异配节点分类基准（WebKB：Cornell/Wisconsin/Texas，10 折均值）、1 个大规模有向节点分类基准（Roman-Empire，22,662 节点，表 2）以及 2 个归纳式图级回归基准（OCB 模拟电路与 HLS 程序 IR 图，5 种子均值，表 3）上，PathLapPE（w/ EdgeSPE）整体表现最为稳健。下表汇总 WebKB（BiGCNE）与 OCB/HLS（BiGINE）的核心对比：

| 任务 / 数据集 | 指标 | No PE | LapPE | Multi-$q$-MagLapPE (最优) | PathLapPE (w/ EdgeSPE) |
|---|---|---|---|---|---|
| WebKB-Cornell (BiGCNE) | Acc (%) ↑ | 60.27±5.98 | 76.75±4.45 | 77.30±3.17 | **78.65±4.50** |
| WebKB-Wisconsin (BiGCNE) | Acc (%) ↑ | 69.41±6.08 | 85.49±5.08 | 85.49±4.45 | **87.26±3.84** |
| WebKB-Texas (BiGCNE) | Acc (%) ↑ | 65.14±8.40 | 81.89±4.04 | **83.24±7.07** | 82.16±4.80 |
| Roman-Empire (BiGINE) | Acc (%) ↑ | 89.48±0.40 | 90.97±0.42 | 90.95±0.33 | **91.37±0.32** |
| Roman-Empire (BiGINE-shared) | Acc (%) ↑ | 83.03±0.63 | 87.68±0.42 | 87.66±0.24 | 89.17±0.56 (**89.50** w/o EdgeSPE) |
| OCB-Gain (BiGINE) | RMSE ↓ | 0.394±0.007 | 0.394±0.014 | 0.388±0.015 | **0.367±0.005** |
| OCB-BW (BiGINE) | RMSE ↓ | 4.497±0.111 | 4.223±0.077 | 4.156±0.143 | **4.036±0.092** |
| OCB-PM (BiGINE) | RMSE ↓ | 1.123±0.011 | 1.114±0.022 | 1.112±0.015 | **1.102±0.026** |
| HLS-DSP (BiGINE) | MSE ↓ | **2.254±0.068** | 2.445±0.216 | 2.325±0.103 | 2.322±0.083 |
| HLS-LUT (BiGINE) | MSE ↓ | 1.793±0.174 | **1.767±0.030** | 1.783±0.052 | 1.771±0.131 |
| HLS-CP (BiGINE) | MSE ↓ | 1.152±0.077 | 1.158±0.132 | 1.186±0.107 | 1.118±0.069 (**1.113** w/o EdgeSPE) |

在合成流向探测任务 FlowGraph（$K\in\{2,3,6\}$，提取 PE 后将图转无向并用单向 GINE 分类）中，No PE 与 LapPE 均退化至随机猜测，只有 PathLapPE 与 Multi-$q$-MagLapPE 显著高于随机（$K=2$ 接近完全解出），且单一 $q$ 的磁拉普拉斯明显比 PathLapPE 更不稳定。

### 消融实验
下表重点对比 EdgeSPE 在转导式（WebKB、Roman-Empire）与归纳式（OCB/HLS）任务中的作用，以及不同基准上的预计算开销（表 1、表 3、表 10）：

| 配置 / 对比项 | WebKB Avg. Rank ↓ (GAT / BiGINE / BiGCNE) | OCB & HLS Avg. Rank ↓ (BiGINE / GINE) | Roman-Empire 预计算耗时 / 内存 | 说明 |
|---|---|---|---|---|
| PathLapPE (w/o EdgeSPE) | 4.00 / 2.33 / 2.17 | 4.33 / 4.25 | 3.053s / 70.5 MB | 原始边特征向量直接线性映射，归纳式任务上跨图不稳定 |
| PathLapPE (w/ EdgeSPE) | **1.33 / 1.50 / 1.67** | **1.50 / 1.83** | 3.053s / 70.5 MB | 加入符号/基不变边编码后，在 12 个图级组合中 6 次第一、11 次前二 |
| Multi-$q$-MagLapPE (#q=10) | 2.67 / 3.00 / 2.33 (WebKB为最优单$q$) | 3.17 / 3.50 (q=0.01) | 2.102s / 21.0 MB | GINE 上多组种子训练发散（如 OCB-BW RMSE 飙至 44.98） |
| LapPE | 4.67 / 3.17 / 3.83 | 3.75 / 3.33 | 0.154s / 4.49 MB | 无方向信息，但预计算最快 |

### 关键发现
- **EdgeSPE 在归纳式图级任务中不可或缺**：去掉 EdgeSPE 后，PathLapPE 在 OCB/HLS 上的平均排名从 1.50/1.83 骤降至 4.33/4.25，甚至落后于无方向 LapPE；而在单图转导任务（Roman-Empire）上，由于训练与测试共享同一特征基，不加 EdgeSPE 也能取得接近甚至略高的精度（如 BiGINE-shared 上 89.50% vs 89.17%）。
- **架构匹配度决定增益上限**：能直接吸收边特征的双向架构（BiGINE、BiGCNE）收益最大，在 WebKB 上相对 No PE 最高提升 22.2 和 18.4 个百分点；在强制共享双向权重的 BiGINE-shared 上，PathLapPE 在 Roman-Empire 上领先所有基线近 1.8 个百分点。相反，GAT/BiGAT 对各类 PE 整体增益最小。
- **对特征对数 $k$ 与维度预算不敏感**：Roman-Empire 上 $k\in\{8,16,32,64\}$ 之间性能波动极小，$k=8$ 或 $16$ 即足够；将节点与边编码维度各自减半（$256\times 2$）以对齐基线参数量时，性能与完整版仍在 1 个标准差内（BiGINE 上甚至达 91.38%）。
- **计算与数值稳定性权衡**：稀疏图上 PathLapPE 预计算快于 $\#q\ge 3$ 的 Multi-$q$-MagLapPE，在 2.2 万节点的 Roman-Empire 上用稀疏求解器仅需 3.05 秒与 70.5 MB 内存；同时避免了 Multi-$q$-MagLapPE 在 GINE 上出现的训练发散问题。

## 亮点与洞察
- **用代数拓扑替代复相位参数**：将有向路径复形的路径拉普拉斯引入位置编码，以纯实值运算同时编码边方向和三角形/四边形/双箭头等 2-路径模体，从根源上免除了磁拉普拉斯的 $q$ 参数搜索与多 $q$ 堆叠。
- **$\Omega_2$ 空间的闭式正交规范基（Theorem 1）**：发现 $\partial_2^{\mathcal{D}}$ 每列至多一个非零项，按非允许 1-路径分组后用赫尔默特正交向量直接写出核空间基，既避免了通用核基求解器，又消除了 Gram 矩阵求逆，工程实现干净高效。
- **“离线高阶拓扑 + 在线标准消息传递”的解耦范式**：只在预计算阶段借助路径复形提取节点与边级谱特征，下游仍在原始图上运行一阶消息传递，以极低在线代价获得了高阶有向结构感知；这一思路可直接迁移到单纯复形或胞腔复形的特征提取中。
- **EdgeSPE 的有向邻接核聚合**：把 SPE 从节点推广到有向边时，并非简单取对角元素，而是按前驱边 $\mathcal{P}(e)$ 与后继边 $\mathcal{S}(e)$ 分别聚合边谱核，既严格保持符号/基不变性，又显式保留了边之间的有向衔接关系。

## 局限与展望
- **仅截断至 $p=2$ 阶且在稠密图上内存偏高**：$\mathbf{L}_1$ 的尺寸随边数 $|E|$ 扩展，在平均出度更高的稠密图上比节点级磁拉普拉斯更耗显存；进一步拓展到 $p\ge 3$ 的高阶路径拉普拉斯会加剧内存与计算瓶颈。
- **缺乏 Graph Transformer 主干评测**：论文主要在单/双向 GNN（GAT、GINE、BiGCNE）上验证效果，尚未在图 Transformer 架构（如 GraphGPS、Directed Graph Transformer）上给出实证结果，而边级谱编码本可作为注意力偏置直接注入 Transformer。
- **对“方向性何时真正有益”的分析尚浅**：在 HLS 的 DSP 与 LUT 任务上，No PE 或无向 LapPE 仍与有向 PE 十分接近，说明并非所有有向图任务都强依赖方向信息；未来可结合任务特性分析 PathLapPE 的适用边界，并探索低秩近似或随机化特征分解以进一步压缩稠密图开销。

## 相关工作与启发
- **vs Multi-$q$-MagLapPE (Huang et al., 2025)**：Multi-$q$-MagLapPE 通过多个复相位参数 $q$ 的磁拉普拉斯特征分解来逼近有向游走剖面，需要调参、做多次复特征分解且在部分 GINE 任务上易训练发散；PathLapPE 完全实值、免调参，并额外提供编码 2-路径模体的边级特征，但边拉普拉斯在稠密图上的显存开销高于逐 $q$ 处理的磁拉普拉斯。
- **vs 路径复形高阶 MPNN (Truong & Chin, 2024)**：后者基于无向简单路径将图提升到路径复形并直接运行高阶消息传递，计算成本高；本文采用真正区分方向的有向路径复形，且仅用其拉普拉斯生成位置编码，下游仍跑轻量的一阶消息传递。
- **vs Dir-GNN (Rossi et al., 2024) 与 SPE (Huang et al., 2024)**：Dir-GNN 在架构层面区分入/出边聚合，SPE 解决节点谱特征的基不变性；本文与二者互补，通过 EdgeSPE 把不变谱编码扩展到有向边，并用 BiGCNE 的边门控把边级 PathLapPE 有效注入双向消息传递。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次将有向路径复形的路径拉普拉斯引入图位置编码，并给出 $\Omega_2$ 闭式正交规范基与边级不变编码器 EdgeSPE，思路简洁而有理论根基。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖合成流向探测、异配与大规模节点分类、电路与编译器图级回归及计算开销分析，唯独缺少 Graph Transformer 主干对比。
- 写作质量: ⭐⭐⭐⭐⭐ 数学定义、直观示例、定理证明与实验分析衔接顺畅，图表和附录细节完整清晰。
- 价值: ⭐⭐⭐⭐☆ 为有向图谱位置编码提供了免调参、实值、可扩展的新范式，对电路分析、程序图与异配图学习具备直接实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] LEAP: Local ECT-Based Learnable Positional Encodings for Graphs](../../ICLR2026/graph_learning/leap_local_ect-based_learnable_positional_encodings_for_graphs.md)
- [\[AAAI 2026\] Skill Path: Unveiling Language Skills from Circuit Graphs](../../AAAI2026/graph_learning/skill_path_unveiling_language_skills_from_circuit_graphs.md)
- [\[ICML 2026\] Understanding Truncated Positional Encodings for Graph Neural Networks](../../ICML2026/graph_learning/understanding_truncated_positional_encodings_for_graph_neural_networks.md)
- [\[AAAI 2026\] Enhancing Logical Expressiveness in GNNs via Path-Neighbor Aggregation](../../AAAI2026/graph_learning/enhancing_logical_expressiveness_in_graph_neural_networks_via_path-neighbor_aggr.md)
- [\[ICLR 2026\] Directed Semi-Simplicial Learning with Applications to Brain Activity Decoding](../../ICLR2026/graph_learning/directed_semi-simplicial_learning_with_applications_to_brain_activity_decoding.md)

</div>

<!-- RELATED:END -->
