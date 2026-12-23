---
title: >-
  [论文解读] HOPSE: Scalable Higher-Order Positional and Structural Encoder for Combinatorial Representations
description: >-
  [NeurIPS 2026][图学习][拓扑深度学习] HOPSE 摒弃了计算昂贵的高阶消息传递（HOMP）层，通过哈斯图分解将任意组合复形解耦为图集合并抽取位置与结构编码，实现了计算复杂度随单元数线性扩展且表达能力超越 CCWL 的通用拓扑表征框架。 图神经网络（GNNs）在建模关系数据上取得了显著进展…
tags:
  - "NeurIPS 2026"
  - "图学习"
  - "拓扑深度学习"
  - "位置与结构编码"
  - "哈斯图分解"
  - "组合复形"
  - "高阶消息传递"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/graph_learning/hopse_scalable_higher-order_positional_and_structural_encoder_for_combinatorial_/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/graph_learning/hopse_scalable_higher-order_positional_and_structural_encoder_for_combinatorial_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# HOPSE: Scalable Higher-Order Positional and Structural Encoder for Combinatorial Representations

**会议**: NeurIPS 2026  
**arXiv**: [2505.15405](https://arxiv.org/abs/2505.15405)  
**代码**: [https://github.com/geometric-intelligence/topobench.git](https://github.com/geometric-intelligence/topobench.git)  
**领域**: 图学习 / Graph Learning  
**关键词**: 拓扑深度学习, 位置与结构编码, 哈斯图分解, 组合复形, 高阶消息传递  
**网页版**: [https://papernotes.org/NeurIPS2026/graph_learning/hopse_scalable_higher-order_positional_and_structural_encoder_for_combinatorial_/](https://papernotes.org/NeurIPS2026/graph_learning/hopse_scalable_higher-order_positional_and_structural_encoder_for_combinatorial_/)  

## 一句话总结
HOPSE 摒弃了计算昂贵的高阶消息传递（HOMP）层，通过哈斯图分解将任意组合复形解耦为图集合并抽取位置与结构编码，实现了计算复杂度随单元数线性扩展且表达能力超越 CCWL 的通用拓扑表征框架。

## 研究背景与动机
图神经网络（GNNs）在建模关系数据上取得了显著进展，但其基于边连接的基本假设天然局限于成对二元关系，难以充分捕获现实复杂系统中的多元交互。例如在社交动态中的群体交流、蛋白质分子中跨多个原子的静电相互作用等场景，传统图抽象容易造成信息瓶颈与结构失真。为打破这一瓶颈，拓扑深度学习（TDL）引入了涵盖超图、单纯复形、细胞复形和组合复形在内的高阶拓扑域，并通过高阶消息传递（HOMP）范式让信号在不同阶数单元（如节点、边、面及更高维胞腔）之间流动。

然而，现有拓扑神经网络（TNNs）受制于 HOMP 范式的内在计算困境。随着单元阶数的增加，跨阶单元间错综复杂的关联引发了消息传递路径组合爆炸的难题；在训练与推理过程中，高阶邻域拓扑聚合通常需要庞大的计算与内存资源，甚至在中等规模分子或单纯流形数据上都会造成严重显存瓶颈与延迟激增。尽管先前有工作尝试预计算单纯复形的多跳特征聚合以加速计算，但往往受限于单纯域假设且仅能处理固定的特征池化操作，无法推广至更具表现力的任意组合复形与通用结构编码。

拓扑深度学习迫切需要一种既能承载丰富高阶归纳偏置、又具备轻量化线性扩展能力的全新计算范型。本文的切入角度是：与其在训练阶段反复执行跨阶拓扑消息传递，不如通过严格增广哈斯图将高阶关系分解为模块化图集合，在离线阶段充分复用成熟的图位置与结构编码。**核心 idea：利用哈斯图分解将组合复形解耦为多个独立邻域图，通过图位置与结构编码抽取多元几何拓扑特征并进行跨邻域聚合，构建一种完全无需高阶消息传递、时间复杂度关于单元数量线性扩展且等变等价的拓扑编码框架。**

## 方法详解

### 整体框架
HOPSE 的核心目标是彻底解耦拓扑结构编码与模型参数优化。输入为一个赋权/赋特征的组合复形 $\mathcal{T} = (\mathcal{V}, \mathcal{C}, \text{rk})$，其不仅包含 0 阶节点，还包含 1 阶边、2 阶面等各类高阶单元。HOPSE 首先选定一组关注的邻域函数集合 $\mathcal{N}_C$（如关联与邻接关系），将组合复形分解为对应的多属性哈斯图展开族 $\{\mathcal{J}_\mathcal{N}\}_{\mathcal{N} \in \mathcal{N}_C}$。随后，在离线预处理阶段通过图位置与结构编码器（PSEs）为每个哈斯图抽取结构描述符，并在目标阶数维度上聚合出高阶编码 $\mathbf{X}_{r,k}$。在训练阶段，模型仅需使用共享的残差多层感知机（MLP）分别变换单元初始特征 $\mathbf{Z}_r$ 与预计算结构编码 $\mathbf{X}_{r,k}$，经由特征混合器融合得到阶特定表征 $\mathbf{H}_r$，最终通过全局池化读出函数 $\varphi(\cdot)$ 产生图或复形层级的预测结果。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入组合复形<br/>单元集合与初始特征"] --> B["哈斯图结构分解<br/>解耦为关联与邻接图集合"]
    B --> C["高阶位置与结构编码<br/>预计算 LapPE / RWSE / GPSE"]
    C --> D["跨邻域目标阶聚合<br/>按目标单元阶数规约组合"]
    D --> E["单元特征映射与融合<br/>残差 MLP 映射初始特征与结构编码"]
    E --> F["下游任务读出<br/>跨阶层次聚合与预测输出"]
```

### 关键设计

**1. 哈斯图结构分解：将组合复形解耦为模块化邻域图族**

传统 TNN 必须在统一的复杂拓扑上交织定义多向消息路由，这导致网络搜索空间和梯度反传复杂度极高。HOPSE 针对这一痛点，引入严格增广哈斯图（Strictly Augmented Hasse Graph）分解技术。对于给定的组合复形 $\mathcal{T}$ 和邻域函数 $\mathcal{N}$，严格增广哈斯图定义为有向图 $\mathcal{G}_{\mathcal{N}} = (\mathcal{C}_{\mathcal{N}}, \mathcal{E}_{\mathcal{N}})$，其中节点集合 $\mathcal{C}_{\mathcal{N}} = \{\sigma \in \mathcal{C} \mid \mathcal{N}(\sigma) \neq \emptyset\}$ 严格限制为拥有邻居的单元，边集合为 $\mathcal{E}_{\mathcal{N}} = \{(\tau, \sigma) \mid \tau \in \mathcal{N}(\sigma)\}$。邻域函数涵盖同阶邻接（如 $\mathcal{A}_{0,1}$ 节点通过边相邻、$\mathcal{A}_{1,2}$ 边通过面相邻）与跨阶关联（如 $\mathcal{I}_{0 \to 1}$ 节点到边、$\mathcal{I}_{2 \to 1}$ 面到边）。这种解耦使高阶拓扑被清晰转化为若干独立的一阶图结构，从而能够将成熟的图分析工具直接无缝迁移到高阶单元上。

**2. 灵活双轨的高阶位置与结构编码提取：兼顾纯拓扑与特征感知**

高阶单元缺少类似欧氏空间的规范坐标系，需构建能够表征其全局相对位置与局部结构角色的描述符。HOPSE 设计了两种互补的实例化方案以平衡预计算开销与表达能力：
- **HOPSE-M（手工编码）**：划分为仅依赖拓扑连通性的编码 $g_1 \sim g_4$（如拉普拉斯特征向量 LapPE、随机游走结构编码 RWSE、热核对角签名 HKdiagSE、静电势编码 ElectrostaticPE）以及联合节点属性的特征感知编码 $g_5 \sim g_7$（如热核特征编码 HKFE、K 跳特征扩散 KHopFE、个性化 PageRank 特征编码 PPRFE）。
- **HOPSE-GPSE（预训练神经编码）**：直接加载在大规模图数据集（如 ZINC 或 MolPCBA）上预训练的通用图位置与结构编码器（GPSE），对哈斯图输入随机噪声特征以快速前向抽取潜在结构描述符，完全规避了特征分解的超高复杂度。

对于选定的编码族 $\mathbf{G} = \{g_k\}_{k=1}^K$，在哈斯图 $\mathcal{J}_{\mathcal{N}}$ 上计算得到的表征表示为：
$$g_k(\mathcal{J}_{\mathcal{N}}|_k) \in \mathbb{R}^{|\mathcal{C}_{\mathcal{N}}|_{\text{target}} \times D_k}$$

**3. 跨邻域目标阶聚合与无消息传递学习：实现线性扩展的等变表征**

单元通常在多个哈斯图中同时作为目标出现（例如一条边既参与面到边的关联，也参与边到边的邻接）。HOPSE 针对每个阶数 $r$，收集所有以 $r$ 阶单元为目标的邻域集合 $\mathcal{N}^{\to r}$，通过非参数聚合算子 $\psi_k$（如通道拼接拼接 CONCAT、求和或均值池化）对结构编码进行规约：
$$\mathbf{X}_{r,k} = \psi_k\left(\{g_k(\mathcal{J}_{\mathcal{N}}|_k) \mid \mathcal{N} \in \mathcal{N}^{\to r}\}\right) \in \mathbb{R}^{N_r \times D_{k'}}$$
由于 $\psi_k$ 无需梯度更新，这一步骤在数据载入前一次性落盘。进入训练阶段后，HOPSE 彻底摒弃层间消息传递：每个 $r$ 阶单元的初始特征 $\mathbf{Z}_r$ 经由 MLP $\varepsilon_r(\cdot)$ 投影，结构编码 $\mathbf{X}_{r,k}$ 经由独立 MLP $f_{r,k}(\cdot)$ 处理，再经由混合器 $\Theta_r(\cdot)$ 融合：
$$\mathbf{H}_r = \Theta_r(\hat{\mathbf{Z}}_r, \hat{\mathbf{X}}_{r,1}, \dots, \hat{\mathbf{X}}_{r,K})$$
理论上，若各组成函数保持单射性且 $g_k$ 在哈斯图上具备 1-WL 表现力，HOPSE 区分非同构复形的能力严格强于 CCWL 测试（Theorem 4.1），同时保持单元置换等变性（Theorem 4.2）。由于完全没有在线邻域消息传播，模型在前向反向过程中关于单元数 $N_r$ 呈现严格的线性时间复杂度 $\mathcal{O}\left(\sum_{r=0}^R N_r D_r^2 (TK+1) L\right)$。

### 损失函数 / 训练策略
对于图/复形级别的分类与回归任务，全模型输出由跨阶全局聚合函数给出：$\text{HOPSE}(\mathcal{T}) = \varphi(\mathbf{H}_0, \mathbf{H}_1, \dots, \mathbf{H}_R)$，其中 $\varphi$ 包含阶级层面的池化（如 Sum/Mean pooling）与最终线性分类头。优化器采用 Adam，学习率搜索区间为 $\{0.01, 0.001\}$，隐藏层维度为 $\{128, 256\}$，残差层数为 $\{1, 2, 4\}$，批大小为 $\{128, 256\}$，Dropout 为 $\{0.25, 0.5\}$。分类任务使用交叉熵损失，回归任务使用均方误差（MSE）或平均绝对误差（MAE）进行端到端优化。

## 实验关键数据

### 主实验
在标准图/分子基准（TUDataset 与临床分子性质预测）以及 MANTRA 单纯拓扑合成基准（流形同胚类型预测 NAME、可定向性 ORIENT、贝蒂数 $\beta_1, \beta_2$ 预测）上，HOPSE 相比于经典 GNN、单纯/细胞复形高阶消息传递模型展现出优异的预测性能。

| 模型 | 拓扑域 | MUTAG (↑) | PROTEINS (↑) | NCI1 (↑) | BBB (↑) | Cl.Hep. (↓) | Caco2 (↓) | NAME (↑) | ORIENT (↑) | $\beta_1$ (↑) | $\beta_2$ (↑) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GCN | 图 | 85.11±5.55 | 75.13±2.47 | 74.69±1.90 | 79.61±1.87 | 34.76±0.03 | 0.81±0.14 | 22.80±3.18 | 47.94±0.01 | 36.67±10.87 | 48.09±0.31 |
| GIN | 图 | 83.83±3.95 | 75.84±1.82 | 73.83±1.13 | 82.91±0.30 | 33.93±0.60 | 0.88±0.01 | 76.87±1.01 | 56.29±0.41 | 88.13±0.01 | 56.11±0.53 |
| TopoTune | 单纯 | 84.26±8.14 | 75.56±3.09 | 77.45±1.07 | 85.07±1.06 | 35.70±0.88 | 0.76±0.03 | 87.95±0.57 | 75.43±1.10 | 89.77±0.27 | 80.37±1.62 |
| SCCNN | 单纯 | 74.47±3.01 | 77.06±2.04 | 71.40±1.45 | 82.96±0.55 | 36.40±0.01 | 1.04±0.01 | **95.43±0.44** | **84.93±0.60** | 89.66±0.10 | 79.62±1.23 |
| SANN | 单纯 | 78.72±8.82 | 75.84±3.01 | 69.03±1.32 | 84.33±0.43 | 34.31±0.35 | **0.33±0.01** | 78.30±1.40 | 58.49±1.72 | 88.13±0.01 | 56.38±0.01 |
| TopoTune | 细胞 | 77.02±9.36 | 76.06±2.01 | 77.32±1.54 | 84.93±1.07 | 35.40±0.06 | 0.85±0.01 | - | - | - | - |
| CWN | 细胞 | 81.70±7.32 | 76.20±2.05 | 73.77±1.37 | 82.96±1.24 | 35.49±0.27 | 1.00±0.01 | - | - | - | - |
| **HOPSE-M-C** | 单纯 | 86.38±3.95 | 74.84±2.52 | 72.90±1.03 | 82.96±1.25 | 34.47±0.25 | 0.37±0.01 | 93.96±0.29 | 83.94±2.78 | **90.33±0.14** | **83.70±0.99** |
| **HOPSE-M-C** | 细胞 | **88.09±2.89** | 75.56±2.06 | 73.93±1.87 | 83.79±0.97 | 35.73±1.01 | 0.38±0.01 | - | - | - | - |
| **HOPSE-GPSE**| 细胞 | 85.53±4.13 | 76.06±2.02 | **78.64±1.31** | **86.11±0.86** | **33.07±0.43** | 0.36±0.01 | - | - | - | - |

### 训练与推理效率对比
下表汇总了不同模型在代表性数据集上的每轮训练时间（Per-Epoch Training Time，秒），直观展现了 HOPSE 彻底移除在线消息传递带来的加速优势。

| 模型 | 拓扑域 | PROTEINS (s) | NCI1 (s) | CYP3A4 (s) | NAME (s) | ORIENT (s) | $\beta_1$ (s) |
|---|---|---|---|---|---|---|---|
| TopoTune | 单纯 | 0.28±0.05 | 0.74±0.13 | 3.34±0.21 | 8.91±1.61 | 10.75±1.78 | 13.82±1.98 |
| SCCNN | 单纯 | 1.18±0.22 | 3.71±0.95 | 16.17±2.05 | 56.64±11.38 | 51.79±9.68 | 71.57±10.90 |
| SANN | 单纯 | 0.35±0.09 | 1.18±0.21 | 15.49±2.37 | 14.49±2.54 | 14.48±2.78 | 15.77±2.96 |
| CWN | 细胞 | 0.35±0.09 | 1.35±0.21 | 5.19±0.28 | - | - | - |
| **HOPSE-M-C** | 单纯 | 0.36±0.10 | 0.89±0.15 | 4.22±0.38 | 13.76±4.53 | 13.91±2.28 | 11.92±2.41 |
| **HOPSE-GPSE**| 单纯 | 0.38±0.08 | 0.60±0.14 | 2.38±0.27 | 6.74±1.11 | 6.67±1.33 | 8.94±1.37 |
| **HOPSE-GPSE**| 细胞 | **0.25±0.07** | **0.85±0.15** | **2.72±0.19** | - | - | - |

### 邻域配置消融实验
对比不同邻域函数组合 $\mathcal{N}_C$（Adj-1: $\mathcal{A}_{0,1}$; Adj-2: $\mathcal{A}_{0,1}, \mathcal{A}_{0,2}$; Adj-3: 覆盖至 2 阶跨阶邻接全集；Inc-1 / Inc-2: 跨阶关联关系）对模型性能的影响（以单纯域 HOPSE-M-C 为例）：

| 邻域配置 | MUTAG (↑) | NCI1 (↑) | BBB (↑) | NAME (↑) | ORIENT (↑) | $\beta_1$ (↑) | $\beta_2$ (↑) |
|---|---|---|---|---|---|---|---|
| Adj-1 | 84.68±6.22 | 72.67±1.24 | 81.53±0.96 | 91.13±0.74 | 79.96±1.05 | 89.47±0.08 | 78.60±0.57 |
| Adj-2 | **86.38±3.95** | **72.90±1.03** | **82.96±1.25** | 90.98±0.66 | 80.43±1.07 | 89.59±0.44 | 82.62±0.55 |
| Adj-3 | 85.11±6.86 | 72.74±1.83 | 82.81±0.18 | **93.96±0.29** | **83.94±2.78** | **90.33±0.14** | **83.70±0.99** |
| Inc-1 | 77.02±4.13 | 67.30±1.72 | 82.66±1.03 | 76.08±0.08 | 56.26±0.41 | 88.13±0.01 | 56.37±0.01 |
| Inc-2 | 77.02±8.45 | 68.05±2.19 | 82.66±0.85 | 76.04±0.12 | 58.34±3.85 | 88.12±0.01 | 56.37±0.01 |

### 关键发现
- **纯拓扑任务对全局邻接依赖极高**：在预测流形同胚与贝蒂数时，必须依赖 Adj-3 这样覆盖跨阶邻接跳跃的高阶拓扑子图，结合谱特征编码 LapPE 才能准确拟合代数拓扑性质；此时 HOPSE-M-C 达到了 90.33% ($\beta_1$) 和 83.70% ($\beta_2$) 的极高精度。
- **分子图任务更偏好浅层邻域与通用预训练编码**：对于常见分子图，更深的高阶关联反而容易引入结构噪声，Adj-1/Adj-2 表现最稳健；此外 HOPSE-GPSE 在分子任务上几乎全面领先，证明通过预训练图网络提取的潜在几何特征非常适合小分子生化性质预测。
- **计算提速显著**：在 MANTRA 数据集上，SCCNN 单轮耗时高达 50~71 秒，而 HOPSE-GPSE 仅需 6~9 秒，提速达 6~10 倍；端到端总训练时间也保持最优，彻底消除了 HOMP 范式的扩展性瓶颈。

## 亮点与洞察
- **将高阶复形计算降维转化为一阶图编码的集成处理**：巧妙地利用严格增广哈斯图分解，把棘手的高阶复形结构剥离成一系列彼此解耦的普通图，从而能直接复用所有现成的图 PSE 工具，化繁为简。
- **用离线一次性预计算换取在线线性扩展**：通过将拓扑描述符提取完全移至数据预处理阶段，使得在线训练/推理仅包含纯残差 MLP 矩阵乘法，完全摆脱了高阶邻接张量的迭代稀疏聚合。
- **理论表达力与工程实用性的统一**：不仅在理论上证明了在单射假设下超越 CCWL 测试，同时在实践中用 GPSE 证明了预训练图大模型能够作为即插即用的高阶拓扑编码器。

## 局限与展望
- **预计算开销受图谱分解复杂度制约**：对于节点规模超大的复杂复形，手工计算 LapPE 等高阶谱特征的特征值分解（$\mathcal{O}(V^3)$）开销显著，仍需依赖稀疏切比雪夫多项式或快速随机游走近似。
- **参数量相比浅层 GNN 有所增加**：由于模型依靠更宽的 MLP 隐层来混合多种位置和结构编码，在单纯域的部分配置下模型参数量略高于传统轻量 GNN。
- **未来方向**：探索 HOPSE 抽取的高阶位置编码与拓扑 Transformer 架构的无缝结合，并尝试对 HOPSE-GPSE 的骨干网络进行端到端联合微调以进一步释放下游性能潜力。

## 相关工作与启发
- **vs TopoTune / CWN / SCCNN**: 传统 TNN 必须在每一层神经网络中显式执行跨阶单元的消息传递（HOMP），显存占用大且前向速度慢；HOPSE 将结构信息通过哈斯图一次性预计算提取，训练全程无消息传递，速度实现成倍跃升。
- **vs SaNN**: SaNN 同样探索了离线预计算以规避消息传递，但其局限于单纯复形（Simplicial Complexes）且只能执行固定阶数的特征多跳池化；HOPSE 面向更通用的组合复形（Combinatorial Complexes），且能挂载任意图位置与结构编码（如谱分析、随机游走、GPSE），泛化能力与表达力显著更强。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ [将哈斯图分解与位置/结构编码结合，提出首个完全无需高阶消息传递的通用组合复形编码范式]
- 实验充分度: ⭐⭐⭐⭐⭐ [覆盖 TU 分子基准、临床分子预测、MANTRA 纯拓扑流形任务，包含详尽的时间、参数与消融对比]
- 写作质量: ⭐⭐⭐⭐⭐ [理论推导严谨自洽，方法论逻辑清晰，实验设计针对性极强]
- 价值: ⭐⭐⭐⭐⭐ [为解决高阶拓扑深度学习难以落地与规模化扩展的顽疾提供了极具启发性的切实路径]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Chaining 2-FWL GNNs for Combinatorial Graph Alignment](https://papernotes.org/NeurIPS2026/graph_learning/chaining_2-fwl_gnns_for_combinatorial_graph_alignment/)
- [\[NeurIPS 2025\] OCN: Effectively Utilizing Higher-Order Common Neighbors for Better Link Prediction](../../NeurIPS2025/graph_learning/ocn_effectively_utilizing_higher-order_common_neighbors_for_better_link_predicti.md)
- [\[ICLR 2026\] SAGA: Structural Aggregation Guided Alignment with Dynamic View and Neighborhood Order Selection for Multiview Graph Domain Adaptation](../../ICLR2026/graph_learning/saga_structural_aggregation_guided_alignment_with_dynamic_view_and_neighborhood_.md)
- [\[ICLR 2026\] Gelato: Graph Edit Distance via Autoregressive Neural Combinatorial Optimization](../../ICLR2026/graph_learning/gelato_graph_edit_distance_via_autoregressive_neural_combinatorial_optimization.md)
- [\[NeurIPS 2026\] Neural Structural Reasoner: A Brain-inspired Architecture for Reasoning over Structured Knowledge](https://papernotes.org/NeurIPS2026/graph_learning/neural_structural_reasoner_a_brain-inspired_architecture_for_reasoning_over_stru/)

</div>

<!-- RELATED:END -->
