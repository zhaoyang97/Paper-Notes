---
title: >-
  [论文解读] Bridging Academia and Industry: A Comprehensive Benchmark for Attributed Graph Clustering
description: >-
  [NeurIPS 2026][图学习][属性图聚类] 提出工业级属性图聚类基准与开源库 PyAGC，将经典与前沿聚类算法统一在“编码-聚类-优化”范式下，通过邻居采样与小批量化打破全图内存墙，在跨越 5 个数量级（最高达 1.11 亿节点）的 12 个数据集上揭示了学术界与工业界在异质性、表格特征与无监督评测上的巨大断层。
tags:
  - "NeurIPS 2026"
  - "图学习"
  - "属性图聚类"
  - "基准评测"
  - "工业图学习"
  - "可扩展性"
  - "无监督结构指标"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/graph_learning/bridging_academia_and_industry_a_comprehensive_benchmark_for_attributed_graph_cl/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/graph_learning/bridging_academia_and_industry_a_comprehensive_benchmark_for_attributed_graph_cl/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Bridging Academia and Industry: A Comprehensive Benchmark for Attributed Graph Clustering

**会议**: NeurIPS 2026  
**arXiv**: [2602.08519](https://arxiv.org/abs/2602.08519)  
**OpenReview**: [https://openreview.net/forum?id=qBpyipVo0p](https://openreview.net/forum?id=qBpyipVo0p)  
**代码**: [https://github.com/Cloudy1225/PyAGC](https://github.com/Cloudy1225/PyAGC)  
**领域**: 图学习  
**关键词**: 属性图聚类、基准评测、工业图学习、可扩展性、无监督结构指标  
**网页版**: [https://papernotes.org/NeurIPS2026/graph_learning/bridging_academia_and_industry_a_comprehensive_benchmark_for_attributed_graph_cl/](https://papernotes.org/NeurIPS2026/graph_learning/bridging_academia_and_industry_a_comprehensive_benchmark_for_attributed_graph_cl/)  

## 一句话总结
提出工业级属性图聚类基准与开源库 PyAGC，将经典与前沿聚类算法统一在“编码-聚类-优化”范式下，通过邻居采样与小批量化打破全图内存墙，在跨越 5 个数量级（最高达 1.11 亿节点）的 12 个数据集上揭示了学术界与工业界在异质性、表格特征与无监督评测上的巨大断层。

## 研究背景与动机
属性图聚类（Attributed Graph Clustering, AGC）旨在无监督条件下联合拓扑结构与节点属性挖掘图的潜在社区或模式，在金融欺诈检测、洗钱识别、社交网络划分与电商用户分群等工业核心业务中具有极高的应用价值。然而，长久以来学术研究严重陷入了以 Cora、CiteSeer、PubMed 为代表的“Cora 化（Cora-fication）”舒适区：数据集规模小、节点文本特征干净且具有极高的高同质性（High Homophily），导致算法设计过度针对干净学术图过拟合。

现有 AGC 生态存在三个致命瓶颈：其一是扩展性陷阱，主流模型依赖于全图邻接矩阵重构或全局两两对比学习，其时空复杂度往往呈节点数的二次方 $O(N^2)$ 增长，完全无法处理超过几十万节点的真实工业图，学术界此前缺乏统一可靠的小批量（mini-batch）工业级实现；其二是“有监督指标悖论（Supervised Metric Paradox）”，图聚类本质是无监督任务，但学术圈普遍默认仅汇报 ACC、NMI、ARI 等依赖人工标签的外在指标，迫使模型去拟合特定人为标注的语义类目，却忽视了真实无标签场景下衡量拓扑致密性与切割分离度的模块度（Modularity）和电导率（Conductance）；其三是工业图具有高度的异质性（如交易图、Web 图的边同质度 $\mathcal{H}_e < 0.25$）以及复杂的异构多模态表格特征（Tabular Attributes），传统图神经网络在这些场景中极易因跨类过平滑导致表征塌缩。

为了打破学术界创新与工业落地之间的鸿沟，南京大学与蚂蚁集团联合推出了首个支持工业级超大规模图的属性图聚类基准与模块化代码库 PyAGC。**核心 idea：将属性图聚类算法解构为模块化的“编码-聚类-优化（ECO）”统一架构，引入支持邻居采样的小批量训练与 Triton/PyTorch GPU 加速聚类，在涵盖 2.7K 到 1.11 亿节点、兼顾文本与异构表格特征的 12 个多样化数据集上，建立兼顾有监督对齐、无监督拓扑结构与系统运行开销的三维立体评测体系。**

## 方法详解

### 整体框架
PyAGC 将林林总总的图聚类方法解构并抽象为三个高度解耦的流水线阶段：表征编码（Representation Encoding, $\mathcal{E}$）、聚类映射（Cluster Projection, $\mathcal{C}$）与优化策略（Optimization Strategy, $\mathcal{O}$）。输入为属性图 $\mathcal{G}=(\mathcal{V},\mathcal{E},\bm{X})$，其中包含拓扑结构 $\bm{A}$ 与节点特征 $\bm{X}$。编码器将拓扑与属性融合成低维紧凑潜空间表征 $\bm{Z}$；聚类映射器将潜表征转化为硬划分或软分配概率矩阵 $\bm{P}\in[0,1]^{N\times K}$；最终在优化目标驱动下，通过联合端到端反向传播或解耦分阶段优化更新模型参数。

针对工业超大图场景，PyAGC 将全图计算改造为小批量计算：通过子图邻居采样（Neighbor Sampling）约束局部图卷积计算量，辅以基于子图的目标近似策略，摆脱对整图邻接矩阵存储与全图反向传播的依赖，实现显存消耗与图规模的彻底解耦。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入属性图<br/>拓扑结构 A 与节点特征 X"] --> B["阶段1：模块化表征编码<br/>参数化 GNN 或非参数化谱滤波"]
    B --> C["阶段2：灵活聚类映射<br/>可微原型/软分配或离散后验划分"]
    C --> D["阶段3：联合与解耦优化策略<br/>表征自监督损失与聚类目标协同引导"]
    D --> E["阶段4：工业级小批量训练与 GPU 加速引擎<br/>邻居采样近似解耦显存与 Triton 加速"]
    E --> F["输出高质图划分结果<br/>聚类分配矩阵 P 与三维评估指标"]
```

### 关键设计

**1. 模块化表征编码：参数化 GNN 与非参数化谱滤波的双轨适配**

传统图聚类模型往往将骨干网络与聚类模块深度硬编码耦合，难以横向对比表征容量对聚类的真实贡献。PyAGC 的编码模块 $\mathcal{E}(\bm{A},\bm{X};\Theta_{\mathcal{E}})$ 规范了统一的潜空间接口 $\bm{Z}\in\mathbb{R}^{N\times H}$，支持两类主流编码方式：
- **参数化编码器（Parametric Encoders）**：采用 GCN、GAT、GATv2、GraphSAGE、GIN 等可学习图神经网络，利用消息传递机制自适应捕获非线性拓扑与属性交互，满足复杂语义建模需求；
- **非参数化编码器（Non-Parametric Encoders）**：采用固定的低通图滤波器或自适应马尔可夫扩散核（如 SSGC、SAGSC、MS2CAG），无需训练参数（$\Theta_{\mathcal{E}}=\emptyset$），通过直接在图拉普拉斯算子上传播平滑特征，极快地生成低维嵌入，适合轻量级快速实验。

**2. 灵活聚类映射：可微原型分配与离散后验投影**

聚类映射器 $\mathcal{C}(\bm{Z};\Theta_{\mathcal{C}})$ 决定了从嵌入空间 $\bm{Z}$ 到聚类分配概率矩阵 $\bm{P}\in\mathbb{R}^{N\times K}$ 的转化机制，PyAGC 将其规范为可微与离散两大分支：
- **可微投影（Differentiable Projection）**：使聚类层直接接入神经网络计算图。包含基于 Softmax 的判别式投影（如 MinCut、DMoN、Neuromap）直接输出概率分布；以及基于可学习聚类原型的软分配机制（如 DAEGC、DinkNet），利用 Student's $t$ 分布计算节点与簇中心的相似度：
$$q_{ik}=\frac{(1+\|\bm{z}_i-\bm{\mu}_k\|^2/\alpha)^{-\frac{\alpha+1}{2}}}{\sum_{k'}(1+\|\bm{z}_i-\bm{\mu}_{k'}\|^2/\alpha)^{-\frac{\alpha+1}{2}}}$$
梯度的可微流动使得聚类损失能够直接反向传播微调编码器表征空间。
- **离散/后验投影（Discrete / Post-hoc Projection）**：聚类过程与表征学习完全解耦，固定编码器输出后，应用 KMeans、谱聚类或自表达子空间聚类（Subspace Clustering）完成节点离散分配。

**3. 联合与解耦优化策略：自监督表征与聚类导向的多目标协同**

PyAGC 将算法的损失目标形式化为双通道统一框架：
$$\min_{\Theta_{\mathcal{E}},\Theta_{\mathcal{C}}}\mathcal{L}_{\text{total}}=\mathcal{L}_{\text{rep}}(\bm{A},\bm{X},\bm{Z})+\lambda\mathcal{L}_{\text{clust}}(\bm{P},\bm{A})$$
其中 $\mathcal{L}_{\text{rep}}$ 负责表征几何流形监督（如邻接重构误差、互信息最大化、特征去冗余相关性、对比损失），$\mathcal{L}_{\text{clust}}$ 则引入聚类结构正则化（如自监督 KL 散度目标分布对齐、谱模块度最大化、Dilation+Shrink 方差压缩或 Map Equation 随机游走编码长度约束）。基于目标交互方式，支持先无监督预训练后离散聚类的**解耦训练（Decoupled Training）**与梯度双向闭环的**联合端到端训练（Joint Training）**。

**4. 工业级小批量训练与 GPU 加速引擎：击碎超大图的内存墙**

传统深度聚类算法普遍假设全图输入，对于包含上亿边和数千万节点的工业网络直接触发 OOM。PyAGC 首次在库级层面将 DAEGC、NS4GC、CCASSG、DinkNet 等全图算法全部工程重构为支持小批量（mini-batch）的生产级版本：
- **采样与目标局部化**：借助多跳邻居采样提取 mini-batch 计算子图，在局部子图内对两两相似度对比、邻接重构以及软分配目标做无偏或近无偏估算，从而使 GPU 显存占用稳定受控于采样 batch 大小，与全图节点总数 $N$ 完全解耦；
- **底层算子加速**：针对离散聚类中单线程 CPU KMeans 在 $N>10^6$ 时极为耗时的问题，利用 PyTorch 底层张量与 OpenAI Triton 自定义算子重构 GPU 加速聚类算子，大幅削减聚类阶段的耗时。

## 实验关键数据

### 主实验
PyAGC 选取 17 种代表性算法，在涵盖微型到亿级节点的 12 个真实数据集上进行了系统评测。在硬件受限（单张 32GB V100 GPU）场景下，传统全图算法在大型和海量数据集上全部 OOM 崩溃，而经过 PyAGC 小批量重构的算法实现了极佳的可扩展性与稳健性能。

下表摘录了 12 个数据集上各流派代表性方法的外在聚类指标 NMI 与 ACC（%）：

| 数据集 | 节点数 / 边同质度 | KMeans (NMI / ACC) | Node2Vec (NMI / ACC) | MS2CAG (NMI / ACC) | NS4GC (NMI / ACC) | DMoN (NMI / ACC) |
|---|---|---|---|---|---|---|
| **Cora** (学术) | 2,708 / 0.81 | 13.89 / 33.09 | 44.95 / 60.52 | 53.64 / 70.29 | **59.40** / **74.92** | 43.84 / 52.99 |
| **Physics** (学术) | 34,493 / 0.93 | 52.00 / 53.41 | 54.94 / 57.55 | 72.45 / **90.45** | **75.38** / 90.15 | 58.30 / 57.87 |
| **HM** (工业协同) | 46,563 / 0.16 | 10.17 / 14.12 | 7.60 / 13.28 | 9.75 / 15.06 | **15.28** / **18.40** | 7.59 / 12.32 |
| **Reddit** (社交) | 232,965 / 0.78 | 11.08 / 8.59 | 79.23 / 70.67 | 72.85 / 60.40 | 56.71 / 43.80 | 50.66 / 39.29 |
| **Pokec** (工业社交) | 1,632,803 / 0.43 | 1.41 / 1.91 | 31.92 / 16.62 | 2.77 / 2.27 | 7.19 / 3.19 | 8.42 / 4.40 |
| **WebTopic** (工业Web) | 2,890,331 / 0.22 | 2.45 / 9.63 | 5.80 / 10.71 | 7.77 / 12.38 | **10.05** / 15.69 | 7.49 / 12.70 |
| **Papers100M** (海量) | 111,059,956 / 0.57 | 37.77 / 15.16 | 51.29 / 25.31 | OOM / OOM | 49.83 / 22.52 | OOM / OOM |

*注：在 Papers100M 上，非参数化谱聚类与未经 PyAGC 改造的原生全图联合优化方法均显存溢出（OOM），唯有支持小批量自监督解耦训练的方法（如 NS4GC、CCASSG、S3GC、GAE）以及单轮轻量模型能顺利跑通。*

下表展示了兼顾结构密度与割边缘的无监督结构指标：模块度（Modularity $\mathcal{Q} \uparrow$）与电导率（Conductance $\mathcal{K} \downarrow$）（%）：

| 数据集 | 属性与同质度 | SSGC (Mod / Cond) | SAGSC (Mod / Cond) | NS4GC (Mod / Cond) | DMoN (Mod / Cond) | Neuromap (Mod / Cond) |
|---|---|---|---|---|---|---|
| **Cora** | 文本 / 0.81 | 72.60 / 10.84 | 55.76 / 27.61 | **75.08** / **8.49** | 71.81 / 12.63 | 74.02 / 10.96 |
| **HM** | 表格 / 0.16 | 4.85 / 69.42 | -2.96 / 75.53 | 5.11 / 85.63 | **12.54** / 66.99 | 6.29 / **20.28** |
| **Pokec** | 表格 / 0.43 | 16.94 / 80.09 | 50.01 / 49.02 | 15.98 / 82.72 | 22.67 / 76.06 | **31.71** / **65.39** |
| **Products** | 文本 / 0.81 | 80.58 / 16.41 | **84.56** / **12.62** | 77.89 / 19.34 | 68.35 / 28.76 | 70.59 / 23.49 |
| **WebTopic**| 表格 / 0.22 | 17.82 / 62.67 | 16.81 / 67.47 | 24.51 / 52.27 | **33.90** / 52.97 | 31.96 / **38.20** |
| **Papers100M**| 文本 / 0.57 | OOM / OOM | OOM / OOM | 42.44 / 54.51 | OOM / OOM | OOM / OOM |

### 消融实验
在附录 D 中，作者在四个不同尺度与同质性特性的数据集（Cora、HM、ArXiv、Pokec）上对骨干图编码器（GCN、SAGE、GIN、GAT、GATv2）进行了深度消融（以深层解耦方法 NS4GC 为例）：

| 数据集 | 编码器骨干 | NMI (%) ↑ | ACC (%) ↑ | 模块度 Mod (%) ↑ | 电导率 Cond (%) ↓ | 核心结论 |
|---|---|---|---|---|---|---|
| **Cora** (学术/高同质) | GCN | **59.40** | **74.92** | 75.08 | **8.49** | 高同质图上 GCN/GAT 平滑聚合优于 GIN |
|  | SAGE | 53.58 | 71.02 | 74.34 | 9.12 | - |
|  | GIN | 49.63 | 64.31 | 74.80 | 12.70 | 求和聚合在特征主导聚类时方差过大 |
|  | GAT | 57.51 | 73.77 | **75.12** | 9.04 | 注意力权重自适应滤波有效 |
| **HM** (工业/极度异质) | GCN | 10.93 | 14.73 | -0.57 | 87.21 | 跨类别过度平滑导致模块度为负 |
|  | SAGE | **15.28** | **18.40** | **5.11** | 85.63 | 均值聚合与邻居采样更抗噪声与异质性 |
|  | GIN | 8.42 | 14.90 | 3.25 | 86.10 | - |
|  | GAT | 12.05 | 17.57 | 10.91 | **78.40** | 注意力稀疏化有效抑制异质边干扰 |
| **Pokec** (工业/大规模) | GCN | 7.19 | 3.19 | 15.98 | 82.72 | - |
|  | SAGE | **12.00** | **4.88** | **23.81** | **76.54** | 大规模工业表格图上 SAGE 全面领先 |
|  | GIN | 7.00 | 3.69 | 16.33 | 81.20 | - |
|  | GAT | 6.09 | 3.03 | 16.72 | 82.65 | 参数开销大且无监督训练难度高 |

### 关键发现
- **工业图上的普遍崩溃**：在学术基准 Cora/Photo 上 NMI 普遍超过 60% 的一众先进方法，移步到工业异质图 HM（$\mathcal{H}_e=0.16$）与 Pokec 时性能断崖式下跌，大量模型 NMI 跌破 5%。这是因为工业图中拓扑连接并不等同于类别一致，强行拉近拓扑邻居导致了严重的类别边界模糊。
- **解耦架构胜过联合训练**：采用“自监督表征预训练 + 后验离散聚类”的深度解耦方法（如 NS4GC、CCASSG、S3GC）在工业场景下稳健性显著强于联合端到端优化方法（如 DAEGC、DinkNet）。联合训练容易在噪声图上发生伪标签自激循环与表征塌缩。
- **有监督与无监督指标严重脱钩**：在工业数据集（如 WebTopic 与 HM）上，针对标签优化的模型往往在结构模块度上表现极差（甚至出现负模块度）；反观专门优化拓扑谱划分的 DMoN 和 Neuromap，尽管在人工标签 NMI 上不起眼，却切出了拓扑结构极密且边界割边极少的社区簇（如 DMoN 在 HM 上达到最高的 12.54% 模块度）。这表明标签反映的往往是业务上的单一分类视角，而非图拓扑内生凝聚的群组结构。
- **超大规模图小批量吞吐极高**：在 1.11 亿节点的 Papers100M 上，经过小批量优化的 GAE 单轮训练仅耗时 0.67 小时，NS4GC 仅耗时 1.24 小时，峰值 GPU 显存压制在 13.97 GB，单张 32GB V100 即可稳定跑通，彻底证明深度图聚类可落地于工业级高频离线再训练流水线。

## 亮点与洞察
- **解构统一的标准范式**：将杂乱繁复的属性图聚类算法抽象为清晰正交的 Encode-Cluster-Optimize（ECO）三元架构，极大地降低了新算法的原型开发和公平消融成本。
- **填补工业异构与大规模空白**：打破长期以来的“Cora 化”学术自嗨，率先引入电商、社交和互联网搜索三大工业真实图，并提供了真正生产可用、带邻居采样的小批量端到端实现。
- **立体的无监督评测导向**：直面工业落地无标签的现实困境，将模块度与电导率提级为一等公民指标，修正了以往以监督指标一刀切掩盖图拓扑社区质量的评测偏见。

## 局限与展望
- **局限性**：当前基准主要聚焦于静态同构图（Static Homogeneous Graphs），尚未扩展至真实业务中极为普遍的异构信息网络（HIN）、多重关系图（Multiplex Graphs）和动态时序图；此外，在超大规模图上仍受限于固定聚类数 $K$ 的超参设定，缺乏自动确定最优社区粒度的机制。
- **改进与未来方向**：
  1. 探索能够抵御异质性噪声与过平滑的专用异质图神经网络编码器；
  2. 针对无标签工业环境，研发高置信度的纯无监督模型选择与超参自适应检验算法；
  3. 研制面向属性图聚类的通用图基础大模型（Graph Foundation Models），使预训练表征无需微调即可跨图迁移推断高质量社群。

## 相关工作与启发
- **vs DGCBench**：DGCBench 首次尝试将深度图聚类算法统一到标准代码框架，但其评测依然沿袭学术圈全图批处理（Full-batch）和小规模数据集评测范式。PyAGC 从架构设计之初便全面拥抱工业落地，不仅引入 1.11 亿节点海量图与复杂表格特征，更重构了全套生产级小批量采样与 GPU 加速算子。
- **vs GraphLand**：GraphLand 是首个专注工业图机器学习的基准，但主要聚焦于节点分类与链接预测等半监督/有监督任务。PyAGC 吸收了 GraphLand 的工业图谱资产（HM、Pokec、WebTopic），将其开拓并纵深推入完全无监督的属性图聚类前沿。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次构建面向工业级落地与超大规模的属性图聚类生产级评测基准，提出 ECO 统一范式并落地小批量架构。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 12 个横跨 5 个数量级的大规模数据集、17 种主流算法对比，全面覆盖有监督、拓扑结构与算力开销评测。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑结构严密，问题陈述一针见血，对图机器学习领域的基准痛点剖析深刻透彻。
- 价值: ⭐⭐⭐⭐⭐ 彻底打破学术算法与工业亿级图部署的技术断层，为图学习与无监督社区发现社区提供了极具工程与学术价值的开源基础设施。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] DHG-Bench: A Comprehensive Benchmark for Deep Hypergraph Learning](../../ICLR2026/graph_learning/dhg-bench_a_comprehensive_benchmark_for_deep_hypergraph_learning.md)
- [\[ICLR 2026\] GDGB: A Benchmark for Generative Dynamic Text-Attributed Graph Learning](../../ICLR2026/graph_learning/gdgb_a_benchmark_for_generative_dynamic_text-attributed_graph_learning.md)
- [\[NeurIPS 2026\] EMERGE: A Benchmark for Updating Knowledge Graphs with Emerging Textual Knowledge](https://papernotes.org/NeurIPS2026/graph_learning/emerge_a_benchmark_for_updating_knowledge_graphs_with_emerging_textual_knowledge/)
- [\[ICLR 2026\] Graph Tokenization for Bridging Graphs and Transformers](../../ICLR2026/graph_learning/graph_tokenization_for_bridging_graphs_and_transformers.md)
- [\[ICLR 2026\] Bridging Input Feature Spaces Towards Graph Foundation Models](../../ICLR2026/graph_learning/bridging_input_feature_spaces_towards_graph_foundation_models.md)

</div>

<!-- RELATED:END -->
