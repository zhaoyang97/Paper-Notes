---
title: >-
  [论文解读] GraphVec: Cross-Domain Graph Vectorization for Graph-Level Representation Learning
description: >-
  [ICLR 2027][图学习][跨领域图表示学习] 本文提出不依赖大语言模型的跨领域图向量化模型 GraphVec，通过多尺度全局关系谱特征、最大密度正交均值对齐以及分层参考分布编码，将不同领域的异构图映射到统一固定维度的向量空间，在跨领域少样本图分类和图聚类任务上持续超越现有图预训练与图基础模型基线。
tags:
  - "ICLR 2027"
  - "图学习"
  - "跨领域图表示学习"
  - "图向量化"
  - "谱嵌入对齐"
  - "参考分布学习"
  - "图基础模型"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/graph_learning/graphvec_cross-domain_graph_vectorization_for_graph-level_representation_learnin/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/graph_learning/graphvec_cross-domain_graph_vectorization_for_graph-level_representation_learnin/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# GraphVec: Cross-Domain Graph Vectorization for Graph-Level Representation Learning

**会议**: ICLR 2027  
**arXiv**: [2602.04244](https://arxiv.org/abs/2602.04244)  
**OpenReview**: [https://openreview.net/forum?id=2lFqeLZcwb](https://openreview.net/forum?id=2lFqeLZcwb)  
**领域**: 图学习  
**关键词**: 跨领域图表示学习, 图向量化, 谱嵌入对齐, 参考分布学习, 图基础模型  
**网页版**: [https://papernotes.org/ICLR2027/graph_learning/graphvec_cross-domain_graph_vectorization_for_graph-level_representation_learnin/](https://papernotes.org/ICLR2027/graph_learning/graphvec_cross-domain_graph_vectorization_for_graph-level_representation_learnin/)  

## 一句话总结
本文提出不依赖大语言模型的跨领域图向量化模型 GraphVec，通过多尺度全局关系谱特征、最大密度正交均值对齐以及分层参考分布编码，将不同领域的异构图映射到统一固定维度的向量空间，在跨领域少样本图分类和图聚类任务上持续超越现有图预训练与图基础模型基线。

## 研究背景与动机
图级别表示学习（graph-level representation learning）在分子性质预测、社交网络分析和视觉结构理解等任务中具有基础作用。然而，传统的图神经网络与图自监督方法（如 GraphCL、InfoGraph、GCC）大多针对单一数据集从头训练或微调，无法跨数据集复用历史知识。近年来兴起的图提示学习（如 GraphPrompt、GPF、EdgePrompt）虽然缩小了预训练与下游任务的差距，但主要仍局限于单数据集内部；而新兴的图基础模型（GFM）则面临两难：基于大语言模型（LLM）的方案（如 OFA、GOFA）需要将图结构和数值节点属性强行文本化，不仅计算开销高昂，还会丢失精细拓扑信息，甚至在纯数值属性图上引发严重的表示坍缩；非 LLM 方案（如 GFT、RiemannGFM、BRIDGE）则大多偏重节点级任务，面向图级任务时通常只做简单的全局池化，难以应对跨领域迁移。

构建通用跨领域图级表示模型的核心矛盾在于三重异构性：不同领域的图数据集在节点属性语义与维度上完全不可比（例如分子图中的化学性质与社交网络中的用户画像）；许多社交网络图甚至完全缺失节点属性，而常用的度特征等启发式构造又与有属性数据集的语义空间脱节；即便编码出节点嵌入，常规的均值或求和池化也会抹平节点嵌入的分布形态，造成严重的信息损失。因此，如何在不借助语言模型的前提下，为来自任意领域、维度各异甚至无属性的图构造统一的输入表征并保留完整的图级分布信息，是本文要解决的核心问题。

本文的切入角度是放弃直接对齐不可比的原始属性，转而刻画每个数据集内部节点之间的相对相似关系，因为样本间的核相似度矩阵天生具备平移、旋转和尺度不变性。**核心 idea：利用多尺度高斯核在数据集全体节点上构建全局关系图并提取截断 SVD 谱嵌入，再通过带单调收敛保证的最大密度正交变换对齐不同数据集的谱特征均值，最后经由 GIN 与 Graph Transformer 骨干配合每层的分层参考分布（MMD）编码，将异构图映射为可直接用于下游任务的固定维度向量。**

## 方法详解

### 整体框架
GraphVec 接收来自 $M$ 个不同领域的图数据集作为输入（允许各数据集节点属性维度不同或完全缺失），最终为任意图输出一个固定维度的向量表示 $\mathbf{g}_i^{(j)} \in \mathbb{R}^r$，可直接送入线性分类器或谱聚类算法完成下游任务。整个流程分为四个阶段：首先在每个数据集的全部节点上构造多尺度全局相似图并做截断 SVD 得到领域无关的谱特征；随后用最大密度正交均值对齐消除 SVD 的符号与排序歧义，拉齐跨数据集特征分布；接着通过并行的局部 GIN 与全局 Graph Transformer 联合编码节点表示；最后在骨干网络的每一层挂载参考分布模块，以负核 MMD 相似度汇总分层分布信息，并与全局池化向量拼接形成最终图向量。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多领域异构图数据集<br/>（不同维度或无属性）"] --> B["多尺度全局关系谱特征<br/>多带宽高斯核构建全局图 + 截断 SVD"]
    B --> C["最大密度正交均值对齐<br/>迭代 Procrustes 旋转消除符号歧义"]
    C --> D["GIN-GT 局部与全局联合编码<br/>Q 路并行 GIN + Graph Transformer 拼接"]
    D --> E["分层参考分布编码<br/>逐层负核 MMD 相似度 + 全局池化拼接"]
    E --> F["跨数据集对比预训练<br/>监督 SCL / 无监督 UCL"]
    F --> G["固定维度通用图向量<br/>下游少样本分类 / 图聚类"]
```

### 关键设计

**1. 多尺度全局关系谱特征：消除跨领域属性语义与维度差异**

直接拼接或线性降维（如 PCA）不同领域的原始节点属性无法弥合语义鸿沟，且在无属性图上难以统一。GraphVec 将每个数据集 $\mathcal{G}_j$ 中所有图的节点拼接起来，以节点间欧氏距离的全局均值 $\mu$ 做自适应归一化，并用 $Q$ 个不同带宽参数 $\lambda_q$（默认取 $\{0.25, 0.5, 1, 2, 5, 10\}$）构建多尺度高斯核全局相似矩阵：

$$
\mathbf{K}_{\lambda_q}^{(j)} = \left[\exp\left(-\frac{\|\mathbf{x}_u - \mathbf{x}_v\|_2^2}{2\lambda_q \mu^2}\right)\right]_{u,v=1}^{\bar{N}_j}
$$

随后对每个全局相似矩阵做截断 SVD，取前 $\bar{d}$（默认 32）个奇异向量与奇异值平方根的乘积 $\mathbf{Z}_{\lambda_q}^{(j)} = \mathbf{U}_{\bar{d}}\mathbf{\Sigma}_{\bar{d}}^{1/2}$，并将 $Q$ 个尺度的结果拼接为维度统一的节点输入矩阵。由于核矩阵仅依赖归一化后的节点相对距离，天然对原始属性的平移、旋转和缩放保持不变；对于缺失节点属性的数据集，先对每个带自环的邻接矩阵 $\mathbf{A}_i^{(j)} + \mathbf{I}$ 做截断 SVD 生成结构初始特征，再走完全相同的多尺度全局图流程，从而将有属性图与无属性图纳入同一框架。面对大规模图集时，采用 Nyström 近似与分块计算来降低核矩阵构造与分解开销。

**2. 最大密度正交均值对齐：解决 SVD 符号与特征空间错位**

截断 SVD 得到的奇异向量存在任意符号翻转问题，且当奇异值相近时对应向量的排列顺序不稳定，这会导致结构相似的两个数据集在谱嵌入空间中指向完全不同的方向，妨碍跨领域学习与推理。GraphVec 为每个数据集（在每个核尺度下）引入一个正交变换矩阵 $\mathbf{R}_j \in \mathbb{R}^{\bar{d} \times \bar{d}}$（满足 $\mathbf{R}_j^\top \mathbf{R}_j = \mathbf{I}_{\bar{d}}$），在严格保留核内积与几何结构的前提下，通过最大化所有数据集均值向量 $\bm{\mu}_j$ 的核密度估计总和来对齐特征空间：

$$
\max_{\mathbf{R}_j^\top \mathbf{R}_j = \mathbf{I}_{\bar{d}}} \frac{1}{M}\sum_{i=1}^{M}\sum_{j=1}^{M}\exp\left(-\gamma \|\mathbf{R}_i \bm{\mu}_i - \mathbf{R}_j \bm{\mu}_j\|_2^2\right)
$$

由于目标函数包含指数项和正交约束，作者构造了带近端项 $\eta$ 的代理目标，将每轮更新解耦为各数据集独立的经典正交 Procrustes 子问题，仅需对小型矩阵做 SVD 即可得到闭式解 $\mathbf{R}_i^{(t)} = \mathbf{U}_i \mathbf{V}_i^\top$，并在 Theorem 3.1 中证明只要 $\eta > 4\gamma\nu^4 M^{3/2} + \nu^2 M$，目标函数单调不减且任意聚点均为驻点。下游推理阶段（如少样本分类）只需冻结预训练数据集的均值与旋转矩阵，用同一算法分别对齐下游训练集与测试集的均值即可，无需修改骨干参数。

**3. GIN-GT 局部与全局联合编码：融合邻域结构与全图交互**

为了同时捕获分子或局部子图中的精细拓扑模式以及社交网络中的长程依赖，骨干网络采用串联与拼接结合的混合编码结构。具体而言，每个核尺度对应的谱特征先分别送入独立的 3 层 GIN 编码器提取局部邻域表示，随后再输入 3 层 Graph Transformer（每层 4 头自注意力）对图内所有节点对进行全局交互推理。最终节点表示由 Graph Transformer 的输出与 GIN 的输出直接拼接而成，既保留了纯局部消息传递的归纳偏置，又补充了全局结构上下文，避免了单一 GNN 过平滑或纯 Transformer 丢失局部邻域的问题。

**4. 分层参考分布编码：超越全局池化的多尺度分布读出**

常规均值或最大池化会把整张图的节点嵌入压缩为单一统计量，丢失节点在隐空间中的分布形状。GraphVec 将参考分布学习扩展为逐层机制：在 GIN 和 Graph Transformer 的每一层 $l$ 都配备 $R$ 个可学习的离散参考分布（每个 $\mathbf{V}_b^{(l)} \in \mathbb{R}^{m \times d}$ 包含 $m$ 个可学习参考节点，默认 $R=64$），通过高斯核诱导的负最大均值差异（MMD）度量当前图的节点嵌入矩阵 $\mathbf{H}_i^{(j,l)}$ 与各参考分布的相似度：

$$
s_{i,b}^{(j,l)} = -\mathrm{MMD}\left(\mathbf{H}_i^{(j,l)}, \mathbf{V}_b^{(l)}\right) = -\left\|\frac{1}{n_i}\sum_{p=1}^{n_i}\phi\left(\mathbf{h}_p^{(j,l)}\right) - \frac{1}{m}\sum_{q=1}^{m}\phi\left(\mathbf{v}_q^{(b,l)}\right)\right\|_2
$$

将所有层的相似度向量 $\mathbf{s}_i^{(j)}$ 拼接起来，再与最终节点嵌入的常规池化向量 $\mathbf{p}_i^{(j)}$ 拼接，即得到最终的图表示 $\mathbf{g}_i^{(j)} = \mathbf{s}_i^{(j)} \| \mathbf{p}_i^{(j)}$。与只在末端做一次池化不同，这种逐层分布比对同时刻画了浅层局部、中层子结构和深层全局的节点分布特征，而且核参数 $\gamma$ 与参考分布均在预训练中端到端学习。作者还在 Theorem 3.2 中给出了整个网络的 Rademacher 复杂度泛化误差界，表明泛化界随训练图总数 $MN$ 增大而收紧，且对单图节点数 $n$ 不敏感（包含 $1/\sqrt{n}$ 因子），同时关于参考分布数 $R$ 仅呈 $\mathcal{O}(\sqrt{\gamma R})$ 温和增长。

### 损失函数 / 训练策略
为统一不同数据集类别数各异的问题并避免频繁更换分类头，GraphVec 采用跨数据集的对比预训练目标，支持监督与无监督两种模式。监督预训练使用监督对比损失（SCL），在每个数据集内部拉近同类图向量的余弦相似度、推远异类样本；无监督预训练则使用无监督对比损失（UCL），在构建全局多图前通过随机删点（0.1）、扰动边（0.1）和子图采样构造正样本视图。实现上采用 6 个高斯核带宽、SVD 维度 $\bar{d}=32$、GIN 隐层 128、GT 每头 48 维；骨干参数与参考分布用 Adam（学习率 $\alpha_1=5\times 10^{-4}$，权重衰减 $10^{-5}$）训练 50 epoch，参考层的高斯核参数 $\gamma$ 单独使用较大学习率 $\alpha_2=0.1$，batch size 为 64。下游少样本分类时冻结预训练编码器，仅在生成的图向量上训练一个线性 Softmax 分类器（500 epoch，学习率 $10^{-3}$）；图聚类则直接对图向量执行谱聚类。

## 实验关键数据

### 主实验
论文在 13 个跨领域图数据集（涵盖生物化学、社交网络与计算机视觉）上与超过 15 个基线方法对比，核心包括同域留一法 50-shot 分类、跨领域少样本分类（在 5 个生化数据集上预训练后迁移到社交网络与视觉图）以及图聚类。

**表 1：5 个生化数据集上的 50-shot 图分类准确率（%，GraphVec 为留一法跨数据集预训练）**

| 范式 | 方法 | ENZYMES | DD | NCI1 | NCI109 | Mutagenicity | Average |
|------|------|---------|----|------|--------|--------------|---------|
| 单数据集预训练+微调 | SimGRACE + EdgePrompt+ | 32.67 ± 2.53 | 67.72 ± 1.62 | 67.07 ± 1.96 | 66.53 ± 1.30 | 68.31 ± 1.36 | 60.46 |
| 单数据集预训练+微调 | SimGRACE + GPF-plus | 27.33 ± 2.01 | 67.20 ± 1.56 | 61.61 ± 2.89 | 62.84 ± 0.23 | 67.69 ± 0.64 | 57.33 |
| 单数据集表示学习 | GraphCL | 30.50 ± 1.16 | 62.89 ± 2.19 | 62.49 ± 1.95 | 61.68 ± 0.93 | 66.62 ± 1.87 | 56.84 |
| 跨数据集预训练 | BRIDGE | 36.67 ± 5.96 | 64.95 ± 3.38 | 63.50 ± 2.27 | 61.78 ± 1.63 | 65.12 ± 2.83 | 58.40 |
| 跨数据集预训练 | GFT | 34.61 ± 3.12 | 56.00 ± 1.77 | 59.16 ± 6.25 | 60.50 ± 2.71 | 67.82 ± 3.18 | 55.61 |
| 跨数据集预训练 | RiemannGFM | 34.27 ± 1.72 | 68.74 ± 1.31 | 55.10 ± 2.24 | 59.86 ± 1.30 | 62.56 ± 4.04 | 56.11 |
| 跨数据集预训练 | **GraphVec（监督）** | **51.00 ± 3.22** | **75.94 ± 2.70** | **67.32 ± 1.51** | **67.90 ± 1.67** | **68.57 ± 1.62** | **66.14** |
| 跨数据集预训练 | **Unsupervised GraphVec** | 48.33 ± 2.36 | 74.02 ± 1.26 | 66.11 ± 2.30 | 64.34 ± 2.38 | 68.38 ± 2.88 | 64.23 |

**表 2：生化预训练迁移至社交网络（无属性）与计算机视觉图的少样本分类准确率（%）**

| 方法 | COLLAB (50-shot) | REDDIT-B (50-shot) | IMDB-B (50-shot) | IMDB-M (50-shot) | Letter-med (50-shot) | COIL-RAG (5-shot) | Cuneiform (1-shot) |
|------|------------------|--------------------|------------------|------------------|----------------------|-------------------|--------------------|
| EdgePrompt+ | **68.76 ± 1.60** | 74.60 ± 1.60 | **71.17 ± 1.07** | 46.60 ± 0.50 | 74.66 ± 1.69 | 5.60 ± 0.21 | 18.22 ± 0.72 |
| OFA (LLM-GFM) | 33.07 ± 0.43 | 50.02 ± 0.99 | 51.06 ± 0.67 | 34.33 ± 0.50 | 20.19 ± 0.37 | 20.48 ± 0.79 | 19.94 ± 0.67 |
| GOFA (LLM-GFM) | 38.31 ± 1.02 | OOM | 49.49 ± 0.84 | 34.67 ± 0.61 | 11.11 ± 0.25 | 3.84 ± 0.18 | 6.25 ± 0.31 |
| SAMGPT | 67.20 ± 0.91 | 55.77 ± 0.90 | 49.50 ± 0.50 | 46.00 ± 6.30 | 56.90 ± 0.74 | 57.34 ± 1.66 | 52.00 ± 6.96 |
| GFT+DiffPool | 63.44 ± 1.35 | OOM | 65.83 ± 1.12 | 46.30 ± 0.94 | 37.83 ± 0.71 | 7.68 ± 0.42 | 10.34 ± 0.39 |
| BRIDGE | 54.52 ± 3.73 | 57.80 ± 8.79 | 50.20 ± 6.27 | 36.60 ± 5.48 | 35.40 ± 2.09 | 27.02 ± 6.90 | 23.07 ± 9.42 |
| **GraphVec（监督）** | 68.09 ± 2.99 | **81.52 ± 1.50** | 68.39 ± 4.06 | **46.70 ± 0.99** | **85.60 ± 1.44** | **74.20 ± 0.77** | **55.86 ± 8.15** |
| **Unsupervised GraphVec** | 64.82 ± 1.87 | 80.62 ± 2.18 | 66.61 ± 1.66 | 45.00 ± 1.81 | 80.63 ± 1.87 | 72.22 ± 1.66 | 53.79 ± 5.97 |

在图聚类任务（表 3）中，直接对 GraphVec 输出向量做谱聚类在 5 个基准上全面刷新最优：例如在 REDDIT-BINARY 上 ACC/NMI 达到 71.6%/20.7%（对比此前最优 GLCC 的 67.6%/9.2% 与 AMGC 的 64.3%/12.1%），在 REDDIT-MULTI 上 ACC 达到 40.0%（AMGC 为 35.5%），在 ENZYMES 上达到 29.1%/7.7%（AMGC 为 26.7%/5.2%）。此外，去掉参考分布层并用节点对比损失重训后，GraphVec 在 Cora、CiteSeer、PubMed 和 ogbn-arxiv 的 5-shot 跨数据集节点分类上同样全面超越 EdgePrompt+（分别为 58.66%、45.45%、65.72%、23.75%）。

### 消融实验
作者在 7 个跨领域图分类数据集上拆解了最大密度正交均值对齐与分层参考分布层的作用，并在计算机视觉图上对比了输入特征构造方案（附录 H.9 与 H.14）。

| 配置 | 7 数据集平均准确率 (%) | Letter-med (%) | COIL-RAG (%) | Cuneiform (%) | 说明 |
|------|------------------------|----------------|--------------|---------------|------|
| **Full GraphVec** | **68.62** | **85.60 ± 1.44** | **74.20 ± 0.77** | **55.86 ± 8.15** | 完整模型 |
| w/o 参考分布层（仅均值池化） | 63.95 | 83.17 ± 0.99 | 72.87 ± 1.26 | 41.04 ± 3.64 | 均分掉 4.67%，Cuneiform 掉 14.82% |
| w/o 均值对齐 | 64.37 | 81.87 ± 1.31 | 72.14 ± 0.35 | 42.87 ± 5.18 | 均分掉 4.25%，Cuneiform 掉 12.99% |
| w/o 对齐 & w/o 参考分布层 | 63.16 | - | - | - | 均分累计掉 5.46% |
| 特征替换为原始属性（补零） | - | 55.33 ± 1.78 | 58.12 ± 1.97 | 33.56 ± 3.52 | 视觉图大幅下滑 16%–30% |
| 特征替换为 PCA 降维 | - | 56.73 ± 1.93 | 10.29 ± 0.45 | 28.05 ± 7.07 | 线性降维在 COIL-RAG 上崩溃 |

### 关键发现
- **全局多图特征构造是跨领域迁移的基石**：相比直接补零或 PCA 对齐维度，多尺度高斯核谱特征在视觉数据集上带来 16% 至 64% 的巨大差距；且与 AnyGraph 的原始属性 SVD 对齐相比，本文对齐策略在 COIL-RAG（74.20% vs. 29.05%）和 Cuneiform（55.86% vs. 10.46%）上优势悬殊。
- **参考分布层与正交对齐贡献均衡且互补**：单独去掉参考分布层或均值对齐都会使 7 数据集均分下降超过 4.2 个百分点，尤其在极少样本（1-shot Cuneiform）和结构复杂的社交图上掉点最明显；同时仅用单一 GIN 或 GT 骨干在 5 个生化数据集上均明显落后于完整 GraphVec。
- **超参数呈现清晰的安全区间**：模型对对比温度 $\tau$、对齐参数 $\gamma$ 和参考分布数量 $R$ 较不敏感，但对 SVD 维度 $\bar{d}$ 和骨干深度敏感——$\bar{d}$ 超过 32 后在 COIL-RAG（$\bar{d}=128$ 时骤降至 3.37%）和 Cuneiform 上会出现严重噪声退化，骨干深度保持 $(l_{\mathrm{GIN}}, l_{\mathrm{GT}})=(3,3)$ 最稳健。
- **无监督预训练与预训练规模效应良好**：Unsupervised GraphVec 无需图标签即可在 5 个生化数据集上拿到 64.23% 均分（远超所有单数据集提示与跨领域基线），且随着预训练数据集数量从 1 增至 4，下游 ENZYMES 准确率持续攀升；在 50% 测试图随机增删 10% 边的噪声扰动下性能仅轻微下降。

## 亮点与洞察
- **把「跨领域特征对齐」转化为「数据集内相对关系图 + 正交密度对齐」**：不强行把数值属性转成自然语言，而是用多尺度核相似度剥离绝对量纲与语义，再用有严格收敛证明的 Procrustes 迭代消除 SVD 符号与排序歧义，既避开了 LLM 表示坍缩和 OOM，又统一了有属性图与无属性图。
- **分层 MMD 参考分布读出**：把参考分布从末端池化前移到 GIN 和 GT 的每一层，用可学习离散分布作为「锚点」度量节点嵌入分布，相比全局均值池化保留了多尺度分布几何，是提升图级区分度与 1-shot/5-shot 表现的关键。
- **兼顾理论完备性与实用性**：不仅证明了最大密度对齐的单调收敛和驻点性质，还推导了覆盖 GIN、GT 与参考分布层的 Rademacher 泛化界，清晰解释了为何模型能同时泛化到小图（ENZYMES）和大图（REDDIT）。
- **可迁移思路**：多尺度核全局图 + 正交均值对齐的范式原则上可迁移到任何跨表/跨模态异构表格与关系数据预训练场景，只要样本间能定义合理距离即可统一特征空间。

## 局限与展望
- **不支持零样本分类（作者承认）**：由于完全不引入语言模型或类别文本语义，GraphVec 无法做 zero-shot 推理，下游分类仍需要至少 1-shot 标注来训练线性头；作者计划未来结合跨模态文本对齐补齐这一短板。
- **内存开销偏高**：虽然训练耗时短于 ProNoG 和 BRIDGE（在 deezer_ego_net 上 899s vs. 1195s/1600s），但构建和存储全局相似图带来了显著的内存峰值（deezer_ego_net 上 RAM 峰值达 46.42 GB，对比基线约 1.1–1.3 GB）；尽管可用 Nyström 近似和分块缓解，但在超大规模图集上仍需更轻量的稀疏图构造策略。
- **对测试集批量对齐的依赖**：下游推理需要在测试集节点上构造跨核矩阵并运行均值对齐算法（Algorithm 3），意味着默认假设测试图以批次形式可用，对单张图实时在线流式推理（online single-graph inference）场景的适配尚未讨论。
- **SVD 截断维度的敏感性**：实验显示当 $\bar{d}$ 增大到 64 或 128 时，小样本视觉图集（COIL-RAG、Cuneiform）性能断崖式下跌，如何根据数据集规模与有效秩自适应选择 $\bar{d}$ 值得进一步研究。

## 相关工作与启发
- **vs OFA / GOFA（LLM-based GFM）**：后者将图结构和节点属性转化为文本提示交给 LLM 编码，支持零样本但在数值属性图上易发生表示坍缩且在大图（如 REDDIT-B）上 OOM；GraphVec 完全无 LLM，通过核谱关系保留数值与拓扑信息，在跨领域数值图上大幅领先，代价是不支持零样本。
- **vs GFT / RiemannGFM / BRIDGE（非 LLM 图基础模型）**：它们主要围绕节点级任务或树/流形结构词表设计，迁移到图级任务时多依赖均值池化或 DiffPool；GraphVec 专为图级向量化设计，通过多尺度全局图与逐层参考分布编码在图级分类与聚类上显著胜出。
- **vs AnyGraph**：两者都用到 SVD 统一维度，但 AnyGraph 直接对原始节点属性做 SVD，难以克服不同领域间的语义错位；GraphVec 先在核空间构造领域无关的全局关系图再做最大密度正交均值对齐，在跨域视觉图上高出 40+ 个百分点。
- **vs EdgePrompt+ / GPF-plus（图提示学习）**：图提示方法侧重在单数据集预训练后学习任务适配提示，虽然在社交网络 COLLAB/IMDB-B 上凭借同域适配略占优势，但跨领域或极少样本（5-shot COIL-RAG、1-shot Cuneiform）表现较弱；GraphVec 无需复杂提示调优，仅靠线性分类器即可实现强跨领域泛化。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 多尺度全局核谱特征、带收敛证明的最大密度正交对齐与逐层参考分布读出的组合思路清晰且自洽，为无 LLM 跨领域图级基础模型提供了有说服力的路线。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 13 个跨领域图数据集、15+ 基线，兼顾少样本图分类、图聚类、节点分类扩展、消融、核函数对比、噪声鲁棒性、可扩展性与资源开销分析。
- 写作质量: ⭐⭐⭐⭐☆ 动机阐述清楚，公式与理论证明（收敛性、泛化界）完整，主体与附录配合紧凑，唯正文篇幅压缩使较多重要消融放到了附录。
- 价值: ⭐⭐⭐⭐☆ 对跨领域图表示学习与无文本数值图基础模型具有较高参考价值，但在在线单图推理和内存效率上仍有工程优化空间。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] T-GINEE: A Tensor-Based Multilayer Graph Representation Learning](../../ICML2026/graph_learning/t-ginee_a_tensor-based_multilayer_graph_representation_learning.md)
- [\[AAAI 2027\] Collaboration without Representation Alignment: Sparse Prediction Topology Learning for Vertical Graph Views](../../AAAI2027/graph_learning/collaboration_without_representation_alignment_sparse_prediction_topology_learni.md)
- [\[ICLR 2026\] On the Trade-off Between Expressivity and Privacy in Graph Representation Learning](../../ICLR2026/graph_learning/on_the_trade-off_between_expressivity_and_privacy_in_graph_representation_learni.md)
- [\[ICLR 2026\] Temporal Graph Thumbnail: Robust Representation Learning with Global Evolutionary Skeleton](../../ICLR2026/graph_learning/temporal_graph_thumbnail_robust_representation_learning_with_global_evolutionary.md)
- [\[ICLR 2026\] Multi-Domain Riemannian Graph Gluing for Building Graph Foundation Models](../../ICLR2026/graph_learning/multi-domain_riemannian_graph_gluing_for_building_graph_foundation_models.md)

</div>

<!-- RELATED:END -->
