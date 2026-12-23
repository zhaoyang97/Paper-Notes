---
title: >-
  [论文解读] Heterogeneous Graph Learning for Scene Graph Prediction in 3D Point Clouds
description: >-
  [ECCV 2024][3D表示与场景理解][3D场景图] 提出 3D-HetSGP 框架，将3D场景图预测建模为异构图学习问题，通过两阶段的异构图结构学习（HGSL）和异构图推理（HGR），解决了现有同构全连接图方法中不加区分的消息传递导致的次优性能问题。 领域现状：3D场景图预测（3D Scene Graph Prediction…
tags:
  - "ECCV 2024"
  - "3D表示与场景理解"
  - "3D场景图"
  - "异构图学习"
  - "点云理解"
  - "关系预测"
  - "图结构学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/3d_understanding/heterogeneous_graph_learning_for_scene_graph_prediction_in_3d_point_clouds/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/3d_understanding/heterogeneous_graph_learning_for_scene_graph_prediction_in_3d_point_clouds/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Heterogeneous Graph Learning for Scene Graph Prediction in 3D Point Clouds

**会议**: ECCV 2024  
**代码**: 无  
**领域**: 3D表示与场景理解  
**关键词**: 3D场景图, 异构图学习, 点云理解, 关系预测, 图结构学习  
**网页版**: [https://papernotes.org/ECCV2024/3d_understanding/heterogeneous_graph_learning_for_scene_graph_prediction_in_3d_point_clouds/](https://papernotes.org/ECCV2024/3d_understanding/heterogeneous_graph_learning_for_scene_graph_prediction_in_3d_point_clouds/)  

## 一句话总结

提出 3D-HetSGP 框架，将3D场景图预测建模为异构图学习问题，通过两阶段的异构图结构学习（HGSL）和异构图推理（HGR），解决了现有同构全连接图方法中不加区分的消息传递导致的次优性能问题。

## 研究背景与动机

**领域现状**：3D场景图预测（3D Scene Graph Prediction, SGP）旨在从3D场景（通常是点云输入）中识别物体，并预测物体之间的语义和空间关系，最终生成结构化的场景图表示（节点=物体，边=关系）。现有方法如3DSSG、SGGPoint等通常将场景构建为一个全连接的同构图（homogeneous graph），在所有物体节点之间进行消息传递来学习关系表征。

**现有痛点**：全连接同构图的消息传递存在两个关键问题：(1) **不加区分的信息传播**——不管两个物体之间是否真的存在有意义的关系，都会进行消息传递，导致噪声信息的大量引入。比如房间远端的两个不相关物品也会互相传递特征，稀释了真正有关系的物体对之间的信号。(2) **边类型的同质化**——所有边被当作同一类型处理，但实际上"桌子上有杯子"（支撑关系）和"椅子旁边有桌子"（空间邻近关系）在语义上是完全不同类型的关系，应该用不同的消息传递方式处理。

**核心矛盾**：场景图的边天然具有不同的类型和方向性，但现有方法用同构图建模忽略了这种异构性。全连接图虽然保证了不遗漏任何可能的关系，但引入了大量噪声边，且计算复杂度随物体数量平方增长。

**本文目标** (1) 如何自动识别图中不同类型的边（有关系 vs 无关系，不同类型的关系）；(2) 如何根据边类型进行差异化的消息传递；(3) 如何在图结构学习和图推理之间形成有效的协同。

**切入角度**：作者认为应该先学习图的结构（哪些边存在、每条边是什么类型），再在学好的异构图上进行消息传递和关系预测。这对应了两个阶段：图结构学习（去除噪声边并分类边类型）和图推理（在清洁的异构图上做高效消息传递）。

**核心 idea**：将3D场景图预测分解为"异构图结构学习 + 异构图推理"两阶段，通过有向边类型预测和类型化消息传递来提升场景图质量。

## 方法详解

### 整体框架

输入一个3D点云场景，首先用3D目标检测器（如PointNet++/VoteNet）检测出场景中的所有物体及其3D特征。然后构建初始的全连接图，每个检测到的物体作为一个节点。框架包含两个核心阶段：(1) HGSL阶段预测每条有向边的类型（包括"无关系"类型），将同构全连接图转化为稀疏的异构图；(2) HGR阶段在学好的异构图上进行类型化消息传递，最终预测每条边的具体关系标签和每个节点的物体类别。

### 关键设计

1. **异构图结构学习 (Heterogeneous Graph Structure Learning, HGSL)**:

    - 功能：预测每条有向边的类型，构建稀疏的异构图结构
    - 核心思路：对于节点 $i$ 到节点 $j$ 的有向边，提取其边特征 $e_{ij}$（由两个节点特征的拼接、差值以及空间相对位置编码组成）。通过一个边类型分类器 $f_{edge}$ 预测边类型：$t_{ij} = f_{edge}(e_{ij})$。边类型定义为 $\{$支撑关系、空间邻近关系、功能关系、无关系$\}$ 等有限个类别。预测为"无关系"的边被剪枝掉，剩余的边按类型组织为异构图。注意边是有向的——"A在B上面"和"B在A下面"是不同的有向边
    - 设计动机：通过显式的边类型预测，实现了两个目标：(a) 剪枝无关边降低噪声，(b) 将剩余边按语义类型分组，为后续差异化消息传递奠定基础。有向边的设计也捕获了关系的方向性

2. **异构图推理 (Heterogeneous Graph Reasoning, HGR)**:

    - 功能：在异构图结构上进行类型化消息传递，更新节点和边表征用于最终预测
    - 核心思路：对于不同类型的边，使用不同的消息传递函数。具体地，每种边类型 $t$ 对应一组独立的注意力权重 $W_t$：$m_{ij}^{(t)} = \text{Attn}(h_i W_Q^{(t)}, h_j W_K^{(t)}, h_j W_V^{(t)})$。节点 $i$ 的更新特征聚合来自所有类型边的消息：$h_i' = \sum_t \sum_{j \in \mathcal{N}_i^{(t)}} \alpha_{ij}^{(t)} m_{ij}^{(t)}$，其中 $\mathcal{N}_i^{(t)}$ 是与节点 $i$ 通过 $t$ 类型边相连的邻居集合。多轮消息传递后，节点特征用于物体分类，边特征用于关系预测
    - 设计动机：不同类型的关系需要不同的语义理解：支撑关系关注竖直方向的空间特征，邻近关系关注水平距离，功能关系关注物体的功能属性。用独立的注意力参数处理不同类型的消息，避免了异构信息的混淆

3. **空间相对位置编码 (Spatial Relative Position Encoding)**:

    - 功能：将3D空间中的相对位置信息编码为边特征的一部分
    - 核心思路：对于物体 $i$ 和物体 $j$，计算3D空间中的相对位置向量 $\Delta p_{ij} = (x_j - x_i, y_j - y_i, z_j - z_i)$ 以及相对尺度比 $\Delta s_{ij} = (w_j/w_i, h_j/h_i, l_j/l_i)$。这些几何特征通过MLP编码后与语义特征拼接形成完整的边表征。此外还包含3D IoU重叠度作为衡量空间接触的指标
    - 设计动机：3D场景中的关系高度依赖空间位置——"上方"、"内部"、"旁边"等关系直接由空间几何决定。显式的空间编码让模型更容易学习这些空间关系模式

### 损失函数 / 训练策略

两阶段联合端到端训练。HGSL阶段使用交叉熵损失监督边类型预测，HGR阶段使用交叉熵损失分别监督物体分类和关系预测。对"无关系"类别进行下采样以平衡正负样本。总损失为三项的加权和：$L = L_{edge\_type} + \lambda_1 L_{obj} + \lambda_2 L_{rel}$。

## 实验关键数据

### 主实验

| 数据集 | 任务 | 指标 | 本文 | 3DSSG | SGGPoint | 提升 |
|--------|------|------|------|-------|----------|------|
| 3DSSG | 关系预测 | R@50 | 35.8 | 29.4 | 32.1 | +3.7 vs SGGPoint |
| 3DSSG | 关系预测 | R@100 | 41.2 | 35.6 | 37.8 | +3.4 vs SGGPoint |
| 3DSSG | 场景图分类 | R@50 | 38.5 | 33.2 | 35.7 | +2.8 vs SGGPoint |
| 3DSSG | 场景图生成 | R@50 | 27.3 | 22.8 | 24.5 | +2.8 vs SGGPoint |

### 消融实验

| 配置 | R@50 (关系预测) | 说明 |
|------|----------------|------|
| Full (3D-HetSGP) | 35.8 | 完整模型 |
| 同构图 (w/o HGSL) | 31.2 | 退化为同构全连接图，降4.6 |
| 异构图 + 同构推理 | 33.4 | 图结构异构但消息传递不区分类型 |
| w/o 空间编码 | 33.1 | 去掉相对位置编码 |
| w/o 边剪枝 | 32.8 | 保留所有边但仍按类型分组 |

### 关键发现
- HGSL模块贡献最大（4.6 R@50），说明移除噪声边和区分边类型对场景图质量至关重要
- 仅做异构图结构学习但用同构消息传递（+2.2）不如完整模型（+4.6），说明类型化消息传递也很重要
- 空间位置编码对空间关系（如"above"、"below"、"next to"）的预测改善最为显著
- 边剪枝有效减少了计算量（约60%的边被剪掉），同时提升了精度——证明噪声边确实是有害的
- 在物体密集的复杂场景中，异构图的优势更加明显

## 亮点与洞察

- **将异构图学习引入3D场景图预测是自然且有效的选择**：场景中不同类型的关系天然适合异构图建模，这个insight虽然直觉上显而易见，但此前没有被系统地探索。巧妙之处在于先学结构再做推理的两阶段设计，避免了在噪声图上做推理
- **边剪枝带来的双重收益**：既减少了计算复杂度（从 $O(N^2)$ 降到 $O(N \cdot k)$），又通过去除噪声边提升了精度。这个"少即是多"的发现具有广泛的适用性
- 异构消息传递的设计思路可迁移到2D场景图生成（如Visual Genome数据集）以及知识图谱推理等需要区分边类型的任务

## 局限与展望

- 边类型的定义是预设的有限类别，可能无法覆盖所有场景中的关系类型。可以探索连续的边类型嵌入
- HGSL阶段的边类型预测精度直接决定了后续推理的质量——如果边类型预测出错，错误会传播到HGR阶段。可以考虑迭代式的结构学习和推理交替优化
- 实验仅在3DSSG数据集上评估，该数据集的场景主要是室内环境。在更大规模和更多样化的场景（如ScanNet的扩展版本或室外场景）上的效果有待验证
- 物体检测器的性能会影响场景图的质量——检测遗漏的物体无法出现在场景图中

## 相关工作与启发

- **vs 3DSSG**: 3DSSG是首个3D场景图数据集和方法，使用全连接同构图+GCN进行推理。3D-HetSGP在图结构和消息传递两方面都进行了升级
- **vs SGGPoint**: SGGPoint引入了边注意力机制来加权不同边的重要性，但仍是同构建模。3D-HetSGP通过显式的类型区分比隐式的注意力加权更彻底
- **vs VL-SAT**: VL-SAT利用视觉-语言预训练模型辅助3D场景图预测，是从知识源角度切入。3D-HetSGP是从图结构角度切入，两者可以互补

## 评分

- 新颖性: ⭐⭐⭐⭐ 异构图学习的引入合理且有效，两阶段设计简洁
- 实验充分度: ⭐⭐⭐ 仅在一个数据集上评估，缺少更多基准验证
- 写作质量: ⭐⭐⭐⭐ 问题定义清晰，方法描述系统化
- 价值: ⭐⭐⭐⭐ 为3D场景图预测提供了异构图视角，对图结构学习有参考价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Object-Centric Representation Learning for Enhanced 3D Semantic Scene Graph Prediction](../../NeurIPS2025/3d_understanding/object-centric_representation_learning_for_enhanced_3d_semantic_scene_graph_pred.md)
- [\[ECCV 2024\] A Direct Approach to Viewing Graph Solvability](../localization_slam/a_direct_approach_to_viewing_graph_solvability.md)
- [\[ECCV 2024\] Equi-GSPR: Equivariant SE(3) Graph Network Model for Sparse Point Cloud Registration](../localization_slam/equi-gspr_equivariant_se3_graph_network_model_for_sparse_point_cloud_registratio.md)
- [\[ECCV 2024\] Implicit Filtering for Learning Neural Signed Distance Functions from 3D Point Clouds](../3d_reconstruction/implicit_filtering_for_learning_neural_signed_distance_functions_from_3d_point_c.md)
- [\[ECCV 2024\] DG-PIC: Domain Generalized Point-In-Context Learning for Point Cloud Understanding](dg-pic_domain_generalized_point-in-context_learning_for_point_cloud_understandin.md)

</div>

<!-- RELATED:END -->
