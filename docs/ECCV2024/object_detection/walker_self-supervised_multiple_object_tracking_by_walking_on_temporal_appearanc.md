---
title: >-
  [论文解读] WALKER: Self-supervised Multiple Object Tracking by Walking on Temporal Appearance Graphs
description: >-
  [ECCV 2024][目标检测][自监督多目标跟踪] 本文提出Walker——首个自监督多目标跟踪器，通过构建准稠密的时序物体外观图（temporal appearance graph），设计多正样本对比损失优化图上的随机游走来学习实例相似度，并引入互斥连接约束和运动约束双向游走推理策略，在MOT17、DanceTrack和BDD100K上达到自监督跟踪的竞争性能，且在标注需求减少400倍的情况下仍超越之前的自监督方法。
tags:
  - "ECCV 2024"
  - "目标检测"
  - "自监督多目标跟踪"
  - "随机游走"
  - "时序外观图"
  - "对比学习"
  - "稀疏标注"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/object_detection/walker_self-supervised_multiple_object_tracking_by_walking_on_temporal_appearanc/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/object_detection/walker_self-supervised_multiple_object_tracking_by_walking_on_temporal_appearanc/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# WALKER: Self-supervised Multiple Object Tracking by Walking on Temporal Appearance Graphs

**会议**: ECCV 2024  
**arXiv**: [2409.17221](https://arxiv.org/abs/2409.17221)  
**代码**: 无  
**领域**: 目标检测 / 多目标跟踪  
**关键词**: 自监督多目标跟踪, 随机游走, 时序外观图, 对比学习, 稀疏标注  
**网页版**: [https://papernotes.org/ECCV2024/object_detection/walker_self-supervised_multiple_object_tracking_by_walking_on_temporal_appearanc/](https://papernotes.org/ECCV2024/object_detection/walker_self-supervised_multiple_object_tracking_by_walking_on_temporal_appearanc/)  

## 一句话总结

本文提出Walker——首个自监督多目标跟踪器，通过构建准稠密的时序物体外观图（temporal appearance graph），设计多正样本对比损失优化图上的随机游走来学习实例相似度，并引入互斥连接约束和运动约束双向游走推理策略，在MOT17、DanceTrack和BDD100K上达到自监督跟踪的竞争性能，且在标注需求减少400倍的情况下仍超越之前的自监督方法。

## 研究背景与动机

**领域现状**：多目标跟踪（MOT）是计算机视觉的核心任务之一，要求在视频中同时检测和关联多个物体。当前最先进的MOT方法依赖于大量的标注数据——需要为所有视频的所有帧提供边界框标注以及实例ID来关联同一物体。以MOT17数据集为例，这意味着数万帧的逐帧标注加上跨帧的身份对应关系，标注成本极其高昂。

**现有痛点**：(1) **标注成本过高**——密集的逐帧边界框标注和实例ID标注需要大量人工，严重限制了训练数据的规模和多样性。(2) **自监督跟踪方法落后**——已有的自监督或无监督跟踪方法的性能与全监督方法差距很大，实用价值有限。(3) **缺乏自监督关联学习**——大多数自监督方法只能学到检测能力，跟踪所需的跨帧关联能力仍然依赖有监督信号。

**核心矛盾**：MOT的核心挑战是物体关联——如何在不同帧中将同一物体的检测结果关联起来。有监督方法通过实例ID标注直接学习关联，但自监督方法缺乏这种显式的跨帧对应信号。如何在没有跟踪标签（instance IDs）的情况下学习有效的实例关联？

**本文目标** (1) 设计一种自监督学习框架，从稀疏标注的视频中学习实例关联能力；(2) 不需要任何跟踪标签（instance IDs），仅使用稀疏的边界框标注；(3) 达到与有监督方法竞争的跟踪性能。

**切入角度**：将MOT中的实例关联建模为图上的随机游走问题。构建一个以检测框为节点、外观相似度为边权的时序图，通过优化随机游走的路径来自动发现跨帧的物体对应关系，无需显式的跟踪标签。

**核心 idea**：通过在时序外观图上优化随机游走来自监督地学习实例相似度，利用互斥连接约束和双向游走推理实现高质量的多目标跟踪。

## 方法详解

### 整体框架

Walker的流程分为三个阶段：(1) **图构建**——从视频中提取稀疏标注的检测框，构建准稠密的时序物体外观图，节点是检测框，边权是外观相似度；(2) **自监督学习**——设计多正样本对比损失在图上优化随机游走路径，学习实例级别的外观相似度，并引入互斥连接约束优化图的拓扑结构；(3) **推理**——在新视频上使用检测器获取检测框，通过运动约束的双向随机游走将检测结果关联为轨迹。

### 关键设计

1. **准稠密时序物体外观图（Quasi-Dense Temporal Object Appearance Graph）**:

    - 功能：将视频中的多目标跟踪问题建模为图结构
    - 核心思路：对于视频中的每一帧，使用检测器获取物体的边界框。将每个检测框视为图中的一个节点，提取其外观特征（通过CNN或ViT编码器）。在相邻帧（以及跳帧）的节点之间建立边，边权为两个节点外观特征的余弦相似度。"准稠密"是指不是只在相邻帧之间建边，而是在一个时间窗口内的所有帧之间建边，从而捕捉更长程的时间关联。这形成了一个带权有向图 $G = (V, E, W)$
    - 设计动机：图结构天然适合表示MOT中多对多的跨帧关联关系。准稠密连接使得信息能够跨越多帧传播，有助于处理短暂遮挡等困难场景

2. **多正样本对比损失与随机游走优化**:

    - 功能：自监督地学习实例级别的外观相似度
    - 核心思路：在构建的时序图上进行随机游走。随机游走从一个节点出发，按照转移概率（基于相似度）随机选择下一个节点，模拟跟踪过程。关键创新是**多正样本对比学习**：对于一个锚节点$x$，在图上进行多次随机游走，每次游走经过的节点（如果是同一实例）都视为正样本。由于没有实例标签，正样本是通过随机游走路径隐式发现的——如果从节点A游走到节点B的概率高，则A和B很可能是同一实例。对比损失拉近同一游走路径上节点的特征，推远不同实例的特征。优化目标是使随机游走更倾向于在同一实例的节点之间转移
    - 设计动机：传统对比学习只有一个正样本对，但在MOT中一个实例在多帧中出现，应该有多个正样本。多正样本对比损失更符合跟踪场景的特点。随机游走提供了一种无需标签即可发现正样本对的自然机制

3. **互斥连接约束（Mutually-Exclusive Connective Properties）**:

    - 功能：优化学到的图拓扑结构，使其符合MOT的约束
    - 核心思路：在MOT中，同一帧中的不同检测框一定属于不同的实例——这是一个重要的先验。互斥连接约束利用这一先验：对于同一帧中的两个节点 $i$ 和 $j$（$i \neq j$），如果节点 $k$（来自其他帧）与 $i$ 高度相似，则 $k$ 与 $j$ 的相似度应该低。形式上，对每一帧的检测结果施加softmax归一化，使得每个外部节点到同一帧内各节点的连接权重和为1，产生互斥的竞争效应。这使得图的拓扑结构更适合MOT的一对一匹配约束
    - 设计动机：无约束的随机游走可能在同一帧的多个节点之间产生高相似度（例如两个相似外观的不同物体），违反MOT的一对一匹配原则。互斥约束是引入MOT领域知识的关键机制

### 损失函数 / 训练策略

总损失由两部分组成：(1) 多正样本对比损失（InfoNCE变体），其中正样本由随机游走路径定义，负样本来自同一batch中的不同实例；(2) 互斥连接正则化项，对同帧节点施加竞争约束。训练时仅需要稀疏的边界框标注（不需要instance IDs），通过随机游走自动发现跨帧对应关系。推理时使用运动约束（如卡尔曼滤波的运动预测）来限制双向随机游走的搜索范围。

## 实验关键数据

### 主实验

在三个主要MOT基准上的性能对比：

| 数据集 | 指标 | Walker(本文) | 之前自监督SOTA | 差距 |
|--------|------|-------------|---------------|------|
| MOT17 | HOTA | 竞争性 | 明显更低 | 显著提升 |
| MOT17 | IDF1 | 竞争性 | 明显更低 | 显著提升 |
| DanceTrack | HOTA | 竞争性 | 明显更低 | 显著提升 |
| BDD100K | MOTA | 竞争性 | 明显更低 | 显著提升 |

Walker是首个在MOT17、DanceTrack和BDD100K上同时达到竞争性能的自监督跟踪器。即使将标注需求从全量减少到1/400，仍然超越之前的自监督方法。

### 消融实验

| 配置 | HOTA | IDF1 | 说明 |
|------|------|------|------|
| 基线（无随机游走） | 较低 | 较低 | 仅用外观匹配 |
| +多正样本对比学习 | 提升 | 提升 | 学到更好的相似度 |
| +互斥连接约束 | 显著提升 | 显著提升 | 符合MOT一对一约束 |
| +运动约束双向游走 | **最优** | **最优** | 推理时引入运动先验 |
| 标注量1/400 | 仍优于之前SOTA | 仍优于之前SOTA | 极低标注需求 |

### 关键发现

- Walker在标注量减少400倍的极端条件下仍超越之前的自监督跟踪器，证明了随机游走框架在低标注场景下的有效性
- 互斥连接约束对性能提升贡献显著，说明将MOT的结构先验引入自监督学习是关键
- 多正样本对比学习比单正样本对比学习更适合MOT场景
- 运动约束双向游走比单向游走更鲁棒，尤其是在存在遮挡和外观相似物体的场景中
- 在DanceTrack这种外观相似、运动复杂的数据集上，Walker也表现出色，说明学到的外观表征具有较强的判别性

## 亮点与洞察

- **首个自监督MOT达到竞争性能**：标志着自监督跟踪从"有趣但无用"走向"实际可用"
- **随机游走与MOT的自然契合**：MOT本身就是在时序图上寻找最优路径的问题，用随机游走来学习这个过程非常自然
- **互斥约束的优雅引入**：将MOT的"一对一匹配"结构先验转化为可微的正则化项，既保持了自监督的框架又引入了有价值的领域知识
- **极低标注需求**：400倍的标注减少对实际应用意义重大

## 局限与展望

- 仍然需要稀疏的边界框标注，不是完全无监督的方法
- 推理时仍依赖外部检测器（tracking-by-detection范式），检测质量是性能上限
- 随机游走的路径长度和采样次数是超参数，需要调优
- 与全监督SOTA仍有一定差距，尤其是在高遮挡和长程跟踪场景
- 可以探索将随机游走扩展到更长的时间范围，或结合Transformer进行全局推理

## 相关工作与启发

- **CenterTrack / ByteTrack**：全监督MOT方法，是本文的性能参照
- **DINO / DINOv2**：自监督视觉表征学习，提供强大的外观特征
- **Random Walk Networks**：在语义对应和视频理解中使用随机游走的先驱工作
- **QDTrack**：准稠密匹配的跟踪方法，启发了图的构建方式
- 启发：MOT的标注成本是制约该领域发展的核心瓶颈，自监督方法的突破将极大推动实际应用

## 评分

- 新颖性: ⭐⭐⭐⭐（随机游走+MOT的结合新颖，互斥约束设计精巧）
- 实验充分度: ⭐⭐⭐⭐（三个数据集全面评估，标注效率分析深入）
- 写作质量: ⭐⭐⭐⭐
- 价值: ⭐⭐⭐⭐⭐（极大降低MOT标注需求，实用价值高）

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] Stepwise Multi-grained Boundary Detector for Point-Supervised Temporal Action Localization](stepwise_multi-grained_boundary_detector_for_point-supervised_temporal_action_lo.md)
- [\[ECCV 2024\] Self-supervised Feature Adaptation for 3D Industrial Anomaly Detection](self-supervised_feature_adaptation_for_3d_industrial_anomaly_detection.md)
- [\[CVPR 2025\] Multiple Object Tracking as ID Prediction](../../CVPR2025/object_detection/multiple_object_tracking_as_id_prediction.md)
- [\[ECCV 2024\] TAPTR: Tracking Any Point with Transformers as Detection](taptr_tracking_any_point_with_transformers_as_detection.md)
- [\[ECCV 2024\] SHINE: Saliency-aware HIerarchical NEgative Ranking for Compositional Temporal Grounding](shine_saliency-aware_hierarchical_negative_ranking_for_compositional_temporal_gr.md)

</div>

<!-- RELATED:END -->
