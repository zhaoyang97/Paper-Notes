---
title: >-
  [论文解读] TrackAny3D: Transferring Pretrained 3D Models for Category-unified 3D Point Cloud Tracking
description: >-
  [ICCV 2025][自动驾驶][3D单目标跟踪] TrackAny3D 首次将大规模预训练3D模型迁移到类别无关的3D单目标跟踪任务，通过双路径适配器、混合几何专家（MoGE）和时序上下文优化策略，在单一模型上实现了跨类别统一跟踪的SOTA性能。 领域现状：3D LiDAR 单目标跟踪（SOT）任务中…
tags:
  - "ICCV 2025"
  - "自动驾驶"
  - "3D单目标跟踪"
  - "预训练模型迁移"
  - "混合几何专家"
  - "参数高效微调"
  - "点云"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICCV2025/autonomous_driving/trackany3d_transferring_pretrained_3d_models_for_category-unified_3d_point_cloud/)  
📖 在 [papernotes.org](https://papernotes.org/ICCV2025/autonomous_driving/trackany3d_transferring_pretrained_3d_models_for_category-unified_3d_point_cloud/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# TrackAny3D: Transferring Pretrained 3D Models for Category-unified 3D Point Cloud Tracking

**会议**: ICCV 2025  
**arXiv**: [2507.19908](https://arxiv.org/abs/2507.19908)  
**代码**: 无  
**领域**: 自动驾驶  
**关键词**: 3D单目标跟踪, 预训练模型迁移, 混合几何专家, 参数高效微调, 点云  
**网页版**: [https://papernotes.org/ICCV2025/autonomous_driving/trackany3d_transferring_pretrained_3d_models_for_category-unified_3d_point_cloud/](https://papernotes.org/ICCV2025/autonomous_driving/trackany3d_transferring_pretrained_3d_models_for_category-unified_3d_point_cloud/)  

## 一句话总结

TrackAny3D 首次将大规模预训练3D模型迁移到类别无关的3D单目标跟踪任务，通过双路径适配器、混合几何专家（MoGE）和时序上下文优化策略，在单一模型上实现了跨类别统一跟踪的SOTA性能。

## 研究背景与动机

**领域现状**：3D LiDAR 单目标跟踪（SOT）任务中，主流方法采用类别特定（category-specific）学习范式，即为每种物体类别（车、行人、骑行者等）独立训练和测试专门的模型。这在准确性上表现不错。

**现有痛点**：类别特定范式在实际部署中不可行——需要训练和存储大量类别专用网络，计算资源开销巨大；更致命的是无法泛化到新类别，这对开放世界应用是关键限制。实验表明，直接将现有方法（STNet、CXTrack、MBPTrack）统一训练在所有类别上会导致严重性能下降，分别掉 3.8%、10.3%、14.2%。

**核心矛盾**：不同类别物体在尺度、运动模式和结构复杂度上差异巨大（如车辆是刚性的大物体，行人是非刚性的小物体），这种几何差异使得单一模型难以同时处理所有类别。

**本文目标** (1) 如何在不引入人工偏差的情况下学习类别无关但几何感知的表示？(2) 如何将预训练3D模型迁移到跟踪任务？(3) 如何建模时序信息？

**切入角度**：2D视觉和NLP中预训练模型+PEFT已展现强大的下游泛化能力。3D点云预训练模型（如RECON、Point-MAE）也已涌现，但在3D SOT中几乎未被探索。作者认为预训练模型的几何先验可以缓解类别间的几何差异。

**核心 idea**：冻结预训练3D模型参数，通过轻量双路径适配器迁移、MoGE自适应激活几何专家子网络、以及可学习时序Token传播历史信息，构建首个类别统一的预训练迁移3D跟踪框架。

## 方法详解

### 整体框架

给定模板区域点云 $\mathcal{P}^t$ 和搜索区域点云 $\mathcal{P}^s$，先通过 patch embedding 层提取局部特征并嵌入为 token。引入掩码 $\mathcal{M}^t$、$\mathcal{M}^s$（经动态掩码加权模块处理）和可学习时序 token $\mathcal{T}_0$，拼接后送入冻结的预训练编码器（RECON）。编码器中每个 Transformer 层附加双路径适配器和 MoGE 模块。最终搜索 token 送入定位头预测边界框 $(x,y,z,\theta)$。

### 关键设计

1. **双路径适配器 (Two-Path Adapter)**:

    - 功能：在冻结预训练模型的同时，高效地将特征对齐到3D SOT任务
    - 核心思路：包含适配路径和门控评分路径。适配路径有下采样投影 $\mathbf{W}_{dn} \in \mathbb{R}^{d \times r}$、GeLU 激活、上采样投影 $\mathbf{W}_{up} \in \mathbb{R}^{r \times d}$；门控路径有评分矩阵 $\mathbf{W}_s \in \mathbb{R}^{d \times 1}$ 和 ReLU，计算每个 token 的动态缩放因子。两路输出逐元素相乘：$\text{AD}(\mathbf{F}_i) = \text{ReLU}(\mathbf{F}_i \mathbf{W}_s) \odot \text{GeLU}(\mathbf{F}_i \mathbf{W}_{dn}) \mathbf{W}_{up}$
    - 设计动机：完全微调预训练模型会覆盖预训练知识导致性能下降。门控机制可以数据驱动地调节适配强度，不同 token 获得不同的适配贡献

2. **混合几何专家 (MoGE)**:

    - 功能：自适应激活专门的子网络处理不同几何特征的物体
    - 核心思路：包含 $M=8$ 个几何专家（FFN结构），使用 Top-K ($K=4$) 门控路由选择激活。路由器通过可学习门控网络（专家嵌入 $\mathbf{W}_j^R \in \mathbb{R}^{d \times M}$）计算得分，Softmax 后选择 Top-K 个专家。输出为：$\mathbf{E}_j(\textbf{Z}_j) = \sum_{m=1}^{M} \mathbf{R}_j(\textbf{Z}_j, K) \mathbf{E}_j^m(\textbf{Z}_j)$
    - 设计动机：预训练数据集（ShapeNet 等室内物体）与真实3D SOT场景存在显著分布差距，适配器只能部分缓解。MoGE 让不同专家学习不同的几何模式（如分析显示 Expert 3/7 偏好行人/骑行者等非刚性物体，Expert 0/6 偏好车辆等刚性结构），实现自适应的几何感知

3. **时序上下文优化**:

    - 功能：建模时序信息以弥补预训练模型只处理静态任务的不足
    - 核心思路：(1) 可学习时序 Token $\mathcal{T}_0$：在时间维度传播和更新，$\mathcal{T}_0^t = \mathcal{T}_0 + \mathcal{T}_{out}^{t-1}$，每帧与模板/搜索 token 充分交互后传递给下一帧。(2) 动态掩码加权（DMW）：对模板掩码（目标区域 0.8，背景 0.2）和搜索掩码（均匀 0.5）引入可学习权重 $\beta^t, \beta^s$，自适应缩放掩码，公式为 $\tilde{\mathcal{F}}^* = \mathcal{F}^* + \mathcal{M}^* \odot \beta^*$
    - 设计动机：预训练任务（静态形状重建/识别）缺乏时序建模，跟踪任务需要保持时序一致性。时序 Token 传播历史上下文，DMW 根据类别特定的时空变化自适应调整掩码权重

### 损失函数 / 训练策略

使用 RECON 作为预训练模型，冻结原始参数。每个训练样本由 3 帧组成。模板和搜索区域各采样 128 个点。适配器 bottleneck 维度 $r=72$。MoGE 放在每隔一层的 Transformer 块之后。在单张 RTX3090 上推理。

## 实验关键数据

### 主实验 - KITTI 数据集（类别统一设置）

| 方法 | 设置 | Car | Pedestrian | Van | Cyclist | Mean (Succ/Prec) |
|------|------|-----|------------|-----|---------|-----------------|
| MBPTrack | 特定 | 73.4/84.8 | 68.6/93.9 | 61.3/72.7 | 76.7/94.3 | 70.3/87.9 |
| MBPTrack | 统一 | 62.3/72.1 | 50.2/80.9 | 66.6/78.2 | 71.8/92.2 | 56.1/74.9 |
| MoCUT | 统一 | 67.6/80.5 | 63.3/90.0 | 64.5/78.8 | 76.7/94.2 | 65.8/85.0 |
| **TrackAny3D** | **统一** | **73.4/85.2** | **59.6/85.6** | **70.0/82.8** | **74.7/94.0** | **67.1/85.4** |

### 消融实验 - KITTI

| 配置 | Car | Ped | Van | Cyclist | Mean (Succ/Prec) |
|------|-----|-----|-----|---------|-----------------|
| Full Fine-tune | 69.8/83.6 | 53.6/81.6 | 62.2/73.6 | 65.8/90.8 | 62.0/82.0 |
| FF + MoGE + TT + DMW | 72.5/84.0 | 57.9/82.0 | 70.8/82.9 | 72.8/93.7 | 66.0/83.3 |
| AD only | -- | -- | -- | -- | 基线 |
| AD + MoGE + TT + DMW (**完整**) | 73.4/85.2 | 59.6/85.6 | 70.0/82.8 | 74.7/94.0 | 67.1/85.4 |

### 关键发现

- **PEFT 优于完全微调**：冻结预训练+适配器（67.1%）显著优于完全微调（62.0%），说明保留预训练几何先验至关重要
- **MoGE 几何自适应有效**：Expert 的激活模式与物体几何特征高度相关——非刚性物体（行人、骑行者）更多激活 Expert 3/7，刚性物体（车辆）更多激活 Expert 0/6
- **跨数据集泛化**：在 KITTI 训练的模型直接在 Waymo 上推理达到 64.0% 成功率（SOTA），比 MoCUT 高 2.1%
- **统一模型 vs 特定模型差距缩小**：在 NuScenes 上 Bus 类别甚至超过所有类别特定方法，证明大数据量下统一模型可以超越特定模型
- **可调参数仅 5.30M**，保持高效

## 亮点与洞察

- **首个将预训练3D模型迁移到3D SOT的工作**：开创了"类别统一+预训练迁移"的新范式，相比"类别特定+从头训练"更适合真实部署。这说明3D预训练模型的几何先验对下游任务确实有价值
- **MoGE 的几何敏感性分析**非常有说服力：不同专家自然地学会了处理不同几何模式，而非简单地按类别划分，这意味着它可以泛化到训练时未见过的新类别
- **门控适配器设计**的双路径结构简单有效：用评分路径控制适配强度，避免了统一缩放因子的局限性

## 局限与展望

- 推理速度相对慢（28 FPS），低于部分方法如 M2Track（57 FPS），主要受限于 MoGE 的多专家计算
- 仅使用 RECON 作为预训练模型，未探索其他更强的3D预训练模型（如 Point-MAE、CLIP2Point）的效果
- 在行人等非刚性小物体上仍有提升空间，在 KITTI Pedestrian 上低于类别特定的 StreamTrack（70.5 vs 59.6）
- DMW 机制的可学习权重维度固定，未考虑自适应调整

## 相关工作与启发

- **vs MoCUT**: 唯一的前作处理类别统一3D SOT问题，但依赖手工设计的非可学习约束和人工超参调优。TrackAny3D 通过数据驱动的 MoGE 超越了 MoCUT（+1.3% on KITTI Mean）
- **vs MBPTrack**: 类别特定的强基线，但切换到统一设置后掉了14.2%。TrackAny3D 在统一设置下（67.1%）接近甚至超过 MBPTrack 的特定设置（70.3%），差距仅 3.2%
- **vs MemDisst**: 唯一使用3D预训练的相关工作，但需要学习整个网络且依赖2D蒸馏，未实现类别统一
- 该方法的适配器+MoGE思路可迁移到其他3D点云下游任务（如语义分割、场景流估计）

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ 首次提出预训练迁移+类别统一的3D SOT范式
- 实验充分度: ⭐⭐⭐⭐⭐ 三个数据集+跨数据集泛化+详尽消融
- 写作质量: ⭐⭐⭐⭐ 结构清晰，问题定义明确
- 价值: ⭐⭐⭐⭐ 对3D点云预训练模型的下游应用有启发意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] CompTrack: Information Bottleneck-Guided Low-Rank Dynamic Token Compression for Point Cloud Tracking](../../AAAI2026/autonomous_driving/comptrack_information_bottleneckguided_lowrank_dynamic_token_compres.md)
- [\[ICCV 2025\] Mixed Signals: A Diverse Point Cloud Dataset for Heterogeneous LiDAR V2X Collaboration](mixed_signals_a_diverse_point_cloud_dataset_for_heterogeneous_lidar_v2x_collabor.md)
- [\[CVPR 2026\] Points-to-3D: Structure-Aware 3D Generation with Point Cloud Priors](../../CVPR2026/autonomous_driving/points-to-3d_structure-aware_3d_generation_with_point_cloud_priors.md)
- [\[ICCV 2025\] Hermes: A Unified Self-Driving World Model for Simultaneous 3D Scene Understanding and Generation](hermes_a_unified_self-driving_world_model_for_simultaneous_3d_scene_understandin.md)
- [\[ICCV 2025\] DeSPITE: Exploring Contrastive Deep Skeleton-Pointcloud-IMU-Text Embeddings for Advanced Point Cloud Human Activity Understanding](despite_exploring_contrastive_deep_skeletonpointcloudimutext.md)

</div>

<!-- RELATED:END -->
