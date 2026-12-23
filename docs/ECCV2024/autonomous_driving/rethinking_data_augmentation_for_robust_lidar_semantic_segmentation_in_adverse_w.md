---
title: >-
  [论文解读] Rethinking Data Augmentation for Robust LiDAR Semantic Segmentation in Adverse Weather
description: >-
  [ECCV 2024][自动驾驶][LiDAR 语义分割] 通过数据中心分析识别出恶劣天气对 LiDAR 的两大核心干扰模式（几何扰动和点丢失），提出 Selective Jittering 和 Learnable Point Drop 两种针对性数据增强方法，在 SemanticKITTI→SemanticSTF 基准上将 baseline 提升 8.1 mIoU 达到 SOTA。
tags:
  - "ECCV 2024"
  - "自动驾驶"
  - "LiDAR 语义分割"
  - "恶劣天气鲁棒性"
  - "数据增强"
  - "深度 Q 学习"
  - "点云"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/autonomous_driving/rethinking_data_augmentation_for_robust_lidar_semantic_segmentation_in_adverse_w/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/autonomous_driving/rethinking_data_augmentation_for_robust_lidar_semantic_segmentation_in_adverse_w/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Rethinking Data Augmentation for Robust LiDAR Semantic Segmentation in Adverse Weather

**会议**: ECCV 2024  
**arXiv**: [2407.02286](https://arxiv.org/abs/2407.02286)  
**代码**: [有](https://github.com/engineerJPark/LiDARWeather)  
**领域**: 自动驾驶  
**关键词**: LiDAR 语义分割, 恶劣天气鲁棒性, 数据增强, 深度 Q 学习, 点云  
**网页版**: [https://papernotes.org/ECCV2024/autonomous_driving/rethinking_data_augmentation_for_robust_lidar_semantic_segmentation_in_adverse_w/](https://papernotes.org/ECCV2024/autonomous_driving/rethinking_data_augmentation_for_robust_lidar_semantic_segmentation_in_adverse_w/)  

## 一句话总结

通过数据中心分析识别出恶劣天气对 LiDAR 的两大核心干扰模式（几何扰动和点丢失），提出 Selective Jittering 和 Learnable Point Drop 两种针对性数据增强方法，在 SemanticKITTI→SemanticSTF 基准上将 baseline 提升 8.1 mIoU 达到 SOTA。

## 研究背景与动机

LiDAR 语义分割是自动驾驶中 3D 场景理解的基础任务，但现有模型在恶劣天气（雪、雾、雨、湿滑路面）下性能严重下降，这对安全关键应用是不可接受的。

现有鲁棒性方法分为两类：

| 方法类别 | 代表工作 | 局限性 |
|----------|----------|--------|
| 任务无关方法 | PointDR, 教师-学生框架 | 未专门针对 LiDAR 天气腐蚀的特性 |
| 仿真方法 | LiDAR 雪/雾仿真 | 仅考虑单一天气；精确仿真困难；仅用于检测任务 |

**核心洞察**：不同天气条件对 LiDAR 数据的干扰模式实际上是相似的！雨、雪、雾都会导致类似的点丢失和几何扰动模式。与其为每种天气做精确仿真，不如从数据中心视角分析共性干扰模式，设计统一的增强策略。

## 方法详解

### 整体框架

方法包含三步：
1. **分析阶段**：识别恶劣天气对 LiDAR 数据的 4 类干扰模式
2. **Toy 实验**：验证哪些干扰模式是性能下降的主因
3. **增强设计**：针对主因设计 Selective Jittering（SJ）和 Learnable Point Drop（LPD）

4 类干扰模式的 Toy 实验结果：

| 干扰类型 | 机制 | Soft mIoU | Hard mIoU | 性能影响 |
|----------|------|-----------|-----------|----------|
| D1: 点丢失 | 能量吸收导致点消失 | 61.8 | 27.7 | **严重** |
| D2: 遮挡 | 水滴/雪花产生近距离回波 | 57.2 | 24.3 | **严重** |
| D3: 几何扰动 | 折射导致坐标偏移 | 53.2 | 35.0 | **严重** |
| D4: 强度失真 | 能量衰减导致强度降低 | 62.3 | 56.8 | 轻微 |
| Clean | 无干扰 | 63.9 | 63.9 | - |

**关键发现**：D1/D2/D3 在 Hard 设定下均导致性能降至基线一半以下，且 D2（遮挡）的误预测模式与 D1（点丢失）高度重合 → 可统一为点丢失处理。D4（强度失真）对性能影响有限，因为它不改变局部几何结构。

### 关键设计

**1. Selective Jittering (SJ)**

针对几何扰动的增强，包含三个子方法：

- **Depth-Selective Jittering (DSJ)**：在随机深度范围内，对点的 XYZ 坐标和强度添加高斯噪声
- **Angle-Selective Jittering (ASJ)**：在随机角度范围内对点添加高斯噪声
- **Range Jittering (RJ)**：仅在距离方向上对所有点进行抖动

核心思想：恶劣天气中不是所有光束都受影响，而是在特定深度/角度范围内的光束受到水滴、雪花等透明粒子的折射影响。因此选择性地对部分光束进行抖动更贴近真实情况。

**2. Learnable Point Drop (LPD)**

针对点丢失的增强，使用 Deep Q-Network (DQN) 学习最具破坏性的点丢失模式：

训练流程：
1. 对输入应用 SJ 增强，计算 loss L_aug 和 entropy H_aug
2. LPD 模块以 L_aug + H_aug 为当前状态
3. DQN 预测要丢弃的点的索引
4. 对丢弃后的数据重新计算 loss L_LPD 和 entropy H_LPD
5. 奖励 = (L_LPD + H_LPD) - (L_aug + H_aug)，即找到使模型最"困惑"的点丢失模式

与随机丢弃的区别：随机丢弃在所有深度上均匀减少点，无法模拟雾等天气的深度相关特性；LPD 通过学习可以发现更具针对性的脆弱点模式。

### 损失函数 / 训练策略

- 基线模型使用原始的 cross-entropy 损失训练语义分割
- SJ 的高斯噪声参数：均值 0，标准差 0.01
- LPD 中梯度范数限制为 100（稳定 DQN 训练）
- 使用 4 张 A6000 GPU 训练 15 个 epochs，batch size 2
- 训练时间 3-5 小时
- 学习率 0.24，权重衰减 0.0001

## 实验关键数据

### 主实验（表格）

SemanticKITTI → SemanticSTF 基准：

| 方法 | Dense Fog | Light Fog | Rain | Snow | mIoU |
|------|-----------|-----------|------|------|------|
| Oracle（在目标域训练） | 51.9 | 54.6 | 57.9 | 53.7 | 54.7 |
| Baseline (MinkowskiNet) | 30.7 | 30.1 | 29.7 | 25.3 | 31.4 |
| LaserMix | 23.2 | 15.5 | 9.3 | 7.8 | 14.7 |
| PolarMix | 21.3 | 14.9 | 16.5 | 9.3 | 15.3 |
| PointDR | 37.3 | 33.5 | 35.5 | 26.9 | 33.9 |
| **Baseline+SJ+LPD** | **36.0** | **37.5** | **37.6** | **33.1** | **39.5** |
| **提升幅度** | +5.3 | +7.4 | +7.9 | +7.8 | **+8.1** |

### 消融实验（表格）

| 方法 | Clean | D-fog | L-fog | Rain | Snow | mIoU |
|------|-------|-------|-------|------|------|------|
| Baseline | 63.9 | 30.7 | 30.1 | 29.7 | 25.3 | 31.4 |
| +ASJ | 62.1 (-1.8) | 33.3 | 35.4 | 37.8 | 31.6 | 36.8 (+5.4) |
| +DSJ | 63.0 (-0.9) | 34.8 | 36.4 | 39.0 | 29.9 | 37.6 (+6.2) |
| +RJ | 61.2 (-2.7) | 33.4 | 37.0 | 35.7 | 33.5 | 38.7 (+7.3) |
| +LPD | 62.8 (-1.1) | 36.0 | 37.5 | 37.6 | 33.1 | **39.5 (+8.1)** |

### 关键发现

- **巨大的性能提升**：+8.1 mIoU 的提升是前一个工作 PointDR（+2.5 mIoU）的 3 倍以上
- **跨天气一致提升**：在所有 4 种天气条件下均有显著改善（+5.3 ~ +7.9 mIoU）
- **Rain 条件恢复最好**：SJ 增强对雨天最有效（+7.9），因为雨滴导致的几何扰动是选择性的
- **Snow 条件的特殊性**：Range Jittering 对雪天效果最好（+8.2），因为雪天需要对更多光束做扰动
- **清洁数据代价小**：仅付出 -1.1 mIoU 的清洁数据代价即获得巨大的鲁棒性提升
- **跨架构泛化**：在 CENet (+7.8)、SPVCNN (+10.3)、MinkowskiNet (+8.1) 上均有效
- **跨数据集泛化**：在 SemanticKITTI-C 上也有 +5.6 mIoU 提升
- LaserMix/PolarMix 等通用混合增强在此场景下反而降低性能

## 亮点与洞察

1. **数据中心分析方法论**：先分析干扰模式，再验证哪些是主因，最后针对性设计增强——这是一个可复用的研究范式
2. **干扰模式的统一**：将看似不同的天气效应归纳为两大共性模式，避免了为每种天气做精确仿真
3. **DQN 用于数据增强**：创新性地使用强化学习来学习最"有效"的数据增强策略
4. **简单有效**：不需要修改基线模型的训练方案（仅限制梯度范数），即插即用
5. **代价合理**：清洁数据仅损失 1.1 mIoU，换来恶劣天气下 8.1 mIoU 的大幅提升

## 局限与展望

- LPD 在所有点上均匀搜索丢弃模式，无法专门针对湿滑地面等特定区域的点丢失
- 高斯噪声的均值和标准差是固定的经验值，未自适应调整
- Toy 实验使用简单的随机/均匀干扰，与真实天气的空间分布仍有差距
- 在 SynLiDAR→SemanticSTF 基准上的优势不如 SemanticKITTI→SemanticSTF 明显
- 可以尝试将 SJ 和 LPD 与仿真方法结合，取长补短
- DQN 增加了额外训练开销，可以探索更高效的增强策略搜索方式

## 相关工作与启发

- **MinkowskiNet [Choy et al., CVPR 2019]**：基于稀疏卷积的体素化方法，被多项研究认定为标准且鲁棒的 baseline
- **PointDR [Kong et al.]**：使用教师-学生框架和特征原型做鲁棒分割，是此前的 SOTA
- **LaserMix / PolarMix**：LiDAR 数据增强方法，但未针对天气鲁棒性设计，在本设定下反而有害
- **LiDAR 雪/雾仿真 [Hahner et al.]**：基于物理方程仿真特定天气，但仅用于检测
- **DQN [Mnih et al.]**：深度 Q 学习用于策略搜索，本文创新地将其引入数据增强设计

## 评分

| 维度 | 分数 (1-5) |
|------|-----------|
| 新颖性 | 4 |
| 理论深度 | 3.5 |
| 实验充分度 | 4.5 |
| 实用性 | 4.5 |
| 写作质量 | 4 |
| 总体 | 4 |

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Adaptive Augmentation-Aware Latent Learning for Robust LiDAR Semantic Segmentation](../../ICLR2026/autonomous_driving/adaptive_augmentation-aware_latent_learning_for_robust_lidar_semantic_segmentati.md)
- [\[ECCV 2024\] Reliability in Semantic Segmentation: Can We Use Synthetic Data?](reliability_in_semantic_segmentation_can_we_use_synthetic_data.md)
- [\[ECCV 2024\] Rethinking LiDAR Domain Generalization: Single Source as Multiple Density Domains](rethinking_lidar_domain_generalization_single_source_as_multiple_density_domains.md)
- [\[ECCV 2024\] ItTakesTwo: Leveraging Peer Representations for Semi-supervised LiDAR Semantic Segmentation](ittakestwo_leveraging_peer_representations_for_semi-supervised_lidar_semantic_se.md)
- [\[CVPR 2026\] Structure-to-Intensity Diffusion for Adverse-Weather LiDAR Generation](../../CVPR2026/autonomous_driving/structure-to-intensity_diffusion_for_adverse-weather_lidar_generation.md)

</div>

<!-- RELATED:END -->
