---
title: >-
  [论文解读] RacketVision: A Multiple Racket Sports Benchmark for Unified Ball and Racket Analysis
description: >-
  [AAAI 2026 Oral][自动驾驶][球类运动分析] 提出 RacketVision——首个覆盖乒乓球、网球、羽毛球三种球拍运动的大规模基准数据集，首次提供球拍姿态标注，并定义了球追踪、球拍姿态估计、球轨迹预测三个互联任务，揭示了跨注意力融合机制在多模态轨迹预测中的关键作用。 现有数据集的不足 球拍运动（乒乓球、网球…
tags:
  - "AAAI 2026 Oral"
  - "自动驾驶"
  - "球类运动分析"
  - "球拍姿态估计"
  - "轨迹预测"
  - "多模态融合"
  - "跨运动学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/autonomous_driving/racketvision_a_multiple_racket_sports_benchmark_for_unified_ball_and_racket_anal/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/autonomous_driving/racketvision_a_multiple_racket_sports_benchmark_for_unified_ball_and_racket_anal/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# RacketVision: A Multiple Racket Sports Benchmark for Unified Ball and Racket Analysis

**会议**: AAAI 2026 Oral  
**arXiv**: [2511.17045](https://arxiv.org/abs/2511.17045)  
**代码**: 无  
**领域**: 体育分析 / 计算机视觉  
**关键词**: 球类运动分析, 球拍姿态估计, 轨迹预测, 多模态融合, 跨运动学习  
**网页版**: [https://papernotes.org/AAAI2026/autonomous_driving/racketvision_a_multiple_racket_sports_benchmark_for_unified_ball_and_racket_anal/](https://papernotes.org/AAAI2026/autonomous_driving/racketvision_a_multiple_racket_sports_benchmark_for_unified_ball_and_racket_anal/)  

## 一句话总结

提出 RacketVision——首个覆盖乒乓球、网球、羽毛球三种球拍运动的大规模基准数据集，首次提供球拍姿态标注，并定义了球追踪、球拍姿态估计、球轨迹预测三个互联任务，揭示了跨注意力融合机制在多模态轨迹预测中的关键作用。

## 研究背景与动机

### 现有数据集的不足

球拍运动（乒乓球、网球、羽毛球）是全球参与度极高的运动项目，吸引了大量计算机视觉研究关注。现有数据集如 TrackNet、TrackNetv2、WASB 等存在两大关键缺陷：

**单运动局限**：每个数据集只覆盖一种运动，无法利用不同球拍运动之间的共性先验知识（如球的运动模式存在跨运动的共享规律）

**缺乏球拍标注**：尽管球拍是球拍运动的核心组件，但现有数据集完全没有球拍相关的标注和分析，这不仅限制了运动分析，也制约了复杂的人-物交互理解和神经化身建模

### 研究目标

为了填补这一空白，本文提出 RacketVision 基准，旨在：
- 扩展运动类型范围，实现统一模型训练，挖掘跨运动的共享先验
- 超越传统的球追踪任务，定义球拍关键点并支持全新的球拍姿态估计任务
- 提出集成性任务——球轨迹预测，赋能战术分析、机器人应用等下游任务

## 方法详解

### 整体框架

RacketVision 构建了一个由三个互联任务组成的完整管线：

1. **球追踪（Ball Tracking）**：给定RGB帧（单帧或多帧），预测球的位置和可见性标志
2. **球拍姿态估计（Racket Pose Estimation）**：给定RGB帧，预测球拍的边界框和5个关键点
3. **球轨迹预测（Ball Trajectory Prediction）**：给定历史球位置和（可选的）球拍姿态，预测未来球轨迹

三任务之间的关系是：球追踪器和球拍姿态估计器先在稀疏标注的真值帧上训练，然后部署在完整视频片段上生成密集的逐帧预测（"软标签"），这些连续序列被分割为历史和未来数据段，作为轨迹预测器的训练数据。

### 关键设计

#### 1. 数据集构建流程

- **视频来源**：从 YouTube 收集 942 场顶级职业比赛的转播视频，覆盖三种球拍运动
- **两阶段标注管线**：
    - **第一阶段**：众包标注员将原始视频分割为有效片段（5-10秒，球在运动中）
    - **第二阶段**：采用稀疏标注策略——每个片段中均匀采样 20% 的帧进行人工标注
- **标注内容**：球位置（红点）+ 可见性标志；球拍边界框（橙色矩形）+ 5个类型特定的关键点
- **数据规模**：1,672 个视频片段，435,179 帧，约 12,755 秒，64,042 个球标注，24,621 个球拍标注

#### 2. 任务设计与形式化

**球追踪** 有两种设置：
- 单帧设置：仅使用目标帧 $I_t$ 测试静态检测能力
- 多帧设置：使用目标帧和前5帧 $\{I_{t-5}, \ldots, I_t\}$ 利用时序上下文

**球拍姿态估计** 使用单帧设置，为每帧中的每个球拍预测边界框和5个关键点：

$$\{(x_i, y_i)\}_{i=1}^{5} \in \mathbb{R}^{10}$$

**球轨迹预测** 有两种模态设置和两种时长设置：
- 模态：仅球位置 vs. 球位置+球拍姿态
- 时长：短轨迹（历史20帧，预测5帧）vs. 长轨迹（历史80帧，预测20帧）

#### 3. 多模态融合策略（核心贡献）

本文在轨迹预测任务中探索了三种融合方式：

- **Ball-Only**：仅使用历史球坐标作为输入的单模态基线
- **Concat（拼接）融合**：将球坐标嵌入和球拍姿态嵌入在特征维度上拼接后送入骨干网络，每个时间步对所有特征等权处理
- **Cross-Attention（交叉注意力）融合**：球轨迹序列作为 Query，球拍姿态序列作为 Key 和 Value。模型可以在球轨迹的每个时间步动态加权并提取最相关的球拍姿态信息，有效过滤噪声并聚焦关键事件（如击球）

### 损失函数 / 训练策略

- 球追踪任务：使用标准目标检测/分割损失
- 球拍姿态估计：采用 RTMPose 框架，RTMDet 作为检测器生成边界框
- 轨迹预测：使用由感知模型生成的密集"软标签"进行训练，评价指标为 ADE 和 FDE（像素级欧氏距离）

## 实验关键数据

### 主实验

#### 球追踪结果（MS-TrackNetV3, BM=✓, #F=4，多运动训练最优模型）

| 运动 | 指标 | 多运动最优 | 单运动最优 | 提升 |
|------|------|-----------|-----------|------|
| 乒乓球 | mAP | **71.1** | 68.3 | +2.8 |
| 网球 | mAP | **81.9** | 68.7 | **+19.2%** |
| 羽毛球 | mAP | **83.1** | 72.5 | **+14.6%** |
| 乒乓球 | MDE | **3.41** | 6.63 | -48.6% |

#### 球拍姿态估计结果

| 训练模式 | 运动 | PCK@0.2 | MPJPE | mOKS | 检测mAP |
|----------|------|---------|-------|------|---------|
| 单运动 | 乒乓球 | 75.6 | 10.6 | 0.453 | 72.4 |
| **多运动** | **乒乓球** | **81.8** | **9.71** | **0.498** | **78.4** |
| 单运动 | 网球 | 83.7 | 5.87 | 0.574 | 73.4 |
| **多运动** | **网球** | **89.6** | **5.34** | **0.630** | **79.4** |
| 单运动 | 羽毛球 | 82.1 | 5.45 | 0.601 | 69.8 |
| **多运动** | **羽毛球** | **88.5** | **5.00** | **0.668** | **75.5** |

#### 轨迹预测结果（长轨迹，History=80, Future=20）

| 模型 | 输入 | 融合方式 | 乒乓球ADE | 网球ADE | 羽毛球ADE |
|------|------|----------|-----------|---------|-----------|
| LSTM | Ball | - | 113.9 | 62.5 | 118.7 |
| LSTM | Ball+Racket | Concat | 139.9 (+22.8%) | 76.8 (+22.9%) | 134.5 (+13.3%) |
| **LSTM** | **Ball+Racket** | **CrossAttn** | **101.3 (-11.1%)** | **55.5 (-11.2%)** | **114.6 (-3.5%)** |
| Transformer | Ball | - | 145.3 | 89.9 | 142.7 |
| Transformer | Ball+Racket | CrossAttn | 127.3 | 74.8 | 122.5 |

### 消融实验

#### 关键点检测难度分析（多运动RTMPose, PCK@0.2）

| 运动 | 顶部 | 底部 | 手柄 | 左侧 | 右侧 |
|------|------|------|------|------|------|
| 乒乓球 | 97.6 | 97.3 | 97.9 | **64.8** | **64.8** |
| 网球 | 98.6 | 98.9 | 92.6 | 79.7 | 80.1 |
| 羽毛球 | 99.4 | 99.7 | 97.3 | 74.6 | 75.5 |

**关键发现**：结构性关键点（顶部、底部、手柄）准确率超过 92%，但侧边关键点仅 64.8%-80.1%，因手部遮挡、运动模糊和视角敏感性导致检测困难。

### 关键发现

1. **多运动训练全面提升泛化能力**：mAP 在网球上提升 19.2%，羽毛球上提升 14.6%，表明训练多样数据迫使模型学习更鲁棒的特征
2. **背景建模大幅降低定位误差**：使用中值帧进行背景减除，MDE 降低 54%-61%
3. **朴素拼接融合反而有害**：Concat 方式在所有设置下均不如仅使用球位置的基线，因为大量轨迹样本中球拍信息不相关或缺失
4. **交叉注意力成功释放球拍数据价值**：LSTM+CrossAttn 是最优模型，准确预测击球后的方向转折点

## 亮点与洞察

- **数据集设计精巧**：稀疏标注策略（20%帧采样）在成本和质量之间取得良好平衡
- **跨运动知识迁移有效**：统一训练增强泛化，证明不同球拍运动之间存在可共享的视觉先验
- **"融合不如不融合"的反直觉发现**：简单拼接多模态特征反而降低性能，强调融合架构设计的重要性
- **Cross-Attention 的选择性关注机制**：在非击球帧自动忽略球拍信息，在击球帧重点关注，体现了智能融合的优势

## 局限与展望

- 侧边关键点检测精度低（64.8%-80.1%），需要处理手部遮挡和运动模糊
- 短轨迹设置下交叉注意力的改进幅度有限（多数样本球处于飞行中无击球事件）
- 当前仅2D标注，可扩展至3D轨迹重建和旋转估计
- 轨迹预测仅使用了LSTM和Transformer两种简单骨干，可探索更先进的时序模型

## 相关工作与启发

- **TrackNet系列**：单运动球追踪的开创性工作，RacketVision 在规模和多样性上显著超越
- **RTMPose/YOLO**：通用姿态估计和检测模型被成功迁移至运动分析领域
- **多模态融合启示**：在自动驾驶等领域广泛使用的注意力融合机制，在运动分析中同样至关重要

## 评分

- 新颖性: ⭐⭐⭐⭐ （首个多运动球拍姿态标注数据集，填补重要空白）
- 实验充分度: ⭐⭐⭐⭐⭐ （三任务全面评估，多维度分析）
- 写作质量: ⭐⭐⭐⭐ （结构清晰，分析深入）
- 价值: ⭐⭐⭐⭐ （数据集和融合洞察对社区有重要贡献）

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] UniOcc: A Unified Benchmark for Occupancy Forecasting and Prediction in Autonomous Driving](../../ICCV2025/autonomous_driving/uniocc_a_unified_benchmark_for_occupancy_forecasting_and_prediction_in_autonomou.md)
- [\[AAAI 2026\] PriorDrive: Enhancing Online HD Mapping with Unified Vector Priors](priordrive_enhancing_online_hd_mapping_with_unified_vector_p.md)
- [\[AAAI 2026\] TSBOW: Traffic Surveillance Benchmark for Occluded Vehicles Under Various Weather Conditions](tsbow_traffic_surveillance_benchmark_for_occluded_vehicles_under_various_weather.md)
- [\[AAAI 2026\] When Person Re-Identification Meets Event Camera: A Benchmark Dataset and An Attribute-guided Re-Identification Framework](when_person_re-identification_meets_event_camera_a_benchmark_dataset_and_an_attr.md)
- [\[CVPR 2026\] An Instance-Centric Panoptic Occupancy Prediction Benchmark for Autonomous Driving](../../CVPR2026/autonomous_driving/an_instance-centric_panoptic_occupancy_prediction_benchmark_for_autonomous_drivi.md)

</div>

<!-- RELATED:END -->
