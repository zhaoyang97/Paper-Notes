---
title: >-
  [论文解读] Mixed Signals: A Diverse Point Cloud Dataset for Heterogeneous LiDAR V2X Collaboration
description: >-
  [ICCV 2025][自动驾驶][V2X 协作感知] Mixed Signals 是首个包含异构 LiDAR 配置（不同高度和倾斜角）的真实世界 V2X 数据集，由 3 辆自动驾驶车 + 路侧单元采集，提供 4.51 万点云帧和 24.06 万标注框，同时也是首个左行交通国家（澳大利亚）的 V2X 数据集。
tags:
  - "ICCV 2025"
  - "自动驾驶"
  - "V2X 协作感知"
  - "点云数据集"
  - "异构传感器"
  - "3D目标检测"
  - "弱势道路使用者"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICCV2025/autonomous_driving/mixed_signals_a_diverse_point_cloud_dataset_for_heterogeneous_lidar_v2x_collabor/)  
📖 在 [papernotes.org](https://papernotes.org/ICCV2025/autonomous_driving/mixed_signals_a_diverse_point_cloud_dataset_for_heterogeneous_lidar_v2x_collabor/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Mixed Signals: A Diverse Point Cloud Dataset for Heterogeneous LiDAR V2X Collaboration

**会议**: ICCV 2025  
**arXiv**: [2502.14156](https://arxiv.org/abs/2502.14156)  
**代码**: [https://mixedsignalsdataset.cs.cornell.edu/](https://mixedsignalsdataset.cs.cornell.edu/)  
**领域**: 自动驾驶  
**关键词**: V2X 协作感知, 点云数据集, 异构传感器, 3D目标检测, 弱势道路使用者  
**网页版**: [https://papernotes.org/ICCV2025/autonomous_driving/mixed_signals_a_diverse_point_cloud_dataset_for_heterogeneous_lidar_v2x_collabor/](https://papernotes.org/ICCV2025/autonomous_driving/mixed_signals_a_diverse_point_cloud_dataset_for_heterogeneous_lidar_v2x_collabor/)  

## 一句话总结

Mixed Signals 是首个包含异构 LiDAR 配置（不同高度和倾斜角）的真实世界 V2X 数据集，由 3 辆自动驾驶车 + 路侧单元采集，提供 4.51 万点云帧和 24.06 万标注框，同时也是首个左行交通国家（澳大利亚）的 V2X 数据集。

## 研究背景与动机

### V2X 协作感知的必要性

单车自动驾驶系统在复杂场景中仍面临严峻挑战：关键交通参与者可能被遮挡，传感器可能意外失效。随着自动驾驶车辆部署增多，多车之间以及车辆与基础设施之间的通信（V2X）为解决这些问题提供了新的可能——每辆车可以利用共享的感知信息检测自身传感器遗漏的道路使用者。

### 现有 V2X 数据集的三大缺陷

**1. 多样性不足**
- 所有现有数据集的联网自动驾驶车（CAV）都使用相同或极其相似的 LiDAR 配置。但在真实的协作感知部署中，不同厂商、不同车型的 LiDAR 安装位置、角度、型号很可能不同
- 现有数据集仅覆盖 3 个右行交通国家（中国、美国、德国），而全球约 1/3 的国家采用左行交通，代表了不同的交通动态

**2. 弱势道路使用者（VRU）覆盖不足**
- 行人、骑行者等弱势道路使用者在城市环境中大量存在
- V2V4Real 和 3 个合成数据集完全不包含 VRU 标注
- DAIR-V2X 虽标注了 4 类 VRU 但未公开类别分布
- TUMTrafV2X 的 VRU 仅占 24.6% 且评估时被忽略

**3. 数据质量参差不齐**
- 多智能体、多传感器设定下的数据采集和对齐极具挑战
- 位姿估计不精确和定位系统故障导致现有数据集的点云对齐质量差
- 标注跨时间步和跨视角的不一致性影响训练效果

### 核心贡献定位

Mixed Signals 通过三个"首次"来填补空白：

**首个异构 CAV LiDAR 配置**：3 辆车使用 2 种不同的传感器安装方式（不同高度和倾斜角）

**首个左行交通国家数据集**：在澳大利亚悉尼采集

**VRU 覆盖最充分**：VRU 标注框占总标注的 50.3%，远超其他数据集

## 方法详解

### 整体框架

数据采集系统由 3 辆联网自动驾驶车 + 1 个路侧单元（RSU）组成，总计配备 5 个 LiDAR 传感器。数据在悉尼一个繁忙的十字路口以 10Hz 采集 2 小时，精选 37 个 30 秒片段，包含丰富的车辆、行人和骑行者交互场景。

### 关键设计

#### 1. 异构传感器配置

- **功能**：使用不同安装方式的同型 LiDAR 创造传感器域差异
- **具体配置**：
    - **电动车（EV）×2**：OS1-128 beam LiDAR，安装高度 1.63m，**向下倾斜 15°**
    - **城市车辆（Laser）×1**：OS1-128 beam LiDAR，安装高度 1.9m，**水平安装**
    - **路侧单元（RSU）**：OS-Dome 128 beam（长距检测）+ OS1-64 beam（近距检测），安装高度 2.5m
- **设计动机**：虽然使用相同型号 LiDAR，但不同的高度和倾斜角创造了真实的domain gap——EV 的倾斜安装导致后方区域不可观测、缺失强度信息，这是之前数据集完全忽略的现实挑战

#### 2. 精确同步与定位

- **同步方案**：使用 GPS 时间戳在 10Hz 频率下对所有 LiDAR 进行时间对齐，跨传感器时间戳误差控制在 50ms 以内
- **定位方案**：
    - 不依赖城市环境中不稳定的 GNSS，而是使用**高密度精确点云地图**作为参考
    - 采用**扫描匹配技术**估计车辆位姿，定位精度达到 15cm 位置误差 + 0.4° 航向误差
    - 所有车辆和 RSU 都在统一的 `map_frame` 坐标系下定位
- **设计动机**：精确的对齐是 V2X 数据集的生命线。通过与现有数据集的对比可视化（Figure 4），Mixed Signals 在横向和纵向上都实现了明显更好的点云对齐

#### 3. 高质量标注

- **标注流程**：
    - 将所有智能体的点云聚合到 RSU TOP 传感器坐标系
    - 由专业标注公司 FlipSideAI 使用 SegmentsAI 工具进行 3D 框标注
    - 标注 10 个细粒度类别：Car, Truck, Pedestrian, Bus, Electric Vehicle, Trailer, Motorcycle/Bike, Bicycle, Portable Personal Mobility, Emergency Vehicle
    - 关键帧按 1Hz 采样进行人工标注，非关键帧通过最近前后关键帧的线性插值获得
    - 经历多轮监测、审查和修正循环
- **标注质量验证**：通过将一个物体在不同传感器中的标注框回投到同一坐标系，可视化标注的跨传感器和跨时间一致性（Figure 5），Mixed Signals 显著优于现有数据集
- **设计动机**：pioneer 数据集通常由非专业标注者标注，一致性差。本文投入大量标注资源确保可靠数据

#### 4. 检测类别设计

将 10 个细粒度标注类别合并为 3 个检测类：
- **Vehicle**：car, truck, emergency vehicle, bus, electric vehicle, trailer
- **Bike**：motorbike, bicycle, portable personal mobility
- **Pedestrian**：pedestrian

VRU（Bike + Pedestrian）占总标注框的 50.3%，是所有 V2X 数据集中最高的。

### 损失函数 / 训练策略

作为数据集论文，基准实验使用标准的 3D 目标检测设定：评估区域为 [-51.2, 51.2]m²，可见性阈值 5 个点，使用 BEV IoU 匹配（阈值 0.3/0.5/0.7）。

## 实验关键数据

### 主实验（协作目标检测）

| 方法 | Vehicle AP@0.5 | Bike AP@0.5 | Pedestrian AP@0.5 | 带宽 (MB) |
|------|---------------|-------------|-------------------|----------|
| No Fusion | 0.42 | 0.19 | 0.47 | 0.00 |
| Late Fusion | 0.43 | 0.56 | 0.57 | 0.11 |
| Laly Fusion | 0.61 | 0.68 | 0.69 | 0.11 |
| Early Fusion | 0.65 | 0.65 | 0.74 | 7.79 |
| V2V-Net | 0.72 | 0.69 | 0.42 | 4.19 |
| F-Cooper | 0.75 | 0.68 | 0.72 | 15.31 |
| where2comm | 0.77 | 0.74 | 0.31 | 16.78 |
| V2V-AM | 0.83 | 0.79 | 0.69 | 16.78 |
| **V2X-ViT** | **0.84** | **0.71** | **0.77** | 19.36 |
| **Attentive Fusion** | **0.82** | **0.71** | **0.74** | 5.26 |

### 消融实验（RSU增强的单车检测）

| 车辆+RSU | 方法 | Vehicle AP@0.5 | Bike AP@0.5 | Ped AP@0.5 |
|---------|------|---------------|-------------|------------|
| EV-1 | No Fusion (EV-1) | 0.33 | 0.28 | 0.37 |
| EV-1 | Attentive Fusion | **0.53** | **0.60** | **0.57** |
| EV-2 | No Fusion (EV-2) | 0.33 | 0.16 | 0.08 |
| EV-2 | Attentive Fusion | **0.56** | **0.56** | **0.40** |
| Laser | No Fusion (Laser) | 0.30 | 0.32 | 0.46 |
| Laser | Attentive Fusion | **0.71** | **0.66** | **0.58** |

Laser 车辆性能最好，因为其 LiDAR 水平安装有完整 360° 覆盖；EV 的倾斜 LiDAR 导致后方盲区和强度信息缺失。

### 关键发现

- **协作感知全面优于单车**：所有融合方法在所有类别上都超过 No Fusion 基线，验证了 V2X 的价值
- **性能-带宽trade-off**：Early/Intermediate 融合精度高但带宽消耗大，Late/Laly 融合带宽低但精度有限。Laly Fusion 在极低带宽下取得了有竞争力的结果，适合实际部署
- **异构传感器的 domain gap 真实存在**：EV 与 Laser 的性能差异显著，特别是 EV-2 的行人检测 AP 仅 0.08（无融合时），说明传感器配置差异造成的性能影响不容忽视
- **右行→左行的域差异**：直接迁移在右行数据集 V2V4Real 上训练的模型到 Mixed Signals，性能严重退化，预测的朝向方向错误——模型学到了右行交通的先验
- **VRU 检测仍有巨大提升空间**：即使是最好的方法，Bike 和 Pedestrian 的 AP 也明显低于 Vehicle，说明 VRU 检测需要专门的算法设计
- **RSU 通信普遍有益**：在V2I设定下，所有车辆通过与 RSU 通信都获得了显著的检测性能提升

## 亮点与洞察

- **问题定义精准**：异构传感器配置是 V2X 实际部署的真实挑战，但此前完全被忽略
- **数据质量标杆**：在同步精度（50ms）和定位精度（15cm/0.4°）上树立了新标准
- **VRU 覆盖的意义**：50.3% 的 VRU 标注比例使得弱势道路使用者检测成为一等公民，而非附属评估
- **左行交通的贡献**：揭示了交通方向作为Domain gap来源的重要性，之前的研究完全忽略了这一点
- **新任务定义**：RSU-enhanced单车检测任务的设定（固定 RSU 模型 + 可训练车端模型）更贴近实际场景

## 局限与展望

- **采集场景单一**：仅在悉尼一个十字路口采集，场景多样性有限
- **仅 LiDAR 标注**：缺少相机图像标注和融合标注
- **车辆数量有限**：最多 3 辆 CAV，相比合成数据集（最多 7 辆）规模较小
- **天气条件单一**：仅高峰时段晴天数据，缺少雨雾夜间等极端条件
- **Detection 为主**：虽然提供了 track ID，但 tracking 和 prediction 任务的基准尚不完善
- **VRU 体量不平衡**：虽然总体 VRU 比例高，但 portable personal mobility 等细粒度类别样本量仍可能不足

## 相关工作与启发

- **V2V4Real / V2X-Real**：美国采集的真实 V2X 数据集，本文证明了其对左行交通场景的不可迁移性
- **DAIR-V2X**：中国采集的大规模 V2I 数据集，但受地理访问限制
- **V2X-Sim / OPV2V**：合成 V2X 数据集，规模大但缺少真实世界的异构性
- **Laly Fusion**：低带宽高效融合方法，在本数据集上表现出色，值得进一步研究
- 启示：V2X 数据集建设需要更多地考虑部署多样性（传感器异构、交通规则差异、环境多样性）

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ — 首个异构传感器+首个左行交通V2X数据集
- 实验充分度: ⭐⭐⭐⭐ — 基准全面但场景单一
- 写作质量: ⭐⭐⭐⭐ — 对比分析清晰，可视化丰富
- 价值: ⭐⭐⭐⭐⭐ — 对V2X社区的基础设施贡献极大

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] Unlocking Generalization Power in LiDAR Point Cloud Registration](../../CVPR2025/autonomous_driving/unlocking_generalization_power_in_lidar_point_cloud_registration.md)
- [\[ICCV 2025\] TrackAny3D: Transferring Pretrained 3D Models for Category-unified 3D Point Cloud Tracking](trackany3d_transferring_pretrained_3d_models_for_category-unified_3d_point_cloud.md)
- [\[CVPR 2025\] WeatherGen: A Unified Diverse Weather Generator for LiDAR Point Clouds via Spider Mamba Diffusion](../../CVPR2025/autonomous_driving/weathergen_a_unified_diverse_weather_generator_for_lidar_point_clouds_via_spider.md)
- [\[ICCV 2025\] DeSPITE: Exploring Contrastive Deep Skeleton-Pointcloud-IMU-Text Embeddings for Advanced Point Cloud Human Activity Understanding](despite_exploring_contrastive_deep_skeletonpointcloudimutext.md)
- [\[NeurIPS 2025\] V2X-Radar: A Multi-Modal Dataset with 4D Radar for Cooperative Perception](../../NeurIPS2025/autonomous_driving/v2x-radar_a_multi-modal_dataset_with_4d_radar_for_cooperative_perception.md)

</div>

<!-- RELATED:END -->
