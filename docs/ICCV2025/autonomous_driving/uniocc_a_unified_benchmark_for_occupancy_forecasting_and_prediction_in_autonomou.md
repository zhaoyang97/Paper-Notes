---
title: >-
  [论文解读] UniOcc: A Unified Benchmark for Occupancy Forecasting and Prediction in Autonomous Driving
description: >-
  [ICCV 2025][自动驾驶][占据栅格预测] 提出 UniOcc，首个统一的 2D/3D 占据预测与预报基准，整合 nuScenes、Waymo、CARLA 和 OpenCOOD 四个数据源，引入逐体素流标注和不依赖真值标签的评估指标，通过大规模实验揭示了体素级流信息和跨域训练对占据任务的重要价值。
tags:
  - "ICCV 2025"
  - "自动驾驶"
  - "占据栅格预测"
  - "占据预测基准"
  - "体素流"
  - "跨数据集训练"
  - "协同驾驶"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICCV2025/autonomous_driving/uniocc_a_unified_benchmark_for_occupancy_forecasting_and_prediction_in_autonomou/)  
📖 在 [papernotes.org](https://papernotes.org/ICCV2025/autonomous_driving/uniocc_a_unified_benchmark_for_occupancy_forecasting_and_prediction_in_autonomou/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# UniOcc: A Unified Benchmark for Occupancy Forecasting and Prediction in Autonomous Driving

**会议**: ICCV 2025  
**arXiv**: [2503.24381](https://arxiv.org/abs/2503.24381)  
**代码**: [uniocc.github.io](https://uniocc.github.io/)  
**领域**: 自动驾驶  
**关键词**: 占据栅格预测, 占据预测基准, 体素流, 跨数据集训练, 协同驾驶  
**网页版**: [https://papernotes.org/ICCV2025/autonomous_driving/uniocc_a_unified_benchmark_for_occupancy_forecasting_and_prediction_in_autonomou/](https://papernotes.org/ICCV2025/autonomous_driving/uniocc_a_unified_benchmark_for_occupancy_forecasting_and_prediction_in_autonomou/)  

## 一句话总结

提出 UniOcc，首个统一的 2D/3D 占据预测与预报基准，整合 nuScenes、Waymo、CARLA 和 OpenCOOD 四个数据源，引入逐体素流标注和不依赖真值标签的评估指标，通过大规模实验揭示了体素级流信息和跨域训练对占据任务的重要价值。

## 研究背景与动机

### 问题定义

占据栅格地图（OGM）将环境离散化为 2D/3D 栅格，每个单元标注是否被占据及其语义类别，是自动驾驶安全感知的核心表示。该领域有两个代表性任务：
- **占据预测（Occupancy Prediction）**：从当前帧传感器数据重建当前场景的占据表示
- **占据预报（Occupancy Forecasting）**：基于历史观测预测未来多帧的占据状态

### 已有方法的不足

**伪标签质量不佳**：nuScenes 和 Waymo 缺乏官方占据标注，现有方法依赖 Occ3D、SurroundOcc 等生成的伪标签，这些标签只能捕捉 LiDAR 反射表面（如车辆侧面），无法准确表示物体的完整 3D 占据形状

**评估指标受限**：标准 IoU 指标只能与有缺陷的伪标签比较，无法发现预测结果实际上比"真值"更完整的情况（如模型预测出完整的车辆形状，但伪标签只有侧面）

**数据集碎片化**：不同数据集有不同的传感器配置、数据格式、采样率和标注类型，模型在 nuScenes 训练后无法直接迁移到 Waymo

**缺少逐体素流**：现有 3D 占据标签缺乏运动流信息，限制了对动态场景线索的利用

**缺乏协同驾驶支持**：无数据集支持多车协同的占据预报场景

### 核心动机

构建一个**统一、全面、可扩展**的占据基准，解决数据碎片化、标签质量差、评估不完善三大痛点，并通过体素级流信息填补动态建模的空白。

## 方法详解

### 整体框架

UniOcc 不是一个具体的预测模型，而是一个完整的基准框架，包含三个层面：
1. **统一数据格式**：定义任务无关的标准化数据表示
2. **统一数据来源**：整合四个数据集为统一格式
3. **统一评估体系**：提供基于真值和不依赖真值的评估指标

### 关键设计

#### 1. **统一数据格式与逐体素流标注**

- **功能**：定义标准化的语义占据标签 $G \in \{0,...,C\}^{L \times W \times H}$、相机图像、FOV 掩码、相机内外参、自车位姿等数据格式。
- **核心思路**：

  **前向体素流**：为每个体素计算独立的 3D 位移向量 $F \in \mathbb{R}^{L \times W \times H \times 3}$：
  - 对动态前景物体（车辆、行人）：利用目标的 3D 框和帧间位姿变换计算每个体素的独立位移，捕捉完整的平移+旋转运动
  - 对静态背景（道路、植被）：通过自车运动的逆变换计算

  **后向体素流**：类似地定义 $B \in \mathbb{R}^{L \times W \times H \times 3}$，计算从时刻 $t$ 到 $t-1$ 的位移。

- **设计动机**：
    - 与 CarlaSC 的**目标级流**（同一物体所有体素共享一个速度）不同，UniOcc 的体素级流保留了**旋转运动**信息
    - 前向+后向双向流支持正向预报和反向时间训练策略
    - 体素级流可直接用于基于流的物体跟踪

#### 2. **不依赖真值的评估指标**

- **功能**：提出不需要完美真值标签即可评估占据质量的指标。
- **核心思路**：

  标准 IoU 的问题在于伪标签不完整（如图 4 展示的 Occ3D 中车辆只有部分形状），一个预测出完整车辆的模型反而会被惩罚。UniOcc 引入：

  - **IoU$_\text{bg}$**：背景区域的 IoU，评估场景布局的准确性
  - **$P_\text{car}$**：基于 Chamfer 距离的车辆形状评分，不受伪标签不完整的影响
  - 结合传统 IoU$_\text{geo}$ 和 mIoU$_\text{geo}$ 形成综合评估

- **设计动机**：在 nuScenes 等真实世界数据集上，伪标签的质量本身就是一个问题。通过不依赖真值的指标，可以揭示模型的真实能力，避免"模型比标签好但指标显示差"的悖论。

#### 3. **统一跨数据集训练与评估框架**

- **功能**：将 nuScenes、Waymo、CARLA、OpenCOOD 四个来源的数据统一为相同格式，支持一键跨数据集训练。
- **核心思路**：
    - 统一坐标系：以自车为中心，+x 对齐行进方向，+y 向左，+z 向上
    - 统一标签映射：不同数据集的语义类别映射到统一类别表
    - 统一采样率处理：支持 2Hz（nuScenes）和 10Hz（Waymo）的混合训练
    - CARLA 提供无限量的完美真值数据用于预训练或增强

- **设计动机**：数据多样性是提升模型泛化能力的关键。通过统一格式消除工程障碍，使跨数据集实验可在一条命令内完成。

#### 4. **占据处理工具包**

- **功能**：提供从占据栅格中提取物体、跟踪物体、对齐物体形状的完整工具链。
- **核心思路**：
    - **物体分割**：通过连通分量标记（6-连通 CCL）提取单个物体
    - **边界框拟合**：旋转卡尺法（Rotating Calipers）在水平面拟合最小包围矩形
    - **基于流的跟踪**：利用前向流预测下一帧各物体体素位置，通过匈牙利算法进行跨帧关联
    - **形状对齐**：PCA 确定规范朝向，支持跨帧形状分析

- **设计动机**：将占据表示的潜力扩展到检测和跟踪等下游任务，形成完整的管线。

### 损失函数 / 训练策略

UniOcc 本身作为基准，支持多种模型训练。关键训练发现：
- 使用统一流程可以一键配置任意数据集组合进行训练
- 支持体素级流监督作为额外训练信号
- 跨域训练支持源域预训练 + 目标域微调

## 实验关键数据

### 主实验

体素级流对 OccWorld 占据预报的提升（nuScenes）：

| 流类型 | mIoU$_\text{geo}$ (0s)↑ | mIoU$_\text{geo}$ (3s)↑ | IoU$_\text{bg}$↑ | $P_\text{car}$↑ |
|--------|------------------------|------------------------|------------------|-----------------|
| 无流 | 66.79 | 18.13 | 53.27 | 77.83 |
| 目标级流 | 65.41 | 18.40 | 54.15 | 76.25 |
| **体素级流** | **70.64** | **19.06** | **59.56** | **82.57** |

跨数据集训练对 OccWorld 的影响（测试于 nuScenes）：

| 训练源 | mIoU$_\text{geo}$ (0s)↑ | IoU$_\text{geo}$ (0s)↑ | IoU$_\text{bg}$↑ | $P_\text{car}$↑ |
|--------|------------------------|------------------------|------------------|-----------------|
| nuScenes | 70.64 | 62.62 | 59.56 | 82.57 |
| Waymo | 63.22 | 60.42 | 49.90 | 72.54 |
| CARLA | 29.93 | 49.32 | 78.99 | — |
| nuScenes + Waymo | **71.80** | **63.12** | 60.23 | **83.14** |

### 消融实验

跨域泛化性分析（在不同数据源上训练/测试 OccWorld）：

| 训练→测试 | mIoU$_\text{geo}$ (0s)↑ | IoU$_\text{geo}$ (0s)↑ | 说明 |
|-----------|------------------------|------------------------|------|
| nuScenes→nuScenes | 70.64 | 62.62 | 域内基线 |
| Waymo→nuScenes | 63.22 | 60.42 | 跨域性能下降 |
| CARLA→nuScenes | 29.93 | 49.32 | Sim-to-Real 差距大 |
| nuScenes+Waymo→nuScenes | 71.80 | 63.12 | 混合训练改善 |
| nuScenes+CARLA→nuScenes | 71.47 | 62.94 | 合成数据有一定帮助 |

### 关键发现

1. **体素级流显著优于目标级流和无流**：mIoU$_\text{geo}$ (0s) 提升 3.85（70.64 vs 66.79），证实体素级旋转信息的价值
2. **跨域泛化是核心挑战**：Waymo→nuScenes 性能下降约 10%，CARLA→Real 下降更多
3. **混合真实数据集训练有效**：nuScenes+Waymo 联合训练在两个域上都有提升
4. **伪标签的不完美性被验证**：$P_\text{car}$ 指标揭示了 IoU 无法发现的质量差异
5. **CARLA 合成数据作为辅助有一定价值**：但 Sim-to-Real gap 仍是主要瓶颈

## 亮点与洞察

1. **基准级贡献**：UniOcc 不是一个模型创新，而是一个基础设施级贡献，统一了四个数据源、多种任务和评估指标
2. **体素级流的价值被首次系统验证**：相比目标级流，体素级流能捕捉旋转运动，对预报任务提升显著
3. **不依赖真值的评估指标**：解决了"用错误的标准评估正确结果"的根本性问题
4. **首个协同驾驶占据预报支持**：通过 OpenCOOD 扩展到多车协同场景
5. **完整的工具链**：从数据生成到物体跟踪的端到端工具包，降低了研究门槛

## 局限与展望

1. **伪标签质量仍是瓶颈**：虽然引入了不依赖真值的指标，但训练仍依赖伪标签
2. **Sim-to-Real 差距大**：CARLA 数据直接用于真实世界效果有限
3. **统一类别映射的信息损失**：不同数据集的类别粒度不同，统一映射不可避免地损失信息
4. **仅验证了 OccWorld 一个模型**：基准的通用性需要更多模型的验证
5. **缺少端到端规划任务的评估**：未验证改进的占据预测/预报对下游规划的影响

## 相关工作与启发

- 受 **UniTraj**（统一轨迹预测基准）启发，将统一框架思想引入占据预测领域
- 与 **CarlaSC** 的区别：CarlaSC 提供目标级流且仅为模拟器数据，UniOcc 提供体素级流且整合真实+模拟数据
- 与 **LetOccFlow** 的区别：后者仅考虑水平方向流，UniOcc 提供完整的 3D 位移
- 为占据预测/预报领域提供了类似 nuScenes 对 3D 检测的标准化作用

## 评分

- **新颖性**: ⭐⭐⭐⭐ — 体素级流和无真值指标有创新，但核心贡献是工程整合
- **实验充分度**: ⭐⭐⭐⭐⭐ — 大量跨数据集实验，多种消融，系统性强
- **写作质量**: ⭐⭐⭐⭐ — 结构清晰，数据详实
- **价值**: ⭐⭐⭐⭐⭐ — 基准级贡献对整个领域有长期推动作用

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] An Instance-Centric Panoptic Occupancy Prediction Benchmark for Autonomous Driving](../../CVPR2026/autonomous_driving/an_instance-centric_panoptic_occupancy_prediction_benchmark_for_autonomous_drivi.md)
- [\[ICCV 2025\] Language Driven Occupancy Prediction (LOcc)](language_driven_occupancy_prediction.md)
- [\[ICCV 2025\] SA-Occ: Satellite-Assisted 3D Occupancy Prediction in Real World](sa-occ_satellite-assisted_3d_occupancy_prediction_in_real_world.md)
- [\[ICCV 2025\] Future-Aware Interaction Network For Motion Forecasting](future-aware_interaction_network_for_motion_forecasting.md)
- [\[ICCV 2025\] Semantic Causality-Aware Vision-Based 3D Occupancy Prediction](semantic_causality-aware_vision-based_3d_occupancy_prediction.md)

</div>

<!-- RELATED:END -->
