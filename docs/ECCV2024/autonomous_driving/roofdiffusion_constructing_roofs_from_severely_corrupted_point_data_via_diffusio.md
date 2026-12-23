---
title: >-
  [论文解读] RoofDiffusion: Constructing Roofs from Severely Corrupted Point Data via Diffusion
description: >-
  [ECCV 2024][自动驾驶][扩散模型] RoofDiffusion 提出了一种基于条件扩散概率模型的端到端自监督方法，用于从严重稀疏（最高99%缺失）、不完整（80%区域遮挡）且含噪的屋顶高程图中恢复完整干净的高程信息，在自建的 PoznanRD 数据集和 BuildingNet 上显著超越传统插值方法和现有深度补全方法。
tags:
  - "ECCV 2024"
  - "自动驾驶"
  - "扩散模型"
  - "高程图修复"
  - "屋顶重建"
  - "深度补全"
  - "遥感"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/autonomous_driving/roofdiffusion_constructing_roofs_from_severely_corrupted_point_data_via_diffusio/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/autonomous_driving/roofdiffusion_constructing_roofs_from_severely_corrupted_point_data_via_diffusio/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# RoofDiffusion: Constructing Roofs from Severely Corrupted Point Data via Diffusion

**会议**: ECCV 2024  
**arXiv**: [2404.09290](https://arxiv.org/abs/2404.09290)  
**代码**: [https://github.com/kylelo/RoofDiffusion](https://github.com/kylelo/RoofDiffusion)  
**领域**: 自动驾驶  
**关键词**: 扩散模型, 高程图修复, 屋顶重建, 深度补全, 遥感  
**网页版**: [https://papernotes.org/ECCV2024/autonomous_driving/roofdiffusion_constructing_roofs_from_severely_corrupted_point_data_via_diffusio/](https://papernotes.org/ECCV2024/autonomous_driving/roofdiffusion_constructing_roofs_from_severely_corrupted_point_data_via_diffusio/)  

## 一句话总结

RoofDiffusion 提出了一种基于条件扩散概率模型的端到端自监督方法，用于从严重稀疏（最高99%缺失）、不完整（80%区域遮挡）且含噪的屋顶高程图中恢复完整干净的高程信息，在自建的 PoznanRD 数据集和 BuildingNet 上显著超越传统插值方法和现有深度补全方法。

## 研究背景与动机

**领域现状：** 数字表面模型（DSM，即高程图）是重建 3D 城市建筑的核心数据源。全球 OpenStreetMap 标注了超过 5 亿栋建筑，即使仅 1% 出现问题也意味着 500 万栋建筑需要修复。实际调查发现，USGS 3DEP LiDAR 数据中高达 34%-50% 的屋顶高程图受到不同程度的损坏。

**现有痛点：** 真实世界的屋顶高程图面临三大挑战：(1) **稀疏性**——低分辨率传感器或差的表面反射率导致点云密度极低；(2) **不完整性**——环境遮挡、周围高建筑或非正射角度导致大面积屋顶数据缺失；(3) **噪声**——树冠侵入建筑footprint区域，导致 LiDAR 采集到树而非屋顶。现有的 DEM 修复方法（IDW、Kriging、Spline）在小区域有效但对大面积复杂区域失败；深度补全方法针对均匀分布的稀疏深度图设计，无法处理大面积缺失。

**核心矛盾：** 屋顶高程图的损坏模式（极端稀疏 + 区域性大面积缺失 + 树噪声）与现有方法的假设不匹配——传统插值缺乏几何先验，深度补全假设稀疏均匀分布。

**切入角度：** 将屋顶高程修复概念化为图像修复任务，利用扩散模型学习屋顶高程图的强先验分布，以 footprint 为条件信息引导修复过程。灵感来自 JPEG 图像修复方法 Palette。

**核心idea：** 训练一个以损坏高程图和 footprint 为条件的扩散模型，学习屋顶结构的分布先验，配合精心设计的数据合成策略（树噪声模拟、多高斯掩码不完整性模拟）实现自监督训练。

## 方法详解

### 整体框架

RoofDiffusion 的 pipeline: (1) 输入损坏高程图 $\mathbf{z}$ 经过屋顶聚焦归一化转为 $[-1,1]$ 范围的 $\mathbf{x}$；(2) 前向过程对干净高程图 $\mathbf{x}_0$ 逐步加噪；(3) 反向过程以条件扩散模型 $\boldsymbol{\epsilon}_\theta$ 逐步去噪，条件输入为损坏高程图 $\mathbf{x}$ 和噪声调度参数 $\bar{\alpha}_t$；(4) 输出恢复后的 $\hat{\mathbf{x}}_0$ 反归一化回真实高度。训练数据通过自动合成损坏高程图获得，无需人工标注。

### 关键设计

1. **屋顶聚焦归一化 (Roof-Focused Height Map Normalization)**:

    - 功能：将各式各样高度的建筑统一归一化到 $[-1,1]$，适配扩散模型。
    - 核心思路：先识别屋顶最低像素并减去该值（聚焦屋顶相对结构），再用全局最大高差 $\overline{\underline{\mathbf{z}}}$（去掉最大 1% 异常值）进行归一化：
    $\mathbf{x} = \frac{2}{\overline{\underline{\mathbf{z}}}} \left(\mathbf{z} - \frac{1}{2}(\mathbf{z}_{\max} + \mathbf{z}_{\min})\right)$
      经分析 13k 建筑，确定截断值为 10 米。
    - 设计动机：自动驾驶深度图可用固定范围归一化，但屋顶高度跨度极大（平房 vs 高楼），需要自适应归一化。减去最低点后只关注屋顶结构变化。

2. **Footprint 嵌入的前向过程**:

    - 功能：在扩散前向过程中编码建筑 footprint 信息，使模型无需额外通道即可感知 footprint。
    - 核心思路：前向扩散不是标准的全图加噪，而是限制在 footprint 区域内加噪，footprint 外的像素设为 -1：
    $\mathbf{x}_t = \mathbf{m} \odot (\sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}) - \mathbf{m}'$
      其中 $\mathbf{m}$ 是 footprint 掩码，$\mathbf{m}'$ 是其补。
    - 设计动机：两个优势——(1) 模型可以直接从 $\mathbf{x}_t$ 中加噪区域推断 footprint 位置，无需额外输入通道；(2) 非建筑区域像素被固定为 -1，防止干扰预测。

3. **Footprint 掩码损失 (Masked Loss)**:

    - 功能：仅在 footprint 区域内计算噪声预测损失。
    - 核心思路：使用 L1 损失限制在 footprint 内：
    $L = \mathbb{E}_{(\mathbf{x}_0, \mathbf{x}, \mathbf{m}), t, \boldsymbol{\epsilon}} \|\mathbf{m} \odot (\boldsymbol{\epsilon} - \tilde{\boldsymbol{\epsilon}}_\theta)\|_1$
    - 设计动机：屋顶外区域无需预测，集中模型容量在屋顶结构恢复上。

4. **数据合成策略**:

    - **Tree Planting（树噪声模拟）**：收集 1k 棵真实树高程图，随机放置在 footprint 周围，用 max 操作合并树冠与屋顶。
    - **多高斯掩码不完整性模拟**：用多个不同位置和方差的高斯掩码遮挡屋顶区域，模拟各种遮挡模式——同侧多个高斯模拟整面遮挡，分散小高斯模拟小特征遮挡，大方差模拟软边界。
    - **No-FP 变体**：不使用 footprint 的版本，同时预测 footprint 和高度。

5. **PoznanRD 数据集**:

    - 功能：提供 13k 栋复杂屋顶几何的高质量数据集，支持训练和基准测试。
    - 来源：波兰波兹南市 16k 栋 LoD 2.2 级别屋顶mesh，减少平屋顶到 2k 后保留 13k，训练集 10k、测试集 3k。
    - 设计动机：现有数据集要么数量少（BuildingNet 2k）、要么几何简单（LoD 2.0 漏掉老虎窗和山墙），且无损坏数据聚焦。PoznanRD 专注复杂的"长尾"几何。

### 损失函数 / 训练策略

- 损失：footprint 掩码 L1 损失（公式如上）
- 自监督训练：从干净 mesh 渲染高程图作为 GT，自动合成损坏版本作为条件输入
- 噪声注入：全局高斯噪声 $\sigma \in [0, 0.05]$、0.01% 概率的异常值、30% 概率的 1-3 棵树噪声
- 反向过程使用条件 DDPM，以 $(\mathbf{x}_t, \mathbf{x}, \bar{\alpha}_t)$ 为条件输入 U-Net

## 实验关键数据

### 主实验

**PoznanRD 高程图补全（有 Footprint）：**

| 方法 | s95 i30 MAE | s95 i30 RMSE | s99 i80 MAE | s99 i80 RMSE |
|------|------------|-------------|------------|-------------|
| Linear | 0.236 | 0.461 | 0.868 | 1.218 |
| IDW | 0.239 | 0.449 | 0.827 | 1.172 |
| Spline | 0.278 | 0.508 | 0.888 | 1.260 |
| P.M. Diff. | 0.266 | 0.473 | 3.085 | 3.548 |
| **RoofDiffusion** | **0.162** | **0.342** | **0.603** | **0.916** |

在 99% 稀疏 + 80% 不完整的极端条件下，RoofDiffusion 的 MAE 比最优基线低 27%。

**无 Footprint 版本 vs 深度补全方法（PoznanRD）：**

| 方法 | s95 i30 MAE | s99 i60 MAE |
|------|------------|------------|
| pNCNN | 1.635 | 2.172 |
| CU-Net | 1.246 | 1.923 |
| **No-FP RoofDiffusion** | **0.319** | **1.200** |

**3D 重建增强（City3D 预处理器）：**

| 预处理方法 | s99 i30 RMSE | s99 i80 RMSE | 平均面数 |
|-----------|-------------|-------------|---------|
| City3D + IDW | 0.352 | 0.708 | 105-124 |
| City3D + P.M. Diff | 0.577 | 3.016 | 89-97 |
| **City3D + Ours** | **0.244** | **0.534** | **80-83** |

GT 点云输入 City3D 的 RMSE 为 0.104、面数 82.68，RoofDiffusion 预处理后面数已非常接近 GT。

### 消融实验

| 配置 | 说明 |
|------|------|
| Footprint 引导 vs 无 Footprint | Footprint 版本可处理 99% 稀疏 + 80% 不完整，无 FP 版本在 s95 以下有效 |
| 树噪声增强 | 消融显示树模拟增强对真实世界树噪声鲁棒性重要 |
| Footprint 预测 IoU | No-FP 版本在 s95 i30 达 92.14% IoU，远超 CU-Net 的 82.12% |

### 关键发现

- RoofDiffusion 在不完整性修复上优势最大，说明扩散模型学到了强屋顶结构先验
- 在 PoznanRD 训练的模型可泛化到未见过的 BuildingNet 数据集
- 在真实世界 LiDAR 数据（AHN3、Dales3D、USGS 3DEP）上展示了良好的合成到真实迁移能力
- Perona-Malik 扩散在极端条件下完全失败（MAE 从 0.266 飙升到 3.085），而 RoofDiffusion 保持稳定

## 亮点与洞察

1. **问题定义精准**：把屋顶修复这个遥感/3D重建问题巧妙转化为条件图像修复，借助扩散模型的强先验能力解决极端损坏
2. **Footprint 编码优雅**：通过前向过程中的掩码操作将 footprint 信息自然嵌入，无需额外输入通道
3. **数据合成策略完善**：树噪声用真实树高程图叠加、不完整性用多高斯掩码模拟，覆盖了真实世界的主要损坏模式
4. **工程闭环**：不仅做高程修复，还验证了作为 City3D 预处理器的端到端价值

## 局限与展望

- 在数据极少的区域可能产生"幻觉"——生成合理但不存在的屋顶结构（如老虎窗）
- 当前仅处理单栋建筑，未考虑建筑群间的空间关系
- 归一化策略对极端高度差的建筑（如摩天大楼）可能不够鲁棒
- 推理速度受限于扩散采样步数，实际部署需考虑加速

## 相关工作与启发

- 受 Palette（JPEG修复）启发使用条件扩散模型，但针对高程图的特殊性做了大量定制
- 与深度补全方法（pNCNN、CU-Net）相比，扩散模型的生成先验在"结构性缺失"上优势巨大
- 启发：对于特定领域的修复/补全任务，利用领域先验（如 footprint）条件化扩散模型 + 合成数据自监督训练是一个有效范式
- PoznanRD 数据集本身对屋顶重建研究有独立价值

## 评分

- 新颖性: ⭐⭐⭐⭐ 首次将扩散模型应用于DSM高程图补全，footprint编码方式新颖
- 实验充分度: ⭐⭐⭐⭐⭐ 合成+真实数据、定量+定性、多种基线、下游3D重建验证
- 写作质量: ⭐⭐⭐⭐ 结构清晰，问题阐述充分，数据集贡献有价值
- 价值: ⭐⭐⭐⭐ 对大规模城市3D重建有实际应用价值，数据集推动领域发展

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] Reliability in Semantic Segmentation: Can We Use Synthetic Data?](reliability_in_semantic_segmentation_can_we_use_synthetic_data.md)
- [\[ECCV 2024\] SFPNet: Sparse Focal Point Network for Semantic Segmentation on General LiDAR Point Clouds](sfpnet_sparse_focal_point_network_for_semantic_segmentation_on_general_lidar_poi.md)
- [\[CVPR 2025\] SuperPC: A Single Diffusion Model for Point Cloud Completion, Upsampling, Denoising, and Colorization](../../CVPR2025/autonomous_driving/superpc_a_single_diffusion_model_for_point_cloud_completion_upsampling_denoising.md)
- [\[ECCV 2024\] Optimizing Diffusion Models for Joint Trajectory Prediction and Controllable Generation](optimizing_diffusion_models_for_joint_trajectory_prediction_and_controllable_gen.md)
- [\[CVPR 2025\] WeatherGen: A Unified Diverse Weather Generator for LiDAR Point Clouds via Spider Mamba Diffusion](../../CVPR2025/autonomous_driving/weathergen_a_unified_diverse_weather_generator_for_lidar_point_clouds_via_spider.md)

</div>

<!-- RELATED:END -->
