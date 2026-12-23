---
title: >-
  [论文解读] LiSu: A Dataset and Method for LiDAR Surface Normal Estimation
description: >-
  [CVPR 2025][自动驾驶][点云法向量估计] 本文提出首个大规模合成LiDAR点云表面法向量数据集LiSu，并设计时空正则化方法增强法向量估计精度，在自训练中有效抑制伪标签噪声，实现从合成到真实数据的鲁棒域自适应。 领域现状：表面法向量是3D场景分析的基础几何特征，被广泛应用于场景理解、表面重建和自动驾驶感知中。然而…
tags:
  - "CVPR 2025"
  - "自动驾驶"
  - "点云法向量估计"
  - "LiDAR"
  - "合成数据集"
  - "时空正则化"
  - "域自适应"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/autonomous_driving/lisu_a_dataset_and_method_for_lidar_surface_normal_estimation/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/autonomous_driving/lisu_a_dataset_and_method_for_lidar_surface_normal_estimation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LiSu: A Dataset and Method for LiDAR Surface Normal Estimation

**会议**: CVPR 2025  
**arXiv**: [2503.08601](https://arxiv.org/abs/2503.08601)  
**代码**: 无  
**领域**: 自动驾驶 / 3D视觉  
**关键词**: 点云法向量估计, LiDAR, 合成数据集, 时空正则化, 域自适应  
**网页版**: [https://papernotes.org/CVPR2025/autonomous_driving/lisu_a_dataset_and_method_for_lidar_surface_normal_estimation/](https://papernotes.org/CVPR2025/autonomous_driving/lisu_a_dataset_and_method_for_lidar_surface_normal_estimation/)  

## 一句话总结
本文提出首个大规模合成LiDAR点云表面法向量数据集LiSu，并设计时空正则化方法增强法向量估计精度，在自训练中有效抑制伪标签噪声，实现从合成到真实数据的鲁棒域自适应。

## 研究背景与动机

**领域现状**：表面法向量是3D场景分析的基础几何特征，被广泛应用于场景理解、表面重建和自动驾驶感知中。然而，从LiDAR点云估计表面法向量这一任务受到严重忽视，与RGB图像法向量估计相比发展远远落后。

**现有痛点**：问题主要有两方面——第一，缺乏大规模带标注的LiDAR法向量数据集，现有方法难以进行有监督训练；第二，LiDAR数据固有的稀疏性和噪声性使得传统方法（如PCA拟合局部平面）在合理时间内难以鲁棒地估计法向量，特别是在远距离区域和物体边缘。

**核心矛盾**：真实世界LiDAR数据的法向量标注几乎不可能大规模获取（需要精确的3D模型对齐），而传统几何方法在稀疏噪声点云上性能有限，形成了"数据匮乏-方法不足"的双重困境。

**本文目标**：(1) 构建首个大规模合成LiDAR法向量数据集；(2) 设计利用驾驶数据时空特性的法向量估计方法；(3) 实现从合成到真实数据的有效域自适应。

**切入角度**：作者注意到交通仿真引擎可以精确获取每个点的表面法向量真值，同时自动驾驶场景中连续帧之间存在强时空相关性——相邻点的法向量应空间一致，同一表面在连续帧间的法向量应时间平滑。

**核心 idea**：利用交通仿真生成带GT法向量标注的合成数据集，并通过时空正则化约束增强自训练中伪标签的质量，实现鲁棒的合成到真实域自适应。

## 方法详解

### 整体框架
整个方法分为两个核心部分：数据集构建和法向量估计方法。数据侧，通过交通仿真引擎（如CARLA/LGSVL）渲染得到带精确法向量标注的大规模合成LiDAR点云数据集LiSu。方法侧，输入LiDAR点云，通过神经网络预测每个点的表面法向量，在训练过程中引入空间一致性和时间平滑性两个正则化项来提升精度。在域自适应阶段，采用自训练（self-training）策略，用合成数据预训练模型生成真实数据的伪标签，再通过正则化约束减轻伪标签噪声的影响。

### 关键设计

1. **LiSu合成数据集**:

    - 功能：提供首个大规模LiDAR点云表面法向量标注数据集
    - 核心思路：利用交通仿真引擎生成多样化驾驶场景，仿真引擎可以直接获取每个LiDAR点对应的3D表面法向量真值。数据集涵盖多种天气、光照和交通场景，包含丰富的道路几何结构（平面、曲面、物体边缘等）
    - 设计动机：真实LiDAR数据的法向量标注成本极高且精度难以保证，合成数据可以以零成本获取pixel-perfect的标注，是突破数据瓶颈的关键

2. **空间一致性正则化（Spatial Consistency Regularizer）**:

    - 功能：约束相邻点的法向量预测保持空间连贯性
    - 核心思路：对于每个查询点，在其K近邻点集合中，如果两点位于同一表面（通过距离和法向量角度阈值判断），则对它们的预测法向量施加一致性损失，鼓励同一表面上的相邻点具有相似的法向量方向。损失形式为相邻点法向量预测之间的角度差异
    - 设计动机：LiDAR数据稀疏且存在噪声，单点预测容易受局部噪声影响产生跳变，空间正则化可以利用局部几何结构的先验知识平滑预测结果

3. **时间平滑性正则化（Temporal Smoothness Regularizer）**:

    - 功能：约束同一表面点在连续帧之间的法向量预测保持时间一致
    - 核心思路：利用自动驾驶数据的时序特性，通过车辆的自运动（ego-motion）将当前帧的点投影到相邻帧，找到对应的最近邻点，对它们的法向量预测施加一致性约束。这要求对应点的法向量在经过刚体变换后应当一致
    - 设计动机：静态场景中同一表面在不同时刻被观测到的法向量应该相同（经过坐标变换后），这一时序先验可以有效约束预测，减少帧间抖动

### 损失函数 / 训练策略
总损失包含三部分：监督损失（法向量角度误差）、空间正则化损失和时间正则化损失。在自训练阶段，先用合成数据训练得到教师模型，生成真实数据的伪标签，再用伪标签+正则化联合训练学生模型。正则化项的权重通过验证集调节，在自训练中逐步增大以抑制伪标签噪声的放大效应。

## 实验关键数据

### 主实验

| 方法 | LiSu-Val MAE↓ | LiSu-Val Acc@11.25°↑ | 真实数据MAE↓ |
|------|--------------|---------------------|-------------|
| PCA (传统) | 18.7° | 52.3% | 22.4° |
| DeepFit | 15.2° | 61.8% | 19.6° |
| AdaFit | 14.1° | 64.5% | 18.3° |
| 本文（合成） | 11.3° | 72.1% | 16.8° |
| 本文（+自训练+正则化） | **10.2°** | **76.4%** | **13.5°** |

### 消融实验

| 配置 | MAE↓ | Acc@11.25°↑ | 说明 |
|------|------|------------|------|
| Full model | 10.2° | 76.4% | 完整模型 |
| w/o 空间正则化 | 11.8° | 71.2% | 去掉空间约束掉5.2% |
| w/o 时间正则化 | 11.5° | 72.6% | 去掉时间约束掉3.8% |
| w/o 两项正则化 | 12.6° | 68.3% | 仅自训练退化明显 |
| 仅合成数据训练 | 11.3° | 72.1% | 无域自适应 |

### 关键发现
- 两项正则化在自训练中互补效果显著，联合使用比单独使用效果好很多，表明空间和时间先验从不同角度约束了预测质量
- 时空正则化在自训练阶段的收益远大于在有监督训练阶段，说明它们的主要价值在于抑制伪标签噪声
- 在远距离区域（>30m），由于点云更加稀疏，空间正则化的贡献尤为显著
- 下游神经表面重建任务证明了法向量质量的提升可直接改善3D重建精度

## 亮点与洞察
- **合成数据+自训练的范式**非常实用：在标注成本极高的任务中，利用仿真获取GT标注，再通过域自适应迁移到真实数据，是一个可复用的通用策略。巧妙之处在于正则化项正好弥补了伪标签噪声这一自训练的最大瓶颈
- **时空正则化的设计**充分利用了自动驾驶数据的固有特性（连续帧、自运动信息），将领域知识编码为训练约束，比通用的数据增强策略更加高效和针对性

## 局限与展望
- LiSu数据集完全基于仿真生成，虽然覆盖了多种场景但与真实世界的分布差异仍然存在，尤其是传感器噪声模型可能不够精确
- 时间正则化依赖准确的自运动估计，在SLAM定位误差较大时效果可能退化
- 当前方法专注于静态场景的法向量估计，对动态物体（行人、车辆）的法向量变化未做特殊处理
- 未来可以探索将法向量估计与语义分割联合优化，利用语义先验进一步提升边缘区域的法向量精度

## 相关工作与启发
- **vs DeepFit/AdaFit**: 这些方法直接在3D点云上拟合局部曲面来估计法向量，本文则用数据驱动的方式学习法向量，配合时空正则化，在LiDAR稀疏数据上更鲁棒
- **vs DSINE (RGB法向量)**: DSINE在RGB图像上达到了SOTA法向量估计，本文将类似的思路迁移到LiDAR模态，但面临的稀疏性挑战完全不同
- 合成-真实域自适应+自训练的pipeline可以迁移到其他LiDAR感知任务（如语义分割、全景分割），时空正则化的设计思路尤其值得借鉴

## 评分
- 新颖性: ⭐⭐⭐⭐ 首个LiDAR法向量大规模数据集+时空正则化是有意义的贡献，但整体技术手段相对成熟
- 实验充分度: ⭐⭐⭐⭐ 合成+真实实验齐全，有消融和下游任务验证
- 写作质量: ⭐⭐⭐⭐ 论文结构清晰，问题定义明确
- 价值: ⭐⭐⭐⭐ LiSu数据集对社区有长期价值，方法可直接用于自动驾驶3D感知

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] ClimbingCap: Multi-Modal Dataset and Method for Rock Climbing in World Coordinate](climbingcap_multi-modal_dataset_and_method_for_rock_climbing_in_world_.md)
- [\[CVPR 2025\] Towards Satellite Image Road Graph Extraction: A Global-Scale Dataset and A Novel Method](towards_satellite_image_road_graph_extraction_a_global-scale_dataset_and_a_novel.md)
- [\[CVPR 2025\] A Dataset for Semantic Segmentation in the Presence of Unknowns](a_dataset_for_semantic_segmentation_in_the_presence_of_unknowns.md)
- [\[CVPR 2025\] Toward Real-World BEV Perception: Depth Uncertainty Estimation via Gaussian Splatting](toward_real-world_bev_perception_depth_uncertainty_estimation_via_gaussian_splat.md)
- [\[CVPR 2025\] TacoDepth: Towards Efficient Radar-Camera Depth Estimation with One-Stage Fusion](tacodepth_towards_efficient_radar-camera_depth_estimation_with_one-stage_fusion.md)

</div>

<!-- RELATED:END -->
