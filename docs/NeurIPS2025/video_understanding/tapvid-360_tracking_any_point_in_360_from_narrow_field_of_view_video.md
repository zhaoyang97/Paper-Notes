---
title: >-
  [论文解读] TAPVid-360: Tracking Any Point in 360 from Narrow Field of View Video
description: >-
  [NeurIPS 2025][视频理解][点跟踪] 本文提出TAPVid-360任务和数据集，要求模型在窄视野视频中跟踪查询点的3D方向（包括视野外的点），通过利用360度视频生成训练数据并微调CoTracker3实现方向预测，在视野外跟踪上远超现有方法。 人类具有出色的全景心理模型构建能力——即使只能看到周围环境的一小部分…
tags:
  - "NeurIPS 2025"
  - "视频理解"
  - "点跟踪"
  - "360度视频"
  - "视野外跟踪"
  - "空间表征"
  - "全景理解"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/video_understanding/tapvid-360_tracking_any_point_in_360_from_narrow_field_of_view_video/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/video_understanding/tapvid-360_tracking_any_point_in_360_from_narrow_field_of_view_video/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# TAPVid-360: Tracking Any Point in 360 from Narrow Field of View Video

**会议**: NeurIPS 2025  
**arXiv**: [2511.21946](https://arxiv.org/abs/2511.21946)  
**代码**: [https://finlay-hudson.github.io/tapvid360](https://finlay-hudson.github.io/tapvid360) (项目页面)  
**领域**: 视频理解  
**关键词**: 点跟踪, 360度视频, 视野外跟踪, 空间表征, 全景理解  
**网页版**: [https://papernotes.org/NeurIPS2025/video_understanding/tapvid-360_tracking_any_point_in_360_from_narrow_field_of_view_video/](https://papernotes.org/NeurIPS2025/video_understanding/tapvid-360_tracking_any_point_in_360_from_narrow_field_of_view_video/)  

## 一句话总结

本文提出TAPVid-360任务和数据集，要求模型在窄视野视频中跟踪查询点的3D方向（包括视野外的点），通过利用360度视频生成训练数据并微调CoTracker3实现方向预测，在视野外跟踪上远超现有方法。

## 研究背景与动机

人类具有出色的全景心理模型构建能力——即使只能看到周围环境的一小部分，也能在脑海中维持完整的空间表征，保持对不可见物体的持续追踪（如背后的椅子）。然而，当前的计算机视觉系统在这种持续性、全景性的场景理解上严重不足。

在Track Any Point (TAP) 任务中，现有方法只能跟踪视野内的2D点。当目标点离开视野时，跟踪基本失效，只能在目标重新出现时作为重识别问题处理。TAPVid-3D虽然引入了3D轨迹预测，但训练数据要求完整的4D场景模型，数据获取成本极高，且大多数实现仍然是2.5D表示（像素+深度），无法解决视野外跟踪的问题。

本文的核心洞察是：**消费级360度相机的普及提供了大量全景视频数据，可以利用这些数据作为监督信号来训练模型学习"物体永恒性"和视野外推理能力。** 关键创新是将跟踪问题从预测2D坐标转化为预测3D方向单位向量——类似于人类能大致指出身后椅子的方向（但不一定知道距离）。

## 方法详解

### 整体框架

整个pipeline分为三个阶段：
1. **数据集构建**：从360度视频中生成带有方向跟踪标注的窄视野透视视频
2. **基线模型**：修改CoTracker3使其预测旋转矩阵而非位移
3. **评估**：在自定义的TAPVid360-10k基准上评估

### 关键设计

1. **TAPVid-360任务定义**: 给定窄视野透视视频和第一帧的查询像素，目标是预测每个查询点在每帧中的3D方向单位向量（在相机坐标系下）。这种方向表示有两个优势：(a) 可以表示任意方向（包括相机后方180度以外的点）；(b) 不需要估计距离，降低了任务难度。

2. **数据生成Pipeline**: 这是本文最重要的贡献。从360-1M数据集出发：

    - **粗过滤**：保留点赞>15的视频（约10万），检测并移除非360格式、静态、180度格式视频，检查边缘接缝连续性
    - **细过滤**：将视频切分为10秒片段，通过光流过滤静态内容，用PySceneDetect检测场景切换，用水印检测网络移除含水印片段，最终得到约13万高质量片段
    - **目标检测与跟踪**：用Lang-SAM在首帧检测动态物体（人、车、动物等），然后用SAM2将分割掩码传播到全视频
    - **透视投影与点跟踪**：为每个物体生成追踪该物体的透视视频，在透视视频上用CoTracker3进行2D点跟踪，再通过相机内参转换为3D方向单位向量
    - **新视角采样**：用多种相机运动策略（螺旋、随机、模拟人类运动等）从原始360视频中采样新的透视视频，将已得到的3D方向作为该视角下的ground truth

3. **CoTracker360基线模型**: 在CoTracker3基础上进行修改：

    - 将解码器的最后一层替换为输出9维向量的线性层（3×3矩阵），通过Procrustes正交化投影为旋转矩阵
    - 将初始查询点的像素坐标转换为方向单位向量，然后用预测的旋转矩阵逐帧更新方向
    - 使用Huber损失监督方向预测
    - 在5K训练样本上微调120个epoch

### 评估指标

- **<δ_avg^x**: 预测方向在角度阈值内的比例（阈值基于每像素对应的角度0.2755°）
- **AD_avg^x**: 预测方向与真实方向的平均角度距离
- 每个指标细分为：视野内（IF）、视野外（OOF）和全部（all）

## 实验关键数据

### 主实验：TAPVid360-10k跟踪性能

| 方法 | <δ_avg (all) | <δ_avg (IF) | <δ_avg (OOF) | AD_avg (all)↓ | AD_avg (IF)↓ | AD_avg (OOF)↓ |
|------|-------------|-------------|--------------|--------------|-------------|--------------|
| TAPNext | 0.008 | 0.019 | 0.0004 | 51.98° | 36.59° | 62.46° |
| TAPIR | 0.011 | 0.025 | 0.0003 | 49.81° | 33.88° | 60.52° |
| BootsTAPIR | 0.013 | 0.029 | 0.0005 | 48.36° | 33.32° | 58.38° |
| TAPIP3D | 0.248 | 0.470 | 0.085 | 36.44° | 23.32° | 45.80° |
| SpatialTracker | 0.224 | 0.489 | 0.030 | 38.88° | 22.16° | 50.44° |
| CoTracker3 | 0.244 | 0.559 | 0.016 | 37.43° | 17.64° | 50.98° |
| **CoTracker360 (Ours)** | **0.239** | 0.406 | **0.116** | **8.27°** | **3.95°** | **10.98°** |

### 数据集统计对比

| 数据集 | 视频数 | 片段数 | 轨迹/片段 | 真实/合成 | 数据类型 |
|--------|--------|--------|----------|----------|---------|
| TAPVid-Kinetics | 1,189 | - | 26.3 | 真实 | 2D |
| TAPVid-3D | 2,828 | 4,569 | 50-1024 | 真实 | 3D |
| **TAPVid360-10k** | **4,772** | **4,772** | **256** | **真实** | **360** |

### 关键发现

- CoTracker360在视野外跟踪上实现了突破性改进：OOF角度距离从TAPIP3D的45.80°降至10.98°，**降低了4倍以上**
- 现有2D TAP方法（TAPIR等）在视野外完全失败（<δ_avg OOF接近0）
- 数据集包含3628万个视野内点和4564万个视野外点，充分覆盖了不同可见性条件
- CoTracker3虽然视野内精度最高（0.559），但视野外几乎无法工作（0.016）

## 亮点与洞察

- 优雅地将点跟踪问题从2D/3D坐标重新表述为3D方向预测，避开了深度估计和完整3D重建的困难
- 巧妙利用360度视频作为免费的监督信号源——不需要3D ground truth，只需要2D跟踪+相机内参就能得到方向标注
- 数据生成pipeline设计严谨：多层过滤（粗+细）+自动化标注（Lang-SAM→SAM2→CoTracker3），具有很强的可扩展性
- 模型修改极其简洁——仅修改了CoTracker3的最后一层并微调，就实现了巨大性能提升，说明方向表示比坐标表示更适合全景跟踪
- 将"物体永恒性"（object permanence）作为硬约束融入任务定义中

## 局限与展望

- 数据集使用固定视野角度，未能测试模型对不同FOV或变焦的适应能力
- 基线模型使用固定的位置编码，无法处理动态变化的视野
- 缺乏不确定性建模——模型无法表达对视野外点位置的置信度
- 仅在5K训练样本上微调，数据pipeline的扩展潜力尚未充分发挥
- 未与SLAM等传统方法进行比较

## 相关工作与启发

- 该工作将TAP点跟踪与360度视频理解两个领域创新性地结合，开辟了全景点跟踪的新方向
- 利用360度视频作为监督信号的思路值得借鉴——类似地，其他需要全局空间理解的任务（如导航、空间推理）也可以从360视频中获取训练信号
- 方向表示（而非坐标表示）的思路可能对SLAM、视觉定位等任务有启发
- 下游应用包括：机器人主动视觉、重识别先验、视频生成的时序一致性约束

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ — 任务定义新颖，数据生成方法创新
- 实验充分度: ⭐⭐⭐⭐ — 多种基线对比，数据集统计详尽，定性定量兼备
- 写作质量: ⭐⭐⭐⭐⭐ — 逻辑严谨，从人类认知类比出发引入问题，表述清晰
- 价值: ⭐⭐⭐⭐⭐ — 开辟全新研究方向，数据集和任务设计将推动后续研究

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] MV-TAP: Tracking Any Point in Multi-View Videos](../../CVPR2026/video_understanding/mv-tap_tracking_any_point_in_multi-view_videos.md)
- [\[CVPR 2025\] ETAP: Event-based Tracking of Any Point](../../CVPR2025/video_understanding/etap_event-based_tracking_of_any_point.md)
- [\[ICCV 2025\] Beyond the Frame: Generating 360° Panoramic Videos from Perspective Videos](../../ICCV2025/video_understanding/beyond_the_frame_generating_360deg_panoramic_videos_from_perspective_videos.md)
- [\[ECCV 2024\] Self-Supervised Any-Point Tracking by Contrastive Random Walks](../../ECCV2024/video_understanding/self-supervised_any-point_tracking_by_contrastive_random_walks.md)
- [\[CVPR 2026\] Generative Point Tracking and Forecasting](../../CVPR2026/video_understanding/generative_point_tracking_and_forecasting.md)

</div>

<!-- RELATED:END -->
