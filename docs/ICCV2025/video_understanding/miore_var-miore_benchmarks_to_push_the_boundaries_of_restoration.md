---
title: >-
  [论文解读] MIORe & VAR-MIORe: Benchmarks to Push the Boundaries of Restoration
description: >-
  [ICCV 2025][视频理解][运动去模糊] 提出 MIORe 和 VAR-MIORe 两个多任务运动复原基准数据集，使用 1000fps 工业级相机和专业镜头阵列采集，涵盖从极微到极端的全运动幅度谱，通过自适应帧平均机制生成一致运动模糊，为去模糊、帧插值和光流估计提供统一评估平台。 现有运动复原数据集存在多个关键局限：…
tags:
  - "ICCV 2025"
  - "视频理解"
  - "运动去模糊"
  - "视频帧插值"
  - "光流估计"
  - "高帧率数据集"
  - "多任务基准"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICCV2025/video_understanding/miore_var-miore_benchmarks_to_push_the_boundaries_of_restoration/)  
📖 在 [papernotes.org](https://papernotes.org/ICCV2025/video_understanding/miore_var-miore_benchmarks_to_push_the_boundaries_of_restoration/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MIORe & VAR-MIORe: Benchmarks to Push the Boundaries of Restoration

**会议**: ICCV 2025  
**arXiv**: [2509.06803](https://arxiv.org/abs/2509.06803)  
**代码**: [https://github.com/george200150/MIORe](https://github.com/george200150/MIORe)  
**领域**: 图像/视频复原  
**关键词**: 运动去模糊, 视频帧插值, 光流估计, 高帧率数据集, 多任务基准  
**网页版**: [https://papernotes.org/ICCV2025/video_understanding/miore_var-miore_benchmarks_to_push_the_boundaries_of_restoration/](https://papernotes.org/ICCV2025/video_understanding/miore_var-miore_benchmarks_to_push_the_boundaries_of_restoration/)  

## 一句话总结

提出 MIORe 和 VAR-MIORe 两个多任务运动复原基准数据集，使用 1000fps 工业级相机和专业镜头阵列采集，涵盖从极微到极端的全运动幅度谱，通过自适应帧平均机制生成一致运动模糊，为去模糊、帧插值和光流估计提供统一评估平台。

## 研究背景与动机

现有运动复原数据集存在多个关键局限：

**帧率受限**：GoPro（240fps）等数据集帧率有限，制约了运动模糊的控制范围和光流数据质量

**运动单一**：大多数数据集仅涵盖有限运动类型、固定运动幅度，缺乏从微弱到极端的连续运动变化

**任务割裂**：去模糊（GoPro）、帧插值（Vimeo90K）、光流估计（SINTEL/KITTI）使用不同数据集，无法在统一框架下评估多任务

**光学退化缺失**：现有数据集未整合散焦模糊、镜头像差、暗角等真实光学退化

**环境多样性不足**：缺少季节、天气、时间等环境变化的全面覆盖

## 方法详解

### 整体框架

数据集构建流程：1000fps 高速拍摄 → 光流计算 → 自适应帧平均生成运动模糊 → 保留清晰的左/中/右帧作为 GT → 分配给三个复原任务

### 关键设计

1. **自适应帧平均机制**：区别于传统固定帧数平均（如 GoPro 固定 7-13 帧），本文根据每个场景的平均和最大光流动态确定平均帧数。高光流场景（约 10 像素/帧）仅平均 3 帧防止过度模糊；亚像素运动场景平均最多 30 帧放大模糊效果。目标是将所有场景的运动模糊标准化到约 30 像素光流的中等水平。关键约束：左右边缘帧保持完全清晰，作为帧插值和光流估计的输入输入——无任何模糊线索，增加了任务难度。

2. **VAR-MIORe 的可变运动幅度**：首个将"运动幅度"显式纳入基准参数的数据集。通过控制帧平均偏移量（1-249ms），从静态到极端运动连续覆盖，最大光流达 1932 像素（远超 SINTEL 的 414 和 KITTI 的 355）。7 个强度桶（1/5/13/29/61/125/249 帧）形成梯度评估，可精确定位算法的"断裂点"。

3. **多样化采集设置**：

    - **相机**：CHRONOS 2.1-HD 工业高速相机，1920×1080@1000fps，单次最长 5516 帧
    - **镜头阵列**：4 支专业镜头——Tamron 15-30mm 变焦（广角到标准）、Canon 24mm（广角）、Sigma 85mm（长焦）、Laowa 100mm（微距），全开光圈最大化进光量
    - **运动类型**：自我运动（平移/旋转/推拉/仰拍/横滚/追踪摇摄）+ 场景运动（多主体/视差/可变形物体）+ 多莉变焦等复杂效果
    - **环境覆盖**：四季、全天候（云/雾/雨/雪）、不同时段（日出到日落的色温变化）
    - **光学退化**：散焦模糊（浅景深产生的散景）、过曝、欠曝、镜头像差和暗角

### 损失函数 / 训练策略

本文是数据集论文，不涉及模型训练。评测指标：
- **去模糊**：PSNR、SSIM（模糊图像 vs 对应清晰中间帧）
- **帧插值**：PSNR、SSIM（预测中间帧 vs GT 中间帧）
- **光流估计**：标准 EPE（端点误差）

## 实验关键数据

### 主实验（MIORe 去模糊）

| 方法 | XF(极端) | F(快) | MF(中快) | M(中) | MS(中慢) | S(慢) | 总体 PSNR |
|------|---------|------|---------|------|---------|------|-----------|
| AdaRevD | 31.79 | 31.92 | 32.22 | 32.04 | 30.09 | 31.30 | **31.70** |
| LoFormer | 31.71 | 31.77 | 31.81 | 32.20 | 30.12 | 31.32 | 31.61 |
| FFTformer | 27.14 | 27.80 | 28.11 | 28.52 | 26.29 | 26.89 | 27.48 |
| UFPNet | 31.48 | 31.98 | **32.66** | **32.53** | **30.62** | **31.64** | 31.78 |
| NAFNet | 26.73 | 28.98 | 31.12 | 30.63 | 29.36 | 27.59 | 28.56 |

MIORe 帧插值结果（PSNR）：

| 方法 | XF | F | MF | M | MS | S | 总体 |
|------|-----|------|------|------|------|------|------|
| VFIMamba | 35.67 | 34.55 | 34.53 | 34.32 | 31.86 | 30.29 | **34.41** |
| SGM-VFI | 35.60 | 34.14 | 34.29 | 34.25 | 31.81 | 30.43 | 34.24 |
| EMA-VFI | 35.60 | 34.30 | 34.43 | 34.26 | 32.09 | 30.68 | 34.35 |
| BiFormer | 33.47 | 32.57 | 32.73 | 32.79 | 31.05 | 29.42 | 32.60 |
| PerVFI | 31.69 | 30.77 | 30.86 | 31.17 | 29.43 | 28.31 | 30.88 |

### 消融实验（VAR-MIORe 去模糊 - 可变运动幅度）

| 方法 | 1帧(无模糊) | 5帧 | 13帧 | 29帧 | 61帧 | 125帧 | 249帧(极端) |
|------|-----------|-----|------|------|------|-------|------------|
| AdaRevD | 39.61 | 34.03 | 31.39 | 28.42 | 25.83 | 23.27 | 21.39 |
| LoFormer | 41.41 | 34.09 | 31.36 | 28.43 | 25.71 | 23.23 | 21.42 |
| FFTformer | 35.33 | 29.17 | 27.34 | 25.72 | 24.20 | 22.41 | 20.91 |
| UFPNet | 37.83 | 33.63 | 31.44 | 28.39 | 25.65 | 22.98 | 21.15 |
| NAFNet | 25.69 | 28.25 | 27.99 | 26.47 | 24.19 | 21.87 | 20.03 |
| baseline(输入) | ∞ | 34.32 | 30.05 | 27.13 | 24.88 | 23.03 | 21.52 |

VAR-MIORe 帧插值（PSNR）：

| 方法 | 1帧 | 5帧 | 13帧 | 29帧 | 61帧 | 125帧 | 249帧 |
|------|-----|-----|------|------|------|-------|-------|
| VFIMamba | 67.79 | 37.18 | 34.24 | 28.68 | 23.56 | 20.58 | 18.91 |
| EMA-VFI | **81.16** | 37.06 | 34.08 | 29.07 | 24.00 | 20.78 | 18.91 |
| SGM-VFI | 56.80 | 37.06 | 33.70 | 28.69 | 23.94 | 20.68 | 18.71 |

### 关键发现

1. **频率方法快慢不对称**：FFTformer 在快速运动场景利用对比线索表现较好，但在慢速场景出现幻觉，PSNR 大幅下降。频率先验与实际模糊特征不匹配时反而有害
2. **帧插值的反直觉现象**：所有 VFI 方法在极端运动（XF）下表现反而好于中等运动（MS/S），推测是因为极端运动场景的背景更简单/可预测
3. **VAR-MIORe 揭示衰减曲线**：从 1 帧到 249 帧，所有方法 PSNR 持续下降约 18-20dB，但衰减速率不同——AdaRevD 和 LoFormer 在所有强度下均衡，NAFNet 在极端运动下性能崩溃
4. **输入 baseline 的对照价值**：在高运动幅度下（61-249 帧），多数方法的 PSNR 仅略高于直接使用模糊输入，说明极端运动去模糊仍是开放问题
5. **数据集覆盖度最优**：MIORe 同时涵盖所有 4 种运动类型、最大 OF 达 1932，远超现有数据集

## 亮点与洞察

- 首个显式引入可变运动幅度作为基准参数的数据集，可精确定位算法的性能断裂点
- 自适应帧平均是简洁而有效的设计：基于光流动态调整，保证跨场景模糊一致性
- 左右清晰帧不含任何模糊信息的设定显著提升了 VFI 和 OF 任务的难度和真实性
- 4 支专业镜头带来的多样光学退化（散焦/像差/暗角）是独特卖点，接近实际拍摄条件
- 333 个精选序列涵盖四季、全天候、多场景，环境多样性是同类数据集之最

## 局限与展望

- 单一高速相机硬件限制（RAM 约束每次仅 5516 帧），长序列场景无法覆盖
- 光流 GT 是通过算法计算的伪标签而非物理测量，存在一定误差
- 目前仅提供单图像去模糊基准，未探索视频去模糊（多帧输入）场景
- 数据集总量（52K 帧）虽可观但未达百万级别，对数据驱动的大模型可能不够
- 未提供语义标注（物体类别、场景分割等），限制了语义引导复原的研究

## 相关工作与启发

- **GoPro/RealBlur**：经典去模糊数据集，帧率和运动范围受限
- **Vimeo90K**：标准 VFI 数据集，但过滤了极端运动序列
- **SINTEL/FlyingChairs**：合成光流数据集，缺乏真实运动模糊与散焦的耦合
- **X4K1000FPS**：同样 1000fps 但分辨率低（768×768），且散焦区域多
- **AdaRevD/LoFormer**：当前最佳去模糊方法，在 MIORe 上表现最优

## 评分

- **新颖性**: ⭐⭐⭐⭐ 可变运动幅度概念新颖，自适应帧平均设计巧妙，但核心贡献仍是数据集
- **实验充分度**: ⭐⭐⭐⭐⭐ 三个任务全面基准，6 个运动强度分组，VAR-MIORe 的 7 个梯度桶详尽对比
- **写作质量**: ⭐⭐⭐ 内容详实但结构偏长，运动类型分类章节可更精炼
- **价值**: ⭐⭐⭐⭐ 填补多任务统一运动复原评估空白，VAR-MIORe 的极端运动数据对推进领域边界有价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] Unbiasing through Textual Descriptions: Mitigating Representation Bias in Video Benchmarks](../../CVPR2025/video_understanding/unbiasing_through_textual_descriptions_mitigating_representation_bias_in_video_b.md)
- [\[ECCV 2024\] Benchmarks and Challenges in Pose Estimation for Egocentric Hand Interactions with Objects](../../ECCV2024/video_understanding/benchmarks_and_challenges_in_pose_estimation_for_egocentric_hand_interactions_wi.md)
- [\[ICCV 2025\] MEMFOF: High-Resolution Training for Memory-Efficient Multi-Frame Optical Flow Estimation](memfof_high-resolution_training_for_memory-efficient_multi-frame_optical_flow_es.md)
- [\[ICCV 2025\] Unsupervised Joint Learning of Optical Flow and Intensity with Event Cameras](unsupervised_joint_learning_of_optical_flow_and_intensity_with_event_cameras.md)
- [\[ICCV 2025\] FlowSeek: Optical Flow Made Easier with Depth Foundation Models and Motion Bases](flowseek_optical_flow_made_easier_with_depth_foundation_models_and_motion_bases.md)

</div>

<!-- RELATED:END -->
