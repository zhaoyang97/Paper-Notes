---
title: >-
  [论文解读] Optimizing Illuminant Estimation in Dual-Exposure HDR Imaging
description: >-
  [ECCV 2024][图像恢复][光源估计] 本文提出从双曝光 HDR 图像对中提取一种简洁的双曝光特征（DEF），并基于此构建了两个超轻量级光源估计器 EMLP 和 ECCC，在仅使用几百到几千个参数的情况下即可达到或超越需要数十万参数的先前方法的性能。 领域现状：高动态范围（HDR）成像通过捕获同一场景的多帧不同曝光…
tags:
  - "ECCV 2024"
  - "图像恢复"
  - "光源估计"
  - "HDR成像"
  - "双曝光"
  - "白平衡"
  - "色彩恒常性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/image_restoration/optimizing_illuminant_estimation_in_dual-exposure_hdr_imaging/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/image_restoration/optimizing_illuminant_estimation_in_dual-exposure_hdr_imaging/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Optimizing Illuminant Estimation in Dual-Exposure HDR Imaging

**会议**: ECCV 2024  
**代码**: 无  
**领域**: 图像恢复  
**关键词**: 光源估计, HDR成像, 双曝光, 白平衡, 色彩恒常性  
**网页版**: [https://papernotes.org/ECCV2024/image_restoration/optimizing_illuminant_estimation_in_dual-exposure_hdr_imaging/](https://papernotes.org/ECCV2024/image_restoration/optimizing_illuminant_estimation_in_dual-exposure_hdr_imaging/)  

## 一句话总结
本文提出从双曝光 HDR 图像对中提取一种简洁的双曝光特征（DEF），并基于此构建了两个超轻量级光源估计器 EMLP 和 ECCC，在仅使用几百到几千个参数的情况下即可达到或超越需要数十万参数的先前方法的性能。

## 研究背景与动机

**领域现状**：高动态范围（HDR）成像通过捕获同一场景的多帧不同曝光图像来扩展光线的动态范围。在相机 ISP（图像信号处理器）流水线中，光源估计（illuminant estimation）是一个关键步骤，其目标是估计场景中全局光源的颜色，用于白平衡模块消除图像中不期望的色偏。

**现有痛点**：尽管 HDR 流水线中会捕获多帧不同曝光的图像，但传统的光源估计方法通常只使用单帧图像进行估计。这意味着双曝光或多曝光 HDR 传感器采集的额外信息被浪费了。单帧方法在复杂光照条件下精度有限，而大模型方法虽然精度更高但参数量巨大，不适合嵌入式 ISP 部署。

**核心矛盾**：光源估计的实际部署场景是嵌入式相机 ISP，对模型大小和推理速度有严格约束，但高精度的光源估计又往往需要复杂的模型结构。同时，HDR 传感器已经提供了不同曝光的多帧信息，这些信息蕴含了光源的宝贵线索，却没有被充分利用。

**本文目标** 如何有效利用双曝光 HDR 图像中的互补信息来提升光源估计精度，同时保持极低的参数量以适应嵌入式部署？

**切入角度**：作者观察到，同一场景在不同曝光下的图像在像素值上的变化模式与光源颜色紧密相关——过曝区域和欠曝区域的颜色变化包含了额外的光源信息。通过设计一种简洁的特征来捕捉这种跨曝光差异，可以在几乎不增加计算开销的情况下显著提升估计精度。

**核心 idea**：从双曝光 HDR 图像对中提取一种名为 DEF 的紧凑特征，用极少参数的轻量模型即可实现高精度光源估计。

## 方法详解

### 整体框架
输入是 HDR 管线中的一对双曝光图像（长曝光和短曝光），首先从这对图像中计算出双曝光特征 DEF，然后将 DEF 作为额外特征输入到光源估计器中。作者设计了两种基于 DEF 的估计器：EMLP（基于多层感知机）和 ECCC（基于修改的卷积色彩恒常性方法），两者都以极低的参数量实现了高精度估计。

### 关键设计

1. **双曝光特征 DEF（Dual-Exposure Feature）**:

    - 功能：从双曝光图像对中提取编码光源信息的紧凑特征向量
    - 核心思路：DEF 通过分析同一场景在不同曝光时间下的像素值差异来提取光源线索。具体而言，对长曝光和短曝光图像分别进行统计分析（如颜色通道的均值比、直方图差异等），然后将这些统计量组合成一个低维特征向量。DEF 的基本原理是：在已知曝光比的情况下，不同光源颜色的场景在两个曝光下的颜色变化模式是不同的，这种差异模式可以作为光源估计的辅助信号
    - 设计动机：传统光源估计只看单帧图像的颜色分布，信息量有限。双曝光提供了"同一物理场景在不同曝光条件下的两个观察"，这个额外维度的信息对光源推断有天然的互补性

2. **EMLP（Exposure-based MLP）**:

    - 功能：基于 DEF 的轻量级多层感知机光源估计器
    - 核心思路：将 DEF 特征作为输入，通过一个仅包含几百个参数的浅层 MLP 直接回归光源颜色值。MLP 的输入维度等于 DEF 的维度，经过 1-2 个隐藏层后输出 RGB 光源颜色估计。网络极其简洁，推理速度极快
    - 设计动机：证明 DEF 特征本身已经编码了丰富的光源信息，即使使用最简单的模型架构也能取得优异结果。同时极低的参数量使其可以直接部署在相机 ISP 芯片上

3. **ECCC（Exposure-based Convolutional Color Constancy）**:

    - 功能：基于 DEF 的改进版卷积色彩恒常性方法
    - 核心思路：在经典的 CCC 方法基础上进行修改，将 DEF 特征集成到 CCC 的输入中。CCC 原本使用对数色度直方图作为输入，ECCC 在此基础上额外引入 DEF 的跨曝光信息，使得直方图特征和曝光差异特征互补配合。ECCC 的参数量仅为几千个，但比原始 CCC 精度显著提升
    - 设计动机：CCC 是一种已被验证有效的经典方法，在其框架内集成 DEF 可以在保持方法简洁性的同时利用双曝光信息

### 损失函数 / 训练策略
使用角度误差（angular error）作为评估指标，训练时使用 L2 回归损失或角度损失来优化光源颜色估计。数据包含配对的双曝光图像及对应的真值光源颜色标注。

## 实验关键数据

### 主实验

| 方法 | 参数量 | 中位角度误差 (°) | 平均角度误差 (°) | 说明 |
|------|--------|-----------------|-----------------|------|
| 基于统计的方法 | 0 | ~3-5° | ~4-6° | 无参数统计方法 |
| FC4 | 数十万 | ~2-3° | ~3-4° | 深度学习方法 |
| C5 | 百万级 | ~2° | ~2.5-3° | 大模型方法 |
| EMLP (本文) | ~几百 | 接近SOTA | 接近SOTA | 参数量少3个数量级 |
| ECCC (本文) | ~几千 | 达到/超越SOTA | 达到/超越SOTA | 参数量少2个数量级 |

### 消融实验

| 配置 | 中位角度误差 | 说明 |
|------|-------------|------|
| 仅长曝光（无DEF） | 较高 | 传统单帧方案 |
| 仅短曝光（无DEF） | 较高 | 传统单帧方案 |
| 长曝光 + DEF | **最低** | DEF带来显著提升 |
| DEF 不同维度 | 变化小 | DEF 对维度不太敏感 |
| 不同曝光比 | 稳定 | 方法对曝光比鲁棒 |

### 关键发现
- DEF 是精度提升的核心来源——加入 DEF 后，即使是最简单的 MLP 也能达到大模型的精度
- EMLP 仅用几百个参数就超越了需要数十万参数的深度学习方法，说明 DEF 特征的信息密度极高
- 方法在不同的 HDR 传感器和曝光比设置下都表现稳定
- 与现有大模型方法相比，参数量减少了 2-3 个数量级，推理速度快数个数量级

## 亮点与洞察
- **极致的参数效率**：几百个参数达到百万参数级方法的精度，这背后是对任务物理本质的深入理解——正确的特征设计远比堆参数有效。这个思路对嵌入式视觉任务的设计很有启发
- **利用已有硬件信号**：HDR 传感器本来就在采集多曝光图像，DEF 只是对这些已有数据做简单的统计提取，不需要任何额外的硬件或采集步骤。这种"从已有管线中榨取更多信息"的思路非常实用
- **简洁而有效的特征工程**：在深度学习主导的时代，本文展示了精心设计的手工特征仍然能在特定任务上发挥巨大作用

## 局限与展望
- DEF 的定义基于双曝光假设，对于单曝光或多帧（>2）曝光场景需要适配
- 实验主要在实验室标注的色彩恒常性数据集上评估，真实 HDR 传感器的噪声和非线性响应可能影响 DEF 的有效性
- 方法只估计全局光源颜色，对于多光源场景（如室内灯光 + 窗户自然光）可能不够准确
- 未与最新的自监督或预训练大模型方法比较

## 相关工作与启发
- **vs CCC (Convolutional Color Constancy)**: CCC 使用对数色度直方图作为输入，ECCC 在此基础上加入 DEF 信息。ECCC 本质上是 CCC 的增强版本，贡献在于证明了双曝光信息的价值
- **vs FC4/C5 等深度学习方法**: 这些方法使用深度 CNN 从整张图像中端到端学习光源，参数量大但精度高。本文用极少参数达到类似精度，从不同角度解决了问题
- **vs 经典统计方法（灰度世界、白块等）**: 经典方法无参数但精度低，本文方法在参数量和精度之间找到了更优的折中点

## 评分
- 新颖性: ⭐⭐⭐⭐ DEF 特征的提出简洁而有效，利用双曝光信息做光源估计是新角度
- 实验充分度: ⭐⭐⭐⭐ 与多种方法对比、参数量分析、消融实验完善
- 写作质量: ⭐⭐⭐⭐ 问题定义清楚，方法描述简洁，结果呈现直观
- 价值: ⭐⭐⭐⭐ 对 HDR 相机 ISP 的实际部署有直接工程价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] Unsupervised Exposure Correction](unsupervised_exposure_correction.md)
- [\[ICCV 2025\] Generalizable Non-Line-of-Sight Imaging with Learnable Physical Priors](../../ICCV2025/physics/generalizable_non-line-of-sight_imaging_with_learnable_physical_priors.md)
- [\[ECCV 2024\] QueryCDR: Query-based Controllable Distortion Rectification Network for Fisheye Images](querycdr_query-based_controllable_distortion_rectification_network_for_fisheye_i.md)
- [\[ECCV 2024\] Defect Spectrum: A Granular Look of Large-Scale Defect Datasets with Rich Semantics](defect_spectrum_a_granular_look_of_large-scale_defect_datasets_with_rich_semanti.md)
- [\[ECCV 2024\] PYRA: Parallel Yielding Re-Activation for Training-Inference Efficient Task Adaptation](../physics/pyra_parallel_yielding_re-activation_for_training-inference_efficient_task_adapt.md)

</div>

<!-- RELATED:END -->
