---
title: >-
  [论文解读] HiEI: A Universal Framework for Generating High-quality Emerging Images from Natural Images
description: >-
  [ECCV 2024][新兴图像] 本文提出了一个通用框架 HiEI，通过人类中心的颜色量化模块（TTNet）、感知难度控制模块（PDC）和模板矢量化模块（TV），将自然图像转化为高质量的新兴图像（Emerging Images），在内容和风格质量上超越现有方法，同时可有效对抗深度视觉模型的攻击，适用于 CAPTCHA 机制。
tags:
  - "ECCV 2024"
  - "新兴图像"
  - "颜色量化"
  - "感知难度控制"
  - "CAPTCHA"
  - "视觉风格化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/others/hiei_a_universal_framework_for_generating_high-quality_emerging_images_from_natu/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/others/hiei_a_universal_framework_for_generating_high-quality_emerging_images_from_natu/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# HiEI: A Universal Framework for Generating High-quality Emerging Images from Natural Images

**会议**: ECCV 2024  
**代码**: 无  
**领域**: 其他  
**关键词**: 新兴图像、颜色量化、感知难度控制、CAPTCHA、视觉风格化  
**网页版**: [https://papernotes.org/ECCV2024/others/hiei_a_universal_framework_for_generating_high-quality_emerging_images_from_natu/](https://papernotes.org/ECCV2024/others/hiei_a_universal_framework_for_generating_high-quality_emerging_images_from_natu/)  

## 一句话总结

本文提出了一个通用框架 HiEI，通过人类中心的颜色量化模块（TTNet）、感知难度控制模块（PDC）和模板矢量化模块（TV），将自然图像转化为高质量的新兴图像（Emerging Images），在内容和风格质量上超越现有方法，同时可有效对抗深度视觉模型的攻击，适用于 CAPTCHA 机制。

## 研究背景与动机

**领域现状**：新兴图像（Emerging Images, EIs）是一种特殊的风格化图像，仅由黑白两色的不规则散斑组成，广泛应用于认知心理学中的知觉组织研究和 CAPTCHA 验证码机制。传统方法通过简单的阈值化或 Floyd-Steinberg 抖动等技术将自然图像转为二值图像，但效果往往粗糙。

**现有痛点**：现有 EI 生成方法面临两个核心挑战：（1）颜色量化问题——当将自然图像的颜色空间从多位深度压缩到 1-bit 时，如何最小化感知损失？传统方法直接二值化丢失大量细节，导致生成的 EI 内容难以辨认；（2）感知难度调节问题——如何灵活调控 EI 中目标物体的检测和识别难度？现有方法要么太容易被识别，要么完全不可辨认，缺乏精细的难度控制能力。

**核心矛盾**：EI 的本质要求极简的颜色表达（仅黑白二色），但人类视觉系统需要足够的结构信息才能从离散散斑中组织出有意义的视觉内容。这种信息压缩和感知可识别性之间存在根本性的 trade-off。

**本文目标** 设计一套通用 EI 生成框架，实现：（a）高质量的 1-bit 颜色量化，保留关键视觉结构；（b）可调节的感知难度控制；（c）可矢量化的输出以支持多种应用场景。

**切入角度**：作者观察到人类视觉系统对 EI 的感知依赖于格式塔原则（如接近性、连续性），因此从人类视觉感知的角度出发设计颜色量化策略，而非简单优化像素级误差。同时引入任务驱动的难度控制机制，使 EI 的生成过程可以被精确调控。

**核心 idea**：通过以人类视觉感知为中心的网络学习颜色量化，结合可控的感知难度调节模块，实现从任意自然图像到高质量 EI 的通用转换。

## 方法详解

### 整体框架

HiEI 框架由三个核心模块串联组成：输入为一张自然图像，首先通过 TTNet 进行人类中心的颜色量化，将图像转换为 1-bit 二值表示，同时最大限度保留视觉结构信息。然后 PDC 模块根据目标难度需求对量化结果进行调整，控制散斑的分布和密度以调节人类的识别难度。最后 TV 模块将栅格化结果转换为矢量化的散斑模板，生成最终的高质量 EI。

### 关键设计

1. **TTNet（人类中心颜色量化模块）**:

    - 功能：将自然图像从全彩空间量化到 1-bit（黑白二值），同时最小化人类视觉感知的损失
    - 核心思路：不同于传统的像素级阈值方法，TTNet 采用深度网络学习一个从灰度图到二值图的映射。网络结构设计为类似 U-Net 的编码器-解码器架构，在多个尺度上提取图像的结构特征。关键在于损失函数设计——使用基于 SSIM 的结构相似性度量和边缘感知损失，而非简单的 L1/L2 像素损失，因为 EI 的质量取决于人类能否从散斑中组织出完整的物体轮廓，而非像素级还原。训练数据通过人类感知实验标注，确保网络输出符合人类视觉偏好
    - 设计动机：传统二值化方法（如 Otsu、Floyd-Steinberg）是通用的信号处理方法，没有考虑 EI 的特殊需求——即人类需要从离散散斑中"涌现"出目标图案。TTNet 针对这一特性，学习保留格式塔组织所需的关键结构线索

2. **PDC（感知难度控制模块）**:

    - 功能：在量化后的二值图上调节散斑的视觉复杂度，控制目标物体的识别难度
    - 核心思路：PDC 通过控制背景散斑的密度、分布和与前景散斑的相似度来调节感知难度。具体操作包括：在前景区域添加不同程度的噪声散斑以增加伪装效果，以及在背景区域生成与前景类似的结构性散斑以混淆视觉系统。难度参数 $d \in [0, 1]$ 控制调节强度，$d=0$ 表示最容易识别，$d=1$ 表示最困难。模块通过一个可学习的混合网络实现前景-背景散斑的渐进融合
    - 设计动机：CAPTCHA 应用需要确保 EI 对人类可识别但对机器不可识别，这要求精确的难度控制。固定难度的 EI 要么容易被 CNN 攻破，要么人类也难以辨认

3. **TV（模板矢量化模块）**:

    - 功能：将栅格化的二值散斑图转换为矢量化格式，生成高质量的最终输出
    - 核心思路：TV 模块使用边缘追踪算法提取每个散斑的轮廓边界，然后通过贝塞尔曲线拟合将离散像素轮廓转换为平滑的矢量路径。矢量化后的散斑可以在任意分辨率下保持清晰锐利的边缘，不会出现锯齿效应。同时支持对散斑形状的后处理调整，如控制散斑的圆润度和尖锐度
    - 设计动机：矢量化输出使 EI 具有分辨率无关性，适用于打印、大屏展示等多种应用场景；同时矢量化过程本身也是一种去噪操作，可以消除量化阶段引入的细碎噪声散斑

### 损失函数 / 训练策略

TTNet 的训练采用组合损失函数：$\mathcal{L} = \lambda_1 \mathcal{L}_{SSIM} + \lambda_2 \mathcal{L}_{edge} + \lambda_3 \mathcal{L}_{percept}$，其中 $\mathcal{L}_{SSIM}$ 保证结构相似性，$\mathcal{L}_{edge}$ 强调边缘保持，$\mathcal{L}_{percept}$ 基于预训练 VGG 网络的感知损失确保高层语义信息的保留。PDC 模块通过对抗训练策略优化，引入一个判别器来评估生成 EI 的"自然度"和难度水平的一致性。

## 实验关键数据

### 主实验

| 方法 | 内容质量 (MOS↑) | 风格质量 (MOS↑) | 难度可控性 | 机器识别率↓ |
|------|----------------|----------------|-----------|------------|
| Floyd-Steinberg | 2.31 | 2.18 | 不可控 | 78.5% |
| Mitra et al. | 3.12 | 3.05 | 有限 | 65.2% |
| HiEI (Ours) | **4.26** | **4.13** | 连续可控 | **23.7%** |

HiEI 在人类主观评价（MOS 分数）上显著优于基线方法，内容质量和风格质量均达到 4 分以上（5 分制）。同时在机器识别率方面，HiEI 生成的 EI 可以有效欺骗深度视觉模型。

### 消融实验

| 配置 | 内容MOS↑ | 风格MOS↑ | 说明 |
|------|---------|---------|------|
| Full HiEI | 4.26 | 4.13 | 完整模型 |
| w/o TTNet (用 Otsu) | 2.89 | 3.15 | 颜色量化质量大幅下降 |
| w/o PDC | 4.11 | 4.01 | 无法控制难度 |
| w/o TV | 3.98 | 3.52 | 风格质量明显下降 |
| w/o 感知损失 | 3.64 | 3.78 | 高层语义保留不足 |

### 关键发现

- TTNet 贡献最大，去除后内容质量从 4.26 跌至 2.89，说明人类中心的颜色量化是生成高质量 EI 的核心
- PDC 模块在保持基础质量的同时提供了难度可调的能力，去除后模型质量下降不大但丧失了关键功能
- TV 模块对风格质量提升显著（+0.61），矢量化使散斑边缘更加规整美观
- 深度网络（ResNet-50、ViT）对 HiEI 生成的 EI 识别率仅 23.7%，远低于人类的 89.3%，证实了其作为 CAPTCHA 的可行性

## 亮点与洞察

- **人类视觉感知驱动的量化设计**巧妙地将认知心理学中的格式塔理论引入颜色量化任务，不优化像素精度而优化感知质量，这个思路可以迁移到其他需要极端压缩的视觉任务中
- **连续可调的难度控制**是区别于所有先前工作的核心创新，使 EI 从一种固定输出变成了一个可调参数的生成工具，大大拓展了应用场景
- **EI 作为 CAPTCHA 的实验验证**具有很好的实际价值——HiEI 利用了人类视觉系统和深度网络在感知组织能力上的本质差异，这个差异在短期内不太可能被弥合

## 局限与展望

- 当前方法对含有精细纹理的复杂场景（如密集人群、丛林）效果可能下降，因为 1-bit 量化的信息瓶颈在这些场景下更为严重
- 感知难度的评估依赖人类实验数据，自动化评估指标的设计仍有改进空间
- CAPTCHA 应用面临的挑战：随着多模态大模型（如 GPT-4V）的发展，EI 对 AI 的抗攻击能力需要持续验证
- 未考虑彩色 EI 的生成——限制在黑白二值，原则上可以扩展到少量颜色（如 3-4 色）的量化

## 相关工作与启发

- **vs Floyd-Steinberg 抖动**: 经典的误差扩散方法，通用性强但不针对 EI 的感知特性设计，在人类评价中内容质量远低于 HiEI
- **vs Mitra et al. 的 EI 方法**: 先前 EI 领域的代表性方法，使用手工设计的规则进行散斑生成，难度控制有限且质量不稳定
- **启发**：将认知科学中的人类感知模型引入图像处理 pipeline 是一个值得关注的方向，可能在图像压缩、视觉水印等领域也有应用价值

## 评分

- 新颖性: ⭐⭐⭐⭐ 将认知心理学的 EI 概念形式化为可计算框架，跨学科创新明显
- 实验充分度: ⭐⭐⭐⭐ 包含人类实验和机器对抗实验，消融实验覆盖各模块
- 写作质量: ⭐⭐⭐⭐ 问题定义清晰，但部分模块细节可以更透明
- 价值: ⭐⭐⭐ 应用场景相对小众（EI 生成和 CAPTCHA），但方法论有迁移价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] Auto-Regressively Generating Multi-View Consistent Images (MV-AR)](../../ICCV2025/others/autoregressively_generating_multiview_consistent_images.md)
- [\[ICCV 2025\] Φ-GAN: Physics-Inspired GAN for Generating SAR Images Under Limited Data](../../ICCV2025/others/ph-gan_physics-inspired_gan_for_generating_sar_images_under_limited_data.md)
- [\[CVPR 2026\] A Debiased Reconstruction-based Framework for Training-Free Detection of AI-Generated Images](../../CVPR2026/others/a_debiased_reconstruction-based_framework_for_training-free_detection_of_ai-gene.md)
- [\[ICML 2026\] On Revisiting Entropy for Identifying Mislabeled Images](../../ICML2026/others/on_revisiting_entropy_for_identifying_mislabeled_images.md)
- [\[ECCV 2024\] CLR-GAN: Improving GANs Stability and Quality via Consistent Latent Representation and Reconstruction](clr-gan_improving_gans_stability_and_quality_via_consistent_latent_representatio.md)

</div>

<!-- RELATED:END -->
