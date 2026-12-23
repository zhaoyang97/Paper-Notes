---
title: >-
  [论文解读] ProPL: Universal Semi-Supervised Ultrasound Image Segmentation via Prompt-Guided Pseudo-Labeling
description: >-
  [AAAI 2026][医学图像][通用分割] 提出 ProPL 框架，通过共享视觉编码器 + 提示引导双解码器 + 不确定性驱动伪标签校准，首次实现通用半监督超声图像分割，在 5 个器官 8 个任务上以极少标注数据（1/16）超越全监督方法 5.18% mDice。 领域现状：超声图像分割是计算机辅助诊断的关键…
tags:
  - "AAAI 2026"
  - "医学图像"
  - "通用分割"
  - "半监督学习"
  - "伪标签"
  - "提示引导"
  - "超声图像"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/medical_imaging/propl_universal_semi-supervised_ultrasound_image_segmentation_via_prompt-guided_/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/medical_imaging/propl_universal_semi-supervised_ultrasound_image_segmentation_via_prompt-guided_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# ProPL: Universal Semi-Supervised Ultrasound Image Segmentation via Prompt-Guided Pseudo-Labeling

**会议**: AAAI 2026  
**arXiv**: [2511.15057](https://arxiv.org/abs/2511.15057)  
**代码**: [https://github.com/WUTCM-Lab/ProPL](https://github.com/WUTCM-Lab/ProPL)  
**领域**: 医学图像 / 超声分割  
**关键词**: 通用分割, 半监督学习, 伪标签, 提示引导, 超声图像  
**网页版**: [https://papernotes.org/AAAI2026/medical_imaging/propl_universal_semi-supervised_ultrasound_image_segmentation_via_prompt-guided_/](https://papernotes.org/AAAI2026/medical_imaging/propl_universal_semi-supervised_ultrasound_image_segmentation_via_prompt-guided_/)  

## 一句话总结

ProPL 用文本提示告诉解码器该分割什么，再让两个解码器用筛选后的高置信伪标签相互学习，在覆盖 5 类解剖对象的 8 项超声分割任务中，仅用 1/16 标注数据就取得 80.35% mDice，比表中最强基线 UniMatch 高 0.97 个百分点。

## 研究背景与动机

散斑噪声、声影和成像伪影都可能遮住超声图像中的组织边界，让逐像素标注既费时又难以统一。如果每项分割任务都单独训练模型，就要为每项任务分别准备标注。DoDNet 和 UniSeg 这类通用框架可以跨任务共享模型，但仍依赖有标注的训练数据；单任务半监督方法虽然能利用无标注图像，却没有解决如何用同一个模型区分多项任务的问题。

把两条路线结合起来，需要分别回答两个问题：同一套视觉特征应该为当前任务分出哪个目标？没有人工掩码时，模型自己的预测有多少能用来训练？**ProPL 用自然语言提示区分分割目标，同时用两个解码器的预测分歧判断哪里不可靠，从而只让较可信的伪标签参与互相监督。**

## 方法详解

### 整体框架

一张超声图像先经共享的 ConvNeXt-Tiny 编码器得到视觉特征，再由标准解码器和提示解码器分别生成预测。提示解码器额外接收由 BERT 编码的任务描述，用「解码时提示注入」把视觉特征与目标语义对齐。训练时，「不确定性驱动伪标签校准」比较两路输出，筛出相对可信的区域，再把一条分支通过筛选的预测用作另一条分支的监督。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["超声图像"] --> E["共享 ConvNeXt-Tiny 编码器"]
    E --> S["标准解码器预测"]
    E --> P["解码时提示注入<br/>提示解码器预测"]
    T["任务文本经 BERT 编码"] --> P
    S --> U["不确定性驱动<br/>伪标签校准"]
    P --> U
    U --> M["高置信伪标签<br/>两分支互相监督"]
```

### 关键设计

**1. 解码时提示注入（PuD）：让解码器根据任务选择目标**

共享编码器不必为每个任务学习一套独立的视觉特征，但提示解码器必须知道这些特征应该用来描出哪个区域。BERT 先编码任务描述，再用一维卷积和线性映射对齐维度。多头交叉注意力以当前解码特征为查询、以提示为键和值，再将结果加回视觉特征：

$\bm{h}_k = \bm{z}_k' + \alpha \cdot \text{MHCA}(Q=\bm{z}_k', K=\bm{\tau}, V=\bm{\tau})$。

可学习系数 $\alpha$ 控制提示影响的大小。这里的任务描述不是一个只用于索引任务的 one-hot 编号；它向解码器提供可与视觉特征匹配的语义信息。

**2. 不确定性驱动伪标签校准（UPLC）：不把分支分歧当成可靠监督**

无标注图像没有人工掩码可供核对；如果直接拿一路预测教另一路，错误也会随之传递。ProPL 利用两个解码器在对应区域的预测分歧作为不确定性信号：一致性较低的区域先排除，通过筛选的高置信区域才提供交叉伪标签监督。这个机制弥补的不是任务信息不足，而是伪标签本身可能不可靠的问题；两路一致也不等于预测必然正确。

## 实验关键数据

### 主实验（1/16 标注数据）

| 方法类型 | 方法 | mDice% | mIoU% |
|---------|------|--------|-------|
| 单任务监督 | U-Net | 75.17 | 64.76 |
| 单任务半监督 | UniMatch | 79.38 | 69.66 |
| 通用监督 | DoDNet | 62.99 | 50.04 |
| 通用监督 | CLIP-UM | 63.70 | 51.27 |
| **通用半监督** | **ProPL** | **80.35** | **70.63** |

### 不同标注比例

| 标注比例 | ProPL mDice | vs 次优提升 |
|---------|-------------|-----------|
| 1/16 | 80.35% | +0.97% |
| 1/8 | 82.56% | +2.2% |
| 1/4 | 83.70% | +1.32% |

### 消融实验（1/16）

| 配置 | mDice | mIoU |
|------|-------|------|
| w/o 提示 (PuD) | 60.76 | 52.57 |
| w/o UPLC | 77.85 | 67.23 |
| Full ProPL | **80.35** | **70.63** |

### 关键发现
- 移除任务提示导致 mDice 下降 **19.59%**（80.35→60.76），说明提示对通用模型至关重要
- UPLC 贡献 2.5% mDice 提升，不确定性校准有效过滤噪声伪标签
- ProPL 仅 712MB 显存，在性能-效率 Pareto 前沿优于所有对比方法
- 通用监督方法（DoDNet、CLIP-UM）在超声数据上表现不佳（~63% mDice），说明通用模型需半监督辅助

## 亮点与洞察
- **首次定义"通用半监督超声分割"任务**：将多器官多任务的通用性和少标注的实际需求结合
- **文本提示 vs one-hot/可学习提示**：文本提示虽增加 18s/epoch 但语义更丰富，移除后模型崩溃
- **双解码器互学习**：一个解码器的高置信预测作为另一个的伪标签，通过分歧估计不确定性

## 局限与展望
- 数据集仅包含 2D 超声图像，未扩展到 3D 体积超声
- 提示模板需要人工设计，自动化提示生成可能进一步提升
- UPLC 的阈值依赖调参，自适应阈值策略值得探索
- 跨模态泛化未验证（如 CT/MRI 能否共用同一框架）

## 相关工作与启发
- **vs UniMatch (半监督)**：UniMatch 是单任务半监督 SOTA，ProPL 在通用设置下超越其 0.97%
- **vs DoDNet/UniSeg (通用监督)**：这些方法在超声数据上效果不佳，ProPL 通过半监督弥补标注不足
- **vs SAM-based**：SAM 方法需额外交互提示（点、涂鸦），ProPL 仅需任务文本描述

## 评分
- 新颖性: ⭐⭐⭐⭐ 首次定义通用半监督超声分割，框架设计合理
- 实验充分度: ⭐⭐⭐⭐⭐ 8 个任务、多标注比例、详细消融、效率分析
- 写作质量: ⭐⭐⭐⭐ 问题定义清晰，贡献明确
- 价值: ⭐⭐⭐⭐ 数据集+框架对临床超声分割有实际推动

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] Bidirectional Channel-selective Semantic Interaction for Semi-Supervised Medical Segmentation](bidirectional_channel-selective_semantic_interaction_for_semi-supervised_medical.md)
- [\[CVPR 2025\] A Semi-Supervised Framework for Breast Ultrasound Segmentation with Training-Free Pseudo-Label Generation and Label Refinement](../../CVPR2025/medical_imaging/a_semi-supervised_framework_for_breast_ultrasound_segmentation_with_training-fre.md)
- [\[CVPR 2026\] Semi-supervised Echocardiography Video Segmentation via Anchor Semantic Awareness and Continuous Pseudo-label Reforging](../../CVPR2026/medical_imaging/semi-supervised_echocardiography_video_segmentation_via_anchor_semantic_awarenes.md)
- [\[AAAI 2026\] DeNAS-ViT: Data Efficient NAS-Optimized Vision Transformer for Ultrasound Image Segmentation](denas-vit_data_efficient_nas-optimized_vision_transformer_for_ultrasound_image_s.md)
- [\[AAAI 2026\] DualFete: Revisiting Teacher-Student Interactions from a Feedback Perspective for Semi-supervised Medical Image Segmentation](dualfete_revisiting_teacher-student_interactions_from_a_feedback_perspective_for.md)

</div>

<!-- RELATED:END -->
