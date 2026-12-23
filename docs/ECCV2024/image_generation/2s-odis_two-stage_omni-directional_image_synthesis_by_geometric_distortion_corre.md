---
title: >-
  [论文解读] 2S-ODIS: Two-Stage Omni-Directional Image Synthesis by Geometric Distortion Correction
description: >-
  [ECCV 2024][图像生成][全景图像生成] 2S-ODIS通过两阶段结构利用预训练VQGAN（无需微调）合成全景图像：第一阶段生成低分辨率粗略ERP图，第二阶段通过生成26个NFoV局部图像并融合来校正几何畸变，训练时间从14天缩短到4天且图像质量更优。 全景图像(360°图像)在VR和社交媒体中广泛使用…
tags:
  - "ECCV 2024"
  - "图像生成"
  - "全景图像生成"
  - "GAN"
  - "MaskGIT"
  - "等矩投影"
  - "几何畸变校正"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/image_generation/2s-odis_two-stage_omni-directional_image_synthesis_by_geometric_distortion_corre/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/image_generation/2s-odis_two-stage_omni-directional_image_synthesis_by_geometric_distortion_corre/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# 2S-ODIS: Two-Stage Omni-Directional Image Synthesis by Geometric Distortion Correction

**会议**: ECCV 2024  
**arXiv**: [2409.09969](https://arxiv.org/abs/2409.09969)  
**代码**: 无公开代码仓库（论文附录提供了核心网络架构源码）  
**领域**: 图像生成  
**关键词**: 全景图像生成, VQGAN, MaskGIT, 等矩投影, 几何畸变校正  
**网页版**: [https://papernotes.org/ECCV2024/image_generation/2s-odis_two-stage_omni-directional_image_synthesis_by_geometric_distortion_corre/](https://papernotes.org/ECCV2024/image_generation/2s-odis_two-stage_omni-directional_image_synthesis_by_geometric_distortion_corre/)  

## 一句话总结
2S-ODIS通过两阶段结构利用预训练VQGAN（无需微调）合成全景图像：第一阶段生成低分辨率粗略ERP图，第二阶段通过生成26个NFoV局部图像并融合来校正几何畸变，训练时间从14天缩短到4天且图像质量更优。

## 背景与动机
全景图像(360°图像)在VR和社交媒体中广泛使用，但专用相机成本高导致数据稀缺。现有生成方法面临两大问题：(1) 基于GAN的方法训练不稳定；(2) 基于VQGAN的方法(如OmniDreamer)需要在全景数据上重新训练VQGAN来学习ERP投影中的几何畸变，光VQGAN训练就需要1周。核心矛盾在于：预训练VQGAN在NFoV图像上表现优秀，但无法处理ERP中极点区域的严重畸变（直线变曲等）。

## 核心问题
如何利用在大规模NFoV图像(ImageNet)上预训练的VQGAN来生成高质量全景图像，避免在全景数据上重新训练VQGAN？

## 方法详解

### 整体框架
两阶段pipeline，两阶段可并行训练：
- **Stage 1 (低分辨率模型)**: 输入条件图像(NFoV嵌入ERP)，用MaskGIT采样生成256×512的粗略ERP全景图
- **Stage 2 (高分辨率模型)**: 以Stage 1输出为条件，沿菱方八面体的26个方向生成26张256×256的NFoV图像，加权融合为1024×2048的最终ERP全景图

### 关键设计
1. **无需微调VQGAN的关键洞察**: 预训练VQGAN在ERP格式下无法正确重建极点区域（纹理失真、边缘不连续），但在提取的NFoV视角下可以完美重建。因此第二阶段在NFoV空间操作，完全避开了ERP畸变问题。

2. **MaxViT替代Transformer**: 两阶段均使用8层MaxViT而非原始Transformer。低分辨率模型使用circular padding保证ERP水平方向的连续性；高分辨率模型的block attention在每个NFoV图像内部计算，grid attention在不同NFoV图像的对应位置之间计算。

3. **26方向NFoV图像融合**: 26个方向对应菱方八面体的面法向量，FOV=60°，有重叠区域。重叠区域通过距离加权融合：越靠近NFoV图像中心权重越高，保证平滑过渡。

4. **MaskGIT并行采样**: 不使用自回归逐个预测VQGAN code，而是在T=16步内并行预测所有位置，每步保留置信度最高的预测，剩余重新mask重采样。推理速度从39.33秒降至1.54秒。

### 损失函数 / 训练策略
- 两阶段均使用交叉熵损失训练模型预测被mask位置的VQGAN codes
- 训练时使用随机mask的全景图像作为条件图像（模拟推理时的输入），增加多样性
- 两阶段可并行训练（各2天），总训练时间4天
- 优化器AdamW，lr=0.001，ExponentialLR调度（0.95/5000迭代）

## 实验关键数据

| 方法 | IS ↑ | FID ↓ | LPIPS ↑ |
|------|------|-------|---------|
| **2S-ODIS (4天)** | **5.969** | **18.263** | **0.662** |
| 2S-ODIS (2天) | 5.857 | 18.656 | 0.668 |
| OmniDreamer (14天) | 4.458 | 23.101 | 0.655 |
| CNN-based cGAN | 4.684 | 40.049 | 0.633 |
| MLPMixer-based cGAN | 4.402 | 47.690 | 0.634 |
| LAMA | 5.784 | 69.485 | 0.478 |

数据集：SUN360（47,938训练 + 5,000测试，户外图像）
推理速度：1.54秒 vs OmniDreamer 39.33秒

### 消融实验要点
- 两阶段结构不可或缺：仅Stage 1→FID 28.3; 仅Stage 2→FID 52.5; 两阶段→FID 18.3
- Stage 2使用低分辨率图像而非VQGAN codes作为条件效果更好（FID 18.3 vs 21.8）
- MaxViT在两阶段都优于其他架构（Transformer、MultiAxisTransformer、NeighborAttention）
- 即使2天训练也已超越OmniDreamer（14天），说明训练效率显著

## 亮点 / 我学到了什么
- **"不微调预训练模型"的思路**非常实用：不改变预训练模型，而是将问题转换到预训练模型擅长的域（NFoV）来解决
- **把全景图像分解为多个NFoV视角**是处理ERP畸变的通用策略，可迁移到全景图像的语义分割、目标检测等任务
- **MaskGIT并行采样**比自回归快25倍，在保持质量的前提下大幅提升推理效率
- 两阶段(coarse-to-fine)框架是图像生成的经典范式，本文灵活地将每个阶段适配到不同的图像空间

## 局限与展望
- 26个NFoV图像之间可能存在不连续性（虽有全局coarse图引导，但缺乏显式一致性约束）
- VQGAN encoder转码全景数据集需1-2天（可通过模型蒸馏加速）
- 固定为26方向+60° FOV，未探索最优配置
- 只支持条件图像输入，未扩展到文本条件生成
- 与最新的扩散模型方法缺乏对比

## 与相关工作的对比
- **OmniDreamer**: 需要1周训练VQGAN+自回归推理39秒；2S-ODIS不训练VQGAN+并行推理1.5秒
- **AOGNet**: 基于Stable Diffusion的自回归outpainting，推理很慢；2S-ODIS通过并行NFoV生成+融合更高效
- **LAMA**: 通用inpainting方法，FID 69.5远差于专用方法

## 与我的研究方向的关联
- "将困难的域(ERP)转换到预训练模型擅长的域(NFoV)"的策略具有通用性
- 26方向分解+融合的思路可以启发多视角一致性生成的研究

## 评分
- 新颖性: ⭐⭐⭐⭐ 两阶段coarse-to-fine和NFoV分解思路不全新，但组合方式和"不微调VQGAN"的洞察有价值
- 实验充分度: ⭐⭐⭐⭐ 消融充分但数据集单一(仅SUN360)，缺乏与扩散模型的对比
- 写作质量: ⭐⭐⭐⭐⭐ 方法动机清晰，图示说服力好
- 对我的价值: ⭐⭐⭐ 全景图像生成非我主攻方向，但域转换策略可借鉴

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] Diffusion-based Image-to-Image Translation by Noise Correction via Prompt Interpolation](diffusion-based_image-to-image_translation_by_noise_correction_via_prompt_interp.md)
- [\[ECCV 2024\] Rejection Sampling IMLE: Designing Priors for Better Few-Shot Image Synthesis](rejection_sampling_imle_designing_priors_for_better_few-shot_image_synthesis.md)
- [\[ECCV 2024\] FineMatch: Aspect-based Fine-grained Image and Text Mismatch Detection and Correction](finematch_aspect-based_fine-grained_image_and_text_mismatch_detection_and_correc.md)
- [\[ICML 2026\] Stage-wise Distortion-Perception Traversal in Zero-shot Inverse Problems with Diffusion Models](../../ICML2026/image_generation/stage-wise_distortion-perception_traversal_in_zero-shot_inverse_problems_with_di.md)
- [\[ECCV 2024\] Editable Image Elements for Controllable Synthesis](editable_image_elements_for_controllable_synthesis.md)

</div>

<!-- RELATED:END -->
