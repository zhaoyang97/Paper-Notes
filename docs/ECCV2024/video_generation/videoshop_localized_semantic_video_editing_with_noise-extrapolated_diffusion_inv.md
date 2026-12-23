---
title: >-
  [论文解读] Videoshop: Localized Semantic Video Editing with Noise-Extrapolated Diffusion Inversion
description: >-
  [ECCV 2024][视频生成] 提出Videoshop——一种免训练的局部语义视频编辑方法，用户可通过任意图像编辑工具修改视频首帧，系统基于噪声外推扩散反演和隐变量归一化技术，自动将编辑传播到所有帧，同时保持语义、空间和时序一致性，在10个指标上超越6个基线方法。 - 传统视频编辑需要逐帧手工处理…
tags:
  - "ECCV 2024"
  - "视频生成"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/video_generation/videoshop_localized_semantic_video_editing_with_noise-extrapolated_diffusion_inv/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/video_generation/videoshop_localized_semantic_video_editing_with_noise-extrapolated_diffusion_inv/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Videoshop: Localized Semantic Video Editing with Noise-Extrapolated Diffusion Inversion

**会议**: ECCV 2024  
**arXiv**: [2403.14617](https://arxiv.org/abs/2403.14617)  
**领域**: 视频生成  
**网页版**: [https://papernotes.org/ECCV2024/video_generation/videoshop_localized_semantic_video_editing_with_noise-extrapolated_diffusion_inv/](https://papernotes.org/ECCV2024/video_generation/videoshop_localized_semantic_video_editing_with_noise-extrapolated_diffusion_inv/)  

## 一句话总结

提出Videoshop——一种免训练的局部语义视频编辑方法，用户可通过任意图像编辑工具修改视频首帧，系统基于噪声外推扩散反演和隐变量归一化技术，自动将编辑传播到所有帧，同时保持语义、空间和时序一致性，在10个指标上超越6个基线方法。

## 研究背景与动机

- 传统视频编辑需要逐帧手工处理，耗时且需专业技能
- 现有文本驱动视频编辑方法依赖粗糙的文本指令，缺乏精细控制——无法精确指定编辑位置和外观
- 图像编辑已实现精细控制（Photoshop/ControlNet等），但无法保证视频帧间的时序一致性
- 将DDIM反演直接应用于Stable Video Diffusion会出现严重问题——仅能准确重建首帧，后续帧存在累积近似误差

**核心洞察**：(1) 视频扩散模型的去噪过程中隐变量轨迹近似线性；(2) VAE编码器输出未归一化导致隐变量幅度方差大，影响生成质量。

## 方法详解

### 整体框架

四阶段流程：
1. **编码与归一化**：VAE编码视频为隐变量，按通道归一化到单位标准差
2. **噪声外推反演**：在每步反演中利用线性外推提供修正项，准确映射到噪声空间
3. **扩散生成**：以编辑后的首帧为条件，对反演噪声进行去噪生成编辑视频
4. **缩放与解码**：用目标图像的均值和标准差重缩放隐变量，VAE解码为视频

### 关键设计

**噪声外推反演**：
- EDM框架下的反演方程中 $F_\theta(c_{in}^{t+1}\hat{x}_{t+1}; c_{noise}^{t+1})$ 依赖未知的下一步隐变量，朴素方法用当前隐变量近似会产生累积误差
- 利用去噪轨迹的**近线性特性**（相邻步cosine相似度平均0.9919），通过线性外推获得更好的近似：
$$\bar{x}_{t+1} \approx \frac{\sigma_{t+1}}{\sigma_t}(\hat{x}_t - x_0) + x_0$$
- 设定噪声阈值Σ：当σ_t ≤ Σ时改用随机高斯噪声，避免除以小数导致不稳定

**隐变量归一化与缩放**：
- 反演前将VAE编码的隐变量按通道归一化到单位标准差
- 去噪后用编辑目标图像的均值和标准差对结果进行仿射变换，确保色彩和亮度匹配
- 所有归一化按通道进行

### 损失函数

Videoshop为免训练方法，不涉及损失函数设计。核心在于推理阶段的反演和生成策略。

## 实验关键数据

### 主实验

MagicBrush数据集定量对比（10个指标）：

| 方法 | CLIP_tgt ↑ | CLIP_tgt+ ↑ | TIFA ↑ | CLIP_src ↑ | CLIP_src+ ↑ | Flow ↓ | Flow+ ↓ | FVD ↓ | SSIM ↑ | CLIP_TC ↑ |
|------|-----------|-------------|--------|-----------|-------------|--------|---------|-------|--------|----------|
| BDIA | 82.12 | 82.19 | 57.67 | 82.48 | 87.10 | 2.83 | 1.43 | 3482 | 49.67 | 94.36 |
| Pix2Video | 71.19 | 76.47 | 51.98 | 74.55 | 79.03 | 3.59 | 2.58 | 2993 | 59.08 | 94.48 |
| Fate/Zero | 84.87 | 79.10 | 55.41 | 92.41 | 86.94 | 4.42 | 3.11 | 2205 | 48.59 | 95.71 |
| Spacetime | 63.85 | 75.20 | 46.33 | 65.74 | 71.91 | 8.24 | 5.62 | 4815 | 41.61 | 96.58 |
| RAVE | 74.70 | 78.58 | 51.12 | 75.99 | 80.19 | 3.35 | 2.42 | 2354 | 62.21 | 96.59 |
| **Videoshop** | **90.05** | **87.15** | **63.49** | **93.15** | **93.75** | **1.20** | **0.72** | **1568** | **75.78** | 96.07 |

编辑类型分布（专家数据集）：

| 编辑类型 | 占比 |
|---------|------|
| 添加对象 | 36% |
| 改变外观 | 20% |
| 删除对象 | 18% |
| 替换对象 | 16% |
| 改变动作 | 6% |
| 改变颜色 | 4% |

### 消融实验

线性外推轨迹的量化验证：
- 所有步对之间的平均cosine相似度：**0.9282**
- 相邻步之间的平均cosine相似度：**0.9919**
- 相邻步的最小cosine相似度：**0.9107**

这些数值有力地支持了线性外推的合理性。

速度对比：Videoshop平均比基线方法快**2.23倍**。编辑14帧视频仅需约2分钟。

### 关键发现

1. Videoshop在编辑忠实度和源视频保真度上全面领先，同时保持强时序一致性
2. 朴素DDIM反演在SVD上仅能重建首帧，后续帧严重失真——验证了噪声外推的必要性
3. 基于图像编辑（非文本）的方法提供了更精细的控制，支持多种编辑类型
4. BDIA虽号称精确反演，但在视频扩散模型上会引入严重视觉伪影
5. Fate/Zero虽然源保真度高（CLIP_src=92.41），但编辑忠实度不足

## 亮点与洞察

- **范式转换**：从文本驱动转向图像驱动的视频编辑，用户可利用任何图像编辑工具的完整生态
- **近线性轨迹的发现**：对视频扩散模型去噪过程的系统性分析，是噪声外推方法的理论基础
- **隐变量归一化的简洁修复**：识别并解决了VAE编码器未归一化的问题，方法极简但效果显著
- **免训练设计**：无需任何训练或微调，直接在预训练SVD上即可工作
- **可扩展性**：随着视频扩散模型的进步（支持更长视频），Videoshop的编辑能力将自动增强

## 局限性

- 编辑受限于14帧（SVD的当前限制），无法处理长视频
- 需要用户手动编辑首帧，增加了交互步骤
- 对于需要全局风格变化的编辑（而非局部语义编辑），效果可能不如文本驱动方法
- 线性外推假设在初始低噪声步（接近x_0）不成立，需要噪声阈值Σ来处理

## 评分

| 维度 | 分数 |
|------|------|
| 新颖性 | ⭐⭐⭐⭐ |
| 技术深度 | ⭐⭐⭐⭐ |
| 实验充分性 | ⭐⭐⭐⭐⭐ |
| 表达清晰度 | ⭐⭐⭐⭐⭐ |
| 实用价值 | ⭐⭐⭐⭐⭐ |

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] MagDiff: Multi-Alignment Diffusion for High-Fidelity Video Generation and Editing](magdiff_multi-alignment_diffusion_for_high-fidelity_video_generation_and_editing.md)
- [\[ECCV 2024\] VFusion3D: Learning Scalable 3D Generative Models from Video Diffusion Models](vfusion3d_learning_scalable_3d_generative_models_from_video_diffusion_models.md)
- [\[ECCV 2024\] MOFA-Video: Controllable Image Animation via Generative Motion Field Adaptions in Frozen Image-to-Video Diffusion Model](mofa-video_controllable_image_animation_via_generative_motion_field_adaptions_in.md)
- [\[CVPR 2025\] Visual Prompting for One-Shot Controllable Video Editing Without Inversion](../../CVPR2025/video_generation/visual_prompting_for_one-shot_controllable_video_editing_without_inversion.md)
- [\[ICCV 2025\] DIVE: Taming DINO for Subject-Driven Video Editing](../../ICCV2025/video_generation/dive_taming_dino_for_subject-driven_video_editing.md)

</div>

<!-- RELATED:END -->
