---
title: >-
  [论文解读] VFusion3D: Learning Scalable 3D Generative Models from Video Diffusion Models
description: >-
  [ECCV 2024][视频生成] 提出利用预训练视频扩散模型（EMU Video）作为多视图数据引擎，通过微调使其生成3D一致的多视图视频，从而构建约300万合成数据训练前馈式3D生成模型VFusion3D，实现从单张图片秒级生成3D资产，用户偏好率超过90%。 领域现状 领域现状：构建基础3D生成模型的核心障碍是3D数据…
tags:
  - "ECCV 2024"
  - "视频生成"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/video_generation/vfusion3d_learning_scalable_3d_generative_models_from_video_diffusion_models/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/video_generation/vfusion3d_learning_scalable_3d_generative_models_from_video_diffusion_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# VFusion3D: Learning Scalable 3D Generative Models from Video Diffusion Models

**会议**: ECCV 2024  
**arXiv**: [2403.12034](https://arxiv.org/abs/2403.12034)  
**领域**: 视频生成  
**网页版**: [https://papernotes.org/ECCV2024/video_generation/vfusion3d_learning_scalable_3d_generative_models_from_video_diffusion_models/](https://papernotes.org/ECCV2024/video_generation/vfusion3d_learning_scalable_3d_generative_models_from_video_diffusion_models/)  

## 一句话总结

提出利用预训练视频扩散模型（EMU Video）作为多视图数据引擎，通过微调使其生成3D一致的多视图视频，从而构建约300万合成数据训练前馈式3D生成模型VFusion3D，实现从单张图片秒级生成3D资产，用户偏好率超过90%。

## 研究背景与动机

### 领域现状

**领域现状**：构建基础3D生成模型的核心障碍是**3D数据的极度匮乏**——最大公开数据集仅千万级且质量参差不齐，远不及图文视频数据的规模

### 现有痛点

**现有痛点**：基础模型（GPT、扩散模型）的强大能力来自数据和模型的共同缩放，3D领域缺乏满足此要求的数据基础

### 核心矛盾

**核心矛盾**：现有方法要么依赖耗时的Score Distillation Sampling（SDS），要么受限于有限的3D训练数据质量

### 解决思路

**解决思路**：核心洞察**：视频扩散模型在海量文本、图像、视频上训练，内含对3D世界的隐式理解（相机运动、多视角一致性），可被解锁为3D数据生成器

## 方法详解

### 整体框架

三阶段流水线：
1. **微调视频扩散模型**：用10万3D数据渲染的多视图视频微调EMU Video，使其成为多视图数据引擎
2. **大规模合成数据生成**：收集400万文本提示，生成并过滤得到270万高质量合成多视图数据
3. **训练VFusion3D**：在合成数据上训练LRM架构的前馈3D生成模型，最后用3D数据微调

### 关键设计

**EMU Video微调**：
- 冻结所有参数，仅微调时序卷积层和注意力层，保持生成质量
- 每个3D资产渲染16个视角（均匀间隔360°方位角，随机仰角0~π/4）
- 不需要传入相机参数，模型从第一帧隐含的视角信息中推断轨迹

**数据过滤与标注**：
- 手动标注2000个视频训练SVM分类器过滤低质量数据（基于DINO特征），保留270万
- 训练仰角估计器（MLP on DINO features）为每个多视图视频标注仰角

**VFusion3D训练策略**（针对合成数据的改进）：
- **多阶段训练**：渲染分辨率从128逐步提升到384，稳定训练
- **图像级而非像素级监督**：用LPIPS替代L1/L2，容忍合成数据的微小不一致
- **不透明度损失**：用显著性检测模型获取前景mask，抑制背景噪声
- **相机噪声注入**：在内外参矩阵中加入随机偏移，增强鲁棒性

### 损失函数

- 训练阶段：LPIPS损失 + 不透明度损失（前景mask监督）
- 微调阶段：在10万3D数据上用多视角真值进一步微调，结合合成数据达到最优

## 实验关键数据

### 主实验

单图3D重建定量对比：

| 方法 | CLIP Text Similarity ↑ | CLIP Image Similarity ↑ |
|------|------------------------|-------------------------|
| OpenLRM | 0.234 | 0.793 |
| LGM | 0.241 | 0.796 |
| **VFusion3D** | **0.253** | **0.851** |

文本到3D生成对比：

| 方法 | CLIP Text Sim ↑ | CLIP Image Sim ↑ |
|------|-----------------|-------------------|
| DreamFusion | 0.261 | 0.640 |
| Magic3D | 0.293 | 0.687 |
| ProlificDreamer | 0.293 | 0.699 |
| MVDream | 0.284 | 0.688 |
| OpenLRM | 0.255 | 0.826 |
| LGM | 0.270 | 0.832 |
| **VFusion3D** | 0.272 | **0.899** |

用户研究：VFusion3D在生成质量和图像忠实度上均以超过90%的偏好率胜出。

### 消融实验

训练策略的逐步消融：

| 组件 | SSIM ↑ | LPIPS ↓ | CLIP Text Sim ↑ | CLIP Image Sim ↑ |
|------|--------|---------|-----------------|-------------------|
| Baseline | 0.826 | 0.206 | 0.223 | 0.712 |
| + 多阶段训练 | 0.829 | 0.168 | 0.249 | 0.801 |
| + 无像素级损失 | 0.831 | 0.167 | 0.257 | 0.798 |
| + 不透明度监督 | 0.831 | 0.167 | 0.256 | 0.802 |
| + 相机噪声 | 0.830 | 0.169 | 0.252 | 0.800 |

3D数据 vs 合成多视图数据：

| 数据类型 | SSIM ↑ | LPIPS ↓ | CLIP Text Sim ↑ | CLIP Image Sim ↑ |
|----------|--------|---------|-----------------|-------------------|
| 仅3D数据 | 0.839 | 0.161 | 0.205 | 0.631 |
| 仅合成数据 | 0.832 | 0.160 | 0.261 | 0.839 |
| **两者结合** | **0.842** | **0.143** | **0.266** | **0.836** |

### 关键发现

1. 多阶段训练贡献最大（CLIP Image Sim从0.712跃升至0.801），是稳定合成数据学习的关键
2. 3D数据在重建常见物体上更高效（10万即可匹敌270万合成数据），但合成数据对罕见物体的泛化更强
3. 两种数据互补：合成预训练+3D微调达到最佳效果
4. 生成质量随合成数据规模持续提升，验证了方法的可扩展性

## 亮点与洞察

- **范式创新**：将视频扩散模型重新定位为3D数据引擎，用显式知识蒸馏替代SDS，优雅地解决3D数据稀缺问题
- **可扩展性**：理论上可生成无限量合成数据，且性能随数据量持续增长
- **工程实用**：前馈推理秒级完成，无需per-shape优化，远优于蒸馏方法
- **简洁设计哲学**：不修改LRM架构，专注于数据和训练策略，证明数据比架构更重要

## 局限与展望

- 微调后的视频扩散模型对特定类别（车辆、文字相关物体）生成能力不足，继承了预训练模型的弱点
- 合成数据虽然量大但仍存在3D不一致性，需要复杂的过滤和训练策略来弥补
- 3D表示采用tri-plane + NeRF，分辨率和细节受限于体渲染
- 训练消耗128张A100 GPU约6天，资源门槛较高

## 评分

| 维度 | 分数 |
|------|------|
| 新颖性 | ⭐⭐⭐⭐⭐ |
| 技术深度 | ⭐⭐⭐⭐ |
| 实验充分性 | ⭐⭐⭐⭐⭐ |
| 表达清晰度 | ⭐⭐⭐⭐ |
| 实用价值 | ⭐⭐⭐⭐ |

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] MOFA-Video: Controllable Image Animation via Generative Motion Field Adaptions in Frozen Image-to-Video Diffusion Model](mofa-video_controllable_image_animation_via_generative_motion_field_adaptions_in.md)
- [\[ECCV 2024\] Videoshop: Localized Semantic Video Editing with Noise-Extrapolated Diffusion Inversion](videoshop_localized_semantic_video_editing_with_noise-extrapolated_diffusion_inv.md)
- [\[ECCV 2024\] MagDiff: Multi-Alignment Diffusion for High-Fidelity Video Generation and Editing](magdiff_multi-alignment_diffusion_for_high-fidelity_video_generation_and_editing.md)
- [\[ICCV 2025\] LeanVAE: An Ultra-Efficient Reconstruction VAE for Video Diffusion Models](../../ICCV2025/video_generation/leanvae_an_ultra-efficient_reconstruction_vae_for_video_diffusion_models.md)
- [\[ICCV 2025\] V.I.P.: Iterative Online Preference Distillation for Efficient Video Diffusion Models](../../ICCV2025/video_generation/vip_iterative_online_preference_distillation_for_efficient_video_diffusion_model.md)

</div>

<!-- RELATED:END -->
