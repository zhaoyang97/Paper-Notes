---
title: >-
  [论文解读] InstantHDR: Single-forward Gaussian Splatting for High Dynamic Range 3D Reconstruction
description: >-
  [CVPR 2025][重建与渲染][HDR新视角合成] 提出 InstantHDR，首个前馈式 HDR 新视角合成方法，通过几何引导的外观建模进行多曝光融合 + MetaNet 预测场景自适应色调映射器，从未标定多曝光 LDR 图像一次前向推理重建 HDR 3D 高斯，速度比优化方法快 ~700 倍。
tags:
  - "CVPR 2025"
  - "重建与渲染"
  - "HDR新视角合成"
  - "前馈3D重建"
  - "高斯溅射"
  - "色调映射"
  - "多曝光融合"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/3d_reconstruction/instanthdr_single-forward_gaussian_splatting_for_high_dynamic_range_3d_reconstru/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/3d_reconstruction/instanthdr_single-forward_gaussian_splatting_for_high_dynamic_range_3d_reconstru/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# InstantHDR: Single-forward Gaussian Splatting for High Dynamic Range 3D Reconstruction

**会议**: CVPR 2025  
**arXiv**: [2603.11298](https://arxiv.org/abs/2603.11298)  
**代码**: 将开源  
**领域**: 重建与渲染  
**关键词**: HDR新视角合成, 前馈3D重建, 高斯溅射, 色调映射, 多曝光融合  
**网页版**: [https://papernotes.org/CVPR2025/3d_reconstruction/instanthdr_single-forward_gaussian_splatting_for_high_dynamic_range_3d_reconstru/](https://papernotes.org/CVPR2025/3d_reconstruction/instanthdr_single-forward_gaussian_splatting_for_high_dynamic_range_3d_reconstru/)  

## 一句话总结
提出 InstantHDR，首个前馈式 HDR 新视角合成方法，通过几何引导的外观建模进行多曝光融合 + MetaNet 预测场景自适应色调映射器，从未标定多曝光 LDR 图像一次前向推理重建 HDR 3D 高斯，速度比优化方法快 ~700 倍。

## 研究背景与动机
**领域现状**：HDR 新视角合成将多曝光 LDR 图像重建为 HDR 场景，现有方法（HDR-GS、GaussianHDR）均为逐场景优化，需要精确相机位姿、稠密点云初始化和长时间优化

**现有痛点**：优化方法代价高、不泛化；直接用前馈模型（如 AnySplat）处理多曝光输入会导致严重伪影——(a) 曝光不一致导致鬼影、(b) 大亮度变化下几何对应困难、(c) 不同相机响应函数不统一、(d) HDR 多视角数据稀缺

**核心矛盾**：前馈模型假设外观一致，无法处理曝光引起的外观不一致；优化模型能处理但太慢

**本文目标**：如何在前馈框架中处理多曝光融合和相机响应函数估计？

**切入角度**：几何编码器的交叉注意力图天然编码了跨视角几何对应关系，可复用来指导外观融合；色调映射参数可以通过 MetaNet 一次预测而非逐场景优化

**核心 idea**：冻结几何分支提供结构，训练外观分支处理曝光不一致，加 MetaNet 预测色调映射器

## 方法详解

### 整体框架
输入 V 张不同曝光的未标定 LDR 图像及其曝光时间，输出 HDR 3D 高斯集合 + 相机参数 + 场景级色调映射参数。包含两个分支：(1) 冻结的几何分支预测深度和位姿；(2) 可训练的外观分支将多曝光输入融合为统一 HDR 表示。Gaussian HEAD 合并两分支输出 HDR 感知的高斯属性，MetaNet 预测色调映射器实现可控曝光渲染。

### 关键设计

1. **曝光归一化（Exposure Normalization $F_E$）**:

    - 功能：将所有视角的外观特征对齐到共同参考曝光水平
    - 核心思路：计算相对对数曝光 $\tilde{\ell}_v = \ell_v - \bar{\ell}$，用正弦位置编码转为嵌入 $\mathbf{e}_v$，通过 FiLM 层预测逐视角仿射参数 $(\gamma_v, \beta_v)$ 调制外观 token：$\hat{t}_v^A = t_v^A \odot (1+\gamma_v) + \beta_v$
    - 设计动机：在融合前消除曝光引起的亮度变异，使后续交叉注意力在统一辐照度空间操作

2. **几何引导的交叉视角注意力（Geo-guided Cross-view Attention $F_A$）**:

    - 功能：利用冻结几何编码器的注意力图指导多曝光外观特征融合
    - 核心思路：复用几何编码器第14层的 Q、K 矩阵，将归一化后的外观 token 作为 V 进行注意力计算 $\tilde{t}_v^A = \text{softmax}(QK^\top/\sqrt{d}) \hat{t}_v^A$
    - 设计动机：几何编码器的交叉注意力天然学到了跨视角几何对应（即使在极端曝光差异下也能匹配叶子/杯子/门框），无需额外训练即可提供可靠的融合指导

3. **高分辨率上采样（High-Resolution Upsampling $F_U$）**:

    - 功能：从 patch 分辨率恢复像素级纹理细节
    - 核心思路：用 DoG（高斯差分）策略——浅层 CNN 编码全分辨率 LDR 特征图 $\mathbf{g}_v$，下采样再上采样得到低频版 $\mathbf{g}_v^{\downarrow\uparrow}$，残差 $\mathbf{g}_v - \mathbf{g}_v^{\downarrow\uparrow}$ 提供高频细节，加到上采样的融合特征上
    - 设计动机：融合在 patch 级操作丢失了高频信息，DoG 残差简洁有效地补回来

4. **MetaNet 色调映射（MetaNet $F_M$）**:

    - 功能：预测场景特定的色调映射器参数，无需逐场景优化
    - 核心思路：取 LDR 特征、曝光嵌入和 HDR 高斯属性，经步进卷积编码器 + 全局池化压缩为场景描述子 $\boldsymbol{\theta}$，作为两层 MLP 色调映射器 $g_\theta$ 的权重和偏置。渲染时 $\mathbf{L}_v(\ell) = g_\theta(\log \mathbf{H}_v + (\ell - \bar{\ell}) \cdot \log 2)$ 支持任意曝光控制
    - 设计动机：不同相机/软件使用不同 CRF（AgX、Filmic等），MetaNet 从场景上下文推断而非过拟合

### 训练策略
冻结几何编码器和解码头，仅训练外观分支、Gaussian Head 和 MetaNet。端到端训练，无 3D 或 HDR 监督，仅用多曝光 LDR 图像重建损失。构建 HDR-Pretrain 数据集（168个合成室内场景，多种色调映射算子，5 级曝光）支持预训练。

## 实验关键数据

### 主实验（HDR-NeRF 真实场景）

| 方法 | 4视角 PSNR↑ | 4视角 SSIM↑ | 18视角 PSNR↑ | 时间(s)↓ |
|------|-----------|----------|-----------|---------|
| AnySplat (零shot) | 12.10 | 0.517 | 13.91 | ~2s |
| **InstantHDR (零shot)** | **18.44** | **0.721** | **19.48** | **~2.5s** |
| GaussianHDR (优化) | 19.26 | 0.691 | 29.36 | 1891s |
| HDR-GS (优化) | 15.40 | 0.622 | 27.42 | 815s |
| **InstantHDR_1K (后优化)** | **22.16** | **0.762** | **29.19** | **~39s** |

零shot 比 AnySplat 高 +6.3dB（4视角真实）；后优化仅需~39s，比 GaussianHDR 快 50 倍，稀疏视角超越其 +2.9dB。

### 消融实验

| 配置 | PSNR↑ | SSIM↑ | 说明 |
|------|-------|-------|------|
| Full model | 18.44 | 0.721 | 完整模型 |
| w/o Exposure Norm | — | — | 去曝光归一化→融合噪声大 |
| w/o Geo-attention | — | — | 不复用几何注意力→对应不准 |
| w/o DoG upsampling | — | — | 丢失高频细节 |
| w/o MetaNet (固定TM) | — | — | 不同CRF场景退化 |

### 关键发现
- 几何注意力复用是核心——冻结编码器的第14层交叉注意力在极端曝光差异下仍能准确匹配
- HDR 数据集稀缺是瓶颈，HDR-Pretrain（168场景×3种TM×5曝光）有效支持预训练
- 前馈初始化 + 轻量后优化（1K iter）是最佳实践——跳过昂贵的密度化步骤
- 真实场景需在 HDR-Plenoxels 上微调以弥合域差距

## 亮点与洞察
- **几何注意力复用**很巧妙：不训练新的对应模块，直接复用冻结骨干的 QK，外观分支只学 V 的映射。这种"几何结构免费"的设计可迁移到其他需要多模态融合的前馈重建任务
- **MetaNet 预测色调映射器权重**而非学一个固定映射——meta-learning 在 3D 重建中的优雅应用
- **HDR-Pretrain 数据集**填补了社区空白，多 TM 算子增加了泛化性

## 局限与展望
- 合成数据预训练→真实场景仍需微调，端到端泛化能力有限
- 仅验证室内场景，户外 HDR（天空过曝、复杂光照）未涉及
- 色调映射器是简单两层 MLP，对复杂非线性 CRF 的拟合能力有限
- 后优化仍需 30-40s，对实时部署有瓶颈

## 相关工作与启发
- **vs GaussianHDR**: 优化式，慢 50 倍，但密集视角下合成质量更高
- **vs AnySplat**: 前馈但忽略曝光不一致，在多曝光输入下严重退化
- **vs HDR-NeRF**: NeRF-based，更慢，本文沿用其评估协议

## 评分
- 新颖性: ⭐⭐⭐⭐ 首个前馈 HDR NVS，几何注意力复用有洞察
- 实验充分度: ⭐⭐⭐⭐ 多设置对比、消融、数据集构建，但真实场景有限
- 写作质量: ⭐⭐⭐⭐ 清晰全面，问题分解到位
- 价值: ⭐⭐⭐⭐ 对实时 HDR 重建有推动

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] GaussHDR: High Dynamic Range Gaussian Splatting via Learning Unified 3D and 2D Local Tone Mapping](gausshdr_high_dynamic_range_gaussian_splatting_via_learning_unified_3d_and_2d_lo.md)
- [\[ICML 2025\] High Dynamic Range Novel View Synthesis with Single Exposure](../../ICML2025/3d_reconstruction/high_dynamic_range_novel_view_synthesis_with_single_exposure.md)
- [\[CVPR 2025\] Event Fields: Capturing Light Fields at High Speed, Resolution, and Dynamic Range](event_fields_capturing_light_fields_at_high_speed_resolution_and_dynamic_range.md)
- [\[CVPR 2025\] AniGS: Animatable Gaussian Avatar from a Single Image with Inconsistent Gaussian Reconstruction](../human_understanding/anigs_animatable_gaussian_avatar_from_a_single_image_with_inconsistent_gaussian_.md)
- [\[CVPR 2025\] Dual Exposure Stereo for Extended Dynamic Range 3D Imaging](../depth_stereo/dual_exposure_stereo_extended_dr_3d.md)

</div>

<!-- RELATED:END -->
