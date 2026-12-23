---
title: >-
  [论文解读] Are Pixel-Wise Metrics Reliable for Sparse-View Computed Tomography Reconstruction?
description: >-
  [NeurIPS 2025][医学图像][sparse-view CT] 揭示 PSNR/SSIM 等像素级指标无法反映稀疏视图 CT 重建中解剖结构完整性（相关性仅 0.16-0.30），提出基于自动分割的解剖感知指标（NSD/clDice）和 CARE 框架——在扩散模型训练中加入分割引导损失，大器官结构完整性提升 32%、血管提升 36%。
tags:
  - "NeurIPS 2025"
  - "医学图像"
  - "sparse-view CT"
  - "anatomy-aware metrics"
  - "structural completeness"
  - "扩散模型"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/medical_imaging/are_pixel-wise_metrics_reliable_for_sparse-view_computed_tomography_reconstructi/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/medical_imaging/are_pixel-wise_metrics_reliable_for_sparse-view_computed_tomography_reconstructi/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Are Pixel-Wise Metrics Reliable for Sparse-View Computed Tomography Reconstruction?

**会议**: NeurIPS 2025  
**arXiv**: [2506.02093](https://arxiv.org/abs/2506.02093)  
**代码**: [GitHub](https://github.com/MrGiovanni/CARE)  
**领域**: 其他  
**关键词**: sparse-view CT, anatomy-aware metrics, structural completeness, diffusion model  
**网页版**: [https://papernotes.org/NeurIPS2025/medical_imaging/are_pixel-wise_metrics_reliable_for_sparse-view_computed_tomography_reconstructi/](https://papernotes.org/NeurIPS2025/medical_imaging/are_pixel-wise_metrics_reliable_for_sparse-view_computed_tomography_reconstructi/)  

## 一句话总结
揭示 PSNR/SSIM 等像素级指标无法反映稀疏视图 CT 重建中解剖结构完整性（相关性仅 0.16-0.30），提出基于自动分割的解剖感知指标（NSD/clDice）和 CARE 框架——在扩散模型训练中加入分割引导损失，大器官结构完整性提升 32%、血管提升 36%。

## 研究背景与动机

**领域现状**：稀疏视图 CT 通过减少投影视图数（<50 views）大幅降低辐射剂量。近年 NeRF、高斯 splatting 等神经渲染方法取得了 PSNR/SSIM 的稳步提升。

**现有痛点**：PSNR/SSIM 计算全局逐体素平均差异，对小而关键的解剖结构（胆囊、肾上腺、腹主动脉等）极不敏感——这些仅占 <0.01% 体积，缺失只改变 PSNR/SSIM 的第三四位小数。21 位约翰霍普金斯放射科医师评估发现 SOTA 方法存在结构缺失、虚假生成和严重伪影。

**核心矛盾**：像素级高分 ≠ 临床可用——高 PSNR 的重建可能缺失关键血管或器官。

**本文目标** 如何可靠评估并保持 CT 重建中的解剖完整性？

**切入角度**：利用在 3151 例 CT 上训练的 nnU-Net 分割器自动评估——NSD 评估紧凑器官表面保真度，clDice 评估管状结构拓扑连续性。

**核心 idea**：用分割器替代像素指标评估 CT 重建，并将分割损失反向传播到扩散模型训练中保护解剖结构。

## 方法详解

### 整体框架
CARE 分两部分：(1) **解剖感知评估指标**——冻结 nnU-Net 分割器对重建 CT 做多器官分割，用 NSD（大/小器官）和 clDice（血管/肠道）评估；(2) **解剖感知重建框架**——隐空间扩散模型接收稀疏视图重建 CT latent 作为条件，损失包含噪声预测+像素重建+分割引导三项。

### 关键设计

1. **解剖感知指标（NSD + clDice）**

    - 功能：按类别（大器官/小器官/肠道/血管）分别评估结构完整性。
    - 核心思路：NSD $= \frac{|\{x \in S_P: d(x,S_G) \leq \tau\}| + |\{x \in S_G: d(x,S_P) \leq \tau\}|}{|S_P|+|S_G|}$ 对边界精度敏感且尺度不变；clDice 在骨架化中心线上评估拓扑连续性。用冻结 nnU-Net 预测替代人工标注（相关性 >0.92）。
    - 设计动机：DSC 是体积度量，大器官的轻微边界偏移 DSC 变化微小；NSD 直接度量边界距离。血管临床意义在连续性，clDice 捕获拓扑信息。

2. **CARE 扩散增强框架**

    - 功能：用隐空间扩散模型增强稀疏视图 CT 重建。
    - 核心思路：$\mathcal{L}_{\text{CARE}} = \mathcal{L}_n + \lambda_p \mathcal{L}_p + \lambda_s \mathcal{L}_s$——噪声预测+L1像素+分割交叉熵引导。去噪 UNet 以重建 CT latent 为条件。分割损失通过冻结分割器对解码预测做分割与 GT 比较。
    - 设计动机：模型无关（增强任何重建方法）+患者无关（从大量数据学解剖先验）。

### 损失函数 / 训练策略
- $\lambda_p = 1, \lambda_s = 0.001$

## 实验关键数据

### 主实验：像素指标与解剖指标脱节

| 指标 | 与解剖完整性相关性 |
|------|-------------------|
| SSIM | Corr ≈ 0.16 |
| PSNR | Corr ≈ 0.30 |

### CARE 增强效果

| 解剖结构 | 提升幅度 |
|---------|--------|
| 大器官 | +32% |
| 小器官 | +22% |
| 肠道 | +40% |
| 血管 | +36% |

### 关键发现
- **PSNR/SSIM 排名与解剖指标排名可能完全相反**
- **CARE 的提升在 PSNR/SSIM 上完全不可见**
- **分割器与人工标注相关性 >0.92**——可靠替代

## 亮点与洞察
- **"高 PSNR ≠ 临床可用"的系统性证据**对 CT 重建领域是重大警钟。
- **分割器作为评估 bridge + 训练信号的闭环**设计非常优雅。

## 局限与展望
- 分割器质量是指标上限
- 肠道标注质量差（clDice 相关性降至 0.77）
- nnU-Net 训练在私有数据上

## 相关工作与启发
- **vs LPIPS/FID**：改善自然图像评估但不理解解剖语义
- **vs 扩散 CT 重建**：优化像素损失可能生成幻觉；CARE 加分割损失保护结构

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 揭示像素指标盲区+提出解剖感知指标+框架
- 实验充分度: ⭐⭐⭐⭐⭐ 9 种方法+4 类解剖结构+61 例+放射科医师评估
- 写作质量: ⭐⭐⭐⭐⭐ 问题驱动，论证有力
- 价值: ⭐⭐⭐⭐⭐ 对医学图像重建有直接实际影响

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] DM4CT: Benchmarking Diffusion Models for Computed Tomography Reconstruction](../../ICLR2026/medical_imaging/dm4ct_benchmarking_diffusion_models_for_computed_tomography_reconstruction.md)
- [\[ICCV 2025\] Vector Contrastive Learning for Pixel-wise Pretraining in Medical Vision](../../ICCV2025/medical_imaging/vector_contrastive_learning_for_pixel-wise_pretraining_in_medical_vision.md)
- [\[ICCV 2025\] Coordinate-based Speed of Sound Recovery for Aberration-Corrected Photoacoustic Computed Tomography](../../ICCV2025/medical_imaging/coordinate-based_speed_of_sound_recovery_for_aberration-corrected_photoacoustic_.md)
- [\[NeurIPS 2025\] Posterior Sampling by Combining Diffusion Models with Annealed Langevin Dynamics](posterior_sampling_by_combining_diffusion_models_with_annealed_langevin_dynamics.md)
- [\[NeurIPS 2025\] Doctor Approved: Generating Medically Accurate Skin Disease Images through AI-Expert Feedback](doctor_approved_generating_medically_accurate_skin_disease_images_through_ai-exp.md)

</div>

<!-- RELATED:END -->
