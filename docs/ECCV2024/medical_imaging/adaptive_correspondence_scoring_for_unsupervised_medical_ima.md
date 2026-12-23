---
title: >-
  [论文解读] Adaptive Correspondence Scoring for Unsupervised Medical Image Registration
description: >-
  [ECCV 2024][医学图像][无监督配准] 针对医学图像无监督配准中噪声、遮挡等干扰因素导致的虚假重建误差问题，提出了一个自适应对应关系评分框架（AdaCS），通过学习像素级的对应置信度图来重新加权误差残差，以即插即用方式一致提升三种主流配准架构在三个数据集上的性能。 无监督医学图像配准依赖图像重建作为监督信号：将源图…
tags:
  - "ECCV 2024"
  - "医学图像"
  - "无监督配准"
  - "对应关系评分"
  - "自适应加权"
  - "形变估计"
  - "心脏图像"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/medical_imaging/adaptive_correspondence_scoring_for_unsupervised_medical_ima/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/medical_imaging/adaptive_correspondence_scoring_for_unsupervised_medical_ima/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Adaptive Correspondence Scoring for Unsupervised Medical Image Registration

**会议**: ECCV 2024  
**arXiv**: [2312.00837](https://arxiv.org/abs/2312.00837)  
**代码**: [https://voldemort108x.github.io/AdaCS/](https://voldemort108x.github.io/AdaCS/)  
**领域**: 医学图像配准  
**关键词**: 无监督配准, 对应关系评分, 自适应加权, 形变估计, 心脏图像  
**网页版**: [https://papernotes.org/ECCV2024/medical_imaging/adaptive_correspondence_scoring_for_unsupervised_medical_ima/](https://papernotes.org/ECCV2024/medical_imaging/adaptive_correspondence_scoring_for_unsupervised_medical_ima/)  

## 一句话总结
针对医学图像无监督配准中噪声、遮挡等干扰因素导致的虚假重建误差问题，提出了一个自适应对应关系评分框架（AdaCS），通过学习像素级的对应置信度图来重新加权误差残差，以即插即用方式一致提升三种主流配准架构在三个数据集上的性能。

## 背景与动机
无监督医学图像配准依赖图像重建作为监督信号：将源图像通过估计的位移场变形后，与目标图像对比来计算损失。这个范式的核心假设是两张图像之间存在均匀的亮度一致性（intensity constancy）。然而在实际中，有三类因素打破了这个假设：(1) 噪声和非共视区域（如超声中的声影）；(2) 物理波成像过程中违反朗伯体假设（如超声成像中的反射特性）；(3) 不一致的图像采集条件。这些因素导致即使位移估计器已经正确找到了对应关系，重建误差仍然不为零，产生虚假的梯度信号，在训练过程中不断地将模型从局部最优点推开，导致性能退化。

## 核心问题
当前无监督配准方法在训练时对所有像素一视同仁地计算重建误差，但实际上许多像素之间根本无法建立有效的亮度对应关系。这些"不可对应"区域产生的大误差残差带来噪声梯度，会误导位移估计器的参数更新方向。如何在训练过程中自动识别哪些区域可以建立有效对应、哪些不能，并据此调整训练信号的权重，是提升无监督配准性能的关键。

## 方法详解

### 整体框架
输入是源图像 $I_s$ 和目标图像 $I_t$，位移估计器 $f_\theta$（可以是任意架构如Voxelmorph/Transmorph/Diffusemorph）预测位移场 $\hat{u}$，用于对源图像进行空间变换得到重建图像。在计算重建误差前，额外引入一个评分估计器 $g_\phi$（U-Net架构），仅以目标图像 $I_t$ 为输入，预测逐像素的对应关系评分图 $\hat{S} \in [0,1]$，用于加权误差残差。两个网络交替优化。推理时只需位移估计器，评分网络零额外开销。

### 关键设计

1. **自适应位移估计损失**: 在标准MSE重建损失中引入评分图的加权：$\mathcal{L}_{de} = \frac{1}{|\Omega|}\sum_{x} \lfloor\hat{S}(x)\rfloor [I_t(x) - I_s(x+\hat{u}(x))]^2 + \lambda\|\nabla\hat{u}\|^2$。评分值高的区域（对应关系好）保留原始误差权重，评分低的区域（无法建立对应）误差被下调。$\lfloor\cdot\rfloor$ 表示 stop-gradient，防止位移估计器的梯度通过评分图回传。

2. **无监督对应关系评分目标**: 评分估计器自身的训练损失为 $\mathcal{L}_{ucs} = \frac{1}{|\Omega|}\sum_x \hat{S}(x)[I_t(x)-I_s(x+\lfloor\hat{u}(x)\rfloor)]^2$，鼓励对高残差区域分配低分。但单独最小化该项会导致退化解（全零评分），因此需要正则化：(a) **反退化正则** $\mathcal{L}_{reg} = \frac{1}{|\Omega|}\sum_x [1-\hat{S}(x)]^2$，惩罚评分偏离1；(b) **平滑正则** $\mathcal{L}_{smooth} = m_T \frac{1}{|\Omega|}\sum_x \|\nabla\hat{S}(x)\|^2$，鼓励评分图空间平滑。

3. **动量引导的自适应平滑权重**: 平滑正则的权重 $m_T$ 不是固定标量，而是随训练动态调整。首先将当前 batch 的平均残差 $\mu_T$ 通过余弦激活 $b_T = \cos(\frac{\pi}{2}\mu_T)$ 映射到 $[0,1]$，再用指数滑动平均 $m_T = \gamma m_{T-1} + (1-\gamma)b_T$（$\gamma=0.99$）计算动量。训练早期残差大，$m_T$ 小，允许评分图自由探索；训练后期残差收敛，$m_T$ 增大，强制平滑约束帮助收敛。

### 损失函数 / 训练策略
- 评分估计器总损失：$\mathcal{L}_{se} = \mathcal{L}_{ucs} + \alpha\mathcal{L}_{reg} + \beta\mathcal{L}_{smooth}$
- 采用 warm-up + 交替优化策略：前 $N_w$ 轮只训练位移估计器，接下来 $N_w$ 轮只训练评分估计器，之后两者交替优化。这样避免了两个网络在早期相互传递噪声梯度。
- 超参数 $\alpha=0.02\sim0.04$，$\beta=1.5$，不太敏感（Dice 波动约 1%）

## 实验关键数据

| 数据集 | 架构 | 指标 | 基线 | AdaCS | 提升 |
|--------|------|------|------|-------|------|
| ACDC (MRI) | Voxelmorph | DSC↑ | 79.48 | **80.50** | +1.02 |
| ACDC | Transmorph | DSC↑ | 76.94 | **78.39** | +1.45 |
| ACDC | Diffusemorph | DSC↑ | 67.38 | **72.09** | +4.71 |
| CAMUS (US) | Voxelmorph | DSC↑ | 81.50 | **81.74** | +0.24 |
| CAMUS | Transmorph | DSC↑ | 79.24 | **79.64** | +0.40 |
| CAMUS | Diffusemorph | DSC↑ | 75.23 | **77.65** | +2.42 |
| OASIS (3D Brain) | Voxelmorph | DSC↑ | 67.80 | **69.32** | +1.52 |
| OASIS | c-LapIRN | DSC↑ | 76.41 | **76.87** | +0.46 |

所有改进通过配对 t 检验验证具有统计显著性（p 值远小于 0.05）。

### 消融实验要点
- **$\mathcal{L}_{reg}$ 不可或缺**：去掉后评分图退化为全零，AdaCS完全失效
- **$\mathcal{L}_{smooth}$ 的贡献**：加入后在所有架构上一致提升，防止评分图在相邻像素间不规则跳变导致训练信号不稳定
- **动量权重 $m_T$** 的效果：加入后在 Voxelmorph/ACDC 上从 80.00 提升到 80.50，其他架构也有改善
- **对比其他鲁棒损失**（NCC/MI/Tukey）：AdaCS 在 MSE 基础上的提升依然成立，且可与不同损失函数搭配使用
- **所有 baseline 方法（NLL、β-NLL、AdaReg、AdaFrame）反而伤害了性能**，说明简单的不确定性估计或统计假设驱动的自适应加权不适用于此问题

## 亮点
- **即插即用设计**：评分网络仅在训练时使用，推理时零额外开销（内存和推理时间完全不变），这在实际部署中非常有吸引力
- **问题定义精准**：把无监督配准中的 "intensity constancy violation" 问题形式化为对应关系评分问题，而非简单的不确定性建模
- **动量引导的平滑策略**非常巧妙：利用训练残差的动态变化自动调整正则化强度，既避免了早期过约束，又保证后期收敛
- **stop-gradient 的双向使用**：位移估计器和评分估计器之间互相 detach，避免梯度纠缠，设计干净
- **在 Diffusemorph 上的提升最大**（+4.71 DSC），说明对噪声梯度更敏感的模型从 AdaCS 获益更多

## 局限与展望
- 超参数 $\alpha$、$\beta$ 仍需对每个架构和数据集进行网格搜索，虽然不敏感但增加了调参工作
- 在心肌特别薄的病例上存在失败案例，因为这些区域需要极其精确的位移预测
- 实验仅聚焦于心脏数据集（ACDC、CAMUS、3D Echo），缺少其他解剖区域（腹部、肺部）和 3D 公开大规模数据集的验证
- 评分网络只接收目标图像 $I_t$，没有利用源图像和重建图像的信息，可能限制了判断对应关系的能力
- 训练时间约增加 60-70%（如 Voxelmorph 从 0.26h 到 0.43h），warm-up 阶段需要额外 $N_w$ 轮训练
- → 可探索 amortized hyperparameter optimization 来自动调参（作者在 conclusion 中提及）
- → 评分网络可尝试接收双图输入或差异图作为额外信息

## 与相关工作的对比
- **vs NLL / β-NLL (aleatoric uncertainty)**：这些方法将问题建模为异方差高斯噪声，通过预测方差来逆加权。但实验证明这种简单的联合优化反而损害了配准性能。AdaCS 将此建模为"是否存在对应关系"的二值化问题而非噪声分布估计，加上交替优化策略，更为有效
- **vs AdaReg / AdaFrame (adaptive weighting)**：这些方法基于残差统计量（如局部/全局残差比、z-score）计算自适应权重，是纯数学公式驱动的。AdaCS 用学习型网络替代了手工统计公式，表达能力更强，且通过 warm-up 策略避免了早期权重不准的问题
- **vs Voxelmorph / Transmorph / Diffusemorph (base models)**：AdaCS 不改变这些模型本身的架构，仅通过训练策略改善，是正交且互补的改进

## 启发与关联
- 对应关系评分的思想可以推广到其他依赖重建损失的无监督学习任务（光流估计、深度估计、点云配准等）
- 训练时用额外网络辅助、推理时丢弃的设计模式在其他领域也有价值（类似 knowledge distillation 的 teacher-student 思路，但更轻量）
- 动量引导权重调度是一个通用的训练 trick，可迁移到其他需要渐进正则化的场景

## 评分
- 新颖性: ⭐⭐⭐⭐ 将对应关系评分作为独立模块引入配准训练是新视角，但本质仍是自适应加权
- 实验充分度: ⭐⭐⭐⭐ 三个架构×三个数据集+丰富消融+统计检验，但缺少腹部/肺部等非心脏数据
- 写作质量: ⭐⭐⭐⭐⭐ 问题动机清晰，数学推导完整，图表直观展示了评分图的效果
- 价值: ⭐⭐⭐⭐ 即插即用+推理零开销的设计实用性强，但绝对提升幅度有限（心脏数据上 1-2% DSC）

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] Unsupervised Multi-modal Medical Image Registration via Invertible Translation](unsupervised_multi-modal_medical_image_registration_via_invertible_translation.md)
- [\[ECCV 2024\] NePhi: Neural Deformation Fields for Approximately Diffeomorphic Medical Image Registration](textttnephi_neural_deformation_fields_for_approximately_diff.md)
- [\[ECCV 2024\] I-MedSAM: Implicit Medical Image Segmentation with Segment Anything](i-medsam_implicit_medical_image_segmentation_with_segment_anything.md)
- [\[ECCV 2024\] Alternate Diverse Teaching for Semi-supervised Medical Image Segmentation](alternate_diverse_teaching_for_semi-supervised_medical_image_segmentation.md)
- [\[CVPR 2025\] SACB-Net: Spatial-Awareness Convolutions for Medical Image Registration](../../CVPR2025/medical_imaging/sacb-net_spatial-awareness_convolutions_for_medical_image_registration.md)

</div>

<!-- RELATED:END -->
