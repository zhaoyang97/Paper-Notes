---
title: >-
  [论文解读] A New Dataset and Framework for Real-World Blurred Images Super-Resolution
description: >-
  [ECCV 2024][图像恢复][盲超分辨率] 针对现有盲超分方法在处理含模糊（散焦/运动模糊）图像时过度纹理化、破坏模糊区域感知质量的问题，构建了包含近3000张模糊图像的ReBlurSR数据集，并提出PBaSR框架，通过双分支解耦训练（CDM）和基于权重插值的跨分支融合（CFM），在不增加任何推理开销的前提下，同时提升模糊图像和普通图像的超分效果，LPIPS提升0.02~0.10。
tags:
  - "ECCV 2024"
  - "图像恢复"
  - "盲超分辨率"
  - "模糊图像"
  - "数据集"
  - "双分支解耦"
  - "权重插值融合"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/image_restoration/a_new_dataset_and_framework_for_real-world_blurred_images_super-resolution/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/image_restoration/a_new_dataset_and_framework_for_real-world_blurred_images_super-resolution/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A New Dataset and Framework for Real-World Blurred Images Super-Resolution

**会议**: ECCV 2024  
**arXiv**: [2407.14880](https://arxiv.org/abs/2407.14880)  
**代码**: [https://github.com/Imalne/PBaSR](https://github.com/Imalne/PBaSR)  
**领域**: 图像恢复 / 超分辨率  
**关键词**: 盲超分辨率, 模糊图像, 数据集, 双分支解耦, 权重插值融合  
**网页版**: [https://papernotes.org/ECCV2024/image_restoration/a_new_dataset_and_framework_for_real-world_blurred_images_super-resolution/](https://papernotes.org/ECCV2024/image_restoration/a_new_dataset_and_framework_for_real-world_blurred_images_super-resolution/)  

## 一句话总结

针对现有盲超分方法在处理含模糊（散焦/运动模糊）图像时过度纹理化、破坏模糊区域感知质量的问题，构建了包含近3000张模糊图像的ReBlurSR数据集，并提出PBaSR框架，通过双分支解耦训练（CDM）和基于权重插值的跨分支融合（CFM），在不增加任何推理开销的前提下，同时提升模糊图像和普通图像的超分效果，LPIPS提升0.02~0.10。

## 背景与动机

盲图像超分辨率（BSR）在普通图像上已取得显著进展，但一个被忽视的问题是：现实图像中大量存在**有意为之的模糊**（如浅景深的散焦虚化用于突出前景，长曝光的运动模糊营造动感等），这些模糊在超分过程中应被保留而非消除。然而现有方法将所有区域一视同仁地增强纹理，导致模糊区域出现伪影、过度锐化和不自然的纹理生成。作者在DIV2K-Val上的统计显示，超过20%的样本含有明显模糊，且多种SOTA方法在这些样本上LPIPS下降0.01~0.06。现有数据集和方法都没有专门针对"保留模糊"这一需求做设计。

## 核心问题

如何让盲超分模型在提升清晰区域纹理质量的同时，自适应地保留模糊区域的视觉感知特性？核心挑战在于：模糊数据和普通数据在训练过程中存在冲突——增加一类数据的比例会损害另一类的性能（实验证明两类数据的LPIPS呈负相关振荡），且传统GAN判别器对模糊区域置信度低、判别能力不足。

## 方法详解

### 整体框架

PBaSR是一个即插即用的训练框架，可应用于任意现有BSR模型（如Real-ESRGAN、FeMaSR、SRFormer）。输入是低分辨率图像，输出是4倍超分图像。训练时维护两个完全相同架构的分支（通用分支处理普通图像，模糊分支处理模糊图像），训练过程中通过CDM独立优化并通过CFM定期交换信息。推理时将两个分支的权重等权平均为单个模型，因此**零额外推理开销**。

### 关键设计

1. **ReBlurSR数据集**: 2931张高质量模糊图像（2811训练+120测试），来源包括：(1) 从CUHK/EBD等模糊检测数据集选取849张带人工标注模糊图的样本；(2) 用D-DFFNet对DIV2K/Flickr2K/DIV8K做模糊检测，筛选+人工校正得到1362张；(3) 用Stable Diffusion+GPT-3.5合成601张。数据集按模糊类型（散焦/运动）、模糊面积（小/中/大）和模糊强度（轻/中/重）做了精细划分。每张图配有模糊区域mask。

2. **Cross Disentanglement Module (CDM)**: 双分支并行架构，通用分支用标准训练策略处理普通数据，模糊分支专门训练模糊数据。关键在于模糊分支的判别器引入了**条件对抗损失**：将模糊map与图像拼接后送入判别器做条件判别，使判别器能区分模糊区域和清晰区域各自的优化目标。实验表明，加入模糊条件后，模糊区域的判别器损失降低约0.17，LPIPS提升0.022。

3. **Cross Fusion Module (CFM)**: 解决"分支独立训练后简单平均权重效果不好"的问题。训练过程中每隔k次迭代，对两个分支的权重做自适应插值交换。插值系数 $\lambda$ 由基础值 $\lambda_0$ 和两分支权重的余弦相似度动态调节：权重越相似插值越强，权重差异大时插值更保守。这保证了两分支的权重距离始终维持在可融合范围内，最终推理时等权平均即可获得双赢效果。

### 损失函数 / 训练策略

- **通用分支**: 沿用原始BSR方法的标准损失（感知损失+GAN损失等）
- **模糊分支**: 在GAN损失中引入模糊map作为条件输入：$L_{D_B} = \frac{1}{WHC}\sum(1-D_B(I_{HR}^B|M)) + (1+D_B(I_{SR}^B|M))$
- **CFM参数**: $\lambda_0=0.99$，通信频率 $k=20$，总训练200k迭代
- 推理融合: $W_{PBaSR} = W_G/2 + W_B/2$
- 训练在两张NVIDIA V100上完成，batch size 16，patch size 256，Adam优化器，学习率 $1\times10^{-4}$

## 实验关键数据

| 数据集 | 指标 | PBaSR_FeMaSR | 之前SOTA (HAT) | 提升 |
|--------|------|------|----------|------|
| ReBlurSR-Test (散焦) | LPIPS↓ | **0.3564** | 0.3924 | -0.036 |
| ReBlurSR-Test (运动) | LPIPS↓ | **0.3624** | 0.3856 | -0.023 |
| 通用6个基准 (平均) | LPIPS↓ | 0.3912 | 0.4850 | -0.094 |
| ReBlurSR-Test (散焦) | DISTS↓ | **0.1733** | 0.2502 | -0.077 |
| ReBlurSR-Test (运动) | DISTS↓ | **0.1771** | 0.2250 | -0.048 |

PBaSR在三种不同架构（CNN: Real-ESRGAN, VQVAE: FeMaSR, Transformer: SRFormer）上均有效：

| 方法 | 架构 | Defocus LPIPS | Motion LPIPS | General LPIPS |
|------|------|------|------|------|
| Real-ESRGAN+PBaSR | CNN | 0.3986 (↓0.021) | 0.3791 (↓0.031) | 0.4390 (↓0.035) |
| FeMaSR+PBaSR | VQVAE | 0.3564 (↓0.047) | 0.3663 (↓0.092) | 0.3826 (↓0.002) |
| SRFormer+PBaSR | Transformer | 0.3740 (↓0.023) | 0.3887 (↓0.026) | 0.3892 (↓0.028) |

### 消融实验要点

- **模糊数据可扩展性**: 逐步添加散焦和运动模糊训练数据，各类模糊测试性能稳定提升且不会相互干扰，证明框架的可扩展性。
- **CFM通信频率k**: k=20为最优。k=1（过于频繁）或k=100（过于稀疏）都会使LPIPS下降0.005~0.01。
- **CFM插值比例λ₀**: λ₀∈[0.9, 0.99]时性能稳定。λ₀=1（无通信）或λ₀=0（完全替换）均损害性能。
- **不用CFM直接均值平均**: 两个独立训练分支直接weight average效果与统一训练baseline持平，佐证了CFM在训练中维持权重可融合距离的必要性。
- **vs GAN伪影修正方法（LDL/DeSRA）**: PBaSR在模糊数据上LPIPS比DeSRA好0.007~0.02，且通用数据也更优。
- **vs 特征蒸馏/Teacher-Student融合**: CFM比这两种策略LPIPS好0.006~0.008，且无需额外反向传播。

## 亮点

- **问题洞察独到**: 发现现有BSR方法忽视了有意模糊的保留问题，且用量化实验（DIV2K-Val的20%+ blur样本、LPIPS负相关振荡）清晰论证了这一gap，非常有说服力。
- **零推理开销的设计哲学**: CDM+CFM的组合使得训练时双分支各自学习、推理时等权融合为单模型，不增加任何部署成本。这种设计思路可以迁移到任何"多域数据冲突"的场景。
- **权重插值做跨域通信**: CFM用自适应权重插值代替特征蒸馏/teacher-student等复杂方法，简单高效且效果更好。本质上是**模型融合（model merging/model souping）**思想在训练循环中的应用。
- **框架通用性强**: 成功应用于CNN、VQVAE、Transformer三种架构，且代码已开源。

## 局限与展望

- **模糊map依赖**: 训练需要模糊区域mask（人工或自动检测），自动检测的精度直接影响训练效果，且推理时不需要mask意味着模型只能隐式学习模糊感知。
- **仅限x4超分**: 论文所有实验均为4倍放大，未验证其他尺度。
- **模糊类型有限**: 仅覆盖散焦和运动模糊，未涉及其他类型如高斯模糊、镜头像差等。
- **感知指标为主**: 虽然文中解释了PSNR/SSIM对平滑区域不敏感的原因，但在某些场景下用户可能仍关注失真指标。
- **可探索方向**: (1) 将CDM/CFM思路推广到更多退化类型的SR任务（如雨天/雾天+SR）；(2) 用模糊感知prompt替代模糊map做条件；(3) 与扩散模型结合。

## 与相关工作的对比

- **vs CAL-GAN**: CAL-GAN虽然在模糊区域保留较好，但清晰区域纹理过度平滑、细节丢失。PBaSR在两种区域都表现更好。
- **vs Real-ESRGAN/SwinIR/HAT等通用BSR**: 这些方法对模糊区域普遍过度增强，产生伪纹理和锐化伪影。PBaSR通过解耦学习避免了这一问题。
- **vs GAN伪影修正方法（LDL/DeSRA）**: 这些方法关注合成纹理的自然度修正，但不理解模糊区域本身不需纹理增强的语义。PBaSR从数据分布解耦的角度更根本地解决问题。

## 启发与关联

- **模型融合/权重插值**思路可以推广：任何存在域冲突的训练任务（如多任务学习、多域适应）都可以尝试独立训练+定期权重插值+最终融合的方案。
- **条件判别器**引入先验mask的做法与分割/检测任务中的注意力引导类似，可迁移到其他需要区域感知的生成任务。
- 与deblurring文献（如ICCV 2025的RGS方法）形成互补：RGS关注"去除"不想要的模糊，本文关注"保留"有意的模糊——两者都指出了对模糊需要更精细化的处理。

## 评分

- 新颖性: ⭐⭐⭐⭐ 问题角度新颖（保留模糊而非去除），CDM+CFM组合设计合理且有效，但各技术组件本身不算全新
- 实验充分度: ⭐⭐⭐⭐⭐ 三种架构验证、多指标评估、丰富消融（数据扩展性/通信频率/融合比例/对比蒸馏等）、与GAC方法对比
- 写作质量: ⭐⭐⭐⭐ 动机论证扎实有数据支撑，流程清晰，但部分公式符号较多
- 价值: ⭐⭐⭐⭐ 数据集+框架双贡献，框架即插即用且开源，但应用场景相对垂直

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] Pairwise Distance Distillation for Unsupervised Real-World Image Super-Resolution](pairwise_distance_distillation_for_unsupervised_real-world_image_super-resolutio.md)
- [\[CVPR 2026\] Toward Real-world Infrared Image Super-Resolution: A Unified Autoregressive Framework and Benchmark Dataset](../../CVPR2026/image_restoration/real_iisr_infrared_image_super_resolution_autoregressive.md)
- [\[ECCV 2024\] Spatially-Variant Degradation Model for Dataset-free Super-resolution](spatially-variant_degradation_model_for_dataset-free_super-resolution.md)
- [\[ECCV 2024\] Raindrop Clarity: A Dual-Focused Dataset for Day and Night Raindrop Removal](raindrop_clarity_a_dual-focused_dataset_for_day_and_night_raindrop_removal.md)
- [\[ECCV 2024\] Towards Real-world Event-guided Low-light Video Enhancement and Deblurring](towards_real-world_event-guided_low-light_video_enhancement_and_deblurring.md)

</div>

<!-- RELATED:END -->
