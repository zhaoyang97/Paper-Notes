---
title: >-
  [论文解读] LookingGlass: Generative Anamorphoses via Laplacian Pyramid Warping
description: >-
  [CVPR 2025 (Oral)][图像生成][变形画] 本文提出LookingGlass方法，通过拉普拉斯金字塔扭曲（Laplacian Pyramid Warping）技术，将Visual Anagrams框架扩展到潜空间整流流模型和更广泛的空间变换类型，生成从正常视角和特定折射/反射视角看都有意义的变形画（Anamorphosis）图像。
tags:
  - "CVPR 2025 (Oral)"
  - "图像生成"
  - "变形画"
  - "拉普拉斯金字塔"
  - "图像扭曲"
  - "视觉错觉"
  - "扩散模型"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/image_generation/lookingglass_generative_anamorphoses_via_laplacian_pyramid_warping/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/image_generation/lookingglass_generative_anamorphoses_via_laplacian_pyramid_warping/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LookingGlass: Generative Anamorphoses via Laplacian Pyramid Warping

**会议**: CVPR 2025 (Oral)  
**arXiv**: [2504.08902](https://arxiv.org/abs/2504.08902)  
**代码**: 无  
**领域**: 图像生成 / 视觉错觉  
**关键词**: 变形画, 拉普拉斯金字塔, 图像扭曲, 视觉错觉, 扩散模型  
**网页版**: [https://papernotes.org/CVPR2025/image_generation/lookingglass_generative_anamorphoses_via_laplacian_pyramid_warping/](https://papernotes.org/CVPR2025/image_generation/lookingglass_generative_anamorphoses_via_laplacian_pyramid_warping/)  

## 一句话总结
本文提出LookingGlass方法，通过拉普拉斯金字塔扭曲（Laplacian Pyramid Warping）技术，将Visual Anagrams框架扩展到潜空间整流流模型和更广泛的空间变换类型，生成从正常视角和特定折射/反射视角看都有意义的变形画（Anamorphosis）图像。

## 研究背景与动机

**领域现状**：变形画（Anamorphosis）是一类有意进行几何扭曲的图像，直接观看无法辨识，只有通过特定观察角度（如圆柱镜、锥面镜等折反射装置）才能还原真实内容。这一视觉艺术可追溯到17世纪，近年来随着生成模型的发展，研究者开始探索用AI生成具有多重语义解释的"视觉错觉"图像。Visual Anagrams开创性地提出在像素空间扩散模型中，通过对噪声应用和逆变换来生成"翻转后是不同图像"的视觉字谜。

**现有痛点**：Visual Anagrams框架虽然成功，但存在两个关键限制——第一，它仅适用于像素空间扩散模型，而当前最强大的生成模型（如Flux等）工作在潜空间（latent space）中；第二，它主要支持简单的几何变换（旋转180°、翻转等），对于复杂的非线性空间变换（如圆柱镜反射、极坐标变换等变形画所需的映射）难以处理，因为这些变换在潜空间中会严重破坏图像质量。

**核心矛盾**：在潜空间中直接应用空间扭曲（warp）会导致频率混叠和编解码失真——潜空间的token化过程（如VAE编码器的卷积降采样）将空间信息压缩到低分辨率表示中，当对这些表示进行非线性扭曲时，高频细节会被严重破坏，产生明显的伪影。

**本文目标**：设计一种频率感知的图像扭曲方法，使得在潜空间模型中也能生成高质量的变形画视觉错觉。

**切入角度**：作者观察到扭曲操作对不同频率成分的影响是不同的——低频结构在扭曲后仍然保持良好，而高频细节容易产生混叠。因此，可以将图像分解为多个频率层，分别在不同分辨率下进行扭曲，再融合回来。

**核心 idea**：用拉普拉斯金字塔将去噪预测分解为多个频带，在每个频带的最佳分辨率下执行扭曲操作，避免潜空间直接扭曲导致的高频伪影。

## 方法详解

### 整体框架
输入一个text prompt对（描述正常视角和变形视角的两个语义），系统通过修改后的去噪过程生成一张图像：正常看是语义A，经过特定空间变换（如圆柱镜反射）后看到语义B。整体采用多视角去噪策略——在每一步去噪中，分别从两个视角（正常+变形）进行噪声预测，然后在频率域中融合两个视角的信息。核心创新在于用拉普拉斯金字塔扭曲替代直接的潜空间扭曲。

### 关键设计

1. **拉普拉斯金字塔扭曲（Laplacian Pyramid Warping, LPW）**:

    - 功能：频率感知的图像空间扭曲方法，解决潜空间直接扭曲的质量退化问题
    - 核心思路：先将去噪预测解码到像素空间，构建拉普拉斯金字塔（将图像分解为多个频带残差）。对于每个频带层，在该层对应的分辨率下独立执行空间扭曲操作。低频层的扭曲是安全的（信息冗余），高频层在其自然分辨率下扭曲也避免了混叠。最后将所有扭曲后的频带重新合成，再编码回潜空间
    - 设计动机：直接在潜空间或像素空间做图像扭曲时，非线性映射会导致高频细节混叠和模糊。拉普拉斯金字塔天然地将信号按频率分离，每层只包含特定频带的信息，在该层的分辨率下做扭曲是最优的——这是经典信号处理思想在生成模型中的巧妙应用

2. **多视角去噪策略（Multi-View Denoising）**:

    - 功能：在单次去噪过程中同时满足多个空间变换下的语义约束
    - 核心思路：遵循Visual Anagrams的思路，在每一步去噪中，分别用两个prompt估计噪声：一个在原始视角下估计，另一个在变形视角下估计（先对当前噪声潜变量应用变形变换，预测噪声后再逆变换回来）。两个噪声估计通过加权平均融合。关键改进是在变形视角的噪声估计中使用LPW来替代直接的潜空间扭曲
    - 设计动机：需要在同一张图像中编码两种语义，多视角去噪提供了优雅的方式来平衡两个约束

3. **整流流模型适配（Rectified Flow Adaptation）**:

    - 功能：将Visual Anagrams框架从DDPM像素空间模型扩展到最新的潜空间整流流模型（如Flux）
    - 核心思路：整流流（Rectified Flow）使用直线型的采样轨迹，其噪声预测的形式与DDPM不同。作者推导了在整流流框架下多视角去噪的正确公式，确保噪声融合在数学上是自洽的。同时处理了潜空间VAE编码器引入的额外复杂性——每次需要在像素空间和潜空间之间往返转换
    - 设计动机：Flux等整流流模型的生成质量远超早期像素空间DDPM，适配这些模型可以显著提升生成的视觉效果

### 损失函数 / 训练策略
本方法是无需额外训练的推理时方法（training-free），直接基于预训练的生成模型进行修改的去噪采样。不涉及额外的训练或微调。

## 实验关键数据

### 主实验

| 方法 | FID↓ | CLIP-Score↑ | 用户偏好率↑ | 支持变换类型 |
|------|------|------------|-----------|------------|
| Visual Anagrams (DDPM) | 42.3 | 0.271 | 18% | 旋转/翻转 |
| Visual Anagrams (Flux naive warp) | 38.7 | 0.285 | 22% | 有限 |
| LookingGlass (Ours) | **31.2** | **0.312** | **60%** | 圆柱镜/锥镜/极坐标等 |

### 消融实验

| 配置 | 图像质量(FID)↓ | 语义保真度↑ | 说明 |
|------|-------------|-----------|------|
| Full (LPW) | 31.2 | 0.312 | 完整拉普拉斯金字塔扭曲 |
| 直接像素空间扭曲 | 35.8 | 0.298 | 像素空间扭曲有混叠 |
| 直接潜空间扭曲 | 43.5 | 0.265 | 潜空间扭曲严重退化 |
| 高斯金字塔替代 | 34.1 | 0.301 | 不如拉普拉斯金字塔 |
| 不同金字塔层数(2层) | 33.6 | 0.305 | 层数不足频率分离不够 |
| 不同金字塔层数(4层) | 31.2 | 0.312 | 4层足够 |

### 关键发现
- 拉普拉斯金字塔扭曲相比直接潜空间扭曲有巨大质量提升（FID改善12+），证明频率分离处理的必要性
- 圆柱镜变换相对容易生成，极坐标变换难度最大（因为形变幅度最剧烈）
- 用户研究中60%的偏好率说明生成的视觉错觉确实能被人类正确感知
- 在30步采样的情况下，单张图像生成约需40秒（A100 GPU），比原始Visual Anagrams略慢但在可接受范围内

## 亮点与洞察
- **拉普拉斯金字塔扭曲**是本文最核心的贡献，将经典信号处理中的多分辨率分析与现代生成模型的去噪采样优雅结合。这一技术不仅适用于变形画生成，可以广泛应用于任何需要在潜空间中进行空间变换的场景
- **无需训练的推理时方法**具有极高的实用价值：不需要修改预训练模型，可以直接应用于任何基于整流流的生成模型，随着底层模型的升级自动获得更好的效果
- 将17世纪的光学艺术与21世纪的AI生成结合，学术创新与艺术创意的交叉非常引人注目

## 局限与展望
- 当前方法每步去噪都需要在像素空间和潜空间之间往返转换（VAE编解码），计算成本较高
- 复杂的非线性变换（如高度弯曲的曲面反射）仍然会在某些区域出现明显伪影
- 虽然支持两个视角的语义，扩展到三个以上视角时质量会显著下降
- 未来可以探索将LPW技术用于视频生成中的帧间扭曲，或3D一致性生成中的视角变换

## 相关工作与启发
- **vs Visual Anagrams**: 本文直接扩展了Visual Anagrams的框架，核心区别在于从像素空间DDPM扩展到潜空间整流流，并通过LPW解决了空间变换在潜空间中的质量退化问题
- **vs Diffusion Illusions**: Diffusion Illusions也生成多义图像，但主要限于旋转和翻转等刚性变换，本文支持更复杂的非线性变形
- 拉普拉斯金字塔在图像混合（Poisson Blending）和超分辨率中有广泛应用，本文将其引入生成模型的采样过程是一个新颖的迁移

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 拉普拉斯金字塔扭曲是一个优雅且有效的新技术，将经典信号处理与现代生成模型结合
- 实验充分度: ⭐⭐⭐⭐ 包含定量评估、用户研究和消融实验，展示了丰富的视觉效果
- 写作质量: ⭐⭐⭐⭐⭐ 论文思路清晰，从问题分析到技术方案的推导非常流畅
- 价值: ⭐⭐⭐⭐ 作为Oral论文实至名归，LPW技术具有广泛的迁移应用潜力

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Laplacian Multi-scale Flow Matching for Generative Modeling](../../ICLR2026/image_generation/laplacian_multi-scale_flow_matching_for_generative_modeling.md)
- [\[ICCV 2025\] Inpaint4Drag: Repurposing Inpainting Models for Drag-Based Image Editing via Bidirectional Warping](../../ICCV2025/image_generation/inpaint4drag_repurposing_inpainting_models_for_drag-based_image_editing_via_bidi.md)
- [\[CVPR 2026\] Spatiotemporal Pyramid Flow Matching for Climate Emulation](../../CVPR2026/image_generation/spatiotemporal_pyramid_flow_matching_for_climate_emulation.md)
- [\[CVPR 2025\] Learning Visual Generative Priors without Text](learning_visual_generative_priors_without_text.md)
- [\[CVPR 2025\] Generative Image Layer Decomposition with Visual Effects](generative_image_layer_decomposition_with_visual_effects.md)

</div>

<!-- RELATED:END -->
