---
title: >-
  [论文解读] Reference-Based 3D-Aware Image Editing with Triplanes
description: >-
  [CVPR 2025 (Highlight)][3D视觉][三平面表示] 基于 EG3D 的三平面（triplane）表示空间，提出集成编码器、自动定位、空间解耦和融合学习四个模块的参考图像引导 3D 感知编辑框架，在人脸、360度头部、动物、卡通、全身服装等多种领域实现了超越现有 2D/3D GAN 和扩散方法的编辑效果。
tags:
  - "CVPR 2025 (Highlight)"
  - "图像生成"
  - "三平面表示"
  - "参考图像编辑"
  - "3D感知"
  - "EG3D"
  - "空间解耦"
  - "融合学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/image_generation/reference-based_3d-aware_image_editing_with_triplanes/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/image_generation/reference-based_3d-aware_image_editing_with_triplanes/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Reference-Based 3D-Aware Image Editing with Triplanes

**会议**: CVPR 2025 (Highlight)  
**arXiv**: [2404.03632](https://arxiv.org/abs/2404.03632)  
**代码**: 无（待公开）  
**领域**: 图像生成  
**关键词**: 三平面表示, 参考图像编辑, 3D感知, EG3D, 空间解耦, 融合学习  
**网页版**: [https://papernotes.org/CVPR2025/image_generation/reference-based_3d-aware_image_editing_with_triplanes/](https://papernotes.org/CVPR2025/image_generation/reference-based_3d-aware_image_editing_with_triplanes/)  

## 一句话总结

基于 EG3D 的三平面（triplane）表示空间，提出集成编码器、自动定位、空间解耦和融合学习四个模块的参考图像引导 3D 感知编辑框架，在人脸、360度头部、动物、卡通、全身服装等多种领域实现了超越现有 2D/3D GAN 和扩散方法的编辑效果。

## 研究背景与动机

**领域现状**：GAN 已成为高质量图像生成和编辑的强大工具，通过操纵其潜空间可实现各种编辑效果。3D 感知 GAN 如 EG3D 引入了高效的三平面架构，能够从单张图像重建 3D 几何。然而，现有工作大多关注文本引导或潜方向引导的编辑，参考图像引导的 3D 感知编辑缺乏系统性框架。

**现有痛点**：(1) 文本引导编辑（如 InstructPix2Pix）在精确控制局部属性变化方面能力有限；(2) 潜方向编辑（如 InterfaceGAN）只能沿预定义的语义轴变化，无法实现任意参考图像的属性迁移；(3) 现有 2D 编辑方法缺乏 3D 一致性，编辑后从不同视角观察会出现不一致；(4) 缺少一个统一框架能够处理不同类型的参考图像编辑（如换发型、改表情、变装等）。

**核心矛盾**：参考图像引导编辑需要精确定位"编辑什么"和"编辑成什么样"，同时保持未编辑区域完全不变且 3D 一致——这在 2D 潜空间中很难做到，因为属性之间高度纠缠。

**本文目标**：设计一个基于三平面空间的统一参考图像编辑框架，实现精确、3D 一致、多领域的参考图像引导编辑。

**切入角度**：三平面表示天然具有空间解耦特性——XY、XZ、YZ 三个平面分别对应不同的空间维度，这为局部编辑提供了天然的空间分离基础。

**核心 idea**：在三平面空间中进行参考图像特征的自动定位和空间解耦编辑——找到源图像和参考图像在三平面上的对应区域，解耦需要编辑的空间区域，然后通过融合学习将参考属性无缝融入源图像的三平面表示。

## 方法详解

### 整体框架

给定源图像和参考图像，框架分四步工作：(1) 编码器将两张图像分别映射到 EG3D 的三平面空间；(2) 自动定位模块找到需要编辑的三平面区域；(3) 空间解耦模块分离编辑区域和保持区域；(4) 融合学习模块将参考图像的目标属性融合到源图像的三平面表示中。最后通过 EG3D 的神经渲染器生成编辑后的 3D 感知图像。

### 关键设计

1. **三平面编码器（Triplane Encoder）**:

    - 功能：将真实图像映射到 EG3D 的三平面潜空间
    - 核心思路：使用预训练的 EG3D 生成器，通过 GAN inversion 技术将源图像和参考图像分别编码为三平面特征。三平面表示 $T \in \mathbb{R}^{3 \times H \times W \times C}$ 包含三个正交平面（XY、XZ、YZ），每个平面编码了对应空间维度的特征信息。编码器需要保证重建质量，同时保持三平面特征空间的语义结构
    - 设计动机：三平面空间相比传统 W+ 潜空间具有更好的空间解耦特性，是实现精确局部编辑的关键

2. **自动定位与空间解耦（Automatic Localization & Spatial Disentanglement）**:

    - 功能：自动识别源图像和参考图像之间的对应编辑区域，并在三平面特征中分离编辑区域和保持区域
    - 核心思路：通过比较源图像和参考图像在三平面上的特征差异，自动定位需要编辑的空间区域。利用三平面的空间结构，对 XY、XZ、YZ 三个平面分别进行区域分割——在 XY 平面上定位正面区域，XZ 和 YZ 平面提供侧面和深度信息。解耦后，编辑区域的三平面特征来自参考图像，保持区域来自源图像
    - 设计动机：手动指定编辑区域费时且不准确。三平面的三个正交平面提供了天然的多视角空间分割基础，使得自动定位变得可行

3. **融合学习（Fusion Learning）**:

    - 功能：将参考图像的目标属性特征无缝融合到源图像的三平面表示中
    - 核心思路：不是简单的特征拼接或替换，而是通过学习一个融合网络来处理编辑区域和保持区域的边界过渡。融合网络在三平面空间中学习：(a) 哪些特征通道需要从参考图像迁移；(b) 如何平滑过渡以避免编辑边界的伪影；(c) 如何保持三个平面之间的一致性。最终的融合三平面送入 EG3D 渲染器生成编辑图像
    - 设计动机：简单拼接会在边界产生伪影，且三平面之间可能不一致。融合学习确保编辑结果自然且 3D 一致

### 损失函数 / 训练策略

训练使用多种损失函数的组合：(1) 重建损失确保编码器质量；(2) 感知损失（LPIPS）保证视觉质量；(3) 身份保持损失确保非编辑区域不变；(4) 对抗损失维持生成图像的真实性。训练 策略上采用渐进式训练，先训练编码器，再训练定位和融合模块。

## 实验关键数据

### 主实验：多领域参考图像编辑质量对比

| 方法 | 类型 | FID ↓ | ID 保持 ↑ | 编辑精度 ↑ | 3D一致性 |
|------|------|-------|----------|----------|---------|
| InterfaceGAN | GAN/潜方向 | 较高 | 中等 | 低 | 有 |
| StyleCLIP | GAN/文本 | 中等 | 中等 | 中等 | 无 |
| InstructPix2Pix | 扩散/文本 | 中等 | 较高 | 中等 | 无 |
| 3D-aware Diffusion | 扩散/3D | 较高 | 较高 | 中等 | 有 |
| **Ours** | **GAN/参考图像** | **最低** | **最高** | **最高** | **有** |

### 消融实验：各模块贡献

| 配置 | FID ↓ | ID 保持 | 编辑质量 | 说明 |
|------|-------|--------|---------|------|
| 仅编码器 + 直接替换 | 较高 | 低 | 低 | 无解耦导致全局变化 |
| + 自动定位 | 中等 | 中等 | 中等 | 编辑区域更精确 |
| + 空间解耦 | 低 | 高 | 较高 | 编辑-保持区域分离 |
| **+ 融合学习（完整模型）** | **最低** | **最高** | **最高** | 边界自然且 3D 一致 |

### 关键发现

- 三平面空间比传统 W+ 潜空间更适合局部编辑，空间解耦能力是关键优势
- 方法在 6 个不同领域（人脸、360度头部、动物脸、卡通、全身服装、类无关样本）上均有效，证明了框架的通用性
- 融合学习模块对边界质量至关重要——去掉后编辑边界出现明显伪影
- 自动定位模块免去了手动标注编辑区域的需要，大幅提升了实用性
- 在 3D 一致性方面显著优于 2D 编辑方法，编辑后从不同视角观察结果一致

## 亮点与洞察

- **三平面空间的编辑潜力**：首次系统性探索了 EG3D 三平面空间在参考图像编辑中的应用。三平面的三个正交平面提供了天然的空间解耦基础，这一洞察可以推广到其他基于三平面的 3D 生成模型
- **统一多领域框架**：一个框架覆盖了人脸编辑、动物编辑、服装编辑等多种场景，不需要针对每个领域单独训练模型
- **3D 一致的参考编辑**：在三平面空间而非 2D 潜空间中进行编辑，天然保证了多视角的 3D 一致性，这是 2D 编辑方法无法实现的

## 局限与展望

- 依赖 EG3D 的生成质量和域覆盖范围，对 EG3D 未覆盖的场景类型可能效果有限
- GAN inversion 的重建精度是瓶颈——如果编码器无法精确重建源图像，编辑结果也会受到影响
- 生成分辨率受限于 EG3D 的输出分辨率（通常 512×512），无法直接应用到高分辨率场景
- 与最新的 3D-aware diffusion 方法（如 Zero-1-to-3、Wonder3D）的对比有限
- 未探索视频编辑场景下的时序一致性问题

## 相关工作与启发

- **vs EG3D**: EG3D 是生成模型，本文基于其三平面空间开发了编辑能力
- **vs InterfaceGAN/StyleCLIP**: 潜方向/文本引导编辑灵活性不如参考图像引导，且缺乏精确的局部控制
- **vs InstructPix2Pix/ControlNet**: 扩散模型编辑方法在 2D 上表现好，但缺乏 3D 一致性
- **vs PTI/HyperStyle**: 同属 GAN inversion 编辑，但本文在三平面空间操作实现了更好的空间解耦
- 三平面空间编辑的思路可以推广到基于 3DGS 或 NeRF 的新一代 3D 生成模型

## 评分

- 新颖性: ⭐⭐⭐⭐ 首次系统性利用三平面空间进行参考图像编辑，空间解耦思路新颖
- 实验充分度: ⭐⭐⭐⭐ 多领域验证全面，定性定量对比充分
- 写作质量: ⭐⭐⭐⭐ 框架描述清晰，各模块设计动机明确
- 价值: ⭐⭐⭐⭐ 为 3D 感知参考图像编辑提供了实用框架，CVPR Highlight 实至名归

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] GeoComplete: Geometry-Aware Diffusion for Reference-Driven Image Completion](../../NeurIPS2025/image_restoration/geocomplete_geometry-aware_diffusion_for_reference-driven_image_completion.md)
- [\[CVPR 2026\] ObjectMorpher: 3D-Aware Image Editing via Deformable 3DGS](../../CVPR2026/image_generation/objectmorpher_3d-aware_image_editing_via_deformable_3dgs.md)
- [\[ICML 2025\] FlowDrag: 3D-aware Drag-based Image Editing with Mesh-guided Deformation Vector Flow Fields](../../ICML2025/image_generation/flowdrag_3d-aware_drag-based_image_editing_with_mesh-guided_deformation_vector_f.md)
- [\[CVPR 2025\] Ouroboros3D: Image-to-3D Generation via 3D-aware Recursive Diffusion](../3d_generation/ouroboros3d_image-to-3d_generation_via_3d-aware_recursive_diffusion.md)
- [\[CVPR 2025\] PrEditor3D: Fast and Precise 3D Shape Editing](../3d_generation/preditor3d_fast_and_precise_3d_shape_editing.md)

</div>

<!-- RELATED:END -->
