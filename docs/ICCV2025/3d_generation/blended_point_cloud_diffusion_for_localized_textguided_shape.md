---
title: >-
  [论文解读] Blended Point Cloud Diffusion for Localized Text-guided Shape Editing
description: >-
  [ICCV 2025 (Highlight)][3D视觉][点云编辑] 提出 BlendedPC，将局部文本引导的3D形状编辑重新定义为语义inpainting问题，通过在Point·E基础上训练Inpaint-E模型，并在推理时引入无需反演(inversion-free)的坐标混合(coordinate blending)机制，在保持原始形状身份的同时实现精准局部编辑，在ShapeTalk数据集上全面超越现有方法。
tags:
  - "ICCV 2025 (Highlight)"
  - "3D生成与编辑"
  - "点云编辑"
  - "文本引导3D编辑"
  - "图像修复"
  - "坐标混合"
  - "局部形状编辑"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICCV2025/3d_generation/blended_point_cloud_diffusion_for_localized_textguided_shape/)  
📖 在 [papernotes.org](https://papernotes.org/ICCV2025/3d_generation/blended_point_cloud_diffusion_for_localized_textguided_shape/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Blended Point Cloud Diffusion for Localized Text-guided Shape Editing

**会议**: ICCV 2025 (Highlight)  
**arXiv**: [2507.15399](https://arxiv.org/abs/2507.15399)  
**代码**: [https://github.com/TAU-VAILab/BlendedPC](https://github.com/TAU-VAILab/BlendedPC) (有，MIT License)  
**领域**: 3D生成与编辑  
**关键词**: 点云编辑, 文本引导3D编辑, 扩散模型inpainting, 坐标混合, 局部形状编辑  
**网页版**: [https://papernotes.org/ICCV2025/3d_generation/blended_point_cloud_diffusion_for_localized_textguided_shape/](https://papernotes.org/ICCV2025/3d_generation/blended_point_cloud_diffusion_for_localized_textguided_shape/)  

## 一句话总结

提出 BlendedPC，将局部文本引导的3D形状编辑重新定义为语义inpainting问题，通过在Point·E基础上训练Inpaint-E模型，并在推理时引入无需反演(inversion-free)的坐标混合(coordinate blending)机制，在保持原始形状身份的同时实现精准局部编辑，在ShapeTalk数据集上全面超越现有方法。

## 背景与动机

文本引导的3D形状编辑是一个快速发展的方向。现有方法（如ChangeIt3D、Spice·E）虽然能基于文本执行语义级细粒度编辑，但面临一个核心矛盾：**编辑某个局部区域时，往往无法有效保持其他区域的结构一致性**。比如想让椅子的腿变细，结果椅背也跟着变了。这是因为这些方法在全局层面操作形状，缺乏对编辑区域和保留区域的显式控制。

2D图像编辑领域已经有了成熟的局部编辑方案（如Blended Diffusion、Blended Latent Diffusion），通过inpainting范式实现了精准的区域控制。但3D点云领域尚缺乏类似的高效方案。此外，3D编辑中常用的inversion方法计算昂贵且不准确，尤其在条件模型中表现不佳。

## 核心问题

如何在3D点云上实现**精准局部编辑**——只修改文本指定的区域（如"更细的腿"），同时**完美保留**其余区域的结构，且避免使用计算昂贵的inversion？

这个问题的困难在于：(1) inpainting模型天生"看不到"被mask掉的区域，因此无法参考原始形状来做精细编辑；(2) 数据集中的文本描述往往是全局性的，编辑效果难以局部化；(3) 3D点云的inversion不像2D图像那样成熟。

## 方法详解

### 整体框架

BlendedPC 采用两阶段策略：

**训练阶段**：在Point·E基础扩散模型上，通过Cross-Entity attention（跟随Spice·E的设计）微调得到 **Inpaint-E** 模型。该模型接受三个输入——被mask的部分点云 $x_M$、文本提示 $C$、时间步 $t$——输出完整形状的去噪预测。训练时偶尔将 $x_M$ 替换为完整点云 $x$ 配合空文本 $C_0=""$，教模型学会高保真重建。

**推理阶段**：采用 **坐标混合(Coordinate Blending)** 机制。先用完整形状 + 空提示做重建去噪（从 $t=T$ 到 $t=t_r$），然后从 $t=t_r$ 开始，同时运行两个分支：(1) 重建分支（完整形状 + 空提示）; (2) inpainting分支（被mask的形状 + 编辑提示）。每步将两个分支的输出按mask混合——编辑区域取inpainting结果，其余取重建结果。

### 关键设计

1. **Inpaint-E — 基于Cross-Entity Attention的点云Inpainting模型**：在Point·E的1024点生成器上，替换self-attention为cross-entity attention（来自Spice·E），使部分点云的结构信息能通过attention传递给去噪过程。不修改4096点上采样器。被mask的点坐标设为(0,0,0)、颜色设为(1,1,1)，未mask点颜色设为(0,0,0)，以消除歧义。训练损失为 $\mathcal{L}_{Inpaint-E} = \|\varepsilon - \varepsilon_\theta(x_t, t, C, x_M)\|_2^2$。

2. **无需反演的坐标混合(Inversion-Free Coordinate Blending)**：核心创新。利用Inpaint-E的重建能力：当输入完整点云 + 空提示时，模型从任意噪声出发都能高保真重建原始形状。推理先做 $T - t_r$ 步纯重建（获得编辑区域的大致形状先验），从 $t_r$ 开始才启动inpainting分支。每步混合公式：$\hat{x}_{t-1} \leftarrow \hat{x}_{t-1} \odot M + \hat{x}_{recon,t-1} \odot (1-M)$。这完全绕过了inversion，且保证未编辑区域几乎与原始形状一致。

3. **l-ShapeTalk — 局部编辑数据构建**：ShapeTalk数据集的文本描述很多是全局性的（如"看起来更舒适"）且形状差异不局限于特定部位。作者用LLaMA 3从每条文本中提取具体部位名称（如"seat"），用PointNet在PartNet上训练的分割模型生成编辑mask，筛选出局部化的样本构建 l-ShapeTalk 子集。评估在 Chair、Table、Lamp 三个类别上进行。

### 损失函数 / 训练策略

- **损失函数**：标准去噪目标 $\mathcal{L}_{Inpaint-E} = \|\varepsilon - \varepsilon_\theta(x_t, t, C, x_M)\|_2^2$
- **重建训练增强**：训练中偶尔将 $(x_M, C)$ 替换为 $(x, C_0="")$，让模型学会在给定完整点云时做高保真重建，这是推理时坐标混合的前提
- **推理参数**：采用 Heun 采样器（Karras schedule），总步数 $T=64$，过渡时间步 $t_r=20$（经验设定，平衡身份保持与编辑灵活性）
- **两阶段生成**：基础模型生成1024点，上采样器扩到4096点（上采样器不修改）
- **后处理**：推理后用分割模型重新分割输出点云，对编辑区域外的点做最近邻替换以进一步提升身份保持

## 实验关键数据

### 主实验（l-ShapeTalk 测试集，Chair + Table + Lamp）

| 方法 | CLIP Sim↑ | CLIP Dir↓ | GD↓ | CD↓ | FPD↓ | l-GD↓ |
|------|-----------|-----------|-----|-----|------|-------|
| Changeit3D | 0.21 | 1.02 | 0.87 | 0.19 | 217.28 | 0.20 |
| Spice-E | 0.25 | 1.01 | 2.26 | 0.26 | 487.71 | 0.39 |
| **Ours** | **0.27** | **0.99** | **0.29** | **0.04** | **13.51** | **0.05** |

> 指标说明：GD = Chamfer距离（全局身份保持），l-GD = 编辑区域外Chamfer距离（局部身份保持），FPD = Fréchet点距离（结构质量），CD = 类别扭曲度（分类器置信度差异），CLIP Sim = 输出与文本的语义相似度，CLIP Dir = 编辑方向与文本方向的对齐度

### 完整ShapeTalk测试集

| 方法 | CLIP Sim↑ | CLIP Dir↓ | GD↓ | CD↓ | FPD↓ | l-GD↓ |
|------|-----------|-----------|-----|-----|------|-------|
| Changeit3D | 0.21 | 1.02 | 0.65 | 0.18 | 183.02 | 0.19 |
| Spice-E | 0.25 | 1.01 | 1.84 | 0.24 | 390.02 | 0.31 |
| **Ours** | **0.26** | **0.99** | **0.34** | **0.05** | **33.64** | **0.07** |

### 用户研究（60人，每人15题）

| 方法 | Changeit3D | Spice-E | Ours |
|------|-----------|---------|------|
| 偏好比例 | 9% | 16% | **75%** |

### 消融实验要点

| 变体 (l-ShapeTalk) | CLIP Sim↑ | CLIP Dir↓ | GD↓ | CD↓ | FPD↓ | l-GD↓ |
|-----|-----------|-----------|-----|-----|------|-------|
| Inpaint-E Only（无坐标混合） | 0.26 | 1.01 | 1.31 | 0.12 | 73.45 | 0.39 |
| $t_r=T$（每步都混合） | 0.25 | 1.01 | 0.92 | 0.13 | 102.52 | 0.14 |
| **Ours** ($t_r=20$) | **0.27** | **0.99** | **0.29** | **0.04** | **13.51** | **0.05** |

- **坐标混合是关键**：去掉坐标混合（Inpaint-E Only）后，GD从0.29升到1.31（4.5×），l-GD从0.05升至0.39（7.8×），身份保持大幅下降
- **过渡时间步 $t_r$ 很重要**：设为T（每步都混合）导致模型对编辑区域"盲目"，FPD最差（102.52 vs 13.51），且产生明显伪影，因为推理过程与训练分布偏离太大
- **$t_r=20$ 是sweet spot**：前44步纯重建建立编辑区域的先验形状，后20步做inpainting+混合，兼顾身份保持和编辑灵活性

## 亮点

- **将局部3D编辑重定义为inpainting问题**，借鉴2D Blended Diffusion的思路到3D点云，概念自然优雅
- **无需inversion的坐标混合**：通过分而治之（重建+inpainting两分支），完全绕过了3D中不可靠的inversion，仅在推理时引入，不需要额外训练
- **巧妙的重建训练trick**：训练时偶尔用完整点云+空提示替代，让模型获得重建能力，这个设计是推理时坐标混合能work的前提
- **数据构建pipeline**：LLaMA 3提取部位名→PointNet分割→构建l-ShapeTalk子集，整个pipeline可复用到其他局部编辑任务
- **FPD从217-488降到13.5，GD和l-GD降幅超75%**，定量提升显著；用户研究75%偏好也非常强

## 局限与展望

- **类别受限**：仅在Chair、Table、Lamp三个类别上训练和测试，泛化到其他类别需要更多数据和分割模型支持
- **分割依赖**：依赖预训练的PointNet分割模型获得mask，分割失败则编辑失败；PartNet的分割粒度有限
- **两步推理开销**：每个时间步需要运行模型两次（重建+inpainting），推理时间约为基础模型的2倍
- **点云表示的局限**：点云缺乏拓扑结构和纹理信息，编辑结果需要转换为mesh才能用于下游应用
- **$t_r$ 固定为20**：不同编辑任务可能需要不同的过渡时间步（大改 vs 微调），自适应选择 $t_r$ 是一个潜在改进方向
- **训练代码未开源**：截至目前仅有推理代码和模型权重（HuggingFace: noamatia/BPCDiff）

## 与相关工作的对比

| 维度 | Changeit3D | Spice·E | BlendedPC (本文) |
|------|-----------|---------|-----------------|
| 编辑范围 | 全局 | 全局 | 局部（mask控制） |
| 身份保持 | 中等 (GD=0.87) | 差 (GD=2.26) | 极好 (GD=0.29) |
| 基础模型 | 独立训练 | Point·E + CEA | Point·E + CEA + inpainting |
| 是否需要inversion | 否 | 否 | 否 |
| 数据集 | ShapeTalk | ShapeTalk | l-ShapeTalk（局部子集） |
| 编辑质量 | CLIP Sim=0.21 | CLIP Sim=0.25 | CLIP Sim=0.27 |

- vs **Changeit3D**：GD还行但编辑能力弱（CLIP Sim仅0.21），FPD高（217 vs 13.5）说明生成质量有限
- vs **Spice·E**：同一团队的前作。CLIP Sim接近（0.25 vs 0.27），但身份保持很差（GD=2.26, l-GD=0.39），全局编辑不可避免地破坏结构
- 本文继承了Spice·E的cross-entity attention设计但引入inpainting范式，加上坐标混合在推理端大幅提升了编辑质量

## 启发与关联

- **2D→3D的方法论迁移**：Blended Latent Diffusion → BlendedPC，证明2D图像编辑的成熟方案可以系统性地迁移到3D领域
- **推理时算法的威力**：不需要修改训练过程，仅在推理时引入坐标混合就能大幅提升性能，这种思路可以应用到其他条件生成任务
- **重建能力作为编辑的基础**：先教模型"重建"再做编辑，比DDIM inversion更优雅，可以推广到NeRF/3DGS编辑
- **数据构建范式**：LLM提取部位 → 分割模型生成mask 的pipeline可迁移到更多3D理解/编辑任务

## 评分

- 新颖性: ⭐⭐⭐⭐ [坐标混合idea优雅且有效，但核心思想是blended diffusion的3D版本，原理相对简单]
- 实验充分度: ⭐⭐⭐⭐ [6项指标+用户研究+消融完整，但仅3个类别且baseline仅2个]
- 写作质量: ⭐⭐⭐⭐⭐ [动机清晰、方法描述流畅、Algorithm伪代码+方法图+推理图三位一体，project page精美]
- 价值: ⭐⭐⭐⭐ [ICCV Highlight，解决了3D局部编辑的实际痛点，代码开源，定量提升非常显著]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] ShapeFusion: A 3D Diffusion Model for Localized Shape Editing](../../ECCV2024/3d_generation/shapefusion_a_3d_diffusion_model_for_localized_shape_editing.md)
- [\[ICCV 2025\] Efficient Spiking Point Mamba for Point Cloud Analysis](../3d_understanding/efficient_spiking_point_mamba_for_point_cloud_analysis.md)
- [\[ICCV 2025\] Unleashing Vecset Diffusion Model for Fast Shape Generation (FlashVDM)](unleashing_vecset_diffusion_model_for_fast_shape_generation.md)
- [\[ICCV 2025\] BUFFER-X: Towards Zero-Shot Point Cloud Registration in Diverse Scenes](../localization_slam/bufferx_towards_zeroshot_point_cloud_registration_in_diverse.md)
- [\[ICCV 2025\] 3D Mesh Editing using Masked LRMs](3d_mesh_editing_using_masked_lrms.md)

</div>

<!-- RELATED:END -->
