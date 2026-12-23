---
title: >-
  [论文解读] Improving Gaussian Splatting with Localized Points Management
description: >-
  [CVPR 2025][重建与渲染][3D高斯溅射] 本文提出局部化点管理（LPM）策略，通过多视角几何约束定位导致渲染误差的 3D 区域，在这些区域内执行针对性的点加密和不透明度重置，作为即插即用模块可提升多种 3DGS 模型的重建质量，同时保持实时渲染速度。 领域现状：3D 高斯溅射（3DGS）通过 SfM 初始化 3D…
tags:
  - "CVPR 2025"
  - "重建与渲染"
  - "3D高斯溅射"
  - "点管理"
  - "自适应密度控制"
  - "新视角合成"
  - "几何校准"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/3d_reconstruction/improving_gaussian_splatting_with_localized_points_management/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/3d_reconstruction/improving_gaussian_splatting_with_localized_points_management/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Improving Gaussian Splatting with Localized Points Management

**会议**: CVPR 2025  
**arXiv**: [2406.04251](https://arxiv.org/abs/2406.04251)  
**代码**: [https://happy-hsy.github.io/projects/LPM/](https://happy-hsy.github.io/projects/LPM/)  
**领域**: 重建与渲染  
**关键词**: 3D高斯溅射, 点管理, 自适应密度控制, 新视角合成, 几何校准  
**网页版**: [https://papernotes.org/CVPR2025/3d_reconstruction/improving_gaussian_splatting_with_localized_points_management/](https://papernotes.org/CVPR2025/3d_reconstruction/improving_gaussian_splatting_with_localized_points_management/)  

## 一句话总结

本文提出局部化点管理（LPM）策略，通过多视角几何约束定位导致渲染误差的 3D 区域，在这些区域内执行针对性的点加密和不透明度重置，作为即插即用模块可提升多种 3DGS 模型的重建质量，同时保持实时渲染速度。

## 研究背景与动机

**领域现状**：3D 高斯溅射（3DGS）通过 SfM 初始化 3D 高斯点、可微分光栅化优化实现实时高质量新视角合成。训练过程中采用自适应密度控制（ADC）管理点的分布——基于视图平均梯度阈值进行点加密（clone/split），基于不透明度阈值进行剪枝，以及定期全局重置不透明度。

**现有痛点**：ADC 存在三个关键局限——（1）全局梯度阈值无法识别所有需要加密的欠优化区域，大高斯点的平均梯度通常较低容易被忽略；（2）SfM 初始化点稀疏时，ADC 难以在缺点区域添加足够可靠的新点；（3）缺乏处理"病态点"的机制——错误的高不透明度点会遮挡有效点，导致错误的深度估计（如窗户区域的高斯点错位到前方）。

**核心矛盾**：ADC 的全局阈值策略无法适应场景几何复杂度的局部变化，且仅关注点加密（哪里需要更多点）而忽视了几何校准（哪些点出了问题）。

**本文目标** （1）如何精确定位 3D 空间中导致渲染错误的区域？（2）如何在这些区域内执行合理的点操作——既加密缺少的点，又修正有害的病态点？

**切入角度**：渲染误差图可以告诉我们 2D 图像上哪里出了问题，通过多视角几何约束（特征匹配+双锥投影求交）可以将 2D 错误回溯到导致它的 3D 区域。在定位到的区域内，可以做更有针对性的局部操作而非依赖全局阈值。

**核心 idea**：利用渲染误差图+多视角几何约束定位 3D 误差源区域，在区域内执行局部点加密和前方病态点的不透明度重置。

## 方法详解

### 整体框架

LPM 作为 3DGS 训练过程中的附加点管理模块，与原有 ADC 并行运行。Pipeline 包含三步：（1）生成当前视图的渲染误差图；（2）通过跨视角特征匹配+双锥投影求交定位 3D 误差源区域；（3）在定位的区域内执行局部点加密、前方点不透明度重置和密度自适应剪枝。整个流程不修改 3DGS 架构，可作为即插即用插件集成到任何基于 3DGS 的方法中。

### 关键设计

1. **误差贡献 3D 区域定位**:

    - 功能：将 2D 渲染误差精确回溯到 3D 空间中的源区域
    - 核心思路：分两步实现——首先通过 LightGlue 进行跨视角特征匹配，将当前视图的误差区域 $R_e$ 映射到相邻参考视图的对应区域 $R_e'$。然后从两个视角分别对 $R_e$ 和 $R_e'$ 投射锥形射线（锥半径等于误差区域的最小外接圆半径），计算两锥的交点集合，用包含这些交点的最小球体定义为误差源 3D 区域 $R_{zone}$。
    - 设计动机：仅用 2D 误差图无法确定 3D 中哪些点有问题（同一像素可能对应不同深度的多个高斯）。多视角几何约束提供了 2D→3D 的精确投影，特征匹配是离线执行以节省计算。

2. **局部点操作（加密+重置）**:

    - 功能：在定位的误差源区域内执行针对性的点操作
    - 核心思路：在 $R_{zone}$ 内分两种情况处理——（1）若区域内有高斯点，用更低的梯度阈值进行局部加密（小高斯 clone 并沿梯度方向重定位，大高斯 split），增强几何细节；（2）若区域内无点（点稀疏），直接在区域中心添加新高斯点。同时，对位于 $R_{zone}$ 前方的高不透明度点进行不透明度重置——这些点可能遮挡了后方有效点，重置给了它们被重新优化的机会。
    - 设计动机：标准 ADC 的全局阈值要么错过欠优化区域，要么降低阈值会在已密区域产生大量无用点。LPM 只在"最需要"的区域用低阈值加密，精准且高效。前方点重置解决了 ADC 完全没有涉及的几何校准问题。

3. **密度自适应剪枝**:

    - 功能：控制模型膨胀，保持实时渲染速度
    - 核心思路：根据区域内点的密度，自适应地按不透明度从低到高剪枝。剪枝数量由区域密度决定——密度越高剪枝越多。
    - 设计动机：LPM 会在误差区域添加新点，不加控制会显著增加总点数。密度自适应剪枝确保总点数增长受控，维持训练和渲染效率。

### 损失函数 / 训练策略

LPM 不改变原始 3DGS 的损失函数和训练策略，使用与原始 3DGS 和 SpaceTimeGS 相同的训练计划和超参数。点匹配（LightGlue）离线提取以节省计算成本。所有实验在 RTX 3090 上进行，训练 30k 迭代。

## 实验关键数据

### 主实验

| 数据集 | 指标 | 3DGS* + LPM | 3DGS* | PixelGS* + LPM | PixelGS* |
|--------|------|-------------|-------|----------------|----------|
| Mip-NeRF 360 | PSNR↑ | 27.59 | 27.47 | **27.80** | 27.54 |
| Tanks&Temples | PSNR↑ | 23.83 | 23.67 | **24.02** | 23.75 |
| Deep Blending | PSNR↑ | 29.76 | 29.55 | 29.65 | 29.58 |
| Neural 3D Video (全) | PSNR↑ | **32.40** | 31.99 | - | - |
| Neural 3D Video (Flame Salmon) | PSNR↑ | 29.84 | 29.48 | - | - |

LPM 作为插件一致性提升所有基线方法（3DGS、2DGS、MipGS、PixelGS、SpaceTimeGS），在 Tanks&Temples（挑战性场景如透明/反光）上提升最显著。

### 消融实验

| 配置 | PSNR (PlayRoom) | LPIPS | PSNR (Truck) | 说明 |
|------|-----------------|-------|--------------|------|
| Full LPM | **30.22** | 0.241 | **25.61** | 完整模型 |
| w/o 点加密 | 30.10 | 0.241 | 25.43 | 去掉加密后掉 0.12/0.18 |
| w/o 重置 | 30.07 | 0.243 | 25.52 | 去掉重置后掉 0.15/0.09 |

| 方法 | PSNR (Truck) | 高斯点数 | 训练时间 |
|------|-------------|---------|---------|
| 3DGS* | 25.42 | 257k | 19min |
| 3DGS* (低阈值) | 25.45 | 635k | 35min |
| GaussianPro | 25.40 | 312k | 36min |
| PixelGS | 25.51 | 518k | 37min |
| **3DGS + LPM** | **25.61** | 265k | 21min |

### 关键发现

- 点加密和不透明度重置各自都有正向贡献，两者互补——加密补充缺失的几何细节，重置修正遮挡错误
- 简单降低全局梯度阈值会导致高斯点数翻倍（257k→635k）且 PSNR 反而下降（密集区域产生无用点），LPM 精准定位后仅增加少量点（265k）就能取得更好效果
- 相比 GaussianPro 和 PixelGS，LPM 训练时间更短（21min vs 36-37min），因为特征匹配快速且仅在需要的区域操作
- 在动态场景（Neural 3D Video）上集成到 SpaceTimeGS 后达到 SOTA（32.40 PSNR），说明 LPM 对 4D 场景同样有效

## 亮点与洞察

- **"误差回溯"思想通用性强**：将 2D 渲染误差通过多视角几何投射回 3D 空间的思路不局限于 3DGS，可推广到任何需要定位 3D 问题区域的场景重建方法
- **即插即用设计**：LPM 不修改任何底层架构，可无缝集成到 3DGS、2DGS、MipGS、PixelGS、SpaceTimeGS 等多种方法中，验证了其通用性
- **前方点重置是关键创新**：之前的方法（GaussianPro、PixelGS）只解决加密问题，LPM 首次提出重置误差区域前方的病态高不透明度点，给了修正错误几何的机会

## 局限与展望

- LPM 仍遵循 3DGS 原始的 split/clone 加密规则，可能不是欠优化点的最优操作策略
- 特征匹配依赖 LightGlue 的质量，在纹理稀疏或重复纹理区域可能匹配失败
- 误差区域的椎体求交使用最小包含球近似，在复杂几何（如窄缝/遮挡边界）下可能不够精确
- 仅在训练时改进点管理，未探索对最终渲染管线的优化

## 相关工作与启发

- **vs GaussianPro**: GaussianPro 通过多视角立体直接在稀疏区域传播点，但训练时间几乎翻倍（36min vs 21min）且在 PlayRoom 上 OOM
- **vs PixelGS**: PixelGS 通过梯度缩放抑制近摄像机伪影，但训练时间也很长（37min）且点数多（518k）；LPM 用更少的点和时间取得更好结果
- **vs 标准 ADC**: ADC 是全局阈值策略，LPM 是局部化策略，两者互补——ADC 处理常规区域，LPM 聚焦困难区域

## 评分

- 新颖性: ⭐⭐⭐⭐ 误差回溯定位+局部操作的思路清晰实用，前方点重置是新颖贡献
- 实验充分度: ⭐⭐⭐⭐⭐ 静态3D+动态4D场景，5种基线方法的插件验证，消融+效率分析全面
- 写作质量: ⭐⭐⭐⭐ 图示精美（Fig.2 的 pipeline 图），问题分析深入
- 价值: ⭐⭐⭐⭐ 作为通用插件对 3DGS 生态有广泛应用价值，但核心创新深度略有不足

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] Seurat: From Moving Points to Depth](../depth_stereo/seurat_from_moving_points_to_depth.md)
- [\[CVPR 2025\] SfM-Free 3D Gaussian Splatting via Hierarchical Training](sfm-free_3d_gaussian_splatting_via_hierarchical_training.md)
- [\[CVPR 2025\] S2Gaussian: Sparse-View Super-Resolution 3D Gaussian Splatting](s2gaussian_sparse-view_super-resolution_3d_gaussian_splatting.md)
- [\[CVPR 2025\] HybridGS: Decoupling Transients and Statics with 2D and 3D Gaussian Splatting](hybridgs_decoupling_transients_and_statics_with_2d_and_3d_gaussian_splatting.md)
- [\[CVPR 2025\] CoCoGaussian: Leveraging Circle of Confusion for Gaussian Splatting from Defocused Images](cocogaussian_leveraging_circle_of_confusion_for_gaussian_splatting_from_defocuse.md)

</div>

<!-- RELATED:END -->
