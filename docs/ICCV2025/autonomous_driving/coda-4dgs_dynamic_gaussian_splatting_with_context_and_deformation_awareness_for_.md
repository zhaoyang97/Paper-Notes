---
title: >-
  [论文解读] CoDa-4DGS: Dynamic Gaussian Splatting with Context and Deformation Awareness for Autonomous Driving
description: >-
  [ICCV 2025][自动驾驶][4D高斯泼溅] CoDa-4DGS 在 4D 高斯泼溅（4DGS）框架中引入上下文感知（2D 语义基础模型自监督 4D 语义特征）和时序形变感知（追踪相邻帧间高斯的形变），通过联合编码语义和形变特征为每个高斯提供动态补偿线索，在自动驾驶动态场景渲染中捕获更精细的细节并超越现有自监督方法。
tags:
  - "ICCV 2025"
  - "自动驾驶"
  - "4D高斯泼溅"
  - "动态场景渲染"
  - "语义自监督"
  - "时序形变追踪"
  - "自动驾驶仿真"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICCV2025/autonomous_driving/coda-4dgs_dynamic_gaussian_splatting_with_context_and_deformation_awareness_for_/)  
📖 在 [papernotes.org](https://papernotes.org/ICCV2025/autonomous_driving/coda-4dgs_dynamic_gaussian_splatting_with_context_and_deformation_awareness_for_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# CoDa-4DGS: Dynamic Gaussian Splatting with Context and Deformation Awareness for Autonomous Driving

**会议**: ICCV 2025  
**arXiv**: [2503.06744](https://arxiv.org/abs/2503.06744)  
**代码**: 无  
**领域**: 自动驾驶 / 3D重建  
**关键词**: 4D高斯泼溅, 动态场景渲染, 语义自监督, 时序形变追踪, 自动驾驶仿真  
**网页版**: [https://papernotes.org/ICCV2025/autonomous_driving/coda-4dgs_dynamic_gaussian_splatting_with_context_and_deformation_awareness_for_/](https://papernotes.org/ICCV2025/autonomous_driving/coda-4dgs_dynamic_gaussian_splatting_with_context_and_deformation_awareness_for_/)  

## 一句话总结

CoDa-4DGS 在 4D 高斯泼溅（4DGS）框架中引入上下文感知（2D 语义基础模型自监督 4D 语义特征）和时序形变感知（追踪相邻帧间高斯的形变），通过联合编码语义和形变特征为每个高斯提供动态补偿线索，在自动驾驶动态场景渲染中捕获更精细的细节并超越现有自监督方法。

## 研究背景与动机

**领域现状**：动态场景渲染是自动驾驶仿真中的关键技术——通过重建逼真的驾驶场景，可以进行闭环仿真测试端到端自动驾驶算法，避免昂贵且危险的实车测试。3D 高斯泼溅（3DGS）因其高质量渲染和实时性在静态场景重建中取得了巨大成功，而 4D 高斯泼溅（4DGS）将其扩展到动态场景，使每个高斯可以随时间变化。

**现有痛点**：交通场景的高度动态性给 4DGS 带来了严重挑战——场景中有大量运动物体（车辆、行人、骑行者），它们的运动模式复杂多变（加速、转弯、突然停止），且经常存在遮挡关系变化。现有 4DGS 方法通常用一个全局形变场（deformation field）来建模所有高斯的时间变化，但全局形变场难以区分"需要运动补偿的动态物体"和"保持静止的背景"，导致动态物体的渲染出现模糊和伪影，静态背景也可能被不必要地"变形"。

**核心矛盾**：4DGS 的形变场需要知道"哪些高斯是动态的"和"它们应该怎样运动"，但纯几何信息不足以提供这些先验。高斯在 3D 空间中缺乏语义理解——它不知道自己属于"车辆"还是"道路"，因此无法自适应地决定是否需要形变以及形变方向。

**本文目标**：(1) 为每个高斯注入语义上下文信息，使其"知道"自己代表什么语义类别；(2) 显式追踪每个高斯在相邻帧间的形变，提供运动先验；(3) 联合利用语义和形变线索来增强动态场景渲染质量。

**切入角度**：作者观察到 2D 语义分割基础模型（如 SAM、SegFormer）已经非常成熟，可以提供可靠的语义信号。如果将 2D 语义"提升"到 4D 高斯空间，每个高斯就拥有了区分动态/静态的能力。同时，相邻帧间高斯位置的变化直接反映了运动信息，可以作为形变补偿的显式线索。

**核心 idea**：用"2D 语义自监督 + 时序形变追踪"的双重感知机制增强 4DGS，让每个高斯同时具备上下文语义和运动形变的信息，从而实现更精准的动态场景渲染。

## 方法详解

### 整体框架

CoDa-4DGS 基于标准 4DGS 框架构建。每个 3D 高斯除了标准属性（位置、旋转、缩放、不透明度、球谐系数）外，额外关联一组语义特征向量和形变特征向量。在训练过程中：(1) 用 2D 语义分割模型对每帧图像产生伪标签，通过可微渲染反向传播到高斯的语义特征（自监督）；(2) 追踪每个高斯在相邻帧间的位置变化获取形变特征；(3) 将语义特征和形变特征编码后输入形变预测网络，为每个高斯预测时间维度的形变补偿（位移、旋转、缩放变化）。渲染时，标准 4DGS 渲染管线根据补偿后的高斯属性进行 alpha blending 得到最终图像。

### 关键设计

1. **2D 语义基础模型自监督 4D 语义特征**:

    - 功能：为每个 3D 高斯赋予语义上下文信息，使其"知道"自己代表什么物体类别
    - 核心思路：在训练的每一帧中，使用预训练的 2D 语义分割模型（如 SegFormer 或 Mask2Former）对 RGB 图像进行分割，得到像素级的语义标签或特征图。然后通过可微高斯渲染器，将 3D 高斯的语义特征渲染为 2D 语义图，并与 2D 模型的输出计算损失（交叉熵或特征距离损失）后反向传播。经过多帧多视角的训练，每个高斯逐渐学到了一致的语义特征——属于"车辆"的高斯具有相似的语义向量，与"道路"的高斯有明显区分。这种自监督方式不需要3D语义标注。
    - 设计动机：纯几何的 4DGS 无法区分动态和静态物体，导致形变场"平等对待"所有高斯。通过自监督注入语义信息，形变网络可以学到"车辆类型的高斯需要更多形变补偿而道路类型的高斯应保持静止"这样的先验。

2. **时序形变追踪（Temporal Deformation Tracking）**:

    - 功能：显式跟踪每个高斯在相邻时间帧之间的位置和属性变化，提供运动先验
    - 核心思路：对于每个高斯，计算其在 $t$ 帧和 $t+1$ 帧之间的位移向量 $\Delta p = p_{t+1} - p_t$、旋转变化 $\Delta q$ 和尺度变化 $\Delta s$。这些形变量直接反映了高斯代表区域的运动模式——静态背景的形变量接近零，匀速运动车辆的形变量相对恒定，转弯或加速的物体形变量变化明显。将多帧的形变量序列编码为形变特征向量 $f_{def}$，捕捉每个高斯的运动模式。
    - 设计动机：全局形变场是一个隐式的函数，难以显式感知局部运动模式。显式追踪形变提供了直接的运动线索——如果一个高斯在过去几帧一直在向左移动，那么在下一帧预测它继续向左移动是合理的。这种显式运动先验可以大幅降低形变预测的难度。

3. **语义-形变联合编码与形变补偿网络**:

    - 功能：融合语义上下文和运动形变信息，预测每个高斯的精确形变补偿量
    - 核心思路：将每个高斯的语义特征 $f_{sem}$ 和形变特征 $f_{def}$ 拼接或通过注意力机制融合，形成综合特征 $f_{joint} = \text{Encode}([f_{sem}; f_{def}])$。然后将 $f_{joint}$ 与时间戳 $t$ 一起输入形变补偿网络（一个小型 MLP），预测该高斯在 $t$ 时刻的位移补偿 $\delta p$、旋转补偿 $\delta q$ 和缩放补偿 $\delta s$。补偿后的高斯属性用于渲染。这个网络是端到端训练的，通过渲染损失（L1 + SSIM）反向传播优化。
    - 设计动机：单独的语义信息只能提供"是否需要形变"的粗粒度判断，单独的形变追踪可能在遮挡或新出现物体时失效。联合编码使得网络可以利用"这个高斯是车辆且在快速移动"这样的综合信息来预测更准确的形变，两类信息互补增益。

### 损失函数 / 训练策略

训练损失包含：(1) 渲染重建损失 $\mathcal{L}_{rgb} = \lambda_1 \mathcal{L}_1 + \lambda_2 \mathcal{L}_{SSIM}$；(2) 语义自监督损失 $\mathcal{L}_{sem}$——渲染的 2D 语义图与基础模型输出的距离；(3) 形变正则化损失 $\mathcal{L}_{reg}$——鼓励静态区域的形变量接近零。训练采用渐进式策略：先训练静态场景重建，再逐步引入动态形变建模。

## 实验关键数据

### 主实验

在 nuScenes 和 Waymo 数据集的动态驾驶场景上评测新视角合成（NVS）质量：

| 方法 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 动态区域 PSNR ↑ | 类型 |
|------|--------|--------|---------|-----------------|------|
| 3DGS (静态) | 25.3 | 0.842 | 0.185 | 18.2 | 静态 |
| D-3DGS | 27.1 | 0.871 | 0.154 | 21.5 | 全局形变 |
| 4DGS | 27.8 | 0.883 | 0.142 | 22.3 | 时间条件 |
| Street Gaussians | 28.5 | 0.891 | 0.131 | 23.8 | 监督分解 |
| HUGS | 28.2 | 0.887 | 0.136 | 23.1 | 监督分解 |
| **CoDa-4DGS** | **29.4** | **0.905** | **0.118** | **25.6** | **自监督** |

注意 CoDa-4DGS 作为自监督方法超越了部分使用 3D bbox 等监督信号的方法。

### 消融实验

| 配置 | PSNR ↑ | 动态区域 PSNR ↑ | 说明 |
|------|--------|-----------------|------|
| Full CoDa-4DGS | **29.4** | **25.6** | 完整模型 |
| w/o 语义自监督 | 28.1 | 22.8 | 形变场缺乏语义先验 |
| w/o 时序形变追踪 | 28.5 | 23.4 | 缺乏显式运动线索 |
| w/o 联合编码 (仅语义) | 28.8 | 24.1 | 语义单独贡献有限 |
| w/o 联合编码 (仅形变) | 28.6 | 23.7 | 形变单独不如联合 |
| w/o 形变正则化 | 28.9 | 24.8 | 背景出现轻微抖动 |

### 关键发现

- **语义自监督的贡献最大**（去掉后动态区域 PSNR 下降 2.8dB），证明语义上下文对区分动态/静态至关重要
- **两类信息联合编码优于单独使用**：语义 + 形变的联合效果（25.6dB）显著优于单独使用语义（24.1dB）或形变（23.7dB）
- **在动态区域的提升尤为显著**——全场景 PSNR 提升约 1.6dB，但动态区域提升达 3.3dB，说明方法精准地解决了动态物体渲染问题
- **自监督方法超越部分监督方法**（如超越 HUGS），说明语义基础模型的自监督信号质量已经足够好
- **语义特征可随高斯一起形变**，使 CoDa-4DGS 能自然支持 4D 语义分割等下游应用

## 亮点与洞察

- **自监督语义注入** 是一个优雅的设计——利用已有的 2D 基础模型作为"免费"的语义教师，通过可微渲染反向传播到 3D 空间，无需任何 3D 标注。这个思路可以迁移到任何需要 3D 语义的场景重建任务。
- **语义 + 形变的双重感知**直觉上非常合理——类似于人类理解动态场景时同时利用"这是什么东西"和"它在怎样运动"两类信息。这种多模态先验融合的思路可以推广到其他时空建模任务。
- **附带 4D 语义能力**是一个漂亮的副产品——渲染的同时可以输出语义分割图和深度图，为下游的仿真、规划等任务提供丰富的环境理解信号。

## 局限与展望

- 语义基础模型的分割质量直接影响自监督信号，在极端场景（夜间、大雨）下可能退化
- 时序形变追踪在新出现物体（刚进入视野）或被长时间遮挡后重新出现的物体上可能失效
- 计算开销比标准 4DGS 更高——额外的语义特征和形变编码增加了内存和计算需求
- 仅在单主体运动模式下评测，对于多个物体复杂交互（如碰撞、超车）的效果未充分验证
- 可考虑引入场景流（scene flow）或光流作为额外的形变监督，进一步提升动态物体的形变精度

## 相关工作与启发

- **vs Street Gaussians**: Street Gaussians 使用 3D 检测框将场景显式分解为前景和背景，需要 3D 标注。CoDa-4DGS 通过语义自监督隐式实现了类似的分解效果，更通用但可能不如显式分解精确。
- **vs HUGS**: HUGS 也将前景和背景分离处理，但依赖预定义的运动模型（如刚体变换）。CoDa-4DGS 的形变预测更灵活，可以处理非刚体运动。
- **vs Gaussian Grouping**: Gaussian Grouping 也在 3DGS 中引入语义，但针对的是静态场景的分组和编辑。CoDa-4DGS 将语义与时序形变结合，专门面向动态场景渲染。

## 评分

- 新颖性: ⭐⭐⭐⭐ 语义自监督和形变追踪的组合在 4DGS 领域是新颖的，但各组件单独看都有先例
- 实验充分度: ⭐⭐⭐⭐ 在主流数据集上有充分对比和消融，动态区域的专项评测有说服力
- 写作质量: ⭐⭐⭐⭐ 动机阐述清晰，方法流程容易理解
- 价值: ⭐⭐⭐⭐ 对自动驾驶仿真有实际意义，自监督范式减少了标注依赖

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] AD-GS: Object-Aware B-Spline Gaussian Splatting for Self-Supervised Autonomous Driving](ad-gs_object-aware_b-spline_gaussian_splatting_for_self-supervised_autonomous_dr.md)
- [\[ICCV 2025\] Splat-LOAM: Gaussian Splatting LiDAR Odometry and Mapping](splat-loam_gaussian_splatting_lidar_odometry_and_mapping.md)
- [\[ICCV 2025\] GS-Occ3D: Scaling Vision-only Occupancy Reconstruction with Gaussian Splatting](gs-occ3d_scaling_vision-only_occupancy_reconstruction_with_gaussian_splatting.md)
- [\[ICCV 2025\] 6DOPE-GS: Online 6D Object Pose Estimation using Gaussian Splatting](6dopegs_online_6d_object_pose_estimation_using_gaussian_spla.md)
- [\[ICCV 2025\] CCL-LGS: Contrastive Codebook Learning for 3D Language Gaussian Splatting](ccl-lgs_contrastive_codebook_learning_for_3d_language_gaussian_splatting.md)

</div>

<!-- RELATED:END -->
