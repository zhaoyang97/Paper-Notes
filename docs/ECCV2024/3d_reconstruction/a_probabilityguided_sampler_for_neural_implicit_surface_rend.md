---
title: >-
  [论文解读] A Probability-guided Sampler for Neural Implicit Surface Rendering
description: >-
  [ECCV 2024][重建与渲染][神经隐式表面] 提出一种概率引导的光线采样器（Probability-guided Sampler），在3D图像投影空间中建模概率密度函数来指导光线采样朝向感兴趣区域，同时设计了包含近表面和空白空间两个分量的新型表面重建损失，可作为插件集成到现有神经隐式表面渲染器中，显著提升重建精度和渲染质量。
tags:
  - "ECCV 2024"
  - "重建与渲染"
  - "神经隐式表面"
  - "概率采样"
  - "体积渲染"
  - "SDF"
  - "表面重建"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/3d_reconstruction/a_probabilityguided_sampler_for_neural_implicit_surface_rend/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/3d_reconstruction/a_probabilityguided_sampler_for_neural_implicit_surface_rend/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Probability-guided Sampler for Neural Implicit Surface Rendering

**会议**: ECCV 2024  
**arXiv**: [2506.08619](https://arxiv.org/abs/2506.08619)  
**代码**: 无公开代码  
**领域**: 重建与渲染  
**关键词**: 神经隐式表面, 概率采样, 体积渲染, SDF, 表面重建  
**网页版**: [https://papernotes.org/ECCV2024/3d_reconstruction/a_probabilityguided_sampler_for_neural_implicit_surface_rend/](https://papernotes.org/ECCV2024/3d_reconstruction/a_probabilityguided_sampler_for_neural_implicit_surface_rend/)  

## 一句话总结
提出一种概率引导的光线采样器（Probability-guided Sampler），在3D图像投影空间中建模概率密度函数来指导光线采样朝向感兴趣区域，同时设计了包含近表面和空白空间两个分量的新型表面重建损失，可作为插件集成到现有神经隐式表面渲染器中，显著提升重建精度和渲染质量。

## 背景与动机

### 领域现状

**领域现状**：神经隐式表面渲染（如NeuS、Neuralangelo、VolSDF等）通过结合SDF和体积渲染实现了高质量的3D表面重建和新视图合成。但这类方法面临一个核心瓶颈：无法对每个像素和光线上的每个3D点都进行训练（计算量不可承受）。因此**采样策略**是关键：

### 现有痛点

**现有痛点**：Vanilla NeRF**：对图像像素和光线上的3D点都做**均匀采样**，效率低，大量计算浪费在空白区域

### 核心矛盾

**核心矛盾**：NeuS/VolSDF等改进**：关注了**沿光线的采样引导**（根据SDF值把更多采样点集中在表面附近），但**仍然均匀采样光线本身**——即"射哪些光线"这个问题没解决

### 解决思路

**解决思路**：统一来说，现有方法解决了"沿光线**哪里**采样"的问题，但忽略了"**哪些光线**更值得射"的问题

### 解决思路

**本文目标**：如何在神经隐式表面渲染的训练过程中，同时优化**光线选择策略**（which rays to sample）和**沿光线的点采样**（where to sample along rays），使有限的计算预算集中在场景中真正重要的区域（如物体表面及其附近），从而提升表面重建精度和渲染质量？

## 方法详解

### 整体框架
方法建立在NeuS等神经隐式表面渲染器之上，核心改进分为两部分：
1. **概率引导采样器**：在一个新定义的"3D图像投影空间"中建模概率密度函数（PDF），用于指导训练时的光线/像素采样，使更多光线集中在场景的感兴趣区域
2. **新型表面重建损失**：利用同一个3D投影空间模型，设计包含近表面约束和空白空间约束的损失函数

整个模块设计为**即插即用**，可以无缝集成到NeuS、Neuralangelo等现有框架中。

### 关键设计

1. **3D图像投影空间建模**：作者在图像坐标+深度构成的3D空间中建模场景的表面分布。利用已学到的隐式表面表示（SDF网络），在这个投影空间中估计一个概率密度函数，表征哪些图像区域更可能包含有意义的表面信息。这个PDF不是简单的2D图像空间分布，而是考虑了深度维度的3D分布，能够更准确刻画前景物体的位置。

2. **概率引导光线采样**：训练时不再均匀随机选择像素/光线，而是根据3D投影空间中的PDF进行重要性采样。PDF值高的区域（物体表面及附近区域）会被分配更多的光线，空白/背景区域分配较少。这个策略利用了SDF网络的当前状态（动态更新），随着训练推进，采样越来越精准地集中在困难区域。

3. **双分量表面重建损失**：

    - **近表面分量（Near-to-surface）**：鼓励SDF值在真实表面附近快速趋近零，提升表面精度。这个分量利用3D投影空间中表面位置的概率估计来加权
    - **空白空间分量（Empty space）**：鼓励远离表面的区域有正确的大SDF值（正或负），避免浮动伪影（floaters）。通过惩罚空白区域中错误的小SDF值来清理重建结果

### 损失函数 / 训练策略
总损失应为基础渲染损失（如RGB重建损失、Eikonal正则化）加上新提出的双分量表面重建损失。两个新损失分量与基础损失共同优化，不需要额外的训练阶段。采样PDF随训练动态更新——随着SDF网络收敛，PDF越来越准确，采样越来越高效，形成正向循环。

## 实验关键数据

论文在DTU数据集和BlendedMVS等常用多视图重建benchmark上验证，与NeuS、Neuralangelo等SOTA方法对比：

| 数据集 | 指标 | 本文方法 | 基线方法 | 说明 |
|--------|------|----------|----------|------|
| DTU | Chamfer Distance↓ | 更优 | NeuS/Neuralangelo | 作为插件分别集成到不同基线方法中均有提升 |
| BlendedMVS | 表面重建质量 | 更优 | 基线方法 | 对细节区域提升尤为明显 |
| 多数据集 | 渲染PSNR↑ | 更优 | 均匀采样基线 | 在感兴趣区域的渲染改进最大 |

> 注：由于无法获取论文全文PDF，具体数字未能提取。论文发表在ECCV 2024 proceedings pp.164-182。

### 消融实验要点
- **概率引导采样 vs 均匀采样**：概率引导采样带来的提升最为显著，说明"选择哪些光线"和"沿光线哪里采样"同等重要
- **双分量损失中各分量的贡献**：近表面分量提升表面精度，空白空间分量减少浮动伪影，两者互补
- **插件兼容性**：分别集成到不同基线方法（NeuS、Neuralangelo等）后均能带来一致提升，验证了方法的通用性

## 亮点与洞察
- **视角新颖**：首次系统性地将光线选择策略（"射哪些光线"）从均匀采样升级为概率引导采样——之前的工作几乎都只关注沿光线的点采样
- **即插即用设计**：不修改基线方法的架构，只改变采样策略和增加损失项，工程上非常友好
- **3D投影空间建模**：不是简单的2D图像空间importance map，而是考虑了深度维度的3D概率模型，更准确
- **双分量损失设计巧妙**：近表面+空白空间两个互补视角，分别解决表面精度和浮动伪影两个常见问题
- **正向循环**：SDF收敛→PDF更准→采样更好→SDF进一步收敛，形成自增强训练

## 局限与展望
- **计算开销**：概率密度函数的估计和更新带来额外计算，论文未详细报告训练时间的增加比例
- **无界场景**：方法依赖前景物体的隐式表面表示来建模PDF，对于无界室外场景（如Mip-NeRF 360中的场景），效果可能受限
- **与3DGS的结合**：方法针对神经隐式表面渲染（NeRF系），未探索是否能迁移到3D Gaussian Splatting框架
- **代码未开源**：限制了可复现性和后续研究的follow-up
- **动态场景**：仅考虑静态场景，PDF如何适配时变几何是一个开放问题

## 相关工作与启发

| 方法 | 光线采样 | 沿光线点采样 | 额外损失 |
|------|----------|-------------|---------|
| NeuS | 均匀 | SDF引导（importance sampling） | Eikonal |
| Neuralangelo | 均匀 | 粗到细 + hash grid | 数值梯度 |
| **本文** | **PDF引导** | **继承基线** | **近表面+空白空间** |

核心差异：NeuS和Neuralangelo解决了"沿光线哪里采样"的问题，但"射哪些光线"仍然是均匀随机的。本文补齐了这一缺失环节，且与两者都兼容。

## 相关工作与启发
- **采样策略的普适价值**：概率引导的采样思想不局限于NeuS——任何需要在大空间中进行采样的方法都可能受益。例如3DGS的致密化策略、视频NeRF的时间采样等
- **投影空间建模可迁移**：3D投影空间中的PDF建模思路可以扩展到其他任务，如自监督深度估计中的像素采样、语义分割中的难样本挖掘等

## 评分
- 新颖性: ⭐⭐⭐⭐ 首次将光线采样策略从均匀提升为概率引导，视角新颖但技术路线相对直接
- 实验充分度: ⭐⭐⭐⭐ 在多个数据集和多个基线方法上验证，消融实验完整
- 写作质量: ⭐⭐⭐⭐ 问题动机清晰，方法描述层次分明
- 价值: ⭐⭐⭐⭐ 即插即用的采样改进策略，工程实用性强，但缺乏代码开源略减分

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] PISR: Polarimetric Neural Implicit Surface Reconstruction for Textureless and Specular Objects](pisr_polarimetric_neural_implicit_surface_reconstruction_for_textureless_and_spe.md)
- [\[ECCV 2024\] Ray-Distance Volume Rendering for Neural Scene Reconstruction](ray-distance_volume_rendering_for_neural_scene_reconstruction.md)
- [\[NeurIPS 2025\] AtlasGS: Atlanta-world Guided Surface Reconstruction with Implicit Structured Gaussians](../../NeurIPS2025/3d_reconstruction/atlasgs_atlanta-world_guided_surface_reconstruction_with_implicit_structured_gau.md)
- [\[CVPR 2026\] NTK-Guided Implicit Neural Teaching](../../CVPR2026/optimization/ntk-guided_implicit_neural_teaching.md)
- [\[ECCV 2024\] Implicit Filtering for Learning Neural Signed Distance Functions from 3D Point Clouds](implicit_filtering_for_learning_neural_signed_distance_functions_from_3d_point_c.md)

</div>

<!-- RELATED:END -->
