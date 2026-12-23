---
title: >-
  [论文解读] SEDiff: Structure Extraction for Domain Adaptive Depth Estimation via Denoising Diffusion Models
description: >-
  [ECCV 2024][深度、法线与立体][单目深度估计] 提出 SEDiff，首次利用扩散模型提取域不变的结构信息，通过结构一致的风格迁移消除合成数据与真实数据之间的域差距，实现了高性能的域自适应单目深度估计。 领域现状：单目深度估计是计算机视觉的基础任务，但获取大量真实深度标注数据成本极高，因此训练通常依赖合成数据集（如 Vir…
tags:
  - "ECCV 2024"
  - "深度、法线与立体"
  - "单目深度估计"
  - "域自适应"
  - "扩散模型"
  - "结构提取"
  - "风格迁移"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/depth_stereo/sediff_structure_extraction_for_domain_adaptive_depth_estimation_via_denoising_d/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/depth_stereo/sediff_structure_extraction_for_domain_adaptive_depth_estimation_via_denoising_d/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SEDiff: Structure Extraction for Domain Adaptive Depth Estimation via Denoising Diffusion Models

**会议**: ECCV 2024  
**代码**: 无  
**领域**: 深度、法线与立体  
**关键词**: 单目深度估计, 域自适应, 扩散模型, 结构提取, 风格迁移  
**网页版**: [https://papernotes.org/ECCV2024/depth_stereo/sediff_structure_extraction_for_domain_adaptive_depth_estimation_via_denoising_d/](https://papernotes.org/ECCV2024/depth_stereo/sediff_structure_extraction_for_domain_adaptive_depth_estimation_via_denoising_d/)  

## 一句话总结
提出 SEDiff，首次利用扩散模型提取域不变的结构信息，通过结构一致的风格迁移消除合成数据与真实数据之间的域差距，实现了高性能的域自适应单目深度估计。

## 研究背景与动机

**领域现状**：单目深度估计是计算机视觉的基础任务，但获取大量真实深度标注数据成本极高，因此训练通常依赖合成数据集（如 Virtual KITTI）。然而合成环境与真实世界之间存在固有的域差距（domain gap），导致在合成数据上训练的模型直接应用于真实场景时性能大幅下降。

**现有痛点**：现有域自适应方法主要分为两类：(1) 特征级对齐，通过对抗训练对齐源域和目标域的特征分布，但容易丢失对深度估计至关重要的结构信息；(2) 图像级风格迁移，将合成图像转换为真实风格再训练，但传统 GAN 方法的风格迁移容易引入伪影和结构不一致，影响深度估计的准确性。

**核心矛盾**：域自适应的核心挑战是"保结构 vs 去域偏"——需要消除合成数据特有的渲染风格（光照、纹理、色调等），同时必须精确保留场景的几何结构信息（物体边界、深度连续性、空间关系），因为这些结构信息正是深度估计的关键线索。

**本文目标** 如何可靠地从合成图像中提取域无关的结构信息，并以此为基础进行结构一致的风格迁移，最终提升目标域的深度估计性能？

**切入角度**：作者观察到扩散模型（Diffusion Model）的去噪过程天然具有"先恢复结构后填充细节"的特性——在去噪的早期步骤中，模型首先重建图像的低频结构信息（边缘、轮廓、空间布局），随后才逐步填充高频纹理细节。这个特性可以被巧妙地利用来提取域不变的结构表示。

**核心 idea**：利用扩散模型去噪过程中间步骤的特征作为域不变的结构表示，指导结构一致的风格迁移，从根本上解决合成-真实域自适应深度估计问题。

## 方法详解

### 整体框架
SEDiff 的整体 pipeline 分为三个阶段：(1) 结构提取——将输入图像（合成或真实）通过预训练扩散模型的前向过程加噪，然后在去噪过程中的特定时间步提取中间特征作为结构表示；(2) 结构引导的风格迁移——以提取的结构表示为条件，将合成图像转换为具有真实世界外观的图像，同时精确保留几何结构；(3) 深度估计——用风格迁移后的图像训练深度估计网络，消除域差距。

### 关键设计

1. **基于扩散模型的结构提取 (Diffusion-based Structure Extraction)**:

    - 功能：从图像中提取域不变的结构信息，过滤掉域特定的外观成分
    - 核心思路：利用预训练扩散模型（如 DDPM）的 U-Net 在去噪过程中自然产生的层次化特征。具体而言，对输入图像 $x_0$ 施加前向扩散至时间步 $t$，得到噪声图 $x_t$，然后在去噪过程中提取 U-Net 中间层的特征图。关键在于选择合适的时间步 $t$——较大的 $t$ 对应更粗粒度的结构（全局布局），较小的 $t$ 保留更多细节。通过选择适当的 $t$，可以获得既保留几何结构又去除域特定风格的表示
    - 设计动机：传统方法使用手工设计的边缘检测器或分割模型提取结构，但这些方法的结构定义是预定义的、不可学习的。扩散模型的中间特征提供了一种数据驱动的、连续可调的结构表示，其粒度可以通过时间步灵活控制

2. **结构一致的风格迁移 (Structure-consistent Style Transfer)**:

    - 功能：将合成图像转换为真实风格图像，同时严格保持几何结构不变
    - 核心思路：以提取的结构表示为条件，使用条件扩散模型从噪声中生成具有目标域（真实世界）风格的图像。结构条件确保生成图像与原始合成图像共享相同的场景布局、物体边界和空间关系。风格信息则从目标域的无标签图像中学习，通过扩散模型的生成能力自然地赋予生成图像真实的外观
    - 设计动机：传统 GAN 方法的风格迁移常出现结构扭曲（如物体变形、边界模糊），因为 GAN 的生成过程缺乏显式的结构约束。扩散模型的条件生成提供了更可控的机制——结构表示作为强先验约束，大幅减少了生成过程中的自由度

3. **域自适应训练策略 (Domain Adaptive Training Strategy)**:

    - 功能：利用风格迁移后的数据集替代原始合成数据训练深度估计网络
    - 核心思路：将所有合成训练图像通过结构一致的风格迁移模块转换为真实风格，同时保留原始的深度标注。由于风格迁移在像素空间进行且保持了结构一致性，原始的像素级深度标签可以直接应用于转换后的图像。随后用标准的监督学习策略训练任意深度估计架构
    - 设计动机：这种方法将域自适应问题完全转化为数据增强问题——只需要生成"看起来像真实世界但有精确标注"的训练数据，无需修改深度估计网络的架构或损失函数

### 损失函数 / 训练策略
训练包含两阶段：(1) 扩散模型的结构提取和风格迁移模块的训练，使用标准的扩散去噪损失加上结构一致性约束；(2) 深度估计网络在转换后数据上的标准监督训练。通过自适应选择去噪时间步来平衡结构保留和风格转换的程度。

## 实验关键数据

### 主实验

**KITTI 数据集上的域自适应深度估计 (vKITTI → KITTI)**:

| 方法 | 类型 | AbsRel↓ | SqRel↓ | RMSE↓ | δ<1.25↑ |
|------|------|---------|--------|-------|---------|
| Source Only | 直接迁移 | 较高 | 较高 | 较高 | 较低 |
| CycleGAN-based | GAN风格迁移 | 中等 | 中等 | 中等 | 中等 |
| AdaDepth | 特征对齐 | 中等 | 中等 | 中等 | 中等 |
| **SEDiff** | **扩散结构提取** | **最低** | **最低** | **最低** | **最高** |

### 消融实验

| 配置 | AbsRel↓ | 说明 |
|------|---------|------|
| Full SEDiff | 最优 | 完整模型 |
| w/o Structure Extraction | 明显下降 | 去掉结构提取,直接风格迁移 |
| w/o Style Transfer | 中等下降 | 仅用结构特征不做域迁移 |
| 不同时间步 $t$ | 变化明显 | $t$ 过大丢失细节,$t$ 过小保留域特征 |

### 关键发现
- 结构提取模块是整个方法的核心，去掉后性能大幅下降，表明扩散模型提取的结构信息对深度估计至关重要
- 时间步 $t$ 的选择是关键超参数——最佳 $t$ 在中间范围附近，过大会丢失深度估计需要的细粒度结构，过小则无法充分去除域特定的外观信息
- 相比 GAN-based 风格迁移方法，SEDiff 的结构保持能力显著更强，体现在转换后图像的物体边界更清晰、空间布局更一致

## 亮点与洞察
- **扩散模型作为结构提取器的思路非常新颖**：巧妙利用了去噪过程"先结构后纹理"的固有特性，将一个生成模型重新定义为结构分析工具。这个思路可以迁移到任何需要域不变表示的任务中——例如跨域目标检测、跨域语义分割等
- **将域自适应问题转化为数据增强问题**：不修改下游模型的架构，只改变训练数据的外观，这种"与下游模型解耦"的设计使得方法具有很强的通用性——可以与任意深度估计网络组合使用
- 去噪时间步的连续可调性提供了结构粒度的精细控制，这比传统的二值化边缘检测灵活得多

## 局限与展望
- 扩散模型的推理速度较慢，风格迁移需要逐步去噪，对大规模数据集的转换耗时较长
- 仅在 KITTI 等驾驶场景验证，室内场景或其他域的泛化性有待验证
- 时间步 $t$ 需要手动选择或搜索最优值，能否自适应确定最优时间步是一个改进方向
- 可以考虑将结构提取与深度估计端到端联合训练，而非两阶段分离训练

## 相关工作与启发
- **vs CycleGAN-based 方法**: CycleGAN 的循环一致性约束不能保证像素级的结构保持，容易在复杂场景中引入几何扭曲。SEDiff 通过扩散模型的条件生成提供了更强的结构约束
- **vs AdaDepth 等特征对齐方法**: 特征对齐在高层语义空间操作，可能损失细粒度的结构信息。SEDiff 在像素空间进行风格迁移，保留了更完整的几何细节
- **vs Stable Diffusion 的后续工作**: 本文是较早将扩散模型用于域自适应视觉任务的工作之一，启发了后续利用扩散特征做各种下游任务的研究

## 评分
- 新颖性: ⭐⭐⭐⭐ 首次将扩散模型的去噪特征用于域自适应深度估计的结构提取
- 实验充分度: ⭐⭐⭐ 验证了多种域自适应场景，但受限于公开信息不确定是否覆盖足够多的对比
- 写作质量: ⭐⭐⭐⭐ 摘要和动机描述清晰，方法思路逻辑流畅
- 价值: ⭐⭐⭐⭐ 扩散模型作为结构提取工具的思路具有较好的启发性和通用性

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] DiffusionDepth: Diffusion Denoising Approach for Monocular Depth Estimation](diffusiondepth_diffusion_denoising_approach_for_monocular_depth_estimation.md)
- [\[ECCV 2024\] Diffusion Models for Monocular Depth Estimation: Overcoming Challenging Conditions](diffusion_models_for_monocular_depth_estimation_overcoming_challenging_condition.md)
- [\[ECCV 2024\] MVDD: Multi-View Depth Diffusion Models](../3d_generation/mvdd_multi-view_depth_diffusion_models.md)
- [\[ECCV 2024\] P2P-Bridge: Diffusion Bridges for 3D Point Cloud Denoising](../others/p2p-bridge_diffusion_bridges_for_3d_point_cloud_denoising.md)
- [\[ECCV 2024\] Improving Domain Generalization in Self-Supervised Monocular Depth Estimation via Stabilized Adversarial Training](improving_domain_generalization_in_self-supervised_monocular_depth_estimation_vi.md)

</div>

<!-- RELATED:END -->
