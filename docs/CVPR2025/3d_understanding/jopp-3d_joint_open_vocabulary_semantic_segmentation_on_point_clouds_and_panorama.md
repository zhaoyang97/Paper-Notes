---
title: >-
  [论文解读] JOPP-3D: Joint Open Vocabulary Semantic Segmentation on Point Clouds and Panoramas
description: >-
  [CVPR 2025][3D表示与场景理解][开放词汇分割] 提出 JOPP-3D 框架，通过将全景图切线分解为透视图像、利用 SAM+CLIP 进行3D实例-语义对齐，首次实现对3D点云和全景图像的联合开放词汇语义分割，在 Stanford-2D-3D-s 和 ToF-360 数据集上超越现有方法。 领域现状：语义分割方法通常受限于…
tags:
  - "CVPR 2025"
  - "3D表示与场景理解"
  - "开放词汇分割"
  - "点云语义分割"
  - "全景图像"
  - "视觉语言模型"
  - "跨模态对齐"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/3d_understanding/jopp-3d_joint_open_vocabulary_semantic_segmentation_on_point_clouds_and_panorama/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/3d_understanding/jopp-3d_joint_open_vocabulary_semantic_segmentation_on_point_clouds_and_panorama/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# JOPP-3D: Joint Open Vocabulary Semantic Segmentation on Point Clouds and Panoramas

**会议**: CVPR 2025  
**arXiv**: [2603.06168](https://arxiv.org/abs/2603.06168)  
**代码**: 待确认  
**领域**: 3D表示与场景理解  
**关键词**: 开放词汇分割, 点云语义分割, 全景图像, 视觉语言模型, 跨模态对齐  
**网页版**: [https://papernotes.org/CVPR2025/3d_understanding/jopp-3d_joint_open_vocabulary_semantic_segmentation_on_point_clouds_and_panorama/](https://papernotes.org/CVPR2025/3d_understanding/jopp-3d_joint_open_vocabulary_semantic_segmentation_on_point_clouds_and_panorama/)  

## 一句话总结
提出 JOPP-3D 框架，通过将全景图切线分解为透视图像、利用 SAM+CLIP 进行3D实例-语义对齐，首次实现对3D点云和全景图像的联合开放词汇语义分割，在 Stanford-2D-3D-s 和 ToF-360 数据集上超越现有方法。

## 研究背景与动机
**领域现状**：语义分割方法通常受限于2D图像或3D点云的单一模态，依赖预定义类别的大规模标注数据

**现有痛点**：(a) 固定标签模型无法泛化到新类别；(b) VLM（如 CLIP、SAM）在透视图上效果好但无法直接应用于全景图（几何畸变）或3D点云；(c) 现有方法没有联合处理全景图和3D点云的开放词汇分割

**核心矛盾**：全景图提供360°覆盖但有畸变，3D点云有几何保真度但缺少纹理语义——两者互补但未被统一利用

**本文目标**：在无标注数据的条件下，对全景图和3D点云同时进行语言驱动的语义分割

**切入角度**：将全景图切线分解为20个透视子图（正二十面体投影），使VLM可以直接处理，再通过深度对应关系将3D语义传播回全景域

**核心 idea**：切线分解破解全景畸变 + 3D实例mask聚合CLIP特征 + 深度对应传播语义标签

## 方法详解

### 整体框架
输入为场景的全景RGB-D图像集（含位姿），输出为3D点云和全景图像的密集语义分割图。三步流程：(1) 切线分解：全景图→20个透视子图+3D点云；(2) 3D实例提取+CLIP语义对齐；(3) 3D到全景语义反投影。

### 关键设计

1. **切线分解（Tangential Decomposition）**:

    - 功能：将全景图投影到正二十面体的20个面上，生成透视子图
    - 核心思路：用 100° FoV（比前人73.1°更宽）的透视投影，将全景球面映射到各面上：$(x_r,y_r,z_r) = R_{r,local}[(i_r-W/2)/f, (j_r-H/2)/f, 1]^T$，再转为球面坐标采样全景图像和深度。深度通过 Z-depth 校正确保几何精度。每面有视角重叠，减少边界不连续
    - 设计动机：VLM 设计用于透视图，直接处理全景畸变效果差；正二十面体20面提供均匀覆盖和面间重叠

2. **3D实例提取与语义对齐**:

    - 功能：从3D点云提取类别无关的实例，用CLIP赋予开放词汇语义
    - 核心思路：用 Mask3D（监督式）或 SAM3D（无监督式）提取3D实例mask $\mathcal{M}_j$ → 将3D点投影到切线透视图上获取2D坐标 → 选择Top-K匹配最多的视角 → 用SAM在2D上分割实例裁剪 → CLIP编码masked裁剪 → K个视角CLIP特征平均得到实例语义嵌入 $\mathbf{e}_j^{3D}$
    - 设计动机：逐点CLIP嵌入噪声大，实例级聚合更稳定；mask裁剪避免了周围物体的语义污染。实验证明全裁剪比masked裁剪mIoU低5.1个点，说明背景信息会严重干扰CLIP特征。多视角聚合（K个视角）进一步提升鲁棒性，辩证了“看得越多越准”的直觉

3. **3D到全景语义传播**:

    - 功能：将3D语义标签反投影回全景图像
    - 核心思路：将全景深度像素通过逆投影转到3D坐标 $\mathbf{X}^p(u,v) = R^p \Pi^{-1}(u,v,D^p(u,v)) + \mathbf{t}^p$，最近邻匹配语义点云获取标签。对于门廊/走廊等深度不连续区域，引入相邻全景间的深度对应一致性，用深度差 $< \delta_d$ 匹配像素传播标签
    - 设计动机：直接最近邻在深度不连续处会产生不完整分割，跨场景深度对应有效填补空洞

### 训练策略
提出两种范式：(1) 弱监督版（使用预训练 Mask3D 做实例提取）；(2) 无监督版（使用 SAM3D 零训练实例提取）。语义对齐完全基于 CLIP 零样本能力，不需要任何语义标签。推理阶段，给定文本类别列表通过 CLIP 文本编码器获取文本嵌入，与实例语义嵌入计算余弦相似度完成开放词汇分类。Top-K 视角选取的 K=5，切线面的分辨率为 480×480，深度对应阈值 $\delta_d=0.1$m。

## 实验关键数据

### 主实验（Stanford 2D-3D-s）

| 方法 | 3D mIoU↑ | 2D mIoU↑ | 类型 |
|------|---------|---------|------|
| PointNet (闭集) | 41.1 | — | 监督 |
| OpenScene | 46.5 | — | 开放词汇 |
| **JOPP-3D (Mask3D)** | **57.2** | **48.3** | 弱监督 |
| **JOPP-3D (SAM3D)** | **51.8** | **43.7** | 无监督 |
| OPS (全景) | — | 37.2 | 开放词汇 |

### ToF-360 数据集

| 方法 | 3D mIoU↑ | 2D mIoU↑ |
|------|---------|----------|
| OpenScene | 38.7 | — |
| JOPP-3D (Mask3D) | 44.9 | 39.5 |
| JOPP-3D (SAM3D) | 41.2 | 36.8 |

### 消融实验

| 配置 | 3D mIoU | 说明 |
|------|---------|------|
| Full (masked crop) | 57.2 | 完整模型 |
| w/o mask (full crop) | 52.1 | 不mask裁剪→语义污染 |
| K=1 视角 | 49.8 | 减少视角聚合→特征不稳定 |
| 立方体投影 | 50.3 | vs 正二十面体→覆盖不均 |

### 关键发现
- 联合3D+全景分割比单独3D或2D方法都好——跨模态信息互相补充，3D提供几何结构，2D提供纹理语义
- Masked crop vs full crop 差异显著（+5.1 mIoU），证明mask裁剪对CLIP嵌入质量至关重要
- 正二十面体切线分解优于立方体投影——20面更均匀，100° FoV 提供更好的上下文覆盖，而立方体眄6个面在边角处有严重畸变
- 弱监督版（Mask3D）性能更优但需要预训练数据，无监督版（SAM3D）完全训练无关但略低，两种范式满足不同部署需求
- 深度对应传播在门廊/走廊等深度不连续处效果显著，填补了~8%的标签空洞

## 亮点与洞察
- **切线分解**是处理全景图+VLM的优雅方案：不需要训练变形适配器，纯几何变换加训练无关。这一思路可推广到任何需要在全景图上使用透视预训练模型的场景
- **3D→2D→CLIP→3D 的环路**设计巧妙：3D提供空间结构，2D提供语义识别能力，两者通过投影/反投影关联
- **深度对应传播**解决了相邻场景边界处的语义不连续，虽然简单但很实用

## 局限与展望
- 依赖输入深度图精度——深度估计误差会传播到3D重建和语义传播
- 3D实例提取仍是瓶颈——Mask3D需要预训练，SAM3D需要合理的超参数
- 最近邻语义传播（Eq.13-14）在复杂几何区域可能不准确
- 仅在室内场景验证，户外大尺度场景的适用性未知
- 切线分解生成20个子图，每个都需过SAM+CLIP，推理开销较高，难以实时应用

## 相关工作与启发
- **vs OpenScene**: 同为3D开放词汇分割，但OpenScene不处理全景图且逐点CLIP嵌入噪声大。JOPP-3D通过实例级聚合和全景联合分割取得更高mIoU
- **vs OPS**: 全景开放词汇分割，但需要训练变形适配器且不做3D。JOPP-3D训练无关且3D+2D联合
- **vs OpenMask3D**: 侧重3D实例分割，本文侧重场景级语义分割覆盖墙壁/地板等大结构
- **与 LEGaussians 的区别**：LEGaussians 通过语言嵌入高斯做开放词汇3D理解，需要训练3D表示；JOPP-3D 完全训练无关，直接利用2D VLM能力

## 评分
- 新颖性: ⭐⭐⭐⭐ 首次联合全景+3D开放词汇分割，切线分解有工程创新
- 实验充分度: ⭐⭐⭐⭐ 两个数据集+消融+弱监督/无监督对比
- 写作质量: ⭐⭐⭐⭐ 方法描述清晰，公式完整
- 价值: ⭐⭐⭐⭐ 对室内场景理解有实际应用价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] Mosaic3D: Foundation Dataset and Model for Open-Vocabulary 3D Segmentation](mosaic3d_foundation_dataset_and_model_for_open-vocabulary_3d_segmentation.md)
- [\[CVPR 2025\] Masked Point-Entity Contrast for Open-Vocabulary 3D Scene Understanding](masked_point-entity_contrast_for_open-vocabulary_3d_scene_understanding.md)
- [\[CVPR 2025\] SeeGround: See and Ground for Zero-Shot Open-Vocabulary 3D Visual Grounding](seeground_see_and_ground_for_zero-shot_open-vocabulary_3d_visual_grounding.md)
- [\[NeurIPS 2025\] Segment then Splat: Unified 3D Open-Vocabulary Segmentation via Gaussian Splatting](../../NeurIPS2025/3d_understanding/segment_then_splat_unified_3d_open-vocabulary_segmentation_via_gaussian_splattin.md)
- [\[ECCV 2024\] Open-Vocabulary 3D Semantic Segmentation with Text-to-Image Diffusion Models](../../ECCV2024/3d_understanding/open-vocabulary_3d_semantic_segmentation_with_text-to-image_diffusion_models.md)

</div>

<!-- RELATED:END -->
