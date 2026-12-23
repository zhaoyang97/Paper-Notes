---
title: >-
  [论文解读] 3×2: 3D Object Part Segmentation by 2D Semantic Correspondences
description: >-
  [ECCV 2024][3D表示与场景理解][图像分割] 提出了一种无需训练的3D物体部件分割方法3-By-2，利用扩散模型(DIFT)的2D语义对应关系从已标注2D数据集或少量3D标注对象中迁移部件标签到3D，在zero-shot和few-shot设置下均达到SOTA。 3D物体部件分割在机器人、图形学等领域至关重要…
tags:
  - "ECCV 2024"
  - "3D表示与场景理解"
  - "图像分割"
  - "扩散模型"
  - "semantic correspondence"
  - "training-free"
  - "SAM"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/3d_understanding/3x2_3d_object_part_segmentation_by_2d_semantic_correspondenc/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/3d_understanding/3x2_3d_object_part_segmentation_by_2d_semantic_correspondenc/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# 3×2: 3D Object Part Segmentation by 2D Semantic Correspondences

**会议**: ECCV 2024  
**arXiv**: [2407.09648](https://arxiv.org/abs/2407.09648)  
**代码**: [https://ngailapdi.github.io/projects/3by2/](https://ngailapdi.github.io/projects/3by2/) (项目主页)  
**领域**: 3D表示与场景理解  
**关键词**: 3D part segmentation, diffusion features, semantic correspondence, training-free, SAM  
**网页版**: [https://papernotes.org/ECCV2024/3d_understanding/3x2_3d_object_part_segmentation_by_2d_semantic_correspondenc/](https://papernotes.org/ECCV2024/3d_understanding/3x2_3d_object_part_segmentation_by_2d_semantic_correspondenc/)  

## 一句话总结
提出了一种无需训练的3D物体部件分割方法3-By-2，利用扩散模型(DIFT)的2D语义对应关系从已标注2D数据集或少量3D标注对象中迁移部件标签到3D，在zero-shot和few-shot设置下均达到SOTA。

## 背景与动机
3D物体部件分割在机器人、图形学等领域至关重要，但3D标注数据稀缺且昂贵（现有大规模3D部件数据集如PartNet都是合成的）。现有方法主要依赖语言输入（如PartSLIP用GLIP进行文本驱动的部件检测），但语言描述部件存在天然歧义——同一部件可用不同短语描述，细粒度部件的语言表达尤其困难（如"back_frame_vertical_bar"）。相比之下，图像本身包含丰富的形状、纹理和空间关系信息，不同对象间相似部件的视觉相似性可以直接比较，不受语言表达差异的影响。

## 核心问题
**如何在没有3D标注或语言输入的情况下，利用已有的2D部件分割数据集实现高精度的3D物体部件分割？** 挑战在于：(1) 3D点云的部件边界难以精确确定；(2) 需要灵活适配不同粒度的部件定义；(3) 多视角预测的一致性聚合。

## 方法详解

### 整体框架
输入一个3D查询物体，输出其点云的部件分割标签。Pipeline分四步：
1. 从K个相机视角渲染查询物体的2D RGB图像
2. 对每张渲染图利用2D语义对应关系进行部件分割（标签来自数据库）
3. 通过Mask-Consistency聚合模块融合多视角的2D预测
4. 利用深度信息将2D预测反投影到3D点云

数据库𝒟可以是2D部件数据集（如PACO，用于zero-shot）或少量标注3D物体的多视角渲染（few-shot）。

### 关键设计

1. **基于DIFT的单像素标签迁移**: 对查询图像中的每个前景像素p，利用扩散模型的特征(DIFT)计算与数据库中所有图像所有像素的余弦相似度，找到最佳匹配像素p'并将其标签赋给p。这是首次将扩散模型的语义对应能力用于3D部件分割的标签迁移。为解决计算开销问题，提出**粗到细对应搜索**：先在DIFT的粗特征图上定位最佳匹配区域，再在3×3局部窗口做精细搜索，对800×800图像加速约2000倍。

2. **Non-overlapping 2D Mask Proposal**: SAM能生成高质量边界的mask，但其多粒度输出存在高度重叠。本文提出非重叠mask生成模块：将SAM输出的mask按面积降序排列，小mask叠加在大mask上方，取每个mask的可见部分作为最终的互斥mask。这样既保留了SAM精确的边界，又消除了重叠带来的粒度歧义。

3. **Mask-level Label Transfer（mask级标签迁移）**: 结合前两个模块——在每个非重叠mask内稀疏采样像素做标签迁移，然后在mask内进行加权多数投票（权重为对应匹配的余弦相似度），确定每个mask的整体标签。这比逐像素迁移更高效且边界更清晰，比仅用SAM mask更灵活。

4. **Mask-Consistency Aggregation Module**: 构建无向图G，每个顶点对应某视角中的一个2D mask，跨视角投影到相同3D点的mask之间建立边。通过检测"欠分割"mask（其对应集合中同一视角的mask具有不同标签的情况）并丢弃这些mask的贡献，然后在mask对应集合内做多数投票确定最终标签。直觉：如果某个部件在少数困难视角被错误标记，多视角的多数投票可以纠正；mask级一致性确保同一mask内的点最终获得相同标签。

### 损失函数 / 训练策略
**无训练方法**——不需要任何训练或微调。所有多数投票操作使用0.6的截断阈值。SAM使用64×64网格点采样作为提示。DIFT特征在U-Net第一上采样块提取，时间步t=261，输入空prompt。

## 实验关键数据

### Few-shot on PartNet-Ensembled (45类)

| 数据集 | 指标 | 本文(3-By-2) | PartSLIP++ | 提升 |
|--------|------|------|----------|------|
| PartNetE (17类) | mIoU | 0.604 | 0.574 | +3.0% |
| PartNetE (28类) | mIoU | 0.665 | 0.642 | +2.3% |
| PartNetE (全45类) | mIoU | 0.642 | 0.615 | +2.7% |

### Zero-shot on PartNetE（使用PACO数据库，18类）

| 数据集 | 指标 | 本文 | PartSLIP | 提升 |
|--------|------|------|----------|------|
| PartNetE-PACO overlap | mIoU | 0.430 | 0.341 | +8.9% |

### Few-shot on PartNet Level-3（细粒度，10类）

| 数据集 | 指标 | 本文 | MvDeCor | PartSLIP |
|--------|------|------|---------|----------|
| PartNet L3 | mIoU | 0.281 | 0.277 | 0.125 |

### 消融实验要点
- **Non-overlapping mask vs 原始SAM**: 非重叠模块在所有类别上显著提升（如Bottle从0.004→0.810，Suitcase从0.285→0.813）
- **Mask-consistency vs Point-consistency**: mask级一致性在小部件上提升明显（Printer 0.009→0.085，Clock 0.363→0.458）
- **多类别数据库鲁棒性**: 数据库从1类扩展到8类，Kettle平均mIoU仅从0.815微降到0.752，体现方法的鲁棒性
- **跨类别标签迁移**: 将Chair的wheel标签迁移到Table，wheel的mIoU从0→0.600，同时leg从0.586提升到0.641
- **数据库实例数**: 即使仅用1个标注实例，mIoU也达到0.809（8个实例为0.815），远超PartSLIP的0.200
- **视角数**: 超过10个视角后性能趋于稳定

## 亮点
- **无需训练、无需语言输入**：仅依赖视觉相似性做标签迁移，避免了语言描述部件的歧义问题，特别在细粒度部件上优势明显
- **粗到细对应搜索**：将2D标签迁移的计算开销降低了~2000倍，使高分辨率处理切实可行
- **Non-overlapping mask生成**：简单优雅的设计——按面积降序叠加取可见部分，完美解决SAM多粒度重叠问题
- **跨类别部件迁移能力**：展示了物体部件组合性的有趣发现——椅子的轮子标签可以直接迁移到桌子，暗示物体部件构成有限集合可跨类别共享
- **1个实例即可工作**：few-shot数据库仅需1个标注物体即可达到近似最佳性能

## 局限与展望
- **依赖SAM和DIFT的性能上限**：对于没有明确边缘的部件（如动物/人体部位），SAM的mask质量可能下降
- **需要标定相机或已知渲染参数**：用于3D反投影,对真实场景扫描需要SfM等额外步骤
- **数据库噪声标注问题**：即使对应匹配准确，数据库中的错误标签仍会被传播
- **潜在扩展**：可研究应用于3D场景语义分割或物体分类；可探索用更强的对应模型（如SD3特征、DINOv2+SD联合特征）替代DIFT

## 与相关工作的对比
- **vs PartSLIP/PartSLIP++**: PartSLIP依赖GLIP的文本驱动部件检测，在细粒度部件（如"back_frame_vertical_bar"）上表现差；3-By-2完全基于视觉对应，在PartNet Level-3上领先PartSLIP 15.6%
- **vs MvDeCor**: MvDeCor需要在目标数据分布上预训练+类别级微调，且需要GT深度和法线图；3-By-2无需训练即与之持平(0.281 vs 0.277)
- **vs SAMPro3D+OpenMask3D**: 场景分割方法直接用于部件分割效果差(mIoU 0.146 vs 0.430)，说明3D部件分割需要针对性设计

## 启发与关联
- **扩散特征做语义对应**这一范式非常有价值——不仅可用于部件分割，还可扩展到其他需要cross-instance语义匹配的任务（如人体解析、医学图像的器官对应）
- 跨类别部件迁移的发现启发了一个方向：能否建立统一的"部件词汇表"跨所有物体类别？

## 评分
- 新颖性: ⭐⭐⭐⭐ 首次将扩散模型语义对应用于3D部件分割，但整体思路（multi-view 2D→3D）不算全新
- 实验充分度: ⭐⭐⭐⭐⭐ 多数据集、多设置(zero-shot/few-shot)、全面消融、跨类别实验、实际扫描展示
- 写作质量: ⭐⭐⭐⭐ 结构清晰，图示丰富，方法描述到位
- 价值: ⭐⭐⭐⭐ training-free方法的实用性强，跨类别迁移的发现有启发性

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] Open-Vocabulary 3D Semantic Segmentation with Text-to-Image Diffusion Models](open-vocabulary_3d_semantic_segmentation_with_text-to-image_diffusion_models.md)
- [\[ECCV 2024\] FlashSplat: 2D to 3D Gaussian Splatting Segmentation Solved Optimally](flashsplat_2d_to_3d_gaussian_splatting_segmentation_solved_optimally.md)
- [\[CVPR 2026\] Unlocking 3D Affordance Segmentation with 2D Semantic Knowledge](../../CVPR2026/3d_understanding/unlocking_3d_affordance_segmentation_with_2d_semantic_knowledge.md)
- [\[ICLR 2026\] PartSAM: A Scalable Promptable Part Segmentation Model Trained on Native 3D Data](../../ICLR2026/3d_understanding/partsam_a_scalable_promptable_part_segmentation_model_trained_on_native_3d_data.md)
- [\[ECCV 2024\] DreamDissector: Learning Disentangled Text-to-3D Generation from 2D Diffusion Priors](../3d_generation/dreamdissector_learning_disentangled_text-to-3d_generation_from_2d_diffusion_pri.md)

</div>

<!-- RELATED:END -->
