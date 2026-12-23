---
title: >-
  [论文解读] CLIP Under the Microscope: A Fine-Grained Analysis of Multi-Object Representation
description: >-
  [CVPR 2025][图像生成][CLIP偏差分析] 系统揭示 CLIP 在多目标场景中的两类偏差——文本编码器偏向先提到的物体、图像编码器偏向大物体，并追溯偏差根源至对比训练过程中训练数据里大物体被先提到的统计规律。 领域现状：CLIP 广泛用于图文对齐、检索、生成引导等任务。虽然已知 CLIP 在组合理解上有不足…
tags:
  - "CVPR 2025"
  - "图像生成"
  - "CLIP偏差分析"
  - "多目标表征"
  - "文本编码器偏差"
  - "对比学习"
  - "ComCO数据集"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/image_generation/clip_under_the_microscope_a_fine-grained_analysis_of_multi-object_representation/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/image_generation/clip_under_the_microscope_a_fine-grained_analysis_of_multi-object_representation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# CLIP Under the Microscope: A Fine-Grained Analysis of Multi-Object Representation

**会议**: CVPR 2025  
**arXiv**: [2502.19842](https://arxiv.org/abs/2502.19842)  
**代码**: [https://clip-oscope.github.io/](https://clip-oscope.github.io/)  
**领域**: 图像生成  
**关键词**: CLIP偏差分析、多目标表征、文本编码器偏差、对比学习、ComCO数据集  
**网页版**: [https://papernotes.org/CVPR2025/image_generation/clip_under_the_microscope_a_fine-grained_analysis_of_multi-object_representation/](https://papernotes.org/CVPR2025/image_generation/clip_under_the_microscope_a_fine-grained_analysis_of_multi-object_representation/)  

## 一句话总结
系统揭示 CLIP 在多目标场景中的两类偏差——文本编码器偏向先提到的物体、图像编码器偏向大物体，并追溯偏差根源至对比训练过程中训练数据里大物体被先提到的统计规律。

## 研究背景与动机

**领域现状**：CLIP 广泛用于图文对齐、检索、生成引导等任务。虽然已知 CLIP 在组合理解上有不足，但其多目标表征的具体偏差模式尚未被系统分析。

**现有痛点**：(1) 多目标场景中 CLIP 的 text embedding 是否忠实编码了所有物体？(2) image embedding 是否均匀表征了不同大小的物体？(3) 这些偏差从何而来？现有工作只关注二目标场景的大致现象，缺乏精细量化和根因分析。

**核心矛盾**：CLIP 应该学到通用的视觉-语言对齐，但其训练数据中存在"大物体先被提到"的统计偏差，对比学习将图像编码器的大小偏差传导到了文本编码器的位置偏差。

**本文目标** 用可控的合成数据集（ComCO）精细量化 CLIP 的多目标偏差，追溯偏差根源，并指出缓解方向。

**切入角度**：在 Blender 中渲染大小/位置/数量可控的多物体场景（72 种 COCO 物体），设计 Text-based Object Retrieval（TOR）和 Image-based Object Retrieval（IOR）两套指标分别量化文本和图像编码器的偏差。

**核心 idea**：用可控合成数据揭示 CLIP 文本编码器的"先入为主"偏差和图像编码器的"大者为王"偏差，并追溯至训练数据中物体大小与提及顺序的统计关联。

## 方法详解

### 整体框架
ComCO 数据集（Blender 渲染 2-5 个物体的场景）→ TOR 评估（多物体文本 vs 各单物体文本的余弦相似度排名）→ IOR 评估（多物体图像 vs 各单物体图像的余弦相似度排名）→ LAION 数据分析追溯训练偏差。

### 关键设计

1. **Text-based Object Retrieval (TOR)**:

    - 功能：量化文本编码器对不同位置物体的关注度
    - 核心思路：给定多物体描述"a horse, a dog, a cat"，计算其 embedding 与"a horse"/"a dog"/"a cat"各自 embedding 的余弦相似度。如果编码器无偏差，各物体应获得相等的相似度
    - 设计动机：CLIP LAION 模型中第 1 个物体获得 63.96% 的检索概率，第 4 个仅 3.76%——严重的"先入为主"

2. **Image-based Object Retrieval (IOR)**:

    - 功能：量化图像编码器对不同大小物体的关注度
    - 核心思路：给定包含一大三小物体的图像，计算其 embedding 与各单物体图像 embedding 的余弦相似度
    - 设计动机：大物体获 85.45% 检索概率，三个小物体分别仅 6.36/5.45/2.73%——CLS token 注意力集中在大物体

3. **偏差根源追溯**:

    - 功能：解释为什么 CLIP 有这些偏差
    - 核心思路：分析 LAION 训练数据发现：(a) 面积更大的物体在 caption 中被更早提到（统计显著）；(b) 对比学习的损失函数理论上可以收敛到仅编码部分物体的不完整表征（给出数学证明）；(c) 训练过程中偏差随训练步数加剧（5 个 checkpoint 验证）
    - 设计动机：SBERT/SimCSE 作为对照实验——它们不做对比图文训练，显示相反的偏差（偏向最后物体），证明偏差确实来自 CLIP 的对比训练过程

### 损失函数 / 训练策略
纯分析论文，不涉及训练。NegCLIP/SugarCrepe 等硬负样本训练方法可减轻但不能消除偏差。

## 实验关键数据

### 主实验

| 模型 | TOR 第1物体 | TOR 第4物体 | IOR 大物体 | IOR 小物体 |
|------|-----------|-----------|----------|----------|
| CLIP LAION | 63.96% | 3.76% | 85.45% | 6.36% |
| CLIP OpenAI | 50.31% | 6.79% | - | - |
| NegCLIP | - | - | 61.67% | 15.00% |
| SugarCrepe | 44.29% | 6.66% | - | - |

### 消融实验

| 对照 | 偏差模式 | 说明 |
|------|---------|------|
| SBERT | 偏向最后物体 | 无对比图文训练 |
| SimCSE | 偏向最后物体 | 无对比图文训练 |
| NegCLIP | 偏差减轻 | 硬负样本训练 |
| 训练 2B→10B 步 | 偏差加剧 | 随训练加深恶化 |

### 关键发现
- **文本偏差 16:1**：第 1 个物体获得检索概率是第 4 个的 17 倍（CLIP LAION）
- **图像偏差 13:1**：大物体获取检索概率是最小物体的 31 倍
- **偏差是对比学习固有的**：数学证明 CLIP 的 InfoNCE 损失可以收敛到不完整的文本表征
- **硬负样本训练可缓解但不根治**：SugarCrepe 将偏差比从 17:1 降到 6.7:1

## 亮点与洞察
- **首次精细量化 CLIP 的多目标偏差**：从"知道有偏差"到"精确度量偏差多严重、偏差从哪来"
- **训练数据→图像编码器→文本编码器的偏差传递链**是重要发现——意味着改善训练数据的描述习惯可能是最根本的解决方案
- **ComCO 数据集**为后续研究提供了标准化的多目标评估工具

## 局限与展望
- ComCO 用合成数据，与真实世界多目标场景存在域差距
- 仅分析了物体大小和提及顺序两个维度，其他因素（如物体显著性、类别频率）未探索
- 未提出具体的去偏差训练方案

## 相关工作与启发
- **vs Winoground / ARO**：这些 benchmark 评估组合理解但不区分偏差来源。ComCO 的可控设计能精确归因
- **vs NegCLIP**：硬负样本训练可减轻偏差，但本文揭示了根本原因在训练数据

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统揭示 CLIP 多目标偏差的根源链条
- 实验充分度: ⭐⭐⭐⭐⭐ 多模型、多维度、对照实验、训练轨迹验证、数学分析
- 写作质量: ⭐⭐⭐⭐⭐ 从现象到归因的逻辑严密
- 价值: ⭐⭐⭐⭐ 对依赖 CLIP 的所有下游任务有重要警示

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] FineLIP: Extending CLIP's Reach via Fine-Grained Alignment with Longer Text Inputs](finelip_clip_long_text_fine_grained.md)
- [\[CVPR 2025\] CTRL-O: Language-Controllable Object-Centric Visual Representation Learning](ctrl-o_language-controllable_object-centric_visual_representation_learning.md)
- [\[CVPR 2025\] FADE: Fine-Grained Erasure in Text-to-Image Diffusion-based Foundation Models](fade_fine_grained_erasure_diffusion.md)
- [\[CVPR 2025\] Fine-Grained Erasure in Text-to-Image Diffusion-based Foundation Models](fine-grained_erasure_in_text-to-image_diffusion-based_foundation_models.md)
- [\[CVPR 2025\] Multi-Group Proportional Representation for Text-to-Image Models](multi-group_proportional_representations_for_text-to-image_models.md)

</div>

<!-- RELATED:END -->
