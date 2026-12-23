---
title: >-
  [论文解读] NOVUM: Neural Object Volumes for Robust Object Classification
description: >-
  [ECCV2024][其他][3D物体表征] 提出 NOVUM 架构，为每个物体类别维护一个由 3D 高斯组成的神经体积表征，通过将图像特征与各类别的高斯特征匹配实现分类，在遮挡/损坏/真实 OOD 场景下相比 ResNet/ViT/Swin 等标准架构分类准确率提升 6-33%，同时支持 3D 位姿估计和可解释性可视化。
tags:
  - "ECCV2024"
  - "其他"
  - "3D物体表征"
  - "鲁棒分类"
  - "3D高斯"
  - "对比学习"
  - "OOD泛化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/others/novum_neural_object_volumes_for_robust_object_classification/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/others/novum_neural_object_volumes_for_robust_object_classification/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# NOVUM: Neural Object Volumes for Robust Object Classification

**会议**: ECCV2024  
**arXiv**: [2305.14668](https://arxiv.org/abs/2305.14668)  
**代码**: [https://github.com/GenIntel/NOVUM](https://github.com/GenIntel/NOVUM)  
**领域**: 其他  
**关键词**: 3D物体表征, 鲁棒分类, 3D高斯, 对比学习, OOD泛化  
**网页版**: [https://papernotes.org/ECCV2024/others/novum_neural_object_volumes_for_robust_object_classification/](https://papernotes.org/ECCV2024/others/novum_neural_object_volumes_for_robust_object_classification/)  

## 一句话总结
提出 NOVUM 架构，为每个物体类别维护一个由 3D 高斯组成的神经体积表征，通过将图像特征与各类别的高斯特征匹配实现分类，在遮挡/损坏/真实 OOD 场景下相比 ResNet/ViT/Swin 等标准架构分类准确率提升 6-33%，同时支持 3D 位姿估计和可解释性可视化。

## 研究背景与动机

**领域现状**：图像分类模型（ResNet, ViT, Swin）在 IID 数据上表现优异，但面对 OOD 数据（遮挡、图像损坏、新场景/纹理/天气）泛化能力大幅下降。

**现有痛点**：标准判别式模型学习的是纠缠的 2D 图像级表征，未显式捕获物体的 3D 组合结构。当物体部分被遮挡或外观变化时，整体表征崩溃。数据增强只能部分缓解问题。

**核心矛盾**：人类视觉被认为依赖 3D 组合式物体表征（analysis-by-synthesis），能从少量可见部分推断整体。现有深度模型缺乏这种归纳偏置。

**本文要解决**：能否通过显式的 3D 组合物体表征增强分类模型的 OOD 鲁棒性？

**切入角度**：受认知科学和 3D 高斯 splatting 启发，为每个类别构建一个"神经物体体积"——由空间分布的 3D 高斯核组成，每个高斯发射特征向量。分类变为特征匹配：哪个类别的高斯与图像特征最匹配。

**核心 idea**：将 3D 组合式物体表征（高斯体积）嵌入神经网络架构，利用局部高斯的独立匹配实现鲁棒分类——即使部分高斯匹配失败（遮挡），其余高斯仍可正确分类。

## 方法详解

### 整体框架
NOVUM 由两部分组成：(1) 共享的特征提取器（ResNet50 + 上采样层），输出 $D=128$ 维特征图；(2) 每个类别一个神经物体体积，由 $K \approx 1100$ 个 3D 高斯核排列在立方体表面上，每个高斯关联一个 $D$ 维特征向量。推理时：backbone 提取特征图 → 对每个类别，将其高斯特征与特征图做匹配 → 匹配分数最高的类别作为预测。

### 关键设计

1. **3D 高斯神经物体体积**:

    - 功能：为每个类别定义约 1100 个 3D 高斯，均匀分布在立方体表面，形成类别级 3D 表征
    - 核心思路：高斯的 3D 位置和协方差固定（不需要精确几何），只学习每个高斯的特征向量 $C_k \in \mathbb{R}^D$。立方体近似物体形状足以编码类别级空间信息
    - 设计动机：基于 Gaussian Splatting 的体积表征天然支持可微渲染（用于位姿估计）和高效匹配（用于分类），且组合结构提供遮挡鲁棒性

2. **三层对比学习损失**:

    - 功能：用 vMF 分布建模特征匹配概率，通过三层对比确保特征判别性
    - 核心思路：对每个可见高斯 $C_k$，其对应的图像特征 $f_{k \to i}$ 应与 $C_k$ 相似度最高，同时与 (i) 同类别其他非邻近高斯、(ii) 其他类别的高斯、(iii) 背景特征保持远离。总 loss 为 InfoNCE 式对比损失
    - 设计动机：单一类间对比不够——同一物体的不同部分也需要有区分性特征，否则匹配退化为全局特征

3. **无几何快速分类推理**:

    - 功能：分类时丢弃 3D 空间结构，仅用高斯特征与图像特征做卷积式匹配
    - 核心思路：对每个像素位置 $i$，计算 $\max_{C_k \in \mathcal{C}_y} f_i \cdot C_k$ 和背景匹配分数，取较大者累加得到类别 $y$ 的总分 $S_y$。预测类别 = $\arg\max_y S_y$
    - 设计动机：保留 3D 结构只对位姿估计必要，分类只需局部特征匹配即可，速度与标准分类器相当（~50 FPS）

### 损失函数 / 训练策略
- 训练需要 3D 位姿标注（用于建立高斯到图像特征的对应关系）
- 高斯特征 $C_k$ 通过动量更新（$\sigma=0.9$）而非梯度反传
- 背景特征集 $\mathcal{B}$（2560 个）通过从最新 batch 重采样更新
- 200 epochs，4× RTX 3090，约 20 小时

## 实验关键数据

### 主实验

**分类准确率（%）**:

| 方法 | P3D+ (IID) | 遮挡 L1 | 遮挡 L2 | 遮挡 L3 | OOD-CV 均值 | 损坏均值 |
|------|-----------|---------|---------|---------|------------|---------|
| ResNet50 | 99.3 | 93.8 | 77.8 | 45.2 | 51.4 | 78.7 |
| ViT-b-16 | 99.3 | 94.7 | 80.3 | 49.4 | 59.0 | 87.6 |
| ConvNeXt | 99.4 | 95.3 | 81.3 | 50.9 | 56.0 | 85.6 |
| **NOVUM** | **99.5** | **97.2** | **88.3** | **59.2** | **85.2** | **91.3** |

关键发现：IID 几乎持平，但 OOD-CV 上 NOVUM 比最佳基线高 **21%**（85.2 vs 64.2）；重度遮挡（L3）高 8.3%。

### 消融实验

| 配置 | L0 | L1 | L2 | L3 |
|------|------|------|------|------|
| 单高斯（无组合结构） | 93.2 | 90.3 | 80.4 | 44.0 |
| 球形 + 无背景特征 | 99.3 | 97.0 | 85.7 | 53.0 |
| 球形 + 背景特征 | 99.3 | 97.0 | 87.9 | 59.0 |
| 立方体 + 背景特征（完整） | **99.5** | **97.2** | **88.3** | **59.2** |

### 关键发现
- **组合结构是核心**：单高斯（无空间组合）比完整模型在 L3 遮挡下低 15.2%，证明局部高斯的独立匹配是鲁棒性的来源
- **背景特征在遮挡场景关键**：无背景特征时 L3 从 59.2% 降到 53.0%，因为遮挡区域无法被正确分配为背景
- **位姿估计也受益**：NOVUM 在 P3D+ 上位姿 $\pi/6$ 准确率 88.2%，超越 NeMo（86.1%），且参数量只有 NeMo 的 1/12
- **分类与位姿高度一致**：IID 下两任务同时正确的比例（89.8%）仅比单独分类低 0.3%

## 亮点与洞察
- **3D 组合表征 = 天然鲁棒**：不是通过数据增强"见过更多 OOD"来提高鲁棒性，而是通过架构设计注入 3D 组合归纳偏置。每个高斯独立匹配使部分遮挡几乎无损——这是标准分类器无法做到的
- **分类推理极简高效**：训练时用 3D 几何建立对应关系，推理时完全丢弃几何信息只做特征匹配（卷积），实现 50 FPS 实时推理。"训练时 3D，推理时 2D"的设计很巧妙
- **可解释性开箱即用**：高斯匹配结果直接可视化为物体部件对应图（颜色编码空间位置），无需额外 CAM/GradCAM 等后处理

## 局限与展望
- **需要 3D 位姿标注**：训练依赖每张图像的物体 3D 位姿 GT，显著限制了可用数据集（目前仅在 PASCAL3D+ 的 12 类上验证）
- **几何形状固定**：所有类别都用同一立方体形状，对类内变形大的类别（如动物）不够精确。可探索可变形高斯分布
- **类别数有限**：仅在 12 类上验证，扩展到 ImageNet 规模（1000 类 × 1100 高斯 = 110 万个特征向量）的可行性未知
- **未结合预训练大模型**：backbone 仅用 ResNet50，若换成 DINOv2 等自监督预训练特征，OOD 鲁棒性可能进一步提升

## 相关工作与启发
- **vs NeMo（Neural Mesh Model）**: NeMo 用网格表面顶点做 render-and-compare 位姿估计，但不做分类。NOVUM 扩展为共享 backbone + 类间对比，同时实现分类和位姿估计，参数量降低 12×
- **vs 标准分类器 + 数据增强**: AugMix 等增强策略能提升损坏鲁棒性但对遮挡帮助有限，NOVUM 的架构级鲁棒性在所有 OOD 类型上一致优越
- **vs Compositional Nets**: 之前的组合模型主要是 2D 的，NOVUM 引入 3D 组合结构是关键创新

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将 3D 高斯体积表征引入图像分类，思路独特且理论推导完整
- 实验充分度: ⭐⭐⭐ 4 个数据集验证 OOD 鲁棒性很充分，但仅 12 类且需位姿标注，规模受限
- 写作质量: ⭐⭐⭐⭐ 数学推导清晰，可视化出色，但符号较密集
- 价值: ⭐⭐⭐⭐ 概念验证价值高——证明 3D 组合归纳偏置能显著提升鲁棒性，但实用性受限于位姿标注需求

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] Category-Agnostic Neural Object Rigging](../../CVPR2025/3d_understanding/category-agnostic_neural_object_rigging.md)
- [\[ECCV 2024\] Zero-Shot Multi-Object Scene Completion](../3d_reconstruction/zero-shot_multi-object_scene_completion.md)
- [\[CVPR 2025\] End-to-End Implicit Neural Representations for Classification](../../CVPR2025/others/end-to-end_implicit_neural_representations_for_classification.md)
- [\[ECCV 2024\] Omni6D: Large-Vocabulary 3D Object Dataset for Category-Level 6D Object Pose Estimation](../localization_slam/omni6d_large-vocabulary_3d_object_dataset_for_category-level_6d_object_pose_esti.md)
- [\[CVPR 2026\] NeuROK: Generative 4D Neural Object Kinematics](../../CVPR2026/3d_generation/neurok_generative_4d_neural_object_kinematics.md)

</div>

<!-- RELATED:END -->
