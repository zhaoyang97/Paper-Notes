---
title: >-
  [论文解读] Beyond Convolution: A Taxonomy of Structured Operators for Learning-Based Image Processing
description: >-
  [CVPR 2025][图像生成][卷积替代算子] 系统性地将学习式图像处理中卷积的替代/扩展算子组织为五大家族（分解型、自适应加权型、基自适应型、积分/核型和注意力型），并从线性、局部性、等变性、计算成本和任务适用性等多个维度进行比较分析。 领域现状：卷积算子是 CNN 的基石，但其本质是固定的、线性的、局部平均操作…
tags:
  - "CVPR 2025"
  - "图像生成"
  - "卷积替代算子"
  - "SVD去噪"
  - "自适应权重卷积"
  - "F-transform"
  - "注意力机制"
  - "分类学"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/image_generation/beyond_convolution_a_taxonomy_of_structured_operators_for_learning-based_image_p/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/image_generation/beyond_convolution_a_taxonomy_of_structured_operators_for_learning-based_image_p/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Beyond Convolution: A Taxonomy of Structured Operators for Learning-Based Image Processing

**会议**: CVPR 2025  
**arXiv**: [2603.12067](https://arxiv.org/abs/2603.12067)  
**代码**: 待确认  
**领域**: 图像处理 / 综述  
**关键词**: 卷积替代算子, SVD去噪, 自适应权重卷积, F-transform, 注意力机制, 分类学  
**网页版**: [https://papernotes.org/CVPR2025/image_generation/beyond_convolution_a_taxonomy_of_structured_operators_for_learning-based_image_p/](https://papernotes.org/CVPR2025/image_generation/beyond_convolution_a_taxonomy_of_structured_operators_for_learning-based_image_p/)  

## 一句话总结

系统性地将学习式图像处理中卷积的替代/扩展算子组织为五大家族（分解型、自适应加权型、基自适应型、积分/核型和注意力型），并从线性、局部性、等变性、计算成本和任务适用性等多个维度进行比较分析。

## 研究背景与动机

**领域现状**：卷积算子是 CNN 的基石，但其本质是固定的、线性的、局部平均操作。

**现有痛点**：卷积的四个结构性限制：线性（不建模非线性交互）、平移等变（对位置依赖统计不敏感）、固定局部性（受限感受野）、均匀加权（不区分边缘与噪声）。

**核心矛盾**：大量替代卷积的工作分散在信号处理、数值线性代数、模糊数学和深度学习多个社区，缺乏统一视角。

**本文目标**：提供系统化分类学框架，让从业者理解何时、为何用什么算子替代卷积。

**切入角度**：以标准卷积的四个结构性质为参考点。

**核心 idea**：算子选择不仅是实现细节，而是基本建模决策，编码信号和任务的先验知识。

## 方法详解

### 整体框架

以标准离散卷积为参考点，按放松的结构性质将替代算子分为五大家族。每个家族给出形式化定义、结构性质分析和任务适用性评估。

### 关键设计

1. **分解型算子（Decomposition-Based）**

    - 功能：用 SVD/HOSVD 对局部 patch 做矩阵/张量分解，阈值化分离结构和噪声
    - 核心思路：对 patch 做 SVD，用网络预测最优阈值截断奇异值
    - 放松性质：均匀加权（改为基于频谱的差异化）+ 引入非线性
    - 适用：图像去噪、压缩，配合 block-matching（BM3D/WNNM）效果好

2. **自适应加权算子（Adaptive Weighted）**

    - 功能：用密度函数逐元素调制卷积核权重
    - 核心思路：外层 DIRECT-L 全局无导数优化求最优密度函数 + 内层 SGD 训练核权重
    - 代表：密度函数卷积、Dynamic Conv（多核聚合）、Deformable Conv（学习采样偏移）
    - 性能：去噪 PSNR +6-7%，分类 Acc +7%，GPU 开销仅 ~7%

3. **基自适应算子（Basis-Adaptive）**

    - 功能：将分析/综合基做为可学习对象
    - 核心思路：F-transform 投影到可优化的模糊分区函数上
    - 扩展：可学习小波变换、剪切波、K-SVD 字典学习
    - 适用：医学影像等物理先验强的场景

4. **积分/核算子（Integral and Kernel Operators）**

    - 功能：将卷积推广为位置依赖和非线性核
    - 代表：FNO、非局部均值
    - 放松：局部性 + 平移等变

5. **注意力算子（Attention-Based）**

    - 功能：完全放弃局部性假设，允许全局依赖
    - 放松：所有四个性质
    - 代价：O(N^2 d) 复杂度

### 损失函数 / 训练策略

综述论文，不涉及单一训练策略。密度函数优化采用双层优化（外层全局优化+内层SGD）。

## 实验关键数据

### 主实验

| 算子家族 | 放松性质 | 典型任务 | 性能亮点 | 计算开销 |
|---------|---------|---------|---------|---------|
| 分解型 | 均匀加权+线性 | 去噪 | WNNM/BM3D级别 | 高(SVD) |
| 自适应加权 | 均匀加权 | 去噪/分类 | PSNR+6-7%, Acc+7% | +7% GPU |
| 基自适应 | 等变+均匀加权 | 医学影像 | 物理先验建模 | 中 |
| 积分/核 | 局部+等变 | PDE求解 | 全局依赖 | 高 |
| 注意力 | 全部 | 通用 | ViT级别 | O(N^2) |

### 消融实验

综述论文，各算子的关键对比来自引用文献中的独立评估。

### 关键发现

- 分解型在去噪中天然有效，SVD 提供信号/噪声分离的物理解释
- 密度函数卷积性价比最高：不增参数量，GPU +7%
- F-transform 在医学影像中有价值，模糊分区函数可编码领域先验
- 不同任务需不同算子，无万能替代

## 亮点与洞察

- 将分散在多个社区的工作统一在系统分类框架下
- 强调"算子选择是建模决策"的观点
- 每个家族都有形式化定义、结构性质分析和任务适用性讨论

## 局限与展望

- 纯综述无新实验验证
- 未覆盖 Mamba/SSM 等最新状态空间模型
- 缺乏实际部署中算子选择的指导流程

## 相关工作与启发

- 密度函数优化的双层结构是有趣范式
- SVD 阈值由网络预测的思路可推广到其他分解方法

## 评分

- **新颖性**: ⭐⭐⭐⭐ 综述框架有系统性价值
- **实验充分度**: ⭐⭐⭐ 纯综述无原始实验
- **写作质量**: ⭐⭐⭐⭐⭐ 结构清晰，形式化定义严谨
- **价值**: ⭐⭐⭐⭐⭐ 填补跨社区认知空白

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] AutoPresent: Designing Structured Visuals from Scratch](autopresent_designing_structured_visuals_from_scratch.md)
- [\[CVPR 2025\] Data-Free Group-Wise Fully Quantized Winograd Convolution via Learnable Scales](data-free_group-wise_fully_quantized_winograd_convolution_via_learnable_scales.md)
- [\[NeurIPS 2025\] FairImagen: Post-Processing for Bias Mitigation in Text-to-Image Models](../../NeurIPS2025/image_generation/fairimagen_post-processing_for_bias_mitigation_in_text-to-image_models.md)
- [\[CVPR 2025\] Zero-Shot Image Restoration Using Few-Step Guidance of Consistency Models (and Beyond)](zero-shot_image_restoration_using_few-step_guidance_of_consistency_models_and_be.md)
- [\[CVPR 2025\] Learning Flow Fields in Attention for Controllable Person Image Generation](learning_flow_fields_in_attention_for_controllable_person_image_generation.md)

</div>

<!-- RELATED:END -->
