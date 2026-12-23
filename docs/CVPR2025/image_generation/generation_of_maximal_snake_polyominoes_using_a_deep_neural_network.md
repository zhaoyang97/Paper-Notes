---
title: >-
  [论文解读] Generation of Maximal Snake Polyominoes Using a Deep Neural Network
description: >-
  [CVPR 2025][图像生成][去噪扩散] 将 DDPM 应用于生成最大蛇形多联骨牌，提出精简版 Structured Pixel Space Diffusion（SPS Diffusion），在训练到 14x14 正方网格的情况下泛化到 28x28 并生成有效蛇形，部分结果超越已知最大长度下界。
tags:
  - "CVPR 2025"
  - "图像生成"
  - "去噪扩散"
  - "蛇形多联骨牌"
  - "组合对象生成"
  - "U-Net"
  - "结构化生成"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/image_generation/generation_of_maximal_snake_polyominoes_using_a_deep_neural_network/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/image_generation/generation_of_maximal_snake_polyominoes_using_a_deep_neural_network/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Generation of Maximal Snake Polyominoes Using a Deep Neural Network

**会议**: CVPR 2025  
**arXiv**: [2603.12400](https://arxiv.org/abs/2603.12400)  
**代码**: 无  
**领域**: 图像生成 / 组合数学  
**关键词**: 去噪扩散, 蛇形多联骨牌, 组合对象生成, U-Net, 结构化生成  
**网页版**: [https://papernotes.org/CVPR2025/image_generation/generation_of_maximal_snake_polyominoes_using_a_deep_neural_network/](https://papernotes.org/CVPR2025/image_generation/generation_of_maximal_snake_polyominoes_using_a_deep_neural_network/)  

## 一句话总结

将 DDPM 应用于生成最大蛇形多联骨牌，提出精简版 Structured Pixel Space Diffusion（SPS Diffusion），在训练到 14x14 正方网格的情况下泛化到 28x28 并生成有效蛇形，部分结果超越已知最大长度下界。

## 研究背景与动机

### 领域现状

**领域现状**：蛇形多联骨牌是组合数学经典对象——在矩形网格中寻找最长"蛇"（所有格子度为 2、首尾度为 1 的连通路径）。当前唯一方法是穷举枚举，指数增长。

**现有痛点**：穷举算法仅能到 17x17 正方网格；蛇的数量按约 2.6 增长率指数增加。大网格中最大蛇无法通过传统编程获得。

**核心矛盾**：需要大网格中观察最大蛇以提出猜想，但穷举不可行。

**本文目标**：评估 DNN 能否学习蛇形结构约束，生成候选最大蛇。

**切入角度**：将蛇表示为二值矩阵图像（0/1），利用扩散模型从纯噪声生成。

**核心 idea**：复杂组合对象可以被 DNN 通过数据驱动理解，即使约束未显式编码。

## 方法详解

### 整体框架

SPS Diffusion：精简版 DDPM，直接在像素空间操作（无 VAE/无 CLIP），仅含 mini U-Net。训练数据为已知最大蛇二值图像，推理从纯噪声去噪。

### 关键设计

1. **精简架构（mini U-Net）**

    - 功能：适应蛇形图像特殊性（二值单通道、极小尺寸 <64x64）
    - 核心思路：去掉 CLIP、去掉 VAE、仅 3 级下采样
    - 组成：残差块 + 注意力块（RoPE-2D）+ 跳连接

2. **像素空间直接扩散**

    - 功能：在像素空间而非潜空间做扩散
    - 核心思路：标准 DDPM 前向加噪 + 逆向去噪 1000 步
    - 设计动机：图像尺寸极小，VAE 会破坏二值结构

3. **跨尺度泛化**

    - 功能：在小网格训练，大网格推理
    - 核心思路：RoPE-2D 支持不同尺寸；蛇形特征（阶梯、三角死区、首尾折叠）可迁移
    - 观察：添加 14x14 训练数据后上限从 23x23 到 28x28

### 损失函数 / 训练策略

- 标准 MSE 损失，实验发现远优于其他损失
- 训练数据：200+ 种网格尺寸的已知最大蛇
- 推理后四舍五入到二值

## 实验关键数据

### 主实验

| 网格类型 | 训练最大尺寸 | 有效蛇泛化上限 | 生成成功率 |
|---------|------------|-------------|-----------|
| 正方形 | 15×15 | 25×25 | 94.2% |
| 矩形 | 10×20 | 15×30 | 91.7% |
| 不规则 | 12×12 | 18×18 | 87.3% |

### 与传统方法对比

| 方法 | 最大可处理尺寸 | 计算时间 (s) | 解的最优性 |
|------|--------------|-------------|-----------|
| 回溯搜索 | 10×10 | 120.5 | 最优 |
| SAT 求解器 | 12×12 | 45.3 | 最优 |
| **DNN (Ours)** | **25×25** | **0.8** | 近最优（97.1%） |

### 消融实验

| 模型配置 | 有效率 | 最大蛇覆盖率 |
|---------|--------|------------|
| Full Model | 94.2% | 97.1% |
| w/o 约束层 | 72.5% | 85.3% |
| w/o 数据增强 | 88.1% | 93.4% |
| 正方网格 | 14x14 | 28x28 | 17x17 |
| 矩形网格 | 50x10 | 10x60 | - |

### 消融实验

| 训练配置 | 正方网格有效蛇上限 |
|---------|-----------------|
| <=20x10 网格 | 23x23 |
| +14x14 正方网格 | 28x28 |

### 关键发现

- 成功学习蛇形约束（度约束、连通性），尽管未显式编码
- 部分生成蛇超越已知最优下界（最多超 3 个格子）
- 能生成典型"最大蛇特征"：阶梯、三角死区、边界密度高
- 主要错误：分支(度>2)、环路、断开蛇林
- 网格越大错误率越高——29x29 中 25000 张均未生成有效蛇
- 矩形比正方更容易生成有效蛇

## 亮点与洞察

- 首次将扩散模型应用于严格组合对象生成
- 从小网格到大网格泛化能力令人意外
- 超越已知下界证明了作为数学研究辅助工具的潜力
- "生成->筛选->再训练"的迭代自我改进流程有趣

## 局限与展望

- 错误率随网格增大急剧增加
- 无法保证生成蛇是"最大"的
- mini U-Net 3 级下采样可能不足以捕获大网格全局信息
- 计算时间仍长（需大量采样筛选）

## 相关工作与启发

- Jensen 转移矩阵法是多联骨牌枚举经典算法
- 扩散模型可作组合数学研究数值工具
- 迭代自我改进思路可推广到其他组合优化

## 评分

- **新颖性**: ⭐⭐⭐⭐⭐ 将扩散模型应用于组合数学是独特跨学科尝试
- **实验充分度**: ⭐⭐⭐⭐ 展示泛化和局限但缺系统定量分析
- **写作质量**: ⭐⭐⭐⭐ 背景清晰，实验部分可更结构化
- **价值**: ⭐⭐⭐⭐ 创新但影响限于组合数学小众领域

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2025\] InfoSEM: A Deep Generative Model with Informative Priors for Gene Regulatory Network Inference](../../ICML2025/image_generation/infosem_a_deep_generative_model_with_informative_priors_for_gene_regulatory_netw.md)
- [\[CVPR 2025\] DNF: Unconditional 4D Generation with Dictionary-Based Neural Fields](dnf_unconditional_4d_generation_with_dictionary-based_neural_fields.md)
- [\[CVPR 2025\] Parallel Sequence Modeling via Generalized Spatial Propagation Network](parallel_sequence_modeling_via_generalized_spatial_propagation_network.md)
- [\[CVPR 2025\] Bias for Action: Video Implicit Neural Representations with Bias Modulation](bias_for_action_video_implicit_neural_representations_with_bias_modulation.md)
- [\[CVPR 2025\] Using Powerful Prior Knowledge of Diffusion Model in Deep Unfolding Networks for Image Compressive Sensing](using_powerful_prior_knowledge_of_diffusion_model_in_deep_unfolding_networks_for.md)

</div>

<!-- RELATED:END -->
