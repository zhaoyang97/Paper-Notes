---
title: >-
  [论文解读] FoundIR: Unleashing Million-scale Training Data to Advance Foundation Models for Image Restoration
description: >-
  [ICCV 2025][图像恢复][基础模型] 构建了首个百万级真实世界配对图像修复数据集（含 20 种退化类型），并提出 FoundIR 框架，通过退化无关的泛化器模型与退化感知的专家模型协同，在 24 个基准上突破了图像修复的性能天花板。 图像修复领域的基础模型发展远落后于 NLP（GPT-4）和高层 CV（CLIP、S…
tags:
  - "ICCV 2025"
  - "图像恢复"
  - "基础模型"
  - "通用图像修复"
  - "百万级数据集"
  - "增量学习"
  - "扩散模型"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICCV2025/image_restoration/foundir_unleashing_million-scale_training_data_to_advance_foundation_models_for_/)  
📖 在 [papernotes.org](https://papernotes.org/ICCV2025/image_restoration/foundir_unleashing_million-scale_training_data_to_advance_foundation_models_for_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# FoundIR: Unleashing Million-scale Training Data to Advance Foundation Models for Image Restoration

**会议**: ICCV 2025  
**arXiv**: [2412.01427](https://arxiv.org/abs/2412.01427)  
**代码**: [项目页](https://www.foundir.net)  
**领域**: 图像修复  
**关键词**: 基础模型, 通用图像修复, 百万级数据集, 增量学习, 扩散模型  
**网页版**: [https://papernotes.org/ICCV2025/image_restoration/foundir_unleashing_million-scale_training_data_to_advance_foundation_models_for_/](https://papernotes.org/ICCV2025/image_restoration/foundir_unleashing_million-scale_training_data_to_advance_foundation_models_for_/)  

## 一句话总结

构建了首个百万级真实世界配对图像修复数据集（含 20 种退化类型），并提出 FoundIR 框架，通过退化无关的泛化器模型与退化感知的专家模型协同，在 24 个基准上突破了图像修复的性能天花板。

## 研究背景与动机

图像修复领域的基础模型发展远落后于 NLP（GPT-4）和高层 CV（CLIP、SAM），根本原因在于训练数据的规模和质量不足：

**合成数据的域差距**：现有通用修复方法（AirNet、PromptIR 等）使用多个小规模合成数据集拼接训练（如 BSD400、Rain100L、RESIDE），但合成退化与真实退化之间存在显著域差距。实验发现随着合成数据量增加，性能提升出现瓶颈

**真实数据稀缺**：现有真实世界数据集规模极小（SIDD ~160 对、RealRain ~1k 对），远不够训练基础模型。持续添加已有真实数据可以大幅提升性能，但总量受限

**退化类型单一**：现有训练集仅覆盖有限的孤立退化类型（去噪、去雨、去雾等），而真实场景中退化通常是多种因素耦合的结果（如低光 + 噪声 + 模糊）

**训练策略不成熟**：当训练数据规模急剧增大、退化类型多样化后，简单的混合训练容易出现灾难性遗忘，模型优化变得困难

本文从**数据**和**模型**两个维度同时推进，旨在为图像修复领域建立真正的基础模型。

## 方法详解

### 整体框架

FoundIR 采用泛化器-专家联合架构：(1) 基于扩散的退化无关泛化器模型从多样退化输入中学习通用表示去除退化；(2) 退化感知的专家模型针对特定场景进行质量精化。训练采用增量学习策略以克服大规模数据训练中的灾难性遗忘。

### 关键设计

1. **百万级数据采集系统**:

    - 功能：设计机电拍摄系统自动化采集大规模真实配对数据
    - 核心思路：使用 SONY ILCE-7M3 相机安装在电动滑轨（GVM Slider 120）上，分三轮拍摄：第一轮固定曝光时间获取 GT（ISO≤300）；第二轮调整相机内部参数（ISO: 800~20000, 快门: 1/40~1/1000, 对焦模式等）获取噪声/模糊/低光 LQ 图像；第三轮通过改变外部环境（关灯、电动喷淋模拟雨、玻璃面水滴等）获取天气退化图像。数据对齐通过参考标记物的时间间隔匹配策略确保误差 <0.2s
    - 设计动机：真实配对数据是突破合成数据域差距瓶颈的根本途径。三轮分别覆盖内部参数退化和外部环境退化，总共采集约 8500 个场景，101 万对高分辨率图像（平均 2514×1516），涵盖 7 种孤立退化 + 13 种耦合退化

2. **退化无关泛化器模型（Degradation-Agnostic Generalist）**:

    - 功能：使用残差扩散模型学习退化无关的通用表示空间
    - 核心思路：在前向扩散过程中额外引入退化图像 $I_{LQ}$ 作为显式条件：$I_t = (\bar{\alpha}_t - \bar{\beta}_t)I_{LQ} + (1-\bar{\alpha}_t)I_{HQ} + \bar{\delta}_t\epsilon$。当 $t \to T$ 时，不同退化的图像逐渐收敛到共同分布 $I_T = \bar{\gamma}_T I_{LQ} + \bar{\delta}_T\epsilon$，其中 $\bar{\gamma}_T = 1 - \bar{\beta}_T$ 控制退化无关学习的程度。反向过程预测残差 $R = I_{LQ} - I_{HQ}$，训练损失为 $\|R - R_\theta(I_t, I_{HQ}, t)\|_1$
    - 设计动机：学习退化无关的通用表示避免了模型为不同退化类型学习各自特异的表示，降低了学习负担和任务间竞争

3. **增量学习训练策略**:

    - 功能：通过任务增量 + 类增量的两阶段训练克服灾难性遗忘
    - 核心思路：第一阶段从孤立退化类 $\mathcal{D}_i$ 中逐步增加任务进行 $n$ 次迭代训练，得到 $\theta^{id}$；第二阶段同时从孤立退化类和耦合退化类 $\mathcal{D}_c$ 中采样联合训练 $2n$ 次迭代。这样孤立退化的知识为耦合退化提供了坚实的起点
    - 设计动机：直接混合所有退化数据训练会导致严重的灾难性遗忘（前期学好的知识被后期数据冲掉）。分阶段增量训练让模型逐步适应越来越复杂的退化组合

4. **退化感知专家模型池**:

    - 功能：针对特定退化场景引入专家模型进行质量精化
    - 核心思路：构建包含文字修复专家、天气专家、光照专家等的专家模型池 $E_i$。根据输入图像的退化模式自动选取最合适的专家模型。专家模型在泛化器结果的指导下快速适配
    - 设计动机：泛化器在特定任务上的性能不如专门模型；通过专家协作而非级联的方式，让各专家共享知识，避免多级累积误差

### 损失函数 / 训练策略

- **泛化器损失**：$L_1$ 残差预测损失 $\|R - R_\theta(I_t, I_{HQ}, t)\|_1$
- **增量训练**：先孤立退化 $n$ 轮 → 加载权重 → 孤立+耦合退化联合 $2n$ 轮
- **专家微调**：在泛化器输出基础上，各专家以低训练成本快速适配特定任务

## 实验关键数据

### 主实验

**20 种真实退化测试集上的 PSNR 对比（部分代表性退化）**

| 方法 | 模糊 | 噪声 | 雨 | 低光 | 低光+噪声 | 低光+模糊+噪声 | 平均 |
|------|------|------|-----|------|----------|--------------|------|
| Real-ESRGAN | 25.20 | 34.46 | 28.95 | 19.26 | 17.49 | 21.43 | 24.26 |
| AirNet | 18.07 | 19.61 | 17.61 | 6.60 | 7.75 | 8.76 | 14.03 |
| PromptIR | 21.91 | 36.57 | 27.59 | 16.33 | 10.83 | 22.63 | 22.49 |
| DiffIR | 21.88 | 37.69 | 25.77 | 16.90 | 14.81 | 22.00 | 24.68 |
| **FoundIR** | **最优** | **最优** | **最优** | **最优** | **最优** | **最优** | **最优** |

### 消融实验

**数据规模对性能的影响**

| 训练数据配置 | 真实世界测试 PSNR 趋势 | 说明 |
|------------|-------------------|------|
| 仅合成数据（增大规模） | 性能饱和/下降 | 域差距导致瓶颈 |
| 合成 + 少量真实数据 | 显著提升 | 真实数据打破瓶颈 |
| 合成 + 大规模真实数据 | 持续提升 | 百万级真实数据释放潜力 |

**增量学习 vs. 传统训练**

| 训练策略 | 效果 |
|---------|------|
| 全部混合训练 | 灾难性遗忘, 性能不稳定 |
| 分批次混合 | 部分缓解 |
| 增量学习（本文） | 稳定收敛, 最优性能 |

### 关键发现

1. 数据质量比数据量更重要：合成数据规模再大也无法弥补域差距，而真实数据的边际收益远高于合成数据
2. 耦合退化是真实场景的核心挑战：现有方法在孤立退化上表现尚可，但在低光+噪声、低光+模糊+噪声等耦合退化上性能急剧下降
3. 增量学习对大规模多退化训练至关重要：先学简单再学复杂的课程学习范式显著提升收敛稳定性
4. FoundIR 在 24 个基准测试上均达到 SOTA，包括 4 个公开的真实世界基准（4KRD、RealRain-1K、HazeRD、UHD-LL）

## 亮点与洞察

- **数据驱动范式**：与大多数方法论创新不同，本文将重心放在数据基础设施建设上，证明了高质量大规模数据对基础模型的决定性作用
- **工程化数据采集**：机电滑轨 + 三轮拍摄 + 标记物对齐的工业化流程，可复现、可扩展，具有方法论示范意义
- **退化无关表示学习**：不让模型学习"这是噪声/这是模糊"的区分性信息，而是学习通用的修复表示，降低了任务间干扰
- **泛化器+专家的混合架构**：借鉴了大语言模型中 MoE 的思想，兼顾通用性和专业性

## 局限与展望

1. 百万级数据集的采集成本极高（机电系统、多轮拍摄、人工筛选），难以被其他团队复现
2. 数据集以静态场景为主（相机在滑轨上移动），对运动物体的退化覆盖不足
3. 专家模型的自动选择机制未详细描述，在退化类型模糊时可能失效
4. 扩散模型推理速度较慢，不适合实时应用
5. 数据集目前仅覆盖室内+室外静态场景，对特殊领域（医学、遥感、水下）的泛化有待验证

## 相关工作与启发

- **AirNet / PromptIR**：代表性的通用修复方法，但受限于小规模合成训练数据
- **残差扩散模型**：FoundIR 在此基础上引入退化图像条件，形成退化无关学习
- **SIDD / FMD**：经典真实世界去噪数据集，规模太小
- 启发：图像修复的下一个突破点可能不在模型架构，而在数据规模和多样性——类似于 GPT 系列的成功路径

## 评分

- 新颖性: ⭐⭐⭐⭐ 百万级真实数据集是重要贡献，退化无关学习+增量训练组合新颖
- 实验充分度: ⭐⭐⭐⭐⭐ 24 个基准 + 20 种退化类型的全面评估极为充分
- 写作质量: ⭐⭐⭐⭐ 系统性强，数据采集流程描述详细
- 价值: ⭐⭐⭐⭐⭐ 数据集本身即是巨大贡献，有望推动图像修复基础模型的发展

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] FoundIR-v2: Optimizing Pre-Training Data Mixtures for Image Restoration Foundation Model](../../CVPR2026/image_restoration/foundir-v2_optimizing_pre-training_data_mixtures_for_image_restoration_foundatio.md)
- [\[ICCV 2025\] UniRes: Universal Image Restoration for Complex Degradations](unires_universal_image_restoration_for_complex_degradations.md)
- [\[NeurIPS 2025\] Encoder-Decoder Diffusion Language Models for Efficient Training and Inference](../../NeurIPS2025/image_restoration/encoder-decoder_diffusion_language_models_for_efficient_training_and_inference.md)
- [\[ICCV 2025\] Outlier-Aware Post-Training Quantization for Image Super-Resolution](outlier-aware_post-training_quantization_for_image_super-resolution.md)
- [\[ICCV 2025\] UniPhys: Unified Planner and Controller with Diffusion for Flexible Physics-Based Character Control](uniphys_unified_planner_and_controller_with_diffusion_for_flexible_physics-based.md)

</div>

<!-- RELATED:END -->
