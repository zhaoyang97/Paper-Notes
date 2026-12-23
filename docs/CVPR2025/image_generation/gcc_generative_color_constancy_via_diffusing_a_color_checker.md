---
title: >-
  [论文解读] GCC: Generative Color Constancy via Diffusing a Color Checker
description: >-
  [CVPR 2025][图像生成][颜色恒常性] GCC 利用预训练扩散模型的图像先验，通过 inpainting 生成反映场景光照的色卡来估计光照颜色，借助 Laplacian 分解保留色卡结构的同时适应光照变化，在跨相机场景中展现出优越的泛化能力。 领域现状：颜色恒常性（Color Constancy）旨在估计场景的光照…
tags:
  - "CVPR 2025"
  - "图像生成"
  - "颜色恒常性"
  - "扩散模型"
  - "色卡生成"
  - "光照估计"
  - "跨相机泛化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/image_generation/gcc_generative_color_constancy_via_diffusing_a_color_checker/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/image_generation/gcc_generative_color_constancy_via_diffusing_a_color_checker/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# GCC: Generative Color Constancy via Diffusing a Color Checker

**会议**: CVPR 2025  
**arXiv**: [2502.17435](https://arxiv.org/abs/2502.17435)  
**代码**: 有（计划开源，含训练推理代码和预训练权重）  
**领域**: 扩散模型  
**关键词**: 颜色恒常性, 扩散模型, 色卡生成, 光照估计, 跨相机泛化  
**网页版**: [https://papernotes.org/CVPR2025/image_generation/gcc_generative_color_constancy_via_diffusing_a_color_checker/](https://papernotes.org/CVPR2025/image_generation/gcc_generative_color_constancy_via_diffusing_a_color_checker/)  

## 一句话总结
GCC 利用预训练扩散模型的图像先验，通过 inpainting 生成反映场景光照的色卡来估计光照颜色，借助 Laplacian 分解保留色卡结构的同时适应光照变化，在跨相机场景中展现出优越的泛化能力。

## 研究背景与动机

**领域现状**：颜色恒常性（Color Constancy）旨在估计场景的光照颜色，以消除色偏实现白平衡。传统方法（灰度世界假设、白色块假设）依赖统计先验，深度学习方法（FC4 等）通过端到端训练直接从图像回归光照向量。

**现有痛点**：现有方法在跨相机场景下泛化能力差，因为不同相机传感器的光谱敏感度不同，同一场景拍出的 RAW 数据差异很大。训练一个相机的数据在另一个相机上测试，性能显著下降。这本质上是一个 domain gap 问题。

**核心矛盾**：直接回归光照向量是一个高度相机特异性的任务（不同传感器的色彩空间不同），而标注数据有限（Gehler 数据集仅 568 张），使得模型难以跨域泛化。

**本文目标** 如何利用大规模预训练模型的通用视觉先验来弥补颜色恒常性领域数据稀缺的问题，并实现跨相机的鲁棒泛化。

**切入角度**：色卡（Macbeth Color Checker）是颜色恒常性的"物理参考标准"——如果知道色卡在当前光照下的颜色变化，就能直接推算光照。作者的关键观察是：预训练的 inpainting 扩散模型对"在场景中放置物体"已经有很好的先验知识，可以引导它生成一个符合当前场景光照条件的色卡。

**核心 idea**：用预训练 inpainting 扩散模型生成场景光照条件下的色卡图像，从生成的色卡颜色直接提取光照估计。

## 方法详解

### 整体框架
GCC 的 pipeline：(1) 在输入图像中放置一个中性色卡的 mask 区域；(2) 用经过微调的 Stable Diffusion Inpainting 模型将该区域填充为反映当前场景光照的色卡；(3) 从生成的色卡中提取颜色值作为光照估计。整个过程利用扩散模型的图像先验来"理解"场景的光照条件，并通过色卡这一已知结构的物理参考来锚定估计。

### 关键设计

1. **单步确定性推断（Single-step Deterministic Inference）**:

    - 功能：高效且可复现地生成反映场景光照的色卡
    - 核心思路：基于 Stable Diffusion 2 Inpainting 模型进行 LoRA 微调。推断时使用 DDIM 调度器，设固定时间步 $t=T$ 并采用 trailing 策略，实现单步确定性生成。不同于标准扩散模型需要多步去噪，这里微调模型直接从噪声一步生成色卡
    - 设计动机：多步采样会引入随机性且速度慢。单步确定性推断既保证了速度（适用于实时白平衡），又消除了随机性对光照估计精度的影响

2. **Laplacian 分解技术（Laplacian Decomposition）**:

    - 功能：在 VAE 潜空间中分离高频结构信息和低频颜色信息
    - 核心思路：在 VAE 编码器输出的潜空间中构建 2 级 Laplacian 金字塔：对每个通道做高斯模糊→提取高频分量（原始-模糊）→下采样→重复。保留高频结构（色卡的网格线、方格形状）但允许低频颜色随场景光照自由变化。用 L=2 级金字塔效果最佳
    - 设计动机：如果不做分解，扩散模型可能改变色卡的结构（方格消失或变形），导致无法提取颜色。Laplacian 分解保证色卡结构清晰的同时，让颜色信息充分反映场景光照

3. **基于 Mask 的数据增强策略（Mask-based Data Augmentation）**:

    - 功能：解决由不精确色卡标注带来的训练困难
    - 核心思路：在 RAW 域中对输入图像做随机 RGB 缩放（[0.6, 1.4]范围内），模拟不同光照条件。对 mask 区域施加局部变换——亮度（[0.8, 2.0]）、饱和度（[0.8, 1.4]）和对比度（[0.8, 1.4]）调整。训练时不需要光照真值，仅需要有色卡的图像。RAW 到 sRGB 的 gamma 校正（$\gamma=1/2.2$）与预训练 VAE 的训练域对齐
    - 设计动机：数据集中色卡标注可能不精确（mask 边界不准），数据量也有限。通过对输入的色彩增强和 mask 区域的独立变换，增加了训练数据的多样性，同时避免了对精确标注的依赖

### 损失函数 / 训练策略
训练使用标准扩散模型损失（噪声预测 MSE），Adam 优化器，初始学习率 $5 \times 10^{-5}$，150 步 warmup 后指数衰减。训练 20000 次迭代，在 A6000 GPU 上完成。推断时从 VAE 解码后做逆 gamma 校正回到线性域进行评估。作者还测试了 SDXL Inpainting + LoRA 的变体（25 步去噪，noise strength=0.6），取 10 次采样的中位数作为最终估计。

## 实验关键数据

### 主实验
主要在 NUS-8 数据集（1736 张，8 台相机）和 Gehler 数据集（568 张，2 台相机）上评估。指标为角度误差（度），越低越好。

跨数据集评估（NUS-8 训练 → Gehler 测试，最严格的泛化场景）：

| 方法 | Mean↓ | Median↓ | Best-25%↓ | Worst-25%↓ |
|------|-------|---------|-----------|------------|
| 传统方法 | ~4-6 | ~3-5 | ~1-2 | ~8-12 |
| GCC (L=2) | **2.35** | **2.02** | **0.78** | **4.57** |

### 消融实验
Laplacian 金字塔级数分析（NUS-8 → Gehler）：

| 金字塔级数 | Mean↓ | Median↓ | Best-25%↓ | Worst-25%↓ |
|-----------|-------|---------|-----------|------------|
| L = 1 | 3.53 | 3.27 | 1.48 | 6.03 |
| **L = 2** | **2.35** | **2.02** | **0.78** | **4.57** |
| L = 3 | 3.16 | 2.83 | 1.25 | 5.62 |

### 关键发现
- L=2 是最优的金字塔级数：L=1 高频保留不足（色卡结构不清晰），L=3 引入过多低频信息干扰颜色生成
- 该方法在跨相机场景下特别有优势，说明扩散模型的先验确实能弥补传感器差异
- 失败案例主要出现在多光源/空间变化光照场景，此时扩散模型倾向于生成"视觉合理"而非"物理准确"的结果
- 对小数据集敏感——数据量过小时生成的色卡结构失真，类似 DreamBooth 的过拟合效应
- SDXL 变体需要多步采样（慢但稳健），SD2 变体可以单步（快且确定性）

## 亮点与洞察
- **范式创新**：将光照估计从"回归"范式转为"生成"范式，利用扩散模型强大的 inpainting 能力"看到"场景光照并"画出"色卡。这种"生成物理参考物"的思路可推广到其他需要标定的视觉任务（如深度估计——生成已知尺寸的参考物）
- **Laplacian 分解的精巧**：在潜空间而非像素空间做频率分解，既利用了 VAE 的压缩表示提高效率，又精确控制了结构保留与颜色自由度的平衡
- **无需光照标注的训练**：颠覆了传统颜色恒常性方法需要精确光照真值的要求，只需要有色卡的图像就能训练。这大大降低了数据收集成本

## 局限与展望
- 多光源/空间变化光照场景下表现不佳：扩散模型有时优先"视觉合理性"而非"物理准确性"
- 对训练数据量敏感：小数据集下色卡结构失真，需要减小 mask 区域
- 色卡放置位置理论上不应影响结果，但边缘区域可能受镜头暗角影响
- 单步推断虽然快，但可能牺牲了一些精度。多步推断的 SDXL 变体可作为高精度替代
- 缺少与最新深度学习颜色恒常性方法的全面对比（主要展示了跨域场景）

## 相关工作与启发
- **vs FC4**: 传统深度学习回归方法，跨相机泛化差。GCC 通过扩散模型的通用先验绕过了传感器特异性问题
- **vs 基于统计的方法**（灰度世界/白色块）：统计假设在真实场景中常常不成立。GCC 利用数据驱动的先验更鲁棒
- **生成式视觉估计的新范式**：不是直接预测目标量，而是生成一个"物理参考"然后从中测量。这个思路在深度估计、法线估计等场景都有潜力

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 用扩散模型生成色卡来估计光照是全新的思路，范式级创新
- 实验充分度: ⭐⭐⭐ 跨数据集实验有说服力，但三折交叉验证和同域对比不够充分，缺少与最新方法的全面比较
- 写作质量: ⭐⭐⭐⭐ 想法清晰易懂，但缓存仅含补充材料，主论文结构无法完全评估
- 价值: ⭐⭐⭐⭐ 为颜色恒常性提供了新范式，跨相机泛化是实际应用的核心需求

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] Color Alignment in Diffusion](color_alignment_in_diffusion.md)
- [\[CVPR 2025\] The Art of Deception: Color Visual Illusions and Diffusion Models](the_art_of_deception_color_visual_illusions_and_diffusion_models.md)
- [\[ECCV 2024\] ColorPeel: Color Prompt Learning with Diffusion Models via Color and Shape Disentanglement](../../ECCV2024/image_generation/colorpeel_color_prompt_learning_with_diffusion_models_via_color_and_shape_disent.md)
- [\[ICCV 2025\] Video Color Grading via Look-Up Table Generation](../../ICCV2025/image_generation/video_color_grading_via_look-up_table_generation.md)
- [\[CVPR 2026\] Too Vivid to Be Real? Benchmarking and Calibrating Generative Color Fidelity](../../CVPR2026/image_generation/too_vivid_to_be_real_benchmarking_and_calibrating_generative_color_fidelity.md)

</div>

<!-- RELATED:END -->
