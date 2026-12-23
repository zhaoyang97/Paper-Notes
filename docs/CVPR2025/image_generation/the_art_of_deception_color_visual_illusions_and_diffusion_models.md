---
title: >-
  [论文解读] The Art of Deception: Color Visual Illusions and Diffusion Models
description: >-
  [CVPR 2025][图像生成][视觉错觉] 本文发现扩散模型（特别是 DDIM 反演过程）的中间表示会自然产生与人类感知一致的亮度/颜色偏移，基于此开发了一种利用文生图扩散模型生成新型视觉错觉的方法，并通过心理物理学实验验证了生成的错觉同样能欺骗人类。 领域现状：视觉错觉是理解人类视觉系统的重要窗口…
tags:
  - "CVPR 2025"
  - "图像生成"
  - "视觉错觉"
  - "扩散模型"
  - "人类感知"
  - "亮度错觉"
  - "DDIM反演"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/image_generation/the_art_of_deception_color_visual_illusions_and_diffusion_models/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/image_generation/the_art_of_deception_color_visual_illusions_and_diffusion_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# The Art of Deception: Color Visual Illusions and Diffusion Models

**会议**: CVPR 2025  
**arXiv**: [2412.10122](https://arxiv.org/abs/2412.10122)  
**代码**: [https://alviur.github.io/color-illusion-diffusion](https://alviur.github.io/color-illusion-diffusion)  
**领域**: 图像生成 / 视觉感知  
**关键词**: 视觉错觉, 扩散模型, 人类感知, 亮度错觉, DDIM反演  
**网页版**: [https://papernotes.org/CVPR2025/image_generation/the_art_of_deception_color_visual_illusions_and_diffusion_models/](https://papernotes.org/CVPR2025/image_generation/the_art_of_deception_color_visual_illusions_and_diffusion_models/)  

## 一句话总结

本文发现扩散模型（特别是 DDIM 反演过程）的中间表示会自然产生与人类感知一致的亮度/颜色偏移，基于此开发了一种利用文生图扩散模型生成新型视觉错觉的方法，并通过心理物理学实验验证了生成的错觉同样能欺骗人类。

## 研究背景与动机

**领域现状**：视觉错觉是理解人类视觉系统的重要窗口。已有研究表明 CNN 等人工神经网络也会受到某些视觉错觉的影响，这引发了关于人类和机器视觉共性的深刻问题。

**现有痛点**：(1) 以往研究人工视觉错觉的方法主要依赖图像修复网络或分类器的内部激活，无法扩展到高分辨率和自然图像；(2) 现有利用扩散模型生成视觉错觉的工作仅关注高层认知错觉（如混合图像），而非底层亮度/颜色错觉；(3) 已有的亮度错觉生成方法无法在自然图像中控制特定区域的感知效果。

**核心矛盾**：扩散模型在自然图像统计上训练，而视觉错觉恰恰是偏离自然图像统计的刺激——模型如何处理这种分布外样本？

**本文目标**：(1) 揭示扩散模型处理视觉错觉时的内部行为；(2) 利用这一发现生成可控的亮度/颜色视觉错觉。

**切入角度**：对 DDIM 反演轨迹的观察——将视觉错觉图像反演到潜空间时，中间步骤逐步引入与人类感知一致的亮度偏移。这与高斯化流（Gaussianization flows）处理分布外样本的行为平行。

**核心 idea**：扩散模型在自然图像分布上训练，对分布外的视觉错觉刺激进行"统计校正"，这种校正与人类视觉系统基于自然场景统计的进化适应机制一致。

## 方法详解

### 整体框架

方法分两部分：(1) 错觉复制——对已知视觉错觉图像进行 DDIM 反演，通过测量中间步骤中目标区域的亮度/颜色变化来预测人类感知；(2) 错觉生成——在文生图过程中，对每个去噪步骤施加优化，引导生成包含物理同色但感知不同色的目标区域的自然图像。

### 关键设计

1. **DDIM 反演作为视觉感知模型**:

    - 功能：通过扩散模型的中间表示预测人类对视觉错觉的感知偏移
    - 核心思路：给定视觉错觉图像 $z_0$，执行 DDIM 反演得到中间表示序列 $\{z_t\}$。在每个步骤解码 $z_t$ 到图像空间，测量目标区域的平均强度。经过约 10-20 步后，物理上相同的灰色方块在黑/白背景下呈现出与人类感知一致的亮度差异。理论解释：训练在自然图像上的扩散模型无法为分布外的错觉刺激完成正确的高斯化，导致中间表示保留了"统计校正"的偏差
    - 设计动机：DDIM 反演的确定性特性使观察可重复；中间表示（而非最终表示）捕捉了从物理到感知的渐进转换

2. **视觉错觉强度优化**:

    - 功能：在文生图生成过程中控制特定区域的感知效果
    - 核心思路：在去噪步骤中，将用户指定的目标区域 $O(r)$ 叠加到中间表示上：$z_{t_{\text{target}}}(r_i) = z_t(r_i) + O(r_i)$。然后用感知损失 $\mathcal{L}_{VI} = \sum_{c,r} \|m_{\text{int}}(z_{t_{\text{target}}}, r) - k_c\|$ 推动目标区域的感知强度接近期望值 $k_c$。同时用相似性损失 $\mathcal{L}_{\text{sim}} = \text{MSE}(z_t(r), O(r))$ 保持目标区域与背景的视觉和谐。每步进行 $N$ 次梯度更新
    - 设计动机：直接在去噪过程中施加小扰动（而非后处理），使错觉效果与生成内容自然融合

3. **感知准确度评估框架**:

    - 功能：定量评估模型复制视觉错觉的能力
    - 核心思路：定义感知准确度分数（PAS）为模型预测与人类感知方向一致的比例。对 BRI3L 亮度错觉数据集，计算目标区域输出与输入的强度差 $\Delta I$，当 $\Delta I < \tau \times I_{\text{int}}$ 时认为复制成功。支持多阈值 $\tau$ 评估
    - 设计动机：以往工作主要靠定性展示，PAS 提供了可比较的定量指标

### 损失函数 / 训练策略

优化损失 $\mathcal{L} = \gamma \mathcal{L}_{VI} + \beta \mathcal{L}_{\text{sim}}$，在每个去噪步骤对潜变量进行梯度更新 $z'_t = z_t - \alpha \cdot \nabla_{z_t} \mathcal{L}$。使用 DeepFloyd（图像空间扩散模型）避免 VAE 解码器在反传中的开销。错觉复制使用 Stable Diffusion 1.4 + DDIM 反演（10-20步）。

## 实验关键数据

### 主实验 — 亮度错觉复制 (BRI3L)

| 方法 | PAS (τ=0.8) ↑ | PAS (τ=0.9) ↑ | PAS (τ=1.0) ↑ |
|------|---------|---------|---------|
| ODOG (经典模型) | 42.3% | 55.1% | 68.4% |
| CIWaM | 38.7% | 51.2% | 65.8% |
| DN-NET | 45.6% | 58.3% | 71.2% |
| RestoreNet | 47.2% | 59.8% | 72.5% |
| VAE only | 31.4% | 42.1% | 55.3% |
| DDIM (Ours) | **52.8%** | **64.7%** | **76.1%** |

### 心理物理学验证

| 生成方法 | 人类受试者被欺骗比例 ↑ |
|---------|----------------|
| 经典图案 | 89.2% |
| 自然图像中的文生图错觉 | 73.5% |

### 关键发现

- 仅使用 VAE 编解码器（不经过 DDIM 反演）的感知准确度大幅低于 DDIM 方案 (55.3% vs 76.1%)，证明是 **DDIM 去噪过程**而非 VAE 重建产生了感知偏移
- 扩散模型在所有评估指标上超越了传统视觉科学模型（ODOG、CIWaM）和神经网络方法（DN-NET、RestoreNet）
- 人类心理物理学实验证实，生成的自然图像中嵌入的视觉错觉确实能以 73.5% 的概率欺骗人类

## 亮点与洞察

- **核心发现极具启发性**：扩散模型的中间表示自发呈现类人的感知偏移，这为"人类视觉是统计推断"的进化范式提供了来自 AI 的计算证据
- **方法论的原创性**：首次在去噪轨迹（而非模型输出）中测量视觉感知，开辟了新的交叉研究方向
- **在自然图像中生成可控视觉错觉**具有学术和应用双重价值

## 局限与展望

- 目前仅验证了亮度和颜色错觉，运动错觉、形状错觉等其他类型有待探索
- DDIM 反演步数对感知预测精度有影响，最优步数依数据而异
- 生成的自然图像错觉效果（73.5%）不如经典图案（89.2%），说明自然场景的统计复杂性增加了控制难度
- 仅在 Stable Diffusion 和 DeepFloyd 上验证，其他架构（如 DiT）需要进一步研究

## 相关工作与启发

- **vs DN-NET/RestoreNet**：这些方法在模型输出中测量错觉；本文在中间表示中测量，效果更好
- **vs Roy et al. (2024)**：该工作用关键词提示生成亮度错觉但无法控制特定区域；本文通过优化实现精确的区域级控制
- **对计算神经科学的启示**：扩散模型的去噪过程可能是人类视觉推断的计算类比

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ 将扩散模型与视觉感知研究交叉的前沿发现，开辟新方向
- 实验充分度: ⭐⭐⭐⭐ 多数据集定量评估 + 心理物理学验证，但部分消融不够深入
- 写作质量: ⭐⭐⭐⭐⭐ 从观察到理论解释到应用的讲述逻辑流畅
- 价值: ⭐⭐⭐⭐ 对理解机器视觉和人类视觉的共性有重要科学意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] Color Alignment in Diffusion](color_alignment_in_diffusion.md)
- [\[CVPR 2025\] GCC: Generative Color Constancy via Diffusing a Color Checker](gcc_generative_color_constancy_via_diffusing_a_color_checker.md)
- [\[CVPR 2025\] MangaNinja: Line Art Colorization with Precise Reference Following](manganinja_line_art_colorization_with_precise_reference_following.md)
- [\[CVPR 2025\] Science-T2I: Addressing Scientific Illusions in Image Synthesis](science-t2i_addressing_scientific_illusions_in_image_synthesis.md)
- [\[ECCV 2024\] ColorPeel: Color Prompt Learning with Diffusion Models via Color and Shape Disentanglement](../../ECCV2024/image_generation/colorpeel_color_prompt_learning_with_diffusion_models_via_color_and_shape_disent.md)

</div>

<!-- RELATED:END -->
