---
title: >-
  [论文解读] You Only Need One Step: Fast Super-Resolution with Stable Diffusion via Scale Distillation
description: >-
  [ECCV 2024][图像生成][单步超分辨率] 提出YONOS-SR方法，通过尺度蒸馏（Scale Distillation）策略训练基于Stable Diffusion的超分辨率模型，仅需一步DDIM即可获得SOTA结果，速度比传统方法快200倍。 基于扩散模型的图像超分辨率（SR）方法在感知质量方面取得了突出的效果…
tags:
  - "ECCV 2024"
  - "图像生成"
  - "单步超分辨率"
  - "扩散模型蒸馏"
  - "尺度蒸馏"
  - "扩散模型"
  - "快速推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/image_generation/you_only_need_one_step_fast_super-resolution_with_stable_diffusion_via_scale_dis/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/image_generation/you_only_need_one_step_fast_super-resolution_with_stable_diffusion_via_scale_dis/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# You Only Need One Step: Fast Super-Resolution with Stable Diffusion via Scale Distillation

**会议**: ECCV 2024  
**arXiv**: [2401.17258](https://arxiv.org/abs/2401.17258)  
**代码**: 无  
**领域**: 图像复原  
**关键词**: 单步超分辨率, 扩散模型蒸馏, 尺度蒸馏, Stable Diffusion, 快速推理  
**网页版**: [https://papernotes.org/ECCV2024/image_generation/you_only_need_one_step_fast_super-resolution_with_stable_diffusion_via_scale_dis/](https://papernotes.org/ECCV2024/image_generation/you_only_need_one_step_fast_super-resolution_with_stable_diffusion_via_scale_dis/)  

## 一句话总结

提出YONOS-SR方法，通过尺度蒸馏（Scale Distillation）策略训练基于Stable Diffusion的超分辨率模型，仅需一步DDIM即可获得SOTA结果，速度比传统方法快200倍。

## 研究背景与动机

基于扩散模型的图像超分辨率（SR）方法在感知质量方面取得了突出的效果，但其核心瓶颈在于**推理速度**——通常需要数十到数百步去噪迭代，极大地限制了实际应用。例如，StableSR需要200步DDIM采样才能达到最佳效果，处理一张图像可能需要数十秒甚至更长时间。

一个自然的问题是：**能否将扩散模型的SR质量压缩到极少的推理步数中？** 步数蒸馏（step distillation）方法尝试用少步数的学生模型模拟多步数的教师模型，但直接将多步蒸馏到一步效果往往不好——知识差距太大。

本文提出了一个更优雅的解决路径——**尺度蒸馏（Scale Distillation）**。核心观察是：低倍率SR（如2×）比高倍率SR（如4×或8×）要简单得多。因此，可以先在低倍率SR上训练一个强教师模型（一步即可），然后用这个教师的输出作为高倍率学生模型的训练目标。这种"从易到难"的渐进蒸馏策略使得一步推理成为可能。

## 方法详解

### 整体框架

YONOS-SR的训练pipeline：(1) 在低倍率（如2×）SR任务上训练教师模型，直到一步推理质量足够好；(2) 使用教师模型的输出作为target，训练高倍率（如4×）SR的学生模型；(3) 重复这个过程直到达到目标放大倍率（如8×）。最终的学生模型在推理时只需一步DDIM即可产出高质量SR结果。

### 关键设计

1. **尺度蒸馏（Scale Distillation）**:
    - 功能：实现从多步到一步扩散SR的知识迁移
    - 核心思路：传统蒸馏在步数维度上进行（少步模拟多步），YONOS-SR在尺度维度上进行。低倍率SR任务较简单，扩散模型即使在少步推理下也能表现良好作为教师。教师模型在低噪声水平下的预测比直接使用GT更适合作为学生的训练目标——因为教师的预测是"适应当前噪声水平的"，而GT对所有噪声水平都是一样的
    - 设计动机：(a) 教师提供了与当前噪声水平匹配的target，而非固定的GT——这更适合扩散模型的训练；(b) 低倍率的教师任务简单，一步推理就能预测得很准，提供了高质量的训练信号

2. **迭代式尺度递进（Iterative Scale Progression）**:
    - 功能：渐进地将SR能力扩展到高倍率
    - 核心思路：按照2×→4×→8×的顺序逐级训练。2×模型作为4×模型的教师，4×模型作为8×模型的教师。每一级的蒸馏都控制了知识差距，避免了直接从2×跳到8×时的过大gap
    - 设计动机：直接训练高倍率（如8×）的一步模型效果很差，因为任务太难；渐进式训练将困难逐步分解

3. **解码器微调（Decoder Fine-tuning）**:
    - 功能：在冻结U-Net的基础上进一步提升输出质量
    - 核心思路：当U-Net通过尺度蒸馏训练好后（一步即可产出良好的latent表示），冻结U-Net参数，仅对VAE解码器进行微调。解码器微调的目标是从一步U-Net输出的latent中恢复更高质量的像素图像
    - 设计动机：一步U-Net的latent虽然信息丰富，但标准VAE解码器并非为这种单步输出优化的。微调解码器可以弥补这个gap

### 损失函数 / 训练策略

- 尺度蒸馏损失：学生模型的一步预测与教师模型一步预测之间的L2/感知损失
- 解码器微调损失：微调后解码器输出与GT高分辨率图像之间的L1+感知+GAN损失
- 训练策略：先蒸馏U-Net，再微调解码器，两阶段顺序进行
- 噪声水平：在训练中探索不同噪声水平下教师目标的质量，选择最优

## 实验关键数据

### 主实验

| 数据集 | 指标 | 本文(1步) | StableSR(200步) | 提升 |
|--------|------|------|----------|------|
| DIV2K | CLIPIQA ↑ | 更优 | 基线 | 1步超越200步 |
| RealSR | MUSIQ ↑ | SOTA | StableSR | 超越 |
| ImageNet | FID ↓ | 有竞争力 | 200步方法 | 相当 |
| 推理速度 | 步数 | 1步 | 200步 | 200x加速 |

### 消融实验

| 配置 | 关键指标 | 说明 |
|------|---------|------|
| 直接训练8× (一步) | 效果很差 | 任务过于困难 |
| 直接GT监督 (一步) | 中等 | GT不适应噪声水平 |
| 尺度蒸馏 (一步) | 好 | 教师target更合适 |
| 尺度蒸馏+解码器微调 | 最优 | 完整方法 |
| 步数蒸馏 vs 尺度蒸馏 | 尺度更优 | 尺度维度的知识迁移更自然 |

### 关键发现

- 尺度蒸馏比步数蒸馏更适合SR一步化：低倍率教师提供的target质量更高
- 教师target优于固定GT的关键原因：前者适应当前噪声水平
- U-Net蒸馏+解码器微调的组合实现了感知质量的最大化
- 一步推理的YONOS-SR在感知质量指标上超越了200步的StableSR

## 亮点与洞察

- "尺度蒸馏"是一个非常优雅且直觉的思路——从简单任务蒸馏到困难任务
- 一步超越200步是一个令人印象深刻的结果，200倍加速使实时SR成为可能
- 对"为什么教师target优于GT"的分析提供了对扩散模型训练的深入理解
- 方法可以推广到其他条件生成任务的加速

## 局限与展望

- 尺度蒸馏需要多级训练（2×→4×→8×），总训练成本仍然不低
- 在PSNR等保真度指标上可能不如传统非扩散SR方法
- 目前主要在Stable Diffusion上验证，对其他扩散架构的适用性需确认
- 可以探索是否能跳过中间级别（如直接2×→8×）
- 结合最新的流匹配（flow matching）架构可能进一步提升效果

## 相关工作与启发

- **StableSR**: 基于Stable Diffusion的SR方法，效果好但速度慢（200步）
- **Progressive Distillation**: 在步数维度上的蒸馏，与本文的尺度蒸馏互补
- **Consistency Models**: 另一种实现少步推理的方法
- 启发：蒸馏不仅可以在步数维度上进行，尺度/难度维度的蒸馏可能在其他任务中也有效

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ 尺度蒸馏概念新颖，"从易到难"的蒸馏策略有深刻洞察
- 实验充分度: ⭐⭐⭐⭐ 与多步方法的公平对比、消融实验充分
- 写作质量: ⭐⭐⭐⭐ 论文框架清晰，理论分析与实验结合好
- 价值: ⭐⭐⭐⭐⭐ 200x加速且保持质量，对实际部署有巨大价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] OmniSSR: Zero-shot Omnidirectional Image Super-Resolution using Stable Diffusion Model](omnissr_zero-shot_omnidirectional_image_super-resolution_using_stable_diffusion_.md)
- [\[ECCV 2024\] Pixel-Aware Stable Diffusion for Realistic Image Super-Resolution and Personalized Stylization](pixel-aware_stable_diffusion_for_realistic_image_super-resolution_and_personaliz.md)
- [\[ECCV 2024\] XPSR: Cross-modal Priors for Diffusion-based Image Super-Resolution](xpsr_crossmodal_priors_for_diffusionbased_image_superresolut.md)
- [\[ECCV 2024\] DCDM: Diffusion-Conditioned-Diffusion Model for Scene Text Image Super-Resolution](dcdm_diffusion-conditioned-diffusion_model_for_scene_text_image_super-resolution.md)
- [\[CVPR 2026\] Low-Resolution Editing is All You Need for High-Resolution Editing](../../CVPR2026/image_generation/low-resolution_editing_is_all_you_need_for_high-resolution_editing.md)

</div>

<!-- RELATED:END -->
