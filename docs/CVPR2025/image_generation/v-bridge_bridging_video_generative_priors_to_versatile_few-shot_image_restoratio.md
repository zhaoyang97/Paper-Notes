---
title: >-
  [论文解读] V-Bridge: Bridging Video Generative Priors to Versatile Few-shot Image Restoration
description: >-
  [CVPR2025][图像生成][video generative prior] 将图像复原重新定义为渐进式视频生成过程：，利用预训练视频生成模型（Wan2.2-TI2V-5B）的先验知识，仅用 1,000 个多任务训练样本（不到现有方法的 2%）即可实现竞争力的多任务图像复原。 视频模型蕴含丰富视觉先验：大规模视频生成模型…
tags:
  - "CVPR2025"
  - "图像生成"
  - "video generative prior"
  - "图像恢复"
  - "progressive restoration"
  - "drift correction"
  - "all-in-one restoration"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/image_generation/v-bridge_bridging_video_generative_priors_to_versatile_few-shot_image_restoratio/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/image_generation/v-bridge_bridging_video_generative_priors_to_versatile_few-shot_image_restoratio/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# V-Bridge: Bridging Video Generative Priors to Versatile Few-shot Image Restoration

**会议**: CVPR2025  
**arXiv**: [2603.13089](https://arxiv.org/abs/2603.13089)  
**代码**: [V-Bridge](https://github.com/Shenghe-Zheng/V-Bridge) (开源项目)  
**领域**: 图像生成  
**关键词**: video generative prior, few-shot image restoration, progressive restoration, drift correction, all-in-one restoration  
**网页版**: [https://papernotes.org/CVPR2025/image_generation/v-bridge_bridging_video_generative_priors_to_versatile_few-shot_image_restoratio/](https://papernotes.org/CVPR2025/image_generation/v-bridge_bridging_video_generative_priors_to_versatile_few-shot_image_restoratio/)  

## 一句话总结
将图像复原重新定义为**渐进式视频生成过程**，利用预训练视频生成模型（Wan2.2-TI2V-5B）的先验知识，仅用 1,000 个多任务训练样本（不到现有方法的 2%）即可实现竞争力的多任务图像复原。

## 研究背景与动机
**视频模型蕴含丰富视觉先验**：大规模视频生成模型在海量数据上训练，内化了结构、语义、动态等丰富的视觉先验，但这些先验在低级视觉任务中尚未被利用

**图像复原的数据瓶颈**：传统复原方法需要大量监督数据（超过百万样本），每种退化类型都需单独训练，代价高昂

**任务特定建模的局限**：主流方法依赖为每种退化类型精心设计的架构，与生成建模的进展脱节

**Chain-of-Frames 推理的启示**：视频模型的 CoF 推理能力已在高级语义任务中展现，但在低级视觉任务中的潜力完全未探索

**分辨率鸿沟**：视频模型通常在中等分辨率（720p）预训练，而实际复原任务需要高分辨率（4K），存在显著差距

**范式转换需求**：需要从"静态回归"转向"渐进式生成"来重新定义图像复原

## 方法详解

### 整体框架
V-Bridge 将图像复原重新定义为时间演化过程：退化图像作为初始状态，高质量重建作为终点，中间帧构成质量渐进轨迹。利用视频生成模型模拟从低质到高质的渐进修复过程。

### 关键设计

**1. 伪时序数据构建（Pseudo-Temporal Data Construction）**
- 给定低质-高质图像对 $(\mathbf{I}_{LQ}, \mathbf{I}_{HQ})$，构建长度为 $T+1$ 的伪时序序列
- 中间帧通过线性插值生成：$\mathbf{I}_t = (1-\alpha_t)\mathbf{I}_{LQ} + \alpha_t \mathbf{I}_{HQ}$，$\alpha_t = t/T$
- 提供时序一致的监督，引导模型学习完整的低质→高质轨迹

**2. 渐进式课程训练（Progressive Curriculum Training）**
- 构建分辨率渐进课程 $\{r_t\}_{t=1}^T$，从低分辨率逐步增加到高分辨率
- 每阶段对视频样本做分辨率相关降采样：$v_i^{(t)} = \text{DownUp}(v_i, r_t)$
- 先建立全局结构一致性，再逐步增强高频细节生成
- 弥合预训练分辨率与高分辨率复原之间的差距

**3. 漂移校正（Drift Correction）**
- 由于预训练分辨率偏差，基础模型输出 $\hat{x}$ 从高保真流形产生系统性漂移
- 训练额外的漂移校正模型 $g_\phi: p_\theta^{LR}(x) \rightarrow p_{HR}(x)$
- 用基础模型输出与真值之间的短伪时序序列训练，实现平滑过渡
- 仅需少量中间帧即可高效消除分辨率偏差

### 损失函数
- 统一训练目标：$\mathcal{L}(\theta) = \mathbb{E}_{(\mathbf{I}_0, \mathbf{I}_t)}[\ell(f_\theta(\mathbf{I}_0, t), \mathbf{I}_t)]$
- 重建损失 $\ell(\cdot, \cdot)$ 用于监督视频模型模拟复原过程
- 各阶段使用相同目标，仅通过分辨率课程控制难度

## 实验关键数据

### 主实验：FoundIR 测试集（PSNR/SSIM）

| 方法 | 数据量 | Blur | Haze | Rain | LowLight | B+N | 总体趋势 |
|------|--------|------|------|------|----------|-----|----------|
| FoundIR-G | 1M | 24.34/0.79 | 16.65/0.63 | 33.09/0.94 | 12.35/0.72 | 22.53/0.77 | 需大量数据 |
| V-Bridge (w/o DC) | 1K | 21.02/0.69 | 21.25/0.78 | 26.40/0.80 | 19.18/0.83 | 23.80/0.77 | 少量数据即有效 |
| V-Bridge | 1K | 24.92/0.78 | 21.70/0.69 | 25.42/0.78 | **26.94**/0.89 | **27.31**/0.85 | 漂移校正大幅提升 |

关键发现：
- 仅用 **1K 样本**（FoundIR 用 1M），在多个退化类型上取得竞争力或更优结果
- 低光照任务：V-Bridge (26.94dB) 远超 FoundIR-G (12.35dB)，提升 +14.59dB
- 混合退化（B+N, L+N 等）：V-Bridge 表现尤为突出，体现视频先验的强泛化能力

### 消融实验
- **漂移校正的作用**：加入 DC 后平均提升 1-6 dB，尤其在低光照（+7.76dB）和混合退化场景效果显著
- **渐进课程训练**：相比直接高分辨率训练，渐进策略提升训练效率和最终性能
- **数据效率**：50 样本/类别即可达到强性能，证明视频先验的高效可迁移性
- **序列长度的影响**：更长的伪时序序列提供更平滑的过渡，但计算开销线性增加

### 关键发现
- 视频生成模型隐式学到了强大的可迁移复原先验，极少数据即可激活
- 在分布外退化场景中展现优秀的泛化能力
- 漂移校正对弥合分辨率差距至关重要

## 亮点与洞察
1. **范式创新**：将静态图像复原重新定义为视频生成的一个特例，开辟了利用视频先验做低级视觉的新方向
2. **极致数据效率**：1K 样本实现与百万级数据训练的方法竞争，挑战了"低级视觉需要大量数据"的传统认知
3. **漂移校正的数学解释**：将分辨率引起的性能下降建模为分布漂移，用额外的短轨迹生成模型修正，优雅且高效
4. **通用性强**：单个模型处理去噪、去模糊、去雾、去雨、低光增强等多种退化类型

## 局限性
1. 某些单一退化类型（如 Noise, JPEG）上仍不如专用方法（如 FoundIR-G 在 Noise 上 38.61 vs V-Bridge 32.87）
2. 推理速度受限于视频模型的生成过程，需要多步去噪采样，可能远慢于前馈式复原方法
3. 渐进式生成需要多帧推理（T+1 帧），计算开销较多帧前馈方法更大
4. 线性插值构建中间帧较为简单，可能无法捕获非线性质量演化
5. 漂移校正模型本身的质量上限受限于基础视频模型能力
6. 对于极端退化（如严重模糊+噪声+低光照三重退化）的鲁棒性未充分验证

## 相关工作与启发
- **vs FoundIR**：用 1/1000 的数据量达到竞争性能，证明预训练先验 > 大规模监督
- **vs PromptIR/AirNet**：这些方法需要退化感知机制（对比学习/prompt），V-Bridge 用视频先验隐式处理多种退化
- **vs DiffUIR/DiffBIR**：同为基于生成模型的方法，但 V-Bridge 利用视频模型包含的时空一致性先验，比图像扩散模型更丰富
- **vs Chain-of-Frames 推理**：将低级视觉任务纳入 CoF 框架，首次验证了 CoF 在像素级重建中的有效性
- **启发**：视频生成模型可能是通用视觉基础模型的理想候选，不仅限于生成任务，低级视觉也可受益；未来可探索将更多低级任务统一到视频生成范式中

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ — 首次将图像复原建模为视频生成过程，开创性地利用视频先验做低级视觉
- 实验充分度: ⭐⭐⭐⭐ — 多种退化、OOD 评估、消融完整，但缺少推理速度对比
- 写作质量: ⭐⭐⭐⭐ — 动机清晰，方法阐述流畅，数学公式规范
- 价值: ⭐⭐⭐⭐⭐ — 揭示了视频生成模型作为通用视觉先验的巨大潜力，影响深远

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] Zero-Shot Image Restoration Using Few-Step Guidance of Consistency Models (and Beyond)](zero-shot_image_restoration_using_few-step_guidance_of_consistency_models_and_be.md)
- [\[CVPR 2025\] AS-Bridge: A Bidirectional Generative Framework Bridging Next-Generation Astronomical Surveys](as-bridge_a_bidirectional_generative_framework_bridging_next-generation_astronom.md)
- [\[ECCV 2024\] Rejection Sampling IMLE: Designing Priors for Better Few-Shot Image Synthesis](../../ECCV2024/image_generation/rejection_sampling_imle_designing_priors_for_better_few-shot_image_synthesis.md)
- [\[CVPR 2025\] DualAnoDiff: Dual-Interrelated Diffusion Model for Few-Shot Anomaly Image Generation](dual-interrelated_diffusion_model_for_few-shot_anomaly_image_generation.md)
- [\[ICLR 2026\] Bridging Degradation Discrimination and Generation for Universal Image Restoration](../../ICLR2026/image_generation/bridging_degradation_discrimination_and_generation_for_universal_image_restorati.md)

</div>

<!-- RELATED:END -->
