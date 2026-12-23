---
title: >-
  [论文解读] FlashAudio: Rectified Flows for Fast and High-Fidelity Text-to-Audio Generation
description: >-
  [ACL 2025][图像生成][文本转音频] 将整流流（Rectified Flow）引入文本转音频生成，通过双焦采样器优化时间步分布、不混溶流减少数据-噪声总距离、锚定优化修正 CFG 引导误差，实现单步生成 FAD=1.49 超越百步扩散模型，生成速度达实时 400 倍。 领域现状：基于潜在扩散模型（LDM）的文本转音…
tags:
  - "ACL 2025"
  - "图像生成"
  - "文本转音频"
  - "整流流"
  - "快速生成"
  - "扩散模型加速"
  - "单步生成"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/image_generation/flashaudio_rectified_flow_tta/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/image_generation/flashaudio_rectified_flow_tta/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# FlashAudio: Rectified Flows for Fast and High-Fidelity Text-to-Audio Generation

**会议**: ACL 2025  
**arXiv**: [2410.12266](https://arxiv.org/abs/2410.12266)  
**代码**: [https://github.com/liuhuadai/FlashAudio](https://github.com/liuhuadai/FlashAudio)  
**领域**: 图像生成  
**关键词**: 文本转音频, 整流流, 快速生成, 扩散模型加速, 单步生成  
**网页版**: [https://papernotes.org/ACL2025/image_generation/flashaudio_rectified_flow_tta/](https://papernotes.org/ACL2025/image_generation/flashaudio_rectified_flow_tta/)  

## 一句话总结
将整流流（Rectified Flow）引入文本转音频生成，通过双焦采样器优化时间步分布、不混溶流减少数据-噪声总距离、锚定优化修正 CFG 引导误差，实现单步生成 FAD=1.49 超越百步扩散模型，生成速度达实时 400 倍。

## 研究背景与动机
**领域现状**：基于潜在扩散模型（LDM）的文本转音频（TTA）生成已取得显著进展。AudioLDM2、TANGO2 等模型通常需要 100 步迭代采样才能生成高质量音频。

**现有痛点**：(a) 迭代采样计算成本高，限制实时部署；(b) 一致性蒸馏方法（如 AudioLCM）虽能减少步数，但弯曲轨迹导致误差累积，单步性能无法超越扩散模型；(c) Classifier-Free Guidance（CFG）在少步生成中会放大累积误差。

**核心矛盾**：弯曲轨迹需要多步积分才能准确模拟，而直线轨迹理论上一步即可——但如何在 TTA 领域实现真正直的流轨迹？

**本文目标** 将整流流应用于 TTA，解决其训练中时间步分配不佳、噪声-数据配对次优、CFG 误差放大等实际问题。

**切入角度**：整流流已在图像生成（Stable Diffusion 3/InstaFlow）和 TTS 中成功应用，但 TTA 领域尚未探索。从预训练流匹配模型初始化可加速收敛。

**核心 idea**：用整流流学直线路径实现快速模拟，配合三项训练优化使单步生成质量超越百步扩散模型。

## 方法详解

### 整体框架
从预训练的条件流匹配（CFM）模型初始化，经过三阶段优化：(1) 用改进的 1-整流流训练学习直线轨迹；(2) Reflow 进一步拉直轨迹得到 2-整流流；(3) 蒸馏得到单步生成模型。推理时仅需 1-4 步即可生成高质量音频。

### 关键设计

1. **双焦采样器（Bifocal Samplers）**:

    - 功能：优化训练时间步的采样分布
    - 核心思路：整流流在 $t=0$（纯噪声）和 $t=1$（纯数据）附近相对容易学习，中间时间步最困难。用 logit-normal 分布增加中间时间步的采样频率，并叠加 Beta 分布增加边界时间步的采样，形成两个焦点（中间+边界）
    - 设计动机：均匀采样浪费计算资源在简单时间步上；双焦聚焦于最有挑战性的区域

2. **不混溶流（Immiscible Flow）**:

    - 功能：优化 batch 内数据-噪声对的分配
    - 核心思路：用最优传输（线性分配）最小化同一 batch 内数据点和噪声点的总传输距离，使每个数据点配对最近的噪声点
    - 设计动机：随机配对可能导致远距离数据-噪声对，使流轨迹交叉——不混溶流减少交叉，使轨迹更直

3. **锚定优化（Anchored Optimization）**:

    - 功能：修正 CFG 在整流流中引起的误差放大
    - 核心思路：在 reflow 生成噪声-数据配对时，不直接使用 CFG 引导的轨迹，而是将引导尺度锚定到 $\omega=1$（无引导）的参考轨迹上，通过 $\hat{v}_\theta = v_\theta + (\omega-1)\frac{\partial v_\theta}{\partial \omega}\bigg|_{\omega=1}$ 进行一阶修正
    - 设计动机：CFG 改变了边际分布，导致 reflow 的直线化假设被破坏。锚定到参考轨迹可减少分布偏移

### 损失函数 / 训练策略
- 整流流标准 MSE 损失：$\min_v \mathbb{E}[\|(z_1-z_0) - v_\theta(z_t,t)\|^2]$
- 从预训练 CFM 初始化 → 1-整流流训练 → Reflow 得到 2-整流流 → 蒸馏得到单步模型
- 训练和推理均在潜在空间进行（使用 VAE 编码器/解码器）

## 实验关键数据

### 主实验（AudioCaps 测试集）

| 模型 | 步数(NFE) | FAD(↓) | KL(↓) | CLAP(↑) | RTF(↓) | MOS-Q |
|------|---------|--------|-------|---------|--------|-------|
| AudioLDM 2 | 100 | 1.90 | 1.48 | 0.622 | 1.250 | 73.38 |
| TANGO 2 | 100 | 2.84 | 1.20 | 0.680 | 0.800 | 73.46 |
| AudioLCM | 2 | 1.67 | 1.37 | 0.617 | 0.003 | 76.48 |
| ConsistencyTTA | 1 | 2.13 | 1.33 | 0.655 | 0.004 | 73.19 |
| **FlashAudio (24步)** | 24 | **1.18** | **1.28** | **0.658** | 0.054 | **78.86** |
| **FlashAudio (4步)** | 4 | **1.26** | 1.30 | **0.652** | 0.014 | 78.23 |
| **FlashAudio (1步+蒸馏)** | 1 | **1.49** | **1.32** | 0.648 | **0.0025** | **77.56** |

### 消融实验

| 配置 | FAD(↓) | KL(↓) | CLAP(↑) | 说明 |
|------|--------|-------|---------|------|
| 1-RF w/ Logit-Normal | 1.12 | 1.25 | 0.659 | 完整模型 |
| 1-RF w/o Logit-Normal | 1.08 | 1.27 | 0.649 | KL和CLAP变差 |
| w/o Immiscible Flow | 性能下降 | | | 证实不混溶流重要 |
| w/o CFM预训练初始化 | 显著下降 | | | 预训练初始化关键 |
| CFG无锚定优化 | FAD 1.43 | | | CLAP 0.639 |
| CFG+锚定优化 | FAD 1.26 | | | CLAP 0.652 |

### 关键发现
- FlashAudio 单步生成（FAD=1.49）超越所有百步扩散模型——首次在 TTA 领域实现
- 生成速度 400x 实时，RTF=0.0025——实际可部署的速度
- Reflow 显著降低轨迹直线度指标 $S(z)$，2-整流流已几乎完全直线
- 锚定优化在大引导尺度下效果最显著——FAD 从 1.43 降到 1.26
- 从预训练 CFM 初始化比从头训练收敛更快且效果更好

## 亮点与洞察
- **三项训练优化互补**——双焦采样器优化时间步、不混溶流优化空间配对、锚定优化修正引导误差，从三个独立维度提升整流流质量。
- **单步生成超越百步扩散**是里程碑式的结果——证明直线轨迹+蒸馏可以完全替代迭代采样。
- **锚定优化**解决了CFG与整流流不兼容的实际问题——CFG改变分布但reflow假设分布不变，锚定优化优雅地缓解了这一矛盾。
- 整流流在TTA中的成功验证了这一范式的跨模态通用性（图像→语音→音频）。

## 局限与展望
- 仅在 AudioCaps 上评估，其他音频领域（音乐、环境音效）未验证
- 蒸馏增加了训练复杂度（需要先训练教师模型再蒸馏）
- 10 秒音频长度限制，更长音频的效果未知
- 不混溶流使用线性分配，计算复杂度为 $O(n^3)$，大 batch 时可能成为瓶颈

## 相关工作与启发
- **vs AudioLCM**: AudioLCM 用一致性蒸馏在弯曲轨迹上做少步生成，2步 FAD=1.67；FlashAudio 1步 FAD=1.49 更好
- **vs ConsistencyTTA/SoundCTM**: 同为单步生成方法但基于一致性模型，FAD 均>1.9；FlashAudio 的整流流方法更优
- **vs InstaFlow（图像领域）**: FlashAudio 是 InstaFlow 思想在音频领域的成功迁移，验证了整流流的跨模态通用性

## 评分
- 新颖性: ⭐⭐⭐⭐ 首次将整流流+三项优化应用于TTA，锚定优化是新贡献
- 实验充分度: ⭐⭐⭐⭐ 客观+主观指标+消融+轨迹分析，但仅一个数据集
- 写作质量: ⭐⭐⭐⭐ 方法动机清晰，但某些技术细节较密集
- 价值: ⭐⭐⭐⭐⭐ 400x实时速度的高质量TTA生成，直接可部署

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] OmniFlow: Any-to-Any Generation with Multi-Modal Rectified Flows](../../CVPR2025/image_generation/omniflow_any-to-any_generation_with_multi-modal_rectified_flows.md)
- [\[NeurIPS 2025\] On the Relation between Rectified Flows and Optimal Transport](../../NeurIPS2025/image_generation/on_the_relation_between_rectified_flows_and_optimal_transport.md)
- [\[CVPR 2025\] GlyphMastero: A Glyph Encoder for High-Fidelity Scene Text Editing](../../CVPR2025/image_generation/glyphmastero_a_glyph_encoder_for_high-fidelity_scene_text_editing.md)
- [\[CVPR 2026\] Omni2Sound: Towards Unified Video-Text-to-Audio Generation](../../CVPR2026/image_generation/omni2sound_towards_unified_video-text-to-audio_generation.md)
- [\[CVPR 2026\] DiT360: High-Fidelity Panoramic Image Generation via Hybrid Training](../../CVPR2026/image_generation/dit360_high-fidelity_panoramic_image_generation_via_hybrid_training.md)

</div>

<!-- RELATED:END -->
