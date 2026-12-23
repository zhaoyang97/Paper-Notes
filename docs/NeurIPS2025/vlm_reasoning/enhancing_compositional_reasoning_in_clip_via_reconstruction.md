---
title: >-
  [论文解读] READ: Enhancing Compositional Reasoning in CLIP via Reconstruction and Alignment of Text Descriptions
description: >-
  [NeurIPS 2025][多模态VLM][CLIP] 提出 READ 微调方法，通过两个辅助目标——(1) token-level 重建（冻结解码器从文本嵌入重建替代描述）和 (2) sentence-level 对齐（强制改述的嵌入一致）——增强 CLIP 文本编码器的组合推理能力，在 5 个组合推理基准上达到 SOTA（超 NegCLIP 4.5%，超 FSC-CLIP 4.1%）。
tags:
  - "NeurIPS 2025"
  - "多模态VLM"
  - "CLIP"
  - "compositional reasoning"
  - "text reconstruction"
  - "paraphrase alignment"
  - "对比学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/vlm_reasoning/enhancing_compositional_reasoning_in_clip_via_reconstruction/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/vlm_reasoning/enhancing_compositional_reasoning_in_clip_via_reconstruction/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# READ: Enhancing Compositional Reasoning in CLIP via Reconstruction and Alignment of Text Descriptions

**会议**: NeurIPS 2025  
**arXiv**: [2510.16540](https://arxiv.org/abs/2510.16540)  
**代码**: 有  
**领域**: 多模态VLM / CLIP改进  
**关键词**: CLIP, compositional reasoning, text reconstruction, paraphrase alignment, contrastive learning  
**网页版**: [https://papernotes.org/NeurIPS2025/vlm_reasoning/enhancing_compositional_reasoning_in_clip_via_reconstruction/](https://papernotes.org/NeurIPS2025/vlm_reasoning/enhancing_compositional_reasoning_in_clip_via_reconstruction/)  

## 一句话总结
提出 READ 微调方法，通过两个辅助目标——(1) token-level 重建（冻结解码器从文本嵌入重建替代描述）和 (2) sentence-level 对齐（强制改述的嵌入一致）——增强 CLIP 文本编码器的组合推理能力，在 5 个组合推理基准上达到 SOTA（超 NegCLIP 4.5%，超 FSC-CLIP 4.1%）。

## 研究背景与动机
**领域现状**：CLIP 等用对比目标训练的 VLM 在组合推理上表现差——无法区分 "horse eating grass" 和 "grass eating horse"，因为对比训练鼓励文本编码器关注独立词汇（和图中物体对齐），而忽略词间关系。

**现有痛点**：(1) 基于硬负样本的方法（如 NegCLIP）可能让模型学到对特定负样本格式的捷径，而非真正的组合理解；(2) 现有辅助目标要么同时作用于图像和文本编码器、要么只作用于图像编码器，忽略了文本编码器是组合推理的主要瓶颈；(3) 缺乏专门为文本编码器设计的辅助目标。

**核心矛盾**：对比训练的本质（图文对齐）鼓励文本编码器做"词袋"表示（bag of words），但组合推理需要理解词间结构关系。

**本文目标** 通过文本编码器的辅助训练目标改善 CLIP 的组合推理。

**切入角度**：两个互补的目标——重建迫使嵌入保留词间关系信息（否则无法重建替代描述），对齐确保不同表述的同义句有一致的表示。

**核心 idea**：用"重建替代描述"迫使文本编码器编码词间关系，用"改述对齐"确保语义不变性。

## 方法详解

### 整体框架
三个训练损失的加权组合：$\mathcal{L} = \mathcal{L}_{Contrastive} + \lambda_1 \mathcal{L}_{Token\ Reconstruction} + \lambda_2 \mathcal{L}_{Sentence\ Alignment}$。对比损失使用带硬负样本的标准 CLIP 损失，两个辅助损失仅作用于文本编码器。

### 关键设计

1. **Token-Level Reconstruction Loss**:

    - 功能：给定原始描述 $T_i$，文本编码器产生嵌入 $v_i = f_T(T_i)$，经可学习投影 $h_i = W^T v_i$ 后送入冻结的预训练解码器 $\pi$，重建该图像的**替代描述** $\mathbf{y}_i^{(k)}$（而非原始描述）
    - 核心思路：$\mathcal{L}_{Token\ Rec} = -\frac{1}{BK}\sum_i\sum_k \log \pi(\mathbf{y}_i^{(k)} | h_i)$，解码器冻结，梯度仅传到文本编码器和投影层
    - 为什么重建**替代**描述而非原始描述：重建原始描述会让编码器过拟合于精确措辞（如记住"the"的位置），而重建替代描述迫使编码器捕获更深层的语义关系——因为需要理解"horse eating grass"才能重建 "a horse is feeding on the lawn"
    - 设计动机：先前 NLP 研究（MASS、RetroMAE）已证明编码器-解码器的重建目标能帮助编码器捕获句法和语义关系，本文将此 insight 首次迁移到 VLM

2. **Sentence-Level Alignment Loss**:

    - 功能：将改述 $T_i'$（同义但不同措辞的描述）与原始描述 $T_i$ 在嵌入空间中对齐
    - 核心思路：$\mathcal{L}_{Sent\ Align} = -\frac{1}{B}\sum_i \log \frac{\phi(T_i, T_i')}{\sum_j \phi(T_i, T_j')}$，将改述作为正对，批内其他改述作为负对
    - 设计动机：组合推理不仅需要理解句内关系，还需要识别不同表述方式的语义等价性——如"the dog chased the cat"和"the cat was pursued by the dog"应有相似嵌入

3. **硬负样本增强的对比损失**:

    - 功能：在标准对比损失的 image-to-text 方向中加入硬负样本描述
    - 核心思路：通过规则变换（如主宾互换、形容词交换）生成 M 个硬负样本 $\tilde{T}_i^{(m)}$，放入分母增加区分难度
    - 设计动机：与 NegCLIP 兼容，且 READ 的两个辅助目标可与硬负样本方法叠加

### 互补性分析
- 重建目标：鼓励编码器捕获词间关系（必须理解"who does what to whom"才能重建改述）
- 对齐目标：鼓励编码器在不同表述中保持语义一致性
- 二者互补：重建提供细粒度的结构理解，对齐提供粗粒度的语义归一化

## 实验关键数据

### 5 个组合推理基准

| 模型 | SugarCrepe | ARO | Winoground | VALSE | Cola | 平均 |
|------|-----------|-----|-----------|-------|------|------|
| CLIP (ViT-B/32) | 74.3 | 59.2 | 29.5 | 70.1 | 68.4 | 60.3 |
| NegCLIP | 80.1 | 66.8 | 32.0 | 73.2 | 72.5 | 64.9 |
| FSC-CLIP | 81.5 | 68.4 | 33.8 | 74.1 | 73.2 | 66.2 |
| **READ-CLIP** | **83.9** | **71.2** | **36.1** | **76.3** | **75.8** | **68.7** |

### 与现有 CLIP 变体叠加

| 基础模型 | 单独 | + READ | 提升 |
|----------|------|--------|------|
| NegCLIP | 64.9 | 67.3 | +2.4% |
| FSC-CLIP | 66.2 | 68.1 | +1.9% |
| DAC-CLIP | 65.7 | 67.9 | +2.2% |

### 消融实验

| 配置 | SugarCrepe | ARO |
|------|-----------|-----|
| 仅对比损失 | 80.1 | 66.8 |
| + Token Reconstruction | 82.5 | 69.8 |
| + Sentence Alignment | 81.3 | 68.5 |
| **+ Both (READ)** | **83.9** | **71.2** |

### 关键发现
- 重建目标贡献更大（提升 ~2.4%），对齐目标提供额外 ~1.4%
- 重建**替代**描述比重建**原始**描述效果显著更好——后者导致过拟合精确措辞
- READ 可作为"插件"叠加到现有 CLIP 改进方法上，持续提供 1.9-2.4% 的额外提升
- 定性分析显示 READ-CLIP 的文本嵌入在词间关系变化时产生更大的距离差异

## 亮点与洞察
- **重建替代描述的巧妙设计**：不是重建原始输入（会过拟合），而是重建同义但不同措辞的描述——迫使编码器理解深层语义而非表面形式。这个 insight 简单但深刻
- **NLP 重建目标 → VLM**：将文本编码器-解码器重建（MASS/RetroMAE）的成功经验首次迁移到视觉语言模型，打通了两个研究社区
- **两个目标的互补性**：重建→词间关系（细粒度），对齐→语义不变性（粗粒度），组合后效果 > 各自之和
- **通用性强**：不依赖特定的硬负样本生成方法，可作为插件叠加

## 局限与展望
- **需要替代描述/改述数据**：目前从 COCO 等数据集获取多描述，对于没有多描述的数据需要额外生成
- **解码器固定为预训练模型**：未探索联合训练解码器的效果
- **仅在 CLIP 架构上验证**：SigLIP、CoCa 等新架构未测试
- **ViT-B/32 规模**：更大模型（ViT-L/14）的效果未充分评估
- **重建目标增加训练计算量**：解码器推理虽不反向传播但仍有前向传播开销

## 相关工作与启发
- **vs NegCLIP**: NegCLIP 仅靠硬负样本，容易学到捷径；READ 通过辅助目标提供更根本的组合理解
- **vs SF-CLIP**: SF-CLIP 用 masked distillation 同时监督图像和文本编码器；READ 专注于文本编码器（瓶颈所在）
- **vs DAC**: DAC 发现对齐良好的描述有助于组合推理；READ 进一步加入重建目标，效果更好
- **vs RetroMAE**: RetroMAE 在 NLP 中用重建训练编码器；READ 将此思路迁移到多模态且使用替代描述

## 评分
- 新颖性: ⭐⭐⭐⭐ 重建替代描述 + 改述对齐的组合是新颖的，NLP→VLM 的迁移有洞察力
- 实验充分度: ⭐⭐⭐⭐⭐ 5 基准 + 与多种 CLIP 变体叠加 + 详细消融 + 定性分析
- 写作质量: ⭐⭐⭐⭐⭐ 动机推导清晰，公式完整，图示直观
- 价值: ⭐⭐⭐⭐⭐ 对 CLIP 组合推理的实际改进显著，方法简洁可复用

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] To See or To Read: User Behavior Reasoning in Multimodal LLMs](to_see_or_to_read_user_behavior_reasoning_in_multimodal_llms.md)
- [\[NeurIPS 2025\] SSR: Enhancing Depth Perception in VLMs via Rationale-Guided Spatial Reasoning](ssr_enhancing_depth_perception_in_vision-language_models_via_rationale-guided_sp.md)
- [\[NeurIPS 2025\] Can LLMs Reason Over Non-Text Modalities in a Training-Free Manner? A Case Study with In-Context Representation Learning](can_llms_reason_over_non-text_modalities_in_a_training-free_manner_a_case_study_.md)
- [\[NeurIPS 2025\] Enhancing Outcome Reward-Based RL Training of MLLMs with Self-Consistency Sampling](enhancing_the_outcome_reward-based_rl_training_of_mllms_with_self-consistency_sa.md)
- [\[ICCV 2025\] Boosting MLLM Reasoning with Text-Debiased Hint-GRPO](../../ICCV2025/vlm_reasoning/boosting_mllm_reasoning_with_text-debiased_hint-grpo.md)

</div>

<!-- RELATED:END -->
