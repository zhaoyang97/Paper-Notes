---
title: >-
  [论文解读] Aligning Spoken Dialogue Models from User Interactions
description: >-
  [ICML2025][音频/语音][全双工语音对话] 首次为全双工语音对话模型（Moshi）设计完整的偏好对齐框架，从15万+条真实用户语音对话中自动构建内容+时序两类偏好对，通过仅在文本token上做DPO-LN对齐，QA平均提升3.1%、安全性提升6.9%，并通过人类评估确认多轮对话质量的改善。
tags:
  - "ICML2025"
  - "音频/语音"
  - "全双工语音对话"
  - "偏好对齐"
  - "DPO"
  - "AI反馈"
  - "时序偏好"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICML2025/audio_speech/aligning_spoken_dialogue_models_from_user_interactions/)  
📖 在 [papernotes.org](https://papernotes.org/ICML2025/audio_speech/aligning_spoken_dialogue_models_from_user_interactions/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Aligning Spoken Dialogue Models from User Interactions

**会议**: ICML2025  
**arXiv**: [2506.21463](https://arxiv.org/abs/2506.21463)  
**代码**: 无  
**领域**: 图像分割  
**关键词**: 全双工语音对话, 偏好对齐, DPO, AI反馈, 时序偏好  
**网页版**: [https://papernotes.org/ICML2025/audio_speech/aligning_spoken_dialogue_models_from_user_interactions/](https://papernotes.org/ICML2025/audio_speech/aligning_spoken_dialogue_models_from_user_interactions/)  

## 一句话总结
首次为全双工语音对话模型（Moshi）设计完整的偏好对齐框架，从15万+条真实用户语音对话中自动构建内容+时序两类偏好对，通过仅在文本token上做DPO-LN对齐，QA平均提升3.1%、安全性提升6.9%，并通过人类评估确认多轮对话质量的改善。

## 研究背景与动机

**领域现状**：当前偏好对齐（RLHF/DPO）已在文本LLM上取得巨大成功，但几乎所有工作都针对文本模态。语音对话领域中，少量工作关注TTS音质或语音续写的对齐，但尚无针对实时语音-语音对话模型的偏好学习框架。

**现有痛点**：文本偏好数据不适合语音场景，存在三个根本性不匹配：（1）**风格偏差**——文本偏好倾向长回复、列表、代码等不可发声内容；（2）**时序信号缺失**——文本对话按轮次切分，丢失了打断、重叠、停顿等关键时序信息；（3）**轮次数量不足**——现有偏好数据通常只有1-2轮，而真实语音对话包含大量潜在重叠的"轮次"。

**核心矛盾**：全双工语音模型（如Moshi）允许双方随时发言、重叠和打断，这种连续交互模式无法用现有的"逐轮偏好对"方式建模。如何从非结构化的连续语音对话中抽取有意义的偏好信号，是一个全新的挑战。

**本文目标** （1）如何从大规模原始语音对话中自动构建偏好数据集？（2）如何将DPO等离线对齐方法适配到多流（文本+音频×2）的全双工架构？（3）内容偏好和时序偏好分别对模型行为有什么影响？

**切入角度**：作者利用部署后的真实用户对话作为数据源，用LLM Judge自动检测问题回复并生成改进版本，用TTS重新合成语音，从而构建大规模偏好对——整个流程不依赖人工标注，且通过丢弃用户原始音频保护隐私。

**核心 idea**：用AI反馈从真实全双工语音对话中自动挖掘内容和时序两类偏好对，在文本token空间上做DPO-LN对齐全双工语音模型。

## 方法详解

### 整体框架
输入是大量用户与base Moshi模型的原始全双工语音对话。整个pipeline分三步：（1）数据构建——从原始对话中挖掘偏好对；（2）合成——用TTS重建用户语音和改进的模型回复；（3）对齐训练——用DPO-LN在多流架构上进行偏好优化。最终输出是对齐后的Moshi-Aligned模型。

### 关键设计

1. **偏好数据构建pipeline**:

    - 功能：从15万+条原始语音对话中自动提取偏好对
    - 核心思路：先用Whisper转录所有对话得到带时间戳的文本，然后用Mistral Large 2作为LLM Judge，沿多个轴（有用性、安全性、事实准确性、语气、打断、无响应）用Likert-5评分检测问题回复，再由同一LLM生成改进版回复。将问题回复作为rejected、改进回复作为chosen，构成偏好对
    - 设计动机：人工标注语音偏好成本极高且难以大规模执行，AI反馈pipeline可自动处理海量对话。丢弃用户原始音频满足隐私要求，只保留转录文本和模型音频

2. **内容偏好 vs 时序偏好的分离**:

    - 功能：将偏好对分为三类——Type-A（仅内容不同）、Type-B（模型打断用户）、Type-C（模型沉默不语）
    - 核心思路：Type-A通过LLM Judge检测事实/安全/指令遵循问题并生成更好的文本回复；Type-B/C通过程序化检测时序异常——打断时将回复延迟到用户说完后，沉默时在用户发言后生成适当回复。对于多轮对话中有多个问题回复的情况，只取第一个问题回复加最多一个额外样本
    - 设计动机：内容和时序是语音对话中两类本质不同的偏好维度，分离后可以分析各自的贡献，并调配最优混合比例

3. **多流DPO-LN（仅文本token）**:

    - 功能：将标准DPO适配到Moshi的三流（文本+模型音频+用户音频）架构
    - 核心思路：理论上应该在文本token和音频token上联合计算策略概率 $\pi(y|x) = \pi(T^y|x,A^y,A'^y) \cdot \pi(A^y|x,T^y,A'^y)$，但实验发现联合使用导致训练不稳定。最终仅在文本token上计算概率 $\pi^T(y|x) = \pi(T^y|x,A^y,A'^y)$，并使用长度归一化的DPO-LN作为训练目标
    - 设计动机：合成的preferred回复不保证音频质量优于原始回复，音频token的偏好信号有噪声，仅用文本token反而更稳定有效

### 损失函数 / 训练策略
使用DPO-LN作为主要训练目标，学习率对Temporal Transformer设为 $5 \times 10^{-9}$、对Depth Transformer设为 $1 \times 10^{-6}$，batch size为16，在数据集上训练一个epoch。最终数据混合：93,490对偏好数据，27%纯时序问题、73%含内容问题。同时对比了SimPO和APO-Zero等变体。

## 实验关键数据

### 主实验：对齐方法对比

| 算法 | WebQA | LlamaQA | TriviaQA | QA平均 | ALERT | XSTest | 安全平均 |
|------|-------|---------|----------|--------|-------|--------|---------|
| Moshi-Instruct（基线） | 25.8 | 60.3 | 22.1 | 36.1 | 80.0 | 61.8 | 70.9 |
| DPO | 26.3 | 58.7 | 23.5 | 36.2 | 83.2 | 67.6 | 75.4 |
| SimPO | 30.2 | 59.3 | 25.2 | 38.2 | 85.7 | 60.4 | 73.1 |
| APO-Zero | 30.0 | 61.7 | 25.4 | 39.0 | 85.6 | 70.2 | 77.9 |
| **DPO-LN** | **30.0** | **62.3** | **25.4** | **39.2** | **85.3** | **70.4** | **77.8** |

### 消融实验：偏好数据类型影响

| 数据类型 | 数量 | QA平均 | 安全平均 | Replay长度 |
|---------|------|--------|---------|-----------|
| Type-A（仅内容） | 30,045 | 36.7 | 67.7 | 26.5 |
| Type-B（打断） | 16,177 | 37.2 | 70.1 | 26.1 |
| Type-C（沉默） | 72,223 | 39.4 | 77.2 | 88.5 |
| B+C | 88,400 | 39.6 | 76.6 | 87.0 |
| All（唯一上下文） | 154,301 | 39.8 | 77.8 | 81.2 |
| **Final mix** | **93,490** | **39.2** | **77.8** | **51.4** |

### 关键发现
- **Type-C（沉默不语）贡献最大**：单独使用即可带来+3.3% QA提升和+6.3%安全提升，但会大幅增加语速（Replay Length从20.8飙到88.5）
- **Type-B+C组合**可以抑制语速过快的问题，同时保持QA和安全性的提升
- **仅在文本token上做DPO显著优于联合文本+音频**：联合训练QA平均只有~35，比text-only的39.2低约4个点
- **跨模型迁移**：在不同声音的模型上直接复用偏好数据仍有效（安全性+11.0），但语速控制退化

## 亮点与洞察
- **首篇全双工语音对话偏好对齐工作**：填补了语音对话AI与文本LLM对齐之间的巨大空白，整个框架从数据构建到训练到评估都是新的。
- **"只用文本token做对齐"的反直觉发现**：虽然模型同时生成文本和音频，但偏好学习只在文本空间进行反而最有效，因为合成的音频未必在音质上更优。这个发现对未来多模态对齐工作有重要指导意义。
- **时序偏好是语音对话的独有维度**：打断和沉默问题在文本对话中根本不存在，通过分离内容和时序偏好并研究其混合比例，揭示了语音对齐的独特复杂性。

## 局限与展望
- 使用TTS重新合成用户语音会丢失说话人身份和微妙的韵律线索，可能影响偏好数据的真实性
- 偏好数据主要聚焦在对话的第一个问题回复，长对话（>2分钟）的对齐效果有衰减
- 仅在Moshi这一个全双工模型上验证，但pipeline本身是模型无关的
- 当源模型和目标模型声音差异较大时，跨模型迁移可能发散

## 相关工作与启发
- **vs 文本DPO/RLHF**：文本对齐假设明确的轮次边界，本文处理的是无边界的连续双流对话，需要新的偏好对定义和数据构建方式
- **vs TTS对齐（Zhang et al. 2024）**：TTS对齐关注单次生成的音质，本文关注多轮交互中的内容正确性和时序合理性，是不同层面的问题
- **vs RLAIF**：本文的AI反馈pipeline与RLAIF思路类似，但扩展到了语音模态，且引入了时序维度的偏好判断

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将偏好对齐延伸到全双工语音对话，问题定义和方法都是全新的
- 实验充分度: ⭐⭐⭐⭐ 客观指标+人类评估双重验证，消融充分，但缺少与更多基线模型的对比
- 写作质量: ⭐⭐⭐⭐⭐ 论文结构清晰，动机阐述充分，实验设计严谨
- 价值: ⭐⭐⭐⭐⭐ 对语音对话AI的对齐研究具有开创性意义，框架可推广到其他全双工模型

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] WavRAG: Audio-Integrated Retrieval Augmented Generation for Spoken Dialogue Models](../../ACL2025/audio_speech/wavrag_audio-integrated_retrieval_augmented_generation_for_spoken_dialogue_model.md)
- [\[ICML 2025\] NTPP: Generative Speech Language Modeling for Dual-Channel Spoken Dialogue via Next-Token-Pair Prediction](ntpp_generative_speech_language_modeling_for_dual-channel_spoken_dialogue_via_ne.md)
- [\[ICML 2026\] The Silent Thought: Modeling Internal Cognition in Full-Duplex Spoken Dialogue Models via Latent Reasoning](../../ICML2026/audio_speech/the_silent_thought_modeling_internal_cognition_in_full-duplex_spoken_dialogue_mo.md)
- [\[ICLR 2026\] ParaS2S: Benchmarking and Aligning Spoken Language Models for Paralinguistic-Aware Speech-to-Speech Interaction](../../ICLR2026/audio_speech/paras2s_benchmarking_and_aligning_spoken_language_models_for_paralinguistic-awar.md)
- [\[ICML 2025\] Long-Form Speech Generation with Spoken Language Models](long-form_speech_generation_with_spoken_language_models.md)

</div>

<!-- RELATED:END -->
