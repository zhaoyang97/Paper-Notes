---
title: >-
  ICLR2027 音频/语音论文汇总 · 6篇论文解读
description: >-
  6篇ICLR2027的音频/语音方向论文解读，涵盖语音、对话系统等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "音频/语音"
  - "论文解读"
  - "论文笔记"
  - "语音"
  - "对话系统"
item_list:
  - u: "audiofm_towards_general_purpose_audio_representation_learning/"
    t: "AudioFM: Towards General Purpose Audio Representation Learning"
  - u: "gslm2_multi-stream_speech_representation_learning_and_generative_spoken_language/"
    t: "GSLM2: Multi-Stream Speech Representation Learning and Generative Spoken Language Modeling"
  - u: "mmae_a_massive_multitask_audio_editing_benchmark/"
    t: "MMAE: A Massive Multitask Audio Editing Benchmark"
  - u: "mula-bench_a_multilingual_long-form_audio_understanding_benchmark_via_multi-tier/"
    t: "MuLA-Bench: A Multilingual Long-Form Audio Understanding Benchmark via Multi-Tier Auditing"
  - u: "phonological_interference_in_multilingual_speech_models/"
    t: "Phonological Interference in Multilingual Speech Models"
  - u: "why_full-duplex_speech_models_collapse_in_long_conversations/"
    t: "Why Full-Duplex Speech Models Collapse in Long Conversations"
item_total: 6
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🎵 音频/语音

**🔬 ICLR2027** · **6** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (10)](../../AAAI2027/audio_speech/index.md) · [🧠 NeurIPS2026 (56)](../../NeurIPS2026/audio_speech/index.md) · [💬 EMNLP2026 (48)](../../EMNLP2026/audio_speech/index.md) · [🎞️ ECCV2026 (26)](../../ECCV2026/audio_speech/index.md) · [📷 CVPR2026 (23)](../../CVPR2026/audio_speech/index.md) · [🔬 ICLR2026 (79)](../../ICLR2026/audio_speech/index.md)

🔥 **高频主题：** 语音 ×6

**[AudioFM: Towards General Purpose Audio Representation Learning](audiofm_towards_general_purpose_audio_representation_learning.md)**

:   AudioFM 将互补时频掩码视图间的录音级全局对比与跨录音同坐标的掩码潜变量判别（MLD）及掩码感知时序邻域监督相结合，在仅用约 168 万条 AudioSet 音频预训练的条件下，于通用音频、生物声学、医学声学、语音情感识别及帧级声音事件检测等跨领域任务上全面刷新了音频自监督表征性能。

**[GSLM2: Multi-Stream Speech Representation Learning and Generative Spoken Language Modeling](gslm2_multi-stream_speech_representation_learning_and_generative_spoken_language.md)**

:   本文提出面向无文本口语语言建模的 GSLM2 框架，通过带层级可微预测头与熵正则化的自监督编码器 SpidR 2.0 提取多抽象层级的离散语音单元，再由配备流特定头、深度 Transformer 生成头与转移级自蒸馏的多流口语语言模型联合建模，在最高 600 万小时语音和 65 亿参数规模下将口语模型与文本语言模型的数据效率差距缩小约两个数量级。

**[MMAE: A Massive Multitask Audio Editing Benchmark](mmae_a_massive_multitask_audio_editing_benchmark.md)**

:   本文提出了首个面向通用指令式音频编辑的大规模多任务基准 MMAE，覆盖 7 类音频模态、6 级任务复杂度与 8 类编辑操作，通过 2,000 条真实样本与 17,741 条原子化评分细则系统揭示了当前主流模型在精确匹配率上普遍低于 5% 的核心瓶颈。

**[MuLA-Bench: A Multilingual Long-Form Audio Understanding Benchmark via Multi-Tier Auditing](mula-bench_a_multilingual_long-form_audio_understanding_benchmark_via_multi-tier.md)**

:   本文构建了覆盖 16 种原生语言、8 大领域、1,769 段真实长音频（总计 1,377.9 小时）和 5,038 道开放式问答的 MuLA-Bench，通过“语义均衡分配 + 自然声学保留”的双轨设计与多层自动化/专家审计，揭示了 10 个音频语言模型在条件化语言难度、操作依赖的声学-语义鸿沟以及物理时钟定位上的系统性失效。

**[Phonological Interference in Multilingual Speech Models](phonological_interference_in_multilingual_speech_models.md)**

:   本文揭示了多语言音位级语音模型在语码转换与未见语言上的系统性失效机制——音位干扰（模型基于全局上下文推断单一语言并强加其音系，覆盖局部音位决策），将其因果溯源至模型内部的 15 维白化语言子空间，并提出无需外部语言标签的推理时修复方法窗口化语言估计（WLE），在两个音位识别器与一个 TTS 模型上消除了 34%–69% 的干扰且几乎不损单语性能。

**[Why Full-Duplex Speech Models Collapse in Long Conversations](why_full-duplex_speech_models_collapse_in_long_conversations.md)**

:   本文构建了面向数十分钟交互的全双工长时程基准 FD-LHB，揭示了五款主流全双工语音模型均会出现复读、长静默或乱码崩溃，并针对滑动窗口模型定位了「初始化锚点驱逐」与「近期输出自我强化」两大成因，提出免训练的 IAP 与 DRP 干预手段，在保持实时推理的前提下将 1 小时对话中的乱码率从 100% 降至 0% 并大幅抑制复读与长静默。
