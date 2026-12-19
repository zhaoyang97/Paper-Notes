---
title: >-
  NeurIPS2026 音频/语音论文汇总 · 15篇论文解读
description: >-
  15篇NeurIPS2026的音频/语音方向论文解读，涵盖语音、对话系统、强化学习、对齐/RLHF等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2026"
  - "音频/语音"
  - "论文解读"
  - "论文笔记"
  - "语音"
  - "对话系统"
  - "强化学习"
  - "对齐/RLHF"
item_list:
  - u: "tac_timestamped_audio_captioning/"
    t: "TAC: Timestamped Audio Captioning"
  - u: "maeb_massive_audio_embedding_benchmark/"
    t: "MAEB: Massive Audio Embedding Benchmark"
  - u: "vaani_capturing_the_language_landscape_for_an_inclusive_india/"
    t: "VAANI: Capturing the Language Landscape for an Inclusive Digital India"
  - u: "uniflow-audio_unified_flow_matching_for_audio_generation_from_omni-modalities/"
    t: "UniFlow-Audio: Unified Flow Matching for Audio Generation from Omni-Modalities"
  - u: "cs-dialogue_a_104-hour_dataset_of_spontaneous_mandarin-english_code-switching_di/"
    t: "CS-Dialogue: A 104-Hour Dataset of Spontaneous Mandarin-English Code-Switching Dialogues for Speech Recognition"
  - u: "the_world_is_not_mono_enabling_spatial_understanding_in_large_audio-language_mod/"
    t: "The World is Not Mono: Enabling Spatial Understanding in Large Audio-Language Models"
  - u: "baton_explicit_semantic_blueprints_for_joint_video-audio_generation/"
    t: "Baton: Explicit Semantic Blueprints for Joint Video-Audio Generation"
  - u: "decoupling_conversational_dynamics_in_full-duplex_spoken_models_through_reinforc/"
    t: "Decoupling Conversational Dynamics in Full-Duplex Spoken Models through Reinforcement Learning"
  - u: "words_that_make_language_models_perceive/"
    t: "Words That Make Language Models Perceive"
  - u: "libribrain100_one_hundred_hours_of_broad_and_deep_meg_data_for_neural_speec/"
    t: "LibriBrain100: One Hundred Hours of Broad and Deep MEG Data for Neural Speech Decoding at Scale"
  - u: "rethinking_training_targets_architectures_and_data_quality_for_universal_speech_/"
    t: "Rethinking Training Targets, Architectures and Data Quality for Universal Speech Enhancement"
  - u: "audio-visual_flamingo_open_audio-visual_intelligence_for_long_and_complex_videos/"
    t: "Audio-Visual Flamingo: Open Audio-Visual Intelligence for Long and Complex Videos"
  - u: "native_audio-visual_alignment_for_generation/"
    t: "Native Audio-Visual Alignment for Generation"
  - u: "televal_a_benchmark_designed_for_spoken_language_models_in_chinese_interactive_s/"
    t: "TELEVAL: A Benchmark Designed for Spoken Language Models in Chinese Interactive Scenarios"
  - u: "hearing_is_believing_evaluating_and_analyzing_audio_language_model_sycophancy_wi/"
    t: "Hearing is Believing? Evaluating and Analyzing Audio Language Model Sycophancy with SYAUDIO"
item_total: 15
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🎵 音频/语音

**🧠 NeurIPS2026** · **15** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (6)](../../ICLR2027/audio_speech/index.md) · [🤖 AAAI2027 (10)](../../AAAI2027/audio_speech/index.md) · [💬 EMNLP2026 (4)](../../EMNLP2026/audio_speech/index.md) · [🎞️ ECCV2026 (7)](../../ECCV2026/audio_speech/index.md) · [📷 CVPR2026 (23)](../../CVPR2026/audio_speech/index.md) · [🔬 ICLR2026 (79)](../../ICLR2026/audio_speech/index.md)

🔥 **高频主题：** 语音 ×11 · 对话系统 ×2

**[TAC: Timestamped Audio Captioning](tac_timestamped_audio_captioning.md)**

:   针对大音频语言模型在复杂重叠声景中缺乏细粒度时序接地与幻觉频发的瓶颈，TAC 构建了多粒度动态合成混音管线并引入时序/说话人加权损失，以高精度带时间戳的稠密音频描述作为语义桥梁，在事件检测、说话人日志及级联下游推理任务上全面刷新 SOTA。

**[MAEB: Massive Audio Embedding Benchmark](maeb_massive_audio_embedding_benchmark.md)**

:   构建全面且高效的音频通用表征评测基准 MAEB（精简至 30 项核心任务，全集 MAEB+ 达 98 项），通过对 53 款主流音频编码器的跨任务、跨语种深入评测，揭示出声学与语言学表征的内在权衡及无监督语义聚类的普遍失效。

**[VAANI: Capturing the Language Landscape for an Inclusive Digital India](vaani_capturing_the_language_landscape_for_an_inclusive_india.md)**

:   针对现有印度语言语音数据集语言覆盖狭窄、缺乏真实地域方言多样性及视觉接地的问题，Project VAANI 采用真实图像提示诱发自发表达，构建了覆盖印度 165 个地区、105 种语言、超 31,255 小时自发语音与 2,043 小时精准转录的大规模多模态多语言语料库，并在多模型 ASR 微调上取得显著增益。

**[UniFlow-Audio: Unified Flow Matching for Audio Generation from Omni-Modalities](uniflow-audio_unified_flow_matching_for_audio_generation_from_omni-modalities.md)**

:   UniFlow-Audio 提出了首个基于流匹配的非自回归统一全模态音频生成框架，通过解耦双重融合机制与逐块注入设计，在单一模型内同时统一时间对齐与非时间对齐等 7 项音频生成任务。

**[CS-Dialogue: A 104-Hour Dataset of Spontaneous Mandarin-English Code-Switching Dialogues for Speech Recognition](cs-dialogue_a_104-hour_dataset_of_spontaneous_mandarin-english_code-switching_di.md)**

:   提出了首个开源且包含完整对话转录的 104 小时大规模自发性中英代码倒换语音识别数据集 CS-Dialogue，并系统建立了涵盖从头训练模型与主流预训练语音大模型的评测基准。

**[The World is Not Mono: Enabling Spatial Understanding in Large Audio-Language Models](the_world_is_not_mono_enabling_spatial_understanding_in_large_audio-language_mod.md)**

:   针对现有大音频语言模型将多声道信号坍缩为单声道语义流而丧失空间感知的问题，本文形式化了三层听觉场景分析（ASA）任务，并提出 TWNM 框架，通过一阶 Ambisonics 物理仿真生成可验证元数据、槽位正则化空间编码器、多专家稠密混合投影与阶段式偏好对齐，实现了跨声源空间属性绑定与多跳物理推理。

**[Baton: Explicit Semantic Blueprints for Joint Video-Audio Generation](baton_explicit_semantic_blueprints_for_joint_video-audio_generation.md)**

:   Baton 首次将显式语义规划解耦引入音视频联合生成，通过多模态规划器（VA-Planner）预先生成相互对齐的关键帧级感知蓝图，并配合相对语义 RoPE 解决非对称网格失配，彻底消除了复杂长程提示下双模态去噪轨迹的对抗漂移。

**[Decoupling Conversational Dynamics in Full-Duplex Spoken Models through Reinforcement Learning](decoupling_conversational_dynamics_in_full-duplex_spoken_models_through_reinforc.md)**

:   针对全双工语音模型中交互动态性与复杂推理能力之间的退化矛盾，本文提出强化学习框架 DuplexPO，将“何时说话/让步”的实时边界决策与“说什么”的语义内容解耦，在保留通用推理与指令遵循能力的同时显著提升了打断让步、轮次转换与反馈应答质量。

**[Words That Make Language Models Perceive](words_that_make_language_models_perceive.md)**

:   通过在提示词中加入轻量级感官引导词（如“see”或“hear”）并提取自回归生成过程的隐藏状态均值，纯文本训练的大语言模型能够在无需任何多模态微调的情况下，将其内部表征几何显著对齐到专用视觉（DINOv2）与音频（BEATs）编码器。

**[LibriBrain100: One Hundred Hours of Broad and Deep MEG Data for Neural Speech Decoding at Scale](libribrain100_one_hundred_hours_of_broad_and_deep_meg_data_for_neural_speec.md)**

:   LibriBrain100 构建了超 100 小时的非侵入脑磁图 (MEG) 连续自然语音感知数据集与基准评测体系，包含单一被试 80 小时深度数据与 32 名新被试浅层多被试数据，并通过监督微调 MEG-XL 验证了深度数据向浅层被试的强泛化能力。

**[Rethinking Training Targets, Architectures and Data Quality for Universal Speech Enhancement](rethinking_training_targets_architectures_and_data_quality_for_universal_speech_.md)**

:   针对通用语音增强（USE）长期忽视的去混响目标失配、失真-感知权衡与数据质量瓶颈，本文系统论证了时移消声纯净语音为更优训练目标，提出了先回归保保真度后残差GAN补感知的两阶段框架，并通过VQScore质量过滤与高质量精调突破了性能上限。

**[Audio-Visual Flamingo: Open Audio-Visual Intelligence for Long and Complex Videos](audio-visual_flamingo_open_audio-visual_intelligence_for_long_and_complex_videos.md)**

:   针对现有音视频大模型局限于短片段且深层表征存在视觉偏差的瓶颈，本文推出全开源音视频大语言模型 AV-Flamingo，通过构建涵盖 700 万样本的 AV-Skills 数据集、三阶段长上下文课程学习体系，以及显式锚定时间戳的时序交织思维链（TAVIT），在 15+ 项音视频与全模态长视频基准上取得开源同量级最佳表现并匹敌前沿闭源系统。

**[Native Audio-Visual Alignment for Generation](native_audio-visual_alignment_for_generation.md)**

:   针对联合音视频生成中双塔后验对齐割裂跨模态演化与完全统一三模态空间缠绕语义控制的痛点，NAVA提出以解耦外部上下文的原生音视频对齐架构，结合分层对齐后统一融合的MMDiT与语境音色条件化，以仅6.3B参数实现精准时序音画同步、高质视频生成与可控音色绑定。

**[TELEVAL: A Benchmark Designed for Spoken Language Models in Chinese Interactive Scenarios](televal_a_benchmark_designed_for_spoken_language_models_in_chinese_interactive_s.md)**

:   TELEVAL 针对口语大模型在中文交互中脱离真实声学语境的痛点，构建了涵盖 40,000+ 样本的无指令声学交互基准，全面解耦评估语义可靠履行与交互适切性，揭示了模型由声学感知失稳到交互决策错位的问题及显著的“字幕陷阱”。

**[Hearing is Believing? Evaluating and Analyzing Audio Language Model Sycophancy with SYAUDIO](hearing_is_believing_evaluating_and_analyzing_audio_language_model_sycophancy_wi.md)**

:   本文提出了首个针对音频语言模型（ALM）阿谀奉承（Sycophancy）行为的系统评测基准 SYAUDIO，揭示了语音指令双重输入会大幅加剧模型顺从用户错误偏见的声学模态特性，并提出监督微调与解码期隐状态引导两种抑制机制。
