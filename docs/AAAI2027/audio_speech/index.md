---
title: >-
  AAAI2027 音频/语音论文汇总 · 10篇论文解读
description: >-
  10篇AAAI2027的音频/语音方向论文解读，涵盖语音、情感分析、对话系统等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "音频/语音"
  - "论文解读"
  - "论文笔记"
  - "语音"
  - "情感分析"
  - "对话系统"
item_list:
  - u: "acmaudio_navigating_reference-induced_desynchronization_in_audio-conditioned_vid/"
    t: "ACMAudio: Navigating Reference-Induced Desynchronization in Audio-Conditioned Video-to-Audio Generation"
  - u: "anyband_unified_multi-bandwidth_speech_extension_via_frequency-aware_in-context_/"
    t: "AnyBand: Unified Multi-Bandwidth Speech Extension via Frequency-Aware In-Context Spectral Infilling"
  - u: "bl3ss_binaural_localization_beyond_geometric_limitations_and_room_reverberation/"
    t: "BL3SS: Binaural Localization Beyond Geometric Limitations and Room Reverberation"
  - u: "continual_multilingual_automatic_speech_recognition_expansion_via_identity-guide/"
    t: "Continual Multilingual Automatic Speech Recognition Expansion via Identity-Guided Acoustic Modulation"
  - u: "dar-dub_a_multi-agent_director-actor-reviewer_framework_for_scenario-level_emoti/"
    t: "DAR-Dub: A Multi-Agent Director-Actor-Reviewer Framework for Scenario-level Emotionally Consistent Movie Dubbing"
  - u: "fast_training_faster_inference_mask-driven_multi-token_prediction_for_speech_llm/"
    t: "Fast Training, Faster Inference: Mask-Driven Multi-Token Prediction for Speech LLMs"
  - u: "janus-talker_dual-route_affective-cognitive_empathy_understanding_for_conversati/"
    t: "Janus-Talker: Dual-Route Affective-Cognitive Empathy Understanding for Conversational Speech Synthesis"
  - u: "mind_the_divergence_divergence-guided_reliability-aware_fusion_and_adaptive_llm_/"
    t: "Mind the Divergence: Divergence-Guided Reliability-Aware Fusion and Adaptive LLM Prompting for Conversational Emotion Recognition"
  - u: "one_voice_unlimited_singing_zero-shot_speech-based_singing_voice_cloning/"
    t: "One Voice, Unlimited Singing: Zero-Shot Speech-Based Singing Voice Cloning"
  - u: "p-muse_prompt-midi-optional_model_for_unified_instrumental_music_synthesis_and_e/"
    t: "P-MUSE: Prompt-MIDI-Optional Model for Unified Instrumental Music Synthesis and Editing"
item_total: 10
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🎵 音频/语音

**🤖 AAAI2027** · **10** 篇论文解读

📌 **同领域跨会议浏览：** [🎞️ ECCV2026 (7)](../../ECCV2026/audio_speech/index.md) · [📷 CVPR2026 (22)](../../CVPR2026/audio_speech/index.md) · [🔬 ICLR2026 (79)](../../ICLR2026/audio_speech/index.md) · [💬 ACL2026 (70)](../../ACL2026/audio_speech/index.md) · [🧪 ICML2026 (36)](../../ICML2026/audio_speech/index.md) · [🤖 AAAI2026 (31)](../../AAAI2026/audio_speech/index.md)

🔥 **高频主题：** 语音 ×6 · 情感分析 ×2 · 对话系统 ×2

**[ACMAudio: Navigating Reference-Induced Desynchronization in Audio-Conditioned Video-to-Audio Generation](acmaudio_navigating_reference-induced_desynchronization_in_audio-conditioned_vid.md)**

:   ACMAudio 用跨模态对齐的编码器和不沿参考时间轴排列的查询 token 做视频配音，在两个基准的有参考场景中取得最低的音画失同步分数，但没有消除引入参考后的同步代价。

**[AnyBand: Unified Multi-Bandwidth Speech Extension via Frequency-Aware In-Context Spectral Infilling](anyband_unified_multi-bandwidth_speech_extension_via_frequency-aware_in-context_.md)**

:   AnyBand 把不同截止频率的语音带宽扩展统一为缺失高频的条件补全，在 VCTK 和 EARS 的标准输入采样率上均取得最低的全频与高频对数谱距离，但感知指标并非处处领先。

**[BL3SS: Binaural Localization Beyond Geometric Limitations and Room Reverberation](bl3ss_binaural_localization_beyond_geometric_limitations_and_room_reverberation.md)**

:   BL3SS 从双耳复数谱中先提取逐耳频谱线索，再自适应融合双耳信息，并用对象槽输出多个声源的位置和活动状态，在未见模拟房间及实测房间响应上降低了定位误差。

**[Continual Multilingual Automatic Speech Recognition Expansion via Identity-Guided Acoustic Modulation](continual_multilingual_automatic_speech_recognition_expansion_via_identity-guide.md)**

:   IGA 在冻结 Whisper 编码器的条件下，用独立的双尺度路由器识别语种，再按语种调制声学特征并选择解码适配器，使 CL-MASR 上跨任务阶段的平均词错误率较 Two-Stage LoRA 分别降低 4.46 和 2.57 个百分点（Whisper-small 和 Whisper-large-v2）。

**[DAR-Dub: A Multi-Agent Director-Actor-Reviewer Framework for Scenario-level Emotionally Consistent Movie Dubbing](dar-dub_a_multi-agent_director-actor-reviewer_framework_for_scenario-level_emoti.md)**

:   DAR-Dub 把多角色动画配音分为导演指导、情绪建模、逐句语音合成和返工评审，在 DAR-Animation 上改善了整场情绪一致性与同一说话人的跨轮情绪过渡。

**[Fast Training, Faster Inference: Mask-Driven Multi-Token Prediction for Speech LLMs](fast_training_faster_inference_mask-driven_multi-token_prediction_for_speech_llm.md)**

:   MSMTP 用不增加序列长度的原位掩码训练语音解码器，推理时用原生输出头一次最多生成三个声学词元；在匹配的 SEED-TTS 比较中，端到端合成加速 1.34–1.77 倍，但识别错误率有所上升。

**[Janus-Talker: Dual-Route Affective-Cognitive Empathy Understanding for Conversational Speech Synthesis](janus-talker_dual-route_affective-cognitive_empathy_understanding_for_conversati.md)**

:   Janus-Talker 将对话中的即时情感线索与对用户需求的推断协调成一条语音表达条件，再以可懂度和情感奖励优化合成，在 NCSSD-EmCap 的八项主比较指标中有七项优于所列基线。

**[Mind the Divergence: Divergence-Guided Reliability-Aware Fusion and Adaptive LLM Prompting for Conversational Emotion Recognition](mind_the_divergence_divergence-guided_reliability-aware_fusion_and_adaptive_llm_.md)**

:   MiD-ERC 用文本、语音和视觉情绪预测之间的分歧调节特征交换、模态融合和大语言模型（LLM）提示，在 IEMOCAP 和 MELD 离线评测上分别取得 73.38% 和 70.60% 的加权 F1。

**[One Voice, Unlimited Singing: Zero-Shot Speech-Based Singing Voice Cloning](one_voice_unlimited_singing_zero-shot_speech-based_singing_voice_cloning.md)**

:   R2Sing 的基准结果表明，歌声自然度、歌词保真和跨域音色一致性可以同时改善，但在这些维度上并非都领先于最强对照。

**[P-MUSE: Prompt-MIDI-Optional Model for Unified Instrumental Music Synthesis and Editing](p-muse_prompt-midi-optional_model_for_unified_instrumental_music_synthesis_and_e.md)**

:   P-MUSE 用同一个流匹配模型按目标 MIDI 生成或局部编辑乐器波形，通过分阶段训练兼容有无对齐 MIDI 的参考录音，并在有匹配基线的生成组里取得更低的 FAD 和更高的音色相似度、起音 F1。
