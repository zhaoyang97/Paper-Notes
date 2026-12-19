---
title: >-
  EMNLP2026 音频/语音论文汇总 · 4篇论文解读
description: >-
  4篇EMNLP2026的音频/语音方向论文解读，涵盖语音、风格迁移、导航、对话系统等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "EMNLP2026"
  - "音频/语音"
  - "论文解读"
  - "论文笔记"
  - "语音"
  - "风格迁移"
  - "导航"
  - "对话系统"
item_list:
  - u: "hyperstyler_low_resource_authorship_style_transfer_via_hypernetw/"
    t: "HyperStyler: Low-resource Authorship Style Transfer via Context-aware Style Navigation and Hypernetworks"
  - u: "wnw_waxing-and-waning_kv_cache_for_long-form_speech_llms/"
    t: "WnW: Waxing-and-Waning KV Cache for Long-Form Speech LLMs"
  - u: "speaking_while_listening_a_survey_and_empirical_audit_of_full_duplex_spoken_dial/"
    t: "Speaking While Listening: A Survey and Empirical Audit of Full-Duplex Spoken Dialogue Systems"
  - u: "beyond_text_following_repairable_arbitration_reversals_in_audio_language_mode/"
    t: "Beyond Text Following: Repairable Arbitration Reversals in Audio-Language Models"
item_total: 4
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🎵 音频/语音

**💬 EMNLP2026** · **4** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (6)](../../ICLR2027/audio_speech/index.md) · [🤖 AAAI2027 (10)](../../AAAI2027/audio_speech/index.md) · [🧠 NeurIPS2026 (15)](../../NeurIPS2026/audio_speech/index.md) · [🎞️ ECCV2026 (7)](../../ECCV2026/audio_speech/index.md) · [📷 CVPR2026 (23)](../../CVPR2026/audio_speech/index.md) · [🔬 ICLR2026 (79)](../../ICLR2026/audio_speech/index.md)

🔥 **高频主题：** 语音 ×2

**[HyperStyler: Low-resource Authorship Style Transfer via Context-aware Style Navigation and Hypernetworks](hyperstyler_low_resource_authorship_style_transfer_via_hypernetw.md)**

:   HyperStyler 将低资源作者写作风格迁移解耦为“上下文感知风格导航”与“参数调制风格实现”两个阶段，通过 Stylo-navigator 计算输入相关的风格坐标，并驱动 Stylo-hypernet 动态生成解码器前缀与低秩适配器参数，在显著降低内容风格纠缠的同时实现极高保真度与高推理效率。

**[WnW: Waxing-and-Waning KV Cache for Long-Form Speech LLMs](wnw_waxing-and-waning_kv_cache_for_long-form_speech_llms.md)**

:   针对长音频语音大模型中 Prefill 与 Decode 阶段注意力严重不匹配导致静态驱逐崩溃的缺陷，本文提出 WnW 动态分层缓存机制，通过离线三路磁头分类与解码期锚点驱动的 CPU-GPU 动态块置换，在仅保留 20% GPU 音频缓存时取得逼近全缓存的转录精度。

**[Speaking While Listening: A Survey and Empirical Audit of Full-Duplex Spoken Dialogue Systems](speaking_while_listening_a_survey_and_empirical_audit_of_full_duplex_spoken_dial.md)**

:   本文针对学术界与工业界将机制各异的口语对话系统笼统标榜为“全双工”的认知混乱，系统提出了三维互补理论框架（L0–L3 决策分层、T×I×R 交互本体、五状态决策状态机），并基于统合的 Full-Duplex-Bench v1.5 基准实施严格实证审计，揭示出架构可行性与训练数据覆盖之间的“实现差距”（Realization Gap）。

**[Beyond Text Following: Repairable Arbitration Reversals in Audio-Language Models](beyond_text_following_repairable_arbitration_reversals_in_audio_language_mode.md)**

:   针对音频语言模型在图文/音文冲突下盲目顺从文本的仲裁反转失效，本文提出一种免训练的门控反事实对数校正算法 GACL，通过因果激活修补定位到答案边界残差流的表征位移，在严格忠实度预算下显著挽救音频遵循决策。
