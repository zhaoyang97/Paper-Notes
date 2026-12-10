---
title: >-
  AAAI2027 视频生成论文汇总 · 5篇论文解读
description: >-
  5篇AAAI2027的视频生成方向论文解读，涵盖视频生成、语音、扩散模型、人脸/视线、布局/合成、自监督学习等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "视频生成"
  - "论文解读"
  - "论文笔记"
  - "语音"
  - "扩散模型"
  - "人脸/视线"
  - "布局/合成"
  - "自监督学习"
item_list:
  - u: "av-safetybench_a_safety_benchmark_for_text-to-audio-video_generation/"
    t: "AV-SafetyBench: A Safety Benchmark for Text-to-Audio-Video Generation"
  - u: "avcache_cross-modal-aware_diffusion_caching_for_fast_audio-video_generation/"
    t: "AVCache: Cross-Modal-Aware Diffusion Caching for Fast Audio-Video Generation"
  - u: "dynamite_an_audio-driven_talking_head_dataset_with_natural_head_pose_and_gaze/"
    t: "DYNAMITE: An Audio-Driven Talking Head Dataset with Natural Head Pose and Gaze"
  - u: "memoria_memory-augmented_test-time_prompt_repair_for_compositional_video_generat/"
    t: "Memoria: Memory-Augmented Test-Time Prompt Repair for Compositional Video Generation"
  - u: "vibeflow_versatile_video_chroma-lux_editing_through_self-supervised_learning/"
    t: "VibeFlow: Versatile Video Chroma-Lux Editing through Self-Supervised Learning"
item_total: 5
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🎬 视频生成

**🤖 AAAI2027** · **5** 篇论文解读

📌 **同领域跨会议浏览：** [🎞️ ECCV2026 (24)](../../ECCV2026/video_generation/index.md) · [📷 CVPR2026 (182)](../../CVPR2026/video_generation/index.md) · [🔬 ICLR2026 (97)](../../ICLR2026/video_generation/index.md) · [💬 ACL2026 (4)](../../ACL2026/video_generation/index.md) · [🧪 ICML2026 (32)](../../ICML2026/video_generation/index.md) · [🤖 AAAI2026 (11)](../../AAAI2026/video_generation/index.md)

🔥 **高频主题：** 视频生成 ×3 · 语音 ×3

**[AV-SafetyBench: A Safety Benchmark for Text-to-Audio-Video Generation](av-safetybench_a_safety_benchmark_for_text-to-audio-video_generation.md)**

:   AV-SafetyBench 在同一生成片段上比较完整音视频、仅视频和仅音频三种安全判定；在五个开源模型中，有四个模型仅看画面会漏掉 41.6–48.3% 的可归因不安全片段。

**[AVCache: Cross-Modal-Aware Diffusion Caching for Fast Audio-Video Generation](avcache_cross-modal-aware_diffusion_caching_for_fast_audio-video_generation.md)**

:   AVCache 在音视频联合生成中始终计算音频、按跨模态漂移选择视频重算时机，并在部分重算步只更新关键视频词元，在 JavisBench 的 600 条提示上将 LTX-2 和 Ovi 的采样分别加速至 2.28× 和 2.46×，同时让声画同步得分接近未缓存模型。

**[DYNAMITE: An Audio-Driven Talking Head Dataset with Natural Head Pose and Gaze](dynamite_an_audio-driven_talking_head_dataset_with_natural_head_pose_and_gaze.md)**

:   DYNAMITE 用同步的多视角录制和逐帧标注捕捉无脚本对话中更广的头姿与凝视变化，并用 PI-LMD 将面部关键点偏差与整体头部姿态差异分开评估。

**[Memoria: Memory-Augmented Test-Time Prompt Repair for Compositional Video Generation](memoria_memory-augmented_test-time_prompt_repair_for_compositional_video_generat.md)**

:   Memoria 先定位冻结视频生成器实际漏掉的事件，再用跨样本积累的修复规则决定是否改写提示并重生成，在 TC-Bench 上将文本到视频和图像到视频的整体转变完成率分别提高至 52.27% 和 21.83%。

**[VibeFlow: Versatile Video Chroma-Lux Editing through Self-Supervised Learning](vibeflow_versatile_video_chroma-lux_editing_through_self-supervised_learning.md)**

:   VibeFlow 从未配对视频中学习把源片段的结构和运动与参考图的色彩和光照重新组合，再用残差速度修正采样轨迹，在 DAVIS-val 的重光照与重着色对比中同时提高了结构保真度和参考相似度。
