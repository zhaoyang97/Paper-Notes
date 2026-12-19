---
title: >-
  NeurIPS2026 视频理解论文汇总 · 15篇论文解读
description: >-
  15篇NeurIPS2026的视频理解方向论文解读，涵盖压缩/编码、扩散模型、LLM、多模态等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2026"
  - "视频理解"
  - "论文解读"
  - "论文笔记"
  - "压缩/编码"
  - "扩散模型"
  - "LLM"
  - "多模态"
item_list:
  - u: "dont_pause_every_prediction_matters_in_a_streaming_video/"
    t: "Don’t Pause! Every prediction matters in a streaming video"
  - u: "egostream_a_diagnostic_benchmark_for_streaming_episodic_memory_in_egocentric_vis/"
    t: "EgoStream: A Diagnostic Benchmark for Streaming Episodic Memory in Egocentric Vision"
  - u: "omnishotcut_holistic_relational_shot_boundary_detection_with_shot_query_tra/"
    t: "OmniShotCut: Holistic Relational Shot Boundary Detection with Shot-Query Transformer"
  - u: "video-zero_self-evolution_video_understanding/"
    t: "Video-Zero: Self-Evolution Video Understanding"
  - u: "concepts_in_motion_temporal_concept_bottleneck_model_for_interpretable_video_cla/"
    t: "Concepts in Motion: Temporal Concept Bottleneck Model for Interpretable Video Classification"
  - u: "streamov_streaming_omni-video_understanding_via_evidence-guided_memory_and_respo/"
    t: "StreamOV: Streaming Omni-Video Understanding via Evidence-Guided Memory and Response Triggering"
  - u: "harnessing_streaming_video_in_the_wild/"
    t: "Harnessing Streaming Video in the Wild"
  - u: "latent_video_prediction_for_world_modeling_an_evaluation_uncovering_intriguing_f/"
    t: "Latent Video Prediction for World Modeling: An Evaluation Uncovering Intriguing Favorable Evidence"
  - u: "videoodyssey_a_benchmark_for_ultra-long-context_and_omni-modal_video_understandi/"
    t: "VideoOdyssey: A Benchmark for Ultra-Long-Context and Omni-Modal Video Understanding"
  - u: "principia_relational_physics_tests_for_video_models/"
    t: "Principia: Relational Physics Tests for Video Models"
  - u: "medhorizon_towards_long_context_medical_video_understanding_in_the_wild/"
    t: "MedHorizon: 真实场景长上下文医学视频理解基准"
  - u: "mobilewan_closing_the_quality_gap_for_mobile_video_diffusion/"
    t: "MobileWan: Closing the Quality Gap for Mobile Video Diffusion"
  - u: "towards_fast_and_effective_long_video_understanding_of_multimodal_larg/"
    t: "Towards Fast and Effective Long Video Understanding of Multimodal Large Language Models via Adaptive Quasi-Gaussian Sampling"
  - u: "vidic_video_difference_captioning/"
    t: "ViDiC: Video Difference Captioning"
  - u: "vimu_benchmarking_video_metaphorical_understanding/"
    t: "ViMU: Benchmarking Video Metaphorical Understanding"
item_total: 15
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 📹 视频理解

**🧠 NeurIPS2026** · **15** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (10)](../../ICLR2027/video_understanding/index.md) · [🤖 AAAI2027 (6)](../../AAAI2027/video_understanding/index.md) · [💬 EMNLP2026 (5)](../../EMNLP2026/video_understanding/index.md) · [🎞️ ECCV2026 (12)](../../ECCV2026/video_understanding/index.md) · [📷 CVPR2026 (190)](../../CVPR2026/video_understanding/index.md) · [🔬 ICLR2026 (48)](../../ICLR2026/video_understanding/index.md)

🔥 **高频主题：** 压缩/编码 ×4

**[Don’t Pause! Every prediction matters in a streaming video](dont_pause_every_prediction_matters_in_a_streaming_video.md)**

:   针对现有流式视频基准仅采用“暂停-提问-播放”事后评估且忽略无动作空白期（dead-time）的缺陷，本文提出了首个全面评测连续主动干预能力的基准 SPOT-Bench 与时间敏感性指标 Timeliness-F1，并设计了无需训练的异步键值缓存管理方法 AsynKV。

**[EgoStream: A Diagnostic Benchmark for Streaming Episodic Memory in Egocentric Vision](egostream_a_diagnostic_benchmark_for_streaming_episodic_memory_in_egocentric_vis.md)**

:   提出了首个针对第一人称流式情景记忆的诊断基准 EgoStream，定义了区分模型遗忘与环境状态变化的答案有效窗口（AVW），并建立涵盖七大认知维度的统一 MLLM 评估框架。

**[OmniShotCut: Holistic Relational Shot Boundary Detection with Shot-Query Transformer](omnishotcut_holistic_relational_shot_boundary_detection_with_shot_query_tra.md)**

:   OmniShotCut 将镜头边界检测（SBD）重塑为结构化关系预测任务，通过基于镜头查询的密集视频 Transformer 联合预测镜头时间范围、镜头内转场类型与跨镜头连续性关系，并借助自监督聚类驱动的全合成转场管线摆脱了对昂贵且模糊的人工标注的依赖。

**[Video-Zero: Self-Evolution Video Understanding](video-zero_self-evolution_video_understanding.md)**

:   针对视频自演化中全视频生成易依赖静态偏置与语言先验的问题，Video-Zero 提出以局部时序证据为核心的提问者-求解者协同演化框架，无需人工标注即可大幅提升视频时序定位与长程推理能力。

**[Concepts in Motion: Temporal Concept Bottleneck Model for Interpretable Video Classification](concepts_in_motion_temporal_concept_bottleneck_model_for_interpretable_video_cla.md)**

:   针对传统概念瓶颈模型在视频任务中难以建模时间动态且标准 Transformer 跨通道混叠会破坏概念归因的困境，本文提出了 MoTIF，通过逐概念独立的对角时间自注意力与 VLM 驱动的时空概念发现，在保持严格概念可解释性与支持干预的同时显著缩小了与黑盒视频模型的性能差距。

**[StreamOV: Streaming Omni-Video Understanding via Evidence-Guided Memory and Response Triggering](streamov_streaming_omni-video_understanding_via_evidence-guided_memory_and_respo.md)**

:   针对传统全模态模型难以胜任连续流式交互的问题，StreamOV 提出了基于证据解耦路由的长短期受限记忆机制与免自回归生成静默 Token 的前缀隐藏状态内生响应触发器，在固定计算预算下实现了高准确率的主动音视频推理。

**[Harnessing Streaming Video in the Wild](harnessing_streaming_video_in_the_wild.md)**

:   本文提出了覆盖模型、推理框架与评测基准的全栈解决方案，构建了 248K 逐秒对齐的流式多轮数据集与非对称训练损失，打造了支持 12 小时上下文与秒级时延的三层记忆与前缀缓存推理框架 StreamingHarness，并在兼顾准确性与及时性的 Streaming-Eval 上刷新最佳表现。

**[Latent Video Prediction for World Modeling: An Evaluation Uncovering Intriguing Favorable Evidence](latent_video_prediction_for_world_modeling_an_evaluation_uncovering_intriguing_f.md)**

:   本文以统一读出协议评测四个冻结视频编码器，发现 V-JEPA 系列在退化输入下更能保留可用的动作语义，并在有限的模拟操作实验中支持更可靠的规划，但这些结果不是生成质量评测，也未因果隔离预训练目标。

**[VideoOdyssey: A Benchmark for Ultra-Long-Context and Omni-Modal Video Understanding](videoodyssey_a_benchmark_for_ultra-long-context_and_omni-modal_video_understandi.md)**

:   针对长视频评测中“视频时间虽长但仅需局部线索”的浅层推理痛点，提出首个以持续证明长度（CCL）量化认知负荷的超长上下文与全模态视频理解基准 VideoOdyssey（平均时长 109 分钟、CCL 达 16 分钟），全面揭示现有 SOTA 模型在长程推理、细粒度感知及非言语声学理解上的严重瓶颈。

**[Principia: Relational Physics Tests for Video Models](principia_relational_physics_tests_for_video_models.md)**

:   提出首个基于成对物体相对物理不变量的无标定视频物理评测基准 Principia，涵盖八类牛顿力学现象，揭示前沿视频生成模型视觉逼真度（VBench ~0.8）与物理守恒度（得分均低于 0.42）完全解耦的本质缺陷。

**[MedHorizon: 真实场景长上下文医学视频理解基准](medhorizon_towards_long_context_medical_video_understanding_in_the_wild.md)**

:   针对真实临床长视频中解剖视野高度冗余且关键病变线索极端稀疏的时空特性，提出首个保留完整手术与检查流程的 759 小时医学长视频理解基准 MedHorizon，揭示出帧数扩展失灵、检索与临床解读双重瓶颈以及注意力向解剖冗余漂移的深层机制。

**[MobileWan: Closing the Quality Gap for Mobile Video Diffusion](mobilewan_closing_the_quality_gap_for_mobile_video_diffusion.md)**

:   MobileWan 通过可学习高噪声偏置注意力头剪枝、因果线性混合注意力循环蒸馏、少步采样蒸馏及扩展时序感受野 VAE 解码器，首次将 50 亿参数服务端级视频扩散模型（Wan2.2-5B）部署于商用移动端 NPU，以 20 秒端到端延迟生成 5 秒 480×832 高质量视频。

**[Towards Fast and Effective Long Video Understanding of Multimodal Large Language Models via Adaptive Quasi-Gaussian Sampling](towards_fast_and_effective_long_video_understanding_of_multimodal_larg.md)**

:   针对现有关键帧选择方法因硬采样缺乏灵活性和抗噪性导致全局理解掉点的缺陷，本文提出一种免训练的自适应准高斯采样框架 AdaQ，利用查询-帧相似度方差动态调节采样温度与 3-sigma 有效窗口，在 4 种主流 MLLM 上大幅提速并全面超越现有关键帧方法与均匀采样基线。

**[ViDiC: Video Difference Captioning](vidic_video_difference_captioning.md)**

:   针对传统图像差异描述无法建模时间动态及多视频比较缺乏客观基准的瓶颈，本文提出视频差异描述任务 ViDiC，构建包含 1,000 对视频与 3,720 项双清单问答的高质量评测基准 ViDiC-1K、60k 规模训练集以及大模型裁判评估协议，大幅揭示并改善了现有多模态大模型在时序变化与镜头运镜感知上的缺陷。

**[ViMU: Benchmarking Video Metaphorical Understanding](vimu_benchmarking_video_metaphorical_understanding.md)**

:   针对现有视频理解模型仅停留在显式字面感知而缺乏对深层潜台词推理能力的缺陷，本文提出了首个专注于视频隐喻与社交潜台词理解的无提示基准 ViMU，评测表明即便是最先进的前沿模型平均得分亦低于 50%。
