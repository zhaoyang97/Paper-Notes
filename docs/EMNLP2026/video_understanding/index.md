---
title: >-
  EMNLP2026 视频理解论文汇总 · 5篇论文解读
description: >-
  5篇EMNLP2026的视频理解方向论文解读，涵盖问答、推理、压缩/编码、语义分割等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "EMNLP2026"
  - "视频理解"
  - "论文解读"
  - "论文笔记"
  - "问答"
  - "推理"
  - "压缩/编码"
  - "语义分割"
item_list:
  - u: "tempcore_are_video_qa_benchmarks_temporally_grounded/"
    t: "TempCore: Are Video QA Benchmarks Temporally Grounded?"
  - u: "chronovision_temporal_reasoning_via_latent_state_reconstruction/"
    t: "ChronoVision: Temporal Reasoning via Latent State Reconstruction"
  - u: "longspace_exploring_long_horizon_spatial_memory_from_perception_to_recall_in_vid/"
    t: "LongSpace: Exploring Long-Horizon Spatial Memory from Perception to Recall in Video"
  - u: "streaming_atomic_action_segmentation_in_egocentric_videos_vi/"
    t: "Streaming Atomic Action Segmentation in Egocentric Videos via Iterative Boundary Refinement"
  - u: "videoagent_all_in_one_framework_for_video_understanding_and_editing/"
    t: "VideoAgent: All-in-One Framework for Video Understanding and Editing"
item_total: 5
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 📹 视频理解

**💬 EMNLP2026** · **5** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (10)](../../ICLR2027/video_understanding/index.md) · [🤖 AAAI2027 (6)](../../AAAI2027/video_understanding/index.md) · [🧠 NeurIPS2026 (15)](../../NeurIPS2026/video_understanding/index.md) · [🎞️ ECCV2026 (12)](../../ECCV2026/video_understanding/index.md) · [📷 CVPR2026 (190)](../../CVPR2026/video_understanding/index.md) · [🔬 ICLR2026 (48)](../../ICLR2026/video_understanding/index.md)

**[TempCore: Are Video QA Benchmarks Temporally Grounded?](tempcore_are_video_qa_benchmarks_temporally_grounded.md)**

:   论文提出基于最相关与最不相关帧对比的帧选择敏感度（FSS）与语言独立性分数（LIS），审计发现六大主流视频问答基准中仅有 5.5%–31% 的样本真正需要时序帧选择，据此构建了无需人工重新标注的时序紧凑评测子集 TEMPCORE。

**[ChronoVision: Temporal Reasoning via Latent State Reconstruction](chronovision_temporal_reasoning_via_latent_state_reconstruction.md)**

:   ChronoVision 针对多模态大语言模型在连续时序物理推理中因纯文本表达失真而导致的推理瓶颈，提出在隐空间重构最终状态表征并通过注意力聚焦动态区域，结合过程接地的多目标 GRPO 强化学习，在严格视频乱序重排基准 Vbvr-VQA 和真实物理基准 IntPhys 2 上取得了显著超越现有开源与商业模型的 SOTA 表现。

**[LongSpace: Exploring Long-Horizon Spatial Memory from Perception to Recall in Video](longspace_exploring_long_horizon_spatial_memory_from_perception_to_recall_in_vid.md)**

:   针对长视频中 3D 空间线索跨时程分散且易被冗余视觉 token 稀释的痛点，本文提出了融合 3D 空间结构感知（SSP）与分层 KV 记忆（HKM）的统一架构 LongSpace，并构建了涵盖秒级至小时级室内漫游的长时程空间记忆评测基准 LongSpace-Bench，在空间记忆回溯与多项基准上取得显著突破。

**[Streaming Atomic Action Segmentation in Egocentric Videos via Iterative Boundary Refinement](streaming_atomic_action_segmentation_in_egocentric_videos_vi.md)**

:   本文提出了 CoTT（Chains of Temporal Transitions），一个无需人工标注的第一人称流式原子动作分割框架，通过解耦的 LVLM 时序转移描述、长上下文语言聚合与视觉回溯精修生成高密度伪标签，并将其蒸馏到轻量因果循环在线模型 CoTT-Lite 中进行迭代自引导，实现了超越传统监督基线的在线动作定位性能。

**[VideoAgent: All-in-One Framework for Video Understanding and Editing](videoagent_all_in_one_framework_for_video_understanding_and_editing.md)**

:   VideoAgent 提出了一体化视频理解与编辑智能体框架，通过具备全局感知的镜头规划与多模态检索实现长视频叙事连贯性，并利用基于文本梯度的图拓扑优化动态编排 30 余个专用工具智能体，在显著降本的同时达成接近人类专业水准的自动化视频创作。
