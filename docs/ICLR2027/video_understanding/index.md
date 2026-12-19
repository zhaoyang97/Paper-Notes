---
title: >-
  ICLR2027 视频理解论文汇总 · 10篇论文解读
description: >-
  10篇ICLR2027的视频理解方向论文解读，涵盖推理、压缩/编码、目标跟踪、强化学习等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "视频理解"
  - "论文解读"
  - "论文笔记"
  - "推理"
  - "压缩/编码"
  - "目标跟踪"
  - "强化学习"
item_list:
  - u: "cogniroute_learning_to_route_social_evidence_in_omni-modal_models/"
    t: "CogniRoute: Learning to Route Social Evidence in Omni-Modal Models"
  - u: "live_assistant_learning_whether_when_and_whom_to_assist_in_real-world_live_socia/"
    t: "Live Assistant: Learning Whether, When, and Whom to Assist in Real-World Live Social Streams"
  - u: "memlife_curating_and_reasoning_over_long-term_egocentric_video_memories/"
    t: "MemLife: Curating and Reasoning over Long-Term Egocentric Video Memories"
  - u: "onestreamer_unifying_perception_memory_and_proactive_response_in_streaming_video/"
    t: "OneStreamer: Unifying Perception, Memory, and Proactive Response in Streaming Video Interaction"
  - u: "sam3rl_memory_control_via_reinforcement_learning_for_visual_object_tracking/"
    t: "SAM3RL: Memory Control via Reinforcement Learning for Visual Object Tracking"
  - u: "suppressing_the_shortcut_hidden_behind_the_gains_of_videollm_fine-tuning/"
    t: "Suppressing the Shortcut Hidden Behind the Gains of VideoLLM Fine-Tuning"
  - u: "vedje_video-efficient_discriminative_joint_encoder_for_scalable_video-text_retri/"
    t: "VEDJE: Video-Efficient Discriminative Joint Encoder for Scalable Video-Text Retrieval"
  - u: "videoseeker_incentivizing_instance-level_video_understanding_via_native_agentic_/"
    t: "VideoSeeker: Incentivizing Instance-level Video Understanding via Native Agentic Tool Invocation"
  - u: "vtrajembed_aligning_text_with_video_object_trajectories_via_spatiotemporal_embed/"
    t: "VTrajEmbed: Aligning Text with Video Object Trajectories via Spatiotemporal Embeddings"
  - u: "when_left_is_right_camera-motion_understanding_beyond_screen/"
    t: "When Left Is Right? Camera-Motion Understanding beyond Screen"
item_total: 10
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 📹 视频理解

**🔬 ICLR2027** · **10** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (6)](../../AAAI2027/video_understanding/index.md) · [🧠 NeurIPS2026 (55)](../../NeurIPS2026/video_understanding/index.md) · [💬 EMNLP2026 (23)](../../EMNLP2026/video_understanding/index.md) · [🎞️ ECCV2026 (111)](../../ECCV2026/video_understanding/index.md) · [📷 CVPR2026 (190)](../../CVPR2026/video_understanding/index.md) · [🔬 ICLR2026 (48)](../../ICLR2026/video_understanding/index.md)

**[CogniRoute: Learning to Route Social Evidence in Omni-Modal Models](cogniroute_learning_to_route_social_evidence_in_omni-modal_models.md)**

:   本文提出面向全模态社交视频问答的图式引导混合专家框架 CogniRoute，通过训练期专用的三轴认知图式对齐 MoE 全局路由分布，并结合路由感知的双分支强化学习联合优化文本生成与专家分配，在自建诊断基准 OmniSocialBench 上达到 59.38% 平均准确率，分别领先最强闭源模型和开源全模态基线 15.33 与 26.77 个百分点。

**[Live Assistant: Learning Whether, When, and Whom to Assist in Real-World Live Social Streams](live_assistant_learning_whether_when_and_whom_to_assist_in_real-world_live_socia.md)**

:   本文提出 LiveAssistant 框架，将真实直播场景下的辅助任务形式化为融合原生音视频、弹幕评论与平台信号的混合主动多方决策问题，并通过标记感知多轮微调（MA-MSFT）与流式多轮组序列策略优化（SM-GSPO）联合解决「是否介入、何时介入、服务谁、说什么」，在自建真实直播评测基准上将状态决策准确率、对象路由准确率与端到端任务准确率分别提升至 71.14%、72.67% 和 58.41%。

**[MemLife: Curating and Reasoning over Long-Term Egocentric Video Memories](memlife_curating_and_reasoning_over_long-term_egocentric_video_memories.md)**

:   本文提出面向长程第一人称视频问答的记忆系统 MemLife（以时间与实体对齐的第一人称文本情节配合时间索引智能体读取器），以及仅优化记忆写入器的强化学习框架 MemOpt，在四个长程基准上无需访问原视频即可超越最强基线 8.4%–17.0%，同时将记忆存储体积压低至 0.67–0.68 MB/h。

**[OneStreamer: Unifying Perception, Memory, and Proactive Response in Streaming Video Interaction](onestreamer_unifying_perception_memory_and_proactive_response_in_streaming_video.md)**

:   OneStreamer 通过统一的主动生成接口，将与查询无关的分层字幕记忆写入（PHCM）、按输出锚点定额筛选的主动状态转移学习（PSTL）以及证据对齐的百万级流式语料（OneStreamer-1M）融为一体，仅用 4B 参数就在 8 个在线视频理解与主动交互基准上全部刷新最佳成绩。

**[SAM3RL: Memory Control via Reinforcement Learning for Visual Object Tracking](sam3rl_memory_control_via_reinforcement_learning_for_visual_object_tracking.md)**

:   本文提出 SAM3RL，将 SAM 3 跟踪器的固定容量记忆库更新建模为马尔可夫决策过程，并用 PPO 训练轻量级 MLP 控制器决策帧淘汰，在不增加推理开销的前提下在 12 个视觉目标跟踪与视频目标分割基准中的 10 个上刷新 SOTA（VOTS2026 +3.6、VOT-LT2022 +5.5、MOSEv2 +1.1）。

**[Suppressing the Shortcut Hidden Behind the Gains of VideoLLM Fine-Tuning](suppressing_the_shortcut_hidden_behind_the_gains_of_videollm_fine-tuning.md)**

:   针对视频大语言模型（VideoLLM）在监督微调（SFT）过程中隐蔽习得文本捷径、导致分布偏移下泛化收益丧失的问题，本文提出正交投影微调方法 VETO，通过校准无视频文本激活子空间并在每步更新中将 LoRA 权重投影至其正交补空间，以几乎零额外开销（1.06× SFT）在保持分布内精度的同时显著抑制文本捷径，并在 6 个分布外视频理解基准上全面超越标准 SFT。

**[VEDJE: Video-Efficient Discriminative Joint Encoder for Scalable Video-Text Retrieval](vedje_video-efficient_discriminative_joint_encoder_for_scalable_video-text_retri.md)**

:   本文提出 VEDJE，通过离线按帧压缩并保留时序分组的紧凑视频缓存、训练期未来特征变化预测监督与轻量级 33M 联合重排序器，在避免查询时视觉编码的前提下显著提升视频-文本双向检索精度，在 MSR-VTT 上将微调 VideoCLIP-XL 的 T2V R@1 从 56.2 提升至 59.8，且 12 KiB 超小缓存即可基本保住召回率。

**[VideoSeeker: Incentivizing Instance-level Video Understanding via Native Agentic Tool Invocation](videoseeker_incentivizing_instance-level_video_understanding_via_native_agentic_.md)**

:   VideoSeeker 提出面向视觉提示实例级视频理解的原生智能体工具调用范式，结合四阶段全自动数据合成流水线与 SFT+GRPO 两阶段训练，在 V2P-Bench 上使 8B 模型相对基线提升 +13.7% 并超越 GPT-4o 与 Gemini-2.5-Pro，同时有效迁移至通用长视频基准。

**[VTrajEmbed: Aligning Text with Video Object Trajectories via Spatiotemporal Embeddings](vtrajembed_aligning_text_with_video_object_trajectories_via_spatiotemporal_embed.md)**

:   本文提出以视频目标轨迹为基本对齐单元的多模态嵌入模型 VTrajEmbed，通过 Slow-Fast 双分支时空编码器与基于人工验证关系掩码的双向对比学习，在自建基准 Text2Traj-Bench 上将文本到轨迹和轨迹到文本检索的 R@1 分别较 Qwen3-VL-Embedding-8B 提升 15.48 和 18.05 个百分点，并可迁移至 5 个全局视频检索数据集取得 49.48% 的平均 R@1。

**[When Left Is Right? Camera-Motion Understanding beyond Screen](when_left_is_right_camera-motion_understanding_beyond_screen.md)**

:   本文提出 **CameraVLM**，在 9B 视频视觉语言模型中引入受位姿监督的相机 token（表征屏外相机运动）与受轨迹监督的光流 token（表征屏内主体/背景运动），并通过两阶段状态-语言对齐训练，在三大相机运动理解基准上大幅超越全部开源与专用模型并追平甚至超越 GPT-6 Astra 与人类平均水平。
