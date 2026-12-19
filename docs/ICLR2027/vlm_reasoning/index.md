---
title: >-
  ICLR2027 VLMReasoning论文汇总 · 8篇论文解读
description: >-
  8篇ICLR2027的 VLM Reasoning 方向论文解读，涵盖推理、多模态、人脸/视线等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "VLM Reasoning"
  - "论文解读"
  - "论文笔记"
  - "推理"
  - "多模态"
  - "人脸/视线"
item_list:
  - u: "asking_the_world_generalist_physical_reasoning_through_agentic_world_modeling_an/"
    t: "Asking the World: Generalist Physical Reasoning through Agentic World Modeling and Probing"
  - u: "gazevlm_active_vision_via_internal_attention_control_for_multimodal_reasoning/"
    t: "GazeVLM: Active Vision via Internal Attention Control for Multimodal Reasoning"
  - u: "lost_in_adaptation_layer-selective_recovery_of_temporal_reasoning_in_video-langu/"
    t: "Lost in Adaptation: Layer-Selective Recovery of Temporal Reasoning in Video-Language Models"
  - u: "mind_the_spatial_gap_a_benchmark_for_geospatial_reasoning_and_constrained_spatia/"
    t: "Mind the Spatial Gap: A Benchmark for Geospatial Reasoning and Constrained Spatial Editing"
  - u: "prism_a_category-theoretic_framework_for_measuring_and_refining_multimodal_analo/"
    t: "PRISM: A Category-Theoretic Framework for Measuring and Refining Multimodal Analogies"
  - u: "reason_through_the_latent_making_latent_visual_reasoning_necessary/"
    t: "Reason Through the Latent! Making Latent Visual Reasoning Necessary"
  - u: "referflow_beyond_final-target_localization_for_complex_referring_expressions/"
    t: "ReferFlow: Beyond Final-Target Localization for Complex Referring Expressions"
  - u: "visualtrust_video_reasoning_under_on-screen_claim_framing/"
    t: "VisualTrust: Video Reasoning under On-Screen Claim Framing"
item_total: 8
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🧠 VLM Reasoning

**🔬 ICLR2027** · **8** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (7)](../../AAAI2027/vlm_reasoning/index.md) · [🧠 NeurIPS2026 (84)](../../NeurIPS2026/vlm_reasoning/index.md) · [💬 EMNLP2026 (27)](../../EMNLP2026/vlm_reasoning/index.md) · [🎞️ ECCV2026 (171)](../../ECCV2026/vlm_reasoning/index.md) · [📷 CVPR2026 (150)](../../CVPR2026/vlm_reasoning/index.md) · [🔬 ICLR2026 (112)](../../ICLR2026/vlm_reasoning/index.md)

🔥 **高频主题：** 推理 ×6 · 多模态 ×2

**[Asking the World: Generalist Physical Reasoning through Agentic World Modeling and Probing](asking_the_world_generalist_physical_reasoning_through_agentic_world_modeling_an.md)**

:   本文提出免训练的通用物理推理智能体 Asking the World（ATW），通过「世界建模」与「世界探测」两阶段自适应机制，基于 Warp 构建的 PolyWorld Engine 多物理场仿真器与 CEM 系统辨识动态重建并盘问可执行物理世界，在 CLEVRER（80.82%）、ContPhy（70.56%）及真实场景（71.67%）上全面大幅超越主流 VLM 与物理推理基线。

**[GazeVLM: Active Vision via Internal Attention Control for Multimodal Reasoning](gazevlm_active_vision_via_internal_attention_control_for_multimodal_reasoning.md)**

:   GazeVLM 通过在训练阶段为模型自发生成的 `<LOOK>` 边界框施加可释放的连续注意力抑制偏置，并结合 SFT 与 GRPO 将这种自上而下的空间注意力路由内化到标准 VLM 权重中，在推理时完全关闭外部偏置且无需裁剪重编码即可在 4B 骨干上将 HRBench-4k/8k 提升约 4 个点，并以约 $5\times$ 更少的输出 token 显著超越 7B 缩放智能体。

**[Lost in Adaptation: Layer-Selective Recovery of Temporal Reasoning in Video-Language Models](lost_in_adaptation_layer-selective_recovery_of_temporal_reasoning_in_video-langu.md)**

:   本文提出无梯度的层级选择性模型合并框架 MERIT，通过 CMA-ES 在感知约束目标下为视频语言模型的各层自注意力选择 VLM 主导或预适应 LLM 主导的参数插值，在不新增参数与推理开销的前提下恢复被多模态适应削弱的时序推理能力，跨 3 个模型家族和 5 个视频基准在全部 15 项推理指标上取得稳定提升（相对最高达 27.8%）。

**[Mind the Spatial Gap: A Benchmark for Geospatial Reasoning and Constrained Spatial Editing](mind_the_spatial_gap_a_benchmark_for_geospatial_reasoning_and_constrained_spatia.md)**

:   本文提出面向真实城市地理数据的评测基准 GeoSpatialBench，在统一 GIS 语义体系下将 28 类空间关系的问答与约束空间编辑结合起来，并系统揭示了前沿多模态大语言模型在“地图视觉 vs. 结构化矢量”、“定量度量计算”以及“被动识别 vs. 主动编辑”上的显著能力鸿沟。

**[PRISM: A Category-Theoretic Framework for Measuring and Refining Multimodal Analogies](prism_a_category-theoretic_framework_for_measuring_and_refining_multimodal_analo.md)**

:   本文提出基于范畴论的多模态类比度量与迭代优化框架 PRISM：通过四阶段 VLM 管线抽取带语义角色与软边着色的源/目标领域图并计算可解释的 Pullback 评分（在 AnaloBench 叙事类比识别上仅靠该分数即达 82.5% 准确率），再将其作为上下文反馈驱动视觉隐喻生成的测试时迭代修订，在 200 条隐喻评测中将整体 VLM 评委分从 6.83 提升至 7.87，并获得 57.65% 的人工两两偏好率。

**[Reason Through the Latent! Making Latent Visual Reasoning Necessary](reason_through_the_latent_making_latent_visual_reasoning_necessary.md)**

:   本文提出因果视觉循环推理框架 CVRR，在预训练 VLM 的中间因果视觉读取边界处以原生多模态问题隐状态初始化循环计算、反复重读固定视觉证据，并在解码前彻底移除视觉 token 与多模态 KV 缓存，在强制潜状态成为唯一视觉路径的前提下于 V*（81.2%）、MMVP Pair（52.7%）与 BLINK（55.2%）上完整保留了预训练视觉推理能力，而现有潜空间推理方法在同等无旁路约束下全部大幅崩塌。

**[ReferFlow: Beyond Final-Target Localization for Complex Referring Expressions](referflow_beyond_final-target_localization_for_complex_referring_expressions.md)**

:   本文提出轨迹级指代表达理解任务与基准 ReferFlow-Bench，并设计将连续区域隐状态推理（SRLR）与四轮几何约束并行坐标解码（TAPD）解耦的 ReferFlow 框架，结合 Grounding-Aware GRPO 后训练，以 2B 参数量在 ReferFlow-Bench 与多个通用 REC 基准上刷新 SOTA。

**[VisualTrust: Video Reasoning under On-Screen Claim Framing](visualtrust_video_reasoning_under_on-screen_claim_framing.md)**

:   本文系统揭示了视频多模态大语言模型（MLLM）在面对叠加于画面中的误导性声明时会放弃视觉证据转而顺从文字的「声明顺从（claim deference）」现象，构建了包含 5,063 个三条件反事实样本的 VisualTrust 基准，并提出免训练的证据仲裁与阅读解耦智能体 DEAR，在三个闭源模型上将误导声明条件下的准确率从 47.2–64.0% 提升至 81.8–85.2%，同时将陷阱答案选择率从 34.4–50.8% 降至 11.6–15.0%。
