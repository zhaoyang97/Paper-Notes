---
title: >-
  AAAI2027 VLMEfficiency论文汇总 · 8篇论文解读
description: >-
  8篇AAAI2027的 VLM Efficiency 方向论文解读，涵盖模型压缩、压缩/编码、多模态等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "VLM Efficiency"
  - "论文解读"
  - "论文笔记"
  - "模型压缩"
  - "压缩/编码"
  - "多模态"
item_list:
  - u: "deferred_audio_pruning_with_local_audio-visual_dynamics_for_omni-modal_token_com/"
    t: "Deferred Audio Pruning with Local Audio-Visual Dynamics for Omni-Modal Token Compression"
  - u: "drivesink_visual_token_compression_with_attention-sink_compensation_for_driving_/"
    t: "DriveSink: Visual Token Compression with Attention-Sink Compensation for Driving MLLMs"
  - u: "eaar_reliability-controlled_verification_for_visual_autoregressive_speculative_d/"
    t: "EAAR: Reliability-Controlled Verification for Visual Autoregressive Speculative Decoding"
  - u: "how_far_should_a_vlm_rely_on_the_query_calibrating_the_reliability_of_query_rele/"
    t: "How Far Should a VLM Rely on the Query? Calibrating the Reliability of Query Relevance for Visual Token Pruning"
  - u: "pld-prune_training-free_visual_token_reduction_via_pseudo-label-guided_logit_dec/"
    t: "PLD-Prune: Training-Free Visual Token Reduction via Pseudo-Label-Guided Logit Decomposition"
  - u: "register_tokens_as_content-independent_references_for_visual_token_compression_i/"
    t: "Register Tokens as Content-Independent References for Visual Token Compression in Multimodal LLMs"
  - u: "smvp_multi-view_visual_token_pruning_for_accelerating_vision-language_spatial_un/"
    t: "SMVP: Multi-View Visual Token Pruning for Accelerating Vision-Language Spatial Understanding"
  - u: "streamvit-prune_causal_token_reduction_inside_vision_transformers_for_efficient_/"
    t: "StreamViT-Prune: Causal Token Reduction Inside Vision Transformers for Efficient Streaming Video-LLMs"
item_total: 8
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# ⚡ VLM Efficiency

**🤖 AAAI2027** · **8** 篇论文解读

📌 **同领域跨会议浏览：** [🎞️ ECCV2026 (8)](../../ECCV2026/vlm_efficiency/index.md) · [📷 CVPR2026 (63)](../../CVPR2026/vlm_efficiency/index.md) · [🔬 ICLR2026 (18)](../../ICLR2026/vlm_efficiency/index.md) · [💬 ACL2026 (6)](../../ACL2026/vlm_efficiency/index.md) · [🧪 ICML2026 (4)](../../ICML2026/vlm_efficiency/index.md) · [🤖 AAAI2026 (5)](../../AAAI2026/vlm_efficiency/index.md)

🔥 **高频主题：** 模型压缩 ×5 · 压缩/编码 ×4 · 多模态 ×3

**[Deferred Audio Pruning with Local Audio-Visual Dynamics for Omni-Modal Token Compression](deferred_audio_pruning_with_local_audio-visual_dynamics_for_omni-modal_token_com.md)**

:   A-PACK 先保留音频并用局部音视频动态指导视觉压缩，再按问题相关性逐层剪枝；在 Qwen2.5-Omni-7B 的激进档，预填充 FLOPs 降低约 78%，四项主基准保留全词元平均相对准确率的 97.0%。

**[DriveSink: Visual Token Compression with Attention-Sink Compensation for Driving MLLMs](drivesink_visual_token_compression_with_attention-sink_compensation_for_driving_.md)**

:   DriveSink 在解码器中用多样性筛选缩短驾驶多模态大模型的视觉序列，并把低分视觉上下文写入序列起始（BOS）token；在 10% 名义保留率下，STSBench 保留了未压缩分数的 99.8%，NuInstruct 的预填充吞吐达到未压缩基线的 3.19 倍。

**[EAAR: Reliability-Controlled Verification for Visual Autoregressive Speculative Decoding](eaar_reliability-controlled_verification_for_visual_autoregressive_speculative_d.md)**

:   EAAR 不重新训练模型，而是用目标熵调度视觉词元替换的邻域及其概率质量门槛，并可选地放宽门槛；两种预设在 COCO 和 PartiPrompts 上达到 3.69×–4.80× 的步数压缩，但更快的配置并非画质更好。

**[How Far Should a VLM Rely on the Query? Calibrating the Reliability of Query Relevance for Visual Token Pruning](how_far_should_a_vlm_rely_on_the_query_calibrating_the_reliability_of_query_rele.md)**

:   ReCaP 离线测量查询相关性识别高影响视觉 token 的能力，用所得权重融合视觉显著性并去除冗余；Qwen3-VL-8B 保留 128 个视觉 token 时，十项基准的平均性能保留率为 92.0%。

**[PLD-Prune: Training-Free Visual Token Reduction via Pseudo-Label-Guided Logit Decomposition](pld-prune_training-free_visual_token_reduction_via_pseudo-label-guided_logit_dec.md)**

:   PLD-Prune 先在视觉编码器端筛出覆盖不同区域的候选 token，再用中间层预测的首个答案 token 给候选打分；在 LLaVA-1.5-7B 上，平均只保留 64 个视觉 token 时，两组基准仍分别达到未裁剪模型的 98.7% 和 98.1%。

**[Register Tokens as Content-Independent References for Visual Token Compression in Multimodal LLMs](register_tokens_as_content-independent_references_for_visual_token_compression_i.md)**

:   这篇论文用与图像内容无关的寄存器 token 和逐 token 门控重排视觉 token，在 Qwen2.5-VL-7B 上只保留 5% 的视觉 token 时达到 81.4% 的八项平均性能保留率，但控制实验表明，主要增益来自门控而非寄存器携带的信息。

**[SMVP: Multi-View Visual Token Pruning for Accelerating Vision-Language Spatial Understanding](smvp_multi-view_visual_token_pruning_for_accelerating_vision-language_spatial_un.md)**

:   SMVP 在语言模型之前联合裁剪多视角视觉 token，在保留约 10% token 时，InternVL3-8B 和 Qwen2.5-VL-7B 分别保留全量输入时 98.4% 和 95.1% 的平均相对得分。

**[StreamViT-Prune: Causal Token Reduction Inside Vision Transformers for Efficient Streaming Video-LLMs](streamvit-prune_causal_token_reduction_inside_vision_transformers_for_efficient_.md)**

:   StreamViT-Prune 无需训练，用当前帧注意力和近期历史在视觉编码器内部逐层剪枝，再按空间槽池化到语言模型的预算；在 LLaVA-OneVision-7B 的 10% 保留率下，ViT 编码延迟较未压缩 ReKV 低 18.4%，流式问答平均分居表中压缩方法首位。
