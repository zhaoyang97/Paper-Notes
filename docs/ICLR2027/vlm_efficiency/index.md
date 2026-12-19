---
title: >-
  ICLR2027 VLMEfficiency论文汇总 · 5篇论文解读
description: >-
  5篇ICLR2027的 VLM Efficiency 方向论文解读，涵盖多模态、模型压缩、压缩/编码等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "VLM Efficiency"
  - "论文解读"
  - "论文笔记"
  - "多模态"
  - "模型压缩"
  - "压缩/编码"
item_list:
  - u: "bifocal_training-free_mixed_granularity_visual_token_pruning_for_multimodal_llms/"
    t: "Bifocal: Training-Free Mixed Granularity Visual Token Pruning for Multimodal LLMs"
  - u: "just_mlps_efficient_visual_state_reconstruction_for_multimodal_language_models/"
    t: "Just MLPs: Efficient Visual State Reconstruction for Multimodal Language Models"
  - u: "learning_to_reason_with_compressed_context_ground-truth-free_adaptation_of_omnil/"
    t: "Learning to Reason with Compressed Context: Ground-Truth-Free Adaptation of OmniLLMs via Self-Distillation"
  - u: "visionweave_weaving_elastic_visual_representations_as_a_native_capability_of_mll/"
    t: "VisionWeave: Weaving Elastic Visual Representations as a Native Capability of MLLMs"
  - u: "wire_weight_space_implicit_representation_encoding_of_frozen_video_llms/"
    t: "WIRE: Weight Space Implicit Representation Encoding of Frozen Video LLMs"
item_total: 5
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# ⚡ VLM Efficiency

**🔬 ICLR2027** · **5** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (8)](../../AAAI2027/vlm_efficiency/index.md) · [🧠 NeurIPS2026 (11)](../../NeurIPS2026/vlm_efficiency/index.md) · [💬 EMNLP2026 (4)](../../EMNLP2026/vlm_efficiency/index.md) · [🎞️ ECCV2026 (62)](../../ECCV2026/vlm_efficiency/index.md) · [📷 CVPR2026 (63)](../../CVPR2026/vlm_efficiency/index.md) · [🔬 ICLR2026 (18)](../../ICLR2026/vlm_efficiency/index.md)

🔥 **高频主题：** 多模态 ×2

**[Bifocal: Training-Free Mixed Granularity Visual Token Pruning for Multimodal LLMs](bifocal_training-free_mixed_granularity_visual_token_pruning_for_multimodal_llms.md)**

:   针对现有训练无关视觉 token 剪枝在通用 VQA 上看似无损、但在 OCR 与视觉定位等细粒度任务上严重崩塌的问题，本文提出训练无关的两阶段混合粒度剪枝方法 Bifocal：在进入 LLM 前分别分配预算保留查询聚焦证据、图像固有证据与残差池化粗粒度上下文，在 LLM 内部再结合局部密度加权注意力进一步剪枝，在仅保留约 1/4 视觉 token 时于三个主流 MLLM 家族的五大能力组全部维持 90% 以上性能。

**[Just MLPs: Efficient Visual State Reconstruction for Multimodal Language Models](just_mlps_efficient_visual_state_reconstruction_for_multimodal_language_models.md)**

:   本文提出 $\delta$-Vision，用轻量级低秩残差 MLP 适配器直接预测每层视觉记忆并作为只读 KV 上下文供文本检索，在不丢弃任何视觉 token 的前提下将视频推理 FLOPs 降至原模型的 17.90%，在同等计算预算下大幅超越主流视觉 token 剪枝方法。

**[Learning to Reason with Compressed Context: Ground-Truth-Free Adaptation of OmniLLMs via Self-Distillation](learning_to_reason_with_compressed_context_ground-truth-free_adaptation_of_omnil.md)**

:   本文提出无真值在线自蒸馏框架 CAFD，将同一全模态大模型（OmniLLM）的完整 Token 视图作为特权全上下文自教师，沿压缩上下文学生的自采样轨迹做逐词元截断 JSD 蒸馏，在不改动压缩器与推理架构且无需参考答案或推理链的条件下，在 Qwen2.5-Omni-7B 的 125 组评测条件中提升 120 组，平均准确率提高 1.44 个百分点并挽回 26.9% 的压缩掉点。

**[VisionWeave: Weaving Elastic Visual Representations as a Native Capability of MLLMs](visionweave_weaving_elastic_visual_representations_as_a_native_capability_of_mll.md)**

:   VisionWeave 通过门控空间池化器、多深度粒度路由器与三阶段自蒸馏，赋予原生分辨率多模态大语言模型按视觉内容自适应编织细粒度与粗粒度表征的能力，在 Qwen3.8-27B 上平均节省 43.0% 视觉词元、保留 98.9% 原生性能，并在 SGLang 上实现 2.30 倍端到端吞吐加速。

**[WIRE: Weight Space Implicit Representation Encoding of Frozen Video LLMs](wire_weight_space_implicit_representation_encoding_of_frozen_video_llms.md)**

:   WIRE 在冻结的视频大语言模型前物理收缩视觉 token 序列，并利用超网络将丢弃的高分辨率视觉证据编码为临时低秩权重更新（LoRA）在 prefill 后合并回主干，以 $3.5\times$ 视觉压缩实现最高 $4.14\times$ prefill 加速，并在 9 个 256 帧视频问答评测设置上取得高效视频模型最高均分。
