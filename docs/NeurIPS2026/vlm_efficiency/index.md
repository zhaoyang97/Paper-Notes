---
title: >-
  NeurIPS2026 VLMEfficiency论文汇总 · 2篇论文解读
description: >-
  2篇NeurIPS2026的 VLM Efficiency 方向论文解读，涵盖压缩/编码、LLM等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2026"
  - "VLM Efficiency"
  - "论文解读"
  - "论文笔记"
  - "压缩/编码"
  - "LLM"
item_list:
  - u: "good_token_hunting_a_hitchhikers_guide_to_token_selection_for_visual_geometry_tr/"
    t: "Good Token Hunting: A Hitchhiker's Guide to Token Selection for Visual Geometry Transformers"
  - u: "omniselect_dynamic_modality_aware_token_compression_for_efficient_omni_modal/"
    t: "OmniSelect: Dynamic Modality-Aware Token Compression for Efficient Omni-modal Large Language Models"
item_total: 2
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# ⚡ VLM Efficiency

**🧠 NeurIPS2026** · **2** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (5)](../../ICLR2027/vlm_efficiency/index.md) · [🤖 AAAI2027 (8)](../../AAAI2027/vlm_efficiency/index.md) · [🎞️ ECCV2026 (8)](../../ECCV2026/vlm_efficiency/index.md) · [📷 CVPR2026 (63)](../../CVPR2026/vlm_efficiency/index.md) · [🔬 ICLR2026 (18)](../../ICLR2026/vlm_efficiency/index.md) · [💬 ACL2026 (6)](../../ACL2026/vlm_efficiency/index.md)

**[Good Token Hunting: A Hitchhiker's Guide to Token Selection for Visual Geometry Transformers](good_token_hunting_a_hitchhikers_guide_to_token_selection_for_visual_geometry_tr.md)**

:   针对多视角视觉几何 Transformer（VGGT、$\pi^3$ 等）跨帧全局注意力计算带来的二次方计算瓶颈，提出免训练的分层 Token 选择框架 GoToHunt，通过帧间多样性最远点采样与基于注意力熵的层自适应帧内稀疏化，在 500 帧场景下实现超过 85% 的推理加速且性能超越原始基线。

**[OmniSelect: Dynamic Modality-Aware Token Compression for Efficient Omni-modal Large Language Models](omniselect_dynamic_modality_aware_token_compression_for_efficient_omni_modal.md)**

:   针对全模态大模型长序列音视频Token爆炸与固定模态引导失效的问题，OmniSelect利用轻量AudioCLIP动态评估问题相关性并切换剪枝策略，配合时序分组细粒度剪枝，在免训练下实现1.19×至1.33×推理加速并保留94%~99%全量性能。
