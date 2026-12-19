---
title: >-
  ICML2026 3D表示与场景理解论文汇总 · 4篇论文解读
description: >-
  4篇ICML2026的 3D 表示与场景理解方向论文解读，涵盖语义分割、多模态、自监督学习等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICML2026"
  - "3D 表示与场景理解"
  - "论文解读"
  - "论文笔记"
  - "语义分割"
  - "多模态"
  - "自监督学习"
item_list:
  - u: "eps3d_end-to-end_feed-forward_3d_panoptic_segmentation/"
    t: "EPS3D: End-to-End Feed-Forward 3D Panoptic Segmentation"
  - u: "distilling_neuro-symbolic_programs_into_3d_multi-modal_llms/"
    t: "APEIRIA: Distilling Neuro-Symbolic Programs into 3D Multi-modal LLMs"
  - u: "svl_spike-based_vision-language_pretraining_for_efficient_3d_open-world_understa/"
    t: "SVL: Spike-based Vision-Language Pretraining for Efficient 3D Open-World Understanding"
  - u: "foundobj_self-supervised_foundation_models_as_rewards_for_label-free_3d_object_s/"
    t: "FoundObj: Self-supervised Foundation Models as Rewards for Label-free 3D Object Segmentation"
item_total: 4
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🗺️ 3D 表示与场景理解

**🧪 ICML2026** · **4** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (3)](../../ICLR2027/3d_understanding/index.md) · [🤖 AAAI2027 (5)](../../AAAI2027/3d_understanding/index.md) · [🧠 NeurIPS2026 (2)](../../NeurIPS2026/3d_understanding/index.md) · [🎞️ ECCV2026 (6)](../../ECCV2026/3d_understanding/index.md) · [📷 CVPR2026 (101)](../../CVPR2026/3d_understanding/index.md) · [🔬 ICLR2026 (21)](../../ICLR2026/3d_understanding/index.md)

🔥 **高频主题：** 语义分割 ×2

**[EPS3D: End-to-End Feed-Forward 3D Panoptic Segmentation](eps3d_end-to-end_feed-forward_3d_panoptic_segmentation.md)**

:   EPS3D 是首个端到端前馈的开放词表 3D 全景分割框架：从无位姿多视图图像一次前向直接预测带语义/实例属性的统一 3D 全景高斯，靠 2D 基础模型蒸馏监督摆脱 3D 标注，并用语义-实例互增强模块让两路预测相互校正，在 Replica 上语义 mIoU 比 SOTA 高约 13%、每个场景仅需 1 秒。

**[APEIRIA: Distilling Neuro-Symbolic Programs into 3D Multi-modal LLMs](distilling_neuro-symbolic_programs_into_3d_multi-modal_llms.md)**

:   本文提出 APEIRIA，把神经符号 3D 概念学习器的程序执行轨迹蒸馏成 3D MLLM 的自然语言 chain-of-thought，再通过 GRPO 强化学习把这种推理模式推广到开放词汇与深层嵌套指令，在 ScanRefer、Multi3DRefer、SQA3D、Scan2Cap 上同时超越传统 NS3D 方法和当前最强的 3D MLLM，并保留了符号系统的可解释性与模块可替换性。

**[SVL: Spike-based Vision-Language Pretraining for Efficient 3D Open-World Understanding](svl_spike-based_vision-language_pretraining_for_efficient_3d_open-world_understa.md)**

:   SVL 用「3D-图像-文本」三模态对比预训练给脉冲神经网络（SNN）注入开放世界理解能力，并通过把文本编码器"重参数化"为一组分类权重，让推理阶段完全脱离文本塔、保持纯脉冲驱动，在 ModelNet40 零样本分类上达到 85.4% 同时能耗仅为同档 ANN 方法的 0.5%–11%。

**[FoundObj: Self-supervised Foundation Models as Rewards for Label-free 3D Object Segmentation](foundobj_self-supervised_foundation_models_as_rewards_for_label-free_3d_object_s.md)**

:   本文提出 FoundObj，把 2D/3D 自监督基础模型（DINOv2 + TRELLIS）当作奖励器，用一个"超点合并 + PPO"的 RL 代理在无任何场景级人工标注下完成复杂室内场景的多类 3D 物体分割，在 ScanNet/S3DIS/ScanNet200 上将无监督 SOTA 的 AP 从 19.6 提到 24.2。
