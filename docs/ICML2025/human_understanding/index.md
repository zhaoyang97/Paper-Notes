---
title: >-
  ICML2025 人体理解论文汇总 · 4篇论文解读
description: >-
  4篇ICML2025的人体理解方向论文解读，涵盖重识别、扩散模型、对齐/RLHF、人体姿态等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICML2025"
  - "人体理解"
  - "论文解读"
  - "论文笔记"
  - "重识别"
  - "扩散模型"
  - "对齐/RLHF"
  - "人体姿态"
item_list:
  - u: "scaling_large_motion_models_with_million-level_human_motions/"
    t: "Scaling Large Motion Models with Million-Level Human Motions"
  - u: "llava-reid_selective_multi-image_questioner_for_interactive_person_re-identifica/"
    t: "LLaVA-ReID: Selective Multi-Image Questioner for Interactive Person Re-Identification"
  - u: "how_to_move_your_dragon_text-to-motion_synthesis_for_large-vocabulary_objects/"
    t: "How to Move Your Dragon: Text-to-Motion Synthesis for Large-Vocabulary Objects"
  - u: "adhmr_aligning_diffusion-based_human_mesh_recovery_via_direct_preference_optimiz/"
    t: "ADHMR: Aligning Diffusion-based Human Mesh Recovery via Direct Preference Optimization"
item_total: 4
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🧑 人体理解

**🧪 ICML2025** · **4** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (2)](../../ICLR2027/human_understanding/index.md) · [🤖 AAAI2027 (3)](../../AAAI2027/human_understanding/index.md) · [🧠 NeurIPS2026 (7)](../../NeurIPS2026/human_understanding/index.md) · [🎞️ ECCV2026 (26)](../../ECCV2026/human_understanding/index.md) · [📷 CVPR2026 (218)](../../CVPR2026/human_understanding/index.md) · [🔬 ICLR2026 (55)](../../ICLR2026/human_understanding/index.md)

**[Scaling Large Motion Models with Million-Level Human Motions](scaling_large_motion_models_with_million-level_human_motions.md)**

:   本文提出 MotionLib（首个百万级运动数据集，120 万条序列）、MotionBook（无损特征 + 2D 无查找运动分词器）和 Being-M0（大型运动模型），首次在运动生成领域展示了数据和模型规模的 scaling law。

**[LLaVA-ReID: Selective Multi-Image Questioner for Interactive Person Re-Identification](llava-reid_selective_multi-image_questioner_for_interactive_person_re-identifica.md)**

:   本文定义了交互式行人重识别（Inter-ReID）新任务，构建了 Interactive-PEDES 多轮对话数据集，并提出 LLaVA-ReID——一个基于选择性多图像上下文和前瞻性监督的大多模态问题生成模型，通过迭代对话逐步细化目标人物描述。

**[How to Move Your Dragon: Text-to-Motion Synthesis for Large-Vocabulary Objects](how_to_move_your_dragon_text-to-motion_synthesis_for_large-vocabulary_objects.md)**

:   本文首次提出一个统一框架，通过为 Truebones Zoo 数据集（70+ 物种）标注文本描述、引入 rig augmentation 技术以及在 Motion Diffusion Model 中融入 TreePE 和 RestPE 编码，实现了面向大词汇量异构骨骼对象的文本驱动动作生成，可为动物、恐龙乃至虚构生物合成高质量 3D 动作。

**[ADHMR: Aligning Diffusion-based Human Mesh Recovery via Direct Preference Optimization](adhmr_aligning_diffusion-based_human_mesh_recovery_via_direct_preference_optimiz.md)**

:   将DPO思想引入扩散式人体网格恢复(HMR)：训练HMR-Scorer评估预测质量，构建偏好数据集(winner/loser对)，用DPO微调基座扩散模型，无需3D标注即可提升in-the-wild图像上的HMR性能。
