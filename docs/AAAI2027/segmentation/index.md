---
title: >-
  AAAI2027 语义分割论文汇总 · 4篇论文解读
description: >-
  4篇AAAI2027的语义分割方向论文解读，涵盖语义分割、对齐/RLHF、对抗鲁棒、少样本学习等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "语义分割"
  - "论文解读"
  - "论文笔记"
  - "对齐/RLHF"
  - "对抗鲁棒"
  - "少样本学习"
item_list:
  - u: "stealthy_in_semantics_antagonistic_in_space_attacking_visible-infrared_object_de/"
    t: "Stealthy in Semantics, Antagonistic in Space: Attacking Visible-Infrared Object Detectors via Object-Level Misalignment"
  - u: "structure-centric_event_representation_for_event-mask-annotation-free_instance_s/"
    t: "Structure-Centric Event Representation for Event-Mask-Annotation-Free Instance Segmentation"
  - u: "transferable_base_learning_with_class-generic_representations_for_incremental_fe/"
    t: "Transferable Base Learning with Class-generic Representations for Incremental Few-Shot Semantic Segmentation"
  - u: "where_and_how_far_geometry-aware_completion_for_amodal_segmentation/"
    t: "Where and How Far: Geometry-Aware Completion for Amodal Segmentation"
item_total: 4
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# ✂️ 语义分割

**🤖 AAAI2027** · **4** 篇论文解读

📌 **同领域跨会议浏览：** [🎞️ ECCV2026 (14)](../../ECCV2026/segmentation/index.md) · [📷 CVPR2026 (122)](../../CVPR2026/segmentation/index.md) · [🔬 ICLR2026 (31)](../../ICLR2026/segmentation/index.md) · [🧪 ICML2026 (14)](../../ICML2026/segmentation/index.md) · [🤖 AAAI2026 (29)](../../AAAI2026/segmentation/index.md) · [🧠 NeurIPS2025 (45)](../../NeurIPS2025/segmentation/index.md)

🔥 **高频主题：** 语义分割 ×3

**[Stealthy in Semantics, Antagonistic in Space: Attacking Visible-Infrared Object Detectors via Object-Level Misalignment](stealthy_in_semantics_antagonistic_in_space_attacking_visible-infrared_object_de.md)**

:   CamoShift 将语义伪装补丁生成（SCM）、目标级红外空间解耦偏移（OSDM）与跨分支调和对抗损失（HarAdv）结合，主动破坏可见光-红外检测器的目标级空间对齐先验，在 DroneVehicle、M3FD、LLVIP 和 VEDAI 四个基准与三种检测器上全面刷新 Strict-ASR（COMO 上达 57.32%–65.84%），同时在 DroneVehicle 上将视觉隐蔽性 SSIM 提升至 0.9745。

**[Structure-Centric Event Representation for Event-Mask-Annotation-Free Instance Segmentation](structure-centric_event_representation_for_event-mask-annotation-free_instance_s.md)**

:   本文用配对 RGB 的高频结构和经稀疏对齐的教师特征训练事件版 SAM，无需人工事件掩码参与训练，在 RGBE 清晰测试集上将整体 mIoU 从最强对照的 0.41 提高到 0.45。

**[Transferable Base Learning with Class-generic Representations for Incremental Few-Shot Semantic Segmentation](transferable_base_learning_with_class-generic_representations_for_incremental_fe.md)**

:   TBL 用共享视觉基元适配冻结的 CLIP，把分割解码改写为多源相似度细化，增量阶段只追加类别表示；在 PASCAL VOC 和 MS COCO 的 1、2、5-shot 设置中，报告的调和平均均优于 MSVP。

**[Where and How Far: Geometry-Aware Completion for Amodal Segmentation](where_and_how_far_geometry-aware_completion_for_amodal_segmentation.md)**

:   GEODE 用联合生成的二维形状与外观估计物体会延伸多远，再用正边界判断该从何处延伸；不使用 COCO-A 标注的 GEODE-Comp 在 KINS 上比同组 pix2gestalt 的不可见区域 mIoU 高 14.75 个百分点。
