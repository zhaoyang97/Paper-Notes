---
title: >-
  AAAI2027 目标检测论文汇总 · 4篇论文解读
description: >-
  4篇AAAI2027的目标检测方向论文解读，涵盖目标检测、对齐/RLHF等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "目标检测"
  - "论文解读"
  - "论文笔记"
  - "对齐/RLHF"
item_list:
  - u: "beyond_class_balance_concept-aware_coreset_selection_for_object_detection/"
    t: "Beyond Class Balance: Concept-Aware Coreset Selection for Object Detection"
  - u: "bridging_severe_cross-modal_misalignment_end-to-end_visible-infrared_object_dete/"
    t: "Bridging Severe Cross-Modal Misalignment: End-to-End Visible-Infrared Object Detection via Explicit Feature-Domain Affine Registration"
  - u: "focus_and_supplement_dual-enhanced_vision_transformer_for_multi-class_anomaly_cl/"
    t: "Focus and Supplement: Dual-Enhanced Vision Transformer for Multi-Class Anomaly Classification"
  - u: "when_does_model_space_strip_nuisance_information_a_feasibility_theory_and_closed/"
    t: "When Does Model Space Strip Nuisance Information? A Feasibility Theory and Closed-Form Mechanisms for Fault Diagnosis"
item_total: 4
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🎯 目标检测

**🤖 AAAI2027** · **4** 篇论文解读

📌 **同领域跨会议浏览：** [🧠 NeurIPS2026 (3)](../../NeurIPS2026/object_detection/index.md) · [🎞️ ECCV2026 (17)](../../ECCV2026/object_detection/index.md) · [📷 CVPR2026 (105)](../../CVPR2026/object_detection/index.md) · [🔬 ICLR2026 (34)](../../ICLR2026/object_detection/index.md) · [🧪 ICML2026 (6)](../../ICML2026/object_detection/index.md) · [🤖 AAAI2026 (29)](../../AAAI2026/object_detection/index.md)

🔥 **高频主题：** 目标检测 ×2

**[Beyond Class Balance: Concept-Aware Coreset Selection for Object Detection](beyond_class_balance_concept-aware_coreset_selection_for_object_detection.md)**

:   ConCore 先用类别内的实例特征划分视觉概念，再优先覆盖这些概念、把剩余图像预算分给较难且支持不足的概念，在 COCO 10% 图像预算下取得 47.8 mAP50。

**[Bridging Severe Cross-Modal Misalignment: End-to-End Visible-Infrared Object Detection via Explicit Feature-Domain Affine Registration](bridging_severe_cross-modal_misalignment_end-to-end_visible-infrared_object_dete.md)**

:   JFRDet 把红外特征显式配准到可见光坐标系，再按光照融合两路信号，在模拟大幅跨模态错位的 DVMA 车辆检测基准上取得 69.7% mAP50。

**[Focus and Supplement: Dual-Enhanced Vision Transformer for Multi-Class Anomaly Classification](focus_and_supplement_dual-enhanced_vision_transformer_for_multi-class_anomaly_cl.md)**

:   MACO 用连续异常图和辅助分类词元提取工业缺陷特征，并在训练中从分类器原型估计未知的缺陷类数；在 MTD 上，已知类数时 ARI 为 0.391，未知类数时 NMI 为 0.386。

**[When Does Model Space Strip Nuisance Information? A Feasibility Theory and Closed-Form Mechanisms for Fault Diagnosis](when_does_model_space_strip_nuisance_information_a_feasibility_theory_and_closed.md)**

:   本文用健康设备的模型参数估计工况轨迹与设备间变异，刻画何时能在没有故障标签的情况下检测和分型，并表明高检测 AUROC 并不足以保证新设备上的告警阈值可靠。
