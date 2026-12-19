---
title: >-
  ICML2025 3D表示与场景理解论文汇总 · 5篇论文解读
description: >-
  5篇ICML2025的 3D 表示与场景理解方向论文解读，涵盖 3D 高斯渲染、语义分割、点云等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICML2025"
  - "3D 表示与场景理解"
  - "论文解读"
  - "论文笔记"
  - "3D 高斯渲染"
  - "语义分割"
  - "点云"
item_list:
  - u: "refersplat_referring_segmentation_in_3d_gaussian_splatting/"
    t: "ReferSplat: Referring Segmentation in 3D Gaussian Splatting"
  - u: "gaprompt_geometry-aware_point_cloud_prompt_for_3d_vision_model/"
    t: "GAPrompt: Geometry-Aware Point Cloud Prompt for 3D Vision Model"
  - u: "tackling_view-dependent_semantics_in_3d_language_gaussian_splatting/"
    t: "LaGa: Tackling View-Dependent Semantics in 3D Language Gaussian Splatting"
  - u: "probabilistic_interactive_3d_segmentation_with_hierarchical_neural_processes/"
    t: "Probabilistic Interactive 3D Segmentation with Hierarchical Neural Processes"
  - u: "thickness-aware_e3-equivariant_3d_mesh_neural_networks/"
    t: "Thickness-aware E(3)-Equivariant 3D Mesh Neural Networks"
item_total: 5
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🗺️ 3D 表示与场景理解

**🧪 ICML2025** · **5** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (3)](../../ICLR2027/3d_understanding/index.md) · [🤖 AAAI2027 (5)](../../AAAI2027/3d_understanding/index.md) · [🧠 NeurIPS2026 (2)](../../NeurIPS2026/3d_understanding/index.md) · [🎞️ ECCV2026 (6)](../../ECCV2026/3d_understanding/index.md) · [📷 CVPR2026 (101)](../../CVPR2026/3d_understanding/index.md) · [🔬 ICLR2026 (21)](../../ICLR2026/3d_understanding/index.md)

🔥 **高频主题：** 3D 高斯渲染 ×2 · 语义分割 ×2

**[ReferSplat: Referring Segmentation in 3D Gaussian Splatting](refersplat_referring_segmentation_in_3d_gaussian_splatting.md)**

:   ReferSplat 提出了 Referring 3D Gaussian Splatting Segmentation（R3DGS）新任务，通过构建 3D Gaussian Referring Fields、位置感知跨模态交互模块和 Gaussian-Text 对比学习，实现了基于自然语言描述在 3DGS 场景中分割目标物体（包括遮挡/不可见物体），在新构建的 Ref-LERF 数据集和开放词汇分割基准上取得 SOTA。

**[GAPrompt: Geometry-Aware Point Cloud Prompt for 3D Vision Model](gaprompt_geometry-aware_point_cloud_prompt_for_3d_vision_model.md)**

:   提出 GAPrompt，针对预训练 3D 视觉模型的几何感知 PEFT 方法，通过可学习点云提示 (Point Prompt)、点偏移提示器 (Point Shift Prompter) 和提示传播 (Prompt Propagation) 三个模块协同利用点云几何信息，仅训练 2.19% 参数即可匹配甚至超越全量微调。

**[LaGa: Tackling View-Dependent Semantics in 3D Language Gaussian Splatting](tackling_view-dependent_semantics_in_3d_language_gaussian_splatting.md)**

:   提出LaGa方法，通过3D场景分解建立跨视角语义连接、用自适应聚类+双因子重加权构建视角聚合语义表示，解决3D语言高斯中被忽视的视角依赖语义问题，在LERF-OVS上3D mIoU达64.0%（+18.7%）。

**[Probabilistic Interactive 3D Segmentation with Hierarchical Neural Processes](probabilistic_interactive_3d_segmentation_with_hierarchical_neural_processes.md)**

:   NPISeg3D提出了首个基于层次化神经过程（Hierarchical Neural Processes）的概率交互式3D分割框架，通过场景级和物体级双层潜变量结构以及概率原型调制器，在少量点击下实现了优于AGILE3D的分割精度，同时提供可靠的不确定性估计。

**[Thickness-aware E(3)-Equivariant 3D Mesh Neural Networks](thickness-aware_e3-equivariant_3d_mesh_neural_networks.md)**

:   提出 T-EMNN，通过引入厚度感知的消息传递机制和基于 PCA 的数据驱动坐标系，在保持表面网格计算效率的同时建模对立面之间的厚度交互，实现 E(3)-等变/不变的节点级 3D 形变预测。
