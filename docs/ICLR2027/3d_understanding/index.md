---
title: >-
  ICLR2027 3D表示与场景理解论文汇总 · 3篇论文解读
description: >-
  3篇ICLR2027的 3D 表示与场景理解方向论文解读，涵盖动态场景、3D 高斯渲染等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "3D 表示与场景理解"
  - "论文解读"
  - "论文笔记"
  - "动态场景"
  - "3D 高斯渲染"
item_list:
  - u: "argos_adapt_rich_geometric_priors_for_generalizable_online_scene-change-detectio/"
    t: "Argos: Adapt Rich Geometric Priors for Generalizable Online Scene-Change-Detection"
  - u: "s4vy_segment_anything_in_feed-forward_4d_visual_geometry/"
    t: "S4VY: Segment Anything in Feed-Forward 4D Visual Geometry"
  - u: "sparse_code_uplifting_for_efficient_3d_language_gaussian_splatting/"
    t: "Sparse Code Uplifting for Efficient 3D Language Gaussian Splatting"
item_total: 3
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🗺️ 3D 表示与场景理解

**🔬 ICLR2027** · **3** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (5)](../../AAAI2027/3d_understanding/index.md) · [🧠 NeurIPS2026 (28)](../../NeurIPS2026/3d_understanding/index.md) · [🎞️ ECCV2026 (57)](../../ECCV2026/3d_understanding/index.md) · [📷 CVPR2026 (100)](../../CVPR2026/3d_understanding/index.md) · [🔬 ICLR2026 (21)](../../ICLR2026/3d_understanding/index.md) · [🧪 ICML2026 (4)](../../ICML2026/3d_understanding/index.md)

**[Argos: Adapt Rich Geometric Priors for Generalizable Online Scene-Change-Detection](argos_adapt_rich_geometric_priors_for_generalizable_online_scene-change-detectio.md)**

:   本文提出 Argos，通过冻结几何基础模型 VGGT-$\Omega$ 并接入共视感知时空比较器，仅从两次无位姿 RGB 图像序列即可前馈联合预测变化掩码与三维场景几何，进一步集成出实时在线 4D 建图系统 Argos-SLAM，在多基准上实现最高 42.01% 的变化 IoU 提升与 27.91% 的 F1 提升。

**[S4VY: Segment Anything in Feed-Forward 4D Visual Geometry](s4vy_segment_anything_in_feed-forward_4d_visual_geometry.md)**

:   S4VY 基于前馈 4D 视觉几何主干（VGGT-$\Omega$）构建了统一的 4D Segment Anything 框架，将无提示全量 4D 实例分割、点/框条件选择与面向大观测空间的智能体自然语言定位融于同一几何表征，在静态 3D 与动态 4D 分割和定位基准上全面刷新 SOTA。

**[Sparse Code Uplifting for Efficient 3D Language Gaussian Splatting](sparse_code_uplifting_for_efficient_3d_language_gaussian_splatting.md)**

:   本文提出 SCOUP，将 3D 语言高斯泼溅中的码本与稀疏系数学习前移到 2D SAM 区域空间，再借助预训练 3DGS 的渲染权重将稀疏码无训练地提升到 3D 高斯并做 Top-K 滤波去噪，在 LERF-OVS 上以超过 400 倍的语义重建加速、1/3 的训练显存实现与 LangSplatV2 同等的渲染速度与存储开销，并将 mIoU 提升 4.5 个百分点。
