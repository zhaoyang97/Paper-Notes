---
title: >-
  ICML2025 3D重建与渲染论文汇总 · 2篇论文解读
description: >-
  2篇ICML2025的 3D 重建与渲染方向论文解读，涵盖新视角合成、三维重建等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICML2025"
  - "3D 重建与渲染"
  - "论文解读"
  - "论文笔记"
  - "新视角合成"
  - "三维重建"
item_list:
  - u: "high_dynamic_range_novel_view_synthesis_with_single_exposure/"
    t: "High Dynamic Range Novel View Synthesis with Single Exposure"
  - u: "physicsnerf_physics-guided_3d_reconstruction_from_sparse_views/"
    t: "PhysicsNeRF: Physics-Guided 3D Reconstruction from Sparse Views"
item_total: 2
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🧱 3D 重建与渲染

**🧪 ICML2025** · **2** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (11)](../../ICLR2027/3d_reconstruction/index.md) · [🤖 AAAI2027 (5)](../../AAAI2027/3d_reconstruction/index.md) · [🧠 NeurIPS2026 (10)](../../NeurIPS2026/3d_reconstruction/index.md) · [🎞️ ECCV2026 (23)](../../ECCV2026/3d_reconstruction/index.md) · [📷 CVPR2026 (221)](../../CVPR2026/3d_reconstruction/index.md) · [🔬 ICLR2026 (77)](../../ICLR2026/3d_reconstruction/index.md)

**[High Dynamic Range Novel View Synthesis with Single Exposure](high_dynamic_range_novel_view_synthesis_with_single_exposure.md)**

:   首次提出仅使用单曝光LDR图像进行HDR新视角合成（HDR-NVS）的问题设定，并设计了一个基于相机成像原理的元算法框架Mono-HDR-3D，通过LDR→HDR颜色转换器（L2H-CC）和HDR→LDR闭环转换器（H2L-CC）实现无HDR监督下的HDR场景建模。

**[PhysicsNeRF: Physics-Guided 3D Reconstruction from Sparse Views](physicsnerf_physics-guided_3d_reconstruction_from_sparse_views.md)**

:   PhysicsNeRF 提出了一个基于物理先验的稀疏视角 NeRF 框架，通过深度排序、跨视角一致性、稀疏性正则和渐进训练四种互补约束，在仅 8 个视角下实现 21.4 dB 的 PSNR，并对稀疏视角下过拟合的本质进行了深入的理论分析。
