---
title: >-
  NeurIPS2026 3D生成与编辑论文汇总 · 3篇论文解读
description: >-
  3篇NeurIPS2026的 3D 生成与编辑方向论文解读，涵盖 Text-to-3D、布局/合成等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2026"
  - "3D 生成与编辑"
  - "论文解读"
  - "论文笔记"
  - "Text-to-3D"
  - "布局/合成"
item_list:
  - u: "articraft_an_agentic_system_for_scalable_articulated_3d_asset_generation/"
    t: "Articraft: An Agentic System for Scalable Articulated 3D Asset Generation"
  - u: "elsa3d_elastic_semantic_anchoring_for_unified_3d_understanding_and_gen/"
    t: "ELSA3D: Elastic Semantic Anchoring for Unified 3D Understanding and Generation"
  - u: "moca_mixture-of-components_attention_for_scalable_compositional_3d_generation/"
    t: "MoCA: Mixture-of-Components Attention for Scalable Compositional 3D Generation"
item_total: 3
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🪄 3D 生成与编辑

**🧠 NeurIPS2026** · **3** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (4)](../../ICLR2027/3d_generation/index.md) · [🤖 AAAI2027 (2)](../../AAAI2027/3d_generation/index.md) · [🎞️ ECCV2026 (9)](../../ECCV2026/3d_generation/index.md) · [📷 CVPR2026 (93)](../../CVPR2026/3d_generation/index.md) · [🔬 ICLR2026 (23)](../../ICLR2026/3d_generation/index.md) · [🧪 ICML2026 (5)](../../ICML2026/3d_generation/index.md)

**[Articraft: An Agentic System for Scalable Articulated 3D Asset Generation](articraft_an_agentic_system_for_scalable_articulated_3d_asset_generation.md)**

:   提出端到端铰接3D生成智能体系统 Articraft，将资产生成重构为面向领域SDK的可执行代码编写与测试驱动修复闭环，无需昂贵的渲染视觉反馈即可轻量化生成结构严密且支持物理仿真的铰接资产，并构建了涵盖245个类别的首个万级铰接3D数据集 Articraft-10K。

**[ELSA3D: Elastic Semantic Anchoring for Unified 3D Understanding and Generation](elsa3d_elastic_semantic_anchoring_for_unified_3d_understanding_and_gen.md)**

:   ELSA3D 提出基于多尺度八叉树与轻量级自适应路由器的弹性语义锚定机制，通过动态锚点 Token 将文本语义线索精准对齐到特定几何分辨率并写回统一序列，在图像生成3D、文本生成3D与3D描述任务上均取得 SOTA 并降低约一半推理开销。

**[MoCA: Mixture-of-Components Attention for Scalable Compositional 3D Generation](moca_mixture-of-components_attention_for_scalable_compositional_3d_generation.md)**

:   针对组合式3D生成中全局注意力随部件数量暴涨导致的二次方计算瓶颈，本文提出MoCA，通过轻量级重要性路由选择Top-k关键组件保留全量tokens、并对远端不重要组件进行压缩降维，首次将端到端组合式生成扩展至单样本32个细粒度部件与复杂场景实例。
