---
title: >-
  ICLR2027 语义分割论文汇总 · 1篇论文解读
description: >-
  1篇ICLR2027的语义分割方向论文解读，涵盖扩散模型等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "语义分割"
  - "论文解读"
  - "论文笔记"
  - "扩散模型"
item_list:
  - u: "diffuse2seg_diffusion_models_can_segment_anything_without_supervision/"
    t: "Diffuse2Seg: Diffusion Models Can Segment Anything Without Supervision"
item_total: 1
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# ✂️ 语义分割

**🔬 ICLR2027** · **1** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (4)](../../AAAI2027/segmentation/index.md) · [🧠 NeurIPS2026 (31)](../../NeurIPS2026/segmentation/index.md) · [🎞️ ECCV2026 (99)](../../ECCV2026/segmentation/index.md) · [📷 CVPR2026 (125)](../../CVPR2026/segmentation/index.md) · [🔬 ICLR2026 (31)](../../ICLR2026/segmentation/index.md) · [🧪 ICML2026 (14)](../../ICML2026/segmentation/index.md)

**[Diffuse2Seg: Diffusion Models Can Segment Anything Without Supervision](diffuse2seg_diffusion_models_can_segment_anything_without_supervision.md)**

:   Diffuse2Seg 首次利用冻结的文生图扩散模型自注意力矩阵，通过保边非线性 $p$-Laplacian 点提示传播与层级凝聚聚类，在无需任何人工标注与微调的情况下自动生成稠密多粒度实例伪标签，并结合两轮自训练将其蒸馏至轻量 Mask2Former，在五个跨域伪标签基准上领先 UnSAM 4.3-7.1 p.p.，且在零样本与半监督开放世界实体分割中均刷新无监督 SOTA。
