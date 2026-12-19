---
title: >-
  ECCV2026 遥感论文汇总 · 2篇论文解读
description: >-
  2篇ECCV2026的遥感方向论文解读，涵盖目标检测等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ECCV2026"
  - "遥感"
  - "论文解读"
  - "论文笔记"
  - "目标检测"
item_list:
  - u: "m4-sar_a_multi-resolution_multi-polarization_multi-scene_multi-source_dataset_an/"
    t: "M4-SAR: A Multi-Resolution, Multi-Polarization, Multi-Scene, Multi-Source Dataset and Benchmark for optical-SAR Object Detection"
  - u: "tessellating_the_earth/"
    t: "Tessellating The Earth"
item_total: 2
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🛰️ 遥感

**🎞️ ECCV2026** · **2** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (3)](../../ICLR2027/remote_sensing/index.md) · [🤖 AAAI2027 (6)](../../AAAI2027/remote_sensing/index.md) · [🧠 NeurIPS2026 (2)](../../NeurIPS2026/remote_sensing/index.md) · [📷 CVPR2026 (65)](../../CVPR2026/remote_sensing/index.md) · [🔬 ICLR2026 (13)](../../ICLR2026/remote_sensing/index.md) · [🧪 ICML2026 (3)](../../ICML2026/remote_sensing/index.md)

**[M4-SAR: A Multi-Resolution, Multi-Polarization, Multi-Scene, Multi-Source Dataset and Benchmark for optical-SAR Object Detection](m4-sar_a_multi-resolution_multi-polarization_multi-scene_multi-source_dataset_an.md)**

:   本文提出 M4-SAR——首个大规模光学-SAR 配对旋转目标检测数据集（112,174 对图像、981,862 实例、6 类），配套统一评测工具 MSRODet 和端到端融合检测框架 E2E-OSDet（FAM + CMIM + AFM），融合后 mAP 比最优单源提升 5.1%，复杂环境下增益尤为显著。

**[Tessellating The Earth](tessellating_the_earth.md)**

:   TTE 用可学习的球面Voronoi划分替代固定基函数（球谐函数/傅里叶特征）来编码地理坐标，让站点在训练中自动向高判别性区域迁移以集中表示容量，同时引入全局语义Token作为跨区域语义共享通道，在多项地理空间分类与回归任务上达到新SOTA。
