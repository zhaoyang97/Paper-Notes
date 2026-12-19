---
title: >-
  ICLR2027 遥感论文汇总 · 3篇论文解读
description: >-
  3篇ICLR2027的遥感方向论文解读，收录 ELDOR、Towards Active Cross-View Obje、UHR-Micro等。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想。
tags:
  - "ICLR2027"
  - "遥感"
  - "论文解读"
  - "论文笔记"
item_list:
  - u: "eldor_a_dataset_and_benchmark_for_illegal_gold_mining_in_the_amazon_rainforest/"
    t: "ELDOR: A Dataset and Benchmark for Illegal Gold Mining in the Amazon Rainforest"
  - u: "towards_active_cross-view_object_geo-localization/"
    t: "Towards Active Cross-View Object Geo-Localization"
  - u: "uhr-micro_diagnosing_and_mitigating_the_resolution_illusion_in_earth_observation/"
    t: "UHR-Micro: Diagnosing and Mitigating the Resolution Illusion in Earth Observation VLMs"
item_total: 3
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🛰️ 遥感

**🔬 ICLR2027** · **3** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (6)](../../AAAI2027/remote_sensing/index.md) · [🧠 NeurIPS2026 (11)](../../NeurIPS2026/remote_sensing/index.md) · [🎞️ ECCV2026 (41)](../../ECCV2026/remote_sensing/index.md) · [📷 CVPR2026 (63)](../../CVPR2026/remote_sensing/index.md) · [🔬 ICLR2026 (11)](../../ICLR2026/remote_sensing/index.md) · [🧪 ICML2026 (3)](../../ICML2026/remote_sensing/index.md)

**[ELDOR: A Dataset and Benchmark for Illegal Gold Mining in the Amazon Rainforest](eldor_a_dataset_and_benchmark_for_illegal_gold_mining_in_the_amazon_rainforest.md)**

:   本文构建了首个面向亚马孙雨林非法金矿扰动监测的大规模厘米级无人机遥感基准数据集 ELDOR（覆盖超 2,500 公顷、14 个细粒度语义类别、逾 81 亿标注像素），围绕统一标注源定义了四类互补的评测任务并开发了面向生态学家的交互式地理空间探索系统，系统揭示了现有分割模型、多标签分类器与零样本 VLM 在稀有小目标采矿设施和细粒度生态恢复类别上的显著瓶颈。

**[Towards Active Cross-View Object Geo-Localization](towards_active_cross-view_object_geo-localization.md)**

:   本文提出主动跨视角目标地理定位任务（ActiveGeo）及三阶段训练框架 ActiveMoPT，使无人机智能体能够复用初始提示、按需选择新的未观测视角并自适应决定停止时机，在 MoP-UAV 上仅用平均 1.45 个视角即达到 SOTA 并在零样本测试集 ActiveGeo-858 上大幅领先基线。

**[UHR-Micro: Diagnosing and Mitigating the Resolution Illusion in Earth Observation VLMs](uhr-micro_diagnosing_and_mitigating_the_resolution_illusion_in_earth_observation.md)**

:   本文提出面向超高分辨率对地观测的微小目标诊断基准 UHR-Micro（1,212 张 4K+ 遥感影像、11,072 条确定性指令，目标平均面积占比不足 0.01%），揭示主流 VLM 普遍存在「分辨率幻觉」，并提出免训练的微证据主动感知框架 MAP，在两个开源主干上平均提升 8.65 个百分点，使 8B 模型超越 235B 开源旗舰与闭源前沿模型。
