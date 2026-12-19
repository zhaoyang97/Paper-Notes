---
title: >-
  ICLR2027 地球科学论文汇总 · 3篇论文解读
description: >-
  3篇ICLR2027的地球科学方向论文解读，涵盖布局/合成、时序预测等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "地球科学"
  - "论文解读"
  - "论文笔记"
  - "布局/合成"
  - "时序预测"
item_list:
  - u: "rainatlas_a_multi-continental_dataset_for_precipitation_downscaling/"
    t: "RainAtlas: A Multi-Continental Dataset for Precipitation Downscaling"
  - u: "spbench_a_multi-task_evaluation_benchmark_for_exploration_seismic_processing/"
    t: "SPBench: A Multi-Task Evaluation Benchmark for Exploration Seismic Processing"
  - u: "symmetric_composition_of_anisotropic_operators_for_global_subseasonal-to-seasona/"
    t: "Symmetric Composition of Anisotropic Operators for Global Subseasonal-to-Seasonal Climate Forecasting"
item_total: 3
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🌍 地球科学

**🔬 ICLR2027** · **3** 篇论文解读

📌 **同领域跨会议浏览：** [🧠 NeurIPS2026 (3)](../../NeurIPS2026/earth_science/index.md) · [🎞️ ECCV2026 (4)](../../ECCV2026/earth_science/index.md) · [📷 CVPR2026 (2)](../../CVPR2026/earth_science/index.md) · [🔬 ICLR2026 (7)](../../ICLR2026/earth_science/index.md) · [🧪 ICML2026 (2)](../../ICML2026/earth_science/index.md) · [🤖 AAAI2026 (2)](../../AAAI2026/earth_science/index.md)

**[RainAtlas: A Multi-Continental Dataset for Precipitation Downscaling](rainatlas_a_multi-continental_dataset_for_precipitation_downscaling.md)**

:   RainAtlas 发布了首个统一到 2 km 等面积网格、覆盖北美、欧洲与东亚三大洲且超 120 万样本的 ML 就绪小时级降水降尺度数据集与基准，并系统评测了主流确定性与生成式降尺度模型在域内和跨区域地理泛化下的表现。

**[SPBench: A Multi-Task Evaluation Benchmark for Exploration Seismic Processing](spbench_a_multi-task_evaluation_benchmark_for_exploration_seismic_processing.md)**

:   本文提出面向勘探地震处理的多任务评测基准 SPBench，在 6 类代表性任务、10 个数据集和 43 个标准化设定下复现了 24 种监督学习方法并引入信号分量分解诊断 SCoRE 与无参考脊线曲率指标 $\mathrm{RC}_{\mathrm{norm}}$，系统揭示了合成与实测排序差异及退化敏感性规律。

**[Symmetric Composition of Anisotropic Operators for Global Subseasonal-to-Seasonal Climate Forecasting](symmetric_composition_of_anisotropic_operators_for_global_subseasonal-to-seasona.md)**

:   针对现有次季节到季节（S2S）气候预报模型未能显式区分并组织纬向与经向各向异性交互的问题，本文提出无注意力机制的 AnisoCast 架构，将纬圈整体嵌入与受 Strang 算子分裂启发的权重共享对称算子组合（$\mathcal{Z} \circ \mathcal{M} \circ \mathcal{Z}$）相结合，在 ERA5 全球 S2S 基准上全面刷新预测精度并实现 2 倍至 5 倍以上的推理加速。
