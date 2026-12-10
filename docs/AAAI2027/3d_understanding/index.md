---
title: >-
  AAAI2027 3D表示与场景理解论文汇总 · 5篇论文解读
description: >-
  5篇AAAI2027的 3D 表示与场景理解方向论文解读，涵盖少样本学习、动态场景等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "3D 表示与场景理解"
  - "论文解读"
  - "论文笔记"
  - "少样本学习"
  - "动态场景"
item_list:
  - u: "crossseg3d_segment_3d_instances_online_across_embodiments_via_nonlinear_spatiote/"
    t: "CrossSeg3D: Segment 3D Instances Online across Embodiments via Nonlinear Spatiotemporal State Estimation"
  - u: "flexpt_learning_flexible_poin_transformers_with_flexbuckets/"
    t: "FlexPT: Learning Flexible Point Transformers with FlexBuckets"
  - u: "gec_graph-guided_evidence_chain_for_zero-shot_3d_understanding/"
    t: "GEC: Graph-Guided Evidence Chain for Zero-Shot 3D Understanding"
  - u: "in4graph_incremental_global-temporal_4d_scene_graph_generation_for_dynamic_human/"
    t: "In4Graph: Incremental Global-Temporal 4D Scene Graph Generation for Dynamic Human Environments"
  - u: "pars3r_feed-forward_part-aware_hierarchical_semantic_3d_scene_reconstruction/"
    t: "ParS3R: Feed-Forward Part-Aware Hierarchical Semantic 3D Scene Reconstruction"
item_total: 5
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🗺️ 3D 表示与场景理解

**🤖 AAAI2027** · **5** 篇论文解读

**[CrossSeg3D: Segment 3D Instances Online across Embodiments via Nonlinear Spatiotemporal State Estimation](crossseg3d_segment_3d_instances_online_across_embodiments_via_nonlinear_spatiote.md)**

:   CrossSeg3D 先校准带位姿 RGB-D 流产生的实例查询，再预测历史实例状态并关联，增量输出 3D 实例掩码，在 ClaraVid、SHIFT 和 ScanNet 上均取得对照方法中最高的掩码 AP。

**[FlexPT: Learning Flexible Point Transformers with FlexBuckets](flexpt_learning_flexible_poin_transformers_with_flexbuckets.md)**

:   FlexPT 用固定空间范围、可变点数的分桶组织点云注意力，在 ScanNet200 上把验证 mIoU 从 PTv3 的 35.2% 提高到 35.9%，同时以低秩位置编码降低参数量，但速度优势取决于输入的点数和占用分布。

**[GEC: Graph-Guided Evidence Chain for Zero-Shot 3D Understanding](gec_graph-guided_evidence_chain_for_zero-shot_3d_understanding.md)**

:   GEC 把多视图选帧改成逐关系检索与跨关系联合选证，在不做任务专项微调的条件下支持室内 3D 视觉定位和问答，取得 ScanRefer 整体 Acc@0.25 59.1% 和 ScanQA CIDEr 98.3。

**[In4Graph: Incremental Global-Temporal 4D Scene Graph Generation for Dynamic Human Environments](in4graph_incremental_global-temporal_4d_scene_graph_generation_for_dynamic_human.md)**

:   In4Graph 从流式三维观测中分别更新全局场景状态和预测逐帧人–物事件，通过双向交换特征，在 Virtual4DSG 上将全局扫描级 R@100 和时序扫描级 R@10 分别提高 4.9 和 17.3 个百分点（相对各自最强的完全可比基线）。

**[ParS3R: Feed-Forward Part-Aware Hierarchical Semantic 3D Scene Reconstruction](pars3r_feed-forward_part-aware_hierarchical_semantic_3d_scene_reconstruction.md)**

:   ParS3R 从无位姿多视图图像恢复带有物体到部件层次的场景点云，用冻结的几何分支、可学习的外观分支和共享三维层次监督，在 PartScene 的三个数据来源上提高了多粒度区域 3D mIoU。
