---
title: >-
  ECCV2026 3D表示与场景理解论文汇总 · 6篇论文解读
description: >-
  6篇ECCV2026的 3D 表示与场景理解方向论文解读，涵盖语义分割、少样本学习、LLM、对齐/RLHF、三维重建等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想。
tags:
  - "ECCV2026"
  - "3D 表示与场景理解"
  - "论文解读"
  - "论文笔记"
  - "语义分割"
  - "少样本学习"
  - "LLM"
  - "对齐/RLHF"
  - "三维重建"
item_list:
  - u: "deworldsg_depth-aware_3d_semantic_scene_graph_generation_via_world-model_priors/"
    t: "DeWorldSG: Depth-Aware 3D Semantic Scene Graph Generation via World-Model Priors"
  - u: "agentic_collaborative_cognition_for_zero-shot_3d_understanding/"
    t: "Agentic Collaborative Cognition for Zero-Shot 3D Understanding"
  - u: "brepllm_enabling_large_language_models_to_understand_boundary_representations/"
    t: "BrepLLM: Enabling Large Language Models to Understand Boundary Representations"
  - u: "g2p_gaussian-to-point_attribute_alignment_for_boundary-aware_3d_segmentation/"
    t: "G2P: Gaussian-to-Point Attribute Alignment for Boundary-Aware 3D Segmentation"
  - u: "op3dsg_open-vocabulary_part-aware_3d_scene_graph_generation_for_real-world_envir/"
    t: "OP3DSG: Open-Vocabulary Part-Aware 3D Scene Graph Generation for Real-World Environments"
  - u: "pano3d_unified_3d_reconstruction_and_panoptic_segmentation/"
    t: "Pano3D: Unified 3D Reconstruction and Panoptic Segmentation"
item_total: 6
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🗺️ 3D 表示与场景理解

**🎞️ ECCV2026** · **6** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (3)](../../ICLR2027/3d_understanding/index.md) · [🤖 AAAI2027 (5)](../../AAAI2027/3d_understanding/index.md) · [🧠 NeurIPS2026 (2)](../../NeurIPS2026/3d_understanding/index.md) · [📷 CVPR2026 (101)](../../CVPR2026/3d_understanding/index.md) · [🔬 ICLR2026 (21)](../../ICLR2026/3d_understanding/index.md) · [🧪 ICML2026 (4)](../../ICML2026/3d_understanding/index.md)

🔥 **高频主题：** 语义分割 ×2

**[DeWorldSG: Depth-Aware 3D Semantic Scene Graph Generation via World-Model Priors](deworldsg_depth-aware_3d_semantic_scene_graph_generation_via_world-model_priors.md)**

:   DeWorldSG 提出一种从 RGB-D 序列生成时空鲁棒 3D 语义场景图（SSG）的框架：用 SAM 掩码引导的双域深度过滤为每个物体估计实例级概率 3D 高斯分布，再通过 V-JEPA 2 世界模型积累跨帧关系证据并以不确定性感知融合精炼谓词边，在 3DSSG 上关系召回率提升 77.4%、谓词召回率提升 23.2%。

**[Agentic Collaborative Cognition for Zero-Shot 3D Understanding](agentic_collaborative_cognition_for_zero-shot_3d_understanding.md)**

:   这篇论文把零样本 3D 场景理解改造成 Planning Agent 与 Perception Agent 围绕显式 holistic cognitive map 反复协作的过程，通过主动补关键视角、跨视角记录物体属性和反馈式候选过滤，在 ScanRefer / Nr3D / SQA3D / ScanQA 等 6 个基准上明显优于已有零样本方法。

**[BrepLLM: Enabling Large Language Models to Understand Boundary Representations](brepllm_enabling_large_language_models_to_understand_boundary_representations.md)**

:   BrepLLM 是首个让大语言模型直接解析和推理原生 B-rep（边界表示）CAD 模型的框架：通过自适应 UV 采样将 B-rep 转为面-边拓扑图，用层级化 BrepEncoder 提取面/边/拓扑三支解耦特征，再经 CLIP 对比预训练和两阶段渐进式 LLM 微调，最终在 3D 物体描述和分类任务上全面超越基于点云和图像的基线模型。

**[G2P: Gaussian-to-Point Attribute Alignment for Boundary-Aware 3D Segmentation](g2p_gaussian-to-point_attribute_alignment_for_boundary-aware_3d_segmentation.md)**

:   本文提出 G2P，通过马氏距离建立高斯-点云之间的精确对应关系，将 3D Gaussian Splatting 中的不透明度和尺度属性迁移到点云上，在保留原始点几何结构的同时引入外观线索，从而有效缓解几何形状相似但外观不同的物体的分割混淆问题。

**[OP3DSG: Open-Vocabulary Part-Aware 3D Scene Graph Generation for Real-World Environments](op3dsg_open-vocabulary_part-aware_3d_scene_graph_generation_for_real-world_envir.md)**

:   OP3DSG 提出统一 3D 场景图生成框架，通过知识引导的部件检测、部件感知多视图融合和几何初始化先验图+验证门控 LLM 推理，联合建模物体、交互部件、空间关系、功能关系和 affordance，在自建 UniGraph3D 基准上部件节点召回以绝对优势领先此前方法 31+ 点，并可直接作为机器人问答、导航和任务规划的感知后端。

**[Pano3D: Unified 3D Reconstruction and Panoptic Segmentation](pano3d_unified_3d_reconstruction_and_panoptic_segmentation.md)**

:   Pano3D 在前馈式 3D 重建模型（FRM，如 MUSt3R / Pi3）后面直接接一个 Mask2Former 风格的集合式掩码解码器，用几何+语义两个损失联合微调几何解码器，第一次做到无需外部 2D 模型、无需聚类后处理就在单次前馈里同时输出稠密点云 + 3D 全景分割，在 ScanNet / ScanNet200 / ScanNet++ 上语义分割 mIoU 大幅超过 SOTA（ScanNet +16.6）。
