---
title: >-
  NeurIPS2025 3D表示与场景理解论文汇总 · 13篇论文解读
description: >-
  13篇NeurIPS2025的 3D 表示与场景理解方向论文解读，涵盖布局/合成、3D 高斯渲染、语义分割等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2025"
  - "3D 表示与场景理解"
  - "论文解读"
  - "论文笔记"
  - "布局/合成"
  - "3D 高斯渲染"
  - "语义分割"
item_list:
  - u: "ea3d_online_open-world_3d_object_extraction_from_streaming_videos/"
    t: "EA3D: Online Open-World 3D Object Extraction from Streaming Videos"
  - u: "from_objects_to_anywhere_a_holistic_benchmark_for_multi-level_visual_grounding_i/"
    t: "From Objects to Anywhere: A Holistic Benchmark for Multi-level Visual Grounding in 3D Scenes"
  - u: "houselayout3d_a_benchmark_and_training-free_baseline_for_3d_layout_estimation_in/"
    t: "HouseLayout3D: A Benchmark and Training-Free Baseline for 3D Layout Estimation in the Wild"
  - u: "langsplatv2_high-dimensional_3d_language_gaussian_splatting_with_450_fps/"
    t: "LangSplatV2: High-dimensional 3D Language Gaussian Splatting with 450+ FPS"
  - u: "learning_generalizable_shape_completion_with_sim3_equivariance/"
    t: "Learning Generalizable Shape Completion with SIM(3) Equivariance"
  - u: "motion4d_learning_3d-consistent_motion_and_semantics_for_4d_scene_understanding/"
    t: "Motion4D: Learning 3D-Consistent Motion and Semantics for 4D Scene Understanding"
  - u: "novel_class_discovery_for_point_cloud_segmentation_via_joint_learning_of_causal_/"
    t: "Novel Class Discovery for Point Cloud Segmentation via Joint Learning of Causal Representation and Reasoning"
  - u: "object-centric_representation_learning_for_enhanced_3d_semantic_scene_graph_pred/"
    t: "Object-Centric Representation Learning for Enhanced 3D Semantic Scene Graph Prediction"
  - u: "online_segment_any_3d_thing_as_instance_tracking/"
    t: "Online Segment Any 3D Thing as Instance Tracking"
  - u: "openlex3d_a_tiered_evaluation_benchmark_for_open-vocabulary_3d_scene_representat/"
    t: "OpenLex3D: A Tiered Evaluation Benchmark for Open-Vocabulary 3D Scene Representations"
  - u: "sceneforge_enhancing_3d-text_alignment_with_structured_scene_compositions/"
    t: "SceneForge: Enhancing 3D-text alignment with Structured Scene Compositions"
  - u: "segment_then_splat_unified_3d_open-vocabulary_segmentation_via_gaussian_splattin/"
    t: "Segment then Splat: Unified 3D Open-Vocabulary Segmentation via Gaussian Splatting"
  - u: "towards_3d_objectness_learning_in_an_open_world/"
    t: "Towards 3D Objectness Learning in an Open World"
item_total: 13
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🗺️ 3D 表示与场景理解

**🧠 NeurIPS2025** · **13** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (3)](../../ICLR2027/3d_understanding/index.md) · [🤖 AAAI2027 (5)](../../AAAI2027/3d_understanding/index.md) · [🧠 NeurIPS2026 (2)](../../NeurIPS2026/3d_understanding/index.md) · [🎞️ ECCV2026 (6)](../../ECCV2026/3d_understanding/index.md) · [📷 CVPR2026 (101)](../../CVPR2026/3d_understanding/index.md) · [🔬 ICLR2026 (21)](../../ICLR2026/3d_understanding/index.md)

🔥 **高频主题：** 布局/合成 ×2 · 3D 高斯渲染 ×2 · 语义分割 ×2

**[EA3D: Online Open-World 3D Object Extraction from Streaming Videos](ea3d_online_open-world_3d_object_extraction_from_streaming_videos.md)**

:   提出 EA3D（ExtractAnything3D），一个在线开放世界 3D 物体提取框架，通过知识集成特征图、在线视觉里程计和循环联合优化，从流式视频中同时进行几何重建和全面场景理解。

**[From Objects to Anywhere: A Holistic Benchmark for Multi-level Visual Grounding in 3D Scenes](from_objects_to_anywhere_a_holistic_benchmark_for_multi-level_visual_grounding_i.md)**

:   提出 Anywhere3D-Bench，首个涵盖区域/空间/物体/部件四个层级的 3D 视觉定位基准，揭示即使最强的 Gemini-2.5-Pro 和 o3 在空间级任务上仅达约 30% 准确率、部件级约 40%，远低于人类的 95%。

**[HouseLayout3D: A Benchmark and Training-Free Baseline for 3D Layout Estimation in the Wild](houselayout3d_a_benchmark_and_training-free_baseline_for_3d_layout_estimation_in.md)**

:   提出 HouseLayout3D——首个面向大规模多层建筑的真实世界 3D layout 估计基准，以及 MultiFloor3D——一个无需训练的基线方法，通过组合现代 3D 重建和分割模型在多层建筑 layout 估计上超越现有深度学习方法。

**[LangSplatV2: High-dimensional 3D Language Gaussian Splatting with 450+ FPS](langsplatv2_high-dimensional_3d_language_gaussian_splatting_with_450_fps.md)**

:   通过将每个3D高斯视为全局字典上的稀疏编码，LangSplatV2用稀疏系数场替代重量级解码器，实现476.2 FPS的高维特征溅射和384.6 FPS的3D开放词汇查询，较LangSplat加速47倍。

**[Learning Generalizable Shape Completion with SIM(3) Equivariance](learning_generalizable_shape_completion_with_sim3_equivariance.md)**

:   提出首个 SIM(3) 等变形状补全网络 SIMECO，通过特征规范化→相似不变几何推理→变换恢复的三阶段模块设计，在去偏评估协议下超越所有增广和等变基线，KITTI 上 MMD 降低 17%、OmniObject3D 上 CD-$\ell_1$ 降低 14%，且在更严格协议下仍优于竞争者在其偏向性设置下的表现。

**[Motion4D: Learning 3D-Consistent Motion and Semantics for 4D Scene Understanding](motion4d_learning_3d-consistent_motion_and_semantics_for_4d_scene_understanding.md)**

:   Motion4D提出了一个统一的4D高斯溅射框架，通过迭代优化策略将2D基础模型的先验（语义掩码、点追踪、深度）融入3D表示，实现了时空一致的运动和语义建模，在视频对象分割、点追踪和新视角合成任务上显著超越了现有方法。

**[Novel Class Discovery for Point Cloud Segmentation via Joint Learning of Causal Representation and Reasoning](novel_class_discovery_for_point_cloud_segmentation_via_joint_learning_of_causal_.md)**

:   本文首次将因果学习引入3D点云新类发现（3D-NCD），通过结构因果模型（SCM）分析基类中的混杂因子和基-新类间的因果关系，提出因果表示原型学习（通过对抗网络消除混杂因子）和基于图的因果推理（GCN生成伪标签），在SemanticKITTI和SemanticPOSS上取得了SOTA结果。

**[Object-Centric Representation Learning for Enhanced 3D Semantic Scene Graph Prediction](object-centric_representation_learning_for_enhanced_3d_semantic_scene_graph_pred.md)**

:   通过实证分析揭示物体特征可区分性是 3D 场景图谓词预测的关键瓶颈（物体分类错误导致 92%+ 的谓词错误），提出独立对比预训练的物体编码器（3D-2D-Text 三模态对齐）+ 几何正则化关系编码器 + 双向边门控 GNN，在 3DSSG 上 Object R@1 59.53%、Predicate R@50 91.40% 均达新 SOTA。

**[Online Segment Any 3D Thing as Instance Tracking](online_segment_any_3d_thing_as_instance_tracking.md)**

:   将在线3D实例分割重新建模为实例跟踪问题（AutoSeg3D），通过长期记忆进行实例关联、短期记忆进行实例更新、以及空间一致性学习缓解VFM过分割，在ScanNet200上超越ESAM 2.8 AP并保持实时性。

**[OpenLex3D: A Tiered Evaluation Benchmark for Open-Vocabulary 3D Scene Representations](openlex3d_a_tiered_evaluation_benchmark_for_open-vocabulary_3d_scene_representat.md)**

:   提出 OpenLex3D，一个面向开放词汇 3D 场景表示的分层评测基准，在 Replica、ScanNet++、HM3D 三个数据集上提供 13 倍于原始标注的丰富语言标签，支持开放集 3D 语义分割和目标检索两项任务评测。

**[SceneForge: Enhancing 3D-text alignment with Structured Scene Compositions](sceneforge_enhancing_3d-text_alignment_with_structured_scene_compositions.md)**

:   提出SceneForge框架，通过将单个3D点云对象组合成带显式空间关系的多物体场景，配合LLM精炼的组合描述，增强3D-文本对比学习的数据多样性和复杂度，在多个下游任务上带来一致性能提升。

**[Segment then Splat: Unified 3D Open-Vocabulary Segmentation via Gaussian Splatting](segment_then_splat_unified_3d_open-vocabulary_segmentation_via_gaussian_splattin.md)**

:   提出"先分割再重建"的新范式，在3D高斯溅射重建之前就将高斯分配到不同目标集合，从而消除几何和语义歧义，实现静态和动态场景的统一3D开放词汇分割。

**[Towards 3D Objectness Learning in an Open World](towards_3d_objectness_learning_in_an_open_world.md)**

:   提出 OP3Det，一个无需文本提示的类无关开放世界 3D 检测器，通过 2D 基础模型进行 3D 物体发现，并设计跨模态混合专家（MoE）动态融合点云与图像特征，大幅提升新类别物体的召回率。
