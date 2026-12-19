---
title: >-
  AAAI2026 3D表示与场景理解论文汇总 · 16篇论文解读
description: >-
  16篇AAAI2026的 3D 表示与场景理解方向论文解读，涵盖点云、语义分割、多模态、对齐/RLHF等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2026"
  - "3D 表示与场景理解"
  - "论文解读"
  - "论文笔记"
  - "点云"
  - "语义分割"
  - "多模态"
  - "对齐/RLHF"
item_list:
  - u: "splatssc_decoupled_depth-guided_gaussian_splatting_for_semantic_scene_completion/"
    t: "SplatSSC: Decoupled Depth-Guided Gaussian Splatting for Semantic Scene Completion"
  - u: "open-world_3d_scene_graph_generation_for_retrieval-augmented_reasoning/"
    t: "Open-World 3D Scene Graph Generation for Retrieval-Augmented Reasoning"
  - u: "graph_smoothing_for_enhanced_local_geometry_learning_in_point_cloud_analysis/"
    t: "Graph Smoothing for Enhanced Local Geometry Learning in Point Cloud Analysis"
  - u: "real-time_3d_object_detection_with_inference-aligned_learning/"
    t: "Real-Time 3D Object Detection with Inference-Aligned Learning"
  - u: "openscan_a_benchmark_for_generalized_open-vocabulary_3d_scene_understanding/"
    t: "OpenScan: A Benchmark for Generalized Open-Vocabulary 3D Scene Understanding"
  - u: "adapt-as-you-walk_through_the_clouds_training-free_online_te/"
    t: "Adapt-As-You-Walk Through the Clouds: Training-Free Online Test-Time Adaptation of 3D Vision-Language Foundation Models"
  - u: "hierarchical_direction_perception_via_atomic_dot-product_operators_for_rotation-/"
    t: "Hierarchical Direction Perception via Atomic Dot-Product Operators for Rotation-Invariant Point Clouds Learning"
  - u: "point-sra_self-representation_alignment_for_3d_representation_learning/"
    t: "Point-SRA: Self-Representation Alignment for 3D Representation Learning"
  - u: "retrieving_objects_from_3d_scenes_with_box-guided_open-vocabulary_instance_segme/"
    t: "Retrieving Objects from 3D Scenes with Box-Guided Open-Vocabulary Instance Segmentation"
  - u: "epsegfz_efficient_point_cloud_semantic_segmentation_for_few-_and_zero-shot_scena/"
    t: "EPSegFZ: Efficient Point Cloud Semantic Segmentation for Few- and Zero-Shot Scenarios"
  - u: "3d-anc_adaptive_neural_collapse_for_robust_3d_point_cloud_re/"
    t: "3D-ANC: Adaptive Neural Collapse for Robust 3D Point Cloud Recognition"
  - u: "assist-3d_adapted_scene_synthesis_for_class-agnostic_3d_instance_segmentation/"
    t: "ASSIST-3D: Adapted Scene Synthesis for Class-Agnostic 3D Instance Segmentation"
  - u: "enhancing_rotation-invariant_3d_learning_with_global_pose_awareness_and_attentio/"
    t: "Enhancing Rotation-Invariant 3D Learning with Global Pose Awareness and Attention Mechanisms"
  - u: "mr-cosmo_visual-text_memory_recall_and_direct_cross-modal_alignment_method_for_q/"
    t: "MR-CoSMo: Visual-Text Memory Recall and Direct Cross-Modal Alignment Method for Query-Driven 3D Segmentation"
  - u: "point_cloud_quantization_through_multimodal_prompting_for_3d_understanding/"
    t: "Point Cloud Quantization through Multimodal Prompting for 3D Understanding"
  - u: "unic-lift_unified_3d_instance_segmentation_via_contrastive_learning/"
    t: "UniC-Lift: Unified 3D Instance Segmentation via Contrastive Learning"
item_total: 16
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🗺️ 3D 表示与场景理解

**🤖 AAAI2026** · **16** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (3)](../../ICLR2027/3d_understanding/index.md) · [🤖 AAAI2027 (5)](../../AAAI2027/3d_understanding/index.md) · [🧠 NeurIPS2026 (2)](../../NeurIPS2026/3d_understanding/index.md) · [🎞️ ECCV2026 (6)](../../ECCV2026/3d_understanding/index.md) · [📷 CVPR2026 (101)](../../CVPR2026/3d_understanding/index.md) · [🔬 ICLR2026 (21)](../../ICLR2026/3d_understanding/index.md)

🔥 **高频主题：** 点云 ×5 · 语义分割 ×5 · 多模态 ×2 · 对齐/RLHF ×2

**[SplatSSC: Decoupled Depth-Guided Gaussian Splatting for Semantic Scene Completion](splatssc_decoupled_depth-guided_gaussian_splatting_for_semantic_scene_completion.md)**

:   提出 SplatSSC，通过深度引导的高斯基元初始化策略和解耦高斯聚合器（DGA），解决目标中心（object-centric）范式中随机初始化低效和离群基元产生浮点伪影的问题，在 Occ-ScanNet 上IoU提升6.3%、mIoU提升4.1%，同时延迟和内存成本降低超过9.3%。

**[Open-World 3D Scene Graph Generation for Retrieval-Augmented Reasoning](open-world_3d_scene_graph_generation_for_retrieval-augmented_reasoning.md)**

:   提出统一框架 OSU-3DSG，结合视觉-语言模型进行开放世界 3D 场景图生成，并通过检索增强推理支持场景问答、视觉定位、实例检索和任务规划四种交互任务，在无监督条件下达到与有监督方法可比的性能。

**[Graph Smoothing for Enhanced Local Geometry Learning in Point Cloud Analysis](graph_smoothing_for_enhanced_local_geometry_learning_in_point_cloud_analysis.md)**

:   分析了传统图构建方法（ball query）在边界点处产生稀疏连接、在交汇区产生噪声连接的问题，提出图平滑模块（对称邻接优化 + von Neumann核）和局部几何学习模块（自适应形状特征 + 柱坐标变换），在分类和分割任务上取得竞争性能。

**[Real-Time 3D Object Detection with Inference-Aligned Learning](real-time_3d_object_detection_with_inference-aligned_learning.md)**

:   提出 SR3D 框架，通过空间优先最优传输标签分配（SPOTA）和排序感知自适应自蒸馏（RAS）两个训练阶段组件，弥合室内密集 3D 目标检测中训练与推理行为的不一致性，在 ScanNet V2 和 SUN RGB-D 上以 42ms 实时速度刷新密集检测器 SOTA。

**[OpenScan: A Benchmark for Generalized Open-Vocabulary 3D Scene Understanding](openscan_a_benchmark_for_generalized_open-vocabulary_3d_scene_understanding.md)**

:   本文提出了广义开放词汇 3D 场景理解任务（GOV-3D）及对应的 OpenScan 基准，将 3D 场景理解从物体类别扩展到八种语言学属性维度，揭示了现有 OV-3D 方法在理解抽象物体属性方面的严重不足。

**[Adapt-As-You-Walk Through the Clouds: Training-Free Online Test-Time Adaptation of 3D Vision-Language Foundation Models](adapt-as-you-walk_through_the_clouds_training-free_online_te.md)**

:   提出 Uni-Adapter，一种面向3D视觉-语言基础模型(VLFM)的无训练在线测试时适应框架，通过基于聚类的动态原型缓存和图正则化标签平滑来应对分布偏移，在多个3D损坏基准上取得SOTA。

**[Hierarchical Direction Perception via Atomic Dot-Product Operators for Rotation-Invariant Point Clouds Learning](hierarchical_direction_perception_via_atomic_dot-product_operators_for_rotation-.md)**

:   提出 DiPVNet，基于 atomic dot-product operator 的双重属性（方向选择性 + 旋转不变性），构建局部 L2DP 算子和全局 DASFT 模块，实现层次化方向感知的旋转不变点云学习。

**[Point-SRA: Self-Representation Alignment for 3D Representation Learning](point-sra_self-representation_alignment_for_3d_representation_learning.md)**

:   提出 Point-SRA，通过 Dual Self-Representation Alignment（MAE 层 + MFT 层）和 MeanFlow 概率建模，利用不同 mask ratio 下表征的互补性来增强 3D 点云表征学习，在 ScanObjectNN 上超越 Point-MAE 达 5.59%。

**[Retrieving Objects from 3D Scenes with Box-Guided Open-Vocabulary Instance Segmentation](retrieving_objects_from_3d_scenes_with_box-guided_open-vocabulary_instance_segme.md)**

:   提出 Box-Guided 方法，利用 2D 开放词汇检测器 YOLO-World 的检测框引导从超点构建 3D 实例 mask，无需 SAM 和 CLIP，在保持高效（<1分钟/场景）的同时显著提升对低频类别目标的检索能力。

**[EPSegFZ: Efficient Point Cloud Semantic Segmentation for Few- and Zero-Shot Scenarios](epsegfz_efficient_point_cloud_semantic_segmentation_for_few-_and_zero-shot_scena.md)**

:   提出 EPSegFZ，一个无需预训练的3D点云少样本/零样本语义分割框架，通过 ProERA 提取高频特征、LGPE 融合文本信息更新原型、DRPE 建立精确的查询-原型对应关系，在 S3DIS 和 ScanNet 上分别超越 SOTA 5.68% 和 3.82%。

**[3D-ANC: Adaptive Neural Collapse for Robust 3D Point Cloud Recognition](3d-anc_adaptive_neural_collapse_for_robust_3d_point_cloud_re.md)**

:   将Neural Collapse(NC)机制引入3D点云对抗鲁棒性，用固定的ETF分类头+自适应训练框架(RBL+FDL)构建解耦的特征空间，在ModelNet40上将DGCNN的对抗准确率从27.2%提升到80.9%，超出最佳baseline 34个点。

**[ASSIST-3D: Adapted Scene Synthesis for Class-Agnostic 3D Instance Segmentation](assist-3d_adapted_scene_synthesis_for_class-agnostic_3d_instance_segmentation.md)**

:   提出 ASSIST-3D 合成数据流水线，通过异构物体选择、LLM 引导的场景布局生成和仿真实点云构建三个阶段，为 class-agnostic 3D 实例分割生成高质量标注数据，显著提升模型泛化能力。

**[Enhancing Rotation-Invariant 3D Learning with Global Pose Awareness and Attention Mechanisms](enhancing_rotation-invariant_3d_learning_with_global_pose_awareness_and_attentio.md)**

:   提出 Shadow-informed Pose Feature (SiPF) 和 RIAttnConv 算子，通过引入基于 Bingham 分布学习的全局"影子"参考点来增强局部旋转不变特征的全局姿态感知能力，解决对称结构（如飞机左右机翼）无法区分的"Wing-tip Feature Collapse"问题，在 ModelNet40 分类和 ShapeNetPart 分割上达到 SOTA。

**[MR-CoSMo: Visual-Text Memory Recall and Direct Cross-Modal Alignment Method for Query-Driven 3D Segmentation](mr-cosmo_visual-text_memory_recall_and_direct_cross-modal_alignment_method_for_q.md)**

:   提出MR-CoSMo，一种由粗到精的查询驱动3D分割模型，通过直接跨模态对齐模块（DCMA）建立3D点云与文本/2D图像的显式对齐，结合视觉-文本记忆模块（Memory Module）存储高置信度特征对来增强跨场景分割一致性，在3D指令分割、引用分割和语义分割三个任务上均达到SOTA。

**[Point Cloud Quantization through Multimodal Prompting for 3D Understanding](point_cloud_quantization_through_multimodal_prompting_for_3d_understanding.md)**

:   提出 PCQ（Point Cloud Quantization），利用预训练视觉-语言模型的文本嵌入作为语义原型，通过 Gumbel-Softmax 可微量化将连续点云特征离散化到文本原型空间，结合跨模态特征融合实现3D理解的显著提升。

**[UniC-Lift: Unified 3D Instance Segmentation via Contrastive Learning](unic-lift_unified_3d_instance_segmentation_via_contrastive_learning.md)**

:   提出 UniC-Lift，一个统一的单阶段 3D 实例分割框架，通过在 3DGS 基元中学习可优化的向量嵌入，并利用对比损失和三元组损失训练，最终通过简单的"嵌入到标签"（Embedding-to-Label）过程直接解码出一致的 3D 分割标签，无需 HDBSCAN 等后处理聚类步骤，训练时间从 15+ 小时缩短至 40 分钟以内。
