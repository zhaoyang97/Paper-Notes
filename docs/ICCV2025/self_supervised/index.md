---
title: >-
  ICCV2025 自监督/表示学习论文汇总 · 20篇论文解读
description: >-
  20篇ICCV2025的自监督/表示学习方向论文解读，涵盖点云、自监督学习、多模态等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICCV2025"
  - "自监督/表示学习"
  - "论文解读"
  - "论文笔记"
  - "点云"
  - "自监督学习"
  - "多模态"
item_list:
  - u: "loftup_learning_a_coordinatebased_feature_upsampler_for_visi/"
    t: "LoftUp: Learning a Coordinate-Based Feature Upsampler for Vision Foundation Models"
  - u: "wir3d_visually-informed_and_geometry-aware_3d_shape_abstraction/"
    t: "WIR3D: Visually-Informed and Geometry-Aware 3D Shape Abstraction"
  - u: "scaling_languagefree_visual_representation_learning/"
    t: "Scaling Language-Free Visual Representation Learning"
  - u: "cobl_toward_zero-shot_ordinal_layering_without_user_prompting/"
    t: "CObL: Toward Zero-Shot Ordinal Layering without User Prompting"
  - u: "dap-mae_domain-adaptive_point_cloud_masked_autoencoder_for_effective_cross-domai/"
    t: "DAP-MAE: Domain-Adaptive Point Cloud Masked Autoencoder for Effective Cross-Domain Learning"
  - u: "from_image_to_video_an_empirical_study_of_diffusion_representations/"
    t: "From Image to Video: An Empirical Study of Diffusion Representations"
  - u: "a_tokenlevel_text_image_foundation_model_for_document_unders/"
    t: "A Token-level Text Image Foundation Model for Document Understanding (TokenFD/TokenVL)"
  - u: "always_skip_attention/"
    t: "Always Skip Attention"
  - u: "manual-pa_learning_3d_part_assembly_from_instruction_diagrams/"
    t: "Manual-PA: Learning 3D Part Assembly from Instruction Diagrams"
  - u: "generate_refine_and_encode_leveraging_synthesized_novel_samples_for_on-the-fly_f/"
    t: "Generate, Refine, and Encode: Leveraging Synthesized Novel Samples for On-the-Fly Fine-Grained Category Discovery"
  - u: "a_hidden_stumbling_block_in_generalized_category_discovery_d/"
    t: "A Hidden Stumbling Block in Generalized Category Discovery: Distracted Attention"
  - u: "mosic_optimal-transport_motion_trajectory_for_dense_self-supervised_learning/"
    t: "MoSiC: Optimal-Transport Motion Trajectory for Dense Self-Supervised Learning"
  - u: "from_linearity_to_non-linearity_how_masked_autoencoders_capture_spatial_correlat/"
    t: "From Linearity to Non-Linearity: How Masked Autoencoders Capture Spatial Correlations"
  - u: "to_label_or_not_to_label_palm_-_a_predictive_model_for_evaluating_sample_efficie/"
    t: "To Label or Not to Label: PALM – A Predictive Model for Evaluating Sample Efficiency in Active Learning Models"
  - u: "improving_large_vision_and_language_models_by_learning_from_a_panel_of_peers/"
    t: "Improving Large Vision and Language Models by Learning from a Panel of Peers"
  - u: "egom2p_egocentric_multimodal_multitask_pretraining/"
    t: "EgoM2P: Egocentric Multimodal Multitask Pretraining"
  - u: "g2sf_geometry-guided_score_fusion_for_multimodal_industrial_anomaly_detection/"
    t: "G2SF: Geometry-Guided Score Fusion for Multimodal Industrial Anomaly Detection"
  - u: "layerlock_non-collapsing_representation_learning_with_progressive_freezing/"
    t: "LayerLock: Non-collapsing Representation Learning with Progressive Freezing"
  - u: "towards_more_diverse_and_challenging_pre-training_for_point_cloud_learning_self-/"
    t: "Towards More Diverse and Challenging Pre-training for Point Cloud Learning: Self-Supervised Cross Reconstruction with Decoupled Views"
  - u: "vit-split_unleashing_the_power_of_vision_foundation_models_via_efficient_splitti/"
    t: "ViT-Split: Unleashing the Power of Vision Foundation Models via Efficient Splitting Heads"
item_total: 20
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🔄 自监督/表示学习

**📹 ICCV2025** · **20** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (7)](../../ICLR2027/self_supervised/index.md) · [🧠 NeurIPS2026 (9)](../../NeurIPS2026/self_supervised/index.md) · [🎞️ ECCV2026 (3)](../../ECCV2026/self_supervised/index.md) · [📷 CVPR2026 (97)](../../CVPR2026/self_supervised/index.md) · [🔬 ICLR2026 (82)](../../ICLR2026/self_supervised/index.md) · [💬 ACL2026 (1)](../../ACL2026/self_supervised/index.md)

🔥 **高频主题：** 点云 ×2 · 自监督学习 ×2 · 多模态 ×2

**[LoftUp: Learning a Coordinate-Based Feature Upsampler for Vision Foundation Models](loftup_learning_a_coordinatebased_feature_upsampler_for_visi.md)**

:   提出LoftUp，通过坐标-cross-attention架构直接将低分辨率VFM特征映射到任意高分辨率，并用class-agnostic mask精炼+自蒸馏构建全分辨率伪GT进行训练，在6个下游任务上平均提升10-20%且在视频目标分割上提升近50%。

**[WIR3D: Visually-Informed and Geometry-Aware 3D Shape Abstraction](wir3d_visually-informed_and_geometry-aware_3d_shape_abstraction.md)**

:   > WIR3D 通过优化一组 3D Bézier 曲线参数，在 CLIP 中间层激活的空间引导下，从任意视角忠实表示 3D 形状的几何结构和视觉显著特征（包括纹理），实现稀疏但语义丰富的 3D 形状抽象。

**[Scaling Language-Free Visual Representation Learning](scaling_languagefree_visual_representation_learning.md)**

:   通过在MetaCLIP的20亿web图像上训练DINOv2/MAE系列模型（1B-7B参数），系统性地证明纯视觉自监督学习在模型和数据规模上展现优于CLIP的scaling behavior，5B+参数时在VQA平均性能上超越CLIP——包括传统认为需要语言监督的OCR/Chart任务。

**[CObL: Toward Zero-Shot Ordinal Layering without User Prompting](cobl_toward_zero-shot_ordinal_layering_without_user_prompting.md)**

:   本文提出 CObL，一种基于多个冻结 Stable Diffusion UNet 并行生成的架构，能在无需用户提示、不知物体数量的前提下，从单张图像推断出遮挡排序的物体层叠表示（每层一个 amodal 完整物体），并且仅用数千张合成桌面场景就能零样本泛化到真实世界照片。

**[DAP-MAE: Domain-Adaptive Point Cloud Masked Autoencoder for Effective Cross-Domain Learning](dap-mae_domain-adaptive_point_cloud_masked_autoencoder_for_effective_cross-domai.md)**

:   提出 DAP-MAE，通过异构域适配器（HDA）和域特征生成器（DFG）协同学习多域点云数据，仅需一次预训练即可适配物体分类、表情识别、部件分割和3D检测等多种下游任务。

**[From Image to Video: An Empirical Study of Diffusion Representations](from_image_to_video_an_empirical_study_of_diffusion_representations.md)**

:   系统对比了相同架构(WALT)在图像 vs 视频生成目标下训练的扩散模型在下游视觉理解任务上的表现，发现视频扩散模型在所有任务上一致优于图像对应物，尤其在需要运动和3D空间理解的任务上优势显著（点跟踪+68%、相机位姿+60%）。

**[A Token-level Text Image Foundation Model for Document Understanding (TokenFD/TokenVL)](a_tokenlevel_text_image_foundation_model_for_document_unders.md)**

:   提出首个 token 级别文本图像基础模型 TokenFD，通过在 2000 万图像、18 亿 BPE token-mask 对上进行 token 级视觉-语言对齐预训练，实现 image-as-text 语义能力，并基于此构建文档理解 MLLM TokenVL，在 OCRBench 上得分 860（8B 组最高），在 DocVQA 等十项 VQA 任务上平均提升 8.8%。

**[Always Skip Attention](always_skip_attention.md)**

:   本文从理论上证明了 Vision Transformer 中的自注意力机制是本质上病态的（ill-conditioned），在无 skip connection 时会导致训练崩溃，并提出 Token Graying（TG）方法通过改善输入 token 的条件数来进一步增强 ViT 的训练稳定性和性能。

**[Manual-PA: Learning 3D Part Assembly from Instruction Diagrams](manual-pa_learning_3d_part_assembly_from_instruction_diagrams.md)**

:   提出 Manual-PA，一个基于 Transformer 的说明书引导 3D 零件组装框架：通过对比学习将 3D 零件与说明书步骤图对齐来推断组装顺序，再以学到的顺序作为位置编码的软引导进行 6DoF 位姿预测，在 PartNet 上显著超越现有方法。

**[Generate, Refine, and Encode: Leveraging Synthesized Novel Samples for On-the-Fly Fine-Grained Category Discovery](generate_refine_and_encode_leveraging_synthesized_novel_samples_for_on-the-fly_f.md)**

:   提出基于扩散模型的即时类别发现框架 DiffGRE，通过属性组合生成（ACG）合成包含虚拟类别信息的新样本、多样性驱动精炼（DDR）过滤低质量样本、半监督Leader编码（SLE）注入额外类别知识，在 6 个细粒度数据集上显著提升了已有 OCD 方法的性能（平均 ACC-ALL 提升 6.5%）。

**[A Hidden Stumbling Block in Generalized Category Discovery: Distracted Attention](a_hidden_stumbling_block_in_generalized_category_discovery_d.md)**

:   本文发现GCD任务中ViT模型在处理无标签数据时存在注意力分散（关注背景而非前景目标）的隐患，提出Attention Focusing (AF)机制，通过Token重要性评估 (TIME) + Token自适应剪枝 (TAP) 级联去除无关token，在SimGCD上取得最高15.4%的提升，且计算开销极小。

**[MoSiC: Optimal-Transport Motion Trajectory for Dense Self-Supervised Learning](mosic_optimal-transport_motion_trajectory_for_dense_self-supervised_learning.md)**

:   MoSiC 利用离线点跟踪器提取长程运动轨迹，通过基于最优传输（Sinkhorn-Knopp）的聚类机制在时间维度上传播聚类分配，从而在视频数据上学习空间-时间一致的稠密表征，仅用视频训练即可将 DINOv2 在多个图像/视频基准上提升 1%–6%。

**[From Linearity to Non-Linearity: How Masked Autoencoders Capture Spatial Correlations](from_linearity_to_non-linearity_how_masked_autoencoders_capture_spatial_correlat.md)**

:   从理论角度分析 MAE 如何学习图像中的空间相关性，推导出线性 MAE 的解析解，揭示了掩码比例和 patch 大小如何选择短距离和长距离空间特征，并将分析扩展到非线性 MAE，为实践中的超参数选择提供了理论指导。

**[To Label or Not to Label: PALM – A Predictive Model for Evaluating Sample Efficiency in Active Learning Models](to_label_or_not_to_label_palm_-_a_predictive_model_for_evaluating_sample_efficie.md)**

:   提出 PALM——一个用4个可解释参数（最大精度 $A_{\max}$、覆盖效率 $\delta$、初始学习偏移 $\alpha$、扩展性 $\beta$）描述主动学习轨迹的统一数学模型，能从有限标注数据预测完整学习曲线，实现主动学习策略的定量公平比较。

**[Improving Large Vision and Language Models by Learning from a Panel of Peers](improving_large_vision_and_language_models_by_learning_from_a_panel_of_peers.md)**

:   提出 Panel-of-Peers (PoP) 学习框架，利用多个性能相近的 LVLM 互相生成候选答案、互相评分、构建偏好数据，并通过 SimPO 迭代自我改进，在 15 个基准上将平均分从 48% 提升至 57%，无需人工标注数据。

**[EgoM2P: Egocentric Multimodal Multitask Pretraining](egom2p_egocentric_multimodal_multitask_pretraining.md)**

:   EgoM2P 是首个面向自我中心(egocentric)4D理解的多模态多任务大模型，通过时序感知的掩码建模框架统一处理 RGB 视频、深度、注视和相机轨迹四种模态，在多个下游任务上匹配或超越专用模型且快一个数量级。

**[G2SF: Geometry-Guided Score Fusion for Multimodal Industrial Anomaly Detection](g2sf_geometry-guided_score_fusion_for_multimodal_industrial_anomaly_detection.md)**

:   提出 G2SF 框架，将基于 memory bank 的异常分数重新解释为局部特征空间中的各向同性欧氏距离，进而通过 Local Scale Prediction Network (LSPN) 学习方向感知的缩放因子，将其渐进演化为各向异性的统一融合度量，实现多模态工业异常检测 SOTA。

**[LayerLock: Non-collapsing Representation Learning with Progressive Freezing](layerlock_non-collapsing_representation_learning_with_progressive_freezing.md)**

:   提出 LayerLock，一种通过渐进式冻结网络层并动态切换预测目标（从像素到越来越深的中间层特征）的自监督视频表征学习方法，兼具像素预测的稳定性和潜变量预测的高效语义捕获能力，用于训练高达 4B 参数的视频模型。

**[Towards More Diverse and Challenging Pre-training for Point Cloud Learning: Self-Supervised Cross Reconstruction with Decoupled Views](towards_more_diverse_and_challenging_pre-training_for_point_cloud_learning_self-.md)**

:   提出Point-PQAE，首个将跨视图重建（Cross Reconstruction）引入3D生成式自监督学习的框架，通过点云裁剪机制生成解耦视图、设计视图相对位置编码（VRPE）和位置查询模块，使预训练更具挑战性和信息量，在ScanObjectNN上以Mlp-Linear协议平均超越Point-MAE 6.7%。

**[ViT-Split: Unleashing the Power of Vision Foundation Models via Efficient Splitting Heads](vit-split_unleashing_the_power_of_vision_foundation_models_via_efficient_splitti.md)**

:   基于"VFM 层可分为低层特征提取器和高层任务适配器"的关键观察，提出 ViT-Split，通过冻结 VFM + task head（复制最后 $K_t$ 层）+ prior head（轻量 CNN 聚合多尺度先验特征）的设计，在 ADE20K 上仅用线性头即达到 58.2 mIoU（DINOv2-L），训练速度提升 4 倍，可训练参数仅为传统适配器的 1/4~1/5。
