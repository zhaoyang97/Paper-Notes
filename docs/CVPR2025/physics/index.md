---
title: >-
  CVPR2025 物理/科学计算论文汇总 · 12篇论文解读
description: >-
  12篇CVPR2025的物理/科学计算方向论文解读，涵盖扩散模型、持续学习、模型压缩、多模态、水印/隐写、压缩/编码等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想。
tags:
  - "CVPR2025"
  - "物理/科学计算"
  - "论文解读"
  - "论文笔记"
  - "扩散模型"
  - "持续学习"
  - "模型压缩"
  - "多模态"
  - "水印/隐写"
  - "压缩/编码"
item_list:
  - u: "difffno_diffusion_fourier_neural_operator/"
    t: "DiffFNO: Diffusion Fourier Neural Operator"
  - u: "kac_kolmogorov-arnold_classifier_for_continual_learning/"
    t: "KAC: Kolmogorov-Arnold Classifier for Continual Learning"
  - u: "learning_phase_distortion_with_selective_state_space_models_for_video_turbulence/"
    t: "Learning Phase Distortion with Selective State Space Models for Video Turbulence Mitigation"
  - u: "accurate_differential_operators_for_hybrid_neural_fields/"
    t: "Accurate Differential Operators for Hybrid Neural Fields"
  - u: "atp_adaptive_threshold_pruning_for_efficient_data_encoding_in_quantum_neural_net/"
    t: "ATP: Adaptive Threshold Pruning for Efficient Data Encoding in Quantum Neural Networks"
  - u: "freegave_3d_physics_learning_from_dynamic_videos_by_gaussian_velocity/"
    t: "FreeGave: 3D Physics Learning from Dynamic Videos by Gaussian Velocity"
  - u: "improve_representation_for_imbalanced_regression_through_geometric_constraints/"
    t: "Improve Representation for Imbalanced Regression through Geometric Constraints"
  - u: "towards_faithful_multimodal_concept_bottleneck_models/"
    t: "Towards Faithful Multimodal Concept Bottleneck Models"
  - u: "breaking_the_low-rank_dilemma_of_linear_attention/"
    t: "Breaking the Low-Rank Dilemma of Linear Attention"
  - u: "continuous_space-time_video_resampling_with_invertible_motion_steganography/"
    t: "Continuous Space-Time Video Resampling with Invertible Motion Steganography"
  - u: "ditask_multi-task_fine-tuning_with_diffeomorphic_transformations/"
    t: "DiTASK: Multi-Task Fine-Tuning with Diffeomorphic Transformations"
  - u: "neural_video_compression_with_context_modulation/"
    t: "Neural Video Compression with Context Modulation"
item_total: 12
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# ⚛️ 物理/科学计算

**📷 CVPR2025** · **12** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (23)](../../ICLR2027/physics/index.md) · [🤖 AAAI2027 (4)](../../AAAI2027/physics/index.md) · [🧠 NeurIPS2026 (12)](../../NeurIPS2026/physics/index.md) · [📷 CVPR2026 (16)](../../CVPR2026/physics/index.md) · [🔬 ICLR2026 (85)](../../ICLR2026/physics/index.md) · [🧪 ICML2026 (38)](../../ICML2026/physics/index.md)

**[DiffFNO: Diffusion Fourier Neural Operator](difffno_diffusion_fourier_neural_operator.md)**

:   提出 DiffFNO，将加权傅里叶神经算子（WFNO）与扩散框架结合用于任意尺度超分辨率，通过模式再平衡（Mode Rebalancing）保留关键高频分量，门控融合机制融合频域和空间域特征，自适应步长 ODE 求解器加速推理，在多个基准上超越现有方法 2-4 dB PSNR。

**[KAC: Kolmogorov-Arnold Classifier for Continual Learning](kac_kolmogorov-arnold_classifier_for_continual_learning.md)**

:   首次将 Kolmogorov-Arnold Network (KAN) 应用于持续学习，通过将 B-spline 替换为径向基函数 (RBF) 构建分类器 KAC，仅增加 0.23M 参数即可在多种持续学习方法上获得一致且显著的性能提升（CUB200 40-step 最高 +20.70%）。

**[Learning Phase Distortion with Selective State Space Models for Video Turbulence Mitigation](learning_phase_distortion_with_selective_state_space_models_for_video_turbulence.md)**

:   提出 MambaTM——首个基于 Mamba 的视频大气湍流消除网络，通过 VAE 将传统 Zernike 多项式表示的相位畸变重参数化为潜在相位畸变（LPD），用 LPD 引导 SSM 的状态转移；在保持线性复杂度和全局感受野的同时，实现了 SOTA 恢复质量和接近 2× 的推理加速（55.4 FPS vs 32.7 FPS）。

**[Accurate Differential Operators for Hybrid Neural Fields](accurate_differential_operators_for_hybrid_neural_fields.md)**

:   揭示混合神经场（如 Instant NGP）中自动微分产生的梯度和曲率存在严重高频噪声问题，提出基于局部多项式拟合的后处理微分算子和自监督微调方法，将梯度误差降低 4 倍、曲率误差降低 4 倍，在渲染和物理模拟中显著消除伪影。

**[ATP: Adaptive Threshold Pruning for Efficient Data Encoding in Quantum Neural Networks](atp_adaptive_threshold_pruning_for_efficient_data_encoding_in_quantum_neural_net.md)**

:   提出 ATP（Adaptive Threshold Pruning），在量子数据编码前自适应地剪除低信息量的数据特征，通过 L-BFGS-B 优化阈值，在 MNIST/FashionMNIST/CIFAR/PneumoniaMNIST 四个数据集的二分类任务上取得最高准确率的同时显著降低纠缠熵。

**[FreeGave: 3D Physics Learning from Dynamic Videos by Gaussian Velocity](freegave_3d_physics_learning_from_dynamic_videos_by_gaussian_velocity.md)**

:   提出 FreeGave，一个从多视角动态视频中学习 3D 场景几何、外观和物理速度的通用框架，通过为每个 3D 高斯核引入可学习的物理编码（physics code）并设计无散度（divergence-free）速度场参数化，在不依赖 PINN 损失和目标先验的条件下实现精准的未来帧外推。

**[Improve Representation for Imbalanced Regression through Geometric Constraints](improve_representation_for_imbalanced_regression_through_geometric_constraints.md)**

:   本文首次研究深度不平衡回归（DIR）中的表征空间均匀性问题，提出包络损失（enveloping loss）和同质性损失（homogeneity loss）两种几何约束来确保回归表征在超球面上均匀分布，并设计代理驱动表征学习（SRL）框架将全局几何约束整合到mini-batch训练中，在年龄估计等多个DIR任务上达到SOTA。

**[Towards Faithful Multimodal Concept Bottleneck Models](towards_faithful_multimodal_concept_bottleneck_models.md)**

:   提出 f-CBM，一个基于 CLIP 的忠实多模态 Concept Bottleneck Model 框架，通过可微分的 leakage 损失和 Kolmogorov-Arnold Network 预测头联合解决概念检测准确性和信息泄漏问题，在任务精度、概念检测和 leakage 三者间达到最优权衡。

**[Breaking the Low-Rank Dilemma of Linear Attention](breaking_the_low-rank_dilemma_of_linear_attention.md)**

:   从理论上揭示线性注意力性能不及 Softmax 注意力的根本原因是输出特征的低秩问题，提出秩增强线性注意力（RALA），通过增强 KV 缓存秩和输出特征秩两种互补策略，在保持线性复杂度的同时追平甚至超越 Softmax 注意力的表现。

**[Continuous Space-Time Video Resampling with Invertible Motion Steganography](continuous_space-time_video_resampling_with_invertible_motion_steganography.md)**

:   提出可逆运动隐写模块（IMSM），在视频时间下采样过程中将运动信息隐写到低帧率帧中，上采样时通过逆变换精确恢复运动细节，同时支持连续（非整数）的时空重采样因子，在保持下采样帧视觉质量的同时显著提升重建质量。

**[DiTASK: Multi-Task Fine-Tuning with Diffeomorphic Transformations](ditask_multi-task_fine-tuning_with_diffeomorphic_transformations.md)**

:   提出 DiTASK，利用连续分段仿射 (CPAB) 微分同胚变换对预训练权重矩阵的奇异值进行平滑变换而保持奇异向量不变，以每层仅约 32 个参数实现全秩更新的多任务微调，在 PASCAL MTL 上以 75% 更少的参数超越 MTLoRA 26.27%。

**[Neural Video Compression with Context Modulation](neural_video_compression_with_context_modulation.md)**

:   提出 DCMVC 框架，通过流定向（flow orientation）和上下文补偿（context compensation）两步调制时序上下文，在像素域和特征域充分利用参考信息，实现比 H.266/VVC 平均节省 22.7% 码率、比前 SOTA DCVC-FM 节省 10.1% 码率的压缩性能。
