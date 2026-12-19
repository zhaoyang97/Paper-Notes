---
title: >-
  ICCV2025 物理/科学计算论文汇总 · 4篇论文解读
description: >-
  4篇ICCV2025的物理/科学计算方向论文解读，涵盖多模态等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICCV2025"
  - "物理/科学计算"
  - "论文解读"
  - "论文笔记"
  - "多模态"
item_list:
  - u: "resq_a_novel_framework_to_implement_residual_neural_networks_on_analog_rydberg_a/"
    t: "ResQ: A Novel Framework to Implement Residual Neural Networks on Analog Rydberg Atom Quantum Computers"
  - u: "jpeg_processing_neural_operator_for_backward-compatible_coding/"
    t: "JPEG Processing Neural Operator for Backward-Compatible Coding"
  - u: "boosting_multimodal_learning_via_disentangled_gradient_learning/"
    t: "Boosting Multimodal Learning via Disentangled Gradient Learning"
  - u: "generalizable_non-line-of-sight_imaging_with_learnable_physical_priors/"
    t: "Generalizable Non-Line-of-Sight Imaging with Learnable Physical Priors"
item_total: 4
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# ⚛️ 物理/科学计算

**📹 ICCV2025** · **4** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (23)](../../ICLR2027/physics/index.md) · [🤖 AAAI2027 (4)](../../AAAI2027/physics/index.md) · [🧠 NeurIPS2026 (12)](../../NeurIPS2026/physics/index.md) · [📷 CVPR2026 (16)](../../CVPR2026/physics/index.md) · [🔬 ICLR2026 (85)](../../ICLR2026/physics/index.md) · [🧪 ICML2026 (38)](../../ICML2026/physics/index.md)

**[ResQ: A Novel Framework to Implement Residual Neural Networks on Analog Rydberg Atom Quantum Computers](resq_a_novel_framework_to_implement_residual_neural_networks_on_analog_rydberg_a.md)**

:   提出 ResQ——首个利用模拟 Rydberg 原子量子计算机的连续时间哈密顿演化来原生实现残差神经网络（ResNet）的框架，通过分段参数化激光脉冲编码输入特征和训练参数，在 MNIST/FashionMNIST/医疗数据集的分类任务上相比同等规模经典模型平均提升50%。

**[JPEG Processing Neural Operator for Backward-Compatible Coding](jpeg_processing_neural_operator_for_backward-compatible_coding.md)**

:   提出JPNeO，一个完全后向兼容JPEG格式的下一代编解码器，通过在编码和解码阶段分别引入神经算子(JENO和JDNO)以及可训练量化矩阵，显著提升JPEG重建质量（尤其是色度分量），同时保持低内存和少参数量的优势。

**[Boosting Multimodal Learning via Disentangled Gradient Learning](boosting_multimodal_learning_via_disentangled_gradient_learning.md)**

:   本文揭示了多模态学习中模态编码器和融合模块之间的优化冲突——融合模块会抑制回传到各模态编码器的梯度，导致即使是优势模态也比单模态模型表现差，并提出解耦梯度学习（DGL）框架通过截断融合模块到编码器的梯度并用独立的单模态损失替代来解决此问题。

**[Generalizable Non-Line-of-Sight Imaging with Learnable Physical Priors](generalizable_non-line-of-sight_imaging_with_learnable_physical_priors.md)**

:   提出Learnable Path Compensation (LPC)和Adaptive Phasor Field (APF)两个模块，分别解决NLOS成像中辐射强度衰减的材质依赖性问题和不同信噪比条件下的频域去噪问题，仅在合成数据上训练即可在多种真实数据集上实现SOTA泛化性能。
