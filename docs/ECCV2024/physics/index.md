---
title: >-
  ECCV2024 物理/科学计算论文汇总 · 2篇论文解读
description: >-
  2篇ECCV2024的物理/科学计算方向论文解读，涵盖对抗鲁棒等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ECCV2024"
  - "物理/科学计算"
  - "论文解读"
  - "论文笔记"
  - "对抗鲁棒"
item_list:
  - u: "robust_fitting_on_a_gate_quantum_computer/"
    t: "Robust Fitting on a Gate Quantum Computer"
  - u: "pyra_parallel_yielding_re-activation_for_training-inference_efficient_task_adapt/"
    t: "PYRA: Parallel Yielding Re-Activation for Training-Inference Efficient Task Adaptation"
item_total: 2
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# ⚛️ 物理/科学计算

**🎞️ ECCV2024** · **2** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (23)](../../ICLR2027/physics/index.md) · [🤖 AAAI2027 (4)](../../AAAI2027/physics/index.md) · [🧠 NeurIPS2026 (12)](../../NeurIPS2026/physics/index.md) · [📷 CVPR2026 (16)](../../CVPR2026/physics/index.md) · [🔬 ICLR2026 (85)](../../ICLR2026/physics/index.md) · [🧪 ICML2026 (38)](../../ICML2026/physics/index.md)

**[Robust Fitting on a Gate Quantum Computer](robust_fitting_on_a_gate_quantum_computer.md)**

:   首次在真实门量子计算机（IonQ Aria）上实现鲁棒拟合：提出用于一维 $\ell_\infty$ 可行性检验的量子电路，填补了 Bernstein-Vazirani（BV）电路计算 Boolean influence 的关键空缺，并展示如何将一维 influence 累积到高维非线性模型（如基础矩阵估计）。

**[PYRA: Parallel Yielding Re-Activation for Training-Inference Efficient Task Adaptation](pyra_parallel_yielding_re-activation_for_training-inference_efficient_task_adapt.md)**

:   本文提出 PYRA，通过并行生成解耦的自适应调制权重并以 re-activation 策略调节待合并 token 的特征，实现了 Vision Transformer 在下游任务适配时同时兼顾训练效率（仅调 0.4% 参数）和推理效率（约 1.7-3.2 倍加速），性能与不压缩的 PEFT 方法持平甚至更优。
