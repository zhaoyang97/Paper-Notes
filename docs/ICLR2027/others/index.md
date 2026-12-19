---
title: >-
  ICLR2027 其他论文汇总 · 3篇论文解读
description: >-
  3篇ICLR2027的其他方向论文解读，涵盖推理等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "其他"
  - "论文解读"
  - "论文笔记"
  - "推理"
item_list:
  - u: "not_every_correction_helps_gain-guided_continual_test-time_adaptation/"
    t: "Not Every Correction Helps: Gain-Guided Continual Test-Time Adaptation"
  - u: "reasoning_with_neural_cellular_automata/"
    t: "Reasoning with Neural Cellular Automata"
  - u: "revisiting_tabular_deep_regression_objectives_and_the_limits_of_global_early_sto/"
    t: "Revisiting Tabular Deep Regression: Objectives and the Limits of Global Early Stopping"
item_total: 3
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 📂 其他

**🔬 ICLR2027** · **3** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (4)](../../AAAI2027/others/index.md) · [🧠 NeurIPS2026 (81)](../../NeurIPS2026/others/index.md) · [💬 EMNLP2026 (6)](../../EMNLP2026/others/index.md) · [🎞️ ECCV2026 (68)](../../ECCV2026/others/index.md) · [📷 CVPR2026 (125)](../../CVPR2026/others/index.md) · [🔬 ICLR2026 (121)](../../ICLR2026/others/index.md)

**[Not Every Correction Helps: Gain-Guided Continual Test-Time Adaptation](not_every_correction_helps_gain-guided_continual_test-time_adaptation.md)**

:   本文提出无反向传播的持续测试时自适应框架 GAIN（Gain-Aware INtervention），遵循「历史提出修正、增益决定采纳」的原则，通过源锚定高斯后验预测评估历史修正的相对增益并沿连续证据路径自适应调节干预强度，在 ImageNet-C 上取得 61.9% 准确率与 6.0% ECE（接近源模型校准），同时推理速度达 CoTTA 的 15.9 倍。

**[Reasoning with Neural Cellular Automata](reasoning_with_neural_cellular_automata.md)**

:   本文系统验证了仅依赖 3×3 局部感知与异步更新的神经细胞自动机（NCA）无需全局注意力即可完成迷宫寻路、困难数独、ARC-AGI-1 及纯像素视觉数独等复杂多步推理，并通过样本回放、随机扰动与三维测试时扩展实现显著的分布外泛化与自修复能力。

**[Revisiting Tabular Deep Regression: Objectives and the Limits of Global Early Stopping](revisiting_tabular_deep_regression_objectives_and_the_limits_of_global_early_sto.md)**

:   本文在 41 个表格回归数据集上系统重评了 18 种回归目标函数，发现分位数损失跨骨干网络最稳定地优于精调 MSE，并揭示异方差数据下不同噪声区域的最佳停止轮次冲突限制了全局早停，进而提出带输入相关平滑的自适应分位数回归目标 AdaQR 以缓解该冲突。
