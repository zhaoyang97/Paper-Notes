---
title: >-
  [论文解读] Establishing a Scale for Kullback–Leibler Divergence in Language Models Across Various Settings
description: >-
  [ACL 2026 Findings][模型压缩][KL散度] 本文利用对数似然向量将不同架构的语言模型嵌入统一空间，系统测量了预训练、模型规模、随机种子、量化、微调和层间等多种设置下的 KL 散度特征尺度，并发现预训练轨迹在对数似然空间中呈亚扩散行为——尽管权重空间持续漂移，模型输出分布早期即趋于稳定。
tags:
  - "ACL 2026 Findings"
  - "模型压缩"
  - "KL散度"
  - "语言模型"
  - "预训练轨迹"
  - "对数似然向量"
  - "异常扩散"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2026/model_compression/establishing_a_scale_for_kullback-leibler_divergence_in_language_models_across_v/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2026/model_compression/establishing_a_scale_for_kullback-leibler_divergence_in_language_models_across_v/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Establishing a Scale for Kullback–Leibler Divergence in Language Models Across Various Settings

**会议**: ACL 2026 Findings  
**arXiv**: [2505.15353](https://arxiv.org/abs/2505.15353)  
**代码**: [GitHub](https://github.com/shimo-lab/modelmap)  
**领域**: 模型分析 / 训练动力学  
**关键词**: KL散度, 语言模型, 预训练轨迹, 对数似然向量, 异常扩散  
**网页版**: [https://papernotes.org/ACL2026/model_compression/establishing_a_scale_for_kullback-leibler_divergence_in_language_models_across_v/](https://papernotes.org/ACL2026/model_compression/establishing_a_scale_for_kullback-leibler_divergence_in_language_models_across_v/)  

## 一句话总结

本文利用对数似然向量将不同架构的语言模型嵌入统一空间，系统测量了预训练、模型规模、随机种子、量化、微调和层间等多种设置下的 KL 散度特征尺度，并发现预训练轨迹在对数似然空间中呈亚扩散行为——尽管权重空间持续漂移，模型输出分布早期即趋于稳定。

## 研究背景与动机

**领域现状**：理解语言模型的学习动力学和中间层表示需要量化模型行为变化并跨模型比较。传统分析依赖权重参数，但权重的置换对称性和架构依赖性阻碍了不同学习方法或设计的模型之间的直接比较。

**现有痛点**：(1) 权重空间比较受限于置换对称性——不同排列的隐藏单元可对应相同函数；(2) 不同架构的模型无法在同一坐标系中比较；(3) 缺乏统一的度量尺度来判断 KL 散度在不同设置下的"大小"含义。

**核心矛盾**：我们需要一个与架构无关、可解释的统一度量来比较语言模型的行为差异，但现有方法要么依赖架构（权重空间），要么缺乏跨设置的参考尺度。

**本文目标**：建立 KL 散度在多种设置下的一致性尺度，为模型比较提供实用参考。

**切入角度**：基于 Oyama et al. (2025) 提出的对数似然向量框架，将其扩展到训练检查点、量化模型和中间层，在统一坐标系中分析。

**核心 idea**：对数似然向量定义了一个公共空间，其中欧几里得距离的平方近似 KL 散度，从而将模型比较转化为几何问题。通过系统测量，每种设置对应一个特征性的 KL 散度尺度。

## 方法详解

### 整体框架

将语言模型 $p$ 表示为其在预定义文本集上的对数似然向量 $\ell = (\log p(x_1), \ldots, \log p(x_N))^\top$。对对数似然矩阵进行双中心化得到 $Q$ 矩阵，使得 $2\text{KL}(p_i, p_j) \approx \|q_i - q_j\|^2 / N$。在此"模型地图"中系统测量各种设置下的 KL 散度。

### 关键设计

**1. 跨设置 KL 散度尺度建立：给"0.1 bits/byte 到底算大还是算小"一个可对照的标尺**

KL 散度本身是个抽象数字，孤立看根本不知道它意味着多大的行为差异——0.1 bits/byte 在两个相邻检查点之间可能已是显著变化，放到跨模型类型比较里却是微不足道的扰动，没有参照系就无法正确解读。本文用 Pile 语料库中 10,000 条文本作为统一文本集，把 KL 散度按平均文本长度归一化到 bits/byte，再系统测出六类设置各自的特征尺度：预训练后期连续检查点约 0.01–0.05、早期训练约 0.05–0.1、不同随机种子约 0.1、不同模型规模约 0.15–1.7、8-bit/4-bit 量化约 0.44/0.49、微调约 0.40 bits/byte。有了这把横跨两个数量级的标尺，任何一次测得的 KL 散度都能被放回光谱里判断"相当于哪一类变化"。

**2. 预训练轨迹扩散分析：发现权重一直在漂、但模型行为很早就定型了**

人们常默认权重还在变就代表模型还在学，但这未必成立。本文对 Pythia 系列（410M–6.9B，7 个随机种子）分别在权重空间和对数似然空间测扩散指数：权重空间呈标准布朗运动（扩散指数 $c_w \approx 1$），对数似然空间却呈强烈的亚扩散（$c_q \approx 0.2$）。两个指数的反差直接说明，模型的输出分布在训练早期就趋于稳定，此后尽管权重持续漂移，行为层面几乎不再移动。这把"权重收敛"和"行为收敛"明确剥离开——判断模型是否真正学完，该看输出分布而非权重变化。

**3. Hölder 正则性与几何折叠：从理论上解释权重的大变化为何只换来行为的小变化**

亚扩散现象需要一个机制层面的解释。本文把从权重到对数似然的映射 $f: W \mapsto q(W)$ 的有效 Hölder 指数算成 $\alpha = c_q/c_w \approx 0.2$，远低于 Lipschitz 连续性的 $\alpha = 1$，意味着这个映射有强烈的"折叠"效应：由于隐藏单元的置换对称性，大量不同的权重配置会被压到相同或相近的输出分布上。配套的有效分形维度也佐证了这点——权重侧 $D_w \approx 2$，对数似然侧却膨胀到 $D_q \approx 10$。正是这种几何折叠，让训练后期权重仍在游走、模型行为却基本钉死。

### 损失函数 / 训练策略

本文为分析工作，不涉及新的训练策略。使用 Pythia 系列公开预训练检查点（410M-6.9B），以及 Oyama et al. (2025) 分析的 1,018 个语言模型的子集。层间分析使用 logit lens 将每层子网络视为独立模型。

## 实验关键数据

### 主实验

| 设置 | KL 散度中位数 (bits/byte) |
|------|--------------------------|
| 预训练后期连续检查点 | 0.011 |
| 预训练早期连续检查点 | 0.067 |
| 不同随机种子（410M） | 0.12 |
| 不同模型规模 | 0.48 |
| 8-bit 量化 | 0.44 |
| 4-bit 量化 | 0.49 |
| 微调 | 0.40 |
| 同类型随机配对 | 0.95 |
| 跨类型随机配对 | 2.2 |
| 相邻层 | 3.0 |

### 消融实验

| 模型规模 | $c_w$ (权重扩散) | $c_q$ (似然扩散) | $\alpha$ (Hölder) |
|----------|-----------------|-----------------|------------------|
| 410M | 1.1 | 0.15 | 0.14 |
| 1B | 0.83 | 0.20 | 0.24 |
| 1.4B | 0.91 | 0.21 | 0.23 |
| 2.8B | 0.90 | 0.26 | 0.29 |
| 6.9B | 0.92 | 0.33 | 0.36 |

### 关键发现

- KL 散度在不同设置下跨越超过两个数量级（0.01 到 3.0 bits/byte），每种设置有特征性尺度
- 量化引起的 KL 散度在同一模型家族内方向和幅度高度一致（余弦相似度 0.91-0.98），表明量化是结构化扰动而非随机噪声
- 微调引起的变化（0.40）小于同类型模型间随机配对（0.95），远小于跨类型（2.2）
- $\alpha$ 随模型规模增大而增加，暗示更大模型的权重-行为映射更平滑

## 亮点与洞察

- "权重漂移但行为稳定"的发现对实践有重要启示——判断模型是否收敛应看输出分布而非权重变化
- 量化作为"结构化扰动"的发现解释了为何量化模型通常保持良好性能——扰动方向和幅度在同一模型家族内一致
- 通过 Hölder 正则性建立了权重空间和行为空间之间的定量联系，提供了理解深度学习中"过参数化"的新视角
- 对数似然向量框架的通用性令人印象深刻——能统一处理检查点、量化、微调、层间分析

## 局限与展望

- 仅使用 Pile 语料库中的 10,000 条文本，未检验跨领域文本集的影响
- 预训练轨迹分析仅限于 Pythia 系列，检查点间隔为 1k 步，更细粒度行为未知
- 层间分析使用 logit lens 在浅层存在噪声，tuned lens 可能改善但当前可用性有限
- Hölder 指数仅沿训练轨迹估计，非映射的全局性质表征

## 相关工作与启发

- **vs 权重空间分析**: 权重空间因置换对称性无法直接比较不同架构/方法的模型，对数似然空间克服了此限制
- **vs Kunin et al. (2024)**: 后者在权重空间发现异常扩散（$c_w \approx 1$），本文发现对数似然空间有更强的亚扩散（$c_q \approx 0.2$），且两者通过 Hölder 正则性定量关联
- **vs Oyama et al. (2025)**: 本文将其对数似然向量框架从完全训练模型扩展到检查点、量化和中间层

## 评分

- 新颖性: ⭐⭐⭐⭐ 将对数似然向量框架大幅扩展，亚扩散发现新颖，但核心框架基于前人工作
- 实验充分度: ⭐⭐⭐⭐ 覆盖六类设置、多种模型规模，分析细致，但模型家族覆盖有限
- 写作质量: ⭐⭐⭐⭐⭐ 数学严谨，可视化优秀，结论清晰可解读
- 价值: ⭐⭐⭐⭐ 为模型比较提供了实用的定量参考框架，亚扩散发现对理解训练动力学有深远意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] LightReasoner: Can Small Language Models Teach Large Language Models Reasoning?](lightreasoner_can_small_language_models_teach_large_language_models_reasoning.md)
- [\[NeurIPS 2025\] Order-Level Attention Similarity Across Language Models: A Latent Commonality](../../NeurIPS2025/model_compression/order-level_attention_similarity_across_language_models_a_latent_commonality.md)
- [\[ICML 2026\] Entropy-Aware On-Policy Distillation of Language Models](../../ICML2026/model_compression/entropy-aware_on-policy_distillation_of_language_models.md)
- [\[ACL 2026\] IntroLM: Introspective Language Models via Prefilling-Time Self-Evaluation](introlm_introspective_language_models_via_prefilling-time_self-evaluation.md)
- [\[ACL 2026\] Training-Free Test-Time Contrastive Learning for Large Language Models](training-free_test-time_contrastive_learning_for_large_language_models.md)

</div>

<!-- RELATED:END -->
