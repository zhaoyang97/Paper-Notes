---
title: >-
  [论文解读] Weed Out, Then Harvest: Dual Low-Rank Adaptation is an Effective Noisy Label Detector for Noise-Robust Learning
description: >-
  [ACL 2025][目标检测][noisy label learning] 提出Delora框架，通过引入clean LoRA和noisy LoRA双模块构建噪声标签检测器，将样本选择与模型训练解耦，打破传统"小损失"方法中样本选择与训练互相影响的恶性循环。 领域现状： PEFT（特别是LoRA）已成为LLM下游任务适配的…
tags:
  - "ACL 2025"
  - "目标检测"
  - "noisy label learning"
  - "LoRA"
  - "sample selection"
  - "parameter-efficient fine-tuning"
  - "LLM fine-tuning"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/object_detection/weed_out_then_harvest_dual_low-rank_adaptation_is_an_effective_noisy_label_detec/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/object_detection/weed_out_then_harvest_dual_low-rank_adaptation_is_an_effective_noisy_label_detec/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Weed Out, Then Harvest: Dual Low-Rank Adaptation is an Effective Noisy Label Detector for Noise-Robust Learning

**会议**: ACL 2025  
**arXiv**: [2510.10208](https://arxiv.org/abs/2510.10208)  
**代码**: 无（论文未提供公开链接）  
**领域**: 噪声标签学习/参数高效微调  
**关键词**: noisy label learning, LoRA, sample selection, parameter-efficient fine-tuning, LLM fine-tuning  
**网页版**: [https://papernotes.org/ACL2025/object_detection/weed_out_then_harvest_dual_low-rank_adaptation_is_an_effective_noisy_label_detec/](https://papernotes.org/ACL2025/object_detection/weed_out_then_harvest_dual_low-rank_adaptation_is_an_effective_noisy_label_detec/)  

## 一句话总结
提出Delora框架，通过引入clean LoRA和noisy LoRA双模块构建噪声标签检测器，将样本选择与模型训练解耦，打破传统"小损失"方法中样本选择与训练互相影响的恶性循环。

## 研究背景与动机
**领域现状**: PEFT（特别是LoRA）已成为LLM下游任务适配的主流方法，但实际场景中训练数据常含噪声标签（noisy labels），现有方法对此关注不足。

**现有痛点**: 主流LNL方法基于"小损失"策略用训练损失选择干净样本，但选出的样本又影响后续训练的损失计算，形成恶性循环（catch-22）——准确的样本选择需要好的泛化能力，而好的泛化能力又需要准确的样本选择。

**核心矛盾**: 样本选择依赖正在训练的模型（in-training model），导致选择偏差随训练累积放大，特别在高噪声场景下表现退化严重。

**本文目标**: 将噪声标签检测（样本选择）与分类模型训练完全解耦，避免恶性循环。

**切入角度**: 利用PEFT模块的有限容量特性，设计双LoRA分别记忆干净和噪声样本。

**核心 idea**: 用两个LoRA分别吸收干净数据和噪声数据的记忆，以此构建可学习的噪声标签检测阈值。

## 方法详解

### 整体框架
两阶段框架：
- **Stage 1（噪声标签检测）**: 用dual LoRA（clean LoRA + noisy LoRA）构建噪声标签检测器，完成样本选择
- **Stage 2（分类模型训练）**: 用选出的干净样本+重标注的噪声样本训练分类器

### 关键设计
1. **Dual LoRA检测器**: 引入clean LoRA (Δw_c) 记忆干净样本、noisy LoRA (Δw_n) 记忆噪声样本。对样本x_i，如果其在clean LoRA上的交叉熵 < noisy LoRA上的交叉熵（可学习阈值φ_i），则判定为干净样本。
2. **动态正则化约束**: 基于deep network的记忆效应（先记忆干净样本后记忆噪声样本），设计时间相关的正则化：τ₁(t) = t^{h₁}（递增，逐步约束clean LoRA更新防止记忆噪声）、τ₂(t) = t^{-h₂}（递减，逐步放松noisy LoRA约束使其吸收噪声）。
3. **检测器优化**: 将阈值比较转化为二分类问题——clean概率p_i^c通过softmax归一化两个LoRA的CE值得到。正样本用GPT-4o生成伪标签与原标签匹配的样本，负样本通过随机翻转标签构造。
4. **噪声样本再利用**: Stage 2中不丢弃噪声样本，而是用干净样本作为demonstration让GPT-4o重标注噪声样本，再用robust loss训练。

### 损失函数 / 训练策略
- Warm-up阶段: L_warm = L_ce + L_LoRA
- 正式训练: L = L_ce + L_LoRA + L_Detector
- L_ce: 标准交叉熵（联合两个LoRA）
- L_LoRA: 动态正则化约束两个LoRA的参数变化幅度
- L_Detector: 基于正负样本对检测器做negative log-likelihood优化

## 实验关键数据

### 噪声标签检测性能（Precision/Recall %）

| 数据集 | 方法 | 20%S (P/R) | 40%S (P/R) | 20%A (P/R) | 40%A (P/R) |
|--------|------|------------|------------|------------|------------|
| Trec | LLMs-detection | 70.4/70.3 | 70.2/70.2 | 70.0/70.0 | 69.0/68.8 |
| Trec | Small-loss | 81.2/88.6 | 60.2/87.8 | 81.5/74.0 | 59.4/96.2 |
| Trec | **Delora** | **99.5/95.3** | **99.3/96.4** | **99.2/98.1** | **99.1/97.3** |
| SST-2 | **Delora** | **100.0/89.1** | **100.0/86.3** | **100.0/88.6** | **99.8/86.8** |

### 文本分类准确率（%）— 合成噪声

| 模型 | Trec 20%S | Trec 40%S | SST-5 20%S | SST-5 40%A |
|------|-----------|-----------|------------|------------|
| Base (Clean) | 98.60 | - | 58.05 | - |
| Base (Noisy) | 95.20 | 90.20 | 54.08 | 47.70 |
| NoiseAL | 97.30 | 96.54 | 55.00 | 48.12 |
| **Delora** | **98.46** | **97.60** | **57.39** | **55.39** |

### 关键发现
- Delora在所有噪声设置下检测精度大幅领先：Trec上precision普遍>99%，远超small-loss的60-81%
- 在40%高噪声率下优势更明显，small-loss的precision降至~60%而Delora保持>99%
- 分类准确率接近用clean data上界训练的效果（Trec: 98.46 vs 98.60）
- 在真实世界噪声数据集（Hausa 50.37%噪声率、Yorùbá 33.28%噪声率）上也明显优于所有baseline

## 亮点与洞察
- **解耦思想优雅**: 将样本选择和模型训练分开是解决恶性循环的根本方案，思路清晰
- **可学习阈值**: 用noisy LoRA的预测作为样本级动态阈值，比手动设置全局阈值更实用灵活
- **记忆效应的巧妙利用**: 通过动态正则化控制两个LoRA的学习节奏，自然地实现了干净/噪声样本的分离记忆
- **噪声样本再利用**: 不丢弃噪声样本而是重标注后使用，最大化了数据效用

## 局限与展望
- Stage 1中需要调用GPT-4o生成伪标签构造正样本集，引入了对外部API的依赖和额外开销
- 动态正则化中h₁、h₂仍需手动调参
- 目前仅验证在NLP文本分类任务上，未扩展到其他模态或任务类型
- 论文未讨论当噪声率极高（>60%）时方法的鲁棒性边界

## 相关工作与启发
- 与Kim et al. (2024) CleaR方法对比：CleaR也用LoRA处理噪声但仍依赖in-training模型的loss，Delora通过解耦彻底解决了该问题
- 灵感来源于Liu et al. (2024)用两个LoRA分解图像的subject和style，巧妙迁移到了NLP的噪声分离场景
- 启发：PEFT模块的有限容量既是限制也是优势——可以被用来控制和分离不同类型数据的记忆

## 评分
⭐⭐⭐⭐ (4/5)
- **新颖性**: ⭐⭐⭐⭐ — 解耦思想+dual LoRA检测器设计新颖实用
- **实验充分度**: ⭐⭐⭐⭐⭐ — 合成噪声+真实噪声、多种噪声类型和比例、检测+分类双维度评估
- **写作质量**: ⭐⭐⭐⭐ — 动机阐述清晰，方法描述到位
- **价值**: ⭐⭐⭐⭐ — 为噪声标签学习提供了新范式，对LLM实际部署中的数据质量问题有现实意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] EW-DETR: Evolving World Object Detection via Incremental Low-Rank DEtection TRansformer](../../CVPR2026/object_detection/ew-detr_evolving_world_object_detection_via_incremental_low-rank_detection_trans.md)
- [\[CVPR 2025\] Generalized Diffusion Detector: Mining Robust Features from Diffusion Models for Domain-Generalized Detection](../../CVPR2025/object_detection/generalized_diffusion_detector_mining_robust_features_from_diffusion_models_for_.md)
- [\[NeurIPS 2025\] Semi-supervised Graph Anomaly Detection via Robust Homophily Learning](../../NeurIPS2025/object_detection/semi-supervised_graph_anomaly_detection_via_robust_homophily_learning.md)
- [\[CVPR 2026\] FSLoRA: Harmonizing Detection and Re-Identification via Freq-Spatial Low-Rank Adapter for One-Stage Person Search](../../CVPR2026/object_detection/fslora_harmonizing_detection_and_re-identification_via_freq-spatial_low-rank_ada.md)
- [\[CVPR 2026\] CD-Buffer: Complementary Dual-Buffer Framework for Test-Time Adaptation in Adverse Weather Object Detection](../../CVPR2026/object_detection/cd-buffer_complementary_dual-buffer_framework_for_test-time_adaptation_in_advers.md)

</div>

<!-- RELATED:END -->
