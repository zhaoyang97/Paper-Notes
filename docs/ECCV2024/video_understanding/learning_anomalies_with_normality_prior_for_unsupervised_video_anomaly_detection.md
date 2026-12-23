---
title: >-
  [论文解读] Learning Anomalies with Normality Prior for Unsupervised Video Anomaly Detection
description: >-
  [ECCV 2024][视频理解][无监督视频异常检测] 本文提出一种基于正常性先验（视频首尾片段通常为正常事件）的无监督视频异常检测方法 LANP，通过正常性传播估计未标注片段的正常程度，再结合损失重加权策略减轻错误传播标签的负面影响，在 ShanghaiTech 和 UCF-Crime 上超越现有方法。
tags:
  - "ECCV 2024"
  - "视频理解"
  - "无监督视频异常检测"
  - "正常性先验"
  - "标签传播"
  - "损失重加权"
  - "伪标签"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/video_understanding/learning_anomalies_with_normality_prior_for_unsupervised_video_anomaly_detection/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/video_understanding/learning_anomalies_with_normality_prior_for_unsupervised_video_anomaly_detection/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Learning Anomalies with Normality Prior for Unsupervised Video Anomaly Detection

**会议**: ECCV 2024  
**代码**: [https://github.com/shyern/LANP-UVAD](https://github.com/shyern/LANP-UVAD)  
**领域**: 视频理解 / 异常检测  
**关键词**: 无监督视频异常检测, 正常性先验, 标签传播, 损失重加权, 伪标签  
**网页版**: [https://papernotes.org/ECCV2024/video_understanding/learning_anomalies_with_normality_prior_for_unsupervised_video_anomaly_detection/](https://papernotes.org/ECCV2024/video_understanding/learning_anomalies_with_normality_prior_for_unsupervised_video_anomaly_detection/)  

## 一句话总结

本文提出一种基于正常性先验（视频首尾片段通常为正常事件）的无监督视频异常检测方法 LANP，通过正常性传播估计未标注片段的正常程度，再结合损失重加权策略减轻错误传播标签的负面影响，在 ShanghaiTech 和 UCF-Crime 上超越现有方法。

## 研究背景与动机

**领域现状**：无监督视频异常检测（UVAD）旨在不使用任何标注的情况下检测视频中的异常事件。现有方法主要是纯数据驱动的，通过聚类、自编码器重建误差、或对比学习等方式识别偏离正常分布的模式。这些方法依赖于学到的特征表示和数据分布来区分正常与异常。

**现有痛点**：纯数据驱动方法过度依赖特征表示质量和数据分布，只能检测与正常事件差异显著的"显著异常"（如剧烈打斗），而对与正常事件差异不明显的"微妙异常"（如缓慢的尾随跟踪）容易漏检。更根本的是，在完全无监督设定下，模型缺乏关于"什么是正常"的先验知识锚点，学习信号非常微弱。

**核心矛盾**：无监督意味着没有任何标注可用，但完全从数据中自动学习正常/异常边界又极具挑战。现有方法忽略了视频数据本身蕴含的与数据无关（data-irrelevant）的先验知识——例如，监控视频的开头和结尾大概率是正常状态。

**本文目标** （1）如何在无标注条件下为模型提供可靠的正常性锚点？（2）如何将有限的先验知识扩展到整个视频的所有片段？（3）如何应对传播过程中不可避免的标签错误？

**切入角度**：作者提出一个简洁但有效的先验假设——视频的首尾片段大概率是正常事件。这个假设基于监控视频的统计特性（异常事件在时间序列中稀疏出现）。基于此先验，通过片段间关系进行正常性传播，将"已知正常"的信息扩散到未标注片段。

**核心 idea**：利用"视频首尾为正常事件"的先验知识，通过图传播将正常性估计扩展到全视频，再用损失重加权减轻传播误差对异常检测学习的影响。

## 方法详解

### 整体框架

LANP 框架由三个核心组件构成。首先，提出正常性先验假设，将视频首部和尾部片段视为正常样本，作为传播的种子。然后，构建视频片段关系图，通过正常性传播将种子标签扩散到所有未标注片段，估计每个片段的"正常程度"得分。最后，基于传播得到的伪标签，使用多实例学习（MIL）框架训练异常检测模型，并通过损失重加权策略减少传播错误标签对训练的负面影响。

### 关键设计

1. **正常性先验（Normality Prior）**:

    - 功能：为完全无监督的异常检测提供初始锚点
    - 核心思路：基于监控视频的统计规律，假设每段视频的前 $k$ 个和后 $k$ 个片段属于正常事件。虽然这个假设不是绝对正确的，但在大量视频中统计上成立——异常事件（如打斗、盗窃）通常发生在视频中间而非头尾。将这些片段标记为"正常"（正常性得分为1），其余片段标记为"未知"（得分为0），形成初始正常性分布 $\mathbf{y}^0$。
    - 设计动机：相比纯数据驱动方法从零开始学习信号，先验知识提供了强初始化。这个先验虽然简单粗糙，但足够在统计意义上改善学习起点，后续的传播和重加权机制可以纠正个别错误。

2. **正常性传播（Normality Propagation）**:

    - 功能：将首尾片段的正常性信息传播到整段视频的所有片段
    - 核心思路：首先用预训练的视频特征提取器得到每个片段的特征向量。然后构建片段间的相似度图，计算所有片段对之间的特征余弦相似度，得到亲和矩阵 $\mathbf{W}$。通过迭代标签传播算法：$\mathbf{y}^{(t+1)} = \alpha \mathbf{W} \mathbf{y}^{(t)} + (1-\alpha) \mathbf{y}^{0}$，正常性得分沿特征相似的片段传播扩散。传播收敛后，得到所有片段的正常性估计得分。正常性得分高的片段大概率正常，得分低的可能为异常候选。
    - 设计动机：基于"相似片段具有相同标签"的假设，特征相似的片段应该共享相近的正常性。标签传播是半监督学习中成熟的技术，在此场景中自然适用。参数 $\alpha$ 控制传播的扩散强度与初始先验的保留程度。

3. **损失重加权（Loss Re-weighting）**:

    - 功能：降低传播标签中可能错误的样本对训练的负面影响
    - 核心思路：传播后的正常性得分不完全可靠——某些真正的异常片段可能因与正常片段特征相似被错误传播为"正常"。为此，对每个片段的训练损失进行重加权：正常性得分置信度高（接近0或1）的样本赋予较大权重，置信度低（接近0.5）的样本赋予较小权重。具体权重通过得分到 0 或 1 的距离计算：$w_i = |y_i - 0.5| \cdot 2$。此外，设计互补的正/负样本损失，让模型同时从可靠的正常判断和异常判断中学习。
    - 设计动机：传播标签必然存在噪声，与其硬性信任所有传播结果，不如根据置信度灵活调整贡献。这类似于噪声标签学习中的样本加权策略，让模型在不确定的区域不过度拟合。

### 损失函数 / 训练策略

采用 MIL（多实例学习）框架。将正常性传播得分高于阈值的片段归入正常包（Positive Bag），低于阈值的归入异常包（Negative Bag）。MIL 损失为加权的分类损失：$\mathcal{L} = \sum_i w_i \cdot \ell(f(x_i), \hat{y}_i)$，其中 $w_i$ 是基于传播置信度的权重，$\hat{y}_i$ 是传播得到的伪标签。附加时序平滑正则化 $\mathcal{L}_{smooth}$，鼓励相邻片段的异常得分变化平缓。

## 实验关键数据

### 主实验

| 数据集 | 指标 | LANP | GCL (CVPR'22) | EVAL (ICCV'23) | 提升 |
|--------|------|------|---------------|----------------|------|
| ShanghaiTech | AUC(%) | 79.13 | 71.04 | 74.80 | +4.33 |
| UCF-Crime | AUC(%) | 75.56 | 71.04 | 72.16 | +3.40 |

### 消融实验

| 配置 | ShanghaiTech AUC | 说明 |
|------|-----------------|------|
| Full model (LANP) | 79.13 | 完整方法 |
| w/o 正常性先验 | 71.82 | 去掉先验后退化为纯数据驱动，掉7.3% |
| w/o 正常性传播 | 74.35 | 仅用首尾标签不传播，掉4.8% |
| w/o 损失重加权 | 76.91 | 不做权重调整，掉2.2% |
| 固定传播步数=1 | 76.02 | 传播不充分，掉3.1% |

### 关键发现
- 正常性先验贡献最大（去掉后掉7.3% AUC），说明与数据无关的先验知识对无监督异常检测至关重要
- 传播步数对性能影响显著，过少传播不充分，过多传播则噪声累积导致下降
- 损失重加权虽然单独贡献较小（+2.2%），但与传播配合时效果显著，说明它是传播的关键补充
- 在微妙异常场景（如轻微肢体冲突）上的提升尤为明显，证实了方法对非显著异常的检测能力

## 亮点与洞察
- **正常性先验假设虽简单但非常有效**——"视频首尾大概率正常"这种常识性先验，在完全无监督的设定下提供了极有价值的锚点。这种思路启发我们在其他无监督任务中也寻找类似的领域先验。
- **标签传播在视频异常检测中的应用很巧妙**——将半监督学习的经典算法（标签传播）创造性地用于无监督场景，通过先验假设"制造"少量初始标签再传播，是一种跨范式的有效组合。
- 损失重加权机制与传播的互补设计值得学习，在任何涉及伪标签质量的场景中（半监督、自训练）都可以借鉴这种"先传播再降噪"的两阶段策略。

## 局限与展望
- 正常性先验假设在某些场景下不成立——如视频开头就是异常事件（紧急事件录像），此时先验引入错误
- 正常性传播依赖片段间特征相似度的质量，如果预训练特征无法区分正常和异常的微妙差异，传播效果受限
- 方法对超参数敏感：首尾片段数 $k$、传播扩散因子 $\alpha$、重加权阈值等需要精心调参
- 未与大模型方法结合——CLIP 等模型可能提供更好的语义级异常先验，结合本文的传播策略有潜力

## 相关工作与启发
- **vs RTFM**: RTFM 假设有异常视频级标签（弱监督），本文完全无监督。在无标注条件下接近弱监督水平是一大突破
- **vs GCL**: GCL 也做无监督异常检测，但通过图对比学习纯数据驱动地区分正常/异常特征；LANP 引入先验知识提供更强信号，互补性较强
- **vs EVAL**: EVAL 通过证据学习处理不确定性，LANP 通过传播估计正常性。两者的不确定性建模思路可以融合

## 评分
- 新颖性: ⭐⭐⭐⭐ 正常性先验假设简洁新颖，将标签传播创造性地用于无监督场景
- 实验充分度: ⭐⭐⭐⭐ 在两个标准benchmark上验证，消融实验完整
- 写作质量: ⭐⭐⭐⭐ 动机论证清晰，先验假设的合理性分析充分
- 价值: ⭐⭐⭐⭐ 为无监督异常检测提供了全新的"先验+传播"范式，有广泛启发性

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] Interleaving One-Class and Weakly-Supervised Models with Adaptive Thresholding for Unsupervised Video Anomaly Detection](interleaving_one-class_and_weakly-supervised_models_with_adaptive_thresholding_f.md)
- [\[ECCV 2024\] Bayesian Evidential Deep Learning for Online Action Detection](bayesian_evidential_deep_learning_for_online_action_detection.md)
- [\[ECCV 2024\] Motion-prior Contrast Maximization for Dense Continuous-Time Motion Estimation](motion-prior_contrast_maximization_for_dense_continuous-time_motion_estimation.md)
- [\[AAAI 2026\] Learning to Tell Apart: Weakly Supervised Video Anomaly Detection via Disentangled Semantic Alignment](../../AAAI2026/video_understanding/learning_to_tell_apart_weakly_supervised_video_anomaly_detection_via_disentangle.md)
- [\[CVPR 2026\] Fine-VAD: Towards Fine-Grained Video Anomaly Detection via Progressive Cross-Granularity Learning](../../CVPR2026/video_understanding/fine-vad_towards_fine-grained_video_anomaly_detection_via_progressive_cross-gran.md)

</div>

<!-- RELATED:END -->
