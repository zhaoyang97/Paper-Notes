---
title: >-
  [论文解读] Distilling Cross-Modal Knowledge via Feature Disentanglement
description: >-
  [AAAI 2026][模型压缩][跨模态蒸馏] 提出频域解耦跨模态知识蒸馏（FD-CMKD），通过傅里叶变换将特征分解为低频（模态共享语义）和高频（模态特有细节）分量，分别施加强一致性 MSE 和弱一致性 logMSE 损失，并引入尺度标准化与共享分类器对齐特征空间，在音频-视觉、图像-文本、语义分割等多个跨模态场景全面超越现有蒸馏方法。
tags:
  - "AAAI 2026"
  - "模型压缩"
  - "跨模态蒸馏"
  - "频域特征解耦"
  - "知识迁移"
  - "尺度一致性"
  - "共享分类器对齐"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/model_compression/distilling_cross-modal_knowledge_via_feature_disentanglement/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/model_compression/distilling_cross-modal_knowledge_via_feature_disentanglement/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Distilling Cross-Modal Knowledge via Feature Disentanglement

**会议**: AAAI 2026  
**arXiv**: [2511.19887](https://arxiv.org/abs/2511.19887)  
**代码**: [GitHub](https://github.com/Johumliu/FD-CMKD)  
**领域**: 模型压缩 / 跨模态知识蒸馏  
**关键词**: 跨模态蒸馏, 频域特征解耦, 知识迁移, 尺度一致性, 共享分类器对齐  
**网页版**: [https://papernotes.org/AAAI2026/model_compression/distilling_cross-modal_knowledge_via_feature_disentanglement/](https://papernotes.org/AAAI2026/model_compression/distilling_cross-modal_knowledge_via_feature_disentanglement/)  

## 一句话总结

提出频域解耦跨模态知识蒸馏（FD-CMKD），通过傅里叶变换将特征分解为低频（模态共享语义）和高频（模态特有细节）分量，分别施加强一致性 MSE 和弱一致性 logMSE 损失，并引入尺度标准化与共享分类器对齐特征空间，在音频-视觉、图像-文本、语义分割等多个跨模态场景全面超越现有蒸馏方法。

## 研究背景与动机

**知识蒸馏已在单模态场景广泛成功**：KD 利用大 teacher 指导小 student，在图像分类、目标检测等单模态任务上效果显著，但直接迁移到跨模态场景效果大打折扣。

**跨模态场景需求日益增长**：现实应用涉及视觉、语言、音频等多模态数据，需要从一个模态的 teacher 向另一个模态的 student 传递知识（如视觉→音频、文本→视觉）。

**核心瓶颈：表征不一致性**：不同模态的特征同时编码了模态共享的语义信息（"what"）和模态特有的细节特征（"how"），直接用统一的强对齐损失会产生"表征冲突"，迫使 student 扭曲其原生模态的表达能力。

**现有跨模态蒸馏方法的局限**：C2KD 等方法主要关注 logit 级蒸馏，忽略了中间特征中更丰富的模态细节和语义信息；且对 soft label 不对齐的困难样本处理不足，通常只适用于特定场景或单向蒸馏。

**频域分析提供关键洞察**：作者发现对特征做傅里叶变换后，低频分量在不同模态间余弦相似度高达 0.85-0.91，而高频分量相似度接近 0（甚至为负），说明低频承载模态共享语义、高频承载模态特有信息。

**差异化蒸馏策略的必要性**：既然两类信息性质截然不同，就不应"一刀切"地对齐，而应对低频施加强一致性约束、对高频施加弱一致性约束，同时解决模态间特征尺度差异问题。

## 方法详解

### 整体框架

FD-CMKD 框架包含四个核心模块：（1）频域特征解耦，将 teacher 和 student 的特征分别分解为低频和高频分量；（2）差异化频域蒸馏，对两类分量施加不同损失；（3）尺度一致性对齐，通过特征标准化消除模态间数值尺度差异；（4）共享分类器对齐，在同一决策空间内进一步缩小模态分布差异。

### 关键设计

#### 1. 频域特征解耦（Frequency-Decoupled Distillation）

- **功能**：将原始特征 $\mathbf{X}^m \in \mathbb{R}^D$ 通过 DFT 转换到频域，用二值掩码滤波器分离为低频 $\mathbf{X}_{\text{low}}^m$ 和高频 $\mathbf{X}_{\text{high}}^m$，再通过 IDFT 变换回时空域。
- **核心思路**：$\mathbf{X}_f^m = \text{DFT}(\mathbf{X}^m)$，低通滤波器 $\mathbf{M}_{\text{low}}$ 保留前一半频率分量，高通滤波器 $\mathbf{M}_{\text{high}}$ 保留后一半，$\mathbf{X}_{\text{low}}^m = \text{IDFT}(\mathbf{X}_f^m \cdot \mathbf{M}_{\text{low}})$。
- **设计动机**：实验验证低频特征跨模态余弦相似度在 CREMA-D 上为 0.91、AVE 上为 0.85，远高于原始特征（0.84/0.74），而高频接近 0，证明频域自然对应语义-细节层级。

#### 2. 差异化蒸馏损失

- **功能**：对低频特征用 MSE 实现强一致性，对高频特征用 logMSE 实现弱一致性。
- **核心思路**：低频损失 $\mathcal{L}_{\text{low}} = \frac{1}{ND}\|\mathbf{X}_{\text{low}}^a - \mathbf{X}_{\text{low}}^b\|^2$；高频损失 $\mathcal{L}_{\text{high}} = \frac{1}{ND}\|\sigma(\mathbf{X}_{\text{high}}^a) - \sigma(\mathbf{X}_{\text{high}}^b)\|^2$，其中 $\sigma(x) = \text{sign}(x) \cdot \log(1+|x|)$ 对大差值梯度进行压缩。
- **设计动机**：高频特征含噪声和模态特有信息，MSE 对大误差梯度线性增长会导致过拟合噪声；logMSE 在差值较大时梯度趋于平缓，允许高频信息"松弛对齐"而非强制一致。

#### 3. 尺度一致性对齐（Scale Consistency Loss）

- **功能**：对特征先做均值减除、再做 L2 归一化，即 $\text{Std}(\mathbf{X}) = \frac{\mathbf{X} - \bar{\mathbf{X}}}{\|\mathbf{X} - \bar{\mathbf{X}}\|_2}$，消除模态间数值范围差异。
- **核心思路**：均值减除可直接通过频域 DC 滤波器实现，与频域解耦无缝集成。蒸馏损失变为 $\mathcal{L}_{\text{low}} = \frac{1}{ND}\|\text{Std}(\mathbf{X}_{\text{low}}^a) - \text{Std}(\mathbf{X}_{\text{low}}^b)\|^2$。
- **设计动机**：可视化发现音频模态特征均值显著高于视觉模态，直接 MSE 会迫使 student 特征偏移到 teacher 的均值，破坏原有分布。标准化后模型聚焦于内在判别性特征。

#### 4. 共享分类器对齐（Feature Space Alignment）

- **功能**：设计高频/低频两个共享分类器 $\Phi_h$ 和 $\Phi_l$，将 teacher 和 student 的特征都送入同一分类器，用交叉熵损失对齐决策边界。
- **核心思路**：$\mathcal{L}_{\text{align}} = \text{CE}(\Phi_h(\mathbf{X}_{\text{high}}^a), y) + \text{CE}(\Phi_h(\mathbf{X}_{\text{high}}^b), y) + \text{CE}(\Phi_l(\mathbf{X}_{\text{low}}^a), y) + \text{CE}(\Phi_l(\mathbf{X}_{\text{low}}^b), y)$。
- **设计动机**：仅靠尺度对齐不够，不同模态的分布形状和类别边界仍可能不同。共享分类器强制两个模态的特征在同一决策空间可比较，从语义层面缩小分布差异。

#### 5. 总损失函数

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{task}} + \mathcal{L}_{\text{align}} + \lambda_1 \mathcal{L}_{\text{low}} + \lambda_2 \mathcal{L}_{\text{high}}$$

其中 $\mathcal{L}_{\text{task}}$ 是 student 自身的分类交叉熵损失，$\lambda_1$、$\lambda_2$ 为频率蒸馏损失权重。

## 实验关键数据

### 表1：跨模态分类任务（Top-1 Accuracy %）

| 方法 | 类别 | CREMA-D A | CREMA-D V | AVE A | AVE V | VGGSound A | VGGSound V | CrisisMMD T | CrisisMMD V |
|------|------|-----------|-----------|-------|-------|------------|------------|-------------|-------------|
| w/o KD | Uni | 62.4 | 66.8 | 63.7 | 38.8 | 68.9 | 44.9 | 77.4 | 70.2 |
| Logit | Logit | 61.7 | 62.6 | 60.0 | 39.1 | 65.7 | 45.4 | 78.5 | 70.5 |
| DIST | Logit | 62.2 | 64.0 | 62.4 | 40.3 | 66.4 | 45.5 | 78.3 | 71.3 |
| DKD | Logit | 61.0 | 61.4 | 60.5 | 38.1 | 64.4 | 44.5 | 79.0 | 70.7 |
| Feat | Feature | 60.9 | 64.3 | 58.7 | 39.6 | 67.7 | 45.5 | 77.7 | 70.8 |
| PKD | Feature | 60.4 | 64.8 | 58.0 | 41.0 | 62.9 | 46.9 | 77.5 | 70.9 |
| C2KD | Cross | 57.5 | 59.8 | 62.7 | 39.3 | 67.0 | 47.9 | 77.9 | 71.4 |
| **Ours** | **Cross** | **64.1** | **71.0** | **64.9** | **47.8** | **70.0** | **48.1** | **79.1** | **72.7** |

### 表2：消融实验（CREMA-D / AVE Accuracy %）

| Freq | Align | Scale | LogMSE | CREMA-D A | CREMA-D V | AVE A | AVE V |
|------|-------|-------|--------|-----------|-----------|-------|-------|
| | | | | 60.9 | 64.3 | 58.7 | 39.6 |
| ✓ | | | | 60.8 | 68.7 | 61.0 | 43.3 |
| | ✓ | | | 60.9 | 67.9 | 63.2 | 41.3 |
| ✓ | ✓ | | | 61.8 | 68.7 | 62.4 | 45.8 |
| ✓ | | ✓ | | 62.2 | 70.0 | 62.4 | 44.8 |
| ✓ | ✓ | ✓ | | 62.2 | 70.6 | 62.4 | 46.0 |
| ✓ | ✓ | ✓ | ✓ | **64.1** | **71.0** | **64.9** | **47.8** |

### 表3：语义分割任务（NYU-Depth V2, mIoU %）

| 方法 | Depth | RGB |
|------|-------|-----|
| Uni | 30.9 | 34.1 |
| DIST | 32.3 | 34.9 |
| DKD | 32.5 | 35.3 |
| C2KD | 31.8 | 34.8 |
| **Ours** | **33.2** | **36.9** |
| CIRKDv2 | 33.1 | 36.4 |
| CIRKDv2+Ours | **35.1** | **37.9** |

## 关键发现

1. **频域解耦的有效性**：低频特征跨模态余弦相似度（0.85-0.91）远高于原始特征（0.74-0.84），高频接近 0，验证了频域自然对应语义-细节分层的假设。
2. **双向蒸馏稳定性**：在 CrisisMMD 上，DKD 擅长文本但不擅长视觉，AFD 反之；FD-CMKD 在两个方向均稳定提升（T: 79.1%, V: 72.7%）。
3. **弱模态→强模态也有效**：在 CREMA-D V、AVE A、VGGSound A 上，多数方法不如无蒸馏基线，而本方法始终正向提升。
4. **MSE vs logMSE 的匹配验证**：消融证实低频用 MSE + 高频用 logMSE 是最优组合（CREMA-D V: 71.0%），全 MSE 降至 70.5%，全 logMSE 降至 68.0%。
5. **频率阈值 1/2 最优**：1/4 和 1/3 阈值均不如 1/2，说明简单的等分方案已足够有效。
6. **与任务特定方法可叠加**：在 NYU-Depth V2 上，CIRKDv2+Ours 达到 35.1/37.9 mIoU，超过各自单独使用，说明频域解耦是正交互补的模块。

## 亮点与洞察

- **频域视角的新颖性**：首次系统性地利用傅里叶变换将跨模态特征解耦为模态共享与模态特有分量，理论直觉清晰且实验验证充分。
- **损失函数设计精妙**：logMSE 的设计抓住了高频噪声梯度爆炸的问题，与 MSE 形成"强-弱"互补搭配。
- **全面且公平的实验**：覆盖音频-视觉（CREMA-D/AVE/VGGSound）、图像-文本（CrisisMMD）、语义分割（NYU-Depth V2）三类场景，使用 ResNet/BERT/MobileNet/DeepLabV3+ 多种架构。
- **t-SNE 可视化说服力强**：传统 Feat KD 导致模态特征过度重叠（丧失模态特有信息），本方法保持两个模态特征清晰分离同时共享语义结构。
- **尺度标准化与 DC 滤波器的巧妙统一**：均值减除等价于频域 DC 分量去除，将尺度对齐自然嵌入频域解耦流程。

## 局限与展望

1. **频率阈值固定为 1/2**：当前使用固定二值掩码，不同数据集/模态对可能需要不同阈值，作者也提到未来可探索自适应可学习阈值。
2. **仅验证了分类和分割任务**：未在检测、生成、检索等更多下游任务上验证泛化性。
3. **Backbone 规模有限**：最大网络为 ResNet-18 和 BERT-base，未验证在大模型（如 ViT-L、LLaMA）上的表现。
4. **共享分类器在分割任务未使用**：作者承认语义分割任务因像素级分类特性未采用共享分类器模块，说明该组件的通用性有限。
5. **未探索多模态（>2）场景**：当前仅验证双模态对，三模态及以上的解耦策略有待研究。
6. **频域操作开销**：DFT/IDFT 虽然理论轻量，但未报告额外计算开销和训练时间对比。

## 相关工作与启发

- **C2KD (AAAI 2024)**：首个系统性跨模态蒸馏框架，提出双向蒸馏和动态选择，但仅关注 logit 级别，忽略了中间特征。FD-CMKD 在特征级别弥补了这一不足。
- **FreeKD**：在密集预测任务中使用频率信息进行视觉特征蒸馏，但限于单模态。本文将频域思想拓展到跨模态场景。
- **MFH (Modality Focusing Hypothesis)**：理论分析指出模态共享判别性特征是 CMKD 的关键，为本文的低频=模态共享假设提供了理论基础。
- **启发**：频域解耦思路可推广到更多跨模态任务（如 VLM 蒸馏中将视觉 token 分解），logMSE 损失也可用于其他需要"软对齐"的场景。

## 评分

- 新颖性: ⭐⭐⭐⭐ 频域解耦 + 差异化损失的组合有新意，核心洞察（低频=共享/高频=特有）直觉清晰
- 实验充分度: ⭐⭐⭐⭐⭐ 5 个数据集、3 类任务、详细消融和可视化，覆盖双向蒸馏和多架构
- 写作质量: ⭐⭐⭐⭐ 逻辑清晰，从观察→假设→验证→设计的推导链完整
- 价值: ⭐⭐⭐⭐ 方法通用且可与其他方法叠加，频域解耦是正交增强模块

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] Asymmetric Cross-Modal Knowledge Distillation: Bridging Modalities with Weak Semantic Consistency](asymmetric_cross-modal_knowledge_distillation_bridging_modalities_with_weak_sema.md)
- [\[ACL 2025\] Graph-guided Cross-composition Feature Disentanglement for Compositional Zero-shot Learning](../../ACL2025/model_compression/graph-guided_cross-composition_feature_disentanglement_for_compositional_zero-sh.md)
- [\[CVPR 2026\] Distilling Balanced Knowledge from a Biased Teacher](../../CVPR2026/model_compression/distilling_balanced_knowledge_from_a_biased_teacher.md)
- [\[AAAI 2026\] CTPD: Cross Tokenizer Preference Distillation](ctpd_cross_tokenizer_preference_distillation.md)
- [\[AAAI 2026\] Distillation Dynamics: Towards Understanding Feature-Based Distillation in Vision Transformers](distillation_dynamics_towards_understanding_feature-based_di.md)

</div>

<!-- RELATED:END -->
