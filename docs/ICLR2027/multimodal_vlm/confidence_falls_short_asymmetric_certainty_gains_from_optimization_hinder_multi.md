---
title: >-
  [论文解读] Confidence Falls Short: Asymmetric Certainty Gains from Optimization Hinder Multimodal Classification
description: >-
  [ICLR 2027][多模态VLM][多模态分类] 本文揭示了多模态分类中因单模态固有歧义导致的「优化-确定性解耦」现象，并提出基于非线性稀疏度监控的最大置信度正则化方法 MaxCR，通过分别抑制强模态与激励弱模态的 Top-1 置信度，在六个主流多模态基准上实现了领先的分类精度与更优的置信度校准。
tags:
  - "ICLR 2027"
  - "多模态VLM"
  - "多模态分类"
  - "模态不平衡"
  - "置信度校准"
  - "预测确定性"
  - "正则化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/multimodal_vlm/confidence_falls_short_asymmetric_certainty_gains_from_optimization_hinder_multi/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/multimodal_vlm/confidence_falls_short_asymmetric_certainty_gains_from_optimization_hinder_multi/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Confidence Falls Short: Asymmetric Certainty Gains from Optimization Hinder Multimodal Classification

**会议**: ICLR 2027  
**arXiv**: [2609.28165](https://arxiv.org/abs/2609.28165)  
**OpenReview**: [https://openreview.net/forum?id=8k3HVSKemN](https://openreview.net/forum?id=8k3HVSKemN)  
**领域**: 多模态 VLM  
**关键词**: 多模态分类, 模态不平衡, 置信度校准, 预测确定性, 正则化  
**网页版**: [https://papernotes.org/ICLR2027/multimodal_vlm/confidence_falls_short_asymmetric_certainty_gains_from_optimization_hinder_multi/](https://papernotes.org/ICLR2027/multimodal_vlm/confidence_falls_short_asymmetric_certainty_gains_from_optimization_hinder_multi/)  

## 一句话总结
本文揭示了多模态分类中因单模态固有歧义导致的「优化-确定性解耦」现象，并提出基于非线性稀疏度监控的最大置信度正则化方法 MaxCR，通过分别抑制强模态与激励弱模态的 Top-1 置信度，在六个主流多模态基准上实现了领先的分类精度与更优的置信度校准。

## 研究背景与动机
多模态学习期望融合来自不同传感器的异构信息以超越单模态模型，但在实际分类任务中常陷入模态不平衡困境，导致多模态模型甚至弱于最优单模态基线。既有研究大多从优化动力学切入：一类方法如 G-Blend、OGM、AGM、PMR 通过动态调制各模态的梯度幅值或学习率来平衡收敛速度；另一类方法如 MLA、DI-MML、ReconBoost 则将多模态训练解耦并跨模态注入优化信息。然而，这些工作普遍忽略了单模态固有的优化特性，在 CREMA-D 等基准上即便使用 OGM 做梯度重平衡，强模态（音频）仍呈现极高的 Top-1 置信度（0.9232）且候选类别数接近 1，而弱模态（视频）置信度偏低（0.6972）且概率分散在多个候选类别上，且这种强模态过度自信与弱模态置信度不足的落差同时存在于预测正确和错误的样本中。

这种失衡背后的核心矛盾在于，传统梯度调制无法消除单模态在预测确定性收益上的天然不对称性。作者通过理论分析（优化-确定性解耦定理）与梯度方向实验发现，该缺陷并非由多模态联合训练引发，而是根源于弱模态本身的条件标签歧义：当弱模态逼近交叉熵的贝叶斯最优解时，总体梯度信号趋于消失，但不可约的标签歧义仍会维持显著的小批量随机梯度方差，导致任务梯度与熵减方向近似正交，参数更新难以转化为预测确定性的提升；相反，强模态的任务梯度与熵减方向高度正相关，在单模态与多模态训练中均会自然推高置信度。只要不直接干预预测置信度分布，单靠调整梯度权重仍会放任强模态主导决策级融合。

基于上述洞察，本文跳出单纯重塑优化动力学的思路，转而利用跨模态信息在预测分布层面校准各模态的语义置信度，使强弱模态都输出「自信而不过度自信」的预测。**核心 idea：用非线性稀疏度实时追踪各模态的语义置信度差异，并在超出容错死区时通过最大抑制（Max Suppression）惩罚强模态的 Top-1 峰值、通过最大激励（Max Excitation）拉升弱模态的 Top-1 峰值，以保守的峰值正则化实现决策级融合的置信度平衡。**

## 方法详解

### 整体框架
MaxCR 采用解耦的单模态分支架构来规避早期特征拼接带来的梯度冲突：每个模态拥有独立的特征编码器与分类头，分别输出类别概率分布并计算标准交叉熵损失；训练的每一步中，系统基于各模态的预测分布在线计算非线性稀疏度得分并衡量模态间置信度落差，当落差超过死区阈值时，对强模态施加最大抑制损失、对弱模态施加最大激励损失；推理阶段直接对所有模态的预测概率取平均作为最终分类输出。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多模态小批量输入<br/>各模态独立编码与分类"] --> B["非线性稀疏度置信度监控<br/>计算各模态平滑稀疏度与落差 λ"]
    B -->|"落差 ≥ 死区阈值 σ"| C["最大置信度抑制<br/>惩罚强模态 Top-1 峰值"]
    B -->|"落差 ≥ 死区阈值 σ"| D["最大置信度激励<br/>拉升弱模态 Top-1 峰值"]
    B -->|"落差 < σ"| E["仅保留交叉熵损失"]
    C --> F["联合交叉熵更新参数<br/>推理期等权平均融合"]
    D --> F
    E --> F
```

### 关键设计

**1. 非线性稀疏度置信度监控：灵敏追踪弱置信区间的模态落差**

由于强弱模态的置信度差距在训练过程中会动态演化，方法需要一个能准确反映语义确定性且对不确定预测敏感的在线度量。如果直接用香农熵监控，熵在概率高度集中于少数类别时敏感，但在弱模态常见的近似均匀分布区间变化迟缓。为此，作者针对每个样本低于均匀阈值 $\epsilon = 1/C$ 的所有低概率类别（共 $L$ 个）定义非线性稀疏度指标：

$$s_i^r = \frac{1}{L}\sum_{\boldsymbol{p}_{ij}^r \le \epsilon} \exp\left(-\frac{\boldsymbol{p}_{ij}^r}{\tau}\right)$$

其中 $\tau \in (0,1]$ 控制缩放灵敏度（默认取 $1/C$）。该指标同时捕捉了主类别的聚集程度与尾部候选类的压低程度，数值越大代表预测越确定。为抑制训练初期小批量抖动同时优先反映当前实时状态，作者采用历史权重随步数递减的在线平滑方式更新模态得分 $S_t^r = \frac{t-1}{t}\frac{1}{N}\sum_{i \in \boldsymbol{B}_t} s_i^r + \frac{1}{t} S_{t-1}^r$，并以双模态得分之差的绝对值 $\lambda = |S_t^a - S_t^v|$ 作为自适应正则强度（超过两个模态时推广为当前模态得分与所有模态均值之差 $\lambda = |S_t^r - \bar{S}_t|$）。只有当落差不小于容错死区 $\sigma$ 时才触发干预，避免在模态已基本平衡时引入额外噪声。

**2. 最大置信度抑制：精准压低强模态峰值以缓解过度自信**

理论与实验表明，强模态在交叉熵驱动下容易对正确和错误样本都给出过于尖锐的概率分布，从而在融合时压制弱模态的有效信号并损害泛化。作者没有采用会均匀压低真实类别概率、易导致表征坍塌的标签平滑（Label Smoothing），而是设计了只作用于预测峰值的最大抑制损失：

$$\mathcal{L}_{sup}(\boldsymbol{x}^r, \boldsymbol{y}) = \frac{1}{N}\sum_{i=1}^N \lambda\left(\max_j \boldsymbol{p}_{ij}^r - \frac{1}{C}\right)$$

该项以自适应权重 $\lambda$ 显式惩罚预测分布中的 Top-1 最大概率与均匀基线 $1/C$ 的偏离，并将其直接加到强模态的交叉熵损失上。相比全局平滑，最大抑制只收敛过度尖锐的峰值，在缓解强模态过度自信、降低错误样本误导的同时保留了类别间的判别结构。

**3. 最大置信度激励：面向弱模态的保守峰值拉升**

针对弱模态因标签歧义导致任务梯度与熵减方向正交、长期停留在平坦不确定分布的问题，作者提出对称的最大激励损失，鼓励弱模态的 Top-1 概率向远离均匀基线的方向分离：

$$\mathcal{L}_{exc}(\boldsymbol{x}^r, \boldsymbol{y}) = \frac{1}{N}\sum_{i=1}^N \lambda\left(\frac{1}{C} - \max_j \boldsymbol{p}_{ij}^r\right)$$

相比常见的熵最小化，最大激励在理论上具备两项关键优势：首先，当预测接近均匀分布时，熵最小化带来的确定性增益是二阶小量，而最大激励能提供一阶有效的确定性拉升，使弱模态更快走出高歧义区；其次，由于稀疏度落差满足 $\lambda \le 1$，作者在附录中证明了该正则项具有严格的保守性——即便当前 Top-1 预测类别错误，交叉熵与最大激励的联合梯度仍保证真实类别的概率严格上升，且错误类别相对真实类别的对数几率以不低于 $1/C$ 的速率收缩，不会出现像激进熵最小化那样放大错误预测并逆转交叉熵纠偏的风险。

### 损失函数 / 训练策略
训练时每个小批量按在线稀疏度得分动态判定强弱模态：若某模态得分领先另一模态至少 $\sigma = 0.1$，则该强模态优化 $\mathcal{L}_s = \mathcal{L}_{CE} + \mathcal{L}_{sup}$，对应弱模态优化 $\mathcal{L}_w = \mathcal{L}_{CE} + \mathcal{L}_{exc}$；若落差落在死区以内，则各模态仅优化标准交叉熵 $\mathcal{L}_{CE}$。超参设置非常简洁：缩放因子 $\tau$ 默认取 $1/C$（在 $\{1/C, \dots, 1/(5C)\}$ 内微调），死区 $\sigma = 0.1$。音频-视频基准（CREMA-D、KSounds、VGGSound）采用随机初始化 ResNet18 与 SGD 优化器（初始学习率 $10^{-2}$）；三模态 NVGesture 采用 ImageNet 预训练 I3D 与 SGD；图文基准（Twitter、Sarcasm）采用 BERT + ResNet50 与 Adam（学习率 $2\times 10^{-5}$）。所有实验在 3 个随机种子下取均值和标准差。

## 实验关键数据

### 主实验
在 6 个涵盖音频-视频、图像-文本以及三模态（RGB / 光流 / 深度）的主流分类基准上，MaxCR 与 16 个传统融合及重平衡基线对比如下（下表精选代表性方法；加粗为最优，数据来自原文 Table 1）：

| 方法 | CREMA-D (Acc / MAP) | KSounds (Acc / MAP) | VGGSound (Acc / MAP) | Twitter (Acc / F1) | Sarcasm (Acc / F1) | NVGesture (Acc / F1) |
|------|------|------|------|------|------|------|
| 最优单模态 | 0.6317 / 0.6861 | 0.5562 / 0.5837 | 0.4655 / 0.4701 | 0.7367 / 0.6849 | 0.8136 / 0.8056 | 0.8154 / 0.8183 |
| Concat | 0.6361 / 0.6841 | 0.6455 / 0.7130 | 0.5116 / 0.5352 | 0.7011 / 0.6386 | 0.8286 / 0.8240 | 0.8237 / 0.8270 |
| OGM | 0.6612 / 0.7372 | 0.6582 / 0.7159 | 0.4829 / 0.4978 | 0.7058 / 0.6435 | 0.8360 / 0.8293 | - |
| MMPareto | 0.7487 / 0.8535 | 0.7000 / 0.7850 | 0.5125 / 0.5473 | 0.7358 / 0.6729 | 0.8348 / 0.8284 | 0.8382 / 0.8424 |
| MLA | 0.7943 / 0.8572 | 0.7004 / 0.7945 | 0.5165 / 0.5473 | 0.7352 / 0.6713 | 0.8426 / 0.8348 | 0.8340 / 0.8372 |
| LFM | 0.8362 / 0.9006 | 0.7253 / 0.7897 | 0.5274 / 0.5694 | 0.7501 / **0.7057** | 0.8497 / 0.8457 | 0.8436 / 0.8468 |
| AMSS+ | 0.7030 / 0.7641 | 0.7255 / 0.7913 | - | **0.7558** / 0.6981 | 0.8435 / 0.8377 | 0.8464 / 0.8494 |
| AUG | 0.8515 / 0.9103 | 0.7263 / 0.7901 | 0.5301 / **0.5826** | 0.7512 / 0.6962 | 0.8510 / 0.8458 | 0.8501 / 0.8533 |
| **MaxCR (本文)** | **0.8531** / **0.9216** | **0.7522** / **0.8102** | **0.5416** / 0.5794 | 0.7517 / 0.6934 | **0.8518** / **0.8459** | **0.8651** / **0.8680** |

### 消融实验
在 KSounds 数据集上，作者系统对比了不同置信度监控指标、最大抑制与标签平滑（LS）、最大激励与熵最小化（EM），以及置信度校准指标（原文 Tables 2–5）：

| 实验维度 | 配置 | Audio Acc | Video Acc | Multimodal Acc | 说明 |
|------|------|------|------|------|------|
| 监控指标 | Confidence | 0.5322 | 0.5354 | 0.7317 | 仅看平均标签置信度最弱 |
| 监控指标 | Entropy | 0.5385 | 0.5443 | 0.7352 | 略优于 Confidence，但弱于稀疏度 |
| 抑制替代 | w/ LS（标签平滑） | 0.5466 | 0.5226 | 0.7286 | 均匀抑制真实类，视频模态掉点明显 |
| 抑制消融 | w/ Sup（仅最大抑制） | 0.5543 | 0.5520 | 0.7410 | 单独抑制强模态已显著超越 LS |
| 激励替代 | w/ EM（熵最小化） | 0.5474 | 0.5280 | 0.7248 | 易放大错误预测，增益弱于最大激励 |
| 激励消融 | w/ Exc（仅最大激励） | 0.5481 | 0.5597 | 0.7445 | 显著抬升弱模态 Video 精度 |
| 完整模型 | **MaxCR (Sparsity + Sup + Exc)** | **0.5570** | **0.5605** | **0.7522** | 双项协同达到最高单模态与融合精度 |

此外，在 KSounds 的校准评测（Table 2）中，MaxCR 将期望校准误差 ECE 从 Naive 的 0.1607 和 OGM 的 0.1498 大幅降至 **0.0384**，NLL 从 1.5206 降至 **0.9195**，Brier Score 从 0.5167 降至 **0.3466**。

### 关键发现
- 双向峰值正则存在明确分工且互补：在 CREMA-D 和 KSounds 的消融中，去掉 $\mathcal{L}_{sup}$ 会直接拉低强模态（音频）泛化表现，去掉 $\mathcal{L}_{exc}$ 会导致弱模态（视频）精度显著滑落，两者结合在 KSounds 上比单一分支再提升 0.77%–1.12%。
- 语义置信度实现了双向校准：在 CREMA-D（Table IV）上，MaxCR 将音频的平均 Top-1 置信度从 Naive 的 0.9234 温和回调至 0.8768，同时把视频的 Top-1 置信度从 0.6643 抬升至 0.7783，视频候选类别数从 1.6640 降至 1.4892，融合准确率从 0.6361 跃升至 0.8531。
- 与梯度调制方法正交且开销低：在 KSounds 上将 MaxCR 与 OGM 叠加（MaxCR+OGM）可进一步把准确率从 0.7522 提升至 0.7530（音频从 0.5570 升至 0.5651）；且 MaxCR 在 CREMA-D 和 KSounds 上对 $\tau \in [1/(5C), 1/C]$ 均不敏感，训练时间显著低于 ReconBoost、LFM 等复杂方案。
- 弱不平衡场景依然有效：即便在三个视觉模态较为同质、仅在训练早期出现轻微解耦的 NVGesture 上，MaxCR 依然拿到 0.8651 Acc / 0.8680 F1，超越第二名 AUG 约 1.5 个百分点。

## 亮点与洞察
- 从「优化-确定性解耦」重新解释模态不平衡：将问题从多模态交互退回至单模态固有条件熵，用确定性传递比 $r_N(\theta) \to 0$ 严格刻画了弱模态「梯度很大但置信度不动」的根因，并用任务梯度与熵减梯度的余弦相似度给出直观实证。
- 保守峰值正则的设计非常克制且可复用：$\mathcal{L}_{sup}$ 与 $\mathcal{L}_{exc}$ 形式对称、仅增一项标量约束、无需额外网络模块，且凭借 $\lambda \le 1$ 保证了错误预测不会被反向放大；这种「监控不确定性落差 + 保守峰值校准」的范式可直接迁移至多视角融合、模型集成以及带噪声源的传感器分类任务。
- 监控指标选型有针对性：非线性稀疏度专门针对 $p_{ij} \le 1/C$ 的尾部概率设计，补足了香农熵在平坦分布区间不敏感的短板，实证上在 CREMA-D 和 KSounds 均稳定优于 Entropy 与平均 Confidence。

## 局限与展望
- 任务范围局限于闭集分类：当前稀疏度监控与 Top-1 峰值正则强依赖固定的类别数 $C$ 和均匀基线 $1/C$，难以直接套用到开放词表生成、跨模态检索或回归等非分类任务，需要设计任务专属的确定性度量。
- 融合机制相对朴素：推理阶段仅采用各模态预测概率的等权平均，在图像-文本这种模态语义交互更紧密的数据集（如 Twitter 上 F1 略逊于 LFM 与 AMSS+）上，缺少特征级交互可能成为性能上限。
- 理论假设与实际深网训练仍有距离：定理 1 的分析基于条件良好的 NTK 与渐近超额风险趋零假设，而对深度网络全训练轨迹中置信度演化的非渐近刻画仍留待未来工作。

## 相关工作与启发
- **vs OGM / AGM / PMR（梯度调制类）**: 这类方法在反向传播时按模态贡献比缩放梯度或学习率，试图拉齐收敛速度，但未触及弱模态任务梯度与熵减方向正交的问题；MaxCR 在预测分布层面直接校准置信度，不仅单用精度大幅领先（KSounds 0.7522 vs OGM 0.6582），还可与 OGM 叠加获得进一步增益。
- **vs LFM / MLA / ReconBoost（解耦与标签/对比干预类）**: MLA 与 ReconBoost 通过交替优化或 boosting 解耦模态冲突，LFM 引入对比损失干预标签拟合，计算开销或实现复杂度较高；MaxCR 同样采用解耦分支，但仅靠轻量的在线稀疏度与峰值正则便在多数基准上超越三者，同时保持更低的训练耗时。
- **vs Label Smoothing / Entropy Minimization（通用置信度正则）**: 传统标签平滑无差别压低真实标签、熵最小化在弱模态近均匀区间增益微弱且易放大误判；MaxCR 通过跨模态自适应系数 $\lambda \le 1$ 与仅针对 Top-1 峰值的双向约束，在避免坍塌和防止纠偏逆转两方面均表现出更优的实证与理论性质。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 从预测确定性与优化-确定性解耦切入模态不平衡视角清晰，提出的峰值正则简洁优雅。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 6 个多模态与三模态基准、16 个基线，并补齐了校准指标、监控指标替代、LS/EM 对比及与 OGM 的兼容性验证。
- 写作质量: ⭐⭐⭐⭐☆ 问题提出、理论推导、实证验证与方法设计环环相扣，少量图表正文交叉引用编号略有笔误但不影响理解。
- 价值: ⭐⭐⭐⭐☆ 实现成本极低、即插即用且同时显著改善分类精度与 ECE 校准，对决策级多模态分类具有很强的实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Self-correction Optimization for Interleaved Multimodal Generation](self-correction_optimization_for_interleaved_multimodal_generation.md)
- [\[ICML 2025\] CoCoA-Mix: Confusion-and-Confidence-Aware Mixture Model for Context Optimization](../../ICML2025/multimodal_vlm/cocoa-mix_confusion-and-confidence-aware_mixture_model_for_context_optimization.md)
- [\[ICLR 2027\] Region-Level Policy Optimization for Fine-grained MLLM Perception](region-level_policy_optimization_for_fine-grained_mllm_perception.md)
- [\[ICLR 2026\] Multimodal Classification via Total Correlation Maximization](../../ICLR2026/multimodal_vlm/multimodal_classification_via_total_correlation_maximization.md)
- [\[CVPR 2026\] Linking Perception, Confidence and Accuracy in MLLMs](../../CVPR2026/multimodal_vlm/linking_perception_confidence_and_accuracy_in_mllms.md)

</div>

<!-- RELATED:END -->
