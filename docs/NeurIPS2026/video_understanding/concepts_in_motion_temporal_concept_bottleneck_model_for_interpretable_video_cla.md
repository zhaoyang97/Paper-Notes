---
title: >-
  [论文解读] Concepts in Motion: Temporal Concept Bottleneck Model for Interpretable Video Classification
description: >-
  [NeurIPS 2026][视频理解][概念瓶颈模型] 针对传统概念瓶颈模型在视频任务中难以建模时间动态且标准 Transformer 跨通道混叠会破坏概念归因的困境，本文提出了 MoTIF，通过逐概念独立的对角时间自注意力与 VLM 驱动的时空概念发现，在保持严格概念可解释性与支持干预的同时显著缩小了与黑盒视频模型的性能差距。
tags:
  - "NeurIPS 2026"
  - "视频理解"
  - "概念瓶颈模型"
  - "视频分类"
  - "可解释性"
  - "对角时间注意力"
  - "概念干预"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/video_understanding/concepts_in_motion_temporal_concept_bottleneck_model_for_interpretable_video_cla/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/video_understanding/concepts_in_motion_temporal_concept_bottleneck_model_for_interpretable_video_cla/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Concepts in Motion: Temporal Concept Bottleneck Model for Interpretable Video Classification

**会议**: NeurIPS 2026  
**arXiv**: [2509.20899](https://arxiv.org/abs/2509.20899)  
**代码**: [https://github.com/patrick-knab/MoTIF](https://github.com/patrick-knab/MoTIF)  
**领域**: 视频理解 / Video Understanding  
**关键词**: 概念瓶颈模型, 视频分类, 可解释性, 对角时间注意力, 概念干预  
**网页版**: [https://papernotes.org/NeurIPS2026/video_understanding/concepts_in_motion_temporal_concept_bottleneck_model_for_interpretable_video_cla/](https://papernotes.org/NeurIPS2026/video_understanding/concepts_in_motion_temporal_concept_bottleneck_model_for_interpretable_video_cla/)  

## 一句话总结
针对传统概念瓶颈模型在视频任务中难以建模时间动态且标准 Transformer 跨通道混叠会破坏概念归因的困境，本文提出了 MoTIF，通过逐概念独立的对角时间自注意力与 VLM 驱动的时空概念发现，在保持严格概念可解释性与支持干预的同时显著缩小了与黑盒视频模型的性能差距。

## 研究背景与动机
概念瓶颈模型（Concept Bottleneck Models, CBMs）通过在最终分类头之前引入由人类可理解概念组成的中介表征层，赋予了深度学习模型透明的决策依据与测试时可干预能力。然而，现有的 CBM 研究几乎完全集中在静态图像领域；将概念瓶颈拓展到视频理解面临着严峻的结构性挑战。与单帧静态图像不同，视频动作具有鲜明的时序演变特性，绝大多数动作类别无法依靠单一时刻的画面孤立推断，概念的出现、重复与演化构成了动作识别的根本线索。

这种拓展的核心矛盾在于：建模视频长程时间依赖要求引入强大的时序聚合结构（如 Transformer），但标准自注意力机制中的 Query-Key-Value 投影与注意力计算通常伴随着跨通道的密集特征混合（dense channel mixing）。一旦各个概念通道在时序网络内部发生混叠，中间隐状态的语义纯度就会彻底丢失，使得模型无法将最终的预测归因到特定概念在其时间轨迹上的真实贡献。现有的少数视频 CBM 探索要么粗暴地对全视频概念激活进行均值池化，退化为时序无关的全局静态瓶颈；要么依赖骨骼姿态等特定领域先验，无法泛化到开放场景。

本文的切入角度是：时序建模的关键在于捕捉每个概念自身的复现模式与时间上下文，而概念之间的交互完全可以在最后的线性决策层完成。**本文的核心 idea 是：构建基于逐概念独立时间自注意力的概念瓶颈框架 MoTIF，结合弱监督 VLM 自动发现的时序动作/物体概念，在完全杜绝跨通道特征混合的前提下建模时序概念轨迹，提供全局、局部与时序依赖三重视角的可解释性。**

## 方法详解

### 整体框架
MoTIF 的整体处理流程分为三个核心阶段：时序概念激活提取、逐概念独立时间自注意力建模，以及基于平滑时序池化的分类与归因分解。首先，输入视频被划分为 $T$ 个时间窗口 $w_t$。利用离线构建的文本概念库 $\mathcal{C}$（通过多模态大模型从少量训练视频帧中提取物体与动作概念并做去冗余过滤），通过冻结的视觉骨干网络与文本编码器计算每个窗口的余弦相似度，生成未经混叠的时序概念激活矩阵 $X \in \mathbb{R}^{T \times C}$。随后，MoTIF 在各概念通道内部独立进行时序自注意力计算，提取时间演变特征并经由非负仿射变换输出非负激活 $Z$。最后，线性分类头计算每个时间步的类别分数，再通过 Log-Sum-Exp (LSE) 池化聚合为视频级预测。

方法的整体架构数据流如下图所示：

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入视频 (T 个时间窗口)"] --> B["VLM概念发现与窗口相似度匹配<br/>提取物体与动作概念激活矩阵 X"]
    B --> C["逐概念对角时间自注意力<br/>正弦位置编码 + 独立QKV深度卷积"]
    C --> D["概念级非负仿射变换<br/>可学习缩放位移 + Softplus 激活"]
    D --> E["时序线性分类与 LSE 平滑池化<br/>输出视频级预测与时间重要性分布"]
    E --> F["三重可解释性归因与交互干预<br/>全局贡献 + 局部高亮 + 时序依赖图"]
```

### 关键设计

**1. 逐概念对角时间自注意力：杜绝通道混叠的纯概念时序建模**
为了在捕获长程时间依赖的同时严格保持每个概念通道的语义纯度，MoTIF 摒弃了标准 Transformer 中会导致跨通道特征混合的全连接投影矩阵，改用深度可分离机制构造对角时间注意力（Diagonal Temporal Self-Attention）。对于包含 $C$ 个概念、长度为 $T$ 的输入概念矩阵 $X \in \mathbb{R}^{T \times C}$，首先为其注入固定的正弦时序位置编码以赋予序列时序感知能力。随后，每个概念通道 $c \in \{1, \dots, C\}$ 分别通过专属于该通道的标量参数进行投影，其本质上对应核大小为 $1 \times 1$ 的深度卷积（depthwise convolution）：
$$Q_{:,c} = x_{:,c}\,\theta_Q^{(c)}, \quad K_{:,c} = x_{:,c}\,\theta_K^{(c)}, \quad V_{:,c} = x_{:,c}\,\theta_V^{(c)}$$
时间注意力分数完全在单个概念内部计算，即 $W_{c,t,u} = Q_{t,c} K_{u,c}$，经过关于时间步 $u$ 的 Softmax 归一化后得到概念私有的注意力矩阵 $W \in \mathbb{R}^{C \times T \times T}$。输出表征为：
$$X_{t,c}^{(L)} = \sum_{u=1}^T W_{c,t,u} V_{u,c}$$
这一设计的核心优势在于，注意力更新完全被限制在各个概念通道的对角块内，信息绝不在通道间泄露。因此，模型学习到的时序模式（motif）百分之百属于该概念自身，彻底解决了标准自注意力机制中概念混叠导致的归因失效问题。

**2. 概念级可学习非负仿射变换与平滑时序池化**
在完成对角时间建模后，为了校准不同视觉概念之间固有的激活幅度差异与语义阈值，并满足概念瓶颈模型对非负性与可微性的要求，MoTIF 引入了概念维度的仿射变换：
$$Z_{t,c} = \mathrm{Softplus}(\gamma_c X_{t,c}^{(L)} + \delta_c)$$
其中 $\gamma_c$ 和 $\delta_c$ 分别为每个概念专属的学习尺度与偏置。Softplus 激活函数保证了所有激活值严格非负，既避免了负激活抵消带来的归因歧义，又克服了 ReLU 常见的死神经元问题。
在视频级别聚合阶段，考虑到视频长度可变且不同动作在时序上的分布密度不同，模型采用带有温度系数 $\tau$ 的 Log-Sum-Exp (LSE) 进行时序池化：
$$\hat{\ell} = \tau \log \sum_{t=1}^T m_t \exp\left(\frac{\ell_t}{\tau}\right)$$
其中 $\ell_t = W_k Z_{t,:} + b$ 为窗口级分类 logits，$m_t$ 为有效窗口掩码。LSE 池化在数学上是最大池化的光滑近似，当 $\tau \to 0$ 时逼近硬最大值，而当 $\tau$ 较大时趋于平均加权。它在反向传播时为多个具有高置信度的时间窗口均保留有效的梯度流动，从而使得模型能够自适应捕捉视频中关键动作窗口的时间跨度。

**3. 三重视角联合解释机制与闭环概念干预**
MoTIF 建立了一套与 LSE 决策逻辑严格数学对齐的多层次解释体系。对于目标类别 $k$，各时间步各概念的即时贡献为 $c_t^{(k)} = Z_{t,:} \odot W_{k,:}$，其窗口得分为 $s_t^{(k)} = \sum_{c=1}^C c_{t,c}^{(k)} + b_k$。由此可自然导出严格对应 LSE 池化导数的时间重要性权重 $\pi_t^{(k)} = \frac{\exp(s_t^{(k)}/\tau)}{\sum_u \exp(s_u^{(k)}/\tau)}$。基于此，MoTIF 提供了三重视角：
- 全局视角：通过时序加权聚合计算整个视频的全局概念贡献 $\bar{c}^{(k)} = \sum_{t=1}^T \pi_t^{(k)} c_t^{(k)}$；
- 局部视角：直接观察具有显著时间权重（高 $\pi_t^{(k)}$）的关键窗口内的概念激活与贡献；
- 时序依赖视角：利用各概念通道的注意力图 $W_{c,t,u}$，展示概念在序列中的上下文支撑（例如垂直条带代表全视频依靠少数特征锚点更新该概念，而均匀分布代表该概念在持续发生）。
由于每个概念通道完全解耦，模型天然支持交互式干预：既可以通过破坏性置零（Destructive Interventions）验证关键概念是否支撑了模型决策，也可以在模型误分类时通过修正错误概念激活（Corrective Interventions）直接将预测纠正至真实类别。

### 损失函数 / 训练策略
MoTIF 的训练目标由分类交叉熵损失与两个稀疏正则化项联合组成：
$$\mathcal{L} = \mathrm{CE}(\hat{\ell}, y) + \lambda_{\ell_1} \|W\|_1 + \lambda_{\mathrm{sparse}} \frac{1}{\left(\sum_t m_t\right) C} \sum_{t,c} m_t |Z_{t,c}|$$
其中 $\lambda_{\ell_1}$ 用于诱导分类头矩阵 $W$ 的行稀疏性，确保最终决策仅依赖少数代表性概念；$\lambda_{\mathrm{sparse}}$ 惩罚冗余概念激活，促使时序概念序列保持信息精炼。在优化过程中，默认采用 AdamW 优化器，学习率设为 $10^{-3}$（针对 UCF101 和 SSv2 设为 $10^{-4}$），训练 100 个 epoch，分类器权重 $W$ 在每次参数更新后投影至非负空间以确保纯正证据解释（SSv2 数据集除外）。

## 实验关键数据

### 主实验
在四个具有代表性的视频动作识别基准上（涵盖长时序复合动作 Breakfast Actions、经典日常动作 HMDB51 和 UCF101、以及高度依赖时序细粒度关系的 SSv2），作者对 MoTIF 与零样本基线、均值池化的全局概念瓶颈模型（Global CBM）以及典型黑盒视频模型进行了系统评测。

| 模型类型 | 模型配置 / 骨干网络 | Breakfast (%) | HMDB51 (%) | UCF101 (%) | SSv2 (%) |
|---|---|---|---|---|---|
| 零样本基线 | Zero-shot (PE-G/14) | $47.4 \pm 5.4$ | $60.7 \pm 1.0$ | $74.6 \pm 0.9$ | 2.2 |
| 可解释全局CBM | Global CBM (PE-G/14) | $75.8 \pm 7.1$ | $77.8 \pm 0.8$ | $97.5 \pm 0.4$ | 33.6 |
| **本文方法** | **MoTIF (ViT-L/14)** | $71.0 \pm 6.2$ | $76.1 \pm 0.5$ | $94.8 \pm 0.5$ | 25.8 |
| **本文方法** | **MoTIF (PE-L/14)** | $83.2 \pm 6.2$ | $81.8 \pm 0.6$ | $97.0 \pm 0.3$ | 37.3 |
| **本文方法** | **MoTIF (PE-G/14)** | **87.5 ± 4.9** | **83.0 ± 0.6** | **98.0 ± 0.2** | 40.4 |
| **本文扩展** | **MoTIF-ST (PE-G/14)** | $87.3 \pm 7.1$ | $82.1 \pm 1.0$ | **98.4 ± 0.3** | **41.9** |
| 黑盒视频模型 | TSM [Lin et al., 2019] | 59.1 | 73.5 | 95.9 | 61.7 |
| 黑盒视频模型 | NoFrame [Liu et al., 2021] | 62.0 | 73.4 | 96.4 | 62.7 |
| 黑盒视频模型 | VideoMAE V2 [Wang et al., 2023] | – | 88.1 | 99.6 | 76.8 |

在面向可解释视频动作识别的对比中（如 DANCE），MoTIF 同样大幅刷新性能：在 UCF101 上达到 98.0%，在 HAA-100 上从 DANCE 的 70.7% 提升至 89.9%，并在更大规模的 HAA-500 上取得 84.1% Top-1 准确率。

### 概念干预与敏感性分析
为了验证概念瓶颈是否忠实主导了模型决策，论文在测试集上进行了破坏性干预（测试置零不同层级的关键概念后与原始预测的重合度，越低越敏感）与纠正性干预（手动修正错误样本的 Top-k 激活后预测纠正率，越高越有效）：

| 数据集 | 干预步数 $k$ | 破坏: 全局Top-k置零 (↓) | 破坏: 全局随机置零 (↓) | 破坏: 局部窗口Top-k置零 (↓) | 纠正: 全局手动编辑修复率 (↑) | 纠正: 局部手动编辑修复率 (↑) |
|---|---|---|---|---|---|---|
| Breakfast | 0 (未扰动) | 1.000 | 1.000 | 1.000 | – | – |
| Breakfast | $k=1$ | 0.496 | 0.972 | 0.866 | 0.20 | 0.03 |
| Breakfast | $k=2$ | 0.229 | 0.950 | 0.775 | 0.47 | 0.10 |
| Breakfast | $k=3$ | 0.085 | 0.937 | 0.754 | 0.57 | 0.17 |
| Breakfast | $k=4$ | **0.028** | 0.909 | 0.732 | **0.80** | 0.20 |
| HMDB51 | 0 (未扰动) | 1.000 | 1.000 | 1.000 | – | – |
| HMDB51 | $k=1$ | 0.603 | 0.975 | 0.875 | 0.47 | 0.10 |
| HMDB51 | $k=2$ | 0.374 | 0.959 | 0.801 | 0.60 | 0.23 |
| HMDB51 | $k=3$ | 0.238 | 0.942 | 0.731 | 0.70 | 0.27 |
| HMDB51 | $k=4$ | **0.142** | 0.926 | 0.674 | **0.83** | 0.30 |

### 关键发现
- **时序建模对动作识别至关重要**：在动作时间跨度较长且包含明确步骤语法的 Breakfast 数据集上，MoTIF 相比全局概念池化的 Global CBM 取得了 11.7% 的断层式提升（87.5% vs 75.8%），并且显著超越了 TSM (59.1%) 与 NoFrame (62.0%) 等黑盒视频模型。
- **合成数据打乱试验证明对时序依赖的敏锐捕捉**：在仅依靠时序轨迹区分 5 种形状模式的合成测试中，MoTIF 取得了 86.97% 的准确率，而打乱帧顺序后性能直接暴跌至 21.06%（随机猜测水平约 20%），且静态 Global CBM 仅有 35.5%，证明模型切实利用了正弦位置编码与对角注意力捕获时间序。
- **高度忠实的概念可干预性**：破坏性干预表明，仅置零 4 个最重要的全局概念，模型预测重合度便急剧崩溃至 0.028（Breakfast）和 0.142（HMDB51），而随机置零 4 个概念仍保持 90% 以上的一致性；而在纠正性修复中，编辑 4 个关键概念即可挽回 80%~83% 的 Top-5 误分类样本，充分验证了瓶颈层的真实控制力。

## 亮点与洞察
- **对角时间自注意力解决了可解释性与时序建模的结构冲突**：将多头自注意力简化为通道独立的深度一维注意力卷积，在完全切断跨概念特征串扰的同时建模了任意长度的序列依赖，打破了“Transformer 必混叠概念”的固有局限。
- **三重视角归因与时序依赖图（Temporal Dependency Maps）的设计极其精巧**：时序注意力权重 $W_{c,t,u}$ 不仅揭示了概念在何时被激活，更展示了该概念是如何依赖过往或未来帧作为上下文支撑锚点的，为视频可解释性提供了全新维度。
- **可迁移的技术范式**：这种“深度独立时序注意力 + 线性分类瓶颈 + 弱监督 VLM 概念库”的设计范型，可以直接迁移到音频事件检测、传感器时间序列分类和具身智能动作轨迹审计等各类长序列多模态任务中。

## 局限与展望
- **计算复杂度随概念数量二次扩展**：对角注意力虽然避免了全通道矩阵乘法，但对于 $C$ 个概念均需独立计算 $T \times T$ 的注意力矩阵，在面对超长视频序列和超大概念库时，显存占用从标准 Transformer 的 $\mathcal{O}(H T^2)$ 增加到 $\mathcal{O}(C T^2)$。
- **时序窗口切分依赖固定超参数**：目前每个视频窗口采用固定帧数划分（如 16 帧），对于动作速率剧烈变化或持续时间极短的原子动作可能造成时序分辨率不足，未来可探索自适应或多尺度窗口切分机制。
- **概念库质量依然构成性能上限**：在抽象时序关系强烈的 Something-Something V2 数据集上，模型与顶尖自监督黑盒模型（VideoMAE V2 76.8% vs MoTIF 41.9%）仍存在差距，说明如何从 VLM 中挖掘更精准、具有物理因果关系的时序动作概念仍是未来核心攻坚方向。

## 相关工作与启发
- **vs Global CBM [Koh et al., 2020 / Jeyakumar et al., 2022]**：传统 CBM 直接在全局池化后的特征上学习概念权重，丢弃了所有时序动态。MoTIF 证明了通过逐概念对角注意力保持时序局部性，可以在维持完全透明的前提下大幅提高复杂动作识别的准确率。
- **vs DANCE [Lee et al., NeurIPS 2025]**：DANCE 尝试解耦姿态与文本概念，但缺乏对概念激活在时间窗口间演变轨迹的显式建模。MoTIF 通过 Transformer 级别的注意力图直接展示了概念的上下文支撑机制，并在 UCF101 和 HAA 系列数据集上性能全面领先。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次提出针对视频时序动态且严格避免跨通道混叠的对角注意力概念瓶颈架构。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖四个基准数据集、合成时序对照实验、完备的破坏性与纠正性概念干预评测。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密，数学符号规范，归因推导与实验可视化呈现极其清晰。
- 价值: ⭐⭐⭐⭐⭐ 为高风险视频决策场景（如医疗手术监控、自动驾驶行为审计）提供了切实可行的高性能可解释解决方案。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] HuMoCon: Concept Discovery for Human Motion Understanding](../../CVPR2025/video_understanding/humocon_concept_discovery_for_human_motion_understanding.md)
- [\[NeurIPS 2026\] TT-VidT: Decoupling the Temporal Axis for Efficient Motion-Centric Video Pretraining](https://papernotes.org/NeurIPS2026/video_understanding/tt-vidt_decoupling_the_temporal_axis_for_efficient_motion-centric_video_pretrain/)
- [\[AAAI 2026\] ReaSon: Reinforced Causal Search with Information Bottleneck for Video Understanding](../../AAAI2026/video_understanding/reason_reinforced_causal_search_with_information_bottleneck_for_video_understand.md)
- [\[NeurIPS 2025\] Disentangled Concepts Speak Louder Than Words: Explainable Video Action Recognition](../../NeurIPS2025/video_understanding/disentangled_concepts_speak_louder_than_words_explainable_video_action_recogniti.md)
- [\[ECCV 2024\] PiTe: Pixel-Temporal Alignment for Large Video-Language Model](../../ECCV2024/video_understanding/pite_pixel-temporal_alignment_for_large_video-language_model.md)

</div>

<!-- RELATED:END -->
