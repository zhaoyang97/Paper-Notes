---
title: >-
  [论文解读] Visual-Advantage On-Policy Distillation for Vision-Language Models
description: >-
  [NeurIPS 2026][多模态VLM][多模态大模型] 针对视觉语言模型在线蒸馏中均匀 KL 损失稀释关键视觉监督信号的问题，提出视觉优势度反事实探针与双层级在线蒸馏（VA-OPD），在轨迹级与分组 Token 级重构蒸馏权重，显著提升小模型的视觉依赖与几何推理能力。 在线策略知识蒸馏（On-Policy Distil…
tags:
  - "NeurIPS 2026"
  - "多模态VLM"
  - "多模态大模型"
  - "在线知识蒸馏"
  - "视觉优势度"
  - "多模态幻觉"
  - "细粒度视觉推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/multimodal_vlm/visual-advantage_on-policy_distillation_for_vision-language_models/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/multimodal_vlm/visual-advantage_on-policy_distillation_for_vision-language_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Visual-Advantage On-Policy Distillation for Vision-Language Models

**会议**: NeurIPS 2026  
**arXiv**: [2605.21924](https://arxiv.org/abs/2605.21924)  
**领域**: 多模态 VLM  
**关键词**: 多模态大模型、在线知识蒸馏、视觉优势度、多模态幻觉、细粒度视觉推理  
**网页版**: [https://papernotes.org/NeurIPS2026/multimodal_vlm/visual-advantage_on-policy_distillation_for_vision-language_models/](https://papernotes.org/NeurIPS2026/multimodal_vlm/visual-advantage_on-policy_distillation_for_vision-language_models/)  

## 一句话总结
针对视觉语言模型在线蒸馏中均匀 KL 损失稀释关键视觉监督信号的问题，提出视觉优势度反事实探针与双层级在线蒸馏（VA-OPD），在轨迹级与分组 Token 级重构蒸馏权重，显著提升小模型的视觉依赖与几何推理能力。

## 研究背景与动机
在线策略知识蒸馏（On-Policy Distillation, OPD）已在纯文本大语言模型压缩与对齐中取得显著成效，其核心在于让学生模型对自身生成的采样轨迹（Rollout）去拟合教师模型的输出分布，从而缓解曝光偏差。然而，直接将该范式外推至多模态视觉语言模型（VLM）时，却遇到了多模态任务独有的结构性失衡：VLM 生成的解答文本序列中，绝大多数 Token 仅仅充当思维链（CoT）推理模板、连接词或纯语言脚手架，真正强依赖于图像细粒度细节（如具体几何数值、细微标记或空间关系）的关键 Token 仅占极小比例。

这种文本占主导的序列结构，导致标准 OPD 采用均匀 KL 散度平均时面临致命缺陷。当损失函数按序列长度 $1/T$ 均匀分摊梯度时，占绝大多数的语言脚手架 Token 贡献了大部分梯度更新，而少数携带高价值视觉监督信号的关键 Token 被严重稀释。实证监测表明，在标准 OPD 训练过程中，尽管学生模型在下游基准上的任务准确率持续提升，但其对图像的视觉依赖度几乎完全停滞——学生只是通过强大的语言先验学会了模仿教师的“答题语气”，却未能真正学会从视觉输入中抽取关键依据，由此引发严重的视觉幻觉和虚假推理。

解决该问题的关键挑战在于：如何在不引入额外人工标注或复杂外部奖励模型的前提下，自动识别出哪些 Token 承载了核心视觉信号，并打破均匀梯度的稀释效应。**本文的核心 idea 是：提出一种无需额外标注的反事实探针——视觉优势度（Visual Advantage, VA），通过对比教师模型在完整图像与破坏细粒度细节图像下的输出对数概率差精确定位视觉关键点，并以此构建轨迹级重加权与 Token 级分组归一化的双层级在线蒸馏目标（VA-OPD）。**

## 方法详解

### 整体框架
VA-OPD 聚焦于提升 VLM 学生模型在在线蒸馏过程中的真实视觉依赖。整个流程由三个紧密协同的阶段构成：首先，学生模型根据输入图像与文本提示自回归生成 $K$ 条候选 Rollout 轨迹；其次，教师模型分别在原始输入图像以及破坏细粒度视觉特征的降采样图像上执行前向推理，通过对数概率差值计算每个 Token 位置的非负视觉优势度（VA）；最后，算法从宏观轨迹层级和微观 Token 层级对逆向 KL 散度进行双重重构，轨迹级利用相对优势度进行 Softmax 权重再分配，Token 级则将序列划分为高优势度与低优势度两组分别进行大小归一化平均，从而杜绝语言脚手架稀释视觉梯度的现象。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入: 图像 v 与提示词 q"] --> B["学生模型采样生成<br/>K 条候选 Rollout 轨迹"]
    B --> C["视觉优势度探针：对比教师在完整与退化图像下的输出"]
    C --> D["轨迹级重加权：基于相对优势度 Softmax 分配轨迹权重"]
    D --> E["Token 级分组 KL：高低优势度分组归一化聚合梯度"]
    E --> F["学生模型参数更新<br/>(显著增强对细粒度视觉细节的依赖)"]
```

### 关键设计

**1. 视觉优势度探针：无需标注的反事实视觉依赖度量**

为了在没有任何逐词人工标注的前提下量化学生轨迹中每个词对视觉细节的真实依赖，作者设计了反事实评测探针。对于学生生成的轨迹 $y = (y_1, \dots, y_T)$，教师模型在两个对应条件下分别评分：原图 $v$ 与破坏细粒度视觉细节的退化图像 $\tilde{v}$。其中 $\tilde{v}$ 通过将原图双线性下采样至空间分辨率的 10%、再通过最近邻插值上采样回原始尺寸获得，这种操作破坏了文字、数字、小符号等细粒度信息，但完全保留了全局布局与色彩分布，同时保持 Visual Token 数量一致，确保输出对数概率精确对齐。每个 Token 处的非负视觉优势度 $a_t$ 定义为：

$$a_t = \max\left(\log p_{\mathrm{T}}(y_t \mid v, q, y_{<t}) - \log p_{\mathrm{T}}(y_t \mid \tilde{v}, q, y_{<t}), \; 0\right)$$

若 $a_t$ 很大，说明该 Token 必须依赖图像细节才能被教师预测（如几何图中的具体标注角度）；若 $a_t \approx 0$，说明该位置属于纯语言模板或依靠模糊全局轮廓即可猜出。实证统计显示，该指标呈现极强的长尾稀疏性：Top 10% 的 Token 承载了全序列约 93% 的 VA 质量，且消融实验证明只有屏蔽这 10% 高 VA 的 Token 时模型性能才会发生断崖式下跌，确认了其承载核心视觉监督信号的地位。

**2. 轨迹级重加权：向高度视觉参与的推理路径倾斜**

即使在相同的 $(v, q)$ 输入下，学生模型采样生成的 $K$ 条兄弟轨迹也会存在显著的视觉依赖方差：有些轨迹倾向于机械套用通用语言模板，而另一些轨迹则深入引用了图像中的实体与尺寸。为了让更有价值的视觉推理路径贡献更多梯度，VA-OPD 在同组兄弟轨迹间引入了相对优势度加权。首先计算单条轨迹的平均视觉优势度 $\bar{a}^{(k)} = \frac{1}{T^{(k)}} \sum_{t=1}^{T^{(k)}} a_t^{(k)}$，并在该组 $K$ 条轨迹内进行 $z$-score 归一化：

$$\hat{z}^{(k)} = \frac{\bar{a}^{(k)} - \mu}{\sigma + \epsilon}$$

其中 $\mu$ 和 $\sigma$ 分别是当前输入提示下 $K$ 个轨迹均值的期望与标准差。随后通过温度参数 $\tau$（默认 $\tau=1.0$）的 Softmax 转化为归一化轨迹权重 $w^{(k)} = \frac{\exp(\hat{z}^{(k)}/\tau)}{\sum_{j=1}^K \exp(\hat{z}^{(j)}/\tau)}$。该设计不仅自动抑制了那些脱离图像纯靠语言先验空转的低质幻觉轨迹，还实现了不同推理路径在多模态证据利用层面的动态竞争。

**3. Token 级分组 KL：消除语言脚手架稀释的解耦归一化**

在单条轨迹内部，传统均匀 KL 散度 $\frac{1}{T} \sum_t \mathrm{KL}_t$ 的梯度按序列总长 $1/T$ 衰减，导致随着长思维链脚手架词汇的膨胀，关键视觉词的更新幅度被极度压缩。针对这一瓶颈，VA-OPD 将轨迹中的 Token 按其 $a_t$ 从高到低排序，将前 $p_v$ 比例（默认 $p_v = 0.2$）归入高优势度集合 $V^{(k)}$，剩余词归入低优势度集合 $L^{(k)}$。随后，在两个集合内部独立进行算术平均后再做线性组合：

$$\mathcal{L}_{\text{group}}^{(k)} = \lambda \cdot \frac{1}{|V^{(k)}|} \sum_{t \in V^{(k)}} \mathrm{KL}_t + (1 - \lambda) \cdot \frac{1}{|L^{(k)}|} \sum_{t \in L^{(k)}} \mathrm{KL}_t$$

其中 $\lambda \in (0, 1)$ 控制高优势度特征组的梯度权重（默认 $\lambda=0.5$）。由于各集合独立按自身长度归一化，高视觉依赖 Token 的梯度幅值仅受其自身集合大小 $|V^{(k)}|$ 与 $\lambda$ 约束，彻底脱钩于背景语言脚手架长度 $|L^{(k)}|$。在此设计下，视觉关键位置获得了充足的监督梯度，同时低优势度组依然能够维持文本流畅性与推理语法规范。

### 损失函数 / 训练策略
将轨迹级权重与 Token 级分组 KL 联合，得到针对单批提示词样本 $x=(v, q)$ 的完整端到端损失函数：

$$\mathcal{L}_{\text{VA-OPD}}(x) = \sum_{k=1}^K w^{(k)} \left[ \lambda \cdot \frac{1}{|V^{(k)}|} \sum_{t \in V^{(k)}} \mathrm{KL}(p_{\mathrm{S}}(\cdot \mid v, q, y_{<t}) \,\|\, p_{\mathrm{T}}(\cdot \mid v, q, y_{<t})) + (1 - \lambda) \cdot \frac{1}{|L^{(k)}|} \sum_{t \in L^{(k)}} \mathrm{KL}(p_{\mathrm{S}}(\cdot \mid v, q, y_{<t}) \,\|\, p_{\mathrm{T}}(\cdot \mid v, q, y_{<t})) \right]$$

在优化策略上，KL 散度的目标分布均使用教师在未退化的原图 $v$ 上的前向结果，退化图像 $\tilde{v}$ 仅用于计算用于切分与加权的标量 $a_t$，因此教师在训练中仅需额外增加一次无梯度的前向计算。训练超参数固定为 $K=4$ 采样数、批大小 16、AdamW 优化器、训练 5 个 Epoch。

## 实验关键数据

### 主实验
在 Qwen3-VL 家族（教师 8B，学生 2B，训练集 Geometry3K）的主要配置下，VA-OPD 与全套强基线在 8 个基准测试上的表现如下表所示（汇报 avg@8，温度 1.0）。

| 方法 | 数学推理 Avg | WeMath | MathVista | MathVerse | 视觉理解 Avg | HallusionB | AI2D | MMMU | MMStar | OCRBench |
|---|---|---|---|---|---|---|---|---|---|---|
| Base (学生直接评测) | 40.1 | 36.8 | 63.9 | 19.6 | 64.3 | 52.6 | 77.8 | 49.1 | 56.1 | 85.9 |
| CoT-SFT | 42.7 | 39.7 | 64.4 | 23.9 | 63.7 | 51.0 | 75.7 | 48.7 | 57.1 | 86.2 |
| Off-policy KD | 42.8 | 38.9 | 65.3 | 24.3 | 64.1 | 52.3 | 76.0 | 49.3 | 57.4 | 85.5 |
| GRPO | 44.5 | 44.1 | 64.6 | 24.9 | 65.4 | 54.0 | 77.5 | 52.9 | 57.8 | 84.8 |
| PAPO | 45.0 | 44.8 | 64.5 | 25.8 | 65.4 | 54.0 | 77.8 | 52.7 | 58.0 | 84.7 |
| Standard OPD | 45.4 | 43.3 | 63.7 | 29.1 | 64.6 | 52.0 | 75.8 | 50.9 | 59.7 | 84.7 |
| **VA-OPD (本文)** | **48.3** | **46.6** | **66.4** | **31.9** | **66.1** | **54.5** | **78.2** | **51.5** | **59.9** | **86.4** |

与最强蒸馏基线 Standard OPD 相比，VA-OPD 在全部 8 个基准上无一下跌，数学推理平均分提升 +2.9，视觉理解平均分提升 +1.5。值得注意的是，提升幅度最显著的基准高度集中在极度依赖细粒度图像辨析的任务上（如 HallusionBench +2.5、AI2D +2.4、MathVerse +2.8）。

### 消融实验与规模拓展
下表展示了在 Qwen3-VL 家族下不同教师规模（4B、8B、32B）与训练数据量（Geometry3K vs ViRL39K）下 Standard OPD 与 VA-OPD 的全维度对比。

| 教师规模 $\to$ 学生 | 训练数据集 | 方法 | 数学推理 Avg | 提升 (Math) | 视觉理解 Avg | 提升 (Visual) | MathVerse | HallusionB | AI2D |
|---|---|---|---|---|---|---|---|---|---|
| 4B $\to$ 2B | Geometry3K | OPD | 45.3 | - | 64.4 | - | 26.9 | 52.5 | 75.0 |
| 4B $\to$ 2B | Geometry3K | **VA-OPD** | **47.4** | **+2.1** | **65.2** | **+0.8** | **29.0** | **53.7** | **75.8** |
| 8B $\to$ 2B | Geometry3K | OPD | 45.4 | - | 64.6 | - | 29.1 | 52.0 | 75.8 |
| 8B $\to$ 2B | Geometry3K | **VA-OPD** | **48.3** | **+2.9** | **66.1** | **+1.5** | **31.9** | **54.5** | **78.2** |
| 32B $\to$ 2B | Geometry3K | OPD | 51.1 | - | 65.3 | - | 31.5 | 52.3 | 77.0 |
| 32B $\to$ 2B | Geometry3K | **VA-OPD** | **54.8** | **+3.7** | **67.3** | **+2.0** | **36.1** | **55.1** | **79.5** |
| 8B $\to$ 2B | ViRL39K | OPD | 46.4 | - | 65.5 | - | 29.7 | 53.6 | 75.4 |
| 8B $\to$ 2B | ViRL39K | **VA-OPD** | **50.2** | **+3.8** | **68.0** | **+2.5** | **32.7** | **55.8** | **79.5** |

针对算法核心组件的独立消融显示：
1. 仅保留轨迹级重加权时，MathVerse / HallusionBench / OCRBench 提升分别为 +1.3 / +1.2 / +0.8；
2. 仅保留 Token 级分组 KL 时，上述对应指标提升分别为 +1.8 / +1.5 / +1.1；
3. 双机制融合的完整 VA-OPD 最终实现 +2.8 / +2.5 / +1.7 的全面最高增益，表明两层粒度机制互补并存。

### 关键发现
- **增益随教师能力与数据规模单调放大**：随着教师模型由 4B 增大至 32B，数学平均增益从 +2.1 扩大至 +3.7；将数据量从 2.1K 扩增约 20 倍至 39K 时，数学与视觉平均增益分别进一步放量至 +3.8 与 +2.5，证明高质量视觉优势信号不会被更大数据稀释，反而能够更好挖掘长尾视觉关键特征。
- **训练轨迹与视觉依赖度实现真实解耦上升**：在 (全序列平均 VA, MathVerse 准确率) 坐标系中，Standard OPD 呈现近乎垂直的轨迹（准确率上升但 VA 从 0.07 仅微涨至 0.10）；而 VA-OPD 呈现向右上方的健康对角线爬升（准确率上升同时 VA 达到 0.16），表明学生模型在训练中真正习得了看图推理能力，而非表层格式复刻。
- **训练收敛速度提升 3 倍**：在 8×A100 训练耗时曲线中，VA-OPD 仅需约 6.5 小时即可达到 Standard OPD 耗时 19.3 小时才达到的最终准确率（29.1），实现了约 3.0 倍的墙钟加速，且最终性能上限显著更高。

## 亮点与洞察
- **无需额外标注的反事实视觉探针设计**：利用分辨率下采样结合最近邻上采样破坏高频细节，同时严格保持特征 Token 数与格式一致，以极其轻量的一遍前向反事实对数概率差，精确定位出占全序列极小比例的真视觉依赖点。
- **双层级解耦消除长文本推理的梯度稀释**：既在粗粒度上通过同提示多候选的相对优势度重加权引导优质搜索方向，又在细粒度上将关键视觉词与长文本思维链解耦独立归一化，解决了长思维链中多模态视觉信号被海量语言符号淹没的普遍难题。
- **对视觉幻觉抑制具备开箱即用的迁移潜力**：该框架不需要真实标注答案即可运行，能直接无缝嫁接到任何已有的在线知识蒸馏、自对齐或多模态强化学习框架中，作为通用的即插即用损失项。

## 局限与展望
- **反事实退化方式较为单一**：目前仅依赖空间分辨率下采样破坏视觉信息，对于依赖大尺度结构语义、颜色全局对比或特定逻辑图表的关系提取，可能存在探针敏感度不足的问题。
- **对纯文本捷径任务提升有限**：在部分仅凭问题语言先验即可解答较多比例题目的综合基准（如 MMStar、MMMU）上，VA-OPD 带来的相对提升较为温和。
- **未来方向**：探索区域级、物体检测框级或可学习掩码的局部反事实探针，并将 VA-OPD 理念扩展至多模态强化学习的优势估计（Advantage Estimation）中。

## 相关工作与启发
- **vs Standard OPD (Gu et al., MiniLLM / Agarwal et al., GKD)**：传统 LLM 在线蒸馏对序列全部 Token 施加无差别均匀 KL 惩罚，在纯文本场景适用但在多模态长思维链下造成严重的视觉梯度稀释；本文通过 VA 引入双层级空间解耦，填补了 VLM 在线蒸馏针对性设计的空白。
- **vs PAPO (Wang et al., 2025)**：PAPO 采用强化学习方式引入感知感知策略优化，严重依赖有监督的奖励标注；本文基于知识蒸馏范式，直接利用冻结教师的软标签分布指导学习，无需预定义环境奖励。
- **vs 推理期对比解码 (VCD / ICD)**：推理期对比解码通过对原图与加噪图做 Logits 减法来抑制幻觉，带来显著的推理时延翻倍代价；本文将反事实对比内化进离线蒸馏损失中，推理期学生模型完全保持原生单路前向，零额外推理开销。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统性揭示 VLM 在线蒸馏中的视觉梯度稀释问题，提出简单自洽的反事实探针度量与双层级解耦蒸馏方案。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 3 种教师模型规模、2 套数据集、8 个主流数学与视觉评测基准，且包含完整的轨迹演化分析与训练时效分析。
- 写作质量: ⭐⭐⭐⭐⭐ 动机与直觉阐述清晰，问题定位极其深刻准确，图表与热力图直观且具有说服力。
- 价值: ⭐⭐⭐⭐⭐ 为轻量级边缘端多模态大模型的知识蒸馏与对齐提供了坚实的范式指导，极具落地实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] PRPO: Perception-Reinforced Policy Optimization via Token-Level Dynamic Advantage Reshaping](prpo_perception-reinforced_policy_optimization_via_token-level_dynamic_advantage.md)
- [\[NeurIPS 2026\] Beyond SFT-to-RL: Pre-Alignment via Black-Box On-Policy Distillation for Multimodal LLMs](https://papernotes.org/NeurIPS2026/multimodal_vlm/beyond_sft_to_rl_pre_alignment_via_black_box_on_policy_distillation_for_multimod/)
- [\[NeurIPS 2026\] Learn where to Click from Yourself: On-Policy Self-Distillation for GUI Grounding](learn_where_to_click_from_yourself_on_policy_self_distillation_for_gui_grou.md)
- [\[NeurIPS 2026\] Beyond SFT-to-RL: Pre-alignment via Black-box On-policy Distillation for Multimodal RL](beyond_sft-to-rl_pre-alignment_via_black-box_on-policy_distillation_for_multimod.md)
- [\[NeurIPS 2026\] Towards On-Policy Data Evolution for Visual-Native Multimodal Deep Search Agents](towards_on-policy_data_evolution_for_visual-native_multimodal_deep_search_agents.md)

</div>

<!-- RELATED:END -->
