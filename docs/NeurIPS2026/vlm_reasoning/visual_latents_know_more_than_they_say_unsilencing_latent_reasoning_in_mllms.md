---
title: >-
  [论文解读] Visual Latents Know More Than They Say: Unsilencing Latent Reasoning in MLLMs
description: >-
  [NeurIPS 2026][VLM Reasoning][多模态大模型] 针对多模态大语言模型在潜空间推理中自回归目标对输入视觉特征产生捷径依赖、致使高质量视觉潜变量被边缘化（Silenced Visual Latents）的病理现象，本文提出一种完全冻结基座权重、在测试时对视觉潜变量执行对比热身与置信度渐进奖励优化的两阶段免训练推理增强框架。
tags:
  - "NeurIPS 2026"
  - "VLM Reasoning"
  - "多模态大模型"
  - "潜空间推理"
  - "视觉思维链"
  - "测试时优化"
  - "注意力捷径"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/vlm_reasoning/visual_latents_know_more_than_they_say_unsilencing_latent_reasoning_in_mllms/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/vlm_reasoning/visual_latents_know_more_than_they_say_unsilencing_latent_reasoning_in_mllms/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Visual Latents Know More Than They Say: Unsilencing Latent Reasoning in MLLMs

**会议**: NeurIPS 2026  
**arXiv**: [2605.02735](https://arxiv.org/abs/2605.02735)  
**OpenReview**: [https://openreview.net/forum?id=RT4EGzFy8o](https://openreview.net/forum?id=RT4EGzFy8o)  
**领域**: 多模态推理  
**关键词**: 多模态大模型、潜空间推理、视觉思维链、测试时优化、注意力捷径  
**网页版**: [https://papernotes.org/NeurIPS2026/vlm_reasoning/visual_latents_know_more_than_they_say_unsilencing_latent_reasoning_in_mllms/](https://papernotes.org/NeurIPS2026/vlm_reasoning/visual_latents_know_more_than_they_say_unsilencing_latent_reasoning_in_mllms/)  

## 一句话总结
针对多模态大语言模型在潜空间推理中自回归目标对输入视觉特征产生捷径依赖、致使高质量视觉潜变量被边缘化（Silenced Visual Latents）的病理现象，本文提出一种完全冻结基座权重、在测试时对视觉潜变量执行对比热身与置信度渐进奖励优化的两阶段免训练推理增强框架。

## 研究背景与动机
多模态大语言模型（MLLMs）在图表问答、科学推理和具身感知等任务中展现出了强大的跨模态理解能力。为了进一步提升复杂视觉推理的精度，显式思维链（CoT）与视觉草稿本（Visual Sketchpad）等方法先后引入了长文本推理步骤或像素级图像中间生成。然而，文本离散 token 的表达带宽受限，且自回归展开会大幅拉长上下文长度；而显式像素生成计算开销过于高昂。基于连续向量空间的潜空间推理（Latent Reasoning，如 Coconut、LVR、CoVT）由此兴起，它通过引入少量连续的视觉潜变量 token，无需生成具体的像素或冗长文字即可紧凑编码高维视觉先验。

然而，现有的潜空间视觉推理范式普遍存在一种被长期忽视的联合优化病理性失调。在现行训练框架下，模型参数同时承担两个相互竞争的损失目标：一是使视觉潜变量对齐显式线索（如 ROI 或分割图）的特征对齐目标，二是确保最终文本回答准确的自回归预测目标。分析表明，随着训练步数推移，视觉潜变量表征与视觉证据的对齐质量稳步上升，但模型的最终推理准确率却频繁震荡。更深入的注意力与 Logit 诊断揭示，在共享的参数空间内，自回归预测损失极易倾向于直接利用原始视觉输入这道捷径，并将原本应承载推理机制的潜变量 token 压缩退化为类似 `<latent_end>` 的无语义过渡符。结果导致视觉潜变量虽然具备丰富表征却在最终决策中失去话语权，即“被沉默的视觉潜变量”（Silenced Visual Latents）。

解决该矛盾的关键切入点在于将潜变量的语义对齐与自回归回答解耦。既然联合微调会导致参数在捷径诱导下牺牲潜变量，不如保持多模态基座模型的全部参数冻结，在测试时直接针对当前样本对潜变量连续向量展开即时优化。**核心 idea：冻结 MLLM 骨干网络参数，在测试推理阶段实施先通过查询引导的对比式潜变量-视觉对齐完成表征热身、再通过促进预测熵逐层递减的置信度渐进奖励执行强化探索的两阶段免微调优化，彻底释放视觉潜变量被压制的推理潜能。**

## 方法详解

### 整体框架
本文提出的方法在测试推理期运行，无需任何反向传播更新模型主干参数 $\bm{\theta}$。输入由视觉 token 序列 $\mathcal{V}=(\bm{v}_1, \dots, \bm{v}_N)$ 与文本查询 $\mathcal{Q}$ 组成。在生成最终答案 $\mathcal{A}$ 之前，模型预先分配 $K$ 个连续潜变量槽位 $\mathcal{H}=(\bm{h}_1, \dots, \bm{h}_K)$（用特殊的定界符包围）。整个推理框架分为两个阶段：第一阶段（Stage I: 视觉潜变量热身）根据文本查询对所有图像 patch 的注意力打分构建正负样本块，引导各潜变量分散对齐到任务相关的视觉区域；第二阶段（Stage II: 潜变量至答案强化）以第一阶段输出为基准，利用无梯度进化策略和置信度渐进奖励迭代探索潜变量连续空间，驱动潜变量序列呈现由模糊到笃定的递进推理态，最后解码出准确的回答文本。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入多模态上下文<br/>图像补丁序列 + 文本查询"] --> B["阶段1：查询引导对比热身<br/>跨层注意力打分与分块正负对比"]
    B --> C["阶段2：置信度渐进强化<br/>预测熵逐级递减奖励与NES探索"]
    C --> D["自回归答案解码<br/>冻结基座依赖激活潜变量生成输出"]
```

### 关键设计

**1. 查询引导的块状对比潜变量热身：消除无监督噪声并规避潜变量坍缩**

现有潜变量对齐大多仅施加单向的正向相似度约束，导致潜变量容易被背景噪声干扰，且无法区分哪些视觉 patch 真正服务于当前问题。为此，Stage I 首先提取所有层与头在文本查询 $\mathcal{Q}$ 范围内的注意力权重矩阵 $\bm{A}$，计算查询对每个图像 patch $\bm{v}_n$ 的平均注意力相关性得分：
$$s_n = \frac{1}{|\mathcal{I}_{\mathcal{Q}}|}\sum_{q\in\mathcal{I}_{\mathcal{Q}}}\bm{A}_{q,n}$$
随后将所有图像 patch 依据得分降序排列。若所有潜变量 $\bm{h}_k$ 共享同一组高分 patch，容易造成所有潜变量坍缩到同一局部特征。该设计将排列后的 patch 划分为互不重叠的块，为每个潜变量 $\bm{h}_k$ 分配专属的正样本集合 $\mathcal{P}_k$ 与负样本集合 $\mathcal{N}_k$。通过带样本规模补偿因子 $\beta$ 的对比损失优化潜变量：
$$\mathcal{H}_{\mathrm{sft}}^{*} = \arg\min_{\mathcal{H}} \left( -\frac{1}{K}\sum_{k=1}^K \log \frac{\beta \sum_{\bm{v}\in\mathcal{P}_k} \exp(\mathrm{sim}(\bm{h}_k, \bm{v})/\tau)}{\sum_{\bm{v}\in\mathcal{P}_k \cup \mathcal{N}_k} \exp(\mathrm{sim}(\bm{h}_k, \bm{v})/\tau)} \right)$$
该机制在仅迭代少量步数（默认 5 步）的情况下，不仅显著滤除了无关视觉杂质，而且确保了各潜变量关注不同子区域的多样性。

**2. 潜变量至答案的置信度渐进奖励强化：强迫输出概率路由贯穿推理链条**

虽然 Stage I 提升了潜变量的语义富集度，但若模型在生成答案时仍绕过潜变量走视觉捷径，推理增强依然会失效。Stage II 针对潜变量利用率进行定向驱动。直觉上，一个合理的内在推理链条应当随着思考深入而逐步消除歧义、变得愈发确信。因此，设计在潜变量序列上评估每一步前 $\delta$ 个候选 token 的预测熵 $\mathcal{E}^{(k)} = -\sum_{j=1}^{\delta} \tilde{p}_j^{(k)} \log \tilde{p}_j^{(k)}$，并构建非负的置信度单调递增奖励：
$$R(\tilde{\mathcal{H}}) = \frac{1}{K-1} \sum_{k=1}^{K-1} \max\left(0, \mathcal{E}^{(k)} - \mathcal{E}^{(k+1)}\right)$$
该奖励严格惩罚熵增或停滞，奖赏从 $\bm{h}_1$ 到 $\bm{h}_K$ 不确定性持续减小的动态状态。优化过程从 Stage I 的产物 $\mathcal{H}_{\mathrm{sft}}^{*}$ 出发，在冻结的骨干网络上施加高斯扰动 $\bm{\epsilon}_i \sim \mathcal{N}(\bm{0}, \sigma_i^2 \bm{I})$，并借助自然进化策略（NES）估算连续潜空间的梯度方向：
$$\mathcal{H}_{i+1} = \mathcal{H}_i + \frac{\alpha}{\sigma_i^2} \cdot R(\tilde{\mathcal{H}}_i) \cdot \bm{\epsilon}_i$$
伴随扰动半径 $\sigma_i$ 的几何衰减，算法有效跳出了局部解并保留全过程奖励最高的状态 $\mathcal{H}^*$，强迫最终生成的首个回答 token 必须承接潜变量收敛后的高确定性表征。

### 损失函数 / 训练策略
本方法属于全流程测试时优化（Inference-time Optimization / Test-time Compute），基座模型权重在整套运行中保持 100% 冻结。默认潜变量长度 $K=4$。Stage I 的对比对齐超参数设定为正样本块大小 $\texttt{pos\_num}=2$、负样本块大小 $\texttt{neg\_num}=4$、温度系数 $\tau=0.07$、平衡系数 $\beta=3.0$，迭代步数 $N_{\mathrm{sft}}=5$。Stage II 采用前 $\delta=10$ 的截断分布计算熵，扰动探索步数 $N_{\mathrm{rl}}=15$，衰减步长配合 NES 更新，整体单样本测试时优化在两张 NVIDIA H100 GPU 上极速收敛，无额外显存训练开销。

## 实验关键数据

### 主实验
论文在涵盖细粒度视觉感知、空间视觉推理、综合多模态以及几何数学等维度的 8 大主流评测基准上进行了评估。基座采用 Qwen2.5-VL-7B 与 Qwen2.5-VL-3B，并广泛对比了非潜变量 CoT（MCoT、CCoT、ICoT）与训练式潜变量模型（Monet、CoVT、LVR 等）。

| 数据集 | 指标 | 本文 (Qwen2.5VL-7B) | Vanilla 基线 | 提升 | 次优方法 |
|---|---|---|---|---|---|
| Counting | Accuracy (%) | **68.33** | 65.00 | +3.33 | 68.33 (LVR / ICoT) |
| IQTest | Accuracy (%) | **31.33** | 22.67 | +8.66 | 30.67 (CoVT) |
| Relative Reflectance (RR) | Accuracy (%) | **44.78** | 38.90 | +5.88 | 43.28 (CCoT) |
| MMVP | Accuracy (%) | **73.00** | 68.67 | +4.33 | 72.67 (CoVT) |
| Hull-Bench | Accuracy (%) | **67.30** | 65.40 | +1.90 | 66.67 (LVR) |
| ScienceQA | Accuracy (%) | **84.20** | 82.30 | +1.90 | 83.90 (MCoT) |
| MM-Star | Accuracy (%) | 61.80 | 59.30 | +2.50 | **62.00** (CoVT) |
| MM-Vista | Accuracy (%) | 63.70 | 58.70 | +5.00 | **64.30** (CoVT) |

在 Qwen2.5-VL-3B 上，本文方法在全套 8 个基准上均刷新为最优或次优水平（例如 IQTest 从 24.67% 提升至 32.00%，RR 从 32.84% 提升至 38.06%）。进一步迁移到开源前沿推理基座（VLAA-Thinking-7B 与 R1-OneVision-7B）时，本文方法在 R1-OneVision-7B 的 IQTest 上取得了高达 +14.00% 的突破性跃升（从 22.67% 到 36.67%），证明了其强大的模型通用性。

### 消融实验
论文在 Qwen2.5-VL-7B 骨干上系统性消融了双阶段流水线的各组成部分，并评估了潜变量长度 $K$ 的扩展表现：

| 配置 | MMVP (%) | Hull-Bench (%) | ScienceQA (%) | MM-Vista (%) | 说明 |
|---|---|---|---|---|---|
| 原始 Vanilla 模型 (Stage I ○, Stage II ○) | 68.67 | 65.40 | 82.30 | 58.70 | 无潜变量优化 |
| 仅 Stage I 对比热身 (Stage I ✓, Stage II ○) | 72.00 (+3.33) | 66.25 (+0.85) | 83.40 (+1.10) | 62.10 (+3.40) | 仅提升潜变量表征语义质量 |
| 完整双阶段框架 (Stage I ✓, Stage II ✓) | **73.00** (+4.33) | **67.30** (+1.90) | **84.20** (+1.90) | **63.70** (+5.00) | 语义对齐与回答利用率协同发挥 |

在潜变量序列长度 $K$ 的扩展性实验中（MMVP 基准）：
- $K=0$（Vanilla）：68.67%
- $K=2$：本文 72.33%（对比 LVRRF 70.33%）
- $K=4$：本文 73.00%（对比 LVRRF 71.33%）
- $K=10$：本文 **73.67%**（对比 LVRRF 71.67%，后者迅速饱和并停滞）

### 关键发现
- **两阶段互补性显著**：Stage I 专注于提纯视觉潜变量内容，Stage II 专注于激活推理路由。仅使用 Stage I 虽能带来一定涨点，但叠加 Stage II 才能使潜变量的利用率最大化。
- **破解潜推理长度饱和瓶颈**：以往基于联合训练的方法（如 LVR）在增大潜变量数量 $K$ 时性能极快出现瓶颈，而本文的免训练测试时搜索方法能够稳定随着 $K$ 的增长（从 2 延伸至 10）持续释放更强推理收益，证明潜变量容量得到了真实调用。
- **注意力权重真实转移**：自注意力图可视化证实，经过双阶段优化后的潜变量在答案生成位置所获得的注意力显著超过原始视觉输入，彻底扭转了基座模型依赖表面视觉捷径的倾向。
- **卓越的输出 token 效率**：在精度增益与生成 token 数的效能比测试中，本文取得了 +0.75 的最优评分，远高于传统需要冗长文本输出的 CoT 方法。

## 亮点与洞察
- **深刻指出联合微调的隐式缺陷**：精准抓住了多模态潜空间推理中表征对齐与自回归损失相互拉扯、促使潜变量退化为占位过渡符的“Silenced Visual Latents”本质病理。
- **解耦思路直击痛点**：避开了繁复高昂的联合参数训练与超参数权衡，以极简优雅的测试时连续空间局部扰动搜索（NES）达成语义提升与利用率强化，即插即用。
- **置信度渐进奖励范式**：利用前向熵减的单调性作为潜变量推理是否由浅入深的自监督无标签信号，可直接迁移推广到各种跨模态连续推理场景中。

## 局限与展望
- **测试期额外计算时延**：由于每个样本在推理时均需要执行 $5+15=20$ 步的前向与扰动计算，相比单次贪婪前向增加了推理延迟，在高吞吐在线服务场景下需要权衡。
- **离散超参数的敏感性**：patch 分块选择数量（如 $\texttt{pos\_num}=2$）与扰动学习率等对部分域迁移仍存在经验超参依赖。
- **未来向具身与视频推理扩展**：当前实验集中在静态图像理解与几何推理，未来可进一步拓展至长视频连续时序与具身空间决策中的潜变量控制。

## 相关工作与启发
- **vs LVR / CoVT 等微调潜空间方法**：LVR 和 CoVT 依赖昂贵的标注数据（ROI、深度图、轮廓图）联合更新模型全部或部分权重，容易在自回归损失支配下弱化潜变量；本文保持基座全冻结，完全在测试时优化潜变量，有效保护了语言先验并根除了参数捷径。
- **vs 显式多模态 CoT（如 MCoT, CCoT）**：传统显式思维链容易在细粒度感知任务上产生严重的幻觉累积，导致甚至落后于直接回答；本文利用高维度连续向量直接在潜空间整合视觉特征，既省去了离散文本的 token 开销，又保持了更高的视觉保真度。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次揭示并严密论证了潜空间推理中视觉潜变量被联合优化“沉默”的现象，并给出了免微调的解耦方案。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 4 大类 8 个代表性基准、4 款前沿多模态大模型，消融实验设计清晰周密。
- 写作质量: ⭐⭐⭐⭐⭐ 问题分析深刻生动，理论机制与算法流程层层递进，插图逻辑严整。
- 价值: ⭐⭐⭐⭐⭐ 为轻量化、即插即用型的多模态模型测试时推理能力（Test-Time Compute）探索提供了极具启发性的技术路线。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] What’s Holding Back Latent Visual Reasoning?](whats_holding_back_latent_visual_reasoning.md)
- [\[NeurIPS 2026\] More Than Meets the Eye? Uncovering the Reasoning-Planning Disconnect in Training Vision-Language Driving Models](more_than_meets_the_eye_uncovering_the_reasoning-planning_disconnect_in_training.md)
- [\[NeurIPS 2026\] What MLLMs Learn about When they Learn about Multimodal Reasoning](what_mllms_learn_about_when_they_learn_about_multimodal_reasoning.md)
- [\[NeurIPS 2026\] Does Seeing More Mean Knowing More? Mono-Anchored Advantage Normalization for Multi-Source Visual Reasoning](https://papernotes.org/NeurIPS2026/vlm_reasoning/does_seeing_more_mean_knowing_more_mono_anchored_advantage_normalization_for_mul/)
- [\[NeurIPS 2026\] Visual Enhanced Depth Scaling for Multimodal Latent Reasoning](https://papernotes.org/NeurIPS2026/vlm_reasoning/visual_enhanced_depth_scaling_for_multimodal_latent_reasoning/)

</div>

<!-- RELATED:END -->
