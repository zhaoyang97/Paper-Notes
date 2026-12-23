---
title: >-
  [论文解读] Tapered Language Models
description: >-
  [ICLR 2027][预训练][渐缩语言模型] 本文提出渐缩语言模型（TLM），在不增加总参数量和计算量（FLOPs）的前提下，通过余弦衰减调度将 MLP 中间维度随网络深度从宽到窄平滑递减，在 4 种主流语言模型架构与 3 个参数规模上稳定降低了困惑度并提升了下游常识推理表现。 现代语言模型在 token 混合机制上百花…
tags:
  - "ICLR 2027"
  - "预训练"
  - "渐缩语言模型"
  - "深度容量分配"
  - "MLP 宽度调度"
  - "残差流分析"
  - "预训练架构"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_pretraining/tapered_language_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_pretraining/tapered_language_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Tapered Language Models

**会议**: ICLR 2027  
**arXiv**: [2606.23670](https://arxiv.org/abs/2606.23670)  
**OpenReview**: [https://openreview.net/forum?id=6AW6w2aEoB](https://openreview.net/forum?id=6AW6w2aEoB)  
**领域**: 预训练  
**关键词**: 渐缩语言模型, 深度容量分配, MLP 宽度调度, 残差流分析, 预训练架构  
**网页版**: [https://papernotes.org/ICLR2027/llm_pretraining/tapered_language_models/](https://papernotes.org/ICLR2027/llm_pretraining/tapered_language_models/)  

## 一句话总结
本文提出渐缩语言模型（TLM），在不增加总参数量和计算量（FLOPs）的前提下，通过余弦衰减调度将 MLP 中间维度随网络深度从宽到窄平滑递减，在 4 种主流语言模型架构与 3 个参数规模上稳定降低了困惑度并提升了下游常识推理表现。

## 研究背景与动机
现代语言模型在 token 混合机制上百花齐放，涵盖了标准 Transformer、门控注意力（Gated Attention）、线性循环与状态空间模型（如 Mamba、RWKV、xLSTM）以及测试时记忆架构（如 Titans、Hope-attention），但它们共享同一套基本骨架：由 $L$ 个结构完全相同的层堆叠而成，每层由一个 token 混合模块和一个前馈网络（MLP）组成。自原始 Transformer 提出以来，参数容量在各层之间均匀分配一直是默认约定，随着模型规模扩张数个数量级，这一均匀假设却极少受到系统审视。

然而，来自多个独立方向的实证证据持续指向相反的事实：网络各层对最终输出的贡献高度不均匀。早退（early-exit）与层跳过（layer-skipping）研究表明残差流往往在远未到达末层时就已收敛到最终预测；结构化冗余分析（如 ShortGPT 等剪枝研究）发现移除深层对模型性能的损害远小于浅层；可解释性研究则指出浅层 MLP 负责捕捉表层句法模式，而深层更多进行语义精炼。由此产生了一个直观的架构矛盾：既然各层所需的有效表征容量随深度递减，继续将占参数主体的 MLP 宽度在所有层上拉平，势必造成浅层容量不足而深层参数闲置。

作者首先在 440M 参数的 Transformer 上做了三段式等预算对照实验，将网络均分为早、中、晚三组并重新分配 MLP 宽度：结果“前宽后窄”比均匀基线降低 0.32 困惑度（15.96 vs. 16.28），而“前窄后宽”则骤升至 17.29，“中间宽”也退化至 16.61。这一悬殊的不对称性说明容量并非可随意均摊的被动资源。**核心 idea：在总参数量与计算量严格不变的约束下，用平滑单调递减的余弦曲线沿深度渐缩每层 MLP 中间宽度（前宽后窄），使参数容量与各层向残差流写入新信息的实际需求对齐。**

## 方法详解

### 整体框架
渐缩语言模型（Tapered Language Models, TLMs）针对由 $L$ 个解码器块堆叠而成的语言模型骨架，保持残差流维度、注意力头数、键值维度以及 token 混合模块完全不变，仅将原本在所有层上恒定为 $d_{\text{ff}}^{\text{baseline}}$ 的 MLP 中间维度替换为随层索引单调递减的序列 $d_{\text{ff}}(l)$。在固定总参数量与总 FLOPs 约束下，方法通过平滑衰减调度确定各层目标宽度并做 16 倍数硬件对齐微调，随后直接在标准预训练管线下端到端训练；此外，作者还提出基于残差流余弦相似度的层间新颖度度量，从机理上验证为何深层 MLP 冗余度更高、应将容量前置。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["均匀基线骨干<br/>L 层 × 固定 MLP 宽度"] --> B["固定预算的深度单调渐缩原理<br/>均值守恒约束 + 前宽后窄"]
    B --> C["平滑衰减调度与硬件对齐实现<br/>余弦调度 1.50→0.50 + 16 倍数取整"]
    C --> D["标准预训练与多架构评估<br/>Transformer / Gated / Hope / Titans"]
    A -.-> E["层间新颖度度量与残差对齐分析<br/>计算各层更新与残差流余弦相似度"]
    E -.->|机理印证容量前置| B
```

### 关键设计

**1. 固定预算的深度单调渐缩原理：打破各层均摊容量的默认假设**

标准解码器块每层依次经过 token 混合模块 $\mathcal{M}_l$ 与前馈网络 $\mathcal{F}_l$ 更新残差流，其中标准 FFN 参数量为 $2 d d_{\text{ff}}$，门控变体（如 SwiGLU）为 $3 d d_{\text{ff}}$，二者在参数量和前向/反向 FLOPs 上均与中间宽度 $d_{\text{ff}}$ 呈严格线性关系。同时，MLP 宽度独立于残差流维度 $d$ 和各类 token 混合模块，改动它不会破坏注意力头、循环状态或记忆模块的接口。因此，TLM 将一般性的“深度渐缩”原则实例化到 MLP 宽度上，要求各层宽度满足单调不增且全局均值等于基线宽度：

$$
d_{\text{ff}}(l+1) \le d_{\text{ff}}(l)\quad (\forall l), \qquad \frac{1}{L}\sum_{l=0}^{L-1} d_{\text{ff}}(l) = d_{\text{ff}}^{\text{baseline}}
$$

这一均值守恒约束不仅保证总参数量与均匀基线完全一致，也自动保证了训练与推理总 FLOPs 不变——本质上是把计算与参数从利用不足的深层零成本迁移到特征变换最密集的浅层。虽然该原则同样适用于注意力头数、KV 维度、循环状态大小或 MoE 专家数等维度，但 MLP 凭借参数占比最高且接口解耦的特点，成为跨架构最干净的切入点。

**2. 平滑衰减调度与硬件对齐实现：消除块间跳变并兼顾加速卡效率**

前导实验中的三段式分配虽证明了前宽后窄有效，但在分组边界存在剧烈的宽度跳变。为了获得平滑过渡，作者以首层宽度 $d_{\text{start}}$ 和末层宽度 $d_{\text{end}}$（$d_{\text{start}} > d_{\text{end}}$）为端点，对比了线性（Linear）、余弦（Cosine）与 Sigmoid 三种连续衰减调度。线性调度全程等速率下降但两端缺乏缓冲平台；Sigmoid 调度（陡度 $k=10$）将变化高度集中在网络中点附近，导致大多数层聚集在两端形成近二值分配；而半余弦调度在首尾均保留平缓过渡区，并在中段自然覆盖最丰富的中间宽度梯度：

$$
d_{\text{ff}}(l) = d_{\text{end}} + \frac{d_{\text{start}} - d_{\text{end}}}{2}\left(1 + \cos\frac{\pi l}{L-1}\right)
$$

在工程实现上，为确保 GPU/加速器上的矩阵乘法效率，调度生成的每层宽度会向最近的 16 的倍数取整；同时将首末两层精确锁定为 $d_{\text{start}}$ 和 $d_{\text{end}}$，再对中间层以 16 为步长微调，从而在严格保持单调递减的前提下使各层宽度均值精确满足预算守恒方程。

**3. 层间新颖度度量与残差对齐分析：揭示深层 MLP 冗余的几何机理**

为了解释为何前宽后窄有效而反向分配大幅恶化，作者直接探测预训练均匀模型中每一层向残差流写入了多少“新方向”的信息。记进入第 $l$ 层的残差状态为 $h_l$，经 token 混合后的中间状态为 $z_l = h_l + \mathcal{M}_l(h_l)$，层输出为 $h_{l+1} = z_l + \mathcal{F}_l(z_l)$，作者在 token 维度上平均计算完整块更新和纯 MLP 更新与输入残差 $h_l$ 的余弦相似度：

$$
\rho_l^{\text{block}} = \cos\bigl(h_{l+1} - h_l,\, h_l\bigr), \qquad \rho_l^{\text{MLP}} = \cos\bigl(\mathcal{F}_l(z_l),\, h_l\bigr)
$$

这里统一以未归一化的 $h_l$ 作为参考方向，避免 LayerNorm 对 $z_l$ 引入方向畸变。当 $\rho \approx 0$ 时，该层正在向残差流写入正交的新特征；当 $\rho > 0$ 且随深度上升时，说明该层主要是在强化残差流中已有的方向而非计算新特征。在 GPT-2 系列（124M 至 1.5B）上的实测显示，两者在浅中层均处于低值，随后在网络后半段持续攀升，且纯 MLP 的单调正相关性比整块更紧密（$r \in [0.49, 0.71]$ vs. $r \in [0.27, 0.71]$）。这直接说明深层 MLP 在均匀宽度下并未充分利用额外隐藏维度的表达力，渐缩正是通过回收这部分冗余维度来扩充仍在写入正交特征的浅层。

### 损失函数 / 训练策略
方法完全沿用标准自回归语言建模交叉熵损失，不引入任何额外正则项或辅助目标。所有实验使用 Llama 3 分词器（词表大小 32K）、4K 训练序列长度，440M / 760M / 1.3B 模型分别在 30B / 50B / 100B token 上从头预训练。优化器采用 AdamW，配合余弦学习率退火（峰值学习率 $4\times 10^{-4}$）、权重衰减 0.1、全局批大小 0.5M token。均匀基线与渐缩模型的所有优化与训练超参数完全一致，唯一变量即为每层 MLP 中间宽度。

## 实验关键数据

### 主实验
作者在 440M Transformer 上选定余弦调度与 $d_{\text{start}}/d_{\text{end}} = 1.50/0.50$ 后，**不做任何重新调参**，直接迁移至 4 种 token 混合机制截然不同的架构（Transformer++、Gated Attention、Hope-attention、Titans）以及 760M（50B tokens）和 1.3B（100B tokens）两个更大规模。评测涵盖分布外困惑度（WikiText、LAMBADA）与 8 项常识推理基准（LAMBADA 准确率、PIQA、HellaSwag、WinoGrande、ARC-e、ARC-c、SIQA、BoolQ）的平均准确率。

| 规模 / 架构 | WikiText ppl ↓ | LAMBADA ppl ↓ | 8 项常识推理均分 ↑ | 均分提升 |
|-------------|----------------|---------------|-------------------|----------|
| 760M Transformer++（均匀） | 21.86 | 22.29 | 52.25 | — |
| 760M Transformer++ + Tapered | **21.42** | **21.25** | **52.84** | +0.59 |
| 760M Gated Attention（均匀） | 20.74 | 21.85 | 52.61 | — |
| 760M Gated Attention + Tapered | **19.98** | **21.44** | **52.88** | +0.27 |
| 760M Hope-attention（均匀） | 20.62 | 21.29 | 53.69 | — |
| 760M Hope-attention + Tapered | **20.50** | **21.07** | **54.05** | +0.36 |
| 760M Titans（均匀） | 21.58 | 23.09 | 52.30 | — |
| 760M Titans + Tapered | **20.77** | **22.92** | **53.29** | +0.99 |
| 1.3B Transformer++（均匀） | 17.39 | 17.62 | 56.05 | — |
| 1.3B Transformer++ + Tapered | **17.17** | **16.93** | **56.38** | +0.33 |
| 1.3B Gated Attention（均匀） | 16.03 | 14.26 | 56.51 | — |
| 1.3B Gated Attention + Tapered | **15.92** | **14.11** | **56.80** | +0.29 |
| 1.3B Hope-attention（均匀） | **15.91** | 15.48 | 56.95 | — |
| 1.3B Hope-attention + Tapered | 15.94 | **14.92** | **57.05** | +0.10 |
| 1.3B Titans（均匀） | 16.05 | 14.19 | 56.73 | — |
| 1.3B Titans + Tapered | **15.76** | **14.04** | **57.08** | +0.35 |

此外，附录 A 的大海捞针（NIAH）长上下文检索评测（S-NIAH-1/2/3 与 MQ-NIAH，覆盖 4K/8K/16K 长度）表明，渐缩不会损害长上下文能力，反而普遍持平或小幅领先，尤其在难度最高的单元格收益更明显（如 Titans 在 16K S-NIAH-3 上由 18.2 升至 20.4，8K MQ-NIAH 由 19.2 升至 21.0）。

### 消融实验
在 440M Transformer（均匀基线分布内验证困惑度 **16.28**）上对 5 组宽度比 × 3 种衰减调度进行了完整网格搜索，总参数与 FLOPs 严格一致：

| 宽度范围（$\times d_{\text{ff}}^{\text{baseline}}$） | Cosine ppl ↓ ($\Delta$) | Linear ppl ↓ ($\Delta$) | Sigmoid ppl ↓ ($\Delta$) | 说明 |
|--------------------------------------------------------|--------------------------|--------------------------|--------------------------|------|
| $1.25 \rightarrow 0.75$ | 15.18 (-1.10) | 15.96 (-0.32) | 16.44 (+0.16) | 幅度偏温和，未充分释放红利 |
| $1.375 \rightarrow 0.625$ | 14.59 (-1.69) | 15.80 (-0.48) | 16.44 (+0.16) | Cosine 显著领先 |
| **$1.50 \rightarrow 0.50$** | **14.44 (-1.84)** | 15.96 (-0.32) | 16.12 (-0.16) | Cosine 达到 U 形最优谷底 |
| $1.625 \rightarrow 0.375$ | 14.59 (-1.69) | 15.64 (-0.64) | 15.96 (-0.32) | 过度挤压深层，Cosine 开始回升 |
| $1.75 \rightarrow 0.25$ | 15.49 (-0.79) | 16.28 (0.00) | 17.12 (+0.84) | 末层严重饥饿，Sigmoid 明显退化 |

在前导三段式等预算对照中（同为 440M Transformer），均匀基线为 16.28，前宽后窄（wider-early）为 **15.96**（-0.32），中间宽（wider-middle）为 16.61（+0.33），后宽前窄（wider-late）为 17.29（+1.01）。

### 关键发现
- **调度曲线的几何形态决定收益上限**：在全部 5 组宽度比下均严格满足 Cosine < Linear < Sigmoid；即便 Cosine 最差配置（15.49）也优于 Linear 最佳配置（15.64），说明平滑两端平台加渐进过渡显著优于匀速下降或近阶跃切换。
- **宽度比呈现清晰的 U 形权衡**：Cosine 在 $1.50 \rightarrow 0.50$ 处达到最优（相比基线大降 1.84 困惑度）；过小则无法充分利用层间不对称性，过大（如 $1.75 \rightarrow 0.25$）则会饿死深层精炼能力。
- **零调参跨架构、跨规模稳定迁移**：全部 8 组主实验对比中，常识推理平均分 8/8 胜出，LAMBADA 困惑度 8/8 改善，WikiText 困惑度 7/8 改善，且收益在 1.3B 规模下并未衰减，说明这是一种与具体 token 混合器无关的通用深度先验。

## 亮点与洞察
- **零成本的“免费午餐”架构杠杆**：仅改变每层 MLP 中间宽度的静态配置，不改训练目标、不加推理路由、不增参数与 FLOPs，却能在四大架构家族上带来一致增益，落地门槛极低。
- **从现象到机理的闭环叙事**：作者先用三段式对照锁定“前宽后窄”方向，再用平滑调度和 16 倍数对齐落地，最后通过残差流更新余弦相似度（$\rho_l^{\text{MLP}}$）在独立预训练的 GPT-2 家族上给出清晰几何解释，逻辑严密且有说服力。
- **高度可迁移的通用设计原则**：渐缩思想不仅限于语言模型的 MLP 宽度，也可直接迁移至注意力头数、KV 缓存维度、循环状态规模、MoE 各层专家数量，以及同样沿用均匀深度的 ViT、DiT 与多模态骨干网络。

## 局限与展望
- **仅在单一小规模模型上做过超参搜索**：作者承认宽度比与调度选择仅在 440M Transformer 上扫描，直接冻结迁移到 760M/1.3B 与其他架构虽证明了鲁棒性，但各架构或更大规模下的真正最优渐缩比很可能随层数、宽度比和训练量偏移。
- **实验规模与系统效率评估仍有扩展空间**：当前验证止步于 1.3B 参数与 100B token，尚未验证 7B–70B 级大模型在长程训练及后训练（SFT/RL）阶段的表现；此外，各层 MLP 尺寸异构对流水线并行（Pipeline Parallelism）负载均衡与静态图编译/显存复用的实际吞吐影响未作系统评测。
- **后续改进方向**：一是系统探索联合渐缩（如同时渐缩 MLP 宽度与注意力头/KV 维度，或按深度渐缩 MoE 专家数），二是在不同深度与宽度配比下拟合渐缩比的缩放定律（scaling law）。

## 相关工作与启发
- **vs Layer-wise Scaling（DeLighT、Baroian & Notebomer 2025、Ikeda et al. 2025）**：前人工作要么同时改动多组维度（头数与 FFN 混调）、要么采用非等成本基线或直接关闭部分层 FFN（改变了有效深度），导致结论相互矛盾（甚至偏向中间层）；本文保持所有层激活并单控 MLP 宽度与严格等预算，清晰确立了“平滑前宽后窄”的结论。
- **vs 动态稀疏与推理路由（Mixture-of-Depths、MoE、LayerSkip）**：这些方法按 token 动态分配计算或在推理时跳层，带来路由开销或负载不均；TLM 属于静态深度先验，与 MoE 等按 token 分配的方法正交，理论上可以直接叠加。
- **vs 后训练剪枝（ShortGPT、SliceGPT、LASER）**：后训练方法依赖先训完均匀模型再做层裁剪或低秩近似并辅以微调；TLM 将深层冗余的认知前移到预训练架构设计阶段，从源头避免浪费计算。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 思路极其简洁却直击长期被忽视的均匀深度默认假设，并辅以干净的残差流几何分析。
- 实验充分度: ⭐⭐⭐⭐☆ 跨 4 种截然不同的架构、3 个规模以及长上下文 NIAH 做了严格等预算验证，唯独缺少 7B+ 规模与系统吞吐测试。
- 写作质量: ⭐⭐⭐⭐⭐ 叙事紧凑清晰，从前导对照、公式化定义到机理验证层层递进，图表信息密度高。
- 价值: ⭐⭐⭐⭐⭐ 几乎零成本的通用架构改进，对下一代大模型预训练骨干设计具有直接参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Copy-Paste Language Models](copy-paste_language_models.md)
- [\[ICLR 2027\] CORTEX: Learning to Share and Specialize in Dense Language Models](cortex_learning_to_share_and_specialize_in_dense_language_models.md)
- [\[NeurIPS 2026\] Looped Diffusion Language Models](../../NeurIPS2026/llm_pretraining/looped_diffusion_language_models.md)
- [\[ICLR 2026\] Soft-Masked Diffusion Language Models](../../ICLR2026/llm_pretraining/soft-masked_diffusion_language_models.md)
- [\[ICML 2025\] Scaling Inference-Efficient Language Models](../../ICML2025/llm_pretraining/scaling_inference-efficient_language_models.md)

</div>

<!-- RELATED:END -->
