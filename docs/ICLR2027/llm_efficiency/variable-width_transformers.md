---
title: >-
  [论文解读] Variable-Width Transformers
description: >-
  [ICLR 2027][LLM效率][Transformer] 本文打破 Transformer 各层等宽的默认假设，提出早晚层宽、中间层窄的 $\times$ 形可变宽度架构 `><former` 与无参数残差流延续缩放机制，在 200M 至 2B 稠密模型及 3B/1B MoE 上以更低 FLOPs 和更小 KV 缓存持续优于等参数等宽基线（拟合扩展律下达到同等损失可省 22% FLOPs 与 15% KV 缓存）。
tags:
  - "ICLR 2027"
  - "LLM效率"
  - "Transformer"
  - "非均匀容量分配"
  - "残差流缩放"
  - "预训练扩展律"
  - "KV 缓存压缩"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_efficiency/variable-width_transformers/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_efficiency/variable-width_transformers/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Variable-Width Transformers

**会议**: ICLR 2027  
**arXiv**: [2606.18246](https://arxiv.org/abs/2606.18246)  
**OpenReview**: [https://openreview.net/forum?id=6pbC57phxh](https://openreview.net/forum?id=6pbC57phxh)  
**代码**: [https://github.com/ZhaofengWu/variable-width-transformers](https://github.com/ZhaofengWu/variable-width-transformers)  
**领域**: LLM 效率  
**关键词**: 可变宽度 Transformer, 非均匀容量分配, 残差流缩放, 预训练扩展律, KV 缓存压缩  
**网页版**: [https://papernotes.org/ICLR2027/llm_efficiency/variable-width_transformers/](https://papernotes.org/ICLR2027/llm_efficiency/variable-width_transformers/)  

## 一句话总结
本文打破 Transformer 各层等宽的默认假设，提出早晚层宽、中间层窄的 $\times$ 形可变宽度架构 `><former` 与无参数残差流延续缩放机制，在 200M 至 2B 稠密模型及 3B/1B MoE 上以更低 FLOPs 和更小 KV 缓存持续优于等参数等宽基线（拟合扩展律下达到同等损失可省 22% FLOPs 与 15% KV 缓存）。

## 研究背景与动机
大语言模型的规模扩展长期围绕深度与宽度的全局配比展开，从早期认为总参数量主导性能的结论，到后续发现宽高比会显著影响扩展律，大多数研究都隐含保留了一个未经审视的前提：一旦选定隐藏维度 $d$，网络中每一层 Transformer 块都分配完全相同的宽度与参数预算。然而，大量可解释性与剪枝研究表明，语言模型的不同深度承担着截然不同的计算角色，且深层等宽模型往往在中间层出现“压缩谷”（compression valley），即表征有效秩与矩阵熵骤降、大量维度处于低利用或失活状态，说明均匀分配容量未必高效。

直接跨层改变 Transformer 块的隐藏维度面临两个具体障碍。其一，此前关于非均匀分配的探索（如 OpenELM 或仅重分配 FFN 中间维度的工作）主要调整局部组件倍率，甚至得出应向中间层倾斜算力的结论；但一旦改变整个残差块的全宽度，最优的纵向形状分布尚无定论。其二，跨层维度变化会打破标准残差连接，若粗暴引入可学习投影矩阵或简单补零，不仅引入信息瓶颈和额外参数，还容易在训练中诱发不稳定甚至性能劣于等宽基线。

本文直接在固定深度与总参数预算下系统比较了 $\vee$、$\wedge$、$\Diamond$ 与 $\times$ 四种纵向宽度剖面，发现与直觉相反的“早晚宽、中间窄” $\times$ 形结构稳定胜出。**核心 idea：构建 $\times$ 形可变宽度 Transformer（`><former`），通过无参数的固定残差流切片与旧坐标延续机制让窄层未使用的维度直接旁路透传，在严格匹配总参数量的前提下同时降低平均层宽（节省注意力 FLOPs 与 KV 缓存）并缓解中层表征坍缩。**

## 方法详解

### 整体框架
标准 Transformer 在所有 $L$ 层维持统一宽度 $d$，而 `><former` 允许每一层 $\ell \in [1, L]$ 拥有独立宽度 $d_\ell$，并在层间通过无参数缩放映射 $f^\ell: \mathbb{R}^{d_{\ell-1}} \to \mathbb{R}^{d_\ell}$ 衔接残差更新 $\mathbf{x}^\ell = \mathcal{B}^\ell(f^\ell(\mathbf{x}^{\ell-1})) + f^\ell(\mathbf{x}^{\ell-1})$。整体架构呈 $\times$ 形分布：输入词嵌入保持基线宽度 $d$，进入网络后先按几何级数从较宽的早期层逐步收窄至位于后中段（默认 $\ell^* = 0.75L$、宽度 $d_{\ell^*} = 0.3d$）的瓶颈层，随后再几何扩宽至与首层对称的末层宽度，最后经输出头完成词表预测。在概念上，整个网络等价于维护一条宽度等于最宽层的全局残差流，每层只读写其中的活跃前缀切片，其余坐标原样旁路至后续更宽的层。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入词嵌入<br/>(基线宽度 d)"] --> B["参数对齐的 × 形几何宽度调度<br/>设定各层宽度 d₁…d_L (默认 0.75L, 0.3d)"]
    B --> C["无参数残差流延续缩放<br/>收窄时截断旁路 · 扩宽时恢复旧坐标"]
    C --> D["二次参数与线性开销解耦<br/>等参下均宽严格更小，降注意力FLOPs与KV缓存"]
    D --> E["末层截断至宽度 d 并输出预测 logits"]
```

### 关键设计

**1. 参数对齐的 × 形几何宽度调度：在固定预算下确定跨尺度通用的非均匀形状**

为了避免在每个模型规模上重新搜索 $L$ 个独立层宽，作者用瓶颈层位置 $\ell^* = r_\ell L$ 和瓶颈宽度 $d_{\ell^*} = r_d d$ 两个无量纲比例参数化整条宽度曲线，并约束首末层对称（$d_1 = d_L = \bar{d}$）。在瓶颈之前宽度按 $\alpha^- < 1$ 几何递减，瓶颈之后按 $\alpha^+ > 1$ 几何递增，对称约束唯一决定了 $\alpha^+ = (\alpha^-)^{-\frac{\ell^*-1}{L-\ell^*}}$，因此整条剖面仅由 $\alpha^-$ 控制（初步实验表明几何调度优于算术调度）。相比 $\Diamond$（中间宽）、$\vee$（递增）和 $\wedge$（递减）形状，500M 规模上的网格扫描表明 $\times$ 形始终取得最低语言建模损失，且通过 $(r_\ell, r_d)$ 比例参数化后，在 200M、500M 与 1B 上呈现一致的性能地形，由此提炼出默认配方 $\ell^* = 0.75L, d_{\ell^*} = 0.3d$。

为了与等宽基线公平对比，模型在连续宽度空间中精确匹配有效总参数量：保留输入输出词嵌入宽度为基线 $d$，扣除因 $\bar{d} > d$ 在首层 QKV 投影与末层 MLP 下投影中产生的未使用边界参数项 $(3+E)\bar{d}(\bar{d}-d)$ 后，联立得到关于 $\bar{d}$ 的一元二次方程，再通过一维数值求解确定满足目标瓶颈宽度 $d_{\ell^*}$ 的 $\alpha^-$。求解完成后，将各层宽度四舍五入至 32 的整数倍（对应 16 个注意力头乘以 RoPE 所需的偶数维度 2），保证与标准注意力实现兼容。

**2. 无参数残差流延续缩放：跨层变宽时避免信息瓶颈与训练失稳**

变宽网络最棘手的问题是如何处理相邻层隐藏状态维度不一致。若采用可学习线性投影补齐新增维度，不仅破坏残差直通路径，实验还表明会引发训练退化（预测整层状态甚至发散）；若直接补零，则会丢失早期宽层已经提取的高维特征。`><former` 采用完全无参数的“截断+延续”（carry-forward）规则：当层宽收窄（$d_\ell < d_{\ell-1}$）时，直接截取前 $d_\ell$ 维输入当前块；当层宽扩宽（$d_\ell > d_{\ell-1}$）时，对每个坐标 $i \in \{1, \dots, d_\ell\}$，从之前最近一个宽度至少为 $i$ 的活跃层中拷贝该坐标状态：

$$[f^\ell(\mathbf{x}^{\ell-1})]_i = [\mathbf{x}^{\ell'}]_i, \quad \ell' = \max\{\tilde{\ell} < \ell \mid d_{\tilde{\ell}} \ge i\}$$

若此前不存在宽度足够的前驱层（例如首层 $\bar{d} > d$ 衔接词嵌入时），则对超出维度补零；末层 MLP 输出的残差连接则对应截断回宽度 $d$。从数学视角看，这种构造等价于在一条宽度为 $\max_\ell d_\ell$ 的固定全局残差流上运行，窄层仅更新前缀切片，未激活维度无损跨层透传，既保留了宽残差流的表征容量，又避免了 Hyper-Connections 类方法中可学习残差混合矩阵在大规模训练下的不稳定风险。

**3. 二次参数与线性开销解耦：从结构上同时收获算力、显存与正则化红利**

等参数约束下，可变宽度架构在理论上天然比等宽基线更省算力与显存。单层 Transformer 的参数量主要由 QKV、输出与 MLP 线性投影主导，随宽度呈二次增长（$P_\ell \approx K d_\ell^2$），因此与宽度为 $d$ 的等宽基线对齐总参数量等价于令平方均值相等 $\frac{1}{L}\sum_{\ell=1}^L d_\ell^2 = d^2$。由均值不等式可知，只要各层宽度不全相等，平均层宽就严格小于基线宽度：

$$\left(\frac{1}{L}\sum_{\ell=1}^L d_\ell\right)^2 < \frac{1}{L}\sum_{\ell=1}^L d_\ell^2 = d^2 \implies \frac{1}{L}\sum_{\ell=1}^L d_\ell < d$$

由于线性投影的每 token FLOPs 与参数量严格成正比，等参条件下稠密矩阵乘 FLOPs 与基线持平；而自注意力点积 FLOPs（$\propto N^2 d_\ell$）、推理期 KV 缓存占用以及激活值访存 I/O 均与层宽呈线性关系，因此总注意力计算量与 KV 缓存均被严格压缩。此外，中段窄层构成的物理信息瓶颈还起到了结构正则化作用，迫使网络在有限维度内更均衡地利用 MLP 神经元与残差空间，从而缓解深层等宽模型常见的中层表征坍缩。

### 损失函数 / 训练策略
所有模型均在 DCLM 数据集上从头预训练，使用标准自回归语言建模交叉熵损失、长度 4096 序列与 OpenAI `cl100k_base` 分词器，训练 token 数为 2.5 倍 Chinchilla 最优配比（即参数量的 50 倍：200M 训 10B、500M 训 25B、1B 训 50B、2B 及 3B/1B MoE 均训 100B）。模型采用 bfloat16 精度、SwiGLU 激活且所有线性层无偏置项；优化器采用 $\mu$P 感知初始化与参数分组的 AdamW（学习率 $10^{-2}$、$\beta=(0.9, 0.95)$、权重衰减 0.1、$\epsilon=10^{-10}$），配合前约 8% 步线性 warmup 与幂律学习率衰减。对于 3B 总参 / 1B 激活的 MoE（40 层、22 专家选 3、专家 MLP 中间维 512），按总参数量对齐后 `><former` 实际激活参数还比基线少 3%。

## 实验关键数据

### 主实验

在 200M 至 2B 稠密模型与 3B/1B MoE 上，`><former` 在全尺度均取得更低的预训练损失，同时显著降低训练 FLOPs 与平均层宽（即 KV 缓存规模）：

| 模型规模 | 架构 | 预训练损失 ($\downarrow$) | 训练 FLOPs (PFLOP/s-days) | 平均层宽 ($\propto$ KV 缓存) |
|----------|------|--------------------------|---------------------------|------------------------------|
| 200M (16L, $d=640$) | Transformer | 3.452 | 0.18 | 640 |
| 200M (16L) | `><former` | **3.430** | **0.17** (-3.2%) | **576** (-10.0%) |
| 500M (24L, $d=960$) | Transformer | 3.138 | 1.11 | 960 |
| 500M (24L) | `><former` | **3.099** | **1.07** (-3.7%) | **855** (-11.0%) |
| 1B (32L, $d=1280$) | Transformer | 2.926 | 4.52 | 1280 |
| 1B (32L) | `><former` | **2.890** | **4.41** (-2.6%) | **1145** (-10.5%) |
| 2B (40L, $d=1600$) | Transformer | 2.751 | 16.92 | 1600 |
| 2B (40L) | `><former` | **2.726** | **16.49** (-2.5%) | **1426** (-10.9%) |
| 3B/1B MoE (40L, $d=1600$) | Transformer | 2.726 | 10.13 | 1600 |
| 3B/1B MoE (40L) | `><former` | **2.710** | **9.66** (-4.6%) | **1426** (-10.9%) |

在 `lm-evaluation-harness` 零样本下游评测中，2B 稠密 `><former` 在绝大多数 NLU 任务与全部困惑度指标上领先，MoE 版本在激活参数少 3% 的情况下仍全面改善困惑度并持平 NLU 均值：

| 模型 | ARC-C | ARC-E | BoolQ | HellaSwag | PIQA | SciQ | WinoGrande | 11项 NLU 均值 ($\uparrow$) | LAMBADA PPL ($\downarrow$) | WikiText PPL ($\downarrow$) |
|------|-------|-------|-------|-----------|------|------|------------|----------------------------|----------------------------|-----------------------------|
| 2B 等宽基线 | 33.0 | 59.5 | 59.4 | 55.9 | 73.3 | 79.5 | 57.0 | 56.1 | 8.18 | 16.96 |
| 2B `><former` | **34.4** | **63.3** | **60.9** | **57.9** | **74.4** | **82.0** | **60.2** | **57.2** | **7.43** | **16.32** |
| 3B/1B MoE 基线 | **33.7** | **62.2** | **63.0** | 57.3 | 74.8 | **83.9** | 55.6 | 57.8 | 7.78 | 16.36 |
| 3B/1B MoE `><former` | 33.2 | 61.0 | 59.5 | **58.7** | **75.2** | 80.2 | **60.1** | 57.8 | **7.45** | **15.98** |

### 消融实验

在 500M 规模上对比不同维度扩宽策略（均经超参扫描取最优损失），验证无参数延续旧坐标机制的必要性：

| 扩宽策略 | 预训练损失 ($\downarrow$) | 说明 |
|----------|--------------------------|------|
| Carry-forward（本文默认） | **3.099** | 从最近活跃层拷贝截断维度，表现最优 |
| Zero Padding | 3.124 | 扩宽时直接补零，仍优于基线但损失高出 0.025 |
| Constant-width Baseline | 3.138 | 等宽 Transformer 基线 |
| Projection | 3.150 | 用可学习线性投影预测新增维度，劣于基线；若预测整层则训练发散 |

### 关键发现
- **扩展律优势随规模保持且略有放大**：拟合损失对 FLOPs 与平均层宽的幂律曲线后，`><former` 仅需 77.8% 的 FLOPs（节省 22.2%）与 85.1% 的平均层宽（节省 14.9% KV 缓存与 I/O）即可达到 2B 等宽基线的损失（2.751），且截距更低、斜率略陡，提示更大规模下收益可能进一步扩大。
- **形状与比例参数化规律**：在 500M 对比 $\times$、$\Diamond$、$\vee$、$\wedge$ 时，反直觉的 $\times$ 形全面胜出（作者最初直觉偏向中层加宽的 $\Diamond$ 形）；将瓶颈位置与宽度按 $(r_\ell, r_d)$ 比例参数化后，不同规模呈现相似的损失地形，默认 $(0.75, 0.3)$ 可直接迁移。
- **显著缓解中层表征坍缩与神经元闲置**：在 WikiText-2 验证集上分析 2B 模型发现，等宽基线在第 10 层附近即出现 MLP 能量参与比（normalized Participation Ratio）跌破 5% 以及残差流归一化矩阵熵骤降至近零的“压缩谷”；而 `><former` 的 MLP 激活更稠密、各维度边际利用率更均衡（中层有效参与维度维持在约 1,000），且残差流在瓶颈及深层保持更高的归一化矩阵熵。
- **更平滑的预测演化动力学**：Logit lens 分析显示，`><former` 在早中层即赋予目标 token 更高概率并保持更低的解码分布熵，且相邻层间对称 KL 散度更小，预测分布随深度变化更平稳，直至末层才快速聚焦目标词。

## 亮点与洞察
- **反直觉但证据扎实的 $\times$ 形结构发现**：打破“中层承担语义计算所以中层应更宽”的惯性直觉，系统证明早宽、中窄、晚宽在全块宽度重分配下全面优于 $\Diamond/\vee/\wedge$，且机制分析给出了“信息瓶颈正则化抑制中层表征坍缩”的合理解释。
- **极简无参数的固定残差流构造**：仅靠前缀切片与最近活跃层拷贝就解决了跨层维度不匹配问题，零额外参数却同时击败补零和可学习投影，也避开了多流残差混合矩阵的训练稳定性隐患。
- **二次参数与线性开销的几何红利**：利用 Jensen 不等式将等参数约束转化为严格更小的平均层宽，使得注意力 FLOPs、KV 缓存与激活访存 I/O 的节省成为数学必然，而非依赖特定硬件或启发式剪枝。
- **跨架构可迁移性**：这一思路不限于稠密解码器，在 3B/1B MoE 上同样奏效，未来也可自然迁移至视觉 Transformer、扩散 Transformer（DiT）或多模态主干网络中，探索非均匀层宽与深度分配的联合设计空间。

## 局限与展望
- **系统实现与并行化开销（作者明确指出）**：各层异构宽度导致需要针对多种矩阵形状定制与融合算子（slicing/copying/zero-padding 会引入额外 kernel launch），且与标准张量并行、流水线并行的负载均衡存在天然张力，因此本文主要报告理论 FLOPs 与 KV 缓存占用而非实测墙钟加速。
- **实验规模与长上下文验证仍有边界**：当前实验止步于 2B 稠密 / 3B MoE 与 4096 序列长度，尚未验证在数十 B 参数、超长上下文（注意力线性项占比更高）以及后训练/推理链任务上的表现。
- **宽度调度可进一步放宽约束**：本文固定了对称首末层（$d_1 = d_L$）与单瓶颈几何调度，且未放开每层注意力头数与 MLP 扩展倍率的独立变化；若采用分段恒定宽度的“分桶 $\times$ 形”（如仅设 3-4 档离散宽度），有望在保留大部分质量与 KV 缓存收益的同时大幅降低算子特化与流水线切分成本。

## 相关工作与启发
- **vs OpenELM / Ikeda et al. (2025)**：这两类工作也在层间非均匀分配容量，但仅调整注意力头数或 FFN 中间层倍率（Ikeda et al. 甚至得出中层应加宽 FFN 的结论）；本文改变的是整个 Transformer 块的隐藏宽度并引入固定残差流延续机制，得到了截然不同的 $\times$ 形最优剖面，同时额外收获 KV 缓存压缩。
- **vs Funnel-Transformer / Hourglass Transformer / Perceiver**：这些方法沿**序列长度**维度做下采样与上采样瓶颈以压缩 token 数；本文保持完整 token 序列长度不变，转而沿**通道/隐藏宽度**维度构建瓶颈，两者在压缩正交轴上互补。
- **vs Hyper-Connections (HC / mHC)**：两者都拓展了有效残差流宽度以增强跨层信息承载能力，但 HC 依赖可学习矩阵在多条残差流间混合（大规模下易发散，需流形约束）；本文采用确定性的切片与旧坐标旁路透传，无额外参数且训练稳定。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 跳出“各层等宽”的默认范式，提出极简无参数的 $\times$ 形可变宽度架构并给出清晰的数学效率证明与表征坍缩机制解释。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 200M–2B 稠密与 3B/1B MoE、完整形状与扩宽策略消融、扩展律拟合及三类深度机制分析，但缺少实测吞吐/墙钟延迟数据。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰、推导严谨、正反直觉与工程局限交代坦诚，可读性极高。
- 价值: ⭐⭐⭐⭐☆ 揭示了 Transformer 架构设计中一条被忽视的容量分配自由度，对下一代高效 LLM 主干与 KV 缓存优化具有强启发价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] LT2: Linear-Time Looped Transformers](lt2_linear-time_looped_transformers.md)
- [\[ICLR 2027\] LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers](loopspec_pipelined_self-speculative_decoding_for_looped_transformers.md)
- [\[ICLR 2026\] MeSH: Memory-as-State-Highways for Recursive Transformers](../../ICLR2026/llm_efficiency/mesh_memory-as-state-highways_for_recursive_transformers.md)
- [\[NeurIPS 2025\] Constant Bit-Size Transformers Are Turing Complete](../../NeurIPS2025/llm_efficiency/constant_bit-size_transformers_are_turing_complete.md)
- [\[ICLR 2026\] Beyond Fixed: Training-Free Variable-Length Denoising for Diffusion Large Language Models](../../ICLR2026/llm_efficiency/beyond_fixed_training-free_variable-length_denoising_for_diffusion_large_languag.md)

</div>

<!-- RELATED:END -->
