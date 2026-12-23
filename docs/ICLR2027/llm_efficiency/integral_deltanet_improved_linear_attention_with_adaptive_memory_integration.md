---
title: >-
  [论文解读] Integral DeltaNet: Improved Linear Attention with Adaptive Memory Integration
description: >-
  [ICLR 2027][LLM效率][线性注意力] Integral DeltaNet 在快速更新的 delta 记忆状态之外并行维护一个逐通道加权累积历史状态的慢速积分状态，并在读出阶段按输入自适应融合两者，同时给出硬件高效的分块并行算法，在 340M 和 1.3B 预训练规模上全面提升了 KDA 与 GDN-2 在语言建模、长上下文检索与长度外推上的表现。
tags:
  - "ICLR 2027"
  - "LLM效率"
  - "线性注意力"
  - "DeltaNet"
  - "双时间尺度记忆"
  - "自适应读出"
  - "长上下文建模"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_efficiency/integral_deltanet_improved_linear_attention_with_adaptive_memory_integration/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_efficiency/integral_deltanet_improved_linear_attention_with_adaptive_memory_integration/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Integral DeltaNet: Improved Linear Attention with Adaptive Memory Integration

**会议**: ICLR 2027  
**arXiv**: [2611.32063](https://arxiv.org/abs/2611.32063)  
**OpenReview**: [https://openreview.net/forum?id=2RuXSrvuem](https://openreview.net/forum?id=2RuXSrvuem)  
**代码**: [https://github.com/junsoo424/Integral-DeltaNet](https://github.com/junsoo424/Integral-DeltaNet)  
**领域**: LLM 效率  
**关键词**: 线性注意力, DeltaNet, 双时间尺度记忆, 自适应读出, 长上下文建模  
**网页版**: [https://papernotes.org/ICLR2027/llm_efficiency/integral_deltanet_improved_linear_attention_with_adaptive_memory_integration/](https://papernotes.org/ICLR2027/llm_efficiency/integral_deltanet_improved_linear_attention_with_adaptive_memory_integration/)  

## 一句话总结
Integral DeltaNet 在快速更新的 delta 记忆状态之外并行维护一个逐通道加权累积历史状态的慢速积分状态，并在读出阶段按输入自适应融合两者，同时给出硬件高效的分块并行算法，在 340M 和 1.3B 预训练规模上全面提升了 KDA 与 GDN-2 在语言建模、长上下文检索与长度外推上的表现。

## 研究背景与动机
Transformer 的 softmax 注意力在长序列上存在平方级计算开销和线性增长的 KV 缓存，因此兼具线性时间复杂度与常数推理显存的线性注意力（Linear Attention）重新成为长上下文大模型的重要候选架构，并已进入 Qwen3-Next、Kimi K3 等前沿模型体系。但线性注意力将所有历史键值对压缩进固定大小的循环状态矩阵，随着上下文拉长，非正交键之间不可避免地发生记忆碰撞（memory collision）。为了缓解碰撞，近期架构主要沿着两条路径演化：一类像 RetNet、Mamba-2、GLA 那样引入衰减门控压缩旧记忆，另一类像 DeltaNet、Gated DeltaNet（GDN）及更细粒度的 Kimi Delta Attention（KDA）、Gated DeltaNet-2（GDN-2）那样通过 delta 规则对新键对应的旧值进行定向擦除与覆写。

然而，减碰撞与保记忆之间存在难以调和的根本矛盾。无论是全局/逐通道衰减还是定向覆写，本质上都是在单一状态矩阵中腾挪容量：为了抑制早期关联对当前查询的干扰，模型必须削弱或抹除历史写入，而被抹除的信息一旦在更远的未来重新被需要，就再也无法从单一状态中恢复。作者用一个三步二维键的解析反例（Proposition 1）严格证明了这一点——即便给 Mamba-2、DeltaNet 或 GDN 配上最优门控，只要键之间存在线性依赖，单一状态的线性读出就无法同时保住早期答案和后续答案，检索风险存在不可消除的下界 $1/3$。

由此，本文的切入点不再是继续打磨单一状态的写入规则，而是把「快速消碰撞」和「慢速留历史」解耦到两个互补的循环状态上，并把它们交由查询侧动态仲裁。**核心 idea：在保持原有 delta 状态快速更新不变的前提下，新增一个以逐通道指数移动平均方式累积历史 delta 状态的积分状态，并通过输入依赖的逐通道门控在读出时按需组合快慢两种记忆，同时推导出兼容 FlashLinearAttention 的分块并行训练形式。**

## 方法详解

### 整体框架
Integral DeltaNet 作为即插即用的序列混合层改进，可直接挂载到 KDA、GDN-2 等高表达力线性注意力骨干之上。每个时间步中，输入 token 先按原骨干规则更新快速演化的 delta 状态，以精确跟踪最新键值关联并清除局部碰撞；紧接着，积分状态按逐通道积分率对当前 delta 状态与历史积分状态做加权平均，保留被后续更新逐步削弱的远期信息；最后在读出阶段，查询向量依据输入依赖的逐通道读出门控分别查询两个状态并求和输出，而训练期则通过保留权重展开将双状态递推改写为硬件高效的分块并行计算。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入隐藏状态与 q, k, v"] --> B["双时间尺度记忆状态<br/>快 delta 状态更新 + 慢积分状态累积"]
    B --> C["输入依赖的逐通道自适应读出<br/>按通道门控加权融合快慢状态"]
    B -.->|训练期跨块展开| D["硬件高效的分块并行算法<br/>块内并行算子 + 跨块双状态递推"]
    D --> C
    C --> E["序列输出 o_t"]
```

### 关键设计

**1. 双时间尺度记忆状态：将定向消碰撞与远期历史留存解耦**

单状态模型之所以陷入「不擦则撞、一擦则忘」的两难，是因为当前写入和历史保存共用同一个矩阵容量。Integral DeltaNet 保留原有骨干（KDA 或 GDN-2）的快速 delta 状态 $\boldsymbol{S}_t$ 负责处理当前上下文的定向擦除与写入，同时引入同维度的慢速积分状态 $\boldsymbol{X}_t$，按逐通道积分率 $\boldsymbol{\lambda}_t \in [0, 1]^{d_k}$ 对 delta 状态的演化轨迹做指数移动平均：

$$\boldsymbol{X}_t = \boldsymbol{S}_t \mathrm{Diag}(\boldsymbol{\lambda}_t) + \boldsymbol{X}_{t-1} \mathrm{Diag}(\boldsymbol{1} - \boldsymbol{\lambda}_t)$$

其中 $\boldsymbol{X}_0 = \boldsymbol{0}$。关键之处在于，积分状态只做单向观测与累积，绝不反向介入 delta 状态的更新方程，因此不会破坏骨干原有的精准擦写能力。积分率越小的通道，历史 delta 状态留存的时间尺度越长；积分率越大的通道则更紧跟当前 delta 状态。与简单把状态维度翻倍或并行跑两个独立 KDA 状态相比，这种快慢级联结构显式构造了跨时间尺度的记忆层次，把被后续覆盖削弱的早期状态快照保留下来以供回溯。

**2. 输入依赖的逐通道自适应读出：按当前查询动态切换记忆时间尺度**

仅仅把历史存下来还不够，如果读出权重是固定的，快慢两套记忆在查询时仍会互相干扰。Integral DeltaNet 为每个时间步计算一个输入依赖的逐通道读出门控 $\boldsymbol{\gamma}_t \in [0, 1]^{d_k}$，将查询向量按通道拆分后分别作用于两个状态：

$$\boldsymbol{o}_t = \boldsymbol{S}_t(\boldsymbol{\gamma}_t \odot \boldsymbol{q}_t) + \boldsymbol{X}_t((\boldsymbol{1} - \boldsymbol{\gamma}_t) \odot \boldsymbol{q}_t)$$

当模型需要近期精确绑定时，门控把权重倾斜给 delta 状态；当模型需要回忆可能已被后续更新冲淡的远距离信息时，门控则把权重分配给积分状态。门控参数化沿用 KDA 的低秩瓶颈投影（rank-128），从归一化隐藏状态生成 $\boldsymbol{\gamma}_t = \exp[-\mathrm{softplus}(\boldsymbol{W}_\gamma^\uparrow \boldsymbol{W}_\gamma^\downarrow \boldsymbol{h}_t + \boldsymbol{b}_\gamma)]$ 与 $\boldsymbol{\lambda}_t = \boldsymbol{1} - \exp[-\mathrm{softplus}(\boldsymbol{W}_\lambda^\uparrow \boldsymbol{W}_\lambda^\downarrow \boldsymbol{h}_t + \boldsymbol{b}_\lambda)]$。这种逐通道设计让同一注意力头内的不同键通道可以同时承担不同时间尺度的检索职责，而不是被迫共享单一的全局时间常数。

**3. 硬件高效的分块并行算法：在双状态递推下保持 FlashLinearAttention 级吞吐**

虽然双状态递推在推理时天然是线性时间和常数显存，但如果训练期按 token 串行展开，将丧失 GPU 矩阵乘法的并行优势。作者将长度为 $L$ 的序列划分为大小 $C$ 的若干块，利用 delta 状态的线性 RNN 性质，把块内任意位置 $r$ 的状态分解为「对块初状态的传播算子 $\boldsymbol{P}_{[t]}^r$」与「块内写入累积项 $\boldsymbol{H}_{[t]}^r$」。进一步定义块内保留权重 $\boldsymbol{\omega}_{[t]}^{0\to r} = \prod_{s=1}^r (\boldsymbol{1}-\boldsymbol{\lambda}_{[t]}^s)$ 及 $\boldsymbol{\omega}_{[t]}^{i\to r} = \boldsymbol{\lambda}_{[t]}^i \odot \prod_{s=i+1}^r (\boldsymbol{1}-\boldsymbol{\lambda}_{[t]}^s)$，对上述算子做保留加权平均得到 $\bar{\boldsymbol{P}}_{[t]}^r$ 和 $\bar{\boldsymbol{H}}_{[t]}^r$，于是双状态跨块传播与块内输出可完全化简为矩阵乘法：

$$\boldsymbol{O}_{[t]} = \widetilde{\boldsymbol{Q}}_{\mathrm{S},[t]} \boldsymbol{S}_{[t]}^\top + \widetilde{\boldsymbol{Q}}_{\mathrm{X},[t]} \boldsymbol{X}_{[t]}^\top + \boldsymbol{Z}_{[t]}$$

其中等效查询矩阵 $\widetilde{\boldsymbol{Q}}_{\mathrm{S},[t]}$、$\widetilde{\boldsymbol{Q}}_{\mathrm{X},[t]}$ 与块内贡献 $\boldsymbol{Z}_{[t]}$ 均只依赖当前块输入，并可复用 WY 表示与 UT 变换在 FlashLinearAttention 框架下融合实现，无需显式物化所有前缀矩阵，将串行深度从 $L$ 压缩到 $L/C$。

### 一个完整示例
以论文第 2.2 节与第 3.1 节的解析反例来直观理解双状态如何打破单状态瓶颈：依次写入 3 个二维单位键键值对 $(\boldsymbol{k}_1, \boldsymbol{v}_{\mathrm{N}})$、$(\boldsymbol{k}_2, \boldsymbol{v}_{\mathrm{Y}})$、$(\boldsymbol{k}_3, \boldsymbol{v}_{\mathrm{Y}})$，满足 $\boldsymbol{k}_1 = \boldsymbol{k}_2 + \boldsymbol{k}_3$、$\boldsymbol{v}_{\mathrm{Y}} \perp \boldsymbol{v}_{\mathrm{N}}$ 且 $\|\boldsymbol{v}_{\mathrm{Y}}\|_2^2 = 1$、$\|\boldsymbol{v}_{\mathrm{N}}\|_2^2 = 2$。写入结束后随机查询三个键之一，正确答案为 No、Yes、Yes。

对于普通线性注意力，首条模长更大的 No 关联压倒了后两条，三个查询全判 No，检索风险高达 $2/3$。对于 Mamba-2、DeltaNet 和 GDN，无论如何调节门控，由于最终只有单一线性状态 $\boldsymbol{S}_3$ 且 $\boldsymbol{k}_1 = \boldsymbol{k}_2 + \boldsymbol{k}_3$，必然有 $\boldsymbol{S}_3 \boldsymbol{k}_1 = \boldsymbol{S}_3 \boldsymbol{k}_2 + \boldsymbol{S}_3 \boldsymbol{k}_3$——一旦后两个查询都判 Yes，第一个查询就必然被迫判 Yes，因此最优检索风险仍卡在 $1/3$。而在 Integral DeltaNet 中，取 $\beta_t = 1$、$(\alpha_1, \alpha_2, \alpha_3) = (1, 1/4, 1)$ 及积分率 $\lambda_t = 1/8$：最终 delta 状态 $\boldsymbol{S}_3$ 抑制了首条干扰，使 $\boldsymbol{k}_2, \boldsymbol{k}_3$ 的 Yes-No 得分差分别为 $1/16 > 0$ 和 $1 > 0$（正确答 Yes），但 $\boldsymbol{k}_1$ 在 $\boldsymbol{S}_3$ 上的得分差已翻正为 $17/16$（丢失了 No）；与此同时，积分状态 $\boldsymbol{X}_3 = \frac{1}{8}(\frac{49}{64}\boldsymbol{S}_1 + \frac{7}{8}\boldsymbol{S}_2 + \boldsymbol{S}_3)$ 仍保留了早期 $\boldsymbol{S}_1$ 的负向权重，使得 $\boldsymbol{k}_1$ 在 $\boldsymbol{X}_3$ 上的得分差为 $-23/512 < 0$（正确答 No）。查询时只需对 $\boldsymbol{k}_1$ 读 $\boldsymbol{X}_3$、对 $\boldsymbol{k}_2, \boldsymbol{k}_3$ 读 $\boldsymbol{S}_3$，即可将检索风险降至 $0$。

### 损失函数 / 训练策略
所有模型均在 FineWeb-Edu 语料上从零进行自回归语言模型预训练（Llama-2 分词器，4K 序列长度），涵盖 340M（15B tokens，0.5B warmup）与 1.3B（100B tokens，1B warmup）两个非嵌入参数规模。优化器统一采用 AdamW（$\beta_1=0.9, \beta_2=0.95, \epsilon=10^{-8}$，权重衰减 0.1，梯度裁剪 1.0），全局 batch 为 0.5M tokens，余弦学习率从 $4\times 10^{-4}$ 衰减至 $4\times 10^{-5}$。

门控初始化是一个关键细节：rank-128 低秩投影被初始化为使每个键通道满足 $\lambda_{t,j} \approx 1 - \gamma_{t,j} \approx 1/1024$。这样训练初期几乎全部读出权重都落在成熟的 delta 状态上，而积分状态以很慢的速率平稳累积平滑历史，随后再由梯度自适应学出各通道的留存时长与融合比例。工程实现上，作者提供了两种 FLA 内核模式：吞吐优先模式（throughput-first）缓存中间量以贴近原骨干速度；显存优先模式（memory-first）在反向传播时重算整个 mixer，可将激活显存压到甚至低于原骨干。

## 实验关键数据

### 主实验
下表汇总 1.3B 模型（100B tokens 预训练）在语言建模、9 项零样本常识推理、6 项真实世界文档检索、LongBench（16K 上下文）以及 64K 上下文解码效率（B300, batch=8）上的核心对比：

| 模型 | WikiText-2 ppl ↓ | LAMBADA ppl ↓ | 常识推理 Avg. ↑ | 真实检索 Avg. ↑ | LongBench Avg. ↑ | 64K 解码显存 (GiB) | 64K 单步延迟 (ms) |
|------|------------------|---------------|-----------------|-----------------|------------------|--------------------|-------------------|
| Transformer++ | 15.90 | 11.04 | 54.7 | 45.6 | 5.6 | 83.70 | 42.59 |
| Mamba-2 | 16.55 | 12.22 | 54.1 | 28.6 | 12.1 | 2.85 | 2.15 |
| DeltaNet | 15.73 | 11.51 | 54.3 | 32.8 | 13.3 | 2.87 | 2.60 |
| GDN | 16.08 | 10.98 | 54.7 | 34.7 | 13.0 | 2.94 | 2.50 |
| KDA | 15.33 | 9.63 | 54.6 | 35.4 | 13.9 | 2.85 | 3.34 |
| **Integral KDA** | **15.00** | **9.16** | **56.1** | **37.3** | **15.0** | 2.99 | 4.63 |
| GDN-2 | 16.34 | 10.56 | 54.2 | 32.3 | 14.6 | 2.85 | 3.19 |
| **Integral GDN-2** | **15.92** | **10.31** | **54.6** | **34.5** | **14.8** | 2.99 | 4.79 |

在更考验长程记忆的 RULER 合成大海捞针（NIAH，1.3B）任务上，两个 Integral 变体在最具挑战性的超长距离与多键检索设置上增益尤为显著：

| 模型 | S-NIAH-1 (8K) | S-NIAH-2 (4K) | S-NIAH-2 (8K) | S-NIAH-3 (4K) | MK-NIAH-1 (1K) | MK-NIAH-1 (2K) | MK-NIAH-1 (4K) |
|------|---------------|---------------|---------------|---------------|----------------|----------------|----------------|
| Transformer++ | 0.0 | 86.2 | 0.0 | 69.8 | 98.4 | 94.4 | 77.0 |
| KDA | 78.4 | 70.0 | 32.8 | 24.8 | 47.2 | 37.0 | 20.8 |
| **Integral KDA** | **92.4** | **99.6** | **49.2** | **41.6** | **54.0** | **50.4** | **35.6** |
| GDN-2 | 97.8 | 74.2 | 30.8 | 30.0 | 45.2 | 32.8 | 23.8 |
| **Integral GDN-2** | 85.8 | 65.2 | 29.4 | **34.6** | **76.4** | **67.2** | **39.8** |

此外，在 340M（15B tokens）规模上也观察到一致提升：Integral KDA 将常识推理均分从 46.1 提至 46.5、真实检索均分从 21.1 提至 23.3；Integral GDN-2 将常识推理从 44.6 提至 45.0、真实检索从 19.8 提至 21.3。在 4K 训练长度外推至 20K 的 6 个长文档数据集（GovReport、QMSum、NarrativeQA、Qasper、CodeParrot、PG19）上，两个 Integral 变体在所有长度点上均稳定优于原骨干，并包揽全部 6 个数据集的最低困惑度。

### 消融实验
在 340M / 15B tokens 设定下，作者以 KDA 为基线，系统检验了「状态扩容 vs 积分时间尺度」「固定读出 vs 输入依赖读出」以及「标量 vs 逐通道门控」（S 表示标量，C 表示逐通道；调整 FFN 宽度对齐总参数量）：

| 配置 | WikiText-2 ppl ↓ | LAMBADA ppl ↓ | 常识推理 Avg. ↑ | 真实检索 Avg. ↑ | 说明 |
|------|------------------|---------------|-----------------|-----------------|------|
| KDA (基线) | 24.89 | 26.16 | 46.1 | 21.1 | 单状态基线 |
| KDA $d_k \times 2$ | 25.87 | 25.88 | 46.1 | 21.1 | 仅翻倍键维度，无增益 |
| KDA $d_v \times 2$ | 24.95 | 24.40 | 45.6 | 22.2 | 翻倍值维度，常识推理下降 |
| Two KDA states | 25.10 | 25.40 | 46.2 | 22.0 | 双独立 KDA 状态，均弱于积分状态 |
| Constant readout gate | 25.26 | 25.04 | 45.9 | 21.8 | 固定逐通道 $\bar{\boldsymbol{\gamma}}$，丢失输入自适应性 |
| 标量 $\gamma$ + 标量 $\lambda$ (S/S) | 25.18 | 28.31 | 45.1 | 22.2 | 退化明显，LAMBADA ppl 恶化 3.32 |
| 逐通道 $\gamma$ + 标量 $\lambda$ (C/S) | 25.08 | 25.30 | 46.0 | 23.0 | 仅读出门控逐通道 |
| 标量 $\gamma$ + 逐通道 $\lambda$ (S/C) | 25.07 | 26.06 | 45.8 | 23.8 | 仅积分率逐通道，检索最高但语言建模偏弱 |
| **Integral KDA (C/C, 完整模型)** | **24.97** | **24.99** | **46.5** | **23.3** | 综合语言建模、推理与检索最优 |

### 关键发现
- **增益来自「多时间尺度积分」而非「状态翻倍」**：等参数下将状态容量翻倍（$d_k \times 2$、$d_v \times 2$）或并行维护两个独立 KDA 状态，其检索均分（21.1 / 22.2 / 22.0）和常识推理（46.1 / 45.6 / 46.2）均落后于 Integral KDA（23.3 / 46.5），证明慢速累积 delta 轨迹本身的结构归纳偏置才是关键。
- **输入依赖与逐通道门控缺一不可**：把读出门控换成不依赖输入的静态参数后，真实检索从 23.3 跌至 21.8，常识推理跌至 45.9；而把门控退化为标量（S/S）则导致 LAMBADA 困惑度恶化超过 3 个点。
- **层间机制验证符合设计直觉**：在 1.3B Integral KDA 上分析 S-NIAH-2（4K）的读出范数占比发现，第 15、16 层在检索远距离针（3,122–3,922 tokens 之前）时对积分状态的依赖度显著高于检索近期针（44–132 tokens 之前），直接印证了模型自发学会了用积分状态负责长程回溯。
- **推理开销增幅克制，长度扩展优势完整保留**：在 64K 长度下，Integral KDA 仅将解码显存从 2.85 GiB 微增至 2.99 GiB（对比 Transformer++ 的 83.70 GiB），单步延迟从 3.34 ms 增至 4.63 ms（仍远低于 Transformer++ 的 42.59 ms），且完全保持与上下文长度无关的常数复杂度。

## 亮点与洞察
- **极简的「迭代平均」类比解决记忆遗忘**：作者把优化器里的指数移动平均（如 SWA / Lookahead / Schedule-Free）迁移到了测试时在线学习视角下的线性注意力状态上，用一个几乎零耦合的慢速状态把「快速消碰撞」和「慢速保历史」漂亮地拆开，既不干扰原 delta 规则的稳定性，又通过 Proposition 1 & 2 给出了干净的理论刻画。
- **即插即用的骨干通用性与工程闭环**：方法不绑定某一种特定 delta 变体，在 KDA 和 GDN-2 上都展现出稳定收益；同时作者没有停留在循环方程层面，而是完整推导了带保留权重算子的分块并行算法并给出吞吐优先/显存优先两种 FLA 内核，让多时间尺度记忆真正具备大模型预训练的可落地性。
- **可迁移的设计范式**：任何基于固定容量压缩记忆的在线学习架构（包括各类状态空间模型、测试时训练 TTT 乃至带有显式擦写机制的神经记忆模块），都可以借鉴「快写状态 + 慢积分影子状态 + 查询侧输入依赖仲裁」的思路，以极低的状态开销换取更长的有效记忆视界。

## 局限与展望
- **积分状态尚未反哺 delta 更新**：目前两个状态仅在读出端融合，积分状态不会参与指导 delta 状态的擦写决策；作者在结论中也指出，未来可以借鉴 Schedule-Free 优化器的思路，探索用平滑后的积分状态来引导或稳定快速状态的更新。
- **单步解码延迟与部分任务权衡**：双状态维护与额外读出让 1.3B 模型的单步解码延迟比原骨干增加了约 39%–50%（KDA 3.34→4.63 ms，GDN-2 3.19→4.79 ms），且 Integral GDN-2 在 S-NIAH-1/2 等简单单针检索上略有回退、在 LongBench 的代码补全子任务上两个 Integral 变体也未超过原骨干，说明快慢门控在不同任务分布下的平衡仍有调优空间。
- **与纯 Softmax 注意力在极端精确检索上仍有差距**：尽管 Integral KDA 将 1.3B 真实世界检索均分从 35.4 推高到 37.3、大幅领先其他纯循环模型，但距离 Transformer++（45.6）在精确抽取（如 FDA、SWDE）和短上下文多针检索上仍有明显鸿沟，后续与混合注意力（Hybrid Attention，如少量全注意力层）结合的收益值得系统验证。

## 相关工作与启发
- **vs Gated DeltaNet / KDA / GDN-2**：这类工作通过标量或逐通道衰减门控叠加精细化的 delta 擦写规则，在单一状态矩阵内不断强化去碰撞能力；Integral DeltaNet 直接复用它们作为快速状态，在此之上正交地叠加慢速积分状态与自适应读出，在几乎不增加参数的情况下进一步打开长程回忆上限。
- **vs Titans / ATLAS 等神经记忆（Neural Memory）**：神经记忆通过用 MLP 参数充当非线性循环状态并做测试时梯度下降来换取更高表达力，但代价是较高的计算与显存 I/O 且并行化受限；Integral DeltaNet 坚持纯线性递推结构，因此能够导出严格的分块并行矩阵算法，在保持高训练吞吐的同时显著拉升长程检索能力。
- **vs MoM（Mixture-of-Memories）与多状态路由**：MoM 等方法把 token 路由到多个相互独立的循环状态以扩容；本文的消融实验表明，单纯并联两个独立 KDA 状态的效果不及快慢级联的积分状态，说明「对同一演化轨迹做多时间尺度平滑」比单纯分摊记忆槽位更能针对性缓解覆写遗忘。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将迭代平均思想以双时间尺度状态+输入依赖逐通道读出的形式引入线性注意力，构思简洁且有清晰的解析反例支撑。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 340M/1.3B 从零预训练、六大类基准（含 20K 外推）、等参数容量与门控消融、层间机制分析及 B300 实测吞吐与延迟。
- 写作质量: ⭐⭐⭐⭐⭐ 动机到理论反例再到分块并行推导层层递进，公式干净克制，读起来非常顺畅。
- 价值: ⭐⭐⭐⭐⭐ 对 KDA/GDN-2 等前沿线性注意力骨干即插即用且开源了 FLA 实现，对长上下文高效大模型架构设计具有直接参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] History Replays Itself: Unleashing Long-Context Capability in Linear Attention](history_replays_itself_unleashing_long-context_capability_in_linear_attention.md)
- [\[NeurIPS 2026\] Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention](../../NeurIPS2026/llm_efficiency/gated_deltanet_2_decoupling_erase_and_write_in_linear_attention.md)
- [\[ICLR 2027\] LT2: Linear-Time Looped Transformers](lt2_linear-time_looped_transformers.md)
- [\[ICLR 2027\] MSA: Memory Sparse Attention for Efficient End-to-End Memory Model Scaling to 100M Tokens](msa_memory_sparse_attention_for_efficient_end-to-end_memory_model_scaling_to_100.md)
- [\[ICLR 2027\] Kalman Delta Networks: Uncertainty-aware Associative Memory](kalman_delta_networks_uncertainty-aware_associative_memory.md)

</div>

<!-- RELATED:END -->
