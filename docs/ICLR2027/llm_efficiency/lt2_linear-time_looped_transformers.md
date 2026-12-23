---
title: >-
  [论文解读] LT2: Linear-Time Looped Transformers
description: >-
  [ICLR 2027][LLM效率][Transformer] 本文提出线性时间循环 Transformer（LT2），用线性、稀疏及混合次二次注意力替换循环 Transformer 中的二次全注意力，并配套跨循环残差门控、SDPA 输出门控与三阶段后验蒸馏方案，在 1.3B 规模下不仅以纯线性复杂度匹配或超越标准循环 Transformer 的语言建模与长上下文检索质量，还将长上下文解码吞吐提升 3–5.7 倍。
tags:
  - "ICLR 2027"
  - "LLM效率"
  - "Transformer"
  - "线性注意力"
  - "稀疏注意力"
  - "混合架构"
  - "长上下文推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_efficiency/lt2_linear-time_looped_transformers/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_efficiency/lt2_linear-time_looped_transformers/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LT2: Linear-Time Looped Transformers

**会议**: ICLR 2027  
**arXiv**: [2605.20670](https://arxiv.org/abs/2605.20670)  
**代码**: [https://github.com/chili-lab/LT2](https://github.com/chili-lab/LT2)  
**领域**: LLM 效率  
**关键词**: 循环 Transformer, 线性注意力, 稀疏注意力, 混合架构, 长上下文推理  
**网页版**: [https://papernotes.org/ICLR2027/llm_efficiency/lt2_linear-time_looped_transformers/](https://papernotes.org/ICLR2027/llm_efficiency/lt2_linear-time_looped_transformers/)  

## 一句话总结
本文提出线性时间循环 Transformer（LT2），用线性、稀疏及混合次二次注意力替换循环 Transformer 中的二次全注意力，并配套跨循环残差门控、SDPA 输出门控与三阶段后验蒸馏方案，在 1.3B 规模下不仅以纯线性复杂度匹配或超越标准循环 Transformer 的语言建模与长上下文检索质量，还将长上下文解码吞吐提升 3–5.7 倍。

## 研究背景与动机
在参数规模之外，通过权重共享的深度循环来扩展有效计算深度，正成为提升小参数模型推理能力的一条重要路线。以 Universal Transformer 和 Ouro 为代表的循环 Transformer（Looped Transformer, LT）在解码前对同一组物理层重复迭代 $T$ 次，用固定参数量换取 $T$ 倍有效深度。然而，现有循环架构几乎都绑定了标准二次 softmax 全注意力：每次循环都要对完整序列重新执行全注意力计算，导致训练时的注意力计算量与推理时的 KV 缓存显存不仅随序列长度呈二次或线性增长，还会随循环次数 $T$ 叠加放大。在长上下文和大批处理场景下，标准循环 Transformer 很快遭遇解码吞吐断崖和显存溢出，使得“用循环换深度”在实际部署中难以扩展。

这一瓶颈背后的核心矛盾在于：循环 Transformer 希望借重用参数获得高参数效率，但二次全注意力的时间与显存代价在循环维度上被成倍放大；反过来，单次前向的线性注意力（如 Gated DeltaNet、KDA）或稀疏注意力（如滑动窗口、DSA）虽然具备线性时间复杂度和恒定或受控的缓存开销，却各自受限于单步秩-1 状态更新的表达上限或局部感受野，在精确长程检索与状态追踪上往往逊于全注意力。如果仅仅把次二次注意力机械塞进循环框架，还可能引发跨循环梯度震荡、无门控线性递推发散，以及注意力汇聚（attention sink）在共享权重迭代中逐轮加剧等新问题。

作者由此提出一个更具建设性的视角：循环机制与次二次注意力并非简单的“降本替代”，而是能形成双向互补——在循环中反复作用对角加低秩（DPLR）线性注意力可将单步秩-1 记忆更新升级为秩-$T$ 更新，而在稀疏注意力上循环则能把计算量转化为更宽的有效上下文覆盖。**核心 idea：构建以次二次 token mixer 为核心的线性时间循环 Transformer（LT2），通过深度级混合（GDN+DSA 与 Full+GDN）、跨循环残差门控与 SDPA 输出门控消除二次瓶颈与跨循环病理，并进一步用三阶段蒸馏将已有预训练循环 Transformer 低成本转化为线性时间混合模型。**

## 方法详解

### 整体框架
LT2 在保持循环 Transformer 权重共享与有效深度 $T \cdot N$ 不变的前提下，将物理层栈中的多头全注意力替换为次二次 token mixer（线性注意力、稀疏注意力或按深度交错的混合注意力），并在相邻循环迭代之间引入零初始化的逐通道残差门控。面对带 softmax 的变体，模型在注意力输出端额外加入逐头 sigmoid 门控以抑制跨循环放大的注意力汇聚；对于已预训练好的标准循环 Transformer（如 Ouro-1.4B），LT2 还提供一条三阶段后验蒸馏路径，仅用约 1B token 即可将其大部分全注意力层替换为线性时间 GDN 层。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入词元嵌入"] --> B["次二次循环块与跨循环残差门控<br/>用线性或稀疏 mixer 替代 MHA"]
    B --> C["深度级混合架构与 SDPA 输出门控<br/>1:4 交错混合 + 逐头 sigmoid 抑制 sink"]
    C -->|"重复 T 轮循环：循环与次二次注意力的理论协同"| B
    C -->|"第 T 轮结束"| D["输出解码头"]
    E["预训练循环模型如 Ouro-1.4B"] --> F["预训练循环模型的三阶段后验蒸馏<br/>MSE 预对齐 → 逐轮 KL 蒸馏 → 32k 续训"]
    F -.->|"转化为混合权重"| C
```

### 关键设计

**1. 次二次循环块与跨循环残差门控：消除循环中的二次瓶颈并稳定跨轮信息流**

标准循环 Transformer 在每轮迭代中都对长度为 $L$ 的序列执行 $\mathcal{O}(L^2 d)$ 的全注意力计算，同时为每轮维护随长度线性增长的 KV 缓存。LT2 将每个共享块中的多头自注意力直接替换为线性注意力（如 GLA、Mamba2、DeltaNet、GDN、KDA）或稀疏注意力（如 Sliding Window、NSA、DSA），使单层训练复杂度降至 $\mathcal{O}(L d_k d_v)$ 或 $\mathcal{O}(L w d)$，线性分支的推理状态显存更压缩为与序列长度无关的 $\mathcal{O}(d_k d_v)$。与 Ouro 一致，预训练阶段采用固定循环次数 $T$（默认 $T=4$），规避了自适应计算时间（ACT）在预训练规模下的不可微震荡、超参敏感与不规则提前停止导致的吞吐损失。

为了让深层循环在优化初期保持稳定并允许模型自主调节跨轮特征叠加，LT2 在传统块内残差之外增设了第二层“跨循环残差”：将第 $\tau$ 轮物理层栈的输出与上一轮隐状态按逐通道可学习门控 $\boldsymbol{\rho}_\tau$ 相加，即 $\mathbf{h}^{(\tau)} = \widetilde{\mathbf{h}}^{(\tau)} + \boldsymbol{\rho}_\tau \odot \mathbf{h}^{(\tau-1)}$，且将 $\boldsymbol{\rho}_\tau$ 零初始化。这样模型在训练起点等价于干净的串联循环，随后再按需开启跨轮直连通路，兼顾了深层梯度传播与迭代特征精炼。

**2. 深度级混合架构与 SDPA 输出门控：兼顾精确检索、长程压缩与抑制跨循环注意力汇聚**

纯线性循环虽然吞吐极高，但在精确长程键值检索上仍略逊于全注意力；纯稀疏循环虽训练平滑，但受限于单步窗口与残差衰减，语言建模损失略高。LT2 在深度维度上按 1:4 比例均匀交错不同注意力机制（每 4 层线性 GDN 配 1 层全注意力或稀疏 DSA），形成两条前沿配置：不含任何二次注意力的 `LT2-hybrid (GDN+DSA)` 依靠线性层做全局压缩、稀疏层做精确 KV 位置选择，而 `LT2-hybrid (Full+GDN)` 则以 20% 的全注意力层换取显著超越标准循环 Transformer 的建模与推理精度。消融同时表明，把全注意力均匀分散或首尾布置（bookend）远优于集中堆在浅层或深层，而跨循环改变注意力窗口（如粗到细或细到粗的循环级异构）反而不如固定的深度级混合。

更关键的是，作者通过展开循环轨迹发现，共享权重循环会加剧注意力汇聚（attention sink）与巨型激活（massive activation）：上一轮残差流中已经形成的首词元汇聚会被直接重新注入下一轮相同的 softmax 块，导致首词元注意力权重呈现逐轮抬升的锯齿形态，残差流 RMS 范数到第 4 轮可膨胀约 20 倍。为此，LT2 在所有含 softmax 的循环块中引入了逐头 sigmoid 的 SDPA 输出门控（门控权重同样在循环间共享），在几乎不增参数（通过微调 FFN 宽度对齐参数量）的情况下大幅压平首词元汇聚与巨型激活，在三类含 softmax 的循环模型上都带来了一致的困惑度下降与零样本精度提升。

**3. 循环与次二次注意力的理论协同：从秩-1 到秩-$T$ 记忆更新与感受野扩展**

LT2 不只是把快速算子放进循环，作者还在理论上刻画了“循环”对两类次二次注意力的独特增益。对于以 GDN、KDA 为代表的对角加低秩（DPLR）线性注意力，单次经过时对循环记忆 $\mathbf{S}_{t-1}$ 的状态转移矩阵仅在单个键向量方向上施加秩-1 擦除，因此单层有限精度下无法求解 $n \ge 3$ 的对称群 $S_n$ 状态追踪问题。当同一块被循环 $T$ 次时，各轮产生的键向量在高维空间中近似线性无关，其累积状态转移算子变为多个 DPLR 因子的乘积：

$$\mathbf{A}_t^{\mathrm{eff}} = \prod_{\tau=1}^{T} \mathrm{Diag}\!\bigl(\boldsymbol{\alpha}_t^{(\tau)}\bigr)\!\left(\mathbf{I} - \beta_t^{(\tau)} \mathbf{k}_t^{(\tau)} \mathbf{k}_t^{(\tau)\top}\right)$$

这一乘积把单步秩-1 擦除子空间提升至最高秩-$T$；由 Cartan–Dieudonné 定理，当 $T \ge d_k$ 时它可表示任意正交变换，当 $T \ge n-1$ 时单层循环即可完成 $S_n$ 前缀积追踪，同时保持谱范数有界而不失稳。对于窗口大小为 $w$ 的滑动窗口稀疏注意力，循环 $T$ 次则将组合感受野线性扩展至 $\mathcal{O}(Tw)$（且参数量比堆叠 $T$ 层少 $T$ 倍）；但作者也在附录中诚实指出，在真实带残差连接的网络里，残差短路会使有效感受野呈指数衰减并收敛到与 $T$ 无关的常数级视界，从而解释了为何纯滑动窗口循环效果有限，以及为何需要用动态选块的 DSA 或与线性 GDN 混合来真正打开长上下文能力。

**4. 预训练循环模型的三阶段后验蒸馏：低成本将既有全注意力循环模型转化为 LT2**

从零预训练循环模型成本高昂，为此 LT2 扩展了 RADLADS 风格的混合蒸馏流程，将已预训练好的标准循环 Transformer（Ouro-1.4B）直接转化为保留 25% 全注意力层的 `Ouro-Hybrid-1.4B`。学生模型复用教师的词嵌入、FFN 与归一化层权重，仅把大部分全注意力层替换为 GDN。整个转化分为三阶段，总计仅需约 1B（准确为约 1.3B）token：第一阶段在 512 长度上用 100M 通用语料对齐所有 GDN 块与教师注意力的残差输出（MSE 损失）；第二阶段通过 KL 引导的层选择器恢复最关键的 6 层全注意力，在 4096 长度的 600M 通用语料上对每一轮循环的 top-$k$ 教师 logits 执行加权 KL 蒸馏；第三阶段在 32k 长度的 35K 条 OpenThoughts-v3 推理数据（600M token）上继续蒸馏，同步补齐长上下文能力与数学推理短板。

### 损失函数 / 训练策略
从零预训练采用 FineWeb-Edu 100B token 语料（序列长度 4096，Llama tiktoken 词表 128,256），在 0.6B（宽 1024，25 物理层）和 1.3B（宽 2048，16–25 物理层）两个规模下统一设 $T=4$、AdamW（$\beta_1=0.9, \beta_2=0.95$，权重衰减 0.1，梯度裁剪 1.0，bf16 混合精度）训练 255,000 步；1.3B 峰值学习率为 $3\times 10^{-4}$，0.6B 为 $1.5\times 10^{-4}$，线性预热后余弦衰减至峰值的 $10^{-6}$。

后验蒸馏的第二、三阶段引入面向循环架构的逐轮 top-$k$ KL 蒸馏目标：

$$\mathcal{L}_{\mathrm{KD}} = \sum_{\tau=1}^{T} w_t^{(\tau)} \, \mathrm{KL}\!\left(\sigma_{\mathrm{top}\text{-}k}\!\bigl(z_{\mathcal{T}}^{(\tau)} / T_{\mathrm{kd}}\bigr) \,\Big\|\, \sigma_{\mathrm{top}\text{-}k}\!\bigl(z_{\mathcal{S}}^{(\tau)} / T_{\mathrm{kd}}\bigr)\right)$$

其中 $z_{\mathcal{T}}^{(\tau)}$ 与 $z_{\mathcal{S}}^{(\tau)}$ 分别为教师与学生在第 $\tau$ 轮循环输出的 logits，$\sigma_{\mathrm{top}\text{-}k}$ 在教师概率最高的 $k$ 个词元上重新归一化 softmax。权重调度 $\mathbf{w}_t$ 先渐进预热并在前半程对所有循环施加均匀监督，后半程再切换为仅监督最终轮输出，从而兼顾多轮梯度稳定性与最终解码精度。

## 实验关键数据

### 主实验
在 FineWeb-Edu 100B token 预训练设定下（$T=4$，八项零样本基准均值：ARC-E/C、HellaSwag、PIQA、WinoGrande、OBQA、SciQ、BoolQ），主要结果如下表（注：论文正文与表 3/4 对 1.3B 基线 `Full+GDN` 和 `GDN+DSA` 引用了略有差异的数值 `9.31/61.39` 与 `9.72/59.23`，但各处排序完全一致，下表按论文表 2 原始数据列示）：

| 规模 | 模型 | 困惑度 PPL (↓) | ARC-E | ARC-C | HellaS. | PIQA | WG | Avg. (↑) |
|------|------|----------------|-------|-------|---------|------|----|----------|
| 0.6B | Transformer | 13.14 | 63.09 | 30.72 | 47.43 | 69.53 | 56.24 | 51.34 |
| 0.6B | Looped Transformer (ref) | 11.92 | 67.13 | 34.67 | 53.29 | 70.58 | 62.83 | 56.42 |
| 0.6B | Looped GDN (LT2-LA) | 12.06 | 66.43 | 33.89 | 52.62 | 70.27 | 61.48 | 55.74 |
| 0.6B | Looped DSA (LT2-SA) | 12.08 | 66.37 | 33.82 | 52.53 | 70.23 | 61.42 | 55.67 |
| 0.6B | Looped Hybrid (GDN+DSA) | 11.85 | 67.43 | 34.53 | 53.42 | 70.63 | 62.92 | 56.53 |
| 0.6B | Looped Hybrid (Full+GDN) | **11.43** | **69.82** | **37.34** | **55.83** | **72.62** | **64.61** | **58.65** |
| 1.3B | Transformer | 10.65 | 67.52 | 33.84 | 52.47 | 71.03 | 61.48 | 56.04 |
| 1.3B | Looped Transformer (ref) | 9.87 | 70.83 | 37.54 | 57.06 | 72.43 | 65.83 | 59.27 |
| 1.3B | Looped GDN (LT2-LA) | 9.75 | 71.28 | 38.33 | 57.73 | 73.37 | 66.26 | 59.92 |
| 1.3B | Looped KDA (LT2-LA) | 9.68 | 71.57 | 38.62 | 57.99 | 73.53 | 66.42 | 60.14 |
| 1.3B | Looped DSA (LT2-SA) | 9.97 | 69.93 | 36.93 | 56.38 | 71.94 | 64.87 | 58.54 |
| 1.3B | Looped Hybrid (GDN+DSA) | 9.50 | 72.44 | 39.33 | 58.84 | 73.98 | 67.13 | 60.73 |
| 1.3B | Looped Hybrid (Full+GDN) | **9.12** | **74.82** | **41.63** | **61.04** | **75.93** | **69.52** | **62.89** |

在真实长上下文检索与长度外推评测中（模型均在 2048 长度预训练，NIAH-4096 检验外推能力，见论文表 5），循环结构为各基底普遍带来 2–4 分知识检索提升，而 LT2 混合变体同时打破了全注意力在 4096 长度外推归零的局限：

| 模型 (1.3B) | SWDE | SQuAD | FDA | NQ | DROP | NIAH-S1 (4k) | NIAH-S2 (4k) | NIAH-S3 (4k) |
|-------------|------|-------|-----|----|------|--------------|--------------|--------------|
| Transformer | 48.9 | 46.6 | 58.4 | 31.7 | 26.4 | 0.0 | 0.0 | 0.0 |
| Looped Transformer | 52.8 | **49.4** | 61.7 | 33.6 | 28.1 | 0.0 | 0.0 | 0.0 |
| Looped GDN | 34.9 | 41.8 | 30.6 | 27.0 | 25.9 | **99.8** | 53.2 | 35.8 |
| Looped Hybrid (GDN+DSA) | 51.6 | 48.0 | 60.4 | 33.0 | 28.4 | 91.4 | 77.6 | 60.3 |
| Looped Hybrid (Full+GDN) | **53.1** | 48.9 | **62.0** | **34.0** | **30.2** | 93.5 | **81.0** | **63.7** |

推理效率方面（单张 H100 80GB，$T=4$）：在 8k 上下文、batch size 8 时，`LT2-hybrid (GDN+DSA)` 实现约 5.7× 解码吞吐（125 vs. 22 tokens/s），`LT2-hybrid (Full+GDN)` 实现约 5× 吞吐；到 32k 上下文时，标准循环 Transformer 在 batch size 4 约 16k、batch size 8 约 8k 即显存溢出，而 `Looped GDN` 与 `Hybrid (Full+GDN)` 在所有 batch size（1–8）下均能跑满 32k 并保持近乎平坦的解码速率（bs=1、32k 时快约 3×）。后验蒸馏得到的 `Ouro-Hybrid-1.4B` 仅用约 1B token 就保留了教师质量，并在通用零样本基准上超越同级别 1B 开源小模型、逼近 3B–4B 模型。

### 消融实验
在 1.3B / $T=4$ / 100B token 设定下，对混合比例、层排布、混合层级（表 3）及 SDPA 输出门控（表 4）的系统消融如下：

| 消融维度 | 配置 | PPL (↓) | Avg. (↑) | 说明 |
|----------|------|---------|----------|------|
| 混合比例 (Full:GDN) | 1:0 (Looped Transformer) | 9.87 | 59.27 | 全二次注意力基线 |
| 混合比例 (Full:GDN) | 1:1 交错 | 9.41 | 60.92 | 全注意力过多削弱循环正则 |
| 混合比例 (Full:GDN) | 1:4 交错 (默认) | **9.31** | **61.39** | 清晰倒 U 形最优点 |
| 混合比例 (Full:GDN) | 1:6 / 1:12 交错 | 9.36 / 9.74 | 61.07 / 59.51 | 注意力过少损伤精确检索 |
| 混合比例 (Full:GDN) | 0:1 (Looped GDN) | 10.02 | 58.42 | 纯线性无全注意力 |
| 深度排布 (固定 1:4) | Bookend (首尾全注意力) | **9.27** | **61.52** | 略优于均匀交错 |
| 深度排布 (固定 1:4) | Front-loaded / Back-loaded | 9.45 / 9.53 | 60.61 / 60.43 | 集中一端掉点超 0.7 |
| 混合层级 | Loop-level 粗到细 / 细到粗 | 9.36 / 9.42 | 60.71 / 61.10 | 均不及深度级交错 (61.39) |
| 混合层级 | 随机采样 + 5 路多数投票 | 9.26 | 61.55 | 需 5× 推理算力，性价比低 |
| SDPA 输出门控 | Looped Transformer (无 → 有) | 9.87 → 9.39 | 59.27 → 60.70 | +1.43 提升，最大收益 |
| SDPA 输出门控 | Full+GDN (无 → 有) | 9.31 → 9.03 | 61.39 → 62.33 | +0.94 提升，新最优 |
| SDPA 输出门控 | GDN+DSA (无 → 有) | 9.72 → 9.53 | 59.23 → 59.96 | +0.73 提升，一致有效 |

### 关键发现
- **门控与 Delta Rule 是线性循环稳定的双支柱**：训练稳定性诊断显示，既无数据依赖门控也无 Delta Rule 的 `Looped RetNet` 直接发散；只具备其一的 `Looped Mamba2` 和 `Looped DeltaNet` 虽收敛但伴随梯度尖峰；同时具备两者的 `Looped GDN` 梯度范数全程低于全注意力循环且损失曲线最平滑。
- **合成“状态追踪+检索”任务中，循环对次二次注意力的加成远大于全注意力**：在 $n=m$ 的位数组交换检索课程任务上，标准循环 Transformer 无论增加多少轮次都卡在第 4 阶（$n_{\max}=64$），而纯次二次的 `Looped NSA`、`Looped GDN+Window` 和 `Looped GDN+NSA` 均突破到第 5 阶（$n_{\max}=128$），以同参数量将最大可解长度翻倍。
- **1:4 深度级交错与 SDPA 门控贡献最显著**：混合比例呈现干净的倒 U 形，1:4 是以最少全注意力恢复检索且保留线性分支正则效果的甜点；SDPA 输出门控在全部三类含 softmax 的循环模型上均带来 0.73–1.43 分的稳定收益，且全注意力占比越高、被放大的 sink 越严重，门控收益也越大。
- **蒸馏性能受数据配比与多轮监督共同主导**：在蒸馏 `Ouro-Hybrid-1.4B` 时，通用语料（DCLM）保障常识得分，第三阶段接入 32k 长度的 OpenThoughts-v3 推理数据显著缩小数学推理差距，而逐轮 KL 监督和渐进长度扩展对 RULER 多键检索保持至关重要。

## 亮点与洞察
- **把“循环”与“次二次注意力”的关系从工程拼接上升到机制互补**：作者不仅在经验上验证了混合加速，还用 DPLR 秩-$T$ 乘积（Cartan–Dieudonné 定理）和稀疏感受野展开解释了循环如何补齐线性/稀疏注意力的理论短板，同时诚实剖析残差短路对纯滑窗有效感受野的限制。
- **首次实证揭示并缓解“跨循环注意力汇聚叠加”现象**：共享权重循环会把上一轮的 attention sink 和巨型激活反复注入下一轮 softmax，使残差范数飙升至约 20×；仅在循环块内加一个共享的逐头 sigmoid SDPA 输出门控就大幅压平了这一病理并带来 ~1 分稳定增益，该 trick 可直接迁移到任何递归深度或循环推理 Transformer 中。
- **从零预训练与后验蒸馏双轨并行，给出可落地的帕累托前沿**：`GDN+DSA` 提供零二次注意力的纯线性时间前沿，`Full+GDN` 提供质量超越标准循环 Transformer 且快约 5× 的前沿，而约 1B token 的三阶段蒸馏流程让社区无需从头预训练即可改造现有循环模型，并已开源代码与 `Ouro-hybrid-1.4B` 权重。

## 局限与展望
- **作者承认的两项架构空白**：本文仅探索了深度级混合与简单的滑窗递减/递增循环调度，尚未研究跨循环切换不同注意力家族的完整“循环级混合”；此外，跨循环之间尚未设计显式的循环隐状态（recurrent state $\mathbf{S}_t$）传递机制，当前各轮线性状态相互独立，未来若引入跨轮状态继承有望进一步增强长程记忆与算力复用。
- **预训练固定循环次数与表格数值口径瑕疵**：受限于 ACT 的训练不稳定与不规则批处理吞吐损耗，本文全程使用固定 $T=4$，尚未验证线性时间循环与动态早停的结合；另外论文 v2 中表 2（1.3B）与正文/表 3、表 4 对同一 1.3B 混合模型的困惑度与均值存在口径出入（如 Full+GDN 在表 2 为 9.12/62.89，在表 3/4 为 9.31/61.39），且预训练实验止步于 1.3B / 100B token，更大规模下的缩放规律仍有待验证。
- **可行的改进方向**：可在 LT2 中设计可学习的跨循环状态门控以复用上一轮的 GDN 矩阵状态；结合块级或序列级轻量路由实现硬件友好的动态循环步数；并探索在 7B+ 规模下将 `Full+GDN` 与 SDPA 门控、后训练长思维链强化学习联合优化。

## 相关工作与启发
- **vs Universal Transformer / Ouro**：这类经典循环 Transformer 通过层权重共享换取参数效率与潜在推理深度，但绑定二次全注意力导致长上下文 FLOPs 与 KV 缓存随循环次数叠加恶化；LT2 保留其循环范式，通过替换线性/稀疏混合注意力与 SDPA 门控打破长上下文扩展瓶颈，并可直接将 Ouro 蒸馏为线性时间版本。
- **vs Jamba / Kimi Linear / Olmo Hybrid**：主流非循环混合模型同样按深度交错线性与全注意力以平衡效率与召回，但缺乏深度维度的权重复用；LT2 将混合注意力引入循环维度，利用循环把单步 DPLR 状态更新提升为高秩变换，在同参数量下进一步推高了质量–吞吐帕累托前沿。
- **vs RADLADS / KL-guided Hybrid Distillation**：已有蒸馏工作针对非循环 Transformer 替换为混合线性注意力；LT2 针对循环模型多轮前向的特点，增加了逐轮 top-$k$ KL 监督与从均匀多轮到最终轮的权重退火，并叠加 32k 推理语料续训，解决了循环模型蒸馏中的多键检索退化与梯度不稳定问题。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将次二次注意力与循环 Transformer 系统结合，既有 DPLR 秩-$T$ 升级与残差感受野衰减的理论分析，又发现了跨循环 attention sink 叠加问题并给出简洁解法。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 0.6B/1.3B 语言建模、32k 吞吐与显存边界、合成状态追踪+检索、真实长上下文 NIAH 外推、多维消融以及 Ouro-1.4B 后验蒸馏，维度非常全面。
- 写作质量: ⭐⭐⭐⭐☆ 逻辑主线清晰、图表直观且分析诚实，但 arXiv v2 中表 2 与表 3/4 存在少量 1.3B 基线数字口径不一致的细节瑕疵。
- 价值: ⭐⭐⭐⭐⭐ 直接攻克了循环 Transformer 走向长上下文与高效小模型部署的核心障碍，并开源代码与 1.4B 蒸馏权重，对端侧与高效推理架构具有很强的实用参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers](loopspec_pipelined_self-speculative_decoding_for_looped_transformers.md)
- [\[ICLR 2027\] Variable-Width Transformers](variable-width_transformers.md)
- [\[ICLR 2026\] LoopFormer: Elastic-Depth Looped Transformers for Latent Reasoning via Shortcut Modulation](../../ICLR2026/llm_efficiency/loopformer_elastic-depth_looped_transformers_for_latent_reasoning_via_shortcut_m.md)
- [\[ICLR 2027\] Integral DeltaNet: Improved Linear Attention with Adaptive Memory Integration](integral_deltanet_improved_linear_attention_with_adaptive_memory_integration.md)
- [\[NeurIPS 2025\] ZeroS: Zero-Sum Linear Attention for Efficient Transformers](../../NeurIPS2025/llm_efficiency/zeros_zero-sum_linear_attention_for_efficient_transformers.md)

</div>

<!-- RELATED:END -->
