---
title: >-
  [论文解读] History Replays Itself: Unleashing Long-Context Capability in Linear Attention
description: >-
  [ICLR 2027][LLM效率][线性注意力] 本文提出免训练、即插即用的稀疏情景记忆接口 NoteBank，将线性注意力模型的长期证据保存与循环状态计算解耦，仅凭主干自身原生特征完成问题无关的片段归档、多通道寻址与原文前向重放，在 1M token 长度下将 Gated DeltaNet 的 RULER 检索准确率从 1.7% 提升至 70.3%，且额外 FLOPs 不足 0.025%、持久存储仅为同规模全注意力 KV 缓存的约 1/2,600。
tags:
  - "ICLR 2027"
  - "LLM效率"
  - "线性注意力"
  - "长上下文"
  - "稀疏情景记忆"
  - "原生特征检索"
  - "证据重放"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_efficiency/history_replays_itself_unleashing_long-context_capability_in_linear_attention/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_efficiency/history_replays_itself_unleashing_long-context_capability_in_linear_attention/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# History Replays Itself: Unleashing Long-Context Capability in Linear Attention

**会议**: ICLR 2027  
**arXiv**: [2610.15715](https://arxiv.org/abs/2610.15715)  
**OpenReview**: [https://openreview.net/forum?id=Q9UhSURI9U](https://openreview.net/forum?id=Q9UhSURI9U)  
**领域**: LLM 效率  
**关键词**: 线性注意力, 长上下文, 稀疏情景记忆, 原生特征检索, 证据重放  
**网页版**: [https://papernotes.org/ICLR2027/llm_efficiency/history_replays_itself_unleashing_long-context_capability_in_linear_attention/](https://papernotes.org/ICLR2027/llm_efficiency/history_replays_itself_unleashing_long-context_capability_in_linear_attention/)  

## 一句话总结
本文提出免训练、即插即用的稀疏情景记忆接口 NoteBank，将线性注意力模型的长期证据保存与循环状态计算解耦，仅凭主干自身原生特征完成问题无关的片段归档、多通道寻址与原文前向重放，在 1M token 长度下将 Gated DeltaNet 的 RULER 检索准确率从 1.7% 提升至 70.3%，且额外 FLOPs 不足 0.025%、持久存储仅为同规模全注意力 KV 缓存的约 1/2,600。

## 研究背景与动机
线性注意力与选择性状态空间模型（如 Mamba-2、DeltaNet、Gated DeltaNet）通过将历史压缩进固定大小的循环状态，实现了线性时间复杂度与常数显存占用，已成为当前长上下文高效架构与混合模型（如 Jamba、MiniMax-01、Qwen3.5）的重要基石。然而，这类架构在实际长文档检索与联想召回上表现远逊于全注意力 Transformer：当上下文延伸至数十万甚至百万 token 时，模型几乎无法准确提取远距离细节，学术界也由此普遍认为「固定状态容量构成了线性注意力长上下文能力的根本上限」。

这一瓶颈的核心矛盾在于，现有线性注意力强迫同一个固定大小的循环状态同时承担「持续计算」与「长期记忆」两项互相冲突的职责。持续计算要求状态不断变换、融合并压缩新信息，而长期记忆要求在尚不知晓未来问题的前提下，把特定历史证据无损保留以备后续召回。即便引入门控遗忘或 Delta 规则等更精细的状态更新机制（如 Gated DeltaNet-2、Titans），只要历史仍在不断增长而状态维度受限，持续压缩就不可避免地带来覆盖与遗忘，甚至在超长输入下诱发状态数值爆炸。

本文跳出了「把一切塞进循环状态」的思维定式，指出循环状态记不住远距离细节，并不意味着预训练线性注意力主干在拿到这些细节后不会使用它们。**核心 idea：构建一套与主干参数完全冻结兼容的稀疏情景记忆 NoteBank——在看到问题前利用主干原生键特征在线归档高独特性原文片段并建立紧凑查询地址，提问时由主干各层各头原生查询特征投票检索，再把命中的少量原文直接通过主干原生前向传播重放，从而以极低开销打破固定状态的长上下文天花板。**

## 方法详解

### 整体框架
NoteBank 在不改动预训练线性注意力或混合模型任何权重与架构的前提下，与主干的常规因果编码并行维护一个稀疏文本归档库。推理过程分为写入、寻址和重放读取三个阶段：编码长上下文时，主干照常逐块推进循环状态，同时借助原生键向量筛选最具独特性的原文片段，并用对应位置的紧凑查询向量为每个片段建立跨层跨头地址；当用户问题到达时，系统从保留的上下文状态分叉出一个临时副本编码问题，用原生查询特征与笔记库做多通道匹配并投票选出最相关的若干片段；最后从同一上下文状态的干净副本出发，按原文顺序将检索到的少量文本片段重新送入主干前向传播，再处理问题并生成答案。项目主页位于 [https://nanboli.github.io/notebank-page](https://nanboli.github.io/notebank-page)。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["长上下文分块流式输入"] --> B["问题无关的稀疏笔记写入<br/>键独特性选段 + 压缩查询地址"]
    B --> C["保留上下文循环状态 + 稀疏笔记库"]
    C -->|用户问题到达| D["原生特征多通道寻址<br/>查询晚交互匹配 + 跨头投票"]
    D --> E["原生前向重放与可选读取适配<br/>重放 Top-R 原文后生成回答"]
```

### 关键设计

**1. 问题无关的稀疏笔记写入：用原生键独特性在线筛选并压缩索引**

在尚未看到后续问题时，系统必须决定上下文里哪些片段值得留档，又不能引入昂贵的外部编码器。NoteBank 将长上下文切分为互不重叠的定长分块（默认 GDN/GDN-2 取 $C=512$，Mamba-2 取 $C=256$），并在每个分块头部拼接前一块末尾 32 个 token 作为滑动衔接区，避免关键证据恰好被块边界截断。在每个完整分块内，NoteBank 直接复用主干前向计算已产出的原生键向量，先对其做 $\ell_2$ 归一化并求分块归一化均值，再用余弦距离度量每个 token 在单个层-头通道上的「独特性」，最后跨所有循环层与注意力头取平均得到 token 级显著度：

$$d_t^{\ell,h} = 1 - \left\langle \widehat{\bm{k}}_t^{\ell,h}, \overline{\bm{\mu}}_{\mathcal{C}(t)}^{\ell,h} \right\rangle, \qquad d_t = \frac{1}{|\mathcal{L}\times\mathcal{H}|}\sum_{(\ell,h)\in\mathcal{L}\times\mathcal{H}} d_t^{\ell,h}$$

这种基于分块均值的偏离度能自然突出携带罕见实体、数值或局部关键事实的 token，且完全复用原生前向特征、无需额外模型。具体成段时，写入器用 48 token 的滑动窗口累计 $d_t$，选出得分最高的窗口，以其中心 token 所在句子为起点，向左右交替扩展相邻完整句子直至达到单条笔记长度上限 $B$（默认 $B=64$ token）。每块最多写入 $W$ 条笔记（默认 $W=2$），写完第一条后排除与其重叠的所有句子，再从剩余区域选第二条。对于每条归档笔记，系统保存其原始 token ID，并在每个层-头通道独立挑出该片段内键独特性最高的 token 位置，抽取该位置的原生查询向量做固定随机坐标采样（维度压缩至 $d_\rho=16$，BF16 存储，无任何可训练参数）作为通道地址。之所以用「键独特性选位、查询向量建址」，是因为后续检索要与问题的查询特征做对齐，各通道独立选位又能让不同层和头关注同一片段内的不同线索。

**2. 原生特征多通道寻址：跨层跨头晚交互匹配与投票路由**

当问题到达时，传统外部检索器（如 BGE）需要额外编码整库文本，既破坏单模型自洽性又引入显著延迟。NoteBank 直接复制一份当前保留的上下文推理状态，让冻结主干在上面跑一次问题前向传播，抽取问题中每个 token 的原生查询向量，并用与写入阶段完全相同的固定坐标映射压缩到 $d_\rho=16$ 维。随后，每个循环层-头通道独立计算每条笔记地址与问题所有 token 查询之间的最大余弦相似度（类似 ColBERT 的晚交互机制），并把一票投给本通道得分最高的笔记：

$$s_i^{\ell,h} = \max_{1\le \tau \le |\bm{Q}|} \left\langle \widehat{\bm{u}}_\tau^{\ell,h}, \widehat{\bm{\rho}}_i^{\ell,h} \right\rangle, \qquad V_i = \sum_{(\ell,h)\in\mathcal{L}\times\mathcal{H}} \mathbf{1}\!\left[i = \operatorname*{arg\,max}_j s_j^{\ell,h}\right]$$

最终按总票数选出前 $R$ 条笔记（平票时优先早插入的笔记），按原始文档位置先后顺序拼接其 token ID 构成重放序列，并立刻释放用于问题探测的临时状态。用离散投票替代跨通道直接加权求和，可以避免个别数值尺度异常的通道主导排序，让数百个异构层-头通道（如 GDN 有 192 个、Qwen3.5-9B 的 GDN 模块有 384 个）以鲁棒的集成方式共同定位相关证据。

**3. 原生前向重放与可选读取适配：复用主干计算并解耦状态复位**

检索到证据后，与 InfLLM 或状态缓存方法复用旧隐状态不同，NoteBank 直接把原始 token 序列送回主干执行常规前向传播：从保留的上下文状态复制一份读取状态，先重放长度至多为 $R\times B$ 的检索片段，再重新输入问题并自回归生成答案。由于重放完全走主干原生计算路径，不需要单独的神经阅读器，也能无缝继承 Flash Linear Attention 等硬件并行加速算子；对于混合架构（如 Qwen3.5-9B），重放文本会完整穿过循环层与全注意力层，使局部或全局注意力也能直接看到远距证据。

这一解耦设计还带来了一个对 Mamba-2 尤为关键的副产品：在超长上下文下，原生 Mamba-2 会在回答前就出现循环状态幅值爆炸，导致输出完全崩溃。因为历史证据已经独立保存在笔记库中，NoteBank 可以在重放前直接对循环状态做缩放甚至清零复位（$\bm{S}^{\ell,h} \leftarrow \lambda \bm{S}^{\ell,h}$，取 $\lambda=0$，同时保留卷积缓存与位置信息），绕过崩溃的累积状态而仅凭重放证据作答。此外，若希望模型在复杂自然语言任务上更挑剔地利用重放文本、忽略潜在干扰片段，还可以可选地挂载轻量 LoRA 适配器（NB-LoRA），仅在重放与问答阶段开启，上下文编码与检索阶段保持关闭，不改变写入与寻址行为。

### 损失函数 / 训练策略
NoteBank 的默认形态（NB-TF）完全免训练，直接复用冻结的预训练权重。在可选的读取适配变体（NB-LoRA）中，作者仅在主干的 4 个选定层插入低秩适配器（秩 $r=8$，缩放 $\alpha=16$，GDN 作用于 Q/K/V/O 投影，Mamba-2 作用于 $x$/B/C 及输出投影），上下文状态与离散笔记检索结果视为常量，仅对答案 token（含 EOS）计算平均负对数似然损失，让梯度穿过重放与问答阶段更新适配器参数。训练数据由 2,400 条源自 Natural Questions 的短答样本构成（总计不足 9.3M token，包含 1,722 条可回答与 678 条无支持证据样本），使用 AdamW 训练 600 步（学习率 $5\times 10^{-4}$，每步累积 4 条样本），每个主干仅训练一套通用适配器即可零微调泛化到全部 12 项 LongBench 任务。

## 实验关键数据

### 主实验
作者首先在 1.3B 参数量级的 Gated DeltaNet（GDN）、GDN-2 与 Mamba-2 上测试 4K 至 1M 长度的 6 项 RULER-NIAH 检索任务，并与全注意力、滑窗（SW4K）及 InfLLM Transformer 对比 1M 长度下的检索精度与实测资源开销（H100 80GB，batch size 1，生成 32 token）：

| 模型与方法 | RULER @ 1M (%) | 相对 Plain 提升 | 额外 FLOPs (%) | GPU 峰值显存 (GiB) | CPU 归档开销 (MiB) |
|---|---|---|---|---|---|
| GDN (Plain) | 1.71 | - | 0 | 2.93 | 0 |
| GDN + NB-TF (top-2) | **70.33** | +68.62 | 0.025 | 3.27 | 0.98 |
| GDN-2 + NB-TF (top-2) | ~70 | +66.6 | $\le$0.025 | - | - |
| Mamba-2 + NB-TF (top-2) | - | +37.8 | $\le$0.025 | - | - |
| Transformer 1.3B (Full) | 0.00 | - | - | 55.18 | 0 |
| Transformer 1.3B (SW4K) | 1.17 | - | - | 5.41 | 0 |
| Transformer 1.3B (InfLLM) | 0.00 | - | - | 7.30 | 48,930.00 |

在自然长文档与多轮智能体记忆基准上，NoteBank 同样在 1.3B 基础模型（LongBench-v1，12 任务宏平均）以及更大规模的开源后训练模型（MemoryAgentBench 2,100 题与 LongBench-v2 375 题子集）上取得稳定收益：

| 基准 | 主干模型 | Plain | JRT / Clean start | NB-TF | NB-LoRA |
|---|---|---|---|---|---|
| LongBench-v1 (Overall) | GDN (1.3B, 2K 预训练) | 15.49 | 15.67 (JRT) | 16.07 (top-1) | **23.03** |
| LongBench-v1 (Overall) | Mamba-2 (1.3B, 4K 预训练) | 6.79 | 5.12 (JRT) | 13.43 (top-4) | **17.10** |
| LongBench-v1 (Overall) | Transformer† / Titans+SSC† (16K 预训练) | 16.05 / 16.50 | - | - | - |
| MemoryAgentBench | Mamba-2-8B | 0.0 | 13.0 (Clean start) | **14.7** (top-4) | - |
| MemoryAgentBench | Qwen3.5-9B (YaRN) | 55.7 | - | **56.8** (top-4) | - |
| LongBench-v2 (QA/对话) | Qwen3.5-9B (YaRN) | 46.1 | - | **49.3** (top-8) | - |

### 消融实验
为剖析性能瓶颈，作者在固定笔记库与 top-1 重放预算下对比了不同路由信号（表 3/表 8，LongBench 使用固定 LoRA 阅读器），并在 GDN 上用 $2\times 2$ 对照实验将「记忆访问收益」与「读取适配收益」彻底拆开（表 4）：

| 路由信号 | 外部检索器 | 1M 路由耗时 (ms) | RULER @ 1M (GDN / Mamba-2) | LongBench (GDN / Mamba-2) |
|---|---|---|---|---|
| Random | 无 | - | 1.7 / 0.0 | 21.96 / 13.83 |
| Input embedding | 无 | 7,600 | 30.8 / 20.8 | 22.40 / 16.70 |
| Native (NB 默认) | 无 | **26** | 59.8 / 37.6 | 23.03 / 14.25 |
| BM25 | 词法索引 | 87 (CPU) | **64.0** / **52.7** | 23.50 / **18.66** |
| BGE | 外部编码器 | 2,630 (全库编码) | 45.4 / 34.0 | **23.77** / 17.24 |

| GDN 配置（top-1） | RULER @ 1M (Frozen) | RULER @ 1M (LoRA) | LongBench (Frozen) | LongBench (LoRA) |
|---|---|---|---|---|
| w/o NoteBank | 1.7 | 1.7 | 15.49 | 22.72 |
| w/ NoteBank | **59.8** | 58.4 | **16.07** | **23.03** |

### 关键发现
- **长距检索增益来自记忆解耦，而自然任务增益高度依赖读取适配**：GDN 上 $2\times 2$ 拆解清楚显示，在 1M RULER 上仅靠 LoRA 不加 NoteBank 仍是 1.7%，而免训练 NB-TF 直接跃升至 59.8%；但在 LongBench 上，不加 NoteBank 仅做 LoRA 就已从 15.49 涨到 22.72，叠加 NoteBank 仅再增 0.31 分。且在摘要任务上 NB-LoRA 反而低于 NB-TF（GDN 11.37 vs 13.52，Mamba-2 7.46 vs 16.51），说明短答数据微调的读取器存在任务偏向。
- **GDN 路由已接近归档上限，Mamba-2 仍有巨大路由潜力**：Oracle 选笔记干预实验表明，在 1M RULER（top-4）上，GDN 用原生路由已达 75.0%，换 Oracle 仅微升至 75.7%；而 Mamba-2 从 40.4% 暴涨至 61.6%。类似地，替换为 BM25 后 Mamba-2 在 1M RULER 上可从 37.6% 提升到 52.7%。这与两者通道数差异（GDN 192 通道 vs Mamba-2 仅 48 通道）高度相关。
- **Mamba-2 超长上下文失效很大程度源于状态爆炸**：在 MemoryAgentBench 上，Mamba-2-8B 裸跑得分为 0.0，仅做无重放的状态清零（Clean start）就恢复到 13.0%，叠加重放进一步升至 14.7%（单跳 FactConsolidation 从 14.0 提至 22.0），印证了「解耦后允许重置损坏状态」的实用价值。
- **成本近乎「免费午餐」，但超参最优点依赖主干**：1M 长度下 GDN 持久上下文存储仅 74.5 MiB（含 48 MiB 循环状态、1.125 MiB 卷积缓存、24.4 MiB GPU 地址与辅助张量及约 1 MiB CPU 文本），约为同规格 BF16 全 MHA KV 缓存（192 GiB）的 1/2,638；端到端延迟增加 10.6%–13.2%（1M 下 125.11s → 140.64s）。超参消融显示 $W=2$ 全面优于 $W=1$；1M RULER 在 $(B,R)=(128,4)$ 达最优（GDN 76.8%，Mamba-2 41.3%），但 LongBench NB-LoRA 下 GDN 最优在 $(256,2)$（24.13）、Mamba-2 在 $(128,4)$（17.81），且过大分块（$C=2048$）会显著损伤覆盖率。

## 亮点与洞察
- **「键独特性选位 + 查询向量建址 + 原文前向重放」的自洽原生闭环**：仅靠预训练模型自身现成的 $k/q$ 投影和前向计算，不加任何外部 embedding 模型、独立检索器或神经阅读器，就把原本脆弱的线性注意力变成了具备百万 token 情景记忆的系统，工程落地极其干净。
- **实证拆穿「固定状态 = 能力天花板」的认知误区**：论文用极低成本证明了预训练仅 2K 长度的 1.3B GDN 实际上具备在 1M 语境下高精度利用远距证据的能力，真正受限的是单状态兼顾计算与存储的接口设计。
- **面向混合架构与状态不稳定模型的天然兼容性**：不仅在纯循环模型上有效，对已具备强大长上下文能力的后训练混合模型 Qwen3.5-9B 依然带来 LongBench-v2 +3.2% 的即插即用增益；同时解耦记忆为处理 SSM 长序列数值发散提供了「清零重放」的新思路。
- **坦诚且扎实的归因诊断**：论文没有把 NB-LoRA 的亮眼涨点笼统归功于 NoteBank，而是主动做了 Table 4 的 $2\times 2$ 控变量实验和 Oracle 干预，清晰界定了「记忆召回」与「任务适配」各自的真实贡献边界。

## 局限与展望
- **多线索与全局聚合任务受限于稀疏写入和重放预算**：在 RULER 多查询/多值任务以及需要全局综合的摘要任务上，仅靠每块 2 条短笔记与极小 top-$R$ 重放容易遗漏分散证据或引入局部干扰。
- **穷举路由与归档存储仍随长度线性增长**：虽然在 1M 长度下路由仅耗 26 ms、地址仅占 24.4 MiB，但面对千万级甚至无限流式代理记忆，仍需引入近似最近邻索引（ANN）或分层遗忘/合并机制。
- **写入策略纯启发式且高度依赖主干表征质量**：当前仅凭单块内键余弦偏离度选句，无法感知跨块语义重要性；且对通道数少的主干（如 Mamba-2）原生路由明显弱于 BM25，未来可通过轻量端到端微调写入门控或混合词法-原生双路路由进一步释放上限。
- **LongBench 上的净记忆增益有待更强自然基准验证**：在 GDN 上开启 LoRA 后，加与不加 NoteBank 在 LongBench-v1 总分上仅差 0.31 分，说明 12 项短/中长文档子集尚未充分拉开原生阅读与外部归档的差距，后续需要在更长真实多跳文档与代码库场景下系统检验。

## 相关工作与启发
- **vs InfLLM**：两者都是免训练长上下文扩展，但 InfLLM 针对 Transformer 在 CPU 缓存大量历史 KV 块（1M 长度下高达 47.78 GiB）并在注意力层复用旧神经表征；NoteBank 面向线性注意力，仅存原始 token ID 与极紧凑的 16 维原生查询地址（总持久存储 74.5 MiB），通过前向重放重新编码，存储省数百倍且避免旧表征位置失配。
- **vs Memory Caching (Titans+SSC) / MARCH**：这两类工作在预训练阶段扩展循环状态缓存并在读取时融合历史状态，需要 16K 长序列重训；NoteBank 完全免预训练即可直接挂接到 2K 预训练的现有检查点上，且存储原始文本而非易失真的压缩状态，便于后续结合问题重新解读。
- **vs Just Read Twice (JRT)**：JRT 通过把整段上下文和问题重复输入两遍来缓解因果单遍召回不足，但计算量翻倍且在超长上下文下仍受限于固定状态容量（1M RULER 几乎归零）；NoteBank 只重放检索命中的少量原文（$R\times B$ token），以常数级重放代价实现了百万 token 有效召回。
- **vs 传统 RAG (BM25 / BGE)**：外部检索器需要维护独立词法索引或额外嵌入模型（BGE 全库编码耗 2.63s），而 NoteBank 直接复用主干推理过程中顺手产出的原生特征，26 ms 即可完成百万级上下文路由，且保留了随时可替换为混合路由的模块化接口。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 把「原生键独特性归档 + 紧凑查询多通道投票 + 原文前向重放」串成零训练自洽闭环，角度犀利且直击线性注意力痛点。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 1.3B 到 9B、纯循环到混合架构、4K 到 1M 长度及多项诊断消融，尤其主动拆分记忆与 LoRA 贡献非常严谨。
- 写作质量: ⭐⭐⭐⭐⭐ 叙事清晰克制，理论复杂度、FLOPs/存储核算与实测延迟交代透明，图表信息密度高。
- 价值: ⭐⭐⭐⭐⭐ 为现有线性注意力与混合大模型提供了几乎零额外算力的即插即用长上下文增强范式，兼具启发意义与工程实用性。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Integral DeltaNet: Improved Linear Attention with Adaptive Memory Integration](integral_deltanet_improved_linear_attention_with_adaptive_memory_integration.md)
- [\[ICML 2026\] Dynamic Linear Attention](../../ICML2026/llm_efficiency/dynamic_linear_attention.md)
- [\[ICLR 2026\] Log-Linear Attention](../../ICLR2026/llm_efficiency/log-linear_attention.md)
- [\[ACL 2025\] Ref-Long: Benchmarking the Long-Context Referencing Capability of Long-Context Language Models](../../ACL2025/llm_efficiency/ref-long_benchmarking_the_long-context_referencing_capability_of_long-context_la.md)
- [\[ICLR 2027\] LT2: Linear-Time Looped Transformers](lt2_linear-time_looped_transformers.md)

</div>

<!-- RELATED:END -->
