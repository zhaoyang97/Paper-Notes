---
title: >-
  [论文解读] EchoPress: Query-Agnostic KV Cache Pruning via Virtual Context Reconstruction
description: >-
  [ICLR 2027][LLM效率][KV 缓存剪枝] EchoPress 是一种免训练的查询无关 KV 缓存剪枝方法，它通过复用 Prefill 阶段的查询与键状态并校正 RoPE 位置偏移来近似上下文重构打分，再仅对首个上下文块做一次精确重构以完成分请求的分层分头分位数校准，在 50%–90% 驱逐率下匹配甚至超过 KVzip 精度，同时将 4K–128K 长度的压缩额外开销降低 1.7–19.6 倍。
tags:
  - "ICLR 2027"
  - "LLM效率"
  - "KV 缓存剪枝"
  - "查询无关压缩"
  - "虚拟上下文重构"
  - "旋转位置编码"
  - "长上下文推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_efficiency/echopress_query-agnostic_kv_cache_pruning_via_virtual_context_reconstruction/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_efficiency/echopress_query-agnostic_kv_cache_pruning_via_virtual_context_reconstruction/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# EchoPress: Query-Agnostic KV Cache Pruning via Virtual Context Reconstruction

**会议**: ICLR 2027  
**arXiv**: [2610.00412](https://arxiv.org/abs/2610.00412)  
**OpenReview**: [https://openreview.net/forum?id=kmxFD1i4br](https://openreview.net/forum?id=kmxFD1i4br)  
**代码**: [https://github.com/ljwljwljwljw/kvpress](https://github.com/ljwljwljwljw/kvpress)  
**领域**: LLM效率  
**关键词**: KV 缓存剪枝, 查询无关压缩, 虚拟上下文重构, 旋转位置编码, 长上下文推理  
**网页版**: [https://papernotes.org/ICLR2027/llm_efficiency/echopress_query-agnostic_kv_cache_pruning_via_virtual_context_reconstruction/](https://papernotes.org/ICLR2027/llm_efficiency/echopress_query-agnostic_kv_cache_pruning_via_virtual_context_reconstruction/)  

## 一句话总结
EchoPress 是一种免训练的查询无关 KV 缓存剪枝方法，它通过复用 Prefill 阶段的查询与键状态并校正 RoPE 位置偏移来近似上下文重构打分，再仅对首个上下文块做一次精确重构以完成分请求的分层分头分位数校准，在 50%–90% 驱逐率下匹配甚至超过 KVzip 精度，同时将 4K–128K 长度的压缩额外开销降低 1.7–19.6 倍。

## 研究背景与动机
在长上下文大语言模型推理中，KV 缓存（KV cache）显存占用随序列长度线性增长，成为吞吐与成本的核心瓶颈。查询感知（query-aware）剪枝方法（如 SnapKV、PyramidKV）依赖具体问题或近期窗口的注意力来筛选保留项，但在多轮对话、共享前缀或一文多问场景下，针对某一问题压缩后的缓存往往无法可靠服务后续新问题。相比之下，查询无关（query-agnostic）压缩仅依据上下文自身决定去留，压缩后的缓存可跨查询复用。然而，现有查询无关方法在精度与开销之间存在明显权衡：直接基于 Prefill 键范数、几何特征或期望注意力的无额外前向方法虽然轻量，但压缩质量有限；以 KVzip 为代表的重构式方法则通过提示模型逐块复述上下文、取各 KV 对在复述过程中的最大注意力作为重要性分数，再做跨层跨头的全局阈值剪枝，取得了领先的压缩精度，却需要对整段上下文额外执行大量前向传播——在 4K–128K 实验中，KVzip 的压缩额外耗时达到标准 Prefill 本身的 2.1–2.2 倍。

为缓解重构开销，近期工作（如 KVzap、Fast KVzip）用学习到的打分器或门控模块替代逐块复述，但这引入了针对每个模型单独训练的成本，丧失了即插即用的免训练优势。由此产生一个直接问题：能否不训练任何外部预测器，仅利用标准 Prefill 已经算出的查询和键来近似 KVzip 的重构重要性分数？作者拆解了 KVzip 重构与标准因果 Prefill 的三项本质差异：（1）键可见性不同，复述查询可以看到目标块内的全部缓存键（含原序列中位于其后的词元），而复述副本内部仍保持因果掩码；（2）旋转位置编码（RoPE）坐标不同，复述查询位于完整上下文之后，相对 Prefill 发生了固定的位置平移；（3）隐状态条件不同，重构查询基于完整上下文前缀生成，而非仅基于因果前缀。诊断实验揭示，校正键可见性只带来小幅提升，而校正 RoPE 位置偏移贡献了最主要的头内排序恢复，二者与因果虚拟副本结合后即可让头内 Spearman 相关系数从 0.21–0.24 跃升至 0.72–0.77；但虚拟分数在不同层和不同 KV 头之间仍存在尺度失真，直接用于全局剪枝会错配各头预算。

**核心 idea：直接在 Prefill 状态上通过 RoPE 位置平移和因果虚拟副本计算零额外前向的「虚拟上下文重构」分数，并仅对上下文首块（因果前缀缺失最严重的区域）执行一次精确重构，以首块的虚拟—精确配对分数为每个请求、每层、每个 KV 头即时构建经验分位数映射，将后续所有块的虚拟分数对齐到精确尺度后再执行全局剪枝。**

## 方法详解

### 整体框架
EchoPress 面向包含 $L$ 层、$H$ 个查询头、$H_{kv}$ 个 KV 头（分组查询注意力下每组共享 $G = H / H_{kv}$ 个查询头）的解码器模型，将长度为 $n$ 的 Prefill 上下文切分为若干长度为 $m_t \le C$ 的块。整体流程分为三个核心阶段：首先在标准 Prefill 过程中逐层执行「虚拟重构打分」，利用已算出的查询和键加上位置偏移算出每个块的原始虚拟重要性分数，并立即释放查询张量；随后仅对第一个上下文块执行一次 KVzip 式的「首块精确重构」，得到该块的精确重要性分数；最后利用首块的虚拟与精确配对分数执行「分请求分层分头分位数校准」，把其余所有块的虚拟分数映射到精确尺度上，再与首块精确分数合并执行跨层跨头的全局阈值剪枝与物理缓存压缩。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["长上下文标准 Prefill<br/>缓存 Key/Value 并按块切分"] --> B["虚拟重构打分<br/>RoPE 偏移 + 因果虚拟副本<br/>融合 Triton 核计算原始分"]
    B --> C["首块精确重构<br/>仅对首块做一次前向复述<br/>获得精确基准分"]
    B -->|后续块虚拟分| D["分请求分层分头分位数校准<br/>首块配对分构建分位数映射<br/>将后续块对齐到精确尺度"]
    C --> D
    D --> E["全局阈值剪枝与物理压缩<br/>按驱逐率 r 跨层跨头移除低分 KV"]
```

### 关键设计

**1. 虚拟重构打分：用 Prefill 状态加 RoPE 偏移与因果虚拟副本替代额外前向**

KVzip 对每个块都要拼接复述提示词并基于完整 $n$ 词元缓存重新跑一遍前向，导致压缩阶段注意力计算量高达 $O(LHdn^2)$。EchoPress 保留标准因果 Prefill 已经得到的查询 $\bm{q}_j^g$ 和键 $\bm{k}_j$，直接复现 KVzip 复述时的位置关系：对于起始位置为 $a_t$、复述提示长度为 $P_t$ 的第 $t$ 块，复述词元相对原位置平移了 $\Delta_t = n + P_t - a_t$，因此只需对原查询和原键施加旋转矩阵 $\bm{R}_{\Delta_t}$ 即可得到虚拟重构向量 $\hat{\bm{q}}_j^g = \bm{R}_{\Delta_t}\bm{q}_j^g$ 与 $\hat{\bm{k}}_j = \bm{R}_{\Delta_t}\bm{k}_j$。关键的代数性质在于共享旋转保持内积不变，即 $\hat{\bm{q}}_j^g \cdot \hat{\bm{k}}_i = \bm{q}_j^g \cdot \bm{k}_i$，这使得缓存块与因果虚拟副本可以完全复用同一份键张量，既不需要真正生成复述缓存，也不需要让模型处理复述提示词（$P_t$ 仅用于决定偏移量 $\Delta_t$）。

在打分时，每个偏移后的查询同时关注两路键——原始缓存块中的全部键（含初始 sink 键集合 $\mathcal{S}_t = [0, \min(4, a_t))$）以及虚拟副本中满足因果约束（$v \le j$）的键——通过联合 softmax 归一化，并取该位置在块内所有查询位置和共享 KV 头的 $G$ 个查询头上的最大注意力概率作为虚拟分数：

$$\hat{s}_i^{\ell h} = \max_{1 \le g \le G,\; j \in \mathcal{C}_t} \frac{\exp(\hat{\bm{q}}_j^g \cdot \bm{k}_i / \sqrt{d})}{\sum_{v \in \mathcal{S}_t \cup \mathcal{C}_t} \exp(\hat{\bm{q}}_j^g \cdot \bm{k}_v / \sqrt{d}) + \sum_{v \in \mathcal{C}_t,\, v \le j} \exp(\bm{q}_j^g \cdot \bm{k}_v / \sqrt{d})}$$

为了避免显式物化块内注意力矩阵，作者用融合 Triton 核实现了这一双分支联合 softmax 与最大归约，并在 Prefill 逐层打分后立即释放查询张量，仅保留标量分数。由此，压缩阶段的额外注意力复杂度从 KVzip 的 $O(LHdn^2)$ 降至关于上下文长度 $n$ 线性的 $O(LHdnC)$（快 $n/C$ 倍），线性投影与前馈层开销也从 $O(LnD^2)$ 降至仅首块的 $O(LCD^2)$。

**2. 首块精确重构：定点消除前缀缺失误差并提供校准锚点**

尽管虚拟打分已经恢复了较高的头内排序一致性，但 Prefill 隐状态只看过因果前缀，而真实重构查询看过完整上下文。作者在 8 篇 LongBench 上下文上的诊断表明，Prefill 查询与重构查询的余弦距离（$1-\cos$）在第一个上下文块最大，而在后续块明显缩小（Qwen3-8B 从 $0.154$ 降至 $0.141$，Llama-3.1-8B-Instruct 从 $0.114$ 降至 $0.099$）；固定第二块词元仅改变前文长度的对照实验也证实了前缀越少失配越大。

因此，EchoPress 固定在 2,048 词元的重构输入预算下，仅对第一个块（最多含 $2048 - P_1$ 个上下文词元，以便与复述提示词共同装入预算）执行一次完整的 KVzip 精确重构，而后续每个块因无需处理提示词可包含最多 2,048 个上下文词元并全部走虚拟打分。如果整段上下文原本就能装入首块，EchoPress 自动退化为与 KVzip 完全等价的精确重构；否则，这一次首块前向既用精确分数替换掉了虚拟误差最大的区域，又为下一步提供了无须外部数据的请求内校准样本。

**3. 分请求分层分头分位数校准：消除跨头尺度失真以支持全局剪枝**

全局剪枝用单一阈值同时截断所有层和 KV 头的缓存，但虚拟分数相对精确分数的尺度比例在不同层和不同 KV 头间波动剧烈（例如 $q=0.9$ 分位处的精确/虚拟比值跨头差异显著）。如果直接拿未校准的虚拟分数参与全局比较，会导致某些层或 KV 头被过度保留、另一些关键头被过度驱逐。

EchoPress 利用首块同时拥有的虚拟分数与精确分数，为当前请求的每一层 $\ell$、每一个 KV 头 $h$ 各自将首块分数升序排列为 $\hat{s}_{(1)}^{\ell h} \le \cdots \le \hat{s}_{(m_1)}^{\ell h}$ 与 $s_{(1)}^{\ell h} \le \cdots \le s_{(m_1)}^{\ell h}$，构造分段线性的经验分位数映射：

$$M_{\ell h}\big(\hat{s}_{(k)}^{\ell h}\big) = s_{(k)}^{\ell h}, \qquad k = 1, \ldots, m_1$$

相邻节点间采用线性插值，超出端点节点的值做截断裁剪。校准方向至关重要：首块本身保留可靠的精确分数不变，所有后续块的虚拟分数则通过 $M_{\ell h}(\hat{s}_i^{\ell h})$ 映射到精确尺度（virtual $\to$ exact），而不是反过来把首块精确分数映射到失真的虚拟尺度。整个校准按请求从零构建，不依赖外部校准集、任务标签或离线保存的模型参数，构建与应用复杂度分别为 $O(LH_{kv}C\log C)$ 和 $O(LH_{kv}n\log C)$，实测相比预存离线映射仅增加不超过 1.24 毫秒（占 128K 压缩额外开销不到 1%）。

### 一个完整示例
以 Qwen3-8B 在单张 80 GB A100 上处理 128K 词元长文档、目标驱逐率 $r=0.5$ 为例（块大小约 2,000 词元，共约 64 块）：标准全上下文 Prefill 耗时约 34.23 秒。若使用 KVzip，系统在 Prefill 后必须对全部 64 个块逐一运行带完整 128K 前缀的复述前向，产生 77.02 秒的额外压缩开销，总 Prefill 耗时达到 112.16 秒。改用 EchoPress 后，系统在 Prefill 逐层推进时通过融合 Triton 核顺带完成全部 64 块的虚拟重构打分并即时释放查询张量；Prefill 结束后，仅对第 1 块执行 1 次精确复述前向；随后对每一层、每一个 KV 头用第 1 块的配对分数在约 1 毫秒内构建经验分位数映射，将第 2–64 块的虚拟分数全部对齐到精确尺度，最后按全局中位数阈值移除 50% 的低分 KV 对并做物理压缩。整套压缩额外开销降至 3.94 秒（提速 19.6 倍），总 Prefill 时间降至 38.16 秒（提速 2.94 倍）。

## 实验关键数据

### 主实验
实验在 Qwen3-8B 和 Llama-3.1-8B-Instruct 上开展：精度评测基于 KVPress（bf16、SDPA、batch size 1），覆盖 LongBench（12 项英文任务，截断至 32K）、RULER-4K（13 项任务，每项 500 样本）以及 RULER-32K/64K（13 项任务，每项 20 样本）；延迟评测基于 KVzip 官方 CUDA 代码库（bf16、FlashAttention-2、单卡 80 GB A100、50% 驱逐率）。

**表 1：LongBench 与 RULER-4K 任务均值对比（驱逐率 $r \in \{0.5, 0.75, 0.9\}$，越高越好）**

| 模型 | 基准 | 未压缩 ($r=0$) | 方法 | $r=0.5$ | $r=0.75$ | $r=0.9$ |
|------|------|----------------|------|---------|----------|---------|
| Qwen3-8B | LongBench (12) | 47.5 | KVzip | **48.5** | **49.8** | 39.6 |
| Qwen3-8B | LongBench (12) | 47.5 | EchoPress | 48.2 | 49.6 | **41.1** |
| Qwen3-8B | RULER-4K (13) | 95.4 | KVzip | 95.2 | **95.1** | 87.3 |
| Qwen3-8B | RULER-4K (13) | 95.4 | EchoPress | 95.2 | 94.9 | **87.6** |
| Llama-3.1-8B | LongBench (12) | 46.5 | KVzip | 44.0 | 45.3 | 40.4 |
| Llama-3.1-8B | LongBench (12) | 46.5 | EchoPress | **44.3** | **46.1** | **42.1** |
| Llama-3.1-8B | RULER-4K (13) | 95.7 | KVzip | **95.5** | 95.3 | 90.4 |
| Llama-3.1-8B | RULER-4K (13) | 95.7 | EchoPress | 95.4 | 95.3 | **90.7** |

在更长上下文的 RULER-32K/64K 上（20 样本/任务），EchoPress 与 KVzip 的均值差落在 $-2.15$ 到 $+2.72$ 分之间：64K 下无论 $r=0.75$ 还是 $r=0.9$ 均略高于 KVzip（Qwen3-8B 分别 $+0.33$、$+0.76$，Llama-3.1-8B 分别 $+2.72$、$+0.15$）；32K 下 Qwen3-8B 在 $r=0.9$ 时低于 KVzip $2.15$ 分（71.83 vs 73.99），而 Llama-3.1-8B 高出 $2.53$ 分（76.65 vs 74.12）。在 KVPress 排行榜 $r=0.875$ 设置下，EchoPress 在 RULER-4K 上取得 92.1（Qwen3-8B）和 92.9（Llama-3.1-8B），与排行榜公开 KVzip 结果（92.2 / 92.8）持平。

**表 2：压缩额外开销与总 Prefill 时间对比（单卡 A100 80 GB，$r=0.5$，单位：秒）**

| 模型 | 长度 | KVzip 额外开销 | EchoPress 额外开销 | 额外开销加速比 | KVzip 总时间 | EchoPress 总时间 |
|------|------|----------------|--------------------|----------------|--------------|------------------|
| Qwen3-8B | 4K | 0.77 | 0.46 | 1.7× | 1.13 | 0.81 |
| Qwen3-8B | 16K | 3.68 | 0.79 | 4.7× | 5.34 | 2.39 |
| Qwen3-8B | 32K | 9.03 | 1.23 | 7.3× | 13.14 | 5.15 |
| Qwen3-8B | 64K | 24.53 | 2.14 | 11.5× | 35.76 | 12.92 |
| Qwen3-8B | 128K | 77.02 | 3.94 | **19.6×** | 112.16 | **38.16** (2.94×) |
| Llama-3.1-8B | 4K | 0.68 | 0.41 | 1.7× | 1.01 | 0.74 |
| Llama-3.1-8B | 32K | 7.93 | 1.09 | 7.2× | 11.60 | 4.64 |
| Llama-3.1-8B | 64K | 21.65 | 1.87 | 11.6× | 31.61 | 11.57 |
| Llama-3.1-8B | 128K | 67.31 | 3.52 | **19.1×** | 98.26 | **34.02** (2.89×) |

在 128K、$r=0.5$ 下与需模型专属训练的方法对比（Qwen3-8B），免训练的 EchoPress 总 Prefill 时间为 38.16 秒，已非常接近已训练的 KVzap-MLP（36.56 秒，SDPA 额外开销 0.34 秒）和 Fast KVzip（37.30 秒，额外开销 1.08 秒）。

### 消融实验

**表 3：虚拟打分器逐步消融（8 篇 LongBench 上下文上，跨层/KV 头中位 Spearman 相关系数均值）**

| 打分器配置 | Qwen3-8B | Llama-3.1-8B | 说明 |
|------------|----------|--------------|------|
| 因果 Prefill 注意力 | 0.208 | 0.237 | 原始 Prefill 基线 |
| + 块内全键可见性 | 0.305 | 0.288 | 暴露块内后续键，提升温和 |
| + RoPE 位置偏移 | 0.678 | 0.740 | **贡献最大**，大幅恢复头内排序 |
| + 因果虚拟副本分支（完整虚拟打分） | **0.720** | **0.768** | 补全归一化分母，进一步提升一致性 |

**表 4：首块校准策略消融（Qwen3-8B，固定 25% RULER-4K 子集，$r=0.9$）**

| 打分与校准配置 | RULER Avg. (13) | NIAH (8) | 说明 |
|----------------|-----------------|----------|------|
| 首块精确 + 后续无校准 | 71.0 | 72.4 | 跨头尺度失真严重损害全局剪枝 |
| 分请求分层分头 exact → virtual | 50.8 | 43.8 | 反向映射污染首块精确分，性能崩塌 |
| 分请求全局 virtual → exact | 77.3 | 83.5 | 单一全局映射无法消除层/头间尺度差异 |
| EchoPress（分层分头 virtual → exact） | **87.6** | **95.7** | 完全恢复 KVzip 精度且 NIAH 更优 |
| KVzip（全块精确重构） | 87.5 | 92.5 | 全精确参考基线 |

### 关键发现
- **RoPE 位置偏移是重构打分可近似的决定性因素**：仅暴露块内全部键只让 Spearman 相关性提升 0.05–0.10，而引入精确的 RoPE 位置平移 $\Delta_t$ 直接将其拉升至 0.678（Qwen3-8B）和 0.740（Llama-3.1-8B），说明 KVzip 的重要性排序高度依赖复述查询与原始缓存键之间的相对位置旋转。
- **分头分位数校准不可或缺且方向不可逆**：不做校准时 RULER 25% 子集均分仅 71.0；即便使用全局单映射也只有 77.3；反向映射（exact → virtual）甚至跌至 50.8。只有按层按 KV 头把虚拟分数对齐到精确尺度，才能恢复至 87.6 并超越 KVzip 的 87.5。
- **极端驱逐率下总体领先但存在任务级分化**：在 $r=0.9$ 时，EchoPress 在 LongBench 段落检索（PsgRetr）上大幅反超 KVzip（Qwen3-8B：76.5 vs 54.2；Llama-3.1-8B：81.5 vs 61.5），拉高了整体均分；但在代码补全（LCC，$r \ge 0.75$）及 Qwen3-8B 的 RULER 常见词提取（CWE，$r=0.9$：59.4 vs 78.2）上存在明显回落。

## 亮点与洞察
- **对 KVzip 机制的清晰解耦分析**：论文没有把 KVzip 当作黑箱去拟合，而是把重构与 Prefill 的差异拆解为键可见性、RoPE 位移和上下文条件三项并逐一量化，准确找到了「RoPE 偏移决定头内排序、首块校准修复跨头尺度」这一杠杆点。
- **共享旋转消去带来的零拷贝虚拟副本**：利用 $\bm{R}_{\Delta_t}$ 正交保持内积的性质，让因果虚拟副本直接复用未旋转的 $\bm{q}_j^g \cdot \bm{k}_i$，在不物化任何复述缓存的前提下同时算完两路注意力分母，工程上既省显存又易于用 Triton 融合。
- **「用请求自身首块做在线自校准」的可迁移范式**：单次首块精确前向同时解决「最差区域替代」与「每层每头分位数对齐」两个问题，且无须离线数据集或模型专属训练。这种轻量代理打分 + 局部精确锚点在线分位数校准的思路，可直接迁移到其他存在跨层/跨头尺度漂移的免训练稀疏注意力、token 剪枝或量化重要性估计任务中。

## 局限与展望
- **仅覆盖 Prefill 压缩，不支持解码期持续驱逐**：作者明确指出，EchoPress 只压缩 Prefill 阶段的上下文，在长输出生成（如长思维链推理）过程中缓存仍会随生成词元线性增长；若扩展到解码阶段，需要缓存查询状态并权衡分块打分频率与显存开销。
- **特定细粒度任务存在精度回落**：在 $r \ge 0.75$ 时两个模型的 LongBench 代码补全（LCC）以及 $r=0.9$ 时 Qwen3-8B 的 RULER 常见词提取（CWE）均弱于 KVzip，说明高压缩率下缺乏完整上下文条件的因果 Prefill 查询在局部语法/频次统计类任务上仍有信息损失。
- **验证范围与校准块选择仍有拓展空间**：实验仅覆盖两款 8B 指令模型、batch size 1 及常规 RoPE/YaRN 架构，未验证超大参数模型、MLA/非 RoPE 位置编码或更高并发场景；此外，附录 C 指出首块选择基于查询失配诊断，但尚未系统探索首块长度自适应或非首块锚点策略对代码/统计类任务的改善效果。

## 相关工作与启发
- **vs KVzip**：KVzip 通过对所有块执行带完整前缀的复述前向来打分，精度高但压缩开销达 $O(LHdn^2)$（128K 下额外耗时 67–77 秒）；EchoPress 用 Prefill 虚拟重构替代除首块外的全部复述前向，将压缩注意力复杂度降至 $O(LHdnC)$，128K 下提速 19.1–19.6 倍且整体精度持平或更优，代价是在代码补全等个别任务上高驱逐率略有回落。
- **vs KVzap / Fast KVzip**：这两类方法用模型专属训练的 MLP 打分器或门控替换 KVzip 重构，128K 额外开销更低（0.34–1.08 秒），但每个新模型或微调版本都需要重新训练并保存额外权重；EchoPress 完全免训练且零外部数据，在 128K 总 Prefill 耗时上已与之非常接近（38.16 秒 vs 36.56/37.30 秒），部署通用性显著更强。
- **vs SnapKV / PyramidKV（查询感知剪枝）**：查询感知方法依赖问题或局部观察窗口注意力，在多问题共享上下文或长对话复用场景下容易误删后续问题所需信息；EchoPress 属于查询无关压缩，一次压缩后可被多个下游问题安全复用。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 从第一性原理拆解重构与 Prefill 的三项差异，提出免训练的 RoPE 偏移虚拟重构与首块自校准机制，思路简洁且洞察深刻。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 LongBench、RULER-4K/32K/64K 精度与 4K–128K 真实 A100 延迟测试，消融扎实，若能补充更大规模模型与解码期扩展分析会更完整。
- 写作质量: ⭐⭐⭐⭐⭐ 动机到公式推导再到诊断实验环环相扣，诚实披露代码补全和 CWE 的任务级退化，可读性极佳。
- 价值: ⭐⭐⭐⭐⭐ 免训练、无离线校准、直接接入 KVPress/KVzip 生态即可将 128K 压缩开销降低近 20 倍，工程落地价值很高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] RACE: RoPE-Aligned Attention Compression Based On Query-Key Activation Energies](race_rope-aligned_attention_compression_based_on_query-key_activation_energies.md)
- [\[ICLR 2027\] KVpop - Key-Value Cache Compression with Predictive Online Pruning](kvpop_-_key-value_cache_compression_with_predictive_online_pruning.md)
- [\[ICML 2026\] OBCache: Optimal Brain KV Cache Pruning for Efficient Long-Context LLM Inference](../../ICML2026/llm_efficiency/obcache_optimal_brain_kv_cache_pruning_for_efficient_long-context_llm_inference.md)
- [\[ICLR 2027\] SAC: Disaggregated KV Cache System for Sparse Attention LLMs with CXL](sac_disaggregated_kv_cache_system_for_sparse_attention_llms_with_cxl.md)
- [\[ICLR 2027\] Scaling Parameter and Context in Attention: Native Sparse Attention from Mixture-of-Head](scaling_parameter_and_context_in_attention_native_sparse_attention_from_mixture-.md)

</div>

<!-- RELATED:END -->
