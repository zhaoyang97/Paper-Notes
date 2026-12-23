---
title: >-
  [论文解读] CISA: Retrofitting Dense Attention Models with Chunk-Indexed Sparse Attention
description: >-
  [ICLR 2027][LLM效率][稀疏注意力] CISA 无需任何梯度更新即可将已预训练的稠密注意力大模型改造为分块索引稀疏注意力模型，结合 KV 组局部代表向量、预填充跨位置查询共享 QShare 与 vLLM 分页原位执行，在百万 token 上下文下将 Nemotron 3 Ultra 的端到端服务吞吐量提升 2.29×–2.61×，同时把多项长上下文与推理基准的精度差距控制在 1.5 个百分点以内。
tags:
  - "ICLR 2027"
  - "LLM效率"
  - "稀疏注意力"
  - "长上下文推理"
  - "分块索引"
  - "查询共享"
  - "KV 缓存分页"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_efficiency/cisa_retrofitting_dense_attention_models_with_chunk-indexed_sparse_attention/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_efficiency/cisa_retrofitting_dense_attention_models_with_chunk-indexed_sparse_attention/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# CISA: Retrofitting Dense Attention Models with Chunk-Indexed Sparse Attention

**会议**: ICLR 2027  
**arXiv**: [2611.03200](https://arxiv.org/abs/2611.03200)  
**OpenReview**: [https://openreview.net/forum?id=UpR5uTu7JV](https://openreview.net/forum?id=UpR5uTu7JV)  
**领域**: LLM 效率  
**关键词**: 稀疏注意力, 长上下文推理, 分块索引, 查询共享, KV 缓存分页  
**网页版**: [https://papernotes.org/ICLR2027/llm_efficiency/cisa_retrofitting_dense_attention_models_with_chunk-indexed_sparse_attention/](https://papernotes.org/ICLR2027/llm_efficiency/cisa_retrofitting_dense_attention_models_with_chunk-indexed_sparse_attention/)  

## 一句话总结
CISA 无需任何梯度更新即可将已预训练的稠密注意力大模型改造为分块索引稀疏注意力模型，结合 KV 组局部代表向量、预填充跨位置查询共享 QShare 与 vLLM 分页原位执行，在百万 token 上下文下将 Nemotron 3 Ultra 的端到端服务吞吐量提升 2.29×–2.61×，同时把多项长上下文与推理基准的精度差距控制在 1.5 个百分点以内。

## 研究背景与动机
长上下文大语言模型已经能够直接吞吐整套代码仓库与百万级 token 文档，但部署成本随上下文长度急剧攀升。尽管 FlashAttention 等 IO 感知内核降低了精确注意力的片上搬运开销，却无法消除被访问历史长度本身的线性增长——预填充阶段每个查询都要扫描越来越长的前缀，自回归解码每生成一个 token 都要反复读取全部 KV 缓存，使 KV 带宽成为长上下文服务的首要瓶颈。稀疏注意力试图通过只读取与当前查询相关的历史子集来打破这一瓶颈，但现有的 token 级稀疏方案（如 DeepSeek Sparse Attention, DSA）仍需对整段历史做细粒度打分与索引，带来不规则的 KV 访存和额外的 gather 拷贝，实际端到端加速远低于名义上的点积缩减。

更现实的矛盾在于部署成本与模型存量的错位。原生稀疏注意力架构（如 NSA、DSA、MSA）往往依赖从头预训练或大规模继续训练，无法直接惠及大量已经训好的稠密注意力模型；即便引入独立投影的索引键流（如 MiniMax Sparse Attention, MSA 跨 KV 组共享索引键），在张量并行（TP）部署下也必须额外复制或跨卡通信。换言之，要在不重训的前提下把稀疏性转化为真实的 GPU 吞吐收益，必须把「索引近似精度」和「分页 KV 缓存、张量并行切分、FlashAttention 矩阵块利用率」当成同一个系统问题来联合设计。

基于这一视角，本文从预训练稠密模型自身已有的查询投影与主 Key 出发，把索引粒度对齐到推理引擎的物理内存页，并在预填充阶段把选页结果跨相邻查询复用。**核心 idea：在不做任何梯度训练的前提下，通过校准集 KL 散度匹配从现有查询头初始化每个 KV 组的分块索引器，用每 16-token 块的主 Key 均值作为 TP 局部代表向量，配合预填充查询共享机制 QShare 将选中的物理页 ID 直接送入 vLLM 分页注意力内核原位执行。**

## 方法详解

### 整体框架
CISA 面向已预训练的分组查询注意力（GQA）稠密模型，分为**离线免训练改造**与**在线分页稀疏推理**两部分。离线阶段利用少量校准激活为每个注意力层的每个 KV 组选出一个索引查询投影权重，不修改任何基座模型参数；在线推理时，系统按 16-token 的固定块大小维护与 KV 分片同位存储的块代表向量缓存，对历史块打分并选出固定预算 $k_{\text{chunks}}$ 个远端历史块（预填充阶段经由 QShare 在 $G$ 个相邻查询间共享选块），最后将选中的物理页 ID 连同固定近邻窗口和当前块尾部直接交给 vLLM 分页注意力内核，在原始 Q/K/V 上完成精确注意力计算。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["预训练稠密 GQA 模型<br/>+ 校准集激活"] --> B["离线校准初始化索引器<br/>KL 匹配选定每 KV 组投影"]
    C["输入序列与历史 KV 缓存"] --> D["KV 组级分块代表向量缓存<br/>每 16-token 块主 Key 取均值"]
    B --> E["QShare 跨位置查询共享<br/>预填充聚合 G 个索引查询"]
    D --> E
    E -->|Top-k 历史块 + 近邻窗口 + 当前块尾| F["vLLM 分页原位稀疏执行<br/>物理页 ID 直通 FlashAttention"]
    F --> G["稀疏注意力输出"]
```

### 关键设计

**1. 离线校准初始化索引器：零梯度更新复刻稠密注意力分布**

现有稀疏方案通常需要大量继续训练来学习独立的索引投影，这让存量稠密模型难以低成本改造。CISA 针对每个注意力层的每个 KV 组，直接从该组已有的 $H$ 个查询头投影以及这 $H$ 个投影的行均值构成 $H+1$ 个候选投影，无需任何反向传播。由于 softmax 具有非线性，平均查询投影产生的分布并不天然等于各头注意力分布的均值，因此在校准集上，CISA 先把该 KV 组内 $H$ 个查询头的稠密注意力分布取均值作为目标分布 $p^{\star}_{x,t,a}$，再按类似 DSA 的 KL 散度最小化准则挑选最贴近目标的候选投影复制到索引器中：

$$c^{\star}_{a} = \arg\min_{c \in \mathcal{C}_{a}} \mathbb{E}_{(x,t) \sim \mathcal{D}_{\mathrm{cal}}} \left[ D_{\mathrm{KL}}\!\left(p^{\star}_{x,t,a} \,\middle\|\, p^{(c)}_{x,t,a}\right) \right]$$

这一设计完全冻结基座权重，且实测中在 Nemotron 3 Ultra 的 24 个「层–KV 组」对里有 23 个选中了行均值投影，说明简单校准即可稳定捕捉 GQA 组内的共享注意力模式。

**2. KV 组级分块代表向量缓存：对齐张量并行并消除独立 token 索引流**

逐 token 建索引不仅扫描长度与上下文线性同阶，像 MSA 那样跨组共享独立投影的索引键流还会在张量并行下引发冗余复制或通信。CISA 将序列切分为连续 $C=16$ 个 token 的固定块，直接对每个 KV 组自身主 Key 在块内取均值作为该块的代表向量，且代表向量维度与注意力头维度相同（$d_I = d$），随主 KV 缓存一起按 KV 组做张量并行切分，无需跨卡同步。每组只需一个索引查询对历史代表向量打点积并选出 Top-$k_{\text{chunks}}$ 个块，该 KV 组内的全部 $H$ 个查询头共享同一份选块计划，随后各自用原始 $Q$、$K$、$V$ 计算自己的注意力权重。

对于当前位置 $t$，除选中的远端历史块外，注意力始终强制保留当前块内因果前缀与紧邻的前 $W$ 个历史块（默认 $W=128$ 页即 2,048 tokens），当可用历史块总数不超过 $k_{\text{chunks}}$ 时自动退化为稠密注意力。按 $C=16, d_I=d$ 计算，缓存全部块代表向量仅占主 K+V 缓存容量的 $1/(2C) = 1/32$，在极小显存开销下把索引扫描量压低了 16 倍。

**3. QShare 跨位置查询共享：摊薄索引扫描并填满 GPU 计算瓦片**

在预填充阶段，即使每 KV 组共享选块，如果每个查询位置仍各自做一次代表向量扫描与 Top-$k$ 选择，索引开销依然可观；更关键的是，当模型的每 KV 头查询头数 $H$ 较少时（如 Inkling-Small 仅 $H=4$），单个位置加载进片上的选中 KV 块只能服务极少查询行，严重填不满 FlashAttention 的 $M=128$ 矩阵块（tile）。QShare 将预填充前缀按连续 $G$ 个查询位置划为不相交小组，把组内各位置的索引查询取均值得到共享索引查询 $\bar{q}^I_{m,a}$，仅对所有组内位置都合法的历史块交集执行一次打分与 Top-$k$ 选块，并让整组 $G$ 个位置复用这份选块计划（各位置仍保留各自精确的因果掩码）。

作者推导的端到端带宽流量比模型直观揭示了 $G$ 的作用：在接近预填充末尾（历史长度 $N$）时，CISA 相对稠密注意力的内存读取量比例近似为

$$\rho_{\mathrm{end}}(N, k_{\mathrm{chunks}}) \approx \frac{k_{\mathrm{chunks}} C}{N} + \frac{d_I}{2 C G d}$$

第一项是选中 KV 块的读取量，第二项是分块代表向量扫描经 QShare-$G$ 摊薄后的读取量。对 Ultra（$H=32$），$G=4$ 恰好提供 $4 \times 32 = 128$ 条查询行填满 $M=128$ 瓦片；对 Inkling-Small（$H=4$），$G=4$ 仅提供 16 行而严重欠载，需提高到 $G=32$ 才能填满 128 行。标准自回归解码每次每条请求只产生 1 个新 token，天然对应 $G=1$，因此 QShare 目前仅作用于预填充（但设计上兼容多 token 预测 MTP）。

**4. vLLM 分页原位稀疏执行：零 gather 拷贝直通分页 KV 缓存**

许多稀疏注意力方法虽然在算法上减少了参与计算的 token 数，但工程实现上需要先按选中索引把分散的 K/V 拷贝拼接到连续临时缓冲区，反而吃掉了带宽红利。CISA 将块大小 $C=16$ 精确对齐 vLLM 的 PagedAttention 物理页大小，使每个历史块一一对应一张 KV 缓存页。在线推理时，CISA 仅向现有分页注意力内核传入筛选后的物理页 ID 列表（稀疏 block table），内核直接在原 KV 缓存页上读取原始 K/V 完成计算，彻底省去 gather 缓冲区。同时，当历史块不足 $k_{\text{chunks}}$ 时运行时自动跳过打分与选块，遇到跨阈值的预填充块则拆分为「稠密前缀 + 稀疏后缀」两段无缝衔接。

### 一个完整示例
以 Nemotron 3 Ultra（TP2 部署，单卡 $H_{\text{KV}}=1$、32 个查询头、头维度 $d=128$）处理 $N=1\text{M}$ token 提示词末尾预填充为例，设定 $C=16$、$k_{\text{chunks}}=4{,}096$、近邻窗口 $W=128$ 页、QShare $G=4$：
1. **代表向量维护**：1M 历史被切分为约 65,536 个 16-token 物理页，每页保存 1 个 128 维均值 Key，代表向量缓存总量仅为完整 K+V 缓存的 $1/32$。
2. **跨位置共享选块**：相邻 4 个预填充查询的索引查询取均值后，一次性扫描约 65,408 个合法历史页代表向量并选出 Top-4,096 页（对应 65,536 个远端 token，即 16× 远端压缩）。
3. **原位分页注意力**：选中的 4,096 个物理页 ID 与近邻 128 页、当前页尾部拼成稀疏页表传给 FlashAttention；4 个查询位置 × 32 个查询头恰好凑齐 128 行查询，满载 $M=128$ 瓦片，最终在单层基准上实现 11.70× 核心注意力加速与 8.61× 总 GPU 忙碌时间加速。

## 实验关键数据

### 主实验
作者在两类混合架构大模型家族上验证了 CISA：NVIDIA Nemotron 3 Nano (30B-A3B) 与 Ultra (550B-A55B)（Mamba–Transformer MoE，仅替换其中的全局注意力层），以及 Inkling-Small（42 层中仅替换 7 个全局注意力层，保留 35 个滑窗注意力层）。所有稀疏实验默认 $C=16, W=128$。

**表 1：NVFP4 长上下文综合基准精度与生成长度变化**（Ultra 采用 $G=4$，Inkling-Small 采用 $G=32$；$\Delta$ 为相对稠密基线的百分点差，Verb. $\Delta$ 为平均生成 token 数相对变化）：

| 模型与基准 | Dense (%) | CISA $k=2048$ | $\Delta$ | Verb. $\Delta$ | CISA $k=4096$ | $\Delta$ | Verb. $\Delta$ |
|------------|-----------|---------------|----------|----------------|---------------|----------|----------------|
| Ultra — MRCR | 47.34 | 46.64 | -0.70 | +2.9% | 46.96 | -0.38 | +3.1% |
| Ultra — LongBench v2 | 61.38 | 61.38 | +0.00 | +8.0% | 62.48 | +1.09 | +4.7% |
| Ultra — GraphWalks | 53.42 | 49.84 | -3.59 | +14.1% | 51.93 | -1.49 | +10.6% |
| Inkling-Small — MRCR | 41.46 | 43.33 | +1.87 | -3.8% | 42.41 | +0.94 | -3.6% |
| Inkling-Small — LongBench v2 | 63.27 | 64.31 | +1.04 | +24.3% | 63.37 | +0.10 | +3.9% |
| Inkling-Small — GraphWalks | 57.33 | 56.81 | -0.52 | +128.3% | 57.05 | -0.28 | +78.2% |

在 BF16 RULER 128K–1M 长度扫描中（$k_{\text{chunks}}$ 依次为 1,024 / 2,048 / 4,096 / 4,096，对应 8×–16× 远端 KV 读取压缩），Nano 与 Ultra 在全部 8 个模型-长度组合下均与稠密基线相差不超过 2.05 个百分点（1M 上下文时 Nano 为 85.87 vs 86.60，Ultra 为 93.70 vs 94.76）。在推理与智能体能力保持测试中（Ultra NVFP4），CISA 在 AA-LCR（+0.88）、SWE-bench Verified（+0.73）、Terminal-Bench 2.0（+1.40）、Terminal-Bench Hard（-0.52）及 GDPval（+13.12 Elo）上均基本无损。

### 消融实验
**表 2：百万上下文服务吞吐量、四基准均分与输出长度联合消融（NVFP4）**。质量为 RULER 1M、MRCR200、GraphWalks-200、AA-LCR 四项等权均分；Base 预算为 $\{4096, 4096, 4096, 1024\}$，Reduced 为其一半；吞吐量 $S_p$ 在 MRCR200（约 1M 提示词 + 固定 4K 输出）上测得（Ultra 用 4×B300 TP2DP2 并发 32，Inkling-Small 用 8×B300 TP8DP1 并发 16）；$S_{\mathrm{adj},p} = S_p / R_p$ 为扣除平均输出长度膨胀后的灵敏度代理指标：

| 模型与配置 | $G$ | 四基准均分 (%) | 实测吞吐加速 $S_p$ | 输出长度 $\Delta L$ | 长度修正加速 $S_{\mathrm{adj},p}$ |
|------------|-----|----------------|--------------------|---------------------|-----------------------------------|
| Ultra — Dense | – | 48.04 | 1.000× | +0.0% | 1.000× |
| Ultra — Base | 4 | 47.68 | 2.285× | +17.9% | 1.939× |
| Ultra — Reduced | 4 | 45.40 | 2.615× | +34.1% | 1.950× |
| Ultra — Base | 8 | 46.77 | 2.594× | +13.9% | 2.277× |
| Inkling-Small — Dense | – | 42.73 | 1.000× | +0.0% | 1.000× |
| Inkling-Small — Base | 4 | 44.65 | 0.898× | +39.7% | 0.643× |
| Inkling-Small — Base | 16 | 44.38 | 1.403× | +38.6% | 1.013× |
| Inkling-Small — Base | 32 | 43.68 | 1.544× | +37.3% | 1.124× |
| Inkling-Small — Reduced | 32 | 44.30 | 1.636× | +76.6% | 0.926× |

### 关键发现
- **增大查询共享 $G$ 往往优于砍半选块预算 $k_{\text{chunks}}$**：在 Ultra 上，保持 Base 预算并将 $G$ 从 4 提到 8（均分 46.77%，$S_p=2.594\times$，$S_{\mathrm{adj}}=2.277\times$），在质量、输出简洁度与长度修正吞吐上全面优于在 $G=4$ 下将预算减半（均分 45.40%，$S_p=2.615\times$，$S_{\mathrm{adj}}=1.950\times$）。
- **硬件瓦片利用率决定 QShare 的底线**：Inkling-Small 每 KV 头只有 4 个查询头，在 $G=4$ 下 Base 吞吐甚至慢于稠密基线（0.898×），直到 $G=16$ 和 $G=32$ 填满计算瓦片后才达到 1.403× 与 1.544×；单层微基准中其终端预填充 GPU 忙碌加速也随 $G \in \{4, 16, 32\}$ 从 1.21× 跃升至 3.30× 和 5.11×。
- **输出长度膨胀可能反噬稀疏加速红利**：在 Inkling-Small 的 GraphWalks 上，CISA 精度几乎无损（-0.52 / -0.28），但平均生成长度暴增 +128.3% / +78.2%（出现更长推理及部分重复生成耗尽预算）；导致 Reduced+$G=32$ 虽然固定输出吞吐达 1.636×，但长度修正代理 $S_{\mathrm{adj}}$ 反跌至 0.926×。
- **解码瓶颈已转移到核心注意力之外**：单层 1M 上下文基准显示，Ultra 解码阶段核心注意力加速高达 12.99×，但计入代表向量打分、Top-$k$ 选块、元数据与投影后，总 GPU 忙碌加速降至 2.98×；在 Inkling-Small 解码中，仅优化代表向量访存合并（coalesced loads）就把打分耗时从 0.536 ms 压到 0.057 ms，总解码加速达 3.05×。
- **离线路由诊断验证了 QShare 的局部性**：在 64 篇 131K 留出文档上，$G=4$ 保留了 92.7% 的逐位置独立选页结果，仅损失 0.35 个百分点的稠密注意力概率质量。

## 亮点与洞察
- **把算法稀疏性与推理系统拓扑严丝合缝地对齐**：块大小对齐 vLLM 物理页（免 gather 拷贝）、代表向量归属 KV 组主 Key（免 TP 通信）、QShare 分组大小按 $G \times H = 128$ 对齐 FlashAttention 瓦片，每一项算法选择都直接服务于 GPU 实际吞吐而非纸面 FLOPs。
- **提出「生成长度修正加速比 $S_{\mathrm{adj}}$」这一务实的部署度量**：论文没有只报固定输出长度的吞吐数字，而是诚实指出稀疏注意力会诱发模型更啰嗦甚至重复生成，在自然结束场景下可能抵消每 token 的加速收益，这对长思维链推理模型的稀疏化评估极具警示价值。
- **极简的免训练索引器初始化**：用 $H+1$ 候选投影做 KL 分布匹配，既避免了稀疏继续训练的高昂成本，又绕过了直接平均查询权重受 softmax 非线性影响的盲区，思路可直接迁移到任意存量 GQA 模型的即插即用稀疏改造。

## 局限与展望
- **减少 KV 读取但不缩减 KV 显存容量**：CISA 必须完整保留全部历史 KV 缓存以便后续查询动态选块，额外还需 $1/32$ 的代表向量缓存，因此不能像 KV 驱逐（eviction）方法那样突破显存容量上限。
- **QShare 尚未覆盖常规自回归解码**：常规单 token 解码天然处于 $G=1$，无法跨位置摊薄代表向量扫描，导致解码总加速（~3×）远低于核心注意力加速（~13×）；未来结合多 token 预测（MTP）或推测解码有望在解码侧释放 QShare 收益。
- **依赖校准数据且对极端多跳推理仍敏感**：虽然无需梯度更新，初始化仍需校准集激活；在 Ultra NVFP4 的 $\ge 1\text{M}$ GraphWalks 极端子集上，即使 $k=4096$ 仍低于稠密基线 4.62 个百分点（2.46% vs 7.08%），且实验仅覆盖了带大量 Mamba/滑窗层的混合模型，对纯 Transformer 全稠密大模型（全局注意力层占比 100%）的端到端加速与精度退化尚未验证。

## 相关工作与启发
- **vs DeepSeek Sparse Attention (DSA)**：DSA 采用 token 级索引并依赖大规模稀疏继续训练，面临全长细粒度扫描与不规则访存开销；CISA 借鉴其 KL 散度匹配目标，但改为免训练初始化 + 16-token 分页级粗粒度索引 + QShare，牺牲少量细粒度灵活性换取零训练成本与即插即用的分页执行效率。
- **vs MiniMax Sparse Attention (MSA)**：MSA 虽然也做分块选择，但维护跨 KV 组共享的独立投影 token 级索引键流，在张量并行下引入复制/通信开销且需训练；CISA 直接由各 KV 组主 Key 求均值生成 TP 局部块代表向量，完全顺应 GQA 分片布局。
- **vs Quest**：Quest 用逐维 Key 极值界对 KV 页打分并为每个查询头单独生成选页计划，适合 MHA 但在 GQA 下破坏了组内查询头的 KV 复用；CISA 改为每 KV 组一套计划并叠加跨位置 QShare，在 Nano 1M RULER 上也优于「Quest 极值界 + CISA 索引」混合对照（85.87 vs 84.95/84.41）。

## 评分
- 新颖性: ⭐⭐⭐⭐ 系统与算法协同设计非常扎实，虽非首创分块稀疏，但免训练 KL 初始化 + TP 局部均值代表 + QShare 瓦片对齐的组合极具工程洞见。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 30B–550B 混合模型、BF16/NVFP4、128K–1M 长度扫描、长上下文与智能体基准、单层微基准与 4×/8×B300 真实服务吞吐，并坦诚剖析输出膨胀副作用。
- 写作质量: ⭐⭐⭐⭐⭐ 叙事克制清晰，理论带宽模型与实测内核耗时互相印证，附录对统计置信区间、实验偏差和失败案例交代得非常透明。
- 价值: ⭐⭐⭐⭐⭐ 对存量稠密大模型的百万上下文低成本部署有直接落地价值，关于「选块预算 vs 查询共享 vs 生成长度」的三维权衡对整个稀疏推理社区都有重要启发。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Scaling Parameter and Context in Attention: Native Sparse Attention from Mixture-of-Head](scaling_parameter_and_context_in_attention_native_sparse_attention_from_mixture-.md)
- [\[ICLR 2027\] LazyFlash: Forward-Dense, Backward-Sparse Attention for Accelerated Long-Context Fine-Tuning](lazyflash_forward-dense_backward-sparse_attention_for_accelerated_long-context_f.md)
- [\[ICLR 2027\] SAC: Disaggregated KV Cache System for Sparse Attention LLMs with CXL](sac_disaggregated_kv_cache_system_for_sparse_attention_llms_with_cxl.md)
- [\[ICLR 2026\] SparseD: Sparse Attention for Diffusion Language Models](../../ICLR2026/llm_efficiency/sparsed_sparse_attention_for_diffusion_language_models.md)
- [\[ACL 2025\] Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention](../../ACL2025/llm_efficiency/native_sparse_attention.md)

</div>

<!-- RELATED:END -->
