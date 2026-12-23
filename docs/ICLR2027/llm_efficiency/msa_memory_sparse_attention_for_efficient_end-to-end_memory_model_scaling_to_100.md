---
title: >-
  [论文解读] MSA: Memory Sparse Attention for Efficient End-to-End Memory Model Scaling to 100M Tokens
description: >-
  [ICLR 2027][LLM效率][记忆稀疏注意力] 本文提出记忆稀疏注意力框架 MSA，通过高层文档级稀疏路由、分块 KV 压缩、文档独立 RoPE 与软硬协同的 Memory Parallel 推理引擎，以线性复杂度将端到端大语言模型记忆扩展至 1 亿 token，在 16K 到 100M 跨度内性能衰减不到 9%，并在仅 2 张 A800 GPU 上完成 100M token 推理。
tags:
  - "ICLR 2027"
  - "LLM效率"
  - "记忆稀疏注意力"
  - "超长上下文"
  - "KV 缓存压缩"
  - "文档级 RoPE"
  - "多跳推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_efficiency/msa_memory_sparse_attention_for_efficient_end-to-end_memory_model_scaling_to_100/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_efficiency/msa_memory_sparse_attention_for_efficient_end-to-end_memory_model_scaling_to_100/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MSA: Memory Sparse Attention for Efficient End-to-End Memory Model Scaling to 100M Tokens

**会议**: ICLR 2027  
**arXiv**: [2603.23516](https://arxiv.org/abs/2603.23516)  
**领域**: LLM效率  
**关键词**: 记忆稀疏注意力, 超长上下文, KV 缓存压缩, 文档级 RoPE, 多跳推理  
**网页版**: [https://papernotes.org/ICLR2027/llm_efficiency/msa_memory_sparse_attention_for_efficient_end-to-end_memory_model_scaling_to_100/](https://papernotes.org/ICLR2027/llm_efficiency/msa_memory_sparse_attention_for_efficient_end-to-end_memory_model_scaling_to_100/)  

## 一句话总结
本文提出记忆稀疏注意力框架 MSA，通过高层文档级稀疏路由、分块 KV 压缩、文档独立 RoPE 与软硬协同的 Memory Parallel 推理引擎，以线性复杂度将端到端大语言模型记忆扩展至 1 亿 token，在 16K 到 100M 跨度内性能衰减不到 9%，并在仅 2 张 A800 GPU 上完成 100M token 推理。

## 研究背景与动机
认知科学估算人类终生记忆的功能信息容量约为 $10^9$ 比特，按每 token 3–5 比特的有效语义密度换算，大约对应 2 亿至 3 亿 token。然而受限于全注意力的二次方复杂度与位置外推退化，当前主流大语言模型的有效上下文窗口大多停留在 128K 到 1M token，难以支撑长篇系列小说理解、长期一致的数字孪生角色扮演或超长历史多智能体推理等任务。现有长程记忆方案大致分为三类：基于参数更新的记忆（如 LoRA、持续预训练或测试时训练 Titans）语义融合度高但容量受限、易发生灾难性遗忘且管理成本高；基于外部存储的记忆（如 RAG、MemAgent）虽可扩展到终生级别，却依赖模型无关的离散文本或外部向量检索，无法端到端可微优化，检索目标与生成推理空间存在鸿沟；基于隐状态的记忆则陷入容量与精度的两难——保留显式 KV 的稀疏注意力（如 DSA、MemGen）算力与显存开销过高，难以突破百万级上下文，而线性注意力（如 RWKV、DeltaNet）将历史压缩进固定大小状态，在超长尺度下不可避免地发生有损压缩与遗忘。

这种格局背后的核心矛盾在于：高精度隐态记忆往往绑定在有限的上下文或固定状态容量上，而能够线性扩展到亿级规模的外部记忆又丧失了与模型内部表征的端到端协同优化能力。如果既想保持与主流 Transformer 架构的兼容、避免灾难性遗忘，又想在仅用短上下文（64K）训练的前提下稳定外推至 100M token，就必须把「记忆容量」与「推理上下文长度」彻底解耦，让检索本身成为注意力层内可学习的稀疏路由机制。

本文的切入角度是直接在 Transformer 后半部分注意力层中引入可微分的文档级稀疏路由与压缩 KV 缓存，使模型在内部隐空间里完成「检索-读取-生成」的一体化训练，同时在推理期将文档编码与在线查询解耦。**核心 idea：用分块均值池化压缩文档 KV 与专用路由键，配合文档内独立 RoPE 与分层 GPU/CPU 内存并行推理引擎，再通过迭代式 Memory Interleave 补齐多跳推理，从而以 $\mathcal{O}(L)$ 复杂度实现可端到端训练、可扩展至 100M token 的原生记忆模型。**

## 方法详解

### 整体框架
MSA 基于标准 Transformer 解码器（实验采用 Qwen3-4B-Instruct-2507）构建，将海量文档库转化为模型内部可直接检索与注意的压缩隐态记忆。输入由大规模文档记忆库和用户问题组成，整体流程分为离线预编码与在线稀疏生成两个阶段：离线阶段对每篇文档独立执行前向传播并分块均值池化，缓存压缩后的内容 KV 与路由键；在线阶段先在高层注意力中根据问题路由向量筛选出 Top-$k$ 相关文档，再将选中文档的压缩 KV 拼接到局部问题上下文之前执行稀疏自回归生成，遇到复杂多跳问题时则通过迭代检索文档 ID 并回填原文的方式逐步扩展上下文，最终输出答案。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["海量文档库 + 用户问题"] --> B["文档并行 RoPE 与全局偏置 RoPE<br/>文档各自从 0 编号，查询从 k 偏置"]
    B --> C["文档级稀疏路由与分块 KV 压缩<br/>高层 Router Q/K 算余弦相似度选 Top-k"]
    C --> D["分层存储与 Memory Parallel 推理引擎<br/>路由键驻留多卡 VRAM，内容 KV 卸载 CPU 异步拉取"]
    D --> E["自适应 Memory Interleave 多跳机制<br/>生成文档 ID → 回填原文扩展查询"]
    E -->|仍需补充证据| C
    E -->|证据充足| F["稀疏自回归生成最终答案"]
```

### 关键设计

**1. 文档级稀疏路由与分块 KV 压缩：在模型原生隐空间内以线性开销完成高精度检索**

传统稠密注意力在百万级以上文档库上计算与显存不可承受，而外部 RAG 检索器又与生成模型表征空间割裂。MSA 在注意力层中保留主干原有的 $K$、$V$ 投影，同时新增轻量的路由键投影器与路由查询投影器，分别生成专用于检索匹配的路由键和路由查询。为了压缩显存与检索开销，每篇文档按固定长度（默认 $P=64$ token）切块，并对 $K$、$V$ 和路由键做块级均值池化，得到压缩表示 $\bar{K}$、$\bar{V}$、$\bar{K}^R$。在线查询时，模型计算查询中每个 token 的路由向量与各文档块压缩路由键的余弦相似度，先跨注意力头取均值、再跨查询 token 取最大值得到块级相关性分数：

$$S_{ij}=\max_{\text{token }t}\Big(\underset{\text{head }h}{\text{mean}}\big(\cos((Q^{R}_{q,h})_{t},\bar{K}^{R}_{ij,h})\big)\Big)$$

文档级得分取其所有块得分的最大值 $s_i=\max_j S_{ij}$，据此选出 Top-$k$ 文档（默认 $k=16$），仅将其压缩后的 $\bar{K}$、$\bar{V}$ 拼接到查询局部 KV 之前参与标准注意力计算。值得注意的是，作者通过实证发现浅层隐状态尚未形成足以支撑检索的高层语义抽象，因此 MSA 仅在模型的**后半部分层**启用稀疏路由与记忆融合；前半部分层仍对各文档独立前向更新表征以保证层次对齐，但生成分支只关注局部上下文，避免无效检索开销与噪声干扰。

**2. 文档并行 RoPE 与全局偏置 RoPE：消除「短训长推」的位置分布偏移**

常规长上下文模型将所有文档顺序拼接并分配单调递增的全局位置编码，导致 64K 训练得到的模型在面对数千万 token 记忆库时位置索引严重越界、性能崩塌。MSA 对记忆库中的每篇文档采用独立的并行 RoPE，每篇文档的局部位置 ID 均从 0 开始编码，从而把文档内部的位置语义与记忆库总规模彻底解耦。

与此同时，对于包含用户问题及后续自回归生成的活跃上下文，MSA 采用带偏置的全局 RoPE：查询的起始位置 ID 设为 $k$（与检索到的 Top-$k$ 压缩记忆对齐）。这种「记忆端并行归零 + 查询端固定偏置」的混合策略，既让模型在仅用 64K 上下文训练后就能稳定外推到 100M token，又保留了查询作为检索背景逻辑延续的因果顺序。

**3. 分层存储与 Memory Parallel 推理引擎：在 2 张 A800 上落地 100M token 推理**

即便经过 $P=64$ 的分块均值池化，100M token 在 18 个 MSA 层、8 个头、头维度 128、BF16 精度下，完整的压缩缓存 $(\bar{K}, \bar{V}, \bar{K}^R)$ 仍需约 169 GB，超过 2 张 A800 GPU 总计 160 GB 的显存上限。作者抓住「检索阶段只需要路由键 $\bar{K}^R$，而内容 $\bar{K}$、$\bar{V}$ 仅在 Top-$k$ 选出后才被注意力读取」的结构特点，设计了分层存储策略：将约 56 GB 的路由键分片驻留在多张 GPU 显存中以保证低延迟检索，而将体积庞大的内容 KV 卸载到主机 CPU 内存中，仅在路由完成后按需异步拉取 Top-$k$ 文档的压缩 KV 回 GPU。

在计算并行上，由于 4B 主干模型本身较小，Memory Parallel 在每张 GPU 上完整复制模型权重以消除解码通信开销。检索时将查询隐状态广播到各卡，每张卡对本地路由键分片执行带分块（tiling）的矩阵相似度计算以防止峰值显存 OOM，最后通过全局归约得到 Top-$k$ 索引。配合离线一次性文档预编码（复杂度 $\mathcal{O}(LG)$ 摊销到所有查询），单次在线查询仅需 $\mathcal{O}(ML/P)$ 的路由扫描与与总长度 $L$ 无关的稀疏生成开销，整体推理达到严格线性复杂度 $\mathcal{O}(L)$。

**4. 自适应 Memory Interleave 多跳机制：通过迭代检索与原文回填串联跨文档证据**

单轮稀疏检索难以解决需要「先查实体 A、再顺藤摸瓜查实体 B」的多跳推理问题，且仅依赖高度压缩的 KV 缓存容易丢失细粒度事实。MSA 在推理阶段引入自适应 Memory Interleave：加载记忆库 KV 后，模型先基于当前问题自回归生成一组相关文档 ID（数量不固定，由模型自适应决定并以特殊分隔符结束）；随后系统根据生成的文档 ID 取回对应的**原始文档文本**并追加到查询之后，作为下一轮稀疏路由的新查询。

这一「生成证据 ID → 回填原文扩展查询 → 重新路由」的闭环自适应迭代，直到模型判断已收集到足够证据时，再无缝切换为自回归生成最终答案。训练阶段则把多跳数据集的完整检索链拆分为单步样本（基于初始问题或基于已有文档上下文预测下一步文档 ID），随机采样进行训练，使模型自然学会多步证据接力。

### 损失函数 / 训练策略
MSA 采用「持续预训练（CPT）+ 两阶段课程微调（SFT）」的端到端训练管线。在持续预训练阶段，作者构建了包含 1589.5 亿 token、约 1790 万条查询的去重多领域语料，训练模型执行生成式检索（自回归输出相关文档的唯一 ID）。除了标准语言建模损失 $\mathcal{L}_{\text{LLM}}$，作者在每个 MSA 层引入监督对比辅助损失 $\mathcal{L}_{\text{aux}}$，显式拉大每条查询对应的正文档得分 $s_i^+$ 与负文档得分 $s_{i,j}^-$ 之间的间隔：

$$\mathcal{L}_{\text{aux}}=-\frac{1}{|\mathcal{P}|}\sum_{i=1}^{|\mathcal{P}|}\log\frac{\exp(s_{i}^{+}/\tau)}{\exp(s_{i}^{+}/\tau)+\sum_{j=1}^{|\mathcal{N}|}\exp(s_{i,j}^{-}/\tau)}$$

为保证随机初始化的路由头稳定收敛，CPT 分为两个阶段：预热期以路由对齐为主，损失设为 $\mathcal{L}=0.1\mathcal{L}_{\text{LLM}}+\mathcal{L}_{\text{aux}}$，学习率 $1\times 10^{-4}$；主预训练期退火学习率至 $6\times 10^{-6}$，并将损失切换为 $\mathcal{L}=\mathcal{L}_{\text{LLM}}+0.1\mathcal{L}_{\text{aux}}$ 以兼顾生成式检索与路由判别力。随后的 QA 后训练采用两阶段课程学习：第一阶段（`MSA-S1`）在 8K 上下文上大规模微调以建立基础指令遵循与推理能力；第二阶段（`MSA-S2`）执行严格数据清洗并将记忆上下文扩展至 64K，强化模型向超长记忆外推的鲁棒性。

## 实验关键数据

### 主实验
作者在 9 个涵盖单跳、多跳与长文档的 QA 基准（记忆库规模 277K 至 10M token，采用 0–5 分 LLM Judge 评测）上，将 4B 规模的 MSA（`@adaptive` 自适应检索）与同主干 RAG 系统及采用 70B/235B 旗舰生成器的 SOTA RAG 系统（均取 R@1/R@5/R@10 各自最优配置）进行对比：

| 数据集（记忆库规模） | Qwen3-4B RAG (最优) | Qwen3-4B RR (最优) | HippoRAG2 (最优) | KaLMv2+Qwen3-235B RR (最优) | KaLMv2+Llama3.3 RR (最优) | MSA (Ours, 4B) |
|---|---|---|---|---|---|---|
| MS MARCO v1 (7.34M) | 3.011 | 3.032 | 3.019 | 3.020 | 2.955 | **4.141** |
| Natural Questions (1.47M) | 3.452 | 3.494 | 3.389 | 3.645 | **3.756** | 3.545 |
| DuReader (277K) | 3.726 | 3.848 | 3.485 | 3.973 | 3.967 | **4.155** |
| TriviaQA (10M) | 4.414 | 4.391 | 4.430 | 4.555 | **4.703** | 4.621 |
| NarrativeQA (538K) | 2.860 | **3.638** | 2.655 | 3.427 | 3.317 | 3.395 |
| PopQA (1.18M) | 3.299 | 3.315 | 3.249 | 3.380 | 3.384 | **3.433** |
| 2WikiMultiHopQA (722K) | 3.136 | 3.159 | 3.330 | 3.583 | 3.541 | **4.280** |
| HotpotQA (1.35M) | 3.787 | 4.022 | 3.970 | 4.194 | **4.203** | 4.061 |
| MuSiQue (1.41M) | 1.928 | 1.965 | 2.095 | 2.605 | **2.614** | 2.211 |
| **9 基准平均分** | 3.242 | 3.372 | 3.275 | 3.580 | 3.568 | **3.760** |

在 RULER 大海捞针（NIAH，32K 到 1M token）测试中，MSA 在 32K 时达到 98.77%，扩展至 1M token 仍保持 **94.84%**（仅下降 3.93 个百分点）；同期原主干 `Qwen3-4B-Instruct` 在 256K 跌至 48.16%、1M 跌至 24.69%，混合线性注意力模型 `Qwen3-Next-80B-A3B` 在 1M 降至 80.78%，外部记忆智能体 `RL-MemoryAgent-14B` 从 98.42% 降至 92.66%（下降 5.76 个百分点）。在 MS MARCO 从 16K 到 100M token 的极限扩展测试中，MSA 得分从 4.023 缓降至 3.669，跨 4 个数量级衰减仅 **8.8%**（低于 9%）。

### 消融实验
在 4 个代表性 QA 基准上，作者以 `MSA-S1` 为基线逐步移除核心组件，并与完成二阶段 64K 课程微调的 `MSA-S2` 对比（0–5 分制）：

| 配置 | 平均分 | MS MARCO v1 | Natural Questions | DuReader | HotpotQA | 说明 |
|---|---|---|---|---|---|---|
| MSA-S2 (Full) | **3.976** | **4.141** | **3.545** | **4.155** | **4.061** | 完整二阶段 64K 课程微调，较 S1 平均 +7.6%，MS MARCO +29.5% |
| MSA-S1 (Full) | 3.694 | 3.197 | 3.493 | 4.064 | 4.020 | 仅一阶段 8K SFT 基线 |
| w/o memory interleave | 3.497 | 3.175 | 3.485 | 4.076 | 3.250 | 去掉多轮交错检索，平均 -5.3%，多跳 HotpotQA 骤降 19.2% |
| w/o continual pre-training | 2.537 | 2.267 | 2.448 | 3.144 | 2.289 | 去掉 CPT 与路由监督，平均 -31.3%，HotpotQA 骤降 43.1% |
| w/o original text | 2.325 | 2.625 | 2.190 | 2.186 | 2.297 | 生成文档 ID 后不回填原文，平均 -37.1%，DuReader 骤降 46.2% |

### 关键发现
- **原文回填与持续预训练是精度基石**：去掉「生成 ID 后加载原文」造成最大降幅（-37.1%，DuReader 暴跌 46.2%），说明 $P=64$ 均值池化后的压缩 KV 足以完成精准证据定位，但细粒度阅读理解仍高度依赖原文语义补充；去掉 CPT 与 $\mathcal{L}_{\text{aux}}$ 导致平均下降 31.3%，在多跳 HotpotQA 上误差逐轮放大至 -43.1%，印证了路由头充分预热对齐的必要性。
- **课程长度扩展直接决定超长外推能力**：`MSA-S2` 将 SFT 上下文从 8K 扩到 64K 并做数据清洗后，在 7.34M 的 MS MARCO 上比 `MSA-S1` 提升高达 29.5%，而在较短的 DuReader（277K）上仅提升 2.2%，说明更长的训练记忆窗口对百万级以上记忆外推至关重要。
- **小模型凭借原生记忆越级挑战超大 RAG，但复杂推理受限于主干参数**：4B 的 MSA 平均分（3.760）超越搭配 235B/70B 生成器的 SOTA RAG（3.580/3.568）5.0%–10.7%；但在需要深度组合推理的 MuSiQue 上仍落后 `KaLMv2+Qwen3-235B` 16.5%（2.211 vs 2.647），反映出主干模型自身推理容量仍是上限之一。

## 亮点与洞察
- **路由键与内容 KV 的显存/计算解耦设计非常务实**：通过观察「在线检索只碰路由键、注意力计算才读选中内容 KV」，将 169 GB 缓存拆为 56 GB GPU 驻留路由键 + CPU 卸载内容 KV，让 100M token 推理从理论概念直接落地到单节点 2×A800 硬件上。
- **「压缩隐态定位 + 原文按需回填」兼顾效率与保真度**：论文没有强求高度压缩的均值池化 KV 承担全部细节生成，而是借生成式检索先输出文档 ID、再把原文拼接进查询上下文；消融实验（-37.1%）诚实揭示了这一混合机制的决定性作用，这一思路也可直接迁移到长视频帧记忆或代码库级代理记忆中。
- **后半层稀疏路由与文档独立 RoPE 的组合简洁高效**：只在具备高层语义的后半层做稀疏检索、浅层保持局部计算，并让每篇文档位置编码归零，既减少了约一半的路由存储与计算，又实现了 64K 训练向 100M 推理的跨三个数量级零退化外推。

## 局限与展望
- **紧耦合跨文档依赖建模仍有瓶颈**：作者在 Limitations 中坦承，文档独立编码（Document-wise RoPE 与独立前向）在证据高度分散且存在紧密结构耦合的多文档任务上难以仅凭隐态记忆保持精准对齐，Memory Interleave 虽有缓解但仍需更高效、原则性的跨文档关系保持机制。
- **主干规模与多跳复杂推理受限**：当前实验仅在 4B 主干上验证，在 MuSiQue 等高难度多跳基准上明显落后于 235B 生成器；此外，QA 评测全部依赖单一 LLM Judge，缺少精确匹配/F1 等客观指标以及端到端在线查询延迟（TTFT / 吞吐）的详细实测数据。
- **文档粒度与动态更新未展开评估**：记忆库以静态文档切片离线编码为主，面对持续流式写入、冲突事实覆盖或超长单文档（文档内部本身达数十万 token）时，分块池化与文档级打分策略仍需进一步设计。

## 相关工作与启发
- **vs 传统 RAG / HippoRAG2**：外部 RAG 依赖模型无关的独立向量检索与重排模块，检索器与生成器无法端到端联合优化且需人工调优 top-k/阈值；MSA 将检索内化为注意力层的可微路由，并用 `@adaptive` 自适应决定证据数量，在同主干和 235B 旗舰 RAG 对比中均取得更高平均分，但代价是需要 158.95B token 的持续预训练来改造主干。
- **vs 线性注意力（RWKV / DeltaNet）与测试时训练（Titans）**：线性注意力将历史压入固定大小隐状态，在超长上下文下不可避免地发生有损压缩与灾难性遗忘；MSA 保留按文档可无限扩容的分块 KV 记忆库并以 $\mathcal{O}(L)$ 路由按需读取，在 1M RULER NIAH 上显著领先混合线性注意力模型 `Qwen3-Next-80B-A3B`（94.84% vs 80.78%），但需要额外维护与记忆库长度成正比的外部 DRAM/VRAM 缓存。
- **vs Memory³ / MemAgent**：Memory³ 虽也以 KV 形式存储外部知识，但检索键仍依赖模型无关的语义向量；MemAgent 用强化学习管理文本记忆但在 1M NIAH 上衰减更快（92.66% vs 94.84%）。MSA 直接在原生注意力隐空间联合训练路由投影器，统一了表示空间并提升了超长尺度稳定性。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将高层稀疏路由、文档独立 RoPE、分层内存并行与原文回填多跳机制有机整合，有效打通了 100M 级端到端隐态记忆闭环。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 9 个 QA 基准、RULER 1M NIAH、100M 衰减曲线及关键组件消融，但缺少系统吞吐/延迟实测与更大主干规模的扩展验证。
- 写作质量: ⭐⭐⭐⭐☆ 动机清晰、公式与复杂度推导严谨，消融分析直击要害，不过部分超参（如温度 $\tau$、层数划分细节）略显简略。
- 价值: ⭐⭐⭐⭐⭐ 为突破百万级上下文瓶颈提供了可在双卡 A800 复现的工程与算法范式，对长程智能体记忆和大规模知识库问答具有很强的实用启发。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] The End of Manual Decoding: Towards Truly End-to-End Language Models](../../ICLR2026/llm_efficiency/the_end_of_manual_decoding_towards_truly_end-to-end_language_models.md)
- [\[NeurIPS 2026\] SAS: Simple Attention Sparsification via End-to-End Optimization of Context Ranking](../../NeurIPS2026/llm_efficiency/sas_simple_attention_sparsification_via_end-to-end_optimization_of_context_ranki.md)
- [\[ICLR 2027\] Scaling Parameter and Context in Attention: Native Sparse Attention from Mixture-of-Head](scaling_parameter_and_context_in_attention_native_sparse_attention_from_mixture-.md)
- [\[ICLR 2027\] Integral DeltaNet: Improved Linear Attention with Adaptive Memory Integration](integral_deltanet_improved_linear_attention_with_adaptive_memory_integration.md)
- [\[ICLR 2027\] MELINOE: Fine-Tuning Enables Memory-Efficient Inference for Mixture-of-Experts Models](melinoe_fine-tuning_enables_memory-efficient_inference_for_mixture-of-experts_mo.md)

</div>

<!-- RELATED:END -->
