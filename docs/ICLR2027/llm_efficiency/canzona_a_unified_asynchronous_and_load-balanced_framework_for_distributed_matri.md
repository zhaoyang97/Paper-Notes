---
title: >-
  [论文解读] Canzona: A Unified, Asynchronous, and Load-Balanced Framework for Distributed Matrix-based Optimizers
description: >-
  [ICLR 2027][LLM效率][矩阵优化器] Canzona 提出了一种将优化器逻辑任务分配与物理参数分布解耦的统一异步分布式框架，通过 DP 侧的 $\alpha$-均衡静态划分与 TP 侧的微组融合调度，在不改变优化器数学定义的前提下解决矩阵优化器与 Megatron 并行架构的原子性冲突，在 256 GPU 上训练 Qwen3-32B 时实现 1.57× 端到端加速与 5.8× 优化器步延迟降低。
tags:
  - "ICLR 2027"
  - "LLM效率"
  - "矩阵优化器"
  - "分布式训练"
  - "负载均衡"
  - "ZeRO-1"
  - "张量并行"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_efficiency/canzona_a_unified_asynchronous_and_load-balanced_framework_for_distributed_matri/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_efficiency/canzona_a_unified_asynchronous_and_load-balanced_framework_for_distributed_matri/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Canzona: A Unified, Asynchronous, and Load-Balanced Framework for Distributed Matrix-based Optimizers

**会议**: ICLR 2027  
**arXiv**: [2602.06079](https://arxiv.org/abs/2602.06079)  
**OpenReview**: [https://openreview.net/forum?id=Pi6m3hGMbz](https://openreview.net/forum?id=Pi6m3hGMbz)  
**领域**: LLM效率  
**关键词**: 矩阵优化器, 分布式训练, 负载均衡, ZeRO-1, 张量并行  
**网页版**: [https://papernotes.org/ICLR2027/llm_efficiency/canzona_a_unified_asynchronous_and_load-balanced_framework_for_distributed_matri/](https://papernotes.org/ICLR2027/llm_efficiency/canzona_a_unified_asynchronous_and_load-balanced_framework_for_distributed_matri/)  

## 一句话总结
Canzona 提出了一种将优化器逻辑任务分配与物理参数分布解耦的统一异步分布式框架，通过 DP 侧的 $\alpha$-均衡静态划分与 TP 侧的微组融合调度，在不改变优化器数学定义的前提下解决矩阵优化器与 Megatron 并行架构的原子性冲突，在 256 GPU 上训练 Qwen3-32B 时实现 1.57× 端到端加速与 5.8× 优化器步延迟降低。

## 研究背景与动机
随着大语言模型规模持续扩大，Muon、Shampoo、SOAP 等矩阵优化器凭借利用二阶曲率或矩阵正交化等结构信息，在收敛效率上显著超越 AdamW、SGD 等逐元素优化器。然而，这类优化器在现代大规模分布式训练栈（如 Megatron）中的部署面临根本性的系统-算法冲突：为了压低显存占用，ZeRO-1 会将所有参数压平进连续的 `param_and_grad_buffer` 并按固定步长均分切块，张量并行（TP）则按行列切分权重矩阵。这种无视张量边界的物理切分直接破坏了矩阵优化器所需的**原子性约束**——SVD、Newton-Schulz 迭代等矩阵算子在数学上必须访问完整二维张量才能完成更新。

现有应对方案往往在计算效率、通信带宽与算法保真度之间被迫妥协。最直接的同步计算基线（如 DDP 配合 TP 全局 All-Gather）在每张卡上复制状态并执行冗余矩阵运算，扩展性极差；以 NVIDIA `layerwise_optimizer` 为代表的按层划分虽然保住了张量完整性和数学精确性，但其基于全局负载的逻辑分配打乱了参数在 buffer 中的物理顺序，造成**几何不兼容性**——系统无法再使用 Megatron 高效的按桶融合 Reduce-Scatter 与前向重叠 All-Gather，只能退回到通信量翻倍的 All-Reduce，并在优化器步中额外触发显式的权重同步通信。另一类方法（如分块对角 Shampoo、分片局部正交化 MuonBP、低秩近似 Dion）则通过修改优化器数学形式来规避通信，却以牺牲收敛保真度和算法通用性为代价。

本文的切入角度是把“优化器任务的逻辑归属”与“参数的物理存储布局”彻底解耦，并针对跨节点低带宽的数据并行（DP）和节点内高带宽的张量并行（TP）采取互补策略，同时用离线静态负载均衡消除矩阵算子非线性计算量带来的长尾拖慢。**核心 idea：在不修改任何矩阵优化器数学定义的前提下，在 DP 侧采用保持 ZeRO-1 物理顺序的 $\alpha$-均衡静态边界偏移划分以实现优化器步零通信，在 TP 侧采用带贪心回滚的微组调度与融合 All-to-All 异步流水线来隐藏张量重构开销。**

## 方法详解

### 整体框架
Canzona 面向 Megatron 分布式训练架构，在模型初始化阶段通过毫秒级离线规划生成静态执行方案，将矩阵优化器的张量更新抽象为与具体算法无关的通用计算任务。针对跨节点通信昂贵的 DP 平面，框架在不打乱 `param_and_grad_buffer` 物理顺序的前提下按参数边界微调每个桶的切分点，使优化器步完全本地化且完整继承 ZeRO-1 的前反向通信重叠；针对节点内高带宽（如 NVLink）的 TP 平面，框架将切分张量的更新任务静态绑定到指定宿主卡（Host Rank）并打包为微组，在优化器步中通过融合 All-to-All 异步执行矩阵运算。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN["输入：模型参数张量与<br/>Megatron 并行拓扑 (DP / TP)"] --> C["优化器无关的统一代价抽象<br/>以 numel 为通用任务代价"]
    C -->|DP 平面：跨节点零通信| DP["静态布局与 α-均衡 DP 划分<br/>桶内边界偏移 + 变长重叠通信"]
    C -->|TP 平面：节点内融合重构| TP["TP 异步微组调度与贪心回滚<br/>静态宿主卡 + 融合 All-to-All"]
    DP --> OUT["输出：负载均衡且零保真损失的<br/>分布式矩阵优化器更新"]
    TP --> OUT
```

### 关键设计

**1. 优化器无关的统一代价抽象：以通用任务代价解耦系统调度与优化器数学**

不同矩阵优化器的计算复杂度差异很大（例如 Muon 的 Newton-Schulz 迭代与 Shampoo/SOAP 的 SVD 或特征分解具有不同的立方级开销），如果为每种优化器定制精细 FLOPs 代价模型，不仅工程脆弱，也难以泛化到新算法。Canzona 将每个张量更新抽象为仅由通用代价函数 $\mathcal{W}(p)$ 描述的原子计算任务，系统调度器完全不触碰优化器内部数学逻辑，从而天然支持 Muon、Shampoo、SOAP 及未来任意矩阵优化器。

尽管框架在数学上支持任意非线性代价函数，实际实现中默认采用参数量 $\mathcal{W}(p)=\text{numel}(p)$ 作为统一代理指标。作者发现，在标准 Transformer 架构中参数张量高度集中在少数固定形状组内，参数量与实际矩阵计算量存在强相关性；实测在 Qwen3-32B（DP=16, TP=8）上，采用精确 FLOPs 与采用 `numel` 的优化器步耗时分别为 0.0717s 和 0.0718s，差距仅为 $10^{-4}$ 秒量级，在几乎零性能损失的同时换来了极强的系统通用性与鲁棒性。

**2. 静态布局与 $\alpha$-均衡 DP 划分：兼顾张量原子性、ZeRO-1 几何约束与负载均衡**

标准 ZeRO-1 按固定步长 $S=|B|/R$ 均分桶缓冲区会切碎单个张量，而 `layerwise_optimizer` 虽按整层分配却破坏了桶内各卡区间的单调顺序，迫使反向传播退化为通信量翻倍的 All-Reduce。Canzona 采用静态布局划分：每个参数根据其在压平缓冲区中的起始位置整块归属于单个 DP rank，仅在桶内允许的原子边界集合 $\mathcal{U}_i$ 上移动切分向量 $\mathbf{s}_i=[s_{i,0},\dots,s_{i,R}]$，绝不重排参数物理位置。这一“只移边界、不换顺序”的机制同时满足原子性约束与 ZeRO-1 几何约束，在运行时通过变长 Reduce-Scatter（与反向计算重叠）和变长 All-Gather（与前向计算重叠）维持高吞吐，并保证优化器步内部零通信。

然而，直接按起始位置静态切分会因各层张量计算量悬殊而产生严重拖尾（straggler）与显存峰值。为此，论文将其建模为同时最小化全局 DP 负载偏差 $\mathcal{J}_{\text{DP}}$ 与桶内通信数据量偏差 $\mathcal{J}_{\text{Comm}}$ 的离散优化问题：

$$\mathcal{J}_{\text{DP}} = \max_{r}\left|\sum_{i=1}^{N} L_{i,r} - \mu_{\text{load}}\right|, \qquad \mathcal{J}_{\text{Comm}} = \sum_{i=1}^{N}\sum_{r=1}^{R}\left|S_{i,r} - \frac{|B_i|}{R}\right|$$

离线阶段，**$\alpha$-均衡贪心 LPT 算法**先按桶总负载降序虚拟排列各桶（大桶优先处理以留出充分调节空间），每步根据各卡当前累计负载与全局均值的缺口 $\mathbf{d}=[\max(0,\mu-L_r)]$ 构造补偿基向量 $\mathbf{v}_{\text{fill}}=\mathbf{d}/\sum d$，并与均匀分配基向量 $\mathbf{v}_{\text{even}}=[1/R,\dots,1/R]$ 按超参 $\alpha\in[0,1]$ 线性融合得到目标分配比例 $\mathbf{v}^*=(1-\alpha)\mathbf{v}_{\text{even}}+\alpha\mathbf{v}_{\text{fill}}$，再将各卡目标累积负载投影到最近的合法参数边界。通过调节 $\alpha$ 可在桶通信均匀性（$\alpha\to 0$）与计算负载均衡（$\alpha\to 1$）间平滑权衡；由于 Megatron 的前反向重叠能很好地掩盖轻微的桶大小不均，实际取 $\alpha=1.0$ 即可获得最优端到端速度。

**3. TP 异步微组调度与贪心回滚：隐藏节点内张量重构开销并消除冗余计算**

在 TP 平面中，单个权重矩阵被物理切分在多张卡上，传统同步基线（TP-SC）会对每个张量执行 All-Gather 后在所有 TP 卡上重复执行相同的矩阵运算。Canzona 针对节点内高带宽互联特点，将每个 TP 切分参数的更新抽象为静态绑定到某一宿主卡的异步计算单元，并将完整优化器状态直接初始化并常驻在对应宿主卡上，整个训练过程无需传输权重参数或优化器状态。

为了避免逐张量通信触发大量小核函数开销，又防止一次性聚合全部梯度导致显存爆炸，框架将所有 TP 参数划分为若干有容量上限 $C_{\max}$ 的微组 $\mathbb{M}=\{M_1,\dots,M_K\}$。每个微组在运行时按四步流水执行：（1）通过单次融合 All-to-All 仅将各卡梯度分片路由至对应宿主卡；（2）各宿主卡并行异步执行本地矩阵更新（如 $\Delta W = \text{Muon}_{\text{step}}(G, \text{States}_{\text{local}})$）；（3）将更新量 $\Delta W$ 切分后通过融合 All-to-All 分发回原参数持有卡；（4）各卡在本地执行分片参数更新。

离线调度采用**全局 LPT 排序 + 贪心回滚（Greedy Rollback）**策略，按词典序优先最小化组内最大负载差 $\Phi_1(M_k)=\max_r(\mathcal{L}_{k,r})-\min_r(\mathcal{L}_{k,r})$、次优最大化组内负载饱和度 $\Phi_2(M_k)=\sum_r \mathcal{L}_{k,r}$（满足 $\max_r(\mathcal{L}_{k,r})\le C_{\max}$）。算法将全部参数按代价降序排列后逐个试探加入当前微组，并立即调用基于最小堆的 `MinHeapSolver` 模拟多机 LPT 分配以计算精确 makespan $L_{\max}$；一旦新张量导致 $L_{\max}>C_{\max}$，即触发回滚：弹出该张量、定型当前微组，并以该张量开启下一个微组。整个离线规划复杂度为 $O(N\log N)$，在 Qwen3-32B 上仅需毫秒级即可完成。

## 实验关键数据

### 主实验
在 256 GPU 集群（默认 Qwen3-32B，Muon 优化器，DP=32、TP=8，序列长度 4096，每 DP rank batch size=1）上对比 `NV-layerwise`、同步基线（SC）与去负载均衡的异步消融（ASC），并验证了在 Qwen3-14B（PP=2, DP=32, TP=4）上对 Shampoo/SOAP 的泛化能力：

| 实验场景与指标 | 基线（NV-layerwise / SC / ASC） | Canzona (LB-ASC) | 提升 / 变化 |
|---|---|---|---|
| Qwen3-32B 总迭代时间（vs. NV-layerwise, DP32-TP8） | 1.381 s | **0.877 s** | **1.57× 加速** |
| Qwen3-32B 优化器步耗时（vs. NV-layerwise, DP32-TP8） | 0.383 s | **0.066 s** | **5.8× 加速** |
| Qwen3-32B Fwd-Bwd 耗时（vs. NV-layerwise, DP32-TP8） | 0.998 s | **0.811 s** | **1.23× 加速** |
| Qwen3-32B 优化器步耗时（vs. NV-layerwise, DP16-TP8） | —（见图 6） | 显著降低 | **~8.3× 加速** |
| DP 负载均衡比 $R_{LB}$（FLOPs / Memory, vs. ASC） | 3.24× / 2.46× | **1.43× / 1.11×** | 拖尾大幅收敛 |
| TP 负载均衡比 $R_{LB}$（FLOPs / Memory, vs. ASC） | 3.24× / — | **2.46× / 1.16×** | 显著抹平方差 |
| Qwen3-14B Shampoo 优化器步耗时（vs. SC, 256 GPUs） | 3.313 s | **0.110 s** | **>30× 加速** |
| Qwen3-14B Shampoo/SOAP FLOPs $R_{LB}$（vs. ASC） | >2.0 | **≈1.05** | 接近理想均衡 |

在 Qwen3-1.7B 上使用 400B tokens（DP=8, TP=4）进行的精度验证表明，Muon、Shampoo 和 SOAP 在 LB-ASC 下的训练损失曲线与同步基线（SC）完全重合，证实其零数学精度损失。

### 消融实验

| 消融维度与配置 | 关键指标表现 | 说明 |
|---|---|---|
| DP 均衡系数 $\alpha$（128 GPUs, PP=8, DP=16, Qwen3-32B） | $\alpha$ 从 0.0 增至 1.0 时 Muon 耗时单调下降 | Fwd-Bwd 耗时基本平稳，说明重叠通信掩盖了桶大小不均，$\alpha=1.0$ 最优 |
| TP 微组融合：No-Fuse（128 GPUs, DP=16, TP=8） | 优化器步耗时 ≈0.11 s | 逐张量通信小核函数开销大、带宽利用率低 |
| TP 微组融合：$C_{\max}=512\text{MB}$ / $\ge 1024\text{MB}$ | 降至 ≈0.073 s 并趋于平稳 | 融合后显著压低延迟，$C_{\max}$ 超过 512–1024 MB 时 All-to-All 带宽饱和 |
| 代价指标：精确 FLOPs vs. `numel`（Qwen3-32B, DP=16, TP=8） | 0.0717 s vs. 0.0718 s | 差异仅 $\approx 10^{-4}$ s，验证 `numel` 作为统一代理指标足够精确 |
| 规模扩展性（最高 512 GPUs, DP 16→128 / TP 2→8） | DP $R_{LB}\approx 1.0$ 保持稳定 | ASC 随规模扩大呈线性恶化，LB-ASC 在大并行度与 1.7B–32B 模型上均保持平稳 |

### 关键发现
- **双来源端到端收益**：相对 `NV-layerwise` 的 1.57× 端到端提速不仅来自优化器步 5.8× 的延迟骤降（消除额外权重同步与冗余计算），还来自 Fwd-Bwd 阶段 1.23× 的加速（保住 ZeRO-1 几何约束从而用 Reduce-Scatter 替代通信量翻倍的 All-Reduce，耗时紧贴 AdamW Reduce-Scatter 下界）。
- **计算拖尾主导优化器瓶颈**：$\alpha$ 消融与跨规模扩展实验一致表明，在 Megatron 通信重叠机制下，优化器步的计算不均衡远比桶通信大小轻微不均更具破坏性，因此全力优先计算均衡（$\alpha=1.0$）收益最大。
- **模型越大、优化器越重，优势越显著**：从 Qwen3-1.7B 到 32B，以及从 Muon 到计算量更重的 Shampoo/SOAP（>30× 优化器步加速），矩阵算子占比上升使异步并行与负载均衡的价值进一步放大。

## 亮点与洞察
- **“只移边界、不换顺序”的几何洞察**：论文精准诊断出 `layerwise_optimizer` 慢的根源在于逻辑任务分配与 ZeRO-1 物理桶布局的几何冲突，而通过仅在桶内移动原子切分边界来兼容变长 Reduce-Scatter，用一个简洁约束同时保住了零通信优化器步与前反向通信重叠。
- **按网络带宽分层治之的系统设计**：将跨节点低带宽的 DP 平面严格锁死为优化器步零通信，而把不可避免的张量重构隔离在节点内高带宽 NVLink 的 TP 平面并用微组 All-to-All 饱和带宽，充分契合现代 GPU 集群的硬件拓扑。
- **轻量代理指标换取算法无关性**：用 `numel` 替代复杂的优化器专属 FLOPs 建模仅带来 $10^{-4}$ s 级误差，却使整个调度框架零改动通吃 Muon、Shampoo、SOAP 与未来新优化器；这种“离线启发式静态规划 + 通用代价代理”的思路可直接迁移到 FSDP（特别是 ZeRO-2/3 场景）以及其他张量级定制算子的分布式调度中。

## 局限与展望
- **主要实现与实测局限于 Megatron**：虽然作者在附录中讨论了将 TP 微组异步管线迁移到 PyTorch FSDP（ZeRO-1/2/3）的可行性，并指出 FSDP-ZeRO2/3 叠加 TP 会引入跨节点 2D 通信网格复杂性，但论文未提供 FSDP 上的实测数据。
- **对极端异构架构与动态拓扑的验证不足**：`numel` 与计算量的强相关性依赖于标准稠密 Transformer（Qwen3）参数形状较为规整的假设；在参数形状高度异构的模型（如大规模稀疏 MoE、多模态混合编码器或含超大非方阵投影层的架构）上，仅用 `numel` 是否仍能逼近精确 FLOPs 调度有待检验。
- **高 TP 规模下的负载下界与内存权衡**：在 DP=32、TP=8 的主实验中，TP 侧 FLOPs 负载均衡比虽从 3.24× 降至 2.46×，但仍明显高于 DP 侧的 1.43×，说明受限于不可切分的单张量粒度与微组容量上限 $C_{\max}$，TP 侧仍有进一步通过跨层微组重排或更细粒度流水重叠来压低拖尾的空间。

## 相关工作与启发
- **vs NVIDIA `layerwise_optimizer`**：两者都保持优化器数学精确性，但 `layerwise_optimizer` 按全局负载做整层分配导致与 ZeRO-1 桶几何布局冲突，被迫退回 2× 通信量的 All-Reduce 并在优化器步中额外广播权重；Canzona 通过桶内边界偏移与 TP 异步微组同时消除这两项开销，实现 1.57× 端到端提速。
- **vs 算法近似类分布式优化器（Distributed Shampoo 分块近似、MuonBP、Dion）**：这类方法通过分块对角、分片局部正交化或低秩子空间来规避跨卡重构通信，不仅可能引入方向漂移或收敛损失，还高度绑定特定算法；Canzona 在纯系统层解决问题，保证零精度损失且对所有矩阵优化器通用。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将逻辑任务分配与物理布局解耦并精准解决 ZeRO-1 几何冲突的系统设计非常扎实。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 Qwen3 1.7B–32B、最高 512 GPU、三种矩阵优化器及 400B token 精度验证，仅缺 FSDP 实测与 MoE 场景检验。
- 写作质量: ⭐⭐⭐⭐☆ 问题建模清晰、图文对照直觉强，附录对几何不兼容性与算法流程的剖析非常详尽。
- 价值: ⭐⭐⭐⭐⭐ 对正在大规模采用 Muon、SOAP 等二阶/矩阵优化器进行 LLM 预训练的团队具有极高的工程落地价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] DualMap: Enabling Both Cache Affinity and Load Balancing for Distributed LLM Serving](../../ICLR2026/llm_efficiency/dualmap_enabling_both_cache_affinity_and_load_balancing_for_distributed_llm_serv.md)
- [\[NeurIPS 2025\] A Unified Framework for Establishing the Universal Approximation of Transformer-Type Architectures](../../NeurIPS2025/llm_efficiency/a_unified_framework_for_establishing_the_universal_approxima.md)
- [\[NeurIPS 2025\] FlowMoE: A Scalable Pipeline Scheduling Framework for Distributed Mixture-of-Experts Training](../../NeurIPS2025/llm_efficiency/flowmoe_a_scalable_pipeline_scheduling_framework_for_distributed_mixture-of-expe.md)
- [\[NeurIPS 2026\] Load Balancing Mixture of Experts with Similarity Preserving Routers](../../NeurIPS2026/llm_efficiency/load_balancing_mixture_of_experts_with_similarity_preserving_routers.md)
- [\[ICLR 2026\] Long-Context Attention Benchmark: From Kernel Efficiency to Distributed Context Parallelism](../../ICLR2026/llm_efficiency/long-context_attention_benchmark_from_kernel_efficiency_to_distributed_context_p.md)

</div>

<!-- RELATED:END -->
