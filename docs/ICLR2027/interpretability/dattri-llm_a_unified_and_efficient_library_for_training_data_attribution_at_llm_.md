---
title: >-
  [论文解读] dattri-LLM: A Unified and Efficient Library for Training Data Attribution at LLM Scale
description: >-
  [ICLR 2027][可解释性][训练数据归因] 本文提出面向大模型尺度的统一训练数据归因库 dattri-LLM，通过精确的因子化/物化双梯度表示与 FLOP 感知路由、非侵入式 autograd 钩子捕获及双扩展接口，在 4 张 H200 上将多种归因方法扩展至 110B 参数规模并实现平均 3.2 倍吞吐加速。
tags:
  - "ICLR 2027"
  - "可解释性"
  - "训练数据归因"
  - "大语言模型"
  - "影响函数"
  - "FLOP感知路由"
  - "在线数据选择"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/interpretability/dattri-llm_a_unified_and_efficient_library_for_training_data_attribution_at_llm_/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/interpretability/dattri-llm_a_unified_and_efficient_library_for_training_data_attribution_at_llm_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# dattri-LLM: A Unified and Efficient Library for Training Data Attribution at LLM Scale

**会议**: ICLR 2027  
**arXiv**: [2609.38767](https://arxiv.org/abs/2609.38767)  
**OpenReview**: [https://openreview.net/forum?id=ZNW5wy0IXR](https://openreview.net/forum?id=ZNW5wy0IXR)  
**代码**: [https://github.com/TRAIS-Lab/dattri-llm](https://github.com/TRAIS-Lab/dattri-llm)  
**领域**: 可解释性  
**关键词**: 训练数据归因, 大语言模型, 影响函数, FLOP感知路由, 在线数据选择  
**网页版**: [https://papernotes.org/ICLR2027/interpretability/dattri-llm_a_unified_and_efficient_library_for_training_data_attribution_at_llm_/](https://papernotes.org/ICLR2027/interpretability/dattri-llm_a_unified_and_efficient_library_for_training_data_attribution_at_llm_/)  

## 一句话总结
本文提出面向大模型尺度的统一训练数据归因库 dattri-LLM，通过精确的因子化/物化双梯度表示与 FLOP 感知路由、非侵入式 autograd 钩子捕获及双扩展接口，在 4 张 H200 上将多种归因方法扩展至 110B 参数规模并实现平均 3.2 倍吞吐加速。

## 研究背景与动机
训练数据归因（Training Data Attribution, TDA）用于量化单条训练样本对模型输出的贡献，是模型调试、数据估值与在线数据选择的核心工具。主流可扩展 TDA 方法（如 TracIn、TRAK、LESS、K-FAC/EK-FAC 影响函数以及 AdamW-Influence）在数学形式上各异，但底层共享相同的计算原语：获取逐样本梯度，并在此之上执行降维投影、曲率或优化器预处理与成对内积打分。

然而，将这些计算原语搬到大语言模型（LLM）尺度时会同时撞上效率、兼容性与可扩展性三堵墙。单条样本的梯度动辄包含数十亿个元素，显式物化与存储代价极高；即便采用输入激活与输出梯度的因子化表示，其相对效率也会随层宽、序列长度和投影维度剧烈翻转，现有库（如 Kronfluence、LogIX、Bergson）往往固定某一种表示或缺乏面向 FSDP 的分片支持，导致在大模型或长序列下吞吐骤降甚至显存溢出。与此同时，许多现有工具要求接管训练循环或定制封装 Trainer，难以直接接入 HuggingFace Trainer、TRL、OLMo 等既有训练管线，也缺少在训练过程中实时读取甚至修改梯度的回调机制。

针对上述系统鸿沟，本文提出在统一梯度抽象层之上重构大模型归因系统。**核心 idea：将逐样本梯度统一为数学等价的「因子化」与「物化」两种精确表示，按层和算子用 FLOP 代价模型动态路由，并通过非侵入式 autograd 钩子与双扩展接口（`Attributor` 与 `HookManagerCallback`）把任意未修改的分布式训练循环接入离线归因与在线梯度干预。**

## 方法详解

### 整体框架
dattri-LLM 采用自底向上的四层架构：底层依托 PyTorch（autograd 钩子、DDP/FSDP）与 dattri 基础随机投影工具；梯度层定义 `Gradient` 对象与共享算子，负责双表示管理、降维预处理与 FLOP 感知计算；归因层提供 `GradientStreamer`、结果容器 `AttributionScore` 与回调机制，打通在线流式计算与落盘复用；顶层暴露闭环 `Attributor`（直接输入模型、训练集与查询集输出归因分数）和开环 `HookManager`（用 `with hm.collect():` 包裹任意外部训练循环的 `.backward()`）两条入口。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["外部训练循环 / 固定检查点<br/>(HF Trainer / TRL / OLMo / DDP / FSDP)"] --> B["非侵入式梯度捕获与分布式存储<br/>HookManager 自动识别步边界并分片落盘"]
    B --> C["统一梯度后处理<br/>因子投影 / 随机掩码 / 优化器预处理"]
    C --> D["双表示精确梯度与 FLOP 感知路由<br/>按层与算子在因子化/物化间择优执行"]
    D -->|离线或在线归因| E["双扩展点架构：Attributor<br/>TracIn / K-FAC / EK-FAC / AdamW-Inf."]
    D -->|训练期干预| F["双扩展点架构：HookManagerCallback<br/>落盘缓存 / 在线数据选择改写 param.grad"]
```

### 关键设计

**1. 非侵入式梯度捕获与分布式存储：零改动接入任意训练框架**

为了避免重写或魔改用户已有的训练代码，`HookManager` 在目标层上注册前向与反向 autograd 钩子，只需用 `with hm.collect():` 包裹原本的 `trainer.train()` 或 `trainer.fit()` 即可在 `.backward()` 期间抓取逐样本输入激活与输出梯度，无需触碰优化器、调度器或数据加载器。由于库本身不接管训练循环，它通过追踪本步前向实际触发的层集合并等待其反向钩子全部完成来自动判定步边界，从而天然兼容条件分支、权重共享（视为虚拟层）与梯度检查点（识别重计算前向而不重复计数）。在分布式场景下，DDP 利用归约前的本地参数钩子、FSDP 利用挂在 autograd 引擎末尾的反向结束回调，各 rank 仅钩挂本地分片并独立写入按输入内容哈希索引的目录，读取时再透明合并索引，使分布式捕获与单卡结果完全等价；此外，在固定检查点做离线归因时，还可启用 `invasive_linear_io` 模式跳过无用的权重梯度计算，进一步节省显存与耗时。

**2. 统一梯度后处理：在因子空间直接完成降维与优化器预处理**

面对不同归因方法对梯度变换的差异化需求，dattri-LLM 将降维与优化器预处理直接前置到反向钩子中，避免缓存庞大的原始梯度。降维支持三条路径：一是在因子侧分别左乘随机矩阵得到投影后的紧凑因子，保持因子化结构不变以便后续直接复用 K-FAC/EK-FAC 等算子；二是对物化梯度做稠密随机投影（兼容 LayerNorm/RMSNorm 等逐元素乘积层及 TRAK 风格方法）；三是基于固定随机掩码 $\mathcal{M}$ 直接从因子中按坐标抽取子集条目，无需先构造完整权重矩阵。对于 LESS、AdamW-Influence 这类依赖优化器状态的方法，由于 AdamW 的一阶/二阶矩缩放是逐坐标非线性的、无法与混合坐标的随机投影交换顺序，系统通过 `HookManager` 读取训练优化器当前步的矩估计，直接对从因子恢复出的坐标（或掩码子集）执行优化器预处理，再将预处理后的更新方向送入缓存或打分，单套核函数即可覆盖所有 `torch.optim` 逐坐标优化器。

**3. 双表示精确梯度与 FLOP 感知路由：无损切换因子化与物化计算**

对于任意支持的层（线性层、卷积、反卷积、Embedding 与常见归一化层均通过统一展开映射化归为矩阵形式 $W \in \mathbb{R}^{N_o \times N_i}$），单条样本在 $T$ 个词元位置上的梯度既可表示为稠密物化矩阵 $\mathrm{D}W = g a^\top$，也可表示为精确的因子对 $(a, g)$：

$$\gamma := \operatorname{vec}(\mathrm{D}W) = \sum_{t=1}^{T} a_t \otimes g_t$$

借助 Kronecker 积内积恒等式，两条样本的精确梯度内积既能直接由因子对按词元对求和算出，也能先物化再做稠密矩阵乘。前者免去构造开销但复杂度随序列长度呈二次增长 $O(B_1 B_2 T^2 (N_i + N_o))$，后者需一次性付出 $O((B_1+B_2)T N_i N_o)$ 构造代价，但成对比较仅需 $O(B_1 B_2 N_i N_o)$。显存上，当且仅当 $T < N_i N_o / (N_i + N_o)$ 时因子化更省空间——这意味着未投影的宽层倾向保留因子，而经 $k_a, k_g$ 投影后阈值骤降，反而更适合直接物化为 $k_g \times k_a$ 小矩阵。dattri-LLM 为每一层、每一个算子（交叉 Gram 矩阵、样本范数、曲率统计）依据该 FLOP 代价模型动态择优路由，因为两条路径在代数上完全等价，系统在不引入任何额外近似误差的前提下持续贴近更优硬件路径；保留词元轴还使其顺带支持精确的词元级归因分解。

**4. 双扩展点架构：解耦归因算法实现与训练期下游应用**

为了让新归因方法与训练期应用不必重复造轮子，库在统一梯度流之上划出两个抽象基类。面向新归因方法的 `Attributor` 只需消费 `GradientStreamer` 产出的 `(step, gradient, hashes)` 数据流，并调用带自动路由的梯度算子即可完成实现；`GradientStreamer` 屏蔽了“边跑模型边打分”与“从磁盘缓存离线回放”的差异，仅暴露“是否可重复迭代”这一属性（供 K-FAC/EK-FAC 两遍扫描拟合 Fisher 矩阵使用），内置的 TracIn、LESS、K-FAC、EK-FAC、Data-Value Embeddings 与 AdamW-Influence 均基于此构建。面向训练期应用的 `HookManagerCallback` 则允许用户在每步梯度捕获完成后实时介入训练状态，例如 `OffloadCallback` 负责合并梯度累积微批次并原子化落盘，`DataSelectionCallback` 则在反向传播之后、优化器更新之前对当前批次打分并从 `param.grad` 中剔除低分样本贡献。

### 一个完整示例
以论文第 5 节的在线数据选择为例，在 Llama-3.2-1B 使用 Alpaca 微调并瞄准 SAMSum 摘要任务时，用户无需改写训练循环，只需三步即可接入：先实例化 `DataSelectionCallback` 指定目标验证集加载器与按底部 50% 剔除的阈值规则；再将该回调挂载到 `HookManager` 上；最后用 `with hm.collect():` 包裹原有的前向、反向与 `optimizer.step()` 循环。每一步反向传播结束时，钩子直接复用本次训练反向产生的因子计算批次内各样本与验证集样本的 GradDot 分数（支持全局聚合或按层独立排序），回调随即在 `optimizer.step()` 之前把排名靠后一半样本的梯度贡献从 `param.grad` 中减除（在 DDP/FSDP 下自动同步至对应分片）；切换到 LoRA 微调时，仅需通过层选择器把钩子限定在适配器层上，其余代码保持不变。

## 实验关键数据

### 主实验
在 4 张 H200（单卡 141 GB）上使用 WikiText-103（512 条长度 512 的序列，bf16，支持时开启 $k_a=k_g=64$ 因子投影）评估 Qwen 家族从 0.5B 到 110B 的端到端归因吞吐（表 1，节选关键规模，括号内为单卡最大可行 batch size）：

| 方法 | 库 | 0.5B (seq/s) | 7B (seq/s) | 32B (seq/s) | 110B (seq/s) |
|------|----|--------------|------------|-------------|--------------|
| GradDot | dattri-LLM | **613** (128) | **110** (32) | **22.0** (8) | **6.9** (4) |
| GradDot | Bergson | 68.8 (64) | 39.8 (32) | 14.3 (8) | 4.9 (4) |
| GradDot | Kronfluence | 177 (64) | 41.5 (16) | OOM | OOM |
| GradDot | LogIX | 65.8 (128) | 34.7 (32) | 10.4 (8) | OOM |
| K-FAC | dattri-LLM | **375** (128) | **92.2** (32) | **16.8** (8) | **5.9** (4) |
| K-FAC | LogIX | 61.0 (128) | 32.6 (32) | 9.7 (8) | OOM |
| K-FAC | Bergson / Kronfluence | 2.8 / 9.9 | 0.8 / OOM | OOM / OOM | OOM / OOM |
| EK-FAC | dattri-LLM | **337** (128) | **83.9** (32) | **16.1** (8) | **5.6** (4) |
| EK-FAC | LogIX | 49.9 (128) | 24.2 (32) | 6.9 (8) | OOM |
| EK-FAC | Bergson / Kronfluence | 2.9 / 8.3 | 0.5 / OOM | OOM / OOM | OOM / OOM |

在单张 B200（183 GB，fp32）上以轨迹留一重训练（TSLOO）为真值基准，对比不同库与方法的归因保真度（64 条验证查询的平均 Spearman 相关系数 $\rho$）与耗时 $t_{\text{attr}}$（表 2，OLMo-3-7B 通过未修改的 OLMo-core `fit()` 直接捕获）：

| 库与方法 | GPT-2 (124M) $\rho$ / 耗时 | Qwen2.5-1.5B $\rho$ / 耗时 | OLMo-3-7B $\rho$ / 耗时 |
|----------|----------------------------|----------------------------|-------------------------|
| dattri-LLM AdamW-inf. (full) | **0.845** / 1137 s | OOM | OOM |
| dattri-LLM AdamW-inf. ($k=8192$) | 0.762 / 28 s | **0.639** / 103 s | **0.633** / 170 s |
| dattri-LLM AdamW-inf. ($k=512$) | 0.680 / 10 s | 0.526 / 51 s | 0.437 / 73 s |
| dattri-LLM EK-FAC ($k_a=k_g=64$) | 0.699 / 15 s | 0.420 / 50 s | 0.303 / 126 s |
| dattri-LLM EK-FAC (full) | 0.664 / 17 s | 0.434 / 447 s | 0.402 / 3444 s |
| Bergson MAGIC | 0.833 / 1265 s | OOM | OOM |
| Bergson SOURCE | 0.773 / 846 s | 0.275 / 28026 s | 磁盘超限 |
| Bergson TrackStar | 0.523 / 34 s | 0.332 / 289 s | 0.374 / 368 s |
| Bergson EK-FAC | 0.681 / 171 s | 0.432 / 4560 s | OOM |

### 消融实验
汇总核心系统机制的消融与下游应用验证（路由消融在 Pythia-410M / A40 / fp32 上测得；无权重梯度捕获在 Pythia-410M / L40S 上测得；在线数据选择在 Llama-3.2-1B Alpaca→SAMSum 上取 3 组随机种子平均）：

| 实验项与配置 | 关键指标 | 说明 |
|--------------|----------|------|
| FLOP 感知路由（自适应） | 与最优固定路线最大差距 $\le 2.8\%$ | 在 $T \in [32, 2048]$ 全区间内显存均为最低或并列最低 |
| 固定物化路线（$32 \le T \le 512$） | 耗时长 16%–50%，$T=32$ 时显存 4.8× | 短序列下物化构造代价与峰值显存显著劣于因子化 |
| 固定因子化路线（$T=2048$） | 耗时长约 17% | 长序列下 $O(T^2)$ 词元对内积成为瓶颈 |
| 无权重梯度捕获（`invasive_linear_io`） | 提速 1.07×–1.19×，省显存至多 4.5 GB | 冻结检查点离线归因时跳过无用权重梯度计算 |
| 在线数据选择（全参 SFT，Layer-Wise Subset） | 测试困惑度 **5.11**（Full-Training 6.31） | 单步耗时 146 ms（标准训练 89 ms），比专用实现（154 ms）快约 5% |
| 在线数据选择（LoRA SFT，Layer-Wise Subset） | 测试困惑度 **4.87**（Full-Training 6.31） | 仅需层选择器限定适配器层，显著缓解源域过拟合 |

### 关键发现
- **全规模吞吐与显存优势**：跨模型与方法平均比各自最快的竞争库快 **3.2×**；在曲率类方法（K-FAC/EK-FAC）上，0.5B–32B 区间相对同样使用投影的 LogIX 仍平均快 **3.8×**（0.5B 最高 6.8×）。batch size=1 时，3B 规模下 dattri-LLM 的 K-FAC/EK-FAC 显存仅为 12.9 GB，约占 Kronfluence 的 17.5%–20.9%、Bergson 的 14.2%，并借助 FSDP 成为唯一能将三种方法全部跑通至 110B（聚合显存 476 GB）的库。
- **保真度—开销帕累托前沿**：在 GPT-2 上全维 AdamW-Influence 取得 0.845 的 Spearman 相关性（高于 MAGIC 的 0.833 且更省时）；在大模型上，10 组不相交随机掩码（$k=8192$）配合优化器预处理在 Qwen2.5-1.5B（$\rho=0.639$）和 OLMo-3-7B（$\rho=0.633$）上远超 TrackStar 与 EK-FAC，且将 $k$ 从 512 增至 8192 仅增加约 2–3× 耗时便换来显著相关性提升。
- **在线数据选择零侵入且零额外前向**：通过回调直接复用训练反向传播的因子，不仅完整复现了分层在线数据选择对 SAMSum 困惑度的大幅降低，还比原文专用训练代码减少了额外前向开销（146 ms vs. 154 ms）。

## 亮点与洞察
- **用代数等价的双表示换取无损加速**：与牺牲精度换速度的近似压缩不同，因子化与物化表示在数学上完全等价，把“选哪种表示”建模成按层、按算子的 FLOP 代价路由问题，既适应未投影宽层也适应投影后小维度矩阵，这一思路可直接迁移到差分隐私 SGD（DP-SGD）逐样本裁剪等同样依赖逐样本梯度的系统。
- **随机掩码打通了高维优化器预处理与压缩的矛盾**：AdamW 的逐坐标非线性缩放无法与常规随机投影交换顺序，作者巧妙地利用随机坐标掩码在保留坐标身份的同时直接从因子中稀疏汇聚对应条目，使 AdamW-Influence 得以低显存扩展到 7B 轨迹归因。
- **以 `with hm.collect():` 统一离线缓存与在线干预**：通过 autograd 钩子自推导步边界，把原本耦合在训练框架内部的梯度收集彻底解耦出来，使同一套代码既能给未修改的 OLMo/TRL/HF 训练过程打点缓存，也能通过回调实时改写梯度实现数据选择。

## 局限与展望
- **覆盖层类型与极大规模轨迹归因仍有边界**：非标准自定义层或未纳入规范因子化列表的算子会回退到批次级参数梯度钩子，无法享受逐样本因子化加速；此外，在单卡 183 GB 预算下，全维 AdamW-Influence 在 1.5B 及以上模型仍会显存溢出，大尺度轨迹归因仍依赖随机掩码近似。
- **路由代价模型基于理论 FLOP 而非硬件实测**：当前路由依据算术操作数估算开销，未显式建模不同 GPU 架构上的内存带宽、Tensor Core 利用率与通信重叠；虽然在 A40 上与最优固定路线差距不超过 2.8%，但在更复杂的异构集群或混合精度核函数下，引入轻量级硬件剖析校准可能进一步逼近最优。
- **缺少对长上下文与多节点通信瓶颈的系统评测**：吞吐主实验集中在 512 词元序列与单机 4 卡 H200，未来值得进一步验证 8K–128K 长上下文以及跨节点 FSDP / 张量并行（TP）下的梯度捕获与索引合并开销。

## 相关工作与启发
- **vs Kronfluence**: Kronfluence 专注 K-FAC/EK-FAC 影响函数并支持分布式与局部代价模型，但始终在查询侧构造完整梯度且不支持因子投影，因此在 14B 及以上模型出现 OOM；dattri-LLM 同时支持因子投影、双表示按算子路由与多种归因族，在 3B 曲率显存占用上仅为 Kronfluence 的约 18%–21%，并可扩展至 110B。
- **vs LogIX**: LogIX 通过给 HuggingFace/Lightning Trainer 打补丁来采集投影梯度，且仅支持 DDP 不支持 FSDP；dattri-LLM 无需修改训练器即可接入多种框架并支持 FSDP 分片，即使在相同投影维度与 batch size 下，K-FAC/EK-FAC 吞吐也平均高出 3.8 倍。
- **vs Bergson**: Bergson 支持梯度存储与 HuggingFace Trainer 回调记录，以及 MAGIC/SOURCE/TrackStar 等方法，但回调无法修改训练状态，且在曲率方法上显存与耗时开销大、部分轨迹方法与外部训练器（如 OLMo-core）不兼容；dattri-LLM 提供了可干预训练状态的回调接口与更高吞吐的曲率/优化器预处理实现。

## 评分
- 新颖性: ⭐⭐⭐⭐ 面向 LLM 尺度系统性地整合了双表示 FLOP 感知路由、因子侧优化器掩码预处理与非侵入式钩子捕获，工程抽象清晰。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 0.5B–110B 吞吐与显存扩展、三族模型的 TSLOO 反事实保真度基准、路由与捕获模式消融及在线数据选择端到端复现。
- 写作质量: ⭐⭐⭐⭐⭐ 架构层次、复杂度分析与对比实验组织严谨，附录对各类层展开、分布式边界和实验协议交代详尽。
- 价值: ⭐⭐⭐⭐⭐ 直接降低 70B–110B 级大模型的训练数据归因与在线数据选择门槛，对可解释性与数据中心 AI 研究具有很高的开源基础设施价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] LLM Circuit Analyses Are Consistent Across Training and Scale](../../AAAI2026/interpretability/llm_circuit_analyses_consistent_across_training_and_scale.md)
- [\[ICLR 2027\] LLM Priors and the Direction of Ignorance](llm_priors_and_the_direction_of_ignorance.md)
- [\[ICLR 2027\] Causal and Interpretable Structures in LLM Compositional Tasks](causal_and_interpretable_structures_in_llm_compositional_tasks.md)
- [\[ICLR 2027\] Interaction-Aware Influence Functions for Group Attribution](interaction-aware_influence_functions_for_group_attribution.md)
- [\[ICLR 2026\] Influence Dynamics and Stagewise Data Attribution](../../ICLR2026/interpretability/influence_dynamics_and_stagewise_data_attribution.md)

</div>

<!-- RELATED:END -->
