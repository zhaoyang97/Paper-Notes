---
title: >-
  [论文解读] LazyFlash: Forward-Dense, Backward-Sparse Attention for Accelerated Long-Context Fine-Tuning
description: >-
  [ICLR 2027][LLM效率][稀疏注意力] 本文提出前向稠密、反向稀疏的注意力机制 LazyFlash，在不改动标准稠密前向计算和推理部署的前提下，依据输出梯度范数与自适应梯度能量预算对反向传播中的 Query 分块进行无偏重要性采样并跳过零权分块加载，在长文本与长语音 LLM 微调中保持甚至略超稠密训练精度，同时实现最高 5.72× 的注意力反向加速和 1.66× 的端到端训练加速。
tags:
  - "ICLR 2027"
  - "LLM效率"
  - "稀疏注意力"
  - "长上下文微调"
  - "注意力机制"
  - "反向传播加速"
  - "重要性采样"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_efficiency/lazyflash_forward-dense_backward-sparse_attention_for_accelerated_long-context_f/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_efficiency/lazyflash_forward-dense_backward-sparse_attention_for_accelerated_long-context_f/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LazyFlash: Forward-Dense, Backward-Sparse Attention for Accelerated Long-Context Fine-Tuning

**会议**: ICLR 2027  
**arXiv**: [2610.31911](https://arxiv.org/abs/2610.31911)  
**OpenReview**: [https://openreview.net/forum?id=ZITt6ZPPu0](https://openreview.net/forum?id=ZITt6ZPPu0)  
**领域**: LLM 效率  
**关键词**: 稀疏注意力, 长上下文微调, FlashAttention, 反向传播加速, 重要性采样  
**网页版**: [https://papernotes.org/ICLR2027/llm_efficiency/lazyflash_forward-dense_backward-sparse_attention_for_accelerated_long-context_f/](https://papernotes.org/ICLR2027/llm_efficiency/lazyflash_forward-dense_backward-sparse_attention_for_accelerated_long-context_f/)  

## 一句话总结
本文提出前向稠密、反向稀疏的注意力机制 LazyFlash，在不改动标准稠密前向计算和推理部署的前提下，依据输出梯度范数与自适应梯度能量预算对反向传播中的 Query 分块进行无偏重要性采样并跳过零权分块加载，在长文本与长语音 LLM 微调中保持甚至略超稠密训练精度，同时实现最高 5.72× 的注意力反向加速和 1.66× 的端到端训练加速。

## 研究背景与动机
随着大语言模型和语音大模型的上下文窗口扩展至数万甚至数十万词元，标准全注意力的二次方计算复杂度已成为长上下文微调的首要瓶颈。尽管 FlashAttention 系列通过分块计算和在线 Softmax 消除了高带宽显存（HBM）的读写瓶颈，但并未减少二次方量级的浮点运算量，单纯依靠底层核函数工程优化的收益正日益趋近极限。另一方面，现有稀疏注意力研究几乎全部聚焦于前向或推理阶段：以 H2O、Quest、InfLLM 为代表的免训练方法只在解码时裁剪 KV 缓存，对训练毫无加速；而以 NSA、SeerAttention、DSA 和 MoBA 为代表的可训练稀疏方法要么需要从头预训练、要么仍需计算稠密注意力作为蒸馏目标，或因额外的块表示构造与 Top-$k$ 路由开销导致前向变慢、且在稠密推理时引入训练-推理不一致问题。

这一现状背后的核心矛盾在于：在长上下文训练中，注意力反向传播需要执行四次 $\mathcal{O}(n^2 d)$ 的矩阵乘，计算量约为前向（两次矩阵乘）的两倍，是真正的训练耗时大头；然而几乎所有稀疏注意力都在前向做文章，不仅被迫在计算注意力之前额外预测块重要性，还会改变模型本身的前向结构，使训练出的模型难以直接交由 vLLM 等成熟稠密推理引擎无缝部署。

本文从反向传播本身切入，注意到反向阶段开始时注意力输出梯度 $\mathrm{d}\mathbf{O}$ 已经就绪且在各 Query 分块间分布极度不均——尤其在监督微调（SFT）或长语音识别中，损失只覆盖部分词元，大量分块对参数梯度几乎没有贡献。**核心 idea：保持前向计算完全精确且稠密，仅在 FlashAttention 反向核中引入基于输出梯度范数的自适应预算分块筛选与无偏重要性采样，让被跳过的分块在加载前即被剔除，从而在不改变模型稠密推理形态的前提下将梯度稀疏性转化为真实的端到端训练加速。**

## 方法详解

### 整体框架
LazyFlash 旨在加速标准全注意力的长上下文微调，其整体流程呈现出清晰的前后非对称结构。前向传播完全沿用标准稠密 FlashAttention，确保产出模型与普通稠密模型在数值与结构上毫无二致；进入反向传播后，系统不再盲目遍历全部 Query-Key 分块，而是先通过紧凑的 CUDA 筛选管线读取已有的输出梯度 $\mathrm{d}\mathbf{O}$，依次完成分块梯度打分与自适应能量预算裁决、按梯度幅值进行无偏重要性采样，最后将生成的分块权重张量送入改造后的分块稀疏 FlashAttention 反向核，跳过零权分块的 HBM 读取与矩阵运算，并在累加时直接融合逆概率重加权。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入 Q, K, V"] --> B["精确稠密前向<br/>标准 FlashAttention"]
    B --> C["获取输出梯度 dO"]
    C --> D["梯度感知分块与自适应预算<br/>按 dO 范数打分并由 δ 决定跳过数"]
    D --> E["无偏重要性采样<br/>按梯度幅值采样并计算 1/q 权重"]
    E --> F["零加载分块稀疏反向核<br/>跳过零权块加载并融合重加权"]
    F --> G["输出无偏梯度 dQ, dK, dV"]
```

### 关键设计

**1. 梯度感知分块与自适应预算：零额外开销衡量块贡献并按分布动态定稀疏度**

前向稀疏注意力之所以常难以换来真实加速，一大原因是在真正算注意力前必须先花额外算力估计哪些块重要。LazyFlash 利用反向传播的天然特性化解了这一难题：反向公式中 $\mathrm{d}\mathbf{V} = \mathbf{P}^{\top}\mathrm{d}\mathbf{O}$、$\mathrm{d}\mathbf{P} = \mathrm{d}\mathbf{O}\mathbf{V}^{\top}$，随后经 Softmax 雅可比生成 $\mathrm{d}\mathbf{S}$ 再驱动 $\mathrm{d}\mathbf{Q}$ 和 $\mathrm{d}\mathbf{K}$，四个核心矩阵乘全部由输出梯度 $\mathrm{d}\mathbf{O}$ 驱动。因此，按反向核的分块粒度（每块 $B=128$ 个词元）将序列切分为 $M=\lceil n/B \rceil$ 个 Query 分块后，直接计算每个分块的 Frobenius 范数 $c_m = \|\mathrm{d}\mathbf{O}_m\|_F$ 即可零额外前向开销地刻画该块对所有参数梯度的贡献大小。

拿到各块得分后，若采用固定跳过比例，会因不同注意力头、不同层乃至不同训练步的梯度集中度差异极大而顾此失彼——在梯度平缓时丢掉关键信息，在梯度极度集中时又浪费加速空间。LazyFlash 改用单一相对超参数 $\delta$（梯度能量预算）约束可丢弃的平方梯度能量占比：将同一注意力头的块得分升序排列为 $c_{(1)} \le \cdots \le c_{(M)}$，可跳过的最大块数定义为

$$k^{\star}=\max\Big\{\,k\ :\ \sum_{i=1}^{k}c_{(i)}^{2}\ \leq\ \delta\sum_{m=1}^{M}c_{m}^{2}\,\Big\}$$

由于 $\delta$ 约束的是相对能量而非绝对范数阈值，稀疏率会自动贴合每个头、每条序列的梯度分布。在只对末尾助手回复或文本词元算损失的微调任务中，梯度高度集中在少数块，很小的 $\delta$ 就能跳过绝大部分分块（如 $\delta=0.1$ 时，保留块比例会随上下文从 8K 增至 32K 自动从 18% 降至 10%）。

**2. 无偏重要性采样：将梯度截断转化为低方差无偏估计**

如果直接按上一步得到的 $k^\star$ 硬性丢弃得分最低的分块（类似将线性层稀疏反向方法 meProp 直接搬到注意力块上），低梯度分块会在每一步被反复永久剔除，从而引入系统性梯度偏差并损害长上下文泛化能力。LazyFlash 将预算给出的目标保留块数 $M - k^\star$ 转化为期望约束，为每个分块分配与梯度范数成正比的保留概率 $q_m = \min(1, \lambda c_m)$，并通过二分查找求解缩放系数 $\lambda$ 使 $\sum_{m=1}^{M} q_m = M - k^\star$。

随后对每个分块独立执行伯努利采样 $z_m \sim \mathrm{Bernoulli}(q_m)$，被保留的块按 $1/q_m$ 重加权、被跳过的块置零，由此得到梯度估计

$$\hat{\mathbf{g}}=\sum_{m=1}^{M}\frac{z_{m}}{q_{m}}\,\mathbf{g}_{m}$$

由于 $\mathbb{E}[z_m]=q_m$，对任意 $\lambda>0$ 都有 $\mathbb{E}[\hat{\mathbf{g}}]=\mathbf{g}$，严格保持与稠密反向一致的无偏性。更重要的是，按梯度幅值成比例采样大幅压低了估计方差：高梯度块直接饱和在 $q_m=1$（永不丢弃也无需放大），随机性完全被限制在低梯度长尾区；而在长尾区内 $\|\mathbf{g}_m\|$ 与 $c_m$ 近似成正比，使得重加权后的单块幅值 $\|\mathbf{g}_m\|/q_m \approx 1/\lambda$ 有界，避免了均匀采样时大梯度块引发的剧烈方差震荡。

**3. 零加载分块稀疏反向核与变长支持：把算法稀疏兑现为真实墙钟加速**

稀疏算法要真正转化为墙钟速度提升，关键在于不让被跳过的块产生显存搬运或破坏 GPU 流水线。LazyFlash 基于 FlashAttention 2.5.2 实现了一套仅含三个 CUDA 核函数的轻量筛选管线：第一个核将 $\mathrm{d}\mathbf{O}$ 归约为各块能量，第二个核按 `(batch, head)` 执行能量预算裁决、二分求 $\lambda$ 与随机采样，第三个核将块权重广播到因果合法的 Key 分块上，生成形状为 `[B, H, M, N]` 的 FP32 权重张量。

改造后的反向核在遍历分块网格时仅迭代非零权重的活跃 Query 分块，并继续对下一个活跃块的 $\mathbf{Q}$ 和 $\mathrm{d}\mathbf{O}$ 做软件预取以维持稠密核的高效流水线；权重为零的分块仅消耗一次标量权重读取，彻底免除了分块数据的 HBM 加载与矩阵算力，同时 $1/q_m$ 重加权直接融合在核内累加阶段，无需额外遍历显存。为了同时兼容打包的变长序列（varlen）输入，LazyFlash 将每个子序列对齐填充到 $B=128$ 的整数倍并在反向结束后移除填充——填充行没有梯度、得分为零，因此会被自动跳过而不增加额外计算。

### 损失函数 / 训练策略
LazyFlash 不改变原有模型的损失函数或优化目标，仅以 $\delta$ 作为唯一新增超参数（所有实验分块大小均为 $128 \times 128$）。在长文本微调实验中，作者对 Qwen3-4B/8B/14B-Base 进行全参数微调，训练数据为 LongAlign-10k 与 ShareGPT 按 1:1 混合的指令集，仅在最后一轮助手回复上计算损失；采用 YaRN 将上下文扩展 4 倍至 65,536 词元，在 8 张 H200 GPU 上训练 2,500 步，全局批大小 32，AdamW 优化器（$\beta_1=0.9, \beta_2=0.95$，学习率 $10^{-5}$，60 步线性预热后线性衰减，梯度裁剪 1.0，bf16 + DeepSpeed ZeRO-2），默认 $\delta=0.1$。

在长语音识别（ASR）实验中，作者将 24 层 Conformer 编码器（8× 下采样）接入冻结主干的 Qwen3-8B，联合训练编码器、适配器及全部注意力与 MLP 线性层上的 LoRA（$r=320, \alpha=640$）；在 5 万小时、单条最长半小时的英文长语音上打包成 32,768 词元批次训练 10,000 步（全局批大小 16，学习率 $4\times 10^{-5}$，DeepSpeed ZeRO-1）。由于语音任务仅在文本位置计算损失、音频帧梯度高度稀疏，因此采用更大的预算 $\delta=0.4$。

## 实验关键数据

### 主实验
在长文本理解基准 LongBench-Pro（1,500 条中英双语样本，最长 256K 上下文）上，LazyFlash 在 Qwen3-4B/8B/14B 三个规模下均超越标准稠密 FlashAttention-2，且在 8B 规模下大幅领先稀疏注意力基线 MoBA（512 块大小，Top-4 路由）：

| 模型与方法 | Overall ↑ | En ↑ | Zh ↑ | Extreme ↑ | Hard ↑ | Moderate ↑ | Easy ↑ | Attn fwd (ms) | Attn bwd (ms) |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B-Base (Dense) | 24.79 | 23.33 | 26.26 | 22.32 | 18.56 | 15.92 | 36.11 | 534.4 | 1427.0 |
| Qwen3-4B-Base (LazyFlash) | **26.55** | **27.18** | 25.92 | **22.94** | **23.33** | **18.34** | **36.72** | 544.0 | **500.7** (2.85×) |
| Qwen3-8B-Base (无微调) | 19.70 | 19.35 | 19.78 | 19.39 | 16.89 | 13.98 | 24.67 | – | – |
| Qwen3-8B-Base (Dense) | 29.64 | 30.31 | 28.63 | 25.18 | 25.40 | 19.54 | **41.78** | **547.3** | 1429.8 |
| Qwen3-8B-Base (MoBA, 稀疏推理) | 24.48 | 24.73 | 24.23 | 20.04 | 21.71 | 15.36 | 35.65 | 700.3 | 710.2 |
| Qwen3-8B-Base (MoBA, 稠密推理) | 29.37 | 30.16 | 28.58 | **25.58** | 27.35 | 19.46 | 39.98 | 700.3 | 710.2 |
| Qwen3-8B-Base (LazyFlash) | **30.24** | **30.37** | **29.03** | 25.22 | **27.51** | **20.04** | 40.88 | 562.2 | **507.4** (2.82×) |
| Qwen3-14B-Base (Dense) | 31.17 | 31.05 | 31.29 | 26.42 | 28.59 | 22.38 | 42.33 | 759.7 | 1917.6 |
| Qwen3-14B-Base (LazyFlash) | **33.60** | **33.73** | **33.46** | **27.60** | **30.58** | **24.65** | **46.24** | 779.5 | **654.2** (2.93×) |

在 10 分钟英文长语音 ASR 测试集上，LazyFlash 同样全面优于稠密基线和稠密推理模式下的 MoBA（指标为实体错误率 EER 与词错误率 WER，越低越好）：

| 方法 | EER-meeting ↓ | EER-banking ↓ | EER-medical ↓ | EER AVG ↓ | WER-conv ↓ | WER-meeting ↓ | WER-dict ↓ | WER AVG ↓ | ALL AVG ↓ | Attn bwd (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| Dense attention | 28.43 | 8.72 | 7.25 | 14.80 | 21.53 | 19.61 | 11.42 | 17.52 | 16.16 | 1091.9 |
| MoBA (稠密推理) | 26.23 | 12.66 | 8.40 | 15.76 | 26.69 | 19.06 | 10.97 | 18.91 | 17.34 | 704.3 |
| LazyFlash ($\delta=0.4$) | **23.04** | **8.66** | **6.61** | **12.77** | **21.35** | **19.01** | **10.71** | **17.02** | **14.90** | **446.4** (2.45×) |

### 消融实验
在 Qwen3-8B-Base 的 LongBench-Pro 实验中，固定所有筛选策略使用相同 CUDA 核并将反向耗时调至约 507 ms，对比不同分块筛选规则的效果：

| 筛选规则 | Overall ↑ | En ↑ | Zh ↑ | Hard ↑ | Attn bwd (ms) | 说明 |
|---|---|---|---|---|---|---|
| Dense attention | 29.64 | 30.31 | 28.63 | 25.40 | 1429.8 | 质量参考基线 |
| Random | 21.18 | 21.56 | 20.81 | 16.03 | 523.8 | 随机丢块，几乎抹平微调收益 |
| Top-$k$（注意力质量） | 27.07 | 27.96 | 26.19 | 24.62 | 548.0 | 按前向注意力权重选块，仍落后 3.17 分 |
| Top-$k$（梯度范数 / meProp） | 28.45 | 29.84 | 27.07 | 25.20 | 508.0 | 固定比例且有偏，落后 1.79 分 |
| LazyFlash（完整方法） | **30.24** | **30.37** | **29.03** | **27.51** | **507.4** | 自适应预算 + 无偏采样，唯一追平并反超稠密 |

在长语音 ASR 上测试不同梯度能量预算 $\delta$ 的敏感性（数值越低越好）：

| 配置 | EER AVG ↓ | WER AVG ↓ | ALL AVG ↓ | 说明 |
|---|---|---|---|---|
| Dense attention | 14.80 | 17.52 | 16.16 | 稠密基线 |
| LazyFlash ($\delta=0.1$) | 14.68 | 17.08 | 15.88 | 双模态通用的稳健默认值 |
| LazyFlash ($\delta=0.3$) | 14.22 | 17.15 | 15.69 | 误差持续下降 |
| LazyFlash ($\delta=0.4$) | **12.77** | **17.02** | **14.90** | 语音任务最优配置 |
| LazyFlash ($\delta=0.5$) | – | – | – | 训练发散 |

### 关键发现
- **梯度范数信号、自适应预算与无偏采样三者缺一不可**：在相同反向算力下，随机丢块直接跌至 21.18（仅比未微调高 1.48 分）；用前向注意力权重选块只能到 27.07，说明“前向注意力权重高”并不等价于“对参数更新贡献大”；即使用相同的梯度范数信号做固定比例 Top-$k$（meProp 扩展），仍因固定稀疏率与确定性截断偏差落后 LazyFlash 1.79 分。
- **上下文越长，加速收益越大**：在真实 LongAlign 样本上测得的上下文扩展曲线显示，当序列长度从 8K 增至 16K 再到 32K 时，LazyFlash 的注意力反向加速比从 **2.77×** 跃升至 **3.97×** 和 **5.72×**，模型整体反向加速在 32K 时达 **2.26×**，端到端单步训练加速从 **1.20×** 提升至 **1.36×** 和 **1.66×**。这是因为长序列下注意力二次方开销占比更大，且同一 $\delta$ 下保留块比例从 18% 自动降到 10%。
- **跨规模稳定有效且在冗余模态下有额外正则化收益**：LazyFlash 在 4B/8B/14B 三个尺寸下共赢得 21 个细分指标中的 19 项（14B 上 7 项全胜，整体 +2.43 分）；在长语音 ASR 上 $\delta$ 可推至 0.4 且显著降低实体错误率（meeting EER 从 28.43 降至 23.04），作者推测跳过低梯度冗余声学块减少了噪声帧对参数更新的干扰。而在文本任务上 $\delta=0.3$ 时精度会跌至 22.32，因此 $\delta=0.1$ 是跨模态稳健默认值。
- **MoBA 的稀疏前向开销反而拖慢前向并损害推理**：MoBA 在 8B 文本微调中前向耗时达 700.3 ms（比稠密慢 28%），反向 710.2 ms 也比 LazyFlash 慢 1.40×；更关键的是，按设计执行稀疏推理时 LongBench-Pro 仅 24.48 分，被迫切回稠密推理才恢复到 29.37 分，失去了前向稀疏的初衷。

## 亮点与洞察
- **前向稠密、反向稀疏的非对称设计切中工业落地痛点**：跳过前向稀疏的复杂路由与训练-推理失配，只动占训练耗时大头的反向传播，让训练产物天然兼容 vLLM 等标准稠密推理栈，极大降低了部署门槛。
- **巧用反向入口现成的 $\mathrm{d}\mathbf{O}$ 范数作为零成本重要性信号**：前向稀疏注意力普遍困于“先估计重要性再算注意力”的先有鸡还是先有蛋开销，而反向传播天然自带 $\mathrm{d}\mathbf{O}$，一次轻量归约就能直接指导整块跳过，这种“利用反向已得信号做动态计算裁剪”的思路值得迁移到长序列 SSM/线性注意力或长视频 DiT 微调中。
- **用梯度能量预算替代固定跳过率并结合无偏重加权**：将经典随机优化中的样本级重要性采样迁移至 FlashAttention 的分块网格上，高梯度块饱和在 $q_m=1$ 免于方差扰动，长尾块按幅值采样保证无偏，概念极其干净且只有一个直观超参 $\delta$。

## 局限与展望
- **仅加速反向传播，前向成为总体加速比的天花板**：由于前向保持完全稠密，即使反向被无限压缩，注意力整体加速也受限于前向耗时（如 32K 下反向快 5.72×，但前向+反向合计为 2.56×，端到端为 1.66×）。
- **适用场景高度依赖梯度分布的稀疏性（主要针对 SFT/后训练）**：实验全部集中在仅对部分词元算损失的监督微调（助手回复或 ASR 文本词元）上；在所有词元均匀参与损失计算的从头预训练或继续预训练场景中，$\mathrm{d}\mathbf{O}$ 分布会平滑得多，相同 $\delta$ 下能跳过的分块比例与加速效果尚待验证。
- **预算 $\delta$ 的最优值随模态变化且存在发散边界**：文本在 $\delta=0.3$ 时明显掉点，语音在 $\delta=0.4$ 最优但 $\delta=0.5$ 直接发散，实际使用时若想榨干特定任务的加速潜力仍需试探 $\delta$，未来可探索基于梯度方差或训练步数的自适应 $\delta$ 调度。
- **仅在 Query 维分块稀疏，未联合利用 Key 维稀疏性**：当前权重矩阵将同一 Query 块的权重广播到所有因果合法的 Key 块，未来若能结合前向在线 Softmax 统计信息在反向同时裁剪无关 Key 分块，有望在更长上下文下进一步扩大加速比。

## 相关工作与启发
- **vs FlashAttention-2/3**: FlashAttention 系列通过分块与硬件异步优化减少 HBM 访存，但仍执行全部二次方浮点运算；LazyFlash 建立在 FlashAttention-2 之上，直接削减反向分块的计算量与显存流量，二者完全互补。
- **vs MoBA / NSA / SeerAttention / DSA**: 这些可训练稀疏注意力将稀疏性放在前向，要么需从头训练（NSA）、要么靠稠密蒸馏无法省训练算力（SeerAttention/DSA）、要么引入额外前向路由开销与稠密推理落差（MoBA）；LazyFlash 放弃前向稀疏以换取零推理改动和更高的反向实际加速。
- **vs meProp**: meProp 在线性层反向传播中按输出梯度幅度做确定性逐元素 Top-$k$ 截断，无法直接映射到分块执行的注意力核且引入系统性偏差；LazyFlash 在分块粒度上改用自适应梯度能量预算与无偏重要性采样，实验证明同算力下比注意力版 meProp 高出 1.79 分。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 打破稀疏注意力只盯前向的惯性，以“前向稠密、反向块稀疏 + 无偏重要性采样”优雅解决长上下文微调加速与推理兼容性矛盾。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖文本（4B/8B/14B）与长语音双模态、上下文扩展曲线及详尽的筛选规则与预算消融，但缺少预训练/全词元损失场景的验证。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、公式简洁、CUDA 实现细节与实验对照交代得非常扎实透明。
- 价值: ⭐⭐⭐⭐⭐ 单超参、零推理改动、可直接接入现有 FlashAttention 微调栈并带来 1.66× 端到端提速，工程实用价值极高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] CISA: Retrofitting Dense Attention Models with Chunk-Indexed Sparse Attention](cisa_retrofitting_dense_attention_models_with_chunk-indexed_sparse_attention.md)
- [\[ICLR 2027\] Scaling Parameter and Context in Attention: Native Sparse Attention from Mixture-of-Head](scaling_parameter_and_context_in_attention_native_sparse_attention_from_mixture-.md)
- [\[ICLR 2026\] Three Forward, One Backward: Memory-Efficient Full-Rank Fine-Tuning of Large Models via Extra Forward Passes](../../ICLR2026/llm_efficiency/three_forward_one_backward_memory-efficient_full-rank_fine-tuning_of_large_model.md)
- [\[ICLR 2027\] LiteTopK: Exploiting the Curse of Dimensionality for a Fused Indexer-TopK Kernel in Long-Context Sparse Attention](litetopk_exploiting_the_curse_of_dimensionality_for_a_fused_indexer-topk_kernel_.md)
- [\[ICLR 2027\] SAC: Disaggregated KV Cache System for Sparse Attention LLMs with CXL](sac_disaggregated_kv_cache_system_for_sparse_attention_llms_with_cxl.md)

</div>

<!-- RELATED:END -->
