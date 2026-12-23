---
title: >-
  [论文解读] On Trajectory-Aware Training for Masked Diffusion Language Models
description: >-
  [ICLR 2027][LLM 其他][掩码扩散语言模型] 本文提出轨迹感知训练框架 PUMBA，将渐进式解掩码、跨步连续隐状态传递与窗口内截断 BPTT 统一在同一训练范式中，在 TinyGSM 上以多词元并行解码追平同规模自回归模型，并在 LLaDA-8B 全画布与块扩散指令微调中显著前推性能-计算量（NFE）帕累托前沿。
tags:
  - "ICLR 2027"
  - "LLM 其他"
  - "掩码扩散语言模型"
  - "轨迹感知训练"
  - "渐进式解掩码"
  - "截断随时间反向传播"
  - "块扩散"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_nlp/on_trajectory-aware_training_for_masked_diffusion_language_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_nlp/on_trajectory-aware_training_for_masked_diffusion_language_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# On Trajectory-Aware Training for Masked Diffusion Language Models

**会议**: ICLR 2027  
**arXiv**: [2609.37974](https://arxiv.org/abs/2609.37974)  
**OpenReview**: [https://openreview.net/forum?id=QrfmwA02ec](https://openreview.net/forum?id=QrfmwA02ec)  
**领域**: LLM 其他  
**关键词**: 掩码扩散语言模型, 轨迹感知训练, 渐进式解掩码, 截断随时间反向传播, 块扩散  
**网页版**: [https://papernotes.org/ICLR2027/llm_nlp/on_trajectory-aware_training_for_masked_diffusion_language_models/](https://papernotes.org/ICLR2027/llm_nlp/on_trajectory-aware_training_for_masked_diffusion_language_models/)  

## 一句话总结
本文提出轨迹感知训练框架 PUMBA，将渐进式解掩码、跨步连续隐状态传递与窗口内截断 BPTT 统一在同一训练范式中，在 TinyGSM 上以多词元并行解码追平同规模自回归模型，并在 LLaDA-8B 全画布与块扩散指令微调中显著前推性能-计算量（NFE）帕累托前沿。

## 研究背景与动机
掩码扩散语言模型（Masked Diffusion Models, MDMs）通过迭代式并行解掩码生成文本，在 LLaDA、Dream、Fast-dLLM 等工作中已展现出良好的扩展潜力。然而，标准 MDM 的训练与推理存在两道根本性的鸿沟。第一道鸿沟是掩码分布偏移：训练阶段每步独立随机抽取掩码比例与掩码位置，但推理阶段由去噪器自身置信度与解掩码策略（如 top-$u$ 或 Fast-dLLM 置信度阈值策略）共同决定解码顺序，导致推理轨迹上的中间状态在训练中极少出现。第二道鸿沟是跨步信息断层：由于训练样本彼此独立，每一步去噪只能看到已提交的离散词元，完全无法访问上一步计算出的连续语义表征，更无法为后续解码步骤提前准备信息。

近期工作分别从不同角度尝试弥合这两道鸿沟，例如 PUMA 沿着策略诱导的轨迹做渐进式解掩码（Progressive Unmasking, PU），Loopholing 与 RCD 在步骤间传递连续状态，MetaState 与 Relay 尝试在多步上联合优化。但这些设计选择之间的交互机制尚不明确，且直接照搬到精细解码粒度会遭遇严重失效：若训练时像推理一样每步仅揭示极少量词元（小 $u$），同一序列会在批内滞留数十至上百步，引发局部过拟合与样本多样性崩塌，使验证损失急剧恶化；另一方面，若仅传递离散词元或在提交步骤上做离散梯度估计（如直通估计、Gumbel-Softmax 或 REINFORCE），要么因教师强制下提交位置固定导致跨步梯度为零，要么因错误提交不可逆而在学生强制下使上下文与目标矛盾。

本文的切入角度是将轨迹对齐、连续状态传递与多步信用分配纳入统一设计空间并系统剖析其耦合规律，再将结论扩展至 8B 规模的全参数监督微调（SFT）场景。**核心 idea：提出 PUMBA（Progressive UnMasking with Backpropagation Across steps），在适度放大单步揭示数 $u$ 以规避局部过拟合的同时，沿推理策略轨迹缓存连续隐状态并通过窗口大小为 $W$ 的截断 BPTT 联合优化多步损失，使每一步既预测当前词元又为后续步骤输出更有用的隐状态。**

## 方法详解

### 整体框架
PUMBA 将标准 MDM 对孤立随机掩码序列的单步训练，改造为沿推理策略轨迹展开的多步循环训练流程。对每条训练样本，模型从全掩码响应与零初始隐状态出发，在窗口大小为 $W$ 的连续步骤内交替执行前向去噪、策略选位、教师强制揭示与连续隐状态传递；窗口结束时对 $W$ 步损失取平均并执行一次参数更新，同时在窗口边界对隐状态执行停止梯度（stop-gradient）以实现截断 BPTT，直至整条响应完全揭示后再替换为新样本。在大规模指令微调中，PUMBA 采用「标准 MDM SFT → 4000 步 PUMBA Post-SFT」的两阶段配方，分别支持全画布双向扩散与块扩散两种注意力范式。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：提示词 + 全掩码响应<br/>初始隐状态 h = 0"] --> B["策略对齐的渐进式解掩码<br/>置信度阈值 τ + 至少揭示 u 个位置"]
    B --> C["跨步连续隐状态传递<br/>零初始化 LayerNorm 注入上步隐状态"]
    C --> D["窗口内截断 BPTT 联合优化<br/>累积 W 步归一化交叉熵并回传梯度"]
    D -->|未满 W 步且仍有掩码| B
    D -->|满 W 步：更新参数并截断 h 梯度| E["继续下一窗口或替换新样本"]
    E --> F["输出：轨迹感知去噪器<br/>支持低 NFE 并行解码"]
```

### 关键设计

**1. 策略对齐的渐进式解掩码：在规避局部过拟合的前提下缩小训练-推理掩码偏移**

若训练时直接采用与推理一致的小揭示数 $u$（如 $u=2$），每条序列会在批内连续滞留 $J \approx L/u$ 步，违背随机优化的样本独立性假设，导致模型在几十步内快速记忆当前批内样本并随后遗忘已揭示词元，验证完成损失反超标准 MDM。为定量刻画放大 $u$ 后是否仍能保持轨迹对齐，本文基于汉明距离核的最大均值差异定义了掩码偏移度（Mask Discrepancy）：

$$D_{\mathrm{mask}}(t) = \mathbb{E}_{\mathbf{x}_0}\bigl[\mathrm{MMD}_k^2(P_{\mathrm{train}}, P_{\mathrm{inf}})\bigr], \qquad k(\mathbf{m}, \mathbf{m}') = \exp\bigl(-d_H(\mathbf{m}, \mathbf{m}') / \sigma\bigr)$$

实验表明，即便训练时的有效 $u$ 远大于推理时的 $u=2$，渐进式解掩码依然能将全噪声区间的 $D_{\mathrm{mask}}(t)$ 压低至远低于标准 MDM 的水平。同时，为适应大规模指令数据中响应长度差异悬殊（第 10 百分位 14 词元至第 90 百分位 778 词元）的问题，本文摒弃了 PUMA 依赖固定总阶段数 $K$ 的按比例揭示调度，改为与 Fast-dLLM 推理规则一致的「置信度阈值 + 最小揭示数」策略：每条轨迹从全掩码开始，每步提交所有置信度超过 $\tau=0.9$ 的掩码位置，并按置信度补足至至少 $u$ 个位置；揭示位置始终采用真实词元（教师强制），避免不可逆的错误采样破坏后续目标一致性。

**2. 跨步连续隐状态传递：以零额外前向开销跨过离散提交壁垒**

在纯渐进式解掩码中，每步只向下一步传递已提交的离散词元，去噪器对未提交位置形成的概率分布与候选语义在采样坍缩时全部丢失。本文沿用 Loopholing 的紧凑设计，将去噪器输出投影之前的最后一层隐状态 $h_j \in \mathbb{R}^{L \times d}$ 作为连续进位（carry）缓存下来，经由一个权重和偏置均初始化为零的 LayerNorm 层加到下一步的词元嵌入上，使增强去噪器满足 $(f_\theta(\cdot \mid \mathbf{x}_{t_j}, h_j), h_{j+1}) = f_{\mathrm{carry}}(\mathbf{x}_{t_j}, h_j)$。

这一设计相比传统方案有两个关键优势。第一，由于零初始化 LayerNorm 在训练初期输出为零，模型从标准预训练或 SFT 检查点平滑起步，且在 PU 轨迹上直接复用上一步已计算出的隐状态，省去了 Loopholing 为构造自条件上下文所需的额外前向传播（原需约 30% 额外训练时间）。第二，进位隐状态由模型自身在上一步生成，天然携带了不完美预测的连续信号，在不破坏教师强制词元一致性的前提下起到「弱学生强制」作用，受控实验证明其远优于直通估计、Gumbel-Softmax 与 REINFORCE 等离散梯度桥接器。

**3. 窗口内截断 BPTT 联合优化：将信用分配延伸至跨步隐状态并降低近似误差**

当窗口大小 $W=1$ 时，模型仅学会利用接收到的隐状态，却没有梯度信号教它为下一步生成更有用的隐状态。PUMBA 在每个优化器更新步内沿同一轨迹连续展开 $W$ 步，累加各步的掩码交叉熵损失并在窗口内通过隐状态反向传播梯度，仅在窗口边界执行 $h \leftarrow \mathrm{sg}[h]$ 截断梯度流，从而让第 $j+r$ 步的损失能够直接优化最多前 $W-1$ 步的隐状态生成。

从理论上，本文在收缩进位假设与 Polyak-Łojasiewicz（PL）条件下证明了截断梯度驻点 $\theta_W$ 对应的采样器分布 $p_{\theta_W}$ 与最优可达分布之间的 KL 散度上界随窗口 $W$ 增大单调收缩，并在覆盖完整轨迹（$W=J$）时归零：

$$\mathrm{KL}(p^\star \| p_{\theta_W}) - \inf_\theta \mathrm{KL}(p^\star \| p_\theta) \le C \Bigl(\frac{J}{W} - 1\Bigr)^2$$

这一界限在理论上解释了为何增大 $W$ 能持续提升生成质量，并在 TinyGSM 与 LLaDA-8B 实验中得到了直接印证。

### 损失函数 / 训练策略
PUMBA 沿用标准 MDM 的按掩码比例归一化交叉熵损失，对窗口内每步计算 $\ell(\mathbf{x}_0, \mathbf{x}_{t_j}, h_j) = w(t_j) \sum_{i \in \mathcal{M}(\mathbf{x}_{t_j})} -\log f_\theta^i(x_0^i \mid \mathbf{x}_{t_j}, h_j)$，并将窗口内 $W$ 步损失取平均以保持更新尺度与 $W$ 无关。在 LLaDA-8B 实验中，权重 $1/t$ 采用 min-SNR 风格截断为 $\min(1/t, 5)$ 并辅以权重 $10^{-5}$ 的 $z$-loss；提示词始终不掩码，全画布模式下仅响应及首个 EOS 计入损失（避免全画布填充 EOS 引发短回复坍缩），块扩散模式下采用块大小 32 的向量化并行训练，各块同步推进且每块轨迹最多持续 $\lceil 32/u \rceil$ 步。

在 LLaDA-8B 两阶段训练中，第一阶段在约 215 万条 Dolci-Instruct-SFT 数据（4096 上下文画布）上执行标准 MDM SFT（全画布 1.5 epoch / 25k 步，块扩散 6 epoch / 100k 步，峰值学习率 $5\times 10^{-6}$）；第二阶段 Post-SFT 仅需 4000 步（峰值学习率 $2.5\times 10^{-6}$，200 步预热后余弦衰减至 0，全局批大小 128，隐状态以 fp32 缓存且不使用 carry dropout）即可带来显著收益。

## 实验关键数据

### 主实验
在受控实验（125M 双向 Transformer，TinyGSM 训练 20 epoch，GSM8K 零样本、$u=2$ 贪婪解码）中，渐进式解掩码、连续隐状态传递与窗口截断 BPTT 三项设计逐级叠加，最终在每步揭示 2 个词元的并行解码下追平同规模自回归（AR）模型的最佳检查点，且在匹配前向/反向计算量下大幅领先多训练 $2\times$ 与 $8\times$ epoch 的 MDM 基线。

| 模型配置（TinyGSM → GSM8K, $u=2$） | 前向/反向预算 | GSM8K 准确率 (%) | 相对标准 MDM 提升 |
|---|---|---|---|
| AR（同规模 125M 最佳检查点） | 1× | 55.3 | +20.5 |
| MDM（标准随机掩码） | 1× (20 epochs) | 34.8 ± 2.5 | — |
| MDM ×2 epochs | 2× (40 epochs) | 42.6 | +7.8 |
| MDM ×8 epochs | 8× (160 epochs) | 43.6 | +8.8 |
| PU（仅渐进式解掩码） | 1× | 40.2 ± 0.3 | +5.4 |
| PU + Carry ($W=1$) | 1× | 44.4 | +9.6 |
| PU + Carry ($W=2$) | 2× | 48.7 | +13.9 |
| PU + Carry ($W=4$) | 4× | 52.6 | +17.8 |
| **PUMBA: PU + Carry ($W=8$)** | 8× | **55.6** | **+20.8** |

在 LLaDA-8B 大规模 Post-SFT 实验（Dolci-Instruct-SFT，Fast-dLLM 块大小 32 解码，指标为 IFEval 0-shot、GSM8K 8-shot、MBPP 3-shot 三项均值）中，仅 4000 步 PUMBA Post-SFT 在全画布与块扩散下均明显超越继续训练 MDM 或翻倍 SFT 预算的基线。

| LLaDA-8B 设置与配置 | 训练预算（Post-SFT 步数 / 耗时） | 最佳综合得分 (%) | 相对出发 SFT 提升 | 同分下 NFE 节省 |
|---|---|---|---|---|
| 全画布 SFT 1.5 epochs（出发点） | 25k SFT (9.4 h, 64 H100) | 60.9 | — | — |
| 全画布 SFT 3 epochs（翻倍预算） | 50k SFT | 61.6 | +0.7 | 基线 |
| 全画布 Post-SFT MDM | +4k (1.7 h) | 61.2 | +0.3 | — |
| 全画布 PU ($u=32$) | +4k (1.8 h) | 62.8 | +1.9 | — |
| **全画布 PUMBA ($u=32, W=8$)** | +4k (14.4 h) | **63.5** | **+2.6** | **最多减少 22%（对比 3-epoch SFT）** |
| 块扩散 SFT 6 epochs（出发点） | 100k SFT (48.6 h, 64 B200) | 61.4 | — | — |
| 块扩散 Post-SFT MDM | +4k (3.1 h) | 62.0 | +0.7 | 基线 |
| 块扩散 PU ($u=16$) | +4k (3.0 h) | 62.1 | +0.8 | — |
| 块扩散 PUMBA ($u=16, W=2$) | +4k (5.6 h) | 63.6 | +2.2 | **减少 26%（对比 Post-SFT MDM）** |
| **块扩散 PUMBA ($u=4, W=2$)** | +4k | **63.8** | **+2.5** | — |

### 消融实验
在 TinyGSM（$W=2$，固定初始 PUMA 调度）上对比连续隐状态传递与三种离散梯度桥接器，连续进位表现出决定性优势；同时对不同训练 $u$ 的局部过拟合诊断定量揭示了样本复用与验证损失恶化之间的直接关系。

| 消融维度与配置 | 关键指标 | 说明 |
|---|---|---|
| 跨步通道：PU + REINFORCE ($W=2$) | GSM8K 峰值 41.2% | 得分函数梯度方差大，收益有限 |
| 跨步通道：PU + Gumbel-Softmax ($W=2$) | GSM8K 峰值 42.4% | 连续松弛未超越无进位双步监督 |
| 跨步通道：PU + Straight-Through ($W=2$) | GSM8K 峰值 44.7% | 离散直通估计明显弱于连续隐状态 |
| **跨步通道：PU + Carry ($W=2$)** | **GSM8K 峰值 51.2%** | 连续隐状态跨过离散提交壁垒，领先次优 +6.5% |
| 小 $u$ 诊断：PU, $u=2$ ($J=231$, 3.6k 独立样本) | 验证完成损失 6.92 | 局部过拟合严重，训练损失降至 0.07 但验证远差于 MDM |
| 小 $u$ 诊断：PU, $u=8$ ($J=57$, 13.7k 独立样本) | 验证完成损失 5.72 | 仍明显劣于 MDM（4.72） |
| 小 $u$ 诊断：PU, $u=64$ ($J=7$, 110k 独立样本) | 验证完成损失 4.37 | 过拟合消退，验证损失优于 MDM（4.72） |
| 小 $u$ 诊断：标准 MDM (768k 独立样本) | 验证完成损失 4.72 | 无样本复用但缺乏轨迹对齐 |

### 关键发现
- **三大组件严格叠加，连续进位 + BPTT 贡献最大**：在 TinyGSM 上，单加 PU 提升 +5.4%，加无梯度进位（$W=1$）再增 +4.2%，开启 BPTT 并把 $W$ 从 2 扩到 8 又额外带来 +11.2%，且同等前向/反向步数下 MDM ×8 仅达 43.6%，说明收益来自跨步信用分配而非单纯增加算力。
- **小 $u$ 崩塌的根因是样本复用引发的局部过拟合**：在 LLaDA-8B 全画布训练中，$u=1$ 仅访问标准 MDM 0.6% 的独立样本，导致模型在批内快速过拟合并在 $u \le 2$ 时综合得分跌破 66 分（$u=4$ 仅 47.6 分）；而训练期置信度阈值 $\tau_{\mathrm{train}}=0.9$ 能提前提交高置信词元、缩短轨迹，在 $u=4$ 时提升 13.2–13.8 分，在 $u=8$ 时提升 2.4–5.4 分。
- **块扩散天然缓解局部过拟合**：由于 32 词元块并行推进，块扩散将单条序列的批内滞留步数从 $L/u$ 压缩至最多 $\lceil 32/u \rceil$ 步，在 $u=32$ 时样本多样性已达 100%，因此在块扩散下即使 $u=4$ 也不会发生全画布式的训练崩塌，且 $u=4, W=2$ 取得全场最高综合分 63.8%。
- **学生强制在不可逆解掩码下全面失效**：在 TinyGSM 上尝试计划采样（scheduled sampling）后，只要真实词元比例均值 $\bar{\varepsilon} < 0.9$ 准确率就跌破 MDM 基线（34.3%），$\bar{\varepsilon}=0.24$ 时跌至 13.7%，印证了不可逆错误提交会制造上下文-目标矛盾，而连续进位是更稳健的弱学生强制替代方案。

## 亮点与洞察
- **用「轨迹缓存 + 零初始化 LayerNorm」消除自条件开销**：在渐进式解掩码中上一步本就存在，直接缓存上一步隐状态省去了 Loopholing 约 30% 的额外前向计算，同时零初始化保证了从已有 SFT 权重平滑接入。这一思路可直接迁移到任何多步迭代生成模型（如图像/视频掩码扩散或迭代精修解码器）的后训练阶段。
- **定量解剖「对齐-可学习性」权衡**：论文没有停留在启发式调参，而是通过插入验证序列追踪完成损失曲线与 $D_{\mathrm{mask}}(t)$ 指标，清晰揭示了「小 $u$ 导致批内记忆-遗忘循环，大 $u$ 退化为粗粒度随机掩码」的双重边界，为扩散语言模型的轨迹训练提供了可复用的诊断范式。
- **高性价比的 Post-SFT 范式**：在常规 MDM SFT 趋于饱和（翻倍预算仅涨 0.7 分）后，仅用 4000 步 PUMBA Post-SFT 即可获得超过三倍的分数增益，并将推理 NFE 压缩 22%–26%，使额外的后训练成本在推理部署中被迅速摊销。

## 局限与展望
- **作者承认的局限**：局部过拟合仍限制训练 $u$ 远大于推理 $u$，如何在小 $u$ 下维持样本与噪声多样性而不引入高昂的轨迹池显存开销尚未彻底解决；当前仅针对置信度解掩码策略与教师强制轨迹验证，尚未扩展至可重掩码（remasking）的学生强制或熵/规划器引导的策略；此外，BPTT 显存与计算量随窗口 $W$ 线性增长，采用梯度检查点、选择性梯度传播或自适应窗口是后续工程优化方向。
- **分析与方法本身的局限**：定理 1 的 KL 散度上界建立在训练与推理共享相同揭示规则及 PL 条件的理想设定上，并未直接覆盖「大 $u$ 训练、小 $u$ 推理」的实际错配情形；同时，LLaDA-8B 上窗口大小 $W$ 对得分的提升并非严格单调（如全画布 $u=32$ 时 $W=2$ 略低于 $W=1$，块扩散 $u=4$ 时 $W=2$ 优于 $W=4, 8$），说明超参组合在 8B 规模下仍需进一步理解。
- **改进方向**：结合支持回退修改的重掩码机制以解锁真正的在策略学生强制训练；用固定容量的紧凑工作记忆替代全序列 $L \times d$ 隐状态缓存以降低长上下文显存占用；探索结合动态轨迹池与重加权损失（如 $\mathcal{L}_{PU+}$）的轻量级稳定化方案。

## 相关工作与启发
- **vs PUMA (Kim et al., 2026)**：PUMA 提出沿推理策略的渐进式解掩码与按阶段数 $K$ 退火的调度，但未在步骤间传递连续状态也未做跨步梯度优化；PUMBA 在其基础上引入连续隐状态进位与截断 BPTT，改用适配变长响应的 $(u, \tau)$ 阈值规则，并首次在 8B 全参数通用指令微调上揭示了小 $u$ 局部过拟合的机理。
- **vs Loopholing (Jo et al., 2026) / RCD (Hu et al., 2026)**：二者均通过跨步传递连续表征突破「采样壁垒」，但训练时仍基于随机掩码并通过额外自条件前向或冻结参考模型构造上步状态，且不沿轨迹回传梯度；PUMBA 直接复用轨迹前驱的隐状态消除额外前向开销，并用窗口 BPTT 显式优化隐状态的长期效用。
- **vs MetaState (Xia et al., 2026) / Relay (Rozonoyer et al., 2026)**：MetaState 在冻结骨干外挂载固定容量工作记忆但沿随机揭示顺序展开；并发工作 Relay 同样结合策略轨迹与截断 BPTT，但实验固定在 $W=2$ 且集中于 1.5B 代码/数学微调；PUMBA 系统绘制了 8B 规模下全画布与块扩散在 $(u, W)$ 二维空间中的性能-NFE 前沿，并给出了截断误差的理论界与局部过拟合的机制分析。

## 评分
- 新颖性: ⭐⭐⭐⭐ 有效统一渐进式解掩码、连续隐状态进位与截断 BPTT，但单个组件均有近期前作铺垫，核心增量在于系统化整合、理论分析与小 $u$ 过拟合机制剖析。
- 实验充分度: ⭐⭐⭐⭐⭐ 从 125M 受控消融（离散桥接器、学生强制、掩码偏移度、插入序列诊断）一路打通到 LLaDA-8B 全参数全画布与块扩散 SFT，基线与算力控制极其严谨。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑清晰克制，对理论假设边界、非单调实验现象及失败案例均坦诚交代，附录细节详尽可复现。
- 价值: ⭐⭐⭐⭐⭐ 为扩散大语言模型的指令后训练提供了一套即插即用、仅需 4000 步即可同步提质降 NFE 的实用配方，对后续轨迹感知训练研究指导意义强。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Planner Aware Path Learning in Diffusion Language Models Training](../../ICLR2026/llm_nlp/planner_aware_path_learning_in_diffusion_language_models_training.md)
- [\[ICLR 2027\] Clock Diffusion: Efficient Semi-Autoregressive Continuous Diffusion Language Models](clock_diffusion_efficient_semi-autoregressive_continuous_diffusion_language_mode.md)
- [\[ICLR 2027\] Learned Relay Representations for Forward-Thinking Discrete Diffusion Models](learned_relay_representations_for_forward-thinking_discrete_diffusion_models.md)
- [\[ICLR 2027\] Fine-Tuning Diffusion Language Models with Context Selection and Target Weighting](fine-tuning_diffusion_language_models_with_context_selection_and_target_weightin.md)
- [\[ICLR 2027\] Self-Conditioned Flow Map Language Models via Fixed-Point Flows](self-conditioned_flow_map_language_models_via_fixed-point_flows.md)

</div>

<!-- RELATED:END -->
