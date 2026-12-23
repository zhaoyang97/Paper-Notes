---
title: >-
  [论文解读] Explore Broadly, Reason Sharply: Push Small Models Toward the Frontier via Sampling
description: >-
  [ICLR 2027][Reasoning][幂次锐化采样] 本文提出 Parallel Power Tempering（PPT），通过在不同幂次锐化层级上并行运行多个交互副本、消除既有幂次采样器的截断偏差并借助零前向开销的邻近副本交换实现跨温度传输，使冻结的小参数模型在不做强化学习微调、不依赖外部奖励的情况下，在数学、科学与代码推理任务上超越 GRPO，并在 Qwen3.5-9B 上逼近甚至匹敌前沿大模型。
tags:
  - "ICLR 2027"
  - "Reasoning"
  - "幂次锐化采样"
  - "并行回火"
  - "测试时计算"
  - "推理时推理增强"
  - "马尔可夫链蒙特卡洛"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_reasoning/explore_broadly_reason_sharply_push_small_models_toward_the_frontier_via_samplin/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_reasoning/explore_broadly_reason_sharply_push_small_models_toward_the_frontier_via_samplin/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Explore Broadly, Reason Sharply: Push Small Models Toward the Frontier via Sampling

**会议**: ICLR 2027  
**arXiv**: [2609.38104](https://arxiv.org/abs/2609.38104)  
**OpenReview**: [https://openreview.net/forum?id=SkFyGhpyIr](https://openreview.net/forum?id=SkFyGhpyIr)  
**领域**: Reasoning  
**关键词**: 幂次锐化采样, 并行回火, 测试时计算, 推理时推理增强, 马尔可夫链蒙特卡洛  
**网页版**: [https://papernotes.org/ICLR2027/llm_reasoning/explore_broadly_reason_sharply_push_small_models_toward_the_frontier_via_samplin/](https://papernotes.org/ICLR2027/llm_reasoning/explore_broadly_reason_sharply_push_small_models_toward_the_frontier_via_samplin/)  

## 一句话总结
本文提出 Parallel Power Tempering（PPT），通过在不同幂次锐化层级上并行运行多个交互副本、消除既有幂次采样器的截断偏差并借助零前向开销的邻近副本交换实现跨温度传输，使冻结的小参数模型在不做强化学习微调、不依赖外部奖励的情况下，在数学、科学与代码推理任务上超越 GRPO，并在 Qwen3.5-9B 上逼近甚至匹敌前沿大模型。

## 研究背景与动机
近年来，以 GRPO 为代表的强化学习（RL）后训练已成为提升大语言模型推理能力的主流方案，在数学与代码等具备自动验证器的领域尤为有效。然而，RL 后训练不仅依赖可靠的外部验证器或奖励模型，还需要昂贵的梯度参数更新；在开放式科学推演、长程规划等缺乏自动奖励的场景中难以落地，且针对窄域奖励的优化还容易损害模型原有能力，引发“锯齿状”泛化退化。为了绕开训练开销与奖励依赖，近期研究提出在推理时直接从基座模型的序列级幂次锐化分布 $\pi_\alpha(\mathbf{x}) \propto p_0(\mathbf{x})^\alpha$（$\alpha > 1$）中采样（如 Power Sampling 与 PowerSMC），利用模型内部本就潜藏的推理轨迹，在不更新权重的前提下显著提升推理表现。

尽管序列级幂次采样避免了单步降温解码的短视缺陷，但它面临一个根本性的探索-利用矛盾：当幂次 $\alpha$ 较高时，目标分布高度集中于高似然模式，单链 Metropolis–Hastings（MH）采样器极易陷入局部看似合理却实际错误的推理路径，难以跨越概率势垒切换到其他解题思路；反过来，若降低 $\alpha$ 使分布更平坦，采样器虽然能广泛探索不同推理轨迹，却会生成松散、噪声偏多的回答，不适合直接作为最终输出。此外，既有基于早停实现的幂次采样器在局部后缀重采样时仅生成并打分至当前序列长度，导致缩短序列的转移无法逆向拉长，引入了破坏真实目标分布的单向截断偏差。

本文的切入角度是将统计物理与多峰 MCMC 中经典的并行回火（Parallel Tempering / 副本交换）引入序列级幂次采样，让探索与利用由不同温度的副本分工完成而非强塞给单一超参数。**核心 idea：构建由低到高排列的等接收率幂次阶梯，在固定时间域上并行运行多个共享视野的副本，通过局部后缀 MH 细化与仅依赖缓存对数概率的有序邻近交换，将低幂次副本发现的多样优质推理轨迹无损输送至高幂次输出链。**

## 方法详解

### 整体框架
PPT 将目标生成长度 $T$ 划分为 $M = \lceil T/B \rceil$ 个渐进阶段（第 $m$ 阶段视野为 $T_m = \min\{mB, T\}$），在每个阶段内并行维护 $K$ 个处于不同锐化幂次 $1 \le \alpha_1 < \dots < \alpha_K$ 的副本，联合目标为各阶梯边缘幂次分布的乘积 $\Pi_m(\mathbf{X}) = \prod_{k=1}^{K} \pi_{\alpha_k, T_m}(\mathbf{x}^{(k)})$。每个阶段先对尚未终止的副本做一轮长度为 $B$ 的块扩展，再交替执行若干轮「固定视野局部 MH 细化」与「有序邻近副本交换」；最终阶段结束后，直接返回预设最锐利输出阶梯 $k^\star$（通常为 $K$）的序列作为唯一答案。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入 Prompt 与<br/>等接收率幂次阶梯构造"] --> B["渐进块扩展<br/>各活跃副本按温度 1/α_k 续写至 T_m"]
    B --> C["固定视野局部细化<br/>EOS 后确定性填充 ⊥<br/>全视野均匀重启并做 MH 接受"]
    C --> D["有序邻近副本交换<br/>按 k=1..K-1 用缓存 log p_0<br/>零前向开销逐对交换"]
    D -->|未达阶段内循环上限| C
    D -->|进入下一阶段 m+1| B
    D -->|完成全部 M 阶段| E["输出最锐利阶梯 k* 的完整轨迹"]
```

### 关键设计

**1. 固定视野局部细化：消除单向截断偏差并保持完整探索带宽**

此前早停实现的 Power Sampling 在做后缀重采样时，仅把候选序列生成并评估到当前已实现的长度，导致当一个较短的早停候选被接受后，后续重启无法再把它拉长回原来的长度。这种正向概率大于零而逆向概率为零的不对称性破坏了细致平衡，造成概率质量单向流向短序列；作者证明在存在一致缩短概率的条件下，该偏差会带来不可消除的渐近总变差（TV）误差下界，而且并行回火本身无法修复这一结构性缺陷——一旦短记录被交换到低幂次探索链，其可用生成预算也会被永久锁死。

为彻底消除该偏差，PPT 引入确定性的终止后填充符 $\bot$，将所有副本在第 $m$ 阶段统一嵌入到共同的固定视野状态空间 $\mathcal{S}_{T_m}$ 中：一旦模型吐出 EOS，剩余位置全部以概率 1 填充 $\bot$，使序列对数概率与正向/逆向提议概率都在相同长度 $T_m$ 上定义。局部 MH 细化时，重启位置 $r$ 从整个 $\{1, \dots, T_m\}$ 中与状态无关地均匀抽取；若 $r$ 落在 EOS 之前，后缀将按 token 级幂次提议 $g_{\alpha_k}$（即温度 $1/\alpha_k$ 采样）重新生成直至 EOS 或 $T_m$，从而允许把过早出现的 EOS 抹掉并拉长推理链，也能把未终止的冗长序列改写为正常收尾。由于前缀与基础幂次项在 MH 接受比中相互抵消，实际只需累加重启点之后的 token 级归一化常数差值即可完成校验：

$$\log R_{m,k,r}^{\mathrm{loc}}(\mathbf{x}, \mathbf{y}) = \sum_{t=r}^{T_m} \left[\log z_{\alpha_k, t}(\mathbf{x}_0, \mathbf{y}_{<t}) - \log z_{\alpha_k, t}(\mathbf{x}_0, \mathbf{x}_{<t})\right]$$

这一构造既恢复了局部转移核对真实序列级幂次分布 $\pi_{\alpha_k, T_m}$ 的严格不变性，又让所有阶梯副本始终拥有同等的探索长度预算。

**2. 有序邻近副本交换：以零额外模型前向实现跨温度轨迹传输**

单链在高幂次下之所以难以跳出错误局部极值，是因为局部后缀重采样需要跨越低概率鸿沟才能切换到另一条解题路径。PPT 在每轮同步局部细化后，对相邻阶梯 $(k, k+1)$ 执行跨副本状态交换，让平坦的低幂次副本负责大范围探索不同思路，再把高似然候选轨迹“传送”给高幂次副本继续精炼。由于所有副本在阶段 $m$ 共享同一视野 $T_m$ 且目标均为基座分布的幂次 $\pi_k \propto p_0^{\alpha_k}$，配分函数在 MH 交换接受率中完全消去，接受概率仅取决于两个副本在基座模型下的完整序列对数概率之差：

$$A^{\mathrm{swap}} = \min\!\left\{1, \exp\!\left[(\alpha_{k+1} - \alpha_k)\left(\log p_0(\mathbf{x}^{(k)}) - \log p_0(\mathbf{x}^{(k+1)})\right)\right]\right\}$$

因为每个 token 的基座对数概率 $\log p_0(x_t \mid \mathbf{x}_0, \mathbf{x}_{<t})$ 在生成时就已缓存，交换操作不需要任何额外的模型前向推理，只需交换记录句柄与 KV cache 指针，实测交换耗时仅占总推理时间的 0.1%。在通信调度上，PPT 采用从 $k=1$ 到 $K-1$ 依次立即提交的有序邻近扫描（ADJ），而非经典大规模并行回火常用的偶奇交替匹配（DEO）。理论分析表明，在等接受率假设下 ADJ 的单次往返期望迭代数仅为 DEO 的一半，且允许优质轨迹在单轮扫描内连续跨越多级阶梯；在本文副本数较小（$K \in [3, 6]$）且瓶颈在局部细化的场景下，ADJ 的探索效率显著优于 DEO。

**3. 等接收率幂次阶梯构造与批量并行执行：兼顾传输通畅性与推理吞吐**

并行回火的混合速度高度依赖阶梯间距：相邻幂次隔得太远会导致交换接受率趋近于零、将阶梯割裂成互不通信的孤岛；隔得太近又会浪费副本预算而无法提供足够探索宽度。PPT 依据等接收率原则 $\mathcal{A}_1 = \mathcal{A}_2 = \dots = \mathcal{A}_{K-1}$ 设计阶梯以最大化最弱通信链路：当序列对数似然的离散度近似按 $1/\alpha$ 缩放时，等接收率条件自然退化为等比几何阶梯 $\alpha_k = \alpha_1 (\alpha_K / \alpha_1)^{(k-1)/(K-1)}$；实践中作者以几何阶梯初始化，再根据实测邻近接受率微调中间幂次。

工程实现上，若串行跑 $K$ 条链会带来 $K$ 倍延迟；PPT 借助支持分页注意力的推理引擎（vLLM）将所有副本的块扩展与变长后缀重采样请求连续批处理（continuous batching）并复用前缀 KV cache，每个副本各自保留对应的提议温度 $\tau_k = 1/\alpha_k$。这使 Qwen3-8B 上 $K=4$ 副本的局部更新墙钟时间仅约为单链的 1.03 倍（Qwen3.5-9B 上 $K=3$ 为 1.72 倍），以显存换时间，且完全不改变局部 MH 与交换核的数学分布。

### 一个完整示例
以 Qwen3-8B 在 AIME 24&25 上的推理为例：总视野设为 $T = 32768$，块宽 $B = 8192$（共 4 个渐进阶段），配置 $K = 4$ 条链的幂次阶梯 $\{1.8, 1.95, 2.15, 2.4\}$，每个块执行 10 轮局部细化与有序交换。在第 1 阶段（$T_1 = 8192$），4 条链并行生成前缀草稿；最平坦的 $\alpha_1 = 1.8$ 链自由尝试了不同的代数变换思路，而最锐利的 $\alpha_4 = 2.4$ 链初步锁定了一条看似流畅但中间埋下计算隐患的常规解法。进入局部细化与有序扫描后，$\alpha_1$ 链发现的一条高整体对数似然的新思路在 $(1,2) \to (2,3) \to (3,4)$ 的连续邻近交换中被逐级接受，直接跨多级“传送”到输出链 $\alpha_4$；随后的阶段中，$\alpha_4$ 链利用高幂次局部细化将这条新思路严密收尾（若某步过早出现 EOS 导致未写完，固定视野采样还能选中 EOS 之前的位置重新续写至 $T_m$），最终在无需外部验证器或重排序的情况下输出正确整数答案。

### 损失函数 / 训练策略
PPT 是纯推理时的无训练（training-free）采样算法，不修改模型参数、不定义训练损失函数，也无需奖励模型或验证器。关键推理超参包括：副本数 $K$（多数任务取 3–4，GSM8K 取 6）、输出目标幂次 $\alpha_K$ 及等接收率阶梯 $\{\alpha_k\}$、阶段块宽 $B$、每块局部 MH 步数 $N_{\mathrm{MCMC}}$（通常 5–10 步，HumanEval 为 20 步），采样时统一关闭 top-$k$、设 top-$p=1$、min-$p=0$，并在每轮同步局部 MH 后执行 1 次完整有序邻近扫描。

## 实验关键数据

### 主实验
作者在 Qwen3-4B、Qwen3-8B、Qwen3.5-9B（正文）以及 Qwen2.5-Math、Qwen2.5、Phi-3.5-instruct、Tulu（附录）上覆盖了 MATH500、GPQA-Diamond、HumanEval、GSM8K、AIME 24&25 与 LiveCodeBench (LCB) v5 六大基准，所有方法共享相同 Prompt 与最大生成长度上限，统一评测严格单次输出 Pass@1 准确率（%）：

| 模型 / 方法 | MATH500 | GPQA | HumanEval | GSM8K | AIME 24&25 | LCB v5 |
|---|---|---|---|---|---|---|
| **Qwen3-4B** — Standard | 83.3 | 51.0 | 85.4 | 94.6 | 70.7 | 45.6 |
| Qwen3-4B — Lower Temperature | 85.1 | 48.5 | 86.6 | 94.5 | 72.0 | 44.8 |
| Qwen3-4B — Power Sampling | 83.5 | 51.0 | 90.2 | 94.2 | 73.3 | 55.1 |
| Qwen3-4B — PowerSMC | 83.2 | 47.5 | 87.9 | 94.3 | 61.7 | 52.3 |
| Qwen3-4B — GRPO | 85.6 | 50.0 | 91.6 | 94.6 | 73.3 | 52.7 |
| **Qwen3-4B — PPT (Ours)** | **86.0** | **53.6** | **93.9** | **94.8** | **78.3** | **57.9** |
| **Qwen3-8B** — Standard | 83.9 | 55.8 | 84.9 | 94.6 | 72.7 | 48.1 |
| Qwen3-8B — Lower Temperature | 84.6 | 54.5 | 87.2 | 95.0 | 73.0 | 48.4 |
| Qwen3-8B — Power Sampling | 82.2 | 57.6 | 90.7 | 95.2 | 73.3 | 53.5 |
| Qwen3-8B — PowerSMC | 84.1 | 58.0 | 90.2 | **95.5** | 65.0 | 53.6 |
| Qwen3-8B — GRPO | 86.4 | 53.0 | 93.3 | 94.6 | 74.0 | 54.1 |
| **Qwen3-8B — PPT (Ours)** | **88.0** | **60.1** | **94.9** | **95.5** | **78.3** | **58.4** |

在更强的 **Qwen3.5-9B** 上，单链 Power Sampling 反而明显退化至低于标准解码，而 PPT 在三项高难基准上均大幅超越所有解码基线，并达到与前沿闭源/超大模型报道成绩相当的水平：

| 模型 / 方法 | GPQA-Diamond | AIME 24&25 | LCB v5 |
|---|---|---|---|
| Qwen3.5-9B — Standard | 82.4 | 82.3 | 81.9 |
| Qwen3.5-9B — Lower Temperature | 81.8 | 84.3 | 82.4 |
| Qwen3.5-9B — Power Sampling | 77.6 | 78.7 | 82.0 |
| **Qwen3.5-9B — PPT (Ours)** | **85.9** | **93.3** | **84.9** |
| GPT-5（报道值） | 85.4 | 95.0 | 84.6 |
| Opus 4.5（报道值） | 86.6 | 93.3 | 87.1 |
| GLM 4.7（报道值） | 85.9 | 95.0 | 89.4 |

### 消融实验
为剥离「固定视野修正」「副本交换」以及「额外算力/多链聚合」各自的贡献，作者在 Qwen3-8B 上进行了严格算力对齐（compute-matched）与组件消融实验：

| 消融维度 / 配置（Qwen3-8B） | MATH500 | GPQA | AIME 24&25 | LCB v5 | 说明 |
|---|---|---|---|---|---|
| Truncating, $K=1$（Power Sampling） | 82.2 | — | — | — | Hit-cap 12.2%，单向截断锁死长度 |
| Fixed-horizon, $K=1$（同预算步数） | 85.3 | — | — | — | Hit-cap 降至 9.5%，固定视野带来 +3.1 |
| Extended Single-chain（$K=1$，同 token 预算） | 85.6 | 59.1 | 75.3 | 54.9 | 单链加步数仍全面落后于 PPT |
| Uncoupled ladder（无交换，Pass@1 / Vote） | 86.0 / 87.4 | 57.6 / 58.9 | 76.7 / 80.0 | — | 关闭副本交换后单迹与投票均明显掉点 |
| Best-of-$N$（同 token 预算，Pass@1 / Vote） | 84.6 / 90.3 | 56.5 / 60.1 | 72.8 / 78.6 | — | 高难 AIME 上单迹与投票均落后 PPT |
| PPT with DEO（偶奇交替交换） | 85.9 | 57.1 | 75.7 | 55.3 | 有限步内传输慢于有序扫描 |
| **PPT with ADJ（完整默认方案，Pass@1 / Vote）** | **88.0** / 90.0 | **60.1** / **61.6** | **78.3** / **81.7** | **58.4** | 所有单迹 Pass@1 均最高，交换耗时仅占 0.1% |

### 关键发现
- **固定视野与副本交换各司其职、缺一不可**：在 MATH500 上，仅将早停截断核改为固定视野核（$K=1$）就能把 Qwen3-8B 准确率从 82.2% 提到 85.3% 并将触顶率（hit-capacity rate）从 12.2% 压到 9.5%；在此基础上开启副本交换（$K>1$）触顶率几乎不变（9.6%），但准确率再涨至 88.0%，印证前者修复终止可逆性、后者负责跨模式传输。
- **增益源于交换本身而非多花 token**：在相同解码 token 预算下，无论是单链增加 MCMC 步数、多链独立运行（无交换）还是 Best-of-$N$，单迹 Pass@1 均在全部基准上不及 PPT；在最难的 AIME 24&25 上，PPT 在 Qwen3-8B 上用更少的 token（151k vs 215k）反超扩展单链 3.0 个百分点。
- **副本数、阶梯设计与通信调度敏感性**：副本数 $K$ 在 4–5 左右收益趋于饱和（如 MATH500 上 $K=4$ 较 $K=1$ 提升 2.7 个百分点，$K=5$ 达 +3.2）；阶梯构造上，等接收率阶梯显著优于几何、等差和随机阶梯（随机间距在 HumanEval 上甚至带来负收益）；通信调度上，ADJ 在所有模型和基准上一致胜过 DEO（Qwen3-8B 上各项高出 2.1–4.7 个百分点）。
- **强模型与难题受益最显著，且批处理延迟可控**：在 Qwen3.5-9B 上单链 Power Sampling 反而退化，而 PPT 在 GPQA（+3.5）和 AIME 24&25（+11.0）上大幅领先标准解码；借助 vLLM 批处理，Qwen3-8B（$K=4$）单题局部更新耗时仅从 36.1s 增至 37.2s（1.03×），代价是峰值 KV cache 显存升至 3.21 GiB（3.73×）。

## 亮点与洞察
- **对早停幂次采样器截断偏差的理论剖析与极简修复**：作者不仅指出了早停后缀重采样“能缩不能伸”导致的细致平衡破坏，还给出了总变差误差下界证明，并用确定性 $\bot$ 填充的固定视野构造一次性解决可逆性与跨副本视野对齐问题。
- **全序列缓存交换实现“免费”跨温度探索**：通过让所有副本在同一渐进阶段对齐视野 $T_m$，跨副本交换的 MH 接受率直接化简为已缓存对数概率 $\log p_0$ 之差，无需像前缀长度阶梯方法那样重新生成或打分，将交换通信开销压至 0.1%。
- **用小副本区间重审经典并行回火调度（ADJ vs DEO）**：经典统计物理常推崇渐近最优的 DEO，但本文指出在 LLM 推理“小 $K$、高单步细化成本”的体制下，有序邻近扫描 ADJ 的单轮跨多级传输优势能把期望往返步数减半，并转化为实打实的基准提分。
- **可迁移的设计思路**：固定视野 $\bot$ 填充 + 缓存似然交换的范式不仅适用于无奖励幂次分布，也可直接迁移至带外部能量函数、约束解码或代码编译/安全偏好引导的推理时 MCMC 采样中，只要将交换比中的 $\alpha_k \log p_0$ 替换为对应温度下的能量函数即可。

## 局限与展望
- **显存占用随副本数近似线性增长**：为了利用批处理换取近 1× 延迟，所有副本的 KV cache 需常驻显存（Qwen3-8B 峰值显存为单链的 3.73×，Qwen3.5-9B 为 2.47×），在超长上下文（如 128k）或更大参数模型上会很快触及显存瓶颈；未来可结合前缀共享树状 KV 缓存或按需卸载优化显存。
- **幂次阶梯仍需经验微调且强模型接受率偏低**：虽然几何阶梯提供了良好初值，但不同模型与任务的对数似然方差差异较大（如 Qwen3 系列邻近接受率在 0.19–0.37，明显低于 Qwen2.5 系列的 0.35–0.58），仍需针对基准手工调整 $\{\alpha_k\}$；引入推理期自适应温度阶梯调整（adaptive PT）是自然的改进方向。
- **单题绝对时延仍较高且缺乏非可验证开放任务的评测**：即便批处理摊薄了多链开销，单题仍需数十秒（Qwen3-8B 约 37s，Qwen3.5-9B 约 75s），尚未验证在延迟敏感的交互场景或长文本创作、开放式科学问答等无标准答案任务上的表现，且更强模型上的跨任务增益在部分旧模型（如 Qwen2.5 在 LCB v5 上低于 GRPO）仍有波动。

## 相关工作与启发
- **vs Power Sampling（Karan & Du, 2026）**：Power Sampling 首次用渐进块级单链 MH 从序列级幂次分布采样，但既面临高幂次易陷入局部错误路径的探索瓶颈，又存在早停实现的单向截断偏差；PPT 用固定视野构造消除偏差，并通过多幂次并行回火显著提升了难题上的混合效率与准确率。
- **vs PowerSMC（Azizi et al., 2026）**：PowerSMC 通过序贯蒙特卡洛维护带权粒子群并按 ESS 重采样以降低延迟，但在长程高难推理（如 AIME 24&25）上粒子退化明显、甚至大幅落后标准解码；PPT 保留可回溯修正前期错误的后缀 MH 细化，并通过跨温度副本交换避免粒子坍缩，代价是相对更高的单题时延与显存。
- **vs Prefix-length Replica Exchange（He et al., 2026）**：后者在统一锐化温度下按前缀长度构建副本阶梯，交换时需要额外截断或续写 token 块；PPT 则在每个阶段对齐所有副本的视野、按锐化幂次构建阶梯，使得整条序列可借助缓存似然以零额外模型调用完成交换。
- **vs GRPO（Shao et al., 2024）**：GRPO 通过可验证奖励更新模型权重来锐化分布，推理时快但训练昂贵、依赖验证器且易产生泛化退化；PPT 完全冻结基座权重、零训练零奖励即可在多个中小模型上超越 GRPO，两者未来也可互补（先轻量后训练再结合推理时并行回火）。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将并行回火严密适配到序列级幂次采样，并敏锐定位并从理论上修复早停幂次采样器的结构性截断偏差，方法简洁优雅。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 7 个模型与 6 大推理基准，包含严格的同预算单链、无交换多链、Best-of-N、固定视野、副本数、阶梯设计与通信调度消融，并报告显存与耗时。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、数学推导与工程实现并重，正文与附录分工合理，图表直观展示了轨迹跨阶梯迁移机制。
- 价值: ⭐⭐⭐⭐☆ 证明了纯推理时 MCMC 采样无需外部奖励与微调就能让 9B 级模型逼近前沿大模型，为测试时计算扩展提供了扎实的新范式，但显存与时延开销仍限制其直接落地规模。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Native Reasoning Models: Training Language Models to Reason on Unverifiable Data](../../ICLR2026/llm_reasoning/native_reasoning_models_training_language_models_to_reason_on_unverifiable_data.md)
- [\[ICLR 2027\] Learning to Reason from Reference Samples Alone: Reinforced Adversarial Learning for Modern LLM Post-Training](learning_to_reason_from_reference_samples_alone_reinforced_adversarial_learning_.md)
- [\[ICLR 2026\] SLM-MUX: Orchestrating Small Language Models for Reasoning](../../ICLR2026/llm_reasoning/slm-mux_orchestrating_small_language_models_for_reasoning.md)
- [\[ICLR 2026\] Efficient Test-Time Scaling for Small Vision-Language Models](../../ICLR2026/llm_reasoning/efficient_test-time_scaling_for_small_vision-language_models.md)
- [\[ICLR 2026\] Dynamics-Predictive Sampling for Active RL Finetuning of Large Reasoning Models](../../ICLR2026/llm_reasoning/dynamics-predictive_sampling_for_active_rl_finetuning_of_large_reasoning_models.md)

</div>

<!-- RELATED:END -->
