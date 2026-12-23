---
title: >-
  [论文解读] Nice Fold or Hero Call: Learning Budget-Efficient Thinking under Policy-Dependent Solvability
description: >-
  [ICLR 2027][Reasoning][自适应推理] 提出预算高效思考框架 Bet，将大推理模型的测试时计算分配建模为不确定性下的计算投资问题，通过行为冷启动与基于在线组采样可解性的投资成本感知 GRPO，诱导模型学会简单题简答（short solve）、难题深思（hero call）与无解题早弃（nice fold），在 7 个基准与 3 个基座模型上平均削减 54% 思考 token 并提升最高 3.2% 准确率。
tags:
  - "ICLR 2027"
  - "Reasoning"
  - "自适应推理"
  - "预算高效思考"
  - "策略依赖可解性"
  - "强化学习"
  - "早停弃权"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_reasoning/nice_fold_or_hero_call_learning_budget-efficient_thinking_under_policy-dependent/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_reasoning/nice_fold_or_hero_call_learning_budget-efficient_thinking_under_policy-dependent/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Nice Fold or Hero Call: Learning Budget-Efficient Thinking under Policy-Dependent Solvability

**会议**: ICLR 2027  
**arXiv**: [2605.11625](https://arxiv.org/abs/2605.11625)  
**代码**: [https://github.com/houqiii/BET](https://github.com/houqiii/BET)  
**领域**: Reasoning  
**关键词**: 自适应推理, 预算高效思考, 策略依赖可解性, 强化学习, 早停弃权  
**网页版**: [https://papernotes.org/ICLR2027/llm_reasoning/nice_fold_or_hero_call_learning_budget-efficient_thinking_under_policy-dependent/](https://papernotes.org/ICLR2027/llm_reasoning/nice_fold_or_hero_call_learning_budget-efficient_thinking_under_policy-dependent/)  

## 一句话总结
提出预算高效思考框架 Bet，将大推理模型的测试时计算分配建模为不确定性下的计算投资问题，通过行为冷启动与基于在线组采样可解性的投资成本感知 GRPO，诱导模型学会简单题简答（short solve）、难题深思（hero call）与无解题早弃（nice fold），在 7 个基准与 3 个基座模型上平均削减 54% 思考 token 并提升最高 3.2% 准确率。

## 研究背景与动机
OpenAI-o1 与 DeepSeek-R1 等大推理模型（LRM）通过长思维链与多步自我验证显著提升了复杂问题求解能力，但推理时的 token 开销正变得难以承受。这些开销一部分是攻克难题所必需的探索成本，另一部分则来自对简单题的过度思考（overthinking）以及对超出模型能力边界题目的徒劳尝试。现有高效推理方法主要分两类：一类通过短链蒸馏、长度惩罚（如 Length-Penalty、Overthink、VeriThinker）对全量查询施加统一的压缩压力；另一类通过解码前路由、生成期早停或难度感知强化学习（如 DiffAdapt、DEER、KWTQ、AdaCtrl、CODA、DR.SAF）按查询难度动态分配预算。

然而，名义上的「难度」并不等同于当前策略下的「可解性」。两个难度相近的高难题对同一模型可能呈现截然相反的回报特征：一道是「难但可解」的题目，投入足够深度就能改写答案；另一道则是「实质无解」的题目，即便耗尽全部上下文预算成功率仍趋近于零。现有方法将分组采样通过率单纯解读为难度标尺，未能对零回报区间建模，导致两类对称错误：要么在无解题上继续消耗近乎满额的预算，要么在全局或难度条件压缩下把难但可解的题目一并压短，损失原本可以通过深度推理拿到的正确率。

本文从不确定性下的计算投资视角重新定义自适应推理：预算应当跟随当前策略继续推理的期望净回报，而非静态的难度标签。由于可解性与高效求解成本属于后验统计量，而预算分配必须在开始推理前做出承诺，本文提出 **Bet（Budget-Efficient Thinking）** 框架。**核心 idea：利用当前策略的在线分组采样估计策略依赖的可解性与高效成本下包络，结合行为冷启动 SFT 与包含非对称弃权门控、查询自适应效率塑形和先验校准的投资成本感知 GRPO，使模型在思考前自主规划预算，并对不同可解性区间分化出 short solve、nice fold 与 hero call 三种推理行为。**

## 方法详解

### 整体框架
Bet 将测试时计算分配建模为期望净回报最大化问题：在给出查询后，模型先在结构化的 `<predict>` 区块中声明预测可解性与预算占比，随后在 `<think>` 区块内执行相应深度的推理，最后在 `\boxed{}` 中输出答案或显式弃权标记 `<Unsolvable>`。训练分为两阶段：Stage 1 通过离线剖析基座模型构造冷启动示范，让模型掌握输出格式与三类目标行为；Stage 2 在 GRPO 循环中对每个查询在线采样 $K=16$ 条轨迹，实时估计策略依赖的可解性与高效求解成本，并由三项复合奖励共同驱动策略优化，使预算决策随模型能力边界动态演化。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["输入查询 x"] --> B["两阶段训练流程<br/>Stage 1 行为冷启动 SFT<br/>学习 &lt;predict&gt; 与 &lt;Unsolvable&gt; 语法"]
    B --> C["策略依赖可解性与高效求解成本估计<br/>在线采样 K=16 轨迹（全弃权时强制 1 条尝试）<br/>计算组成功率 s_hat 与高效成本 c_hat*"]
    subgraph D["Stage 2 投资成本感知 GRPO 复合奖励"]
        direction TB
        D1["非对称弃权门控的价值奖励<br/>正确 +1 / 错误按长度扣分 / 弃权非对称赏罚"]
        D2["查询自适应效率塑形<br/>仅奖励短于 c_hat* 的正确高可解轨迹"]
        D3["先验可解性与预算校准<br/>对齐 &lt;predict&gt; 预测与组统计，重罚低估预算"]
    end
    C --> D
    D --> E["GRPO 组内相对优势更新策略"]
    E -->|输出三类行为| F["Short Solve / Hero Call / Nice Fold"]
```

### 关键设计

**1. 两阶段训练流程：行为冷启动铺路，在线 GRPO 定边界**

直接从原生模型跑复合奖励强化学习难以收敛，因为基座模型既不懂 `<predict>` 输出协议，也从未见过 `<Unsolvable>` 弃权动作。Stage 1 在 20K 分层采样的 DeepMath-103K 子集上对基座模型每题只采 1 条轨迹做离线剖析：答错的题构造 nice fold 示范（预算置 0、无长思考、输出 `<Unsolvable>`，共 6,931 条），答对的题按思考长度切分为 short solve（7,641 条，均值 1,093 think tokens）与 hero call（5,428 条，均值 5,524 think tokens），通过 LoRA SFT 让模型掌握完整动作空间。Stage 2 从该检查点出发运行 300 步 GRPO，所有决定弃权边界与高效成本的统计量完全由当前策略在线重算，由此在 RL 阶段精准收敛出与模型真实能力匹配的决策边界。

**2. 策略依赖可解性与高效求解成本估计：把分组通过率从难度代理转为回报信号**

外部人工难度标签或静态通过率无法追踪训练过程中不断移动的模型能力边界。Bet 将查询 $x$ 在当前策略 $\pi_\theta$ 下的可解性定义为正确求解概率 $s_\pi(x)$，并在 Stage 2 每步通过 $K=16$ 条在线独立采样计算蒙特卡洛估计 $\hat{s}(x)=\frac{1}{K}\sum_{k=1}^{K}\mathbf{1}[\textsc{Correct}(y_k)]$。这种估计具有单边保守性：只有当全部 $K$ 条轨迹都失败时查询才落入零回报区间，其误判概率 $(1-s)^K$ 随 $K$ 几何衰减（在 $K=16$、$s \ge 0.17$ 时已低于 $5\%$），且随策略变强自动跳出零回报区，无需人工重新标注。

对于至少有一条正确轨迹的查询（$\hat{s}(x)>0$），Bet 进一步从正确集合 $\mathcal{C}(x)$ 中取最短的 $m(x)=\max\{1,\lceil p|\mathcal{C}(x)|\rceil\}$ 条轨迹（默认 $p=30\%$）的平均思考长度作为高效求解成本 $\hat{c}^*(x)$。该下包络统计过滤了冗长的正确轨迹，精准刻画出「再多思考即进入边际回报递减」的成本阈值，使后续压缩压力按题而异。

**3. 非对称弃权门控的价值奖励：既敢在无解题上止损，又不让弃权沦为偷懒捷径**

要让模型在零回报题目上主动止损，必须提供显式的弃权动作 `<Unsolvable>`，但如果弃权奖励设计不当，模型极易在难题上过早投降以逃避试错成本。Bet 的价值奖励 $R_{\textsc{val}}$ 对正确、错误和弃权三类结果做了非对称设计：正确解固定得 $+1$；错误尝试按长度比例扣分 $-\phi(c(y)) = -\alpha_{\mathrm{fail}} c(y)/L_{\max}$；而弃权的得分由组内是否出现成功证据严格门控：

$$R_{\textsc{val}}(y\mid x)=\begin{cases}+1, & y\text{ 正确},\\ -\alpha_{\mathrm{fail}}\cdot c(y)/L_{\max}, & y\text{ 错误},\\ +\delta, & y\text{ 弃权且 }\hat{s}(x)<\epsilon_{\mathrm{abs}},\\ -\lambda, & y\text{ 弃权且 }\hat{s}(x)\ge\epsilon_{\mathrm{abs}}.\end{cases}$$

其中 $\epsilon_{\mathrm{abs}}=1/K$，$\lambda \gg \delta$（默认 $\delta=0.10, \lambda=0.80$）。只要组内哪怕只有一条轨迹答对，所有弃权轨迹都会立刻从奖励 $+\delta$ 翻转为重罚 $-\lambda$，从而牢牢守住难但可解题目（hero call）的探索激励。此外，为了防止某道题的 $K$ 条轨迹全部声明弃权导致 $\hat{s}(x)$ 永远锁死在 $0$，算法在全组弃权时会随机覆写其中 1 条轨迹的 `<predict>` 决策强制其完整作答（其被覆写的决策本身不计入策略梯度），确保模型变强后仍能观测到新的成功信号。

**4. 查询自适应效率塑形：压缩简单题冗余而不伤害难题深度探索**

统一长度惩罚之所以会损伤难题表现，是因为它对简单题的重复验证和难题的必要探索施加了同样的折扣。Bet 的效率奖励 $R_{\textsc{eff}}$ 只在轨迹答对且当前查询可解性足够可靠（$\hat{s}(x)>\tau$，默认 $\tau=0.20$）时触发，且仅奖励比高效成本 $\hat{c}^*(x)$ 更短的正确解，不惩罚更长的正确解：

$$R_{\textsc{eff}}(y\mid x)=\begin{cases}\beta\cdot\max\!\left(0,\;1-\dfrac{c(y)}{\hat{c}^*(x)}\right), & y\text{ 正确且 }\hat{s}(x)>\tau,\\ 0, & \text{其他情况}.\end{cases}$$

对于 $\hat{c}^*(x)$ 很小的简单题，只有足够简洁的正确解能拿到正向加成，自然诱导 short solve；对于 $\hat{c}^*(x)$ 接近预算上限的高难题，该项奖励趋近于零且不施压，同时失败尝试已由 $R_{\textsc{val}}$ 施加长度惩罚，避免了双重扣分。阈值 $\tau>\epsilon_{\mathrm{abs}}$ 则防止低可解性样本的噪声成本估计误导压缩目标。

**5. 先验可解性与预算校准：把后验统计转化为思考前的规划信号**

真正落地预算控制时，模型必须在展开 `<think>` 之前就预判能否做对以及该花多少 token。Bet 要求模型先在 `<predict>` 块输出标量预测可解性 $\hat{s}\in[0,1]$ 与预测预算占比 $\hat{b}\in[0,1]$，并用校准奖励 $R_{\textsc{cal}}$ 将其对齐到在线组统计 $(\hat{s}(x), b^*(x))$（其中 $b^*(x)=\hat{c}^*(x)/L_{\max}$）：

$$R_{\textsc{cal}}(y\mid x)=\begin{cases}-\gamma_s|\hat{s}-\hat{s}(x)|-\gamma_b\,\ell(\hat{b},b^*(x)), & \hat{s}(x)\ge\epsilon_{\mathrm{abs}},\\ -\gamma_s'\hat{s}-\gamma_b'\hat{b}, & \hat{s}(x)<\epsilon_{\mathrm{abs}}.\end{cases}$$

其中预算误差 $\ell(\hat{b},b^*)$ 采用非对称损失：低估预算（$\hat{b}<b^*$）时施加 $\mu=2.0$ 倍惩罚，高估时仅施加 $1.0$ 倍惩罚，因为低估预算会截断有效推理导致丢分，而高估只留下未用完的余量。在零回报区间则以更强权重 $\gamma_s'>\gamma_s$ 将预测可解性与声明预算双双压向 $0$，使 `<predict>` 成为真正驱动三态分化的前置规划信号。

### 损失函数 / 训练策略
Stage 1 使用 LoRA（rank $r=64, \alpha_{\mathrm{LoRA}}=128$，作用于 Q/K/V/O）进行 2 个 epoch 的 SFT，学习率 $2\times 10^{-5}$，有效 batch size 为 128，最大序列长度 16,384。Stage 2 使用 TRL 搭配独立 vLLM 推理服务器执行无 KL 惩罚（KL 系数 0.0）的 token 级裁剪 GRPO：每步采样 64 个提示词、每题 $K=16$ 条轨迹（共 1,024 条轨迹），温度 $0.8$、top-$p=1.0$，最大生成长度 $L_{\max}=16,384$，学习率 $1\times 10^{-6}$，裁剪系数 $\epsilon_{\mathrm{clip}}=0.0625$，训练 300 步。默认奖励超参为 $\delta=0.10$（另有偏准确率档位 $\delta=0.05$）、$\lambda=0.80$、$\beta=0.30$、$\alpha_{\mathrm{fail}}=0.20$、$\tau=0.20$、$p=30\%$、$\gamma_s=0.10, \gamma_b=0.20, \gamma_s'=0.20, \gamma_b'=0.10, \mu=2.0$。评测时弃权不给分且计入分母，确保准确率提升完全来自真实的解题收益。

## 实验关键数据

### 主实验
在 3 个基座模型（Qwen3-4B-Thinking-2507、DeepSeek-R1-Distill-Qwen-7B、DeepSeek-R1-Distill-Qwen-14B）和 7 个推理基准（4 个域内数学基准：Omni-Math、MATH500、AMC-23、AIME-25；3 个零样本跨域基准：GPQA-Diamond、MUSR、LSAT-AR）上，所有结果均为 5 次随机采样均值，对比 8 个涵盖 4 类范式的基线方法。

| 基座与方法 | 数学均值 Acc (%) | 数学均值 Tok (K) | 跨域均值 Acc (%) | 跨域均值 Tok (K) | 相对基座变化（数学 / 跨域） |
|---|---|---|---|---|---|
| **Qwen3-4B (Vanilla)** | 73.6 | 10.5 | 62.4 | 6.6 | 基线 |
| +DiffAdapt (预路由) | 70.1 | 8.5 | 50.2 | 5.5 | -3.5 / -12.2 Acc |
| +DEER (生成期早停) | 75.1 | 8.3 | 62.4 | 5.4 | +1.5 / +0.0 Acc，-21% / -18% Tok |
| +KWTQ (辅助价值弃权) | 67.3 | 8.8 | 52.2 | 5.3 | -6.3 / -10.2 Acc |
| +VeriThinker (离线适配) | 71.2 | 8.0 | 52.5 | 4.8 | -2.4 / -9.9 Acc |
| +Length-Penalty (在线 RL) | 71.4 | 7.5 | 61.0 | 3.9 | -2.2 / -1.4 Acc |
| +CODA (在线 RL) | 74.3 | 8.4 | 62.9 | 4.8 | +0.7 / +0.5 Acc |
| +DR.SAF (在线 RL) | 74.5 | 6.3 | 62.0 | 3.4 | +0.9 / -0.4 Acc，-40% / -48% Tok |
| **+Bet ($\delta=0.10$)** | **74.9** | **4.6** | **63.5** | **2.9** | **+1.3 / +1.2 Acc，-57% / -56% Tok** |
| **+Bet ($\delta=0.05$)** | **75.9** | **5.8** | **64.8** | **3.7** | **+2.3 / +2.4 Acc，-45% / -44% Tok** |
| **DeepSeek-7B (Vanilla)** | 61.2 | 8.5 | 38.8 | 5.5 | 基线 |
| +CODA | 63.8 | 6.0 | 40.3 | 4.7 | +2.6 / +1.5 Acc |
| +DR.SAF | 64.0 | 5.0 | 39.1 | 3.8 | +2.8 / +0.3 Acc |
| **+Bet ($\delta=0.10$)** | **64.4** | **4.1** | **39.8** | **2.3** | **+3.2 / +1.0 Acc，-52% / -58% Tok** |
| **+Bet ($\delta=0.05$)** | **65.2** | **5.2** | **40.6** | **3.8** | **+4.0 / +1.9 Acc，-39% / -32% Tok** |
| **DeepSeek-14B (Vanilla)** | 68.0 | 7.4 | 45.5 | 4.9 | 基线 |
| +CODA | 68.4 | 5.5 | 47.5 | 3.7 | +0.4 / +2.0 Acc |
| +DR.SAF | 69.0 | 4.5 | 46.3 | 3.2 | +1.0 / +0.8 Acc |
| **+Bet ($\delta=0.10$)** | **69.7** | **3.9** | **47.6** | **2.3** | **+1.7 / +2.1 Acc，-48% / -53% Tok** |
| **+Bet ($\delta=0.05$)** | **70.7** | **5.2** | **48.1** | **3.7** | **+2.7 / +2.6 Acc，-29% / -25% Tok** |

### 消融实验
在 Qwen3-4B 上对复合奖励的 4 个子项（可解性校准 $R_{\textsc{cal}}^{\textsc{solv}}$、预算校准 $R_{\textsc{cal}}^{\textsc{bud}}$、弃权门控 $R_{\textsc{val}}^{\textsc{fold}}$ 与效率塑形 $R_{\textsc{eff}}$）在 Omni-Math 与 MATH500 上做消融（5 次运行均值）：

| 配置 | Omni-Math Acc (%) | Omni-Math Tok (K) | MATH500 Acc (%) | MATH500 Tok (K) | 说明 |
|---|---|---|---|---|---|
| Vanilla | 54.5 | 8.6 | 88.8 | 6.8 | 基座模型无压缩 |
| Full Bet | 55.6 | 3.8 | 90.0 | 3.3 | 完整模型，无解题预算压至基座 0.08 |
| w/o $R_{\textsc{cal}}^{\textsc{solv}}$ | 53.8 | 7.0 | 89.4 | 5.6 | 失去区间划分能力，退化为温和压缩，Omni 掉 1.8% |
| w/o $R_{\textsc{cal}}^{\textsc{bud}}$ | 56.3 | 12.1 | 91.3 | 8.0 | 预算失控，Omni token 暴涨至基座 1.41 倍 |
| w/o $R_{\textsc{cal}}$ | 52.8 | 7.1 | 88.3 | 5.9 | 双校准全去后退化为无差别压缩，无解题仍耗 0.93 预算 |
| w/o $R_{\textsc{val}}^{\textsc{fold}}$ | 53.4 | 7.5 | 88.8 | 6.2 | 模型迅速停止输出 `<Unsolvable>`，无解题预算反弹至 0.99 |
| w/o $R_{\textsc{eff}}$ | 55.8 | 6.2 | 90.2 | 5.3 | 无解题仍压至 0.10，但简单与可解题重新出现过度思考 |

### 关键发现
- **四项奖励严格互补，缺一不可**：去掉弃权门控 $R_{\textsc{val}}^{\textsc{fold}}$ 会让无解题的 token 占比从 0.08 反弹回 0.99；去掉效率奖励 $R_{\textsc{eff}}$ 仍能砍掉无解题（0.10），但简单题和难但可解题重新陷入过度思考；而只要去掉任一校准分支，模型就无法可靠区分零回报区间，无解题预算会回升到基座的 0.84 至 1.70 倍。
- **算力重分配高度精准且保护难题深度**：在 Omni-Math 按基座 16 次采样划分的 easy（16/16）、worthy（1–15/16）、unsolvable（0/16）三区间上，Bet 将 easy 压至基座的 0.44、worthy 保留 0.70、unsolvable 压至 0.08（削减 91.6% 无效消耗），并在 worthy 区间实现净增 48 道答对题（同期 Length-Penalty 与 DR.SAF 分别净损 47 道与 3 道），在基座全错区间也额外挽回 5 道题。
- **单一旋钮 $\delta$ 平滑调控帕累托前沿与快速收敛**：降低 $\delta$ 至 0.05 可在全部三个基座上取得最高域内与跨域平均准确率（如 Qwen3-4B 在 AIME-25 达 66.0%），升高至 0.10 则以约 1 个点准确率换取额外约 20%–25% token 节省；训练动态上，Bet 在 AIME-25 上约 160 步即收敛至终态精度且 token 减半，快于 DR.SAF（240 步）与 CODA/Length-Penalty（300 步）。
- **组大小 $K=16$ 已足够稳定零回报边界**：在 4 个基准、2 个基座上的嵌套采样检验显示，从 $K=8$ 增至 $16$ 时零标签翻转率为 19.31%，从 $16$ 增至 $24$ 骤降至 0.43%，到 $32$ 则未观测到新翻转，证明 $K=16$ 是计算开销与边界可靠性的甜点。

## 亮点与洞察
- **把「难度」拆解为「策略依赖的可解性」与「高效成本」**：这是本文最让人豁然开朗的洞见。过往工作把分组通过率当难度，结果在通过率趋近于 0 的区域反而给足预算，Bet 指出该区域属于零回报区间并赋予模型显式弃权动作，从根源上解耦了「难但值得深思」与「超出能力应早停」。
- **全组弃权时的强制单条尝试与非对称门控**：在线 RL 中引入弃权动作极易引发策略坍缩（遇到难题全弃权拿稳定小奖）。作者用「只要有 1 条答对就重罚所有弃权（$\lambda \gg \delta$）」配合「全组弃权时随机覆写 1 条强制探索」的组合拳，既保证了探索不灭绝，又让模型能力提升后能自动把曾经的无解题拉回可解区。
- **先验声明与非对称预算损失的可迁移性**：在生成前通过 `<predict>` 声明标量估计，并对低估预算施加 2 倍惩罚，这一设计可直接迁移到多步工具调用、级联模型路由（将 nice fold 样本自动升级给更强的大模型）以及多轮代码代理的步数预算规划中。

## 局限与展望
- **在线分组采样的训练开销**：Stage 2 每步需要对每个查询采样 $K=16$ 条最长 16K 的轨迹来估计 $\hat{s}(x)$ 与 $\hat{c}^*(x)$，扩展到更大参数规模或超长上下文模型时，rollout 吞吐与显存成本会成为瓶颈。
- **查询间独立假设与单轮设定**：当前可解性估计逐题独立计算，未利用跨查询的相似度或课程学习结构来降低采样方差；同时框架目前仅针对单轮独立推理验证，尚未覆盖多轮交互式智能体、外部工具调用或延迟反馈环境。
- **高风险场景下的弃权校准与安全边界**：在医疗、法律、金融等高风险领域，误弃权会隐藏本可给出的有效答案，而低估难度后的草率作答则可能误导用户，实际部署仍需结合领域校准与级联人工/强模型兜底策略。
- **改进方向**：探索用轻量级在线价值网络或跨题特征平滑减少 $K$ 的采样倍数，并将 nice fold 信号直接接入大小模型级联系统（cascaded routing），在系统层面检验端到端成本收益。

## 相关工作与启发
- **vs Length-Penalty / Overthink / VeriThinker（统一压缩与离线短链微调）**：它们对所有查询施加静态或全局长度压力，难以区分简单题的冗余验证与难题的必要探索，在 AIME-25、Omni-Math 等难题上易掉点；Bet 按每题的在线高效成本 $\hat{c}^*(x)$ 仅奖励短于下包络的正确解，且保留难题深度。
- **vs CODA / DR.SAF（在线难度感知 RL）**：这两类方法同样基于分组采样通过率调整奖励，但仍沿单一难度轴分配算力，未建模零回报区间，在无解题上仍消耗基座 76%–92% 的预算；Bet 引入显式弃权与非对称门控，将无解题消耗压至 8%，在同等或更高准确率下再省 14%–28% 以上 token。
- **vs KWTQ / DEER（解码期动态干预）**：KWTQ 在推理期依赖独立训练的辅助价值头触发弃权，跨域泛化极差（如在 DeepSeek-7B 跨域均值从 38.8% 骤降至 13.9%）；DEER 依靠置信度早停但无弃权能力。Bet 将可解性判断与预算规划内化进推理策略本身并随自身 rollout 联合训练，因此仅在数学数据上训练即可零样本迁移到科学与逻辑推理。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将自适应推理重构为不确定性下的计算投资，明确区分「难度」与「策略依赖可解性」，非对称弃权门控与全组强制探索设计非常扎实。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 3 个基座、7 个域内与跨域基准、8 个多范式基线，5 次随机运行均值配标准差，并有完整的奖励消融、区间剖析、超参敏感性与采样翻转率验证。
- 写作质量: ⭐⭐⭐⭐⭐ 德州扑克比喻（short solve / nice fold / hero call）贴切直观，问题建模、数学定义与实证诊断环环相扣，附录细节完备。
- 价值: ⭐⭐⭐⭐⭐ 对大推理模型降本增效及未来大小模型级联路由具有很强的实践价值，方法简洁且超参调节直观。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Conformal Thinking: Risk Control for Reasoning on a Compute Budget](../../ICML2026/llm_reasoning/conformal_thinking_risk_control_for_reasoning_on_a_compute_budget.md)
- [\[ICLR 2027\] Waypoint-OPD: Transferring RL-Induced Policy Shifts via Gated On-Policy Distillation](waypoint-opd_transferring_rl-induced_policy_shifts_via_gated_on-policy_distillat.md)
- [\[ICLR 2026\] Thinking-Free Policy Initialization Makes Distilled Reasoning Models More Effective and Efficient Reasoners](../../ICLR2026/llm_reasoning/thinking-free_policy_initialization_makes_distilled_reasoning_models_more_effect.md)
- [\[ICLR 2026\] Stabilizing Policy Gradients for Sample-Efficient Reinforcement Learning in LLM Reasoning](../../ICLR2026/llm_reasoning/stabilizing_policy_gradients_for_sample-efficient_reinforcement_learning_in_llm_.md)
- [\[ICLR 2026\] Plan and Budget: Effective and Efficient Test-Time Scaling on Reasoning LLMs](../../ICLR2026/llm_reasoning/plan_and_budget_effective_and_efficient_test-time_scaling_on_reasoning_large_lan.md)

</div>

<!-- RELATED:END -->
