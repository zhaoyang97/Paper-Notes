---
title: >-
  [论文解读] When Updating Stops Being Learning: Rethinking LLM Self-Evolution via learnable information gain
description: >-
  [ICLR 2027][Reasoning][LLM 自进化] 本文提出系统级诊断指标「可学习信息增益」（$C_t$）及基于此的轻量调控框架 ATRI，通过小代理模型度量相邻轮次的新增信息，在轮内对新颖样本重加权、在轮间于信息耗尽前早停，并在 Qwen3-8B-Base 上将七项数学推理平均分提升至 58.94（超越 R-Diverse 2.45 分）。
tags:
  - "ICLR 2027"
  - "Reasoning"
  - "LLM 自进化"
  - "可学习信息增益"
  - "自我退化"
  - "代理语言模型"
  - "GRPO"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_reasoning/when_updating_stops_being_learning_rethinking_llm_self-evolution_via_learnable_i/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_reasoning/when_updating_stops_being_learning_rethinking_llm_self-evolution_via_learnable_i/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# When Updating Stops Being Learning: Rethinking LLM Self-Evolution via learnable information gain

**会议**: ICLR 2027  
**arXiv**: [2609.36535](https://arxiv.org/abs/2609.36535)  
**OpenReview**: [https://openreview.net/forum?id=evM0uA9W71](https://openreview.net/forum?id=evM0uA9W71)  
**领域**: Reasoning  
**关键词**: LLM 自进化, 可学习信息增益, 自我退化, 代理语言模型, GRPO  
**网页版**: [https://papernotes.org/ICLR2027/llm_reasoning/when_updating_stops_being_learning_rethinking_llm_self-evolution_via_learnable_i/](https://papernotes.org/ICLR2027/llm_reasoning/when_updating_stops_being_learning_rethinking_llm_self-evolution_via_learnable_i/)  

## 一句话总结
本文提出系统级诊断指标「可学习信息增益」（$C_t$）及基于此的轻量调控框架 ATRI，通过小代理模型度量相邻轮次的新增信息，在轮内对新颖样本重加权、在轮间于信息耗尽前早停，并在 Qwen3-8B-Base 上将七项数学推理平均分提升至 58.94（超越 R-Diverse 2.45 分）。

## 研究背景与动机
大语言模型的持续提升高度依赖高质量训练数据，但人工标注数据日益稀缺且昂贵。自进化（Self-Evolution）让模型在无外部监督的情况下通过多轮闭环迭代自我提升：每轮由提问者（Questioner）生成并筛选题目，求解者（Solver）生成并评估候选解答，随后两者经由监督微调或强化学习（如 GRPO）交替更新。然而，从 STaR、SPIN 到 R-Zero、R-Diverse，几乎所有自进化方法都会遭遇「自进化退化」（self-evolution degeneration）——模型性能在早期上升、随后进入平台期，继续训练则不可避免地显著下滑。

现有研究大多从局部组件视角解释或缓解退化：基于验证器的方法用奖励方差过滤样本以抑制 reward hacking（如 RAGEN），基于策略的方法监控策略熵坍缩，基于数据的方法用多样性正则或 n-gram 统计防止输出同质化（如 R-Diverse）。但本文在 Qwen3-4B-Base / MATH 的 15 轮实证中发现，奖励方差、策略熵、distinct-n 和 $1-\text{self-BLEU}$ 四类局部信号在模型退化前后只是杂乱波动，既无法预警也无法追踪退化趋势。根本原因在于提问者与求解者构成强耦合系统，单一环节的局部修补难以扭转整体优化轨迹，甚至可能加剧其他环节的退化；而从信息论看，闭环迭代受制于数据处理不等式（Generative Containment），无法无中生有地创造新信息，一旦可提取信息耗尽，继续更新就退化为对自身高置信度输出的反复自蒸馏，导致解空间急剧收缩。

因此，本文跳出局部监控，从「信息再加工」的第一性原理出发审视整个自进化闭环。**核心 idea：用上一轮数据微调一个小语言模型作为分布代理，以新旧两轮数据的负对数似然差值定义「可学习信息增益」$C_t$，在轮内据此重加权提问者与求解者的 GRPO 优势以聚焦新颖信息，在轮间于 $C_t$ 连续低于阈值时提前终止闭环，必要时再结合定向信息增益筛选外部数据以打破闭环瓶颈。**

## 方法详解

### 整体框架
ATRI 保留标准的多轮「提问者—求解者」自进化主循环，在每轮更新中插入一个轻量的信息增益调控模块。具体而言，第 $t$ 轮开始时先用上一轮问答对 $\mathcal{D}_{t-1}$ 训练轻量代理模型 $M_{t-1}$，随后利用 $M_{t-1}$ 计算题目级与解答级的可学习信息增益，分别对提问者与求解者的 GRPO 优势函数进行轮内重加权；每轮结束后计算轮级总增益 $C_t$，一旦 $C_t$ 连续两轮低于阈值即触发早停，并可选地转入定向外部数据筛选阶段。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["上一轮问答对 D_{t-1}"] --> B["代理模型估计可学习信息增益<br/>Pythia-160M 单轮微调并计算 NLL 基线"]
    B --> C["提问者轮内重加权更新<br/>用正向题目增益缩放 GRPO 优势"]
    C --> D["求解者轮内重加权更新<br/>用正向条件解答增益缩放 GRPO 优势"]
    D --> E["轮级早停判据与三阶段生命周期<br/>计算本轮总增益 C_t"]
    E -->|C_t 未连续两轮低于阈值| A
    E -->|C_t 连续两轮低于阈值| F["定向外部样本筛选（可选）<br/>正负代理双门控引入外部弱项样本"]
```

### 关键设计

**1. 代理模型估计可学习信息增益：低成本度量相邻轮次的新增分布信息**

局部指标之所以失效，是因为它们只反映单轮内部某个模块的统计量，无法回答「第 $t$ 轮相比第 $t-1$ 轮到底带来了多少尚未被吸收的新内容」。ATRI 将上一轮的每个问答对拼接为无结构序列 $x=[q;s]$，从预训练检查点出发用 $\mathcal{D}_{t-1}$ 单轮微调一个小语言模型 $M_{t-1}$（默认 Pythia-160M），把上一轮的常见语言模式与解题套路压缩进代理参数中。对任意序列 $x$，定义其逐 token 平均负对数似然 $\ell(x)$ 以消除长度偏差；单轮微调既能让 $M_{t-1}$ 稳定记住 $\mathcal{D}_{t-1}$ 的整体分布，又避免多轮过拟合记忆具体样本而丧失对新颖样本的敏感度。

将新轮次 $\mathcal{D}_t$ 与上一轮 $\mathcal{D}_{t-1}$ 在同一代理 $M_{t-1}$ 下的平均编码代价作差，即得轮级可学习信息增益：

$$C_t = \bar{\ell}(\mathcal{D}_t) - \bar{\ell}(\mathcal{D}_{t-1})$$

理论证明（Corollary 1）在精确拟合极限下，$C_t = \mathrm{KL}(p_t \,\|\, p_{t-1}) + [H(p_t) - H(p_{t-1})]$，即相邻两轮分布的 KL 散度与熵变之和。即便小代理存在欠拟合，由于公式对 $\mathcal{D}_t$ 与 $\mathcal{D}_{t-1}$ 使用同一参考基线相减，代理的系统性拟合误差在零点处精确抵消（当 $p_t = p_{t-1}$ 时恒有 $C_t = 0$），且代理与主模型完全解耦，不依赖主模型规模或训练算法。

**2. 提问者轮内重加权更新：引导出题跳出已学模式**

传统提问者训练（如 R-Zero）依赖求解者一致性计算的难度不确定性奖励与批内 BLEU 去重惩罚，但这两项启发式奖励只看当前批次，无法阻止提问者跨轮次反复生成同质化旧题。ATRI 让代理模型 $M_{t-1}$ 单独对每个候选题目 $q_i$ 计算编码代价 $\ell(q_i)$，减去上一轮题目的平均代价 $\bar{\ell}_q(\mathcal{D}_{t-1})$ 得到题目级信息增益 $c_t^Q(q_i)$，再取其非负部分 $w_t^Q(q_i) = \max(c_t^Q(q_i), 0)$ 去缩放原始 GRPO 优势。

这一设计把梯度更新集中到「超出上一轮题目分布」的新颖问题上，而对已被上一轮充分覆盖的旧模式直接置零权重。由于代理同时建模了题目与解答文本，它能捕捉语义和结构层面的重复，而非仅靠表面 n-gram 匹配。

**3. 求解者轮内重加权更新：聚焦尚未掌握的新颖解题路径**

在提问者更新并筛选出中等难度题目（满足多数投票一致率 $|\hat{p}_i - \tfrac{1}{2}| \le \delta$）后，求解者对每道题采样多条解答并以多数投票伪标签计算二元奖励及 GRPO 优势。若不加区分地训练，求解者会把大量梯度花在已经滚瓜烂熟的常规解法上，加速模式坍缩。ATRI 复用同一代理 $M_{t-1}$ 计算每个解答在给定题目条件下的编码代价 $\ell(s_j \mid q_i)$，减去上一轮条件解答均值 $\bar{\ell}_{s|q}(\mathcal{D}_{t-1})$ 得到解答级信息增益 $c_t^S(s_j \mid q_i)$，同样以正向部分 $w_t^S(s_j \mid q_i) = \max(c_t^S(s_j \mid q_i), 0)$ 缩放 GRPO 优势。

值得注意的是，轮级总增益 $C_t$ 可按题目与解答的 token 长度权重精确分解为题目增益与条件解答增益两项（Proposition 5），因此提问者与求解者的轮内重加权与轮级监控在数学上同源统一，且该加权机制可直接推广至共享参数、SFT 及 DPO 等不同自进化范式。

**4. 轮级早停判据与三阶段生命周期：在退化发生前截断闭环**

理论分析（Proposition 3 & 6）表明，闭环自进化天然呈现三阶段生命周期：阶段 I 中 $C_t > 0$，新信息持续涌入、准确率上升；阶段 II 中 $C_t \to 0$，可达区域耗尽、准确率进入平台期；阶段 III 中 $C_t \approx 0$ 但训练仍继续，此时在自身高概率采样上的更新等价于反复自蒸馏，不断压缩有效假设空间并抑制低概率正确解路径，导致准确率与多样性双双崩塌。

由于 $C_t$ 直接反映数据集层面的跨轮冗余度，它往往比验证准确率峰值提前 1–4 轮跌破警戒线。ATRI 设定相对首轮的自适应阈值 $\tau = 0.1 C_1$，当 $C_t$ 连续两轮低于 $\tau$ 时自动终止闭环训练，无需任何外部验证集即可精准避开阶段 III 的退化区间。

**5. 定向外部样本筛选（可选）：双门控精准补齐模型短板**

当闭环信息耗尽后，若要继续提升模型能力，必须引入外部数据打破 Generative Containment 边界。但仅靠 $c_t(e) > 0$ 挑选新颖样本仍不够——外部题目可能新颖但模型原本就会做。ATRI 在早停轮次根据验证结果将 $\mathcal{D}_t$ 分为正确子集 $\mathcal{D}_t^+$ 与错误子集 $\mathcal{D}_t^-$，分别微调正负两个代理 $M_t^+$ 和 $M_t^-$，定义定向可学习信息增益：

$$C_t^d(e) = \ell_{M_t^+}(e) - \ell_{M_t^-}(e)$$

当 $C_t^d(e) > 0$ 时，说明该外部样本在错误分布下更常见（即更像模型容易做错的题型）。ATRI 采用双门控 $\{c_t(e) > 0,\; C_t^d(e) > 0\}$ 筛选外部候选池，确保引入的样本既未被旧轮次吸收，又直击模型当前弱项。

### 损失函数 / 训练策略
提问者与求解者均采用带 KL 正则的校准 GRPO 目标函数，核心改动是用正向信息增益权重 $w_t^Q(q_i)$ 与 $w_t^S(s_j \mid q_i)$ 缩放批内标准化优势 $\hat{A}$：

$$\mathcal{L}^Q(\theta) = -\frac{1}{B}\sum_{i=1}^{B} \tilde{A}_i \log Q_\theta(q_i \mid p_0) + \beta\,\mathrm{KL}(Q_\theta \,\|\, Q_{\mathrm{ref}}), \quad \tilde{A}_i = \max(c_t^Q(q_i), 0)\,\hat{A}_i$$

$$\mathcal{L}^S(\phi) = -\frac{1}{|\mathcal{D}_t|}\sum_{(q_i, s_j) \in \mathcal{D}_t} \tilde{A}_j \log S_\phi(s_j \mid q_i) + \beta\,\mathrm{KL}(S_\phi \,\|\, S_{\mathrm{ref}}), \quad \tilde{A}_j = \max(c_t^S(s_j \mid q_i), 0)\,\hat{A}_j$$

关键训练超参：主模型（Qwen3-4B-Base / Qwen3-8B-Base）使用 AdamW（学习率 $1\times 10^{-5}$，权重衰减 0.1，50 步线性预热，批大小 128，bf16，最大序列长度 2048），每轮在 $\mathcal{D}_t$ 上训练 1 个 epoch；采样温度 0.7、top-p 0.95，每题生成 8 条候选解答并以多数投票伪标签作为无监督验证器。代理模型默认 Pythia-160M，每轮从预训练权重重新微调 1 个 epoch（AdamW，学习率 $5\times 10^{-5}$，批大小 64，长度 1024），早停阈值默认 $\tau = 0.1 C_1$。

## 实验关键数据

### 主实验
在 7 个数学推理基准（GSM8K、MATH-500、AMC、Minerva、Olympiad、AIME24、AIME25）与 3 个通用推理基准（MMLU-Pro、SuperGPQA、BBEH）上与 6 种自进化基线对比（所有结果均为 5 次运行均值，Math AVG 标准差在 $\pm 0.4$ 以内）：

| 基座模型 | 方法 | Math AVG | Overall AVG | MATH | AMC | AIME25 | MMLU-Pro | SuperGPQA | BBEH |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B-Base | Base Model | 42.58 | 36.34 | 67.96 | 45.59 | 6.35 | 37.17 | 20.84 | 7.33 |
| Qwen3-4B-Base | STaR | 43.96 | 37.74 | 71.20 | 47.96 | 7.16 | 39.54 | 22.55 | 7.60 |
| Qwen3-4B-Base | SPIN | 45.26 | 39.45 | 73.60 | 50.02 | 8.35 | 44.60 | 24.82 | 8.25 |
| Qwen3-4B-Base | AZR | 46.51 | 41.38 | 76.31 | 52.47 | 10.36 | 52.66 | 27.28 | 8.34 |
| Qwen3-4B-Base | R-Zero | 48.94 | 43.20 | 79.37 | 57.13 | 4.07 | 51.42 | 27.62 | 10.35 |
| Qwen3-4B-Base | R-Diverse | 52.56 | 46.20 | 78.65 | 60.11 | 10.88 | 55.35 | 28.37 | 10.29 |
| Qwen3-4B-Base | **ATRI (本文)** | **53.55** | **47.39** | **81.20** | **61.42** | **15.20** | **56.48** | **30.50** | **12.09** |
| Qwen3-8B-Base | Base Model | 49.27 | 43.32 | 78.07 | 51.98 | 16.53 | 51.57 | 28.24 | 8.51 |
| Qwen3-8B-Base | STaR | 49.96 | 44.05 | 78.62 | 53.29 | 17.36 | 53.18 | 28.83 | 8.82 |
| Qwen3-8B-Base | SPIN | 51.44 | 45.57 | 79.18 | 55.44 | 18.10 | 56.40 | 29.90 | 9.32 |
| Qwen3-8B-Base | AZR | 52.68 | 47.23 | 76.66 | 58.04 | 18.45 | 60.51 | 32.13 | 10.98 |
| Qwen3-8B-Base | R-Zero | 54.65 | 48.30 | 82.11 | 61.76 | 18.98 | 58.20 | 31.36 | 10.83 |
| Qwen3-8B-Base | R-Diverse | 56.49 | 50.19 | 82.08 | 66.02 | 12.09 | 61.86 | 32.57 | 12.06 |
| Qwen3-8B-Base | **ATRI (本文)** | **58.94** | **52.75** | **83.60** | **73.90** | **21.05** | **64.79** | **35.72** | **14.39** |

### 消融实验
在 Qwen3-4B-Base 上分别验证早停规则、轮内重加权过滤、外部阶段以及超参/代理规模敏感性：

| 配置 | Math AVG | $\Delta_{\text{M}}$ | Overall AVG | $\Delta_{\text{O}}$ | 说明 |
|---|---|---|---|---|---|
| Stop + filter (完整 ATRI) | 53.55 | — | 47.39 | — | 闭环完整方案（$\alpha=0.10$，Pythia-160M） |
| Stop only | 52.49 | -1.06 | 46.31 | -1.08 | 保留早停、去掉轮内重加权，同轮次下仍掉 1.06 分 |
| Filter only | 51.27 | -2.28 | 45.16 | -2.23 | 去掉早停导致滑入阶段 III 退化，掉点最大 |
| Neither | 50.18 | -3.37 | 44.05 | -3.34 | 两者皆无，整体下降 3.37 分 |
| With external phase | 55.67 | +2.12 | 49.60 | +2.21 | 叠加 $C_t^d + c_t$ 双门控外部数据，再涨 2.12 分 |
| 代理 Pythia-70M / 410M | 52.73 / 53.62 | -0.82 / +0.07 | 46.55 / 47.45 | -0.84 / +0.06 | 70M 略欠拟合，160M 位于精度与 2.5 倍开销的拐点 |
| 阈值 $\alpha=0.05 / 0.20 / 0.30$ | 53.18 / 53.21 / 52.46 | -0.37 / -0.34 / -1.09 | 47.02 / 47.10 / 46.18 | -0.37 / -0.29 / -1.21 | 在 $[0.05, 0.20]$ 区间高度稳健，过早停止代价大于稍晚停止 |

### 关键发现
- **早停贡献最大，轮内重加权独立增益明显**：去掉早停损失 2.28 Math AVG（模型在信息耗尽后必然滑入阶段 III 收缩），而在相同早停轮次下，轮内重加权仍能独立贡献 +1.06 Math AVG。
- **阶段 III 解空间收缩的直接证据**：在 Vanilla 闭环（Qwen3-4B-Base / MATH）上，第 4 轮峰值到第 15 轮期间，Pass@1 从 42.99 跌至 28.93，Pass@8 下滑 19.8 个点（75.4 → 55.6），解题路径熵下降 36.5%（1.846 → 1.173），每题不同正确路径数锐减 46.6%（2.643 → 1.412），直接印证了「反复自蒸馏压缩假设空间」的理论预测。
- **方法无关的通用预警能力**：将 $C_t$ 被动接入全部 6 种基线，警报均在准确率峰值前 1–4 轮触发；仅凭 $C_t$ 早停（无需验证集）即可将 6 种基线的平均 MATH 准确率从第 15 轮的 39.01 提升至 46.32，距 Oracle 最佳检查点（47.15）仅差 0.83 分。该规律同样在 Llama-3.1-8B（MATH）和 Qwen3-4B（MBPP 代码生成）上复现，替换为 OPT-125M 代理后权重 Spearman 相关性达 0.913，最终分数差异不超过 0.14。
- **计算开销极低且随主模型规模稀释**：代理体积固定为 160M，在 Qwen3-8B-Base 上每轮仅增加 1.9 PFLOPs（总开销 87.8 → 89.7，相对增量 +2.2%）；实测 GPU-hours 开销固定在约 0.35 小时，随主模型从 4B 扩至 14B，相对开销从 4.1% 降至 1.3%。

## 亮点与洞察
- **用「跨轮参考相减」换取对小代理欠拟合的理论鲁棒性**：表面上看，用 160M 小模型去拟合 8B 大模型生成的数据似乎会误差很大，但作者敏锐地通过 $\bar{\ell}(\mathcal{D}_t) - \bar{\ell}(\mathcal{D}_{t-1})$ 消除了共同基线误差，使 $p_t = p_{t-1}$ 时的零点精确无偏。这一技巧非常值得迁移到任何需要轻量代理评估分布漂移的场景（如在线数据去重或持续预训练）。
- **最令人「啊哈」的洞见在于把自进化退化还原为「信息耗尽后的自蒸馏」**：以往工作把退化归咎于奖励设计或多样性不足，但本文用数据处理不等式与精确 KL+熵变分解证明，只要闭环没有外部信息注入，更新最终一定会停止成为「学习」；这不仅解释了为何局部指标总滞后失效，也把「何时停止」与「如何挑选外部数据」统一到了同一套信息增益语言下。
- **正负双代理定向选数（$C_t^d$）具备很强的迁移潜力**：在主动学习、合成数据课程构建或 RLVR 难例挖掘中，都可以对当前模型的成功与失败样本各训一个极小的代理语言模型，用两者的 NLL 差值以极低成本从海量无标注题库中精准定位模型弱项。

## 局限与展望
- **依赖清晰的轮次边界与无监督验证器假设**：$C_t$ 的计算依赖相邻轮次数据集 $\mathcal{D}_{t-1}$ 与 $\mathcal{D}_t$ 的划分；在连续在线 RL（无明确轮次）场景中需人为切分 token 窗口。此外，实验均采用多数投票伪标签或精确答案匹配，若扩展到依赖已学习奖励模型的开放式任务，传统 reward hacking 问题仍可能影响绝对性能上限。
- **阈值选择仍具经验性**：虽然 $\tau = 0.1 C_1$ 在 $\alpha \in [0.05, 0.20]$ 区间表现稳健，但该常数并非由理论最优推导而来；在跨度极大的任务分布或极端长度偏移数据集上，仍可能需要重新校准代理拟合或阈值比例。
- **改进方向**：未来可探索将 $C_t$ 推广为在线滑动窗口的流式诊断器以直接适配异步 RL 训练，并将正负定向信息增益与工具反馈、形式化证明器等外部验证信号结合，实现自动化「闭环榨取 → 定向补数 → 再闭环」的多阶段持续进化。

## 相关工作与启发
- **vs R-Zero / R-Diverse**：R-Zero 建立零数据提问者—求解者共进化框架，R-Diverse 进一步在生成端引入多样性惩罚缓解「多样性幻觉」；但两者仍停留在单组件干预且缺乏全局停机判据。ATRI 在不改主循环的前提下提供系统级监控与双侧重加权，在 Qwen3-8B-Base 上较 R-Diverse 再提升 2.45 Math AVG 和 2.56 Overall AVG。
- **vs RAGEN（奖励方差监控）与策略熵监控**：RAGEN 通过奖励方差识别「Echo Trap」，另有工作通过策略熵追踪 RL 饱和；本文实证表明这些局部信号在多轮自进化中与真实准确率脱节，而数据集级的 $C_t$ 能在峰值前 1–4 轮稳定预警。
- **vs RHO-LOSS / DoReMi（小参考模型数据筛选）**：RHO-LOSS 和 DoReMi 依赖固定验证集或固定参考模型评估样本可学习性，无法追踪自进化中不断漂移的分布；ATRI 每轮用上一轮自身输出刷新轻量代理，天然适应非平稳闭环分布，并把样本加权与全局早停合二为一。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 从信息论第一性原理提出系统级「可学习信息增益」诊断与三阶段生命周期，视角清晰且直击闭环自进化退化的本质。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 10 个推理基准、6 种主流基线、两档模型规模及 Llama/MBPP/OPT 泛化与多项鲁棒性对照，证据链扎实完整。
- 写作质量: ⭐⭐⭐⭐⭐ 动机叙述层层递进，理论推导（KL+熵变分解、自蒸馏等价性）与工程实现紧密呼应，图表直观易懂。
- 价值: ⭐⭐⭐⭐⭐ $C_t$ 作为仅增加 1%–4% 开销的即插即用诊断与调控层，对所有自进化、自博弈及合成数据迭代训练管线都有直接的工程与方法论价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Self-Play Only Evolves When Self-Synthetic Pipeline Ensures Learnable Information Gain](../../ICML2026/llm_reasoning/self-play_only_evolves_when_self-synthetic_pipeline_ensures_learnable_informatio.md)
- [\[ICLR 2027\] Learning to Reason from Reference Samples Alone: Reinforced Adversarial Learning for Modern LLM Post-Training](learning_to_reason_from_reference_samples_alone_reinforced_adversarial_learning_.md)
- [\[ICLR 2027\] Diversifying RLVR Rollouts via First-Token Exploration](diversifying_rlvr_rollouts_via_first-token_exploration.md)
- [\[ICLR 2027\] Future-KL Regularized GRPO: Process-Level Credit Assignment from $f$-Divergence Regularization](future-kl_regularized_grpo_process-level_credit_assignment_from_f-divergence_reg.md)
- [\[ICLR 2027\] Teach Yourself Where to Look: On-Policy Attention Self-Distillation for Reasoning](teach_yourself_where_to_look_on-policy_attention_self-distillation_for_reasoning.md)

</div>

<!-- RELATED:END -->
