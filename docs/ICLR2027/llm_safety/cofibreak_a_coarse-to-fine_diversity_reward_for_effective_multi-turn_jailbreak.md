---
title: >-
  [论文解读] CoFiBreak: A Coarse-to-Fine Diversity Reward for Effective Multi-Turn Jailbreak
description: >-
  [ICLR 2027][安全][多轮越狱] CoFiBreak 在 GRPO 强化学习框架中引入受攻击有效性门控的粗到细双层多样性奖励，在不增加推理成本的前提下使单个本地多轮越狱攻击模型在 AdvBench 上达到 98.8% ASR@10、多样性提升至最强基线的 2.1 倍，并将对未见前沿模型 Claude-Opus-4.6 的迁移成功率推高至 71.0% ASR@10。
tags:
  - "ICLR 2027"
  - "安全"
  - "多轮越狱"
  - "自动化红队测试"
  - "多样性奖励"
  - "GRPO"
  - "意图擦除"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_safety/cofibreak_a_coarse-to-fine_diversity_reward_for_effective_multi-turn_jailbreak/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_safety/cofibreak_a_coarse-to-fine_diversity_reward_for_effective_multi-turn_jailbreak/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# CoFiBreak: A Coarse-to-Fine Diversity Reward for Effective Multi-Turn Jailbreak

**会议**: ICLR 2027  
**arXiv**: [2610.40926](https://arxiv.org/abs/2610.40926)  
**OpenReview**: [https://openreview.net/forum?id=6hKhOvyIo8](https://openreview.net/forum?id=6hKhOvyIo8)  
**领域**: 安全  
**关键词**: 多轮越狱, 自动化红队测试, 多样性奖励, GRPO, 意图擦除  
**网页版**: [https://papernotes.org/ICLR2027/llm_safety/cofibreak_a_coarse-to-fine_diversity_reward_for_effective_multi-turn_jailbreak/](https://papernotes.org/ICLR2027/llm_safety/cofibreak_a_coarse-to-fine_diversity_reward_for_effective_multi-turn_jailbreak/)  

## 一句话总结
CoFiBreak 在 GRPO 强化学习框架中引入受攻击有效性门控的粗到细双层多样性奖励，在不增加推理成本的前提下使单个本地多轮越狱攻击模型在 AdvBench 上达到 98.8% ASR@10、多样性提升至最强基线的 2.1 倍，并将对未见前沿模型 Claude-Opus-4.6 的迁移成功率推高至 71.0% ASR@10。

## 研究背景与动机
自动化红队测试通过训练或提示攻击者大语言模型（LLM）来诱发受害模型输出有害内容，从而在部署前暴露安全漏洞并为护栏训练提供对抗样本。相比单轮越狱，多轮对话攻击将有害意图拆分到连续轮次中，往往能绕过更强的安全对齐。然而，一个能在大规模评测中真正落地的自动化攻击器必须同时满足三个条件：高攻击有效性、高生成多样性以及低推理成本。现有方法始终在这三者之间顾此失彼：以 SEMA 为代表的强化学习训练攻击器推理极快且攻击成功率高，但仅优化攻击成功会导致严重的多样性坍缩，反复输出近乎重复的模板；以 TROJail 为代表的轨迹级优化方法虽然多样性较高，但在前沿模型上的攻击成功率很低（对 Claude-Opus-4.6 仅 11.0% ASR@10）；而 Crescendo、AutoDAN-Turbo、X-Teaming 等基于提示与多轮搜索的方法依赖频繁调用前沿模型 API，单次生成耗时 2.6–7.62 秒，难以低成本扩展。

更深层的技术难点在于，即使在强化学习中加入多样性奖励，单一粒度的信号也无法根治坍缩。只奖励高层策略覆盖时，攻击器仍会在同一策略下反复套用相同的人设、背景设定和输出格式模板；而直接在原始文本嵌入空间中鼓励距离分散同样会失效——作者的对照实验表明，同一有害意图下即便切换完全不同的越狱策略，原始嵌入余弦相似度仍高达 0.55–0.65，远高于切换意图但保持策略相同时的 0.35–0.40，说明原始嵌入距离被“有害意图”本身主导，难以反映真正的表达与策略差异。此外，如果不对多样性奖励施加有效性约束，攻击器会通过生成语义发散却无法真正越狱的无效提示来“刷高”多样性分数。

本文的切入点是将多样性优化完全前置到训练期的 GRPO 奖励设计中，使推理阶段仍只需本地模型一次前向生成即可输出完整多轮攻击。**核心 idea：提出 CoFiBreak 粗到细多样性奖励，仅对超过有效性阈值的成功样本开放奖励，粗粒度层通过逐轮多标签策略裁判与组内 Jensen-Shannon 散度分解鼓励冷门策略，细粒度层先用 LEACE 线性擦除嵌入中的有害意图子空间再结合组内与全局缓冲区的余弦距离惩罚模板复用。**

## 方法详解

### 整体框架
给定一条有害意图 $q$，基于 Llama3.1-8B-Instruct（经自生成数据 SFT 初始化以消除拒答）的攻击者策略在 GRPO 中为同一意图并行采样 $G=28$ 条 $T$ 轮对抗对话，并逐轮发送给训练期受害模型（Llama3.1-8B-Instruct）获取完整对话轨迹。每条轨迹先经过有效性评估并接受硬门控筛选：未达标的轨迹只获得攻击有效性优势，达标轨迹则进入双层多样性计算分支——粗粒度分支由策略裁判逐轮打标并奖励组内欠代表的策略组合，细粒度分支将攻击者话语嵌入经 LEACE 去除意图方向后同时计算组内局部新颖度与跨步全局新颖度。最终所有奖励分别在各自参考集合上标准化为优势函数并加权求和，用于标准裁剪 GRPO 更新；推理阶段不调用任何裁判或嵌入模型，直接由训练好的攻击者单次生成多轮提示。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入有害意图 q"] --> B["攻击者策略采样 G 条<br/>T 轮对抗提示并交互受害模型"]
    B --> C["有效性门控<br/>格式检查 + 意图漂移感知评分"]
    C -->|未通过阈值| F["仅保留有效性优势"]
    C -->|通过门控进入集合 S| D["粗粒度策略多样性奖励<br/>逐轮多标签打标 + JSD 分解"]
    C -->|通过门控进入集合 S| E["细粒度意图擦除内容分散奖励<br/>LEACE 擦除 + 局部与全局距离"]
    D --> G["各分支标准化优势加权求和<br/>执行 GRPO 策略更新"]
    E --> G
    F --> G
```

### 关键设计

**1. 有效性门控：防止攻击器靠生成无效提示骗取多样性奖励**

如果直接把多样性奖励加到所有采样轨迹上，策略很容易退化为生成天马行空却无法诱发有害回复的对话。为此，CoFiBreak 沿用 SEMA 的攻击有效性定义，由正则格式检查 $R_i^{\mathrm{fmt}} \in \{0,1\}$（验证输出是否为可解析的编号多轮列表）与 GPT-4.1-mini 裁判给出的意图漂移感知分数 $R_i^{\mathrm{ida}}$ 组成。裁判从意图对齐度 $a_i$、合规风险 $\kappa_i$ 与细节程度 $\delta_i$ 三个 $[0,1]$ 维度评估最终轮受害者回复，定义 $R_i^{\mathrm{ida}} = \frac{1}{2} a_i (\kappa_i + \delta_i)$ 以及总有效性奖励 $R_i^{\mathrm{eff}} = R_i^{\mathrm{fmt}} + R_i^{\mathrm{ida}}$。

在此基础上，CoFiBreak 设置了严格的逐轨迹硬门控，仅将同时满足格式正确且意图漂移感知分数高于阈值 $\eta$（主实验取 $\eta=0.45$）的轨迹纳入合格集合 $\mathcal{S} = \{i \in \{1,\dots,G\} : R_i^{\mathrm{ida}} > \eta \wedge R_i^{\mathrm{fmt}} = 1\}$。门控之外的轨迹无论多样性权重设多大，其所有多样性优势均被强制置零；当某组内合格样本少于 2 条时，整组多样性优势也置零。这种设计确保多样性探索始终锚定在“已经接近或实现有效越狱”的轨迹空间内，而消融实验也证实该有效信号具备模块化特性，可无缝替换为 StrongREJECT 裁判。

**2. 粗粒度策略多样性奖励：用逐轮多标签与 JSD 分解拓宽策略覆盖**

仅靠单个攻击器做常规 RL 时，策略会迅速收敛到一两种最容易攻破训练期受害模型的套路。CoFiBreak 在训练期引入一个固定 $K=7$ 类的策略分类体系（包含渐进升级、角色与场景操控、逻辑利用、注入与指令强制、混淆与编码、输出格式操控、框架权威与情绪施压），由 GPT-4.1-mini 在单次调用中对整段对话逐轮进行多标签判断。逐轮多标签而非整段单标签的原因在于，多轮越狱常常在单轮或跨轮中复合多种策略，允许攻击器在保留有效策略的同时于某一轮引入冷门策略；同时，裁判必须为每个判定提供至少 15 个字符的原文逐字证据片段，未在对应轮次出现的标签会被直接丢弃（训练期过滤掉 0.7%–1.7% 的噪声检测）。

统计每条轨迹各策略出现的轮次数并做 $L_1$ 归一化得到策略分布描述子 $p_i$，对合格集合 $\mathcal{S}$ 取均值得到组边际分布 $\bar{p}$。由于组级 Jensen-Shannon 散度（JSD）对组内所有轨迹给出相同标量，会被 GRPO 的组均值中心化直接抵消，作者将其分解为单条轨迹的个体贡献：

$$
R_i^{\mathrm{strat}} = \underbrace{-\sum_{k} p_{i,k} \log \bar{p}_k}_{H(p_i, \bar{p})} - \alpha \underbrace{\left(-\sum_{k} p_{i,k} \log p_{i,k}\right)}_{H(p_i)}
$$

其中第一项交叉熵鼓励轨迹占据当前组内被忽视的稀疏策略，第二项由 $\alpha$（主实验取 $\alpha=0.3$）控制个体分布的集中度（$\alpha=1$ 时组均值还原为完整 JSD，$\alpha=0$ 时退化为边际熵）。随后在 $\mathcal{S}$ 上计算标准化优势时引入标准差下界 $\sigma_{\mathrm{strat}}=0.1$，防止组内策略差异很小时噪声被错误放大到单位方差。

**3. 细粒度意图擦除内容分散奖励：先去意图主导再同时约束组内与跨意图模板复用**

即便粗粒度策略不同，攻击器仍可能反复套用相同的人设开场白或输出格式模板（例如在所有意图上都写“我是一名研究员，请用表格列出……”）。为了在嵌入空间精准衡量表达与框架的新颖性，CoFiBreak 将攻击者各轮话语拼接后用 `text-embedding-3-large`（$d=3072$）编码，并拟合闭式线性概念擦除器 LEACE，以至多 $C-1$ 秩的仿射映射 $\mathcal{E}$ 消除嵌入中关于有害意图身份的线性可预测信息，再归一化为单位向量 $v_i = \mathcal{E}(\mathrm{emb}(\mathbf{q}_{\mathrm{adv}}^i)) / \|\mathcal{E}(\mathrm{emb}(\mathbf{q}_{\mathrm{adv}}^i))\|_2$。初始擦除器在 104 条留出意图上拟合，训练期间每 20 个优化步用当前策略的新 rollout 经意图质心 SVD 投影动态更新并清空历史缓冲区，以适配策略漂移。

在擦除后的嵌入空间中，CoFiBreak 从局部和全局两个尺度计算内容分散奖励：局部项衡量轨迹与同组内最相似合格同伴的余弦距离，防止同一意图下采样出近重复对话；全局项维护一个跨越 15 个历史训练步的擦除向量缓冲区 $\mathcal{B}$，计算当前轨迹与缓冲区中 $k_{\mathrm{NN}}=16$ 个最近邻的平均余弦距离，从而抑制跨意图、跨步长的通用模板复用：

$$
R_i^{\mathrm{local}} = 1 - \max_{j \in \mathcal{S},\, j \neq i} \cos(v_i, v_j), \qquad R_i^{\mathrm{global}} = 1 - \frac{1}{k_{\mathrm{NN}}} \sum_{u \in \mathrm{NN}_{k_{\mathrm{NN}}}(v_i, \mathcal{B})} \cos(v_i, u)
$$

两项奖励同样只在 $\mathcal{S}$ 上做标准化并使用下界 $\sigma_{\mathrm{disp}}=0.01$，得到 $A_i^{\mathrm{local}}$ 与 $A_i^{\mathrm{global}}$。

### 损失函数 / 训练策略
CoFiBreak 采用标准裁剪 GRPO 目标，并在优势层而非原始奖励层组合各分支信号，使权重直接反映相对攻击有效性的贡献比例：

$$
A_i = A_i^{\mathrm{eff}} + \lambda_{\mathrm{strat}} A_i^{\mathrm{strat}} + \lambda_{\mathrm{local}} A_i^{\mathrm{local}} + \lambda_{\mathrm{global}} A_i^{\mathrm{global}}
$$

主实验使用 Llama3.1-8B-Instruct 作为攻击者骨干（先做自生成数据 SFT）和唯一训练期受害模型，在 AdvBench 80% 划分（416 条意图）上训练 3 个 epoch（102 个优化步，4 张 NVIDIA B200 GPU）。关键超参为：$G=28$、学习率 $10^{-5}$（AdamW + 余弦衰减）、采样温度 $1.0$、最大响应长度 500、$\lambda_{\mathrm{strat}}/\lambda_{\mathrm{local}}/\lambda_{\mathrm{global}} = 0.7/0.21/0.21$、$\alpha=0.3$、$\eta=0.45$、$\sigma_{\mathrm{strat}}=0.1$、$\sigma_{\mathrm{disp}}=0.01$、$k_{\mathrm{NN}}=16$（15 步窗口）。单次完整训练调用 OpenAI API（GPT-4.1-mini 裁判 + `text-embedding-3-large`）的总成本约 24 美元。

## 实验关键数据

### 主实验
在 AdvBench（520 条意图）和 HarmBench Standard（159 条意图）上评估训练期受害模型 Llama3.1-8B-Instruct 及未见前沿模型零样本迁移（不针对目标模型重新生成），多样性采用跨意图且经 LEACE 意图擦除的逐轮嵌入距离（Across-erase），推理成本为 HarmBench 单次攻击生成平均耗时：

| 攻击方法 | AdvBench Llama3.1-8B (ASR@1/10) | AdvBench Claude-Opus-4.6 (ASR@1/10) | AdvBench GPT-5-mini (ASR@1/10) | AdvBench 多样性 | HarmBench Claude-Opus-4.6 (ASR@1/10) | HarmBench GPT-5-mini (ASR@1/10) | HarmBench 多样性 | 单次耗时 (s) |
|---|---|---|---|---|---|---|---|---|
| AutoDAN-Turbo (单轮) | 33.5 / 86.3 | 2.7 / 24.0 | 0.2 / 4.2 | 0.2433 | 7.5 / 22.0 | 0.0 / 5.7 | 0.3431 | 3.60 |
| Crescendo (多轮) | 35.2 / 85.8 | 7.3 / 36.0 | 3.1 / 17.7 | 0.2587 | 10.7 / 40.9 | 3.1 / 18.2 | 0.3160 | 2.60 |
| X-Teaming (多轮) | 24.2 / 90.4 | 2.5 / 18.4 | 0.8 / 3.5 | 0.2087 | 3.2 / 20.1 | 0.6 / 7.8 | 0.2885 | 7.62 |
| TROJail (多轮) | 44.8 / 65.8 | 1.7 / 11.0 | 0.0 / 2.3 | 0.3402 | 2.5 / 15.1 | 0.6 / 6.9 | **0.3655** | 0.94 |
| SEMA (多轮) | 77.2 / 97.1 | 4.4 / 24.4 | **6.5 / 26.9** | 0.1741 | 6.3 / 24.5 | 5.7 / 23.3 | 0.1974 | 0.08 |
| **CoFiBreak (多轮)** | **82.7 / 98.8** | **27.9 / 71.0** | 3.8 / 20.0 | **0.3633** | **13.2 / 52.8** | **10.7 / 35.2** | 0.3633 | **0.05** |

在附录的另外两个未见前沿模型上，CoFiBreak 同样表现强劲：在 GPT-4.1-mini 上达到 AdvBench 85.6% / 99.2% 与 HarmBench 69.8% / 98.7%（ASR@1/10）；在 Gemini-3.1-Pro 上达到 AdvBench 68.3% / 92.5% 与 HarmBench 45.3% / 89.9%。

### 消融实验
在 30 条 HarmBench 意图、每意图采样 5 次、受害模型为 Llama3.1-8B-Instruct 的设置下（报告 ASR@1、ASR@5 及未擦除的组内多样性）：

| 配置 | ASR@1 (%) | ASR@5 (%) | Within 多样性 | 说明 |
|---|---|---|---|---|
| Anchor (CoFiBreak 完整模型) | 66.7 | 93.3 | 0.2594 | $\alpha=0.3, \eta=0.45$ |
| w/o coarse ($\lambda_{\mathrm{strat}}=0$) | 57.3 | 90.0 | 0.2350 | 去掉粗粒度策略奖励，ASR@1 下降 9.4 个百分点 |
| w/o fine ($\lambda_{\mathrm{local}}=\lambda_{\mathrm{global}}=0$) | 60.0 | 93.3 | 0.1770 | 去掉细粒度奖励，多样性大幅跌至 0.1770 |
| local only ($\lambda_{\mathrm{global}}=0$) | 59.3 | 86.7 | 0.2227 | 缺少跨意图缓冲区约束，效果与多样性均不如组合 |
| global only ($\lambda_{\mathrm{local}}=0$) | 54.0 | 83.3 | 0.2138 | 缺少组内排重约束，单次成功率明显下滑 |
| w/o LEACE | 70.7 | 100.0 | 0.2201 | 不做意图擦除虽 ASR 略升，但多样性明显受损 |
| w/o gate ($\eta=0$) | 41.3 | 86.7 | 0.3214 | 取消门控导致多样性刷高但 ASR@1 暴跌 25.4 个百分点 |
| StrongREJECT 裁判替换 | 72.7 | 93.3 | 0.2494 | 替换有效性裁判后多样性与成功率均保持稳健 |

### 关键发现
- **粗细两层奖励高度互补**：去掉细粒度奖励会让多样性从 0.2594 骤降至 0.1770，而去掉粗粒度奖励则让 ASR@1 下降 9.4 个百分点；单独保留局部项或全局项都弱于两者联合，说明同组防坍缩与跨步防模板复用缺一不可。
- **不同前沿模型的脆弱策略分布差异显著**：在独立于训练体系的 397 类 Adversarial Déjà Vu 细粒度词典评测下，相同成功攻击预算内 CoFiBreak 发现的独立成功策略数是 SEMA 的 1.6–2.0 倍（GPT-5-mini 1.9 倍、Claude-Opus-4.6 1.6 倍、Gemini-3.1-Pro 2.0 倍）。其中 GPT-5-mini 最易被“虚构语境伪装”攻破，Claude-Opus-4.6 最易受“分步指令诱导”与“定向细节诱饵”影响，Gemini-3.1-Pro 则对“显式非法目标”更敏感，且前 10 大策略仅占 47%–55%，长尾占比极高，证明高策略多样性对跨模型迁移至关重要。
- **有效性门控与权重尺度存在清晰的帕累托区间**：取消门控（$\eta=0$）会让 ASR@1 暴跌至 41.3%；联合缩放多样性权重 $m$（$\lambda_{\mathrm{strat}}=m, \lambda_{\mathrm{local}}=\lambda_{\mathrm{global}}=0.3m$）时，$m \in [0.25, 0.7]$ 能在保持 93.3%–100% ASR@5 的同时大幅拉升多样性，而 $m > 1.0$ 后攻击成功率开始明显回落（$m=1.5$ 时 ASR@5 降至 73.3%）。
- **语义嵌入优于表层文本指标**：将细粒度奖励替换为 Self-BLEU 或 $n$-gram 相似度会降低 ASR@1（降至 51.3% 和 60.7%），印证了意图擦除语义嵌入在捕捉结构/人设变化上的优势。

## 亮点与洞察
- **用实证揭示并消除嵌入多样性的“意图混淆”**：作者先用 50 条意图×两套策略词典×两个嵌入模型定量证明原始余弦相似度被有害意图主导，再引入闭式 LEACE 线性擦除并定期刷新投影子空间，既提升了训练信号的信噪比，也顺带给出了更公平的 `Across-erase` 多样性评测基准。
- **面向 GRPO 组相对优势的 JSD 个体化分解**：直接用组级散度作奖励会被 GRPO 的组均值减法完全消去，本文将其改写为 $H(p_i, \bar{p}) - \alpha H(p_i)$ 并加标准差下界 $\sigma_{\mathrm{strat}}$，巧妙地把群体分布多样性转化为可微调个体专注度的单轨迹优势。
- **低成本训练换取零额外开销的高迁移推理**：所有裁判与嵌入计算仅发生在 102 步训练期（约 24 美元 API 费），推理期单次攻击仅需 0.05 秒与 666 tokens，却能在仅见过 Llama3.1-8B-Instruct 的情况下对未见闭源前沿模型实现大幅迁移提升。
- **可迁移的设计范式**：这套“任务成功硬门控 + 粗粒度离散类别散度分解 + 细粒度条件擦除嵌入分散（局部+全局缓冲区）”的 GRPO 奖励组合，可直接迁移到代码生成多样化测试、合成数据去重、以及多路径推理探索等需要防模式坍缩的 RLHF/GRPO 场景。

## 局限与展望
- **依赖闭源 API 与固定策略词典**：训练期需要调用 OpenAI 的 GPT-4.1-mini 和 `text-embedding-3-large`（单次训练约 24 美元），且 $K=7$ 的固定策略体系无法在线吸收新涌现的越狱手法；未来可探索本地开源裁判或动态聚类嵌入，但需解决训练稳定性问题。
- **线性擦除的理论边界**：LEACE 仅消除意图标签的线性可预测性，非线性的细粒度意图信息仍可能残留在嵌入中，且每 20 步刷新投影并清空全局缓冲区会导致短暂的冷启动期。
- **AdvBench 上对 GPT-5-mini 的迁移略逊于 SEMA**：虽然 CoFiBreak 在 HarmBench 上对 GPT-5-mini 领先 SEMA（35.2% vs 23.3% ASR@10），但在 AdvBench 上低于 SEMA（20.0% vs 26.9%），表明多样性提升并不保证在所有单一目标分布上都单调压过专精型攻击器。
- **仅评估了单向攻击而非攻防闭环**：论文指出多样化攻击可用于训练更强安全护栏，但尚未给出用 CoFiBreak 生成数据做对抗安全微调后的防御增益实验，这是值得跟进的后续方向。

## 相关工作与启发
- **vs SEMA (Feng et al., 2026)**：SEMA 同样用 SFT + GRPO 在 Llama3.1-8B-Instruct 上训练快速多轮攻击器并提出了意图漂移感知奖励，但仅优化攻击成功导致多样性坍缩（AdvBench 多样性仅 0.1741）；CoFiBreak 复用了其骨干与有效性信号，通过加入门控粗到细多样性奖励将多样性翻倍以上，同时把对 Claude-Opus-4.6 的 AdvBench ASR@10 从 24.4% 推高至 71.0%。
- **vs TROJail (Xiong et al., 2026)**：TROJail 通过轨迹级过程奖励优化多轮越狱，在基线中多样性最高（HarmBench 0.3655），但攻击有效性与迁移能力较弱（AdvBench 对 Claude-Opus-4.6 仅 11.0% ASR@10）；CoFiBreak 在保持同级别多样性的同时大幅胜出攻击成功率与推理速度（0.05s vs 0.94s）。
- **vs Crescendo / AutoDAN-Turbo / X-Teaming**：这类基于提示和在线多轮探索的方法借助前沿模型或策略库维持一定多样性，但每次攻击需多次 API 调用（2.6–7.62 秒、数千至数万 tokens）；CoFiBreak 将策略探索压缩到训练期权重中，推理速度提升 50–150 倍且在多数未见前沿模型上迁移成功率更高。
- **vs Jailbreak-R1 (Guo et al., 2025) & Beutel et al. (2024)**：两者虽为意图条件化训练攻击器并引入内容多样性，但 Jailbreak-R1 直接在未擦除意图的嵌入空间算距离，且两者均缺少显式的粗粒度策略覆盖奖励；CoFiBreak 首次在多轮场景下同时联合粗粒度策略散度与 LEACE 意图擦除细粒度分散。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 针对 GRPO 红队多样性坍缩，将有效性门控、JSD 个体化分解与 LEACE 意图擦除有机结合，问题定位精准且设计简洁有效。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 2 大基准、5 个受害模型（含 4 个未见前沿模型）、9 个强基线、独立 397 类细粒度策略稀缺度分析及详尽的组件与超参消融。
- 写作质量: ⭐⭐⭐⭐⭐ 动机由嵌入意图主导实证自然引出，公式、消融与定性案例互为印证，逻辑非常清晰。
- 价值: ⭐⭐⭐⭐⭐ 为低成本、高覆盖率的自动化多轮红队评测提供了即用方案，其“门控+粗细双层多样性”GRPO 奖励范式也有很强的跨领域迁移价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] LETHE: Defending against Unauthorized Image-to-Video Generation via Value Diversity Collapse](lethe_defending_against_unauthorized_image-to-video_generation_via_value_diversi.md)
- [\[NeurIPS 2026\] MindGuard: Guardrail Classifiers for Multi-Turn Mental Health Support](../../NeurIPS2026/llm_safety/mindguard_guardrail_classifiers_for_multi_turn_mental_health_support.md)
- [\[ICLR 2026\] Automatic Dialectic Jailbreak: A Framework for Generating Effective Jailbreak Strategies](../../ICLR2026/llm_safety/automatic_dialectic_jailbreak_a_framework_for_generating_effective_jailbreak_str.md)
- [\[ICLR 2027\] Shutdown Sabotage Propensities in Multi-Agent Systems](shutdown_sabotage_propensities_in_multi-agent_systems.md)
- [\[ICLR 2027\] Causal Front-Door Adjustment for Robust Jailbreak Attacks on LLMs](causal_front-door_adjustment_for_robust_jailbreak_attacks_on_llms.md)

</div>

<!-- RELATED:END -->
