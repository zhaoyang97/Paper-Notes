---
title: >-
  [论文解读] Synthetic Pre-pretraining Survives Scale, but Not as a Grammatical Prior
description: >-
  [ICLR 2027][预训练][合成预预训练] 本文首次在 500M–7B 参数量、最高 100B 预训练 token、4 种真实多领域数据配比和 5 类合成任务上系统评估了合成预预训练（PPT），证明其下游收益和 token 效率提升在规模化后依然稳健（3B 规模至少节省 21B token），但收益机制并非此前认为的“语法先验”，而是由长程位置检索能力驱动。
tags:
  - "ICLR 2027"
  - "预训练"
  - "合成预预训练"
  - "大模型规模化"
  - "长程检索"
  - "语法先验"
  - "预训练数据配比"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_pretraining/synthetic_pre-pretraining_survives_scale_but_not_as_a_grammatical_prior/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_pretraining/synthetic_pre-pretraining_survives_scale_but_not_as_a_grammatical_prior/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Synthetic Pre-pretraining Survives Scale, but Not as a Grammatical Prior

**会议**: ICLR 2027  
**arXiv**: [2609.39827](https://arxiv.org/abs/2609.39827)  
**OpenReview**: [https://openreview.net/forum?id=P8cMuhbbfz](https://openreview.net/forum?id=P8cMuhbbfz)  
**代码**: [https://github.com/gucci-j/verify-ppt-at-scale](https://github.com/gucci-j/verify-ppt-at-scale)  
**领域**: 预训练  
**关键词**: 合成预预训练, 大模型规模化, 长程检索, 语法先验, 预训练数据配比  
**网页版**: [https://papernotes.org/ICLR2027/llm_pretraining/synthetic_pre-pretraining_survives_scale_but_not_as_a_grammatical_prior/](https://papernotes.org/ICLR2027/llm_pretraining/synthetic_pre-pretraining_survives_scale_but_not_as_a_grammatical_prior/)  

## 一句话总结
本文首次在 500M–7B 参数量、最高 100B 预训练 token、4 种真实多领域数据配比和 5 类合成任务上系统评估了合成预预训练（PPT），证明其下游收益和 token 效率提升在规模化后依然稳健（3B 规模至少节省 21B token），但收益机制并非此前认为的“语法先验”，而是由长程位置检索能力驱动。

## 研究背景与动机
大语言模型的预训练（PT）往往需要消耗数十万亿 token，计算成本极高。近期研究（如 Hu et al., 2025；Mita et al., 2026）发现，在正式自然语言预训练之前增加一个极短的合成非自然语言热身阶段——即预预训练（Pre-pretraining, PPT），例如在交错括号形式语言 $k$-Shuffle Dyck 上训练少量步数，可以显著提升后续预训练的 token 效率与下游表现。主流解释认为，PPT 帮助模型在接触自然语言词汇之前先习得了一种“语法先验（grammatical prior）”，这种层级结构归纳偏置会迁移到自然语言句法学习中。

然而，PPT 在现代大模型训练中是否真正实用，一直缺少大规模实证检验。既往工作在三个关键维度上偏离了真实预训练场景：第一，模型规模均不超过 1B 参数，而 2B–7B 及以上的 Transformer 本身就能通过标准梯度下降学会层级抽象，大容量可能令 PPT 变得多余；第二，预训练预算大多止步于 2B token 以内且使用极小 batch（如 32），观察到的提升很可能只是高噪声下的短暂初始化红利，会在长程优化中被稀释；第三，此前仅在 C4 这类纯网页语料上验证，而现代预训练配比（如 SmolLM3、OLMo3、Marin）混合了大量富含嵌套结构与严格规则的代码和数学数据，它们可能已经提供了类似的结构信号。

为了回答“PPT 能否经受规模化检验”以及“它到底靠什么起作用”，本文构建了一套覆盖模型规模、训练预算、真实数据配比与合成任务类型的四维系统评测框架，并将语言学评测（BLiMP 语法可接受度、Verbatim Retrieval 逐字检索）与 10 项通用下游基准结合分析。**核心 idea：通过 500M–7B 参数量与最高 100B token 的对照实验验证 PPT 的规模持久性，并用形式语言与非形式合成任务的对比拆解其机理——证明 PPT 真正注入的是跨长上下文定位并检索早期 token 的能力，而非自然语言语法先验。**

## 方法详解

### 整体框架
本文并非提出一种新的模型架构，而是设计了一套严格受控的“合成预预训练—大规模预训练—双维能力诊断”实验与分析框架。在固定相同 SmolLM3 架构、分词器、大 batch 与学习率调度的前提下，所有模型从同一随机初始化 $\theta_0$ 出发：基线直接进入自然语言预训练（PT-Only），而 PPT 分支先在极小预算（500 步，约 1.05B token）的合成语料或同分布控制语料上最小化负对数似然得到 $\theta_{\text{PPT}}$，随后重置优化器状态与学习率调度器，以 $\theta_{\text{PPT}}$ 初始化并进入 21B–100B token 的正式预训练。训练结束后，模型在通用下游基准和语言学诊断基准上每隔 1K 步接受配对评估，以区分“语法先验”与“长程检索”两种机制假设。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["随机初始化 θ0<br/>SmolLM3 500M/1B/3B/7B"] --> B["多类型 PPT 任务设计<br/>500 步 / 1.05B tokens"]
    A -->|无热身对照| C["规模化与多配比 PT 矩阵<br/>21B–100B tokens"]
    B -->|加载 θ_PPT 并重置优化器| C
    C --> D["双维能力诊断与多检查点评估<br/>10 项下游 + BLiMP + 逐字检索"]
    D --> E["机制归因分析<br/>长程位置检索 vs 语法先验"]
```

### 关键设计

**1. 多类型 PPT 任务设计：剥离“形式语法”与“长程检索”变量**

既有研究多将有效 PPT 任务等同于具备层级语法的形式语言，导致无法区分增益究竟来自“层级语法结构”还是“序列依赖本身”。为此，本文在同一实验协议下并行构造了五类 PPT 语料：两类形式语言（交错括号语言 $k$-Shuffle Dyck，以及带显式配对标记、消除开括号歧义的 MP-Struct Core）、两类无形式语法的结构化合成任务（要求去重并保序的 Set，以及按局部邻域规则迭代演化状态的神经细胞自动机 NCA），再加一个从当前预训练语料中采样不相交片段的同分布文本对照组（Control）。

其中 Control 专门用于隔离“多训练了 500 步优化”的额外步数红利，而 Set 与 NCA 则在无形式语法的条件下进一步拆解了位置检索的作用：NCA 需要定位前序状态中对应网格单元并复现演化，而 Set 只需维护“某 token 是否出现过”的集合状态，不需要回溯到特定历史位置。所有合成语料均以三位整数形式输出，使每个整数映射为固定长度的 BPE 子词，从而精准填满 4,096 token 的上下文窗口。

**2. 规模化与多配比 PT 矩阵：贴近真实大模型训练条件**

针对以往工作停留在 ≤1B 参数、≤2B token、小 batch 和纯网页文本的局限，本文将实验网格扩展到 500M、1B、3B 和 7B 四个参数规模，并采用两级预训练预算：标准预算保持 10K 步，但将全局 batch 扩大到 512 条序列（每步约 2.1M token，4,096 上下文），总计 21B token，比既往研究高出 12.8–25.6 倍；扩展预算在 3B 规模推进至 100B token（47,684 步，约 33 tokens/param，超过 Chinchilla 计算最优配比），并在 7B 规模推进至 75.5B token。

在预训练数据维度，除了作为基准的纯网页语料 C4，本文纳入了三套公开且配比透明的现代 Stage 1 多领域混合语料：网页主导的 Marin（92.6% 网页、6.1% 代码、1.3% 数学）、高代码数学占比的 SmolLM3（79.8% 网页、12.0% 代码、3.0% 数学）以及最偏 STEM 的 OLMo3（76.9% 网页、12.6% 学术 PDF、7.1% 代码、3.4% 数学）。此外，在 3B Marin 上进一步设计了 17% Math、纯 DCLM、纯 FineWeb-Edu 和去除网页的 Marin\DCLM 消融，直接检验代码/数学结构是否会替代 PPT。

**3. 双维能力诊断与多检查点评估：避免单点噪声并检验机制假设**

为了严格检验 Hu et al. (2025) 提出的“语法先验”假说，本文同时在通用能力与语言学能力两个维度展开评测。通用能力涵盖 4 大类共 10 项基准：阅读理解（RACE、ReCoRD）、科学问答（SciQ、ARC-Easy、OpenBookQA）、常识推理（HellaSwag、PIQA、COPA、SocialIQA）和语言建模（LAMBADA）。语言学能力沿用原假说的两项核心指标：评估 12 类句法/形态/语义最小对的 BLiMP，以及要求模型复述上下文中先前出现名词列表的逐字检索（Verbatim Retrieval，以全序列平均负对数似然 NLL 衡量，越低越好）。

针对预训练过程中评测指标波动大的问题，本文发现单检查点（如仅看第 10K 步）在 BLiMP 上极不可靠——12 组实验中有半数与后半程均值符号相反。因此，实验每 1K 步评测一次，报告训练后半段（5K–10K 步，共 6 个检查点）相对 PT-Only 的配对差值均值与标准差，并定义“均值超过标准差”为稳定增益（stable gain）；同时在 3B Marin 上补充 3 组随机种子验证，确保结论不受单次初始化或单检查点方差干扰。

### 损失函数 / 训练策略
PPT 与 PT 阶段均优化标准自回归负对数似然损失：

$$\mathcal{L}(\theta; \mathcal{D}) = \mathbb{E}_{x \sim \mathcal{D}} \left[ -\sum_{t=1}^{|x|} \log p_{\theta}(x_t \mid x_{<t}) \right]$$

全系列模型均采用 SmolLM3 架构（GQA，4 个 KV 头，RoPE 基频 50,000，词表 128,256，权重共享）与 bfloat16 精度，使用 FlashOptim 的 `flash_adamw`（$\beta_1=0.9, \beta_2=0.95$，weight decay 0.1，梯度裁剪 1.0）及 Warmup-Stable-Decay（WSD）学习率调度（线性预热 1K/2K 步，末尾 10% 余弦衰减；500M–3B 峰值学习率 $5\times 10^{-4}$，7B 为 $3\times 10^{-4}$）。在 16 张 A100 40GB 上，3B 模型的 500 步 PPT 仅耗时 3 小时 32 分钟（约 56.5 GPU 小时），仅占 21B PT 阶段总耗时的 4.74%。

## 实验关键数据

### 主实验
表 1 汇总了 500M–3B 规模下标准 21B 预算中，$k$-Shuffle Dyck PPT 与 Control 相对 PT-Only 在 10 项下游任务均值、BLiMP 和逐字检索（Verbatim NLL）上的后半程（5K–10K 步）配对差值；表 2 汇总了 3B（最高 100B token）与 7B（最高 75.5B token）的扩展预算结果。

| 规模 / 数据配比 | 下游均值 Δ (Dyck) | 下游均值 Δ (Control) | BLiMP Δ (Dyck) | Verbatim NLL Δ ↓ (Dyck) |
|---|---|---|---|---|
| 500M / C4 | +0.28 ± 0.23 | -0.60* | -0.56 ± 0.99 | -0.064 ± 0.047 |
| 500M / SmolLM3 | +0.98 ± 0.94 | -0.21* | -0.28 ± 2.02 | -0.020 ± 0.036 |
| 500M / OLMo3 | +0.66 ± 0.62 | -0.24* | +0.64 ± 1.02 | -0.066 ± 0.072 |
| 500M / Marin | +1.39 ± 0.57 | +0.54* | +0.26 ± 1.36 | -0.084 ± 0.033 |
| 1B / C4 | +2.23 ± 0.73 | +0.47* | +0.34 ± 1.03 | -0.058 ± 0.027 |
| 1B / SmolLM3 | +1.72 ± 0.47 | +0.42* | +0.71 ± 1.19 | -0.058 ± 0.049 |
| 1B / OLMo3 | -0.47 ± 0.68 | -0.31* | +4.10 ± 1.91 | -0.023 ± 0.034 |
| 1B / Marin | +2.00 ± 0.33 | +0.85* | +1.61 ± 1.76 | -0.039 ± 0.021 |
| 3B / C4 | +1.32 ± 0.55 | +0.01* | +1.66 ± 1.77 | -0.093 ± 0.028 |
| 3B / SmolLM3 | +1.75 ± 0.35 | +0.37* | +0.67 ± 1.93 | -0.030 ± 0.046 |
| 3B / OLMo3 | +0.04 ± 1.21 | +0.13* | +0.05 ± 1.67 | -0.056 ± 0.071 |
| 3B / Marin | +1.95 ± 0.54 | +0.12* | -0.27 ± 0.97 | -0.073 ± 0.024 |

*注：Control 列的下游均值为按附录 Table 7 中 10 项基准差值等权计算参考值（原文正文报告按规模汇总的 Control 均值分别为 500M -0.2、1B +0.4、3B +0.2，⚠️ 精确类别加权口径以原文 Figure 2 为准）；Dyck 列数值取自正文 Table 2 与附录 Table 9。*

| 扩展规模与语料 | PT 预算 | 下游均值 Δ (Dyck vs PT-Only) | BLiMP Δ | Verbatim NLL Δ ↓ | 关键 token 效率 |
|---|---|---|---|---|---|
| 3B / C4 | 21B → 100B | +1.2 → +1.6（均值 +1.0） | +3.0 → -15.5 | -0.039 → +0.008 | 100B 仍保持 +1.6 增益 |
| 3B / Marin | 21B → 100B | +1.1 → +1.2（均值 +1.3） | -3.1 → -0.6 | -0.015 → -0.039 | 63B 达 62.3，超越 PT-Only 84B 的 62.0（省 ≥21B token） |
| 7B / Marin | 21B → 75.5B | +0.5 → +1.0（均值 +0.6） | -0.2 → -1.1 | +0.008 → -0.029 | 全 4 个预算点均为正增益，75.5B 增益最大 |

### 消融实验
在 3B 规模下，本文分别对 Marin 数据配比（表 3a）和五类 PPT 任务（表 3b，4 种配比平均）进行了系统消融（5K–10K 步相对 PT-Only 的配对差值）：

| 消融维度 / 配置 | RC | Sci. QA | CR | LM | 下游均值 | BLiMP (%) | Verbatim NLL ↓ | 说明 |
|---|---|---|---|---|---|---|---|---|
| **(a) PT 数据配比（3B Marin, Dyck）** | | | | | | | | |
| Marin (full, 92.6% Web) | +0.6 | +2.3 | +1.8 | +3.1 | +1.9 ± 0.5 | -0.3 ± 1.0 | -0.073 ± 0.024 | 完整多领域配比基准 |
| 17% Math (76.9% Web) | +1.0 | +2.2 | +1.8 | +3.1 | +2.0 ± 0.3 | -0.3 ± 1.6 | -0.024 ± 0.014 | 数学占比增至 13×，收益无衰减 |
| DCLM only (100% Web) | +0.8 | +1.6 | +1.6 | +2.1 | +1.5 ± 0.3 | +0.0 ± 2.0 | -0.054 ± 0.043 | 仅保留网页文本，保留绝大部分收益 |
| FineWeb-Edu only | +0.5 | +0.0 | +1.9 | +1.5 | +1.0 ± 0.4 | -1.5 ± 3.9 | -0.042 ± 0.050 | 替换为教育网页语料仍有效 |
| Marin \ DCLM (0% Web) | +0.4 | +0.6 | -0.9 | +0.6 | +0.2 ± 0.5 | +0.4 ± 1.4 | -0.012 ± 0.041 | 去除网页后（82% 代码+18% 数学）收益崩塌 |
| **(b) PPT 任务类型（3B，4 配比均值）** | | | | | | | | |
| PT-Only (绝对分数) | 50.7 | 50.1 | 55.9 | 40.8 | 49.4 | 79.0 | 3.308 | 无热身基线 |
| $k$-Shuffle Dyck（形式） | +1.1 | +1.3 | +0.9 | +1.7 | +1.3 | +0.5 | -0.063 | 3/4 配比提升；需长程括号匹配 |
| MP-Struct Core（形式） | +0.7 | +0.9 | +0.7 | +1.5 | +0.9 | +0.6 | -0.044 | 3/4 配比提升；带显式结构标记 |
| NCA（非形式） | +0.8 | +1.6 | +0.8 | +1.4 | +1.2 | +1.3 | -0.082 | 3/4 配比提升；需检索前序网格单元 |
| Set（非形式） | -6.2 | -6.2 | -5.2 | -11.2 | -7.2 | -2.3 | +0.587 | 0/4 配比提升；无需定位特定历史位置，严重掉点 |

### 关键发现
- **规模与预算双重持久，且收益来自合成数据而非额外步数**：在 12 组 21B 预算配置中，9 组获得 ≥0.6 分下游提升（均值 +1.6），且 500M（+0.8）、1B（+1.4）、3B（+1.3）随规模未见衰减；Control 几乎贴近 PT-Only（-0.2 / +0.4 / +0.2）。扩展到 100B（3B）与 75.5B（7B）后，全部 14 个预算点均保持正增益，3B Marin 上可节省至少 21B 预训练 token。
- **“语法先验”假说在规模化下不成立**：尽管 $k$-Shuffle Dyck 在 9/12 组上 BLiMP 均值略高，但仅有 1 组为稳定增益（对比下游均值 10/12 组稳定增益）；在扩展预算的 14 个点中，BLiMP 仅 4 个点提升（3B C4 在 100B 时甚至下降 15.5 分）。按子项拆解，本应体现层级语法迁移的形态学（Morphology）与句法（Syntax）在 24 组子项中有 20 组不稳定，波动主要集中在依赖词汇与语用的语义项（Semantics，平均检查点 SD 达 5.7）。
- **长程位置检索才是核心机制**：Verbatim Retrieval 在 12/12 组标准实验中全部降低 NLL（7/12 稳定），在 14 个扩展预算点中有 10 个改善。更重要的是，无形式语法的 NCA（+1.2，Verbatim NLL -0.082）与两种形式语言效果相当，而不需要定位特定历史位置的 Set 导致下游暴跌 7.2 分、Verbatim NLL 恶化 +0.587。这与下游获益最大的任务（ReCoRD、HellaSwag 12/12 全胜，LAMBADA 10/12 胜出，均强依赖回溯前文信息）完全一致。
- **代码与数学不替代 PPT，但网页文本不可或缺**：将 Marin 数学占比扩大 13 倍（1.3% → 17.0%）后，PPT 收益维持在 +2.0（vs +1.9）；但彻底移除网页语料（Marin\DCLM）后，收益骤降至 +0.2。此外，OLMo3 在 1B/3B 上几乎无收益，但其 76.9% 网页占比与 17% Math 变体完全相同，说明 OLMo3 的异常并非网页或数学比例所致。

## 亮点与洞察
- **用“非形式任务对照 + 多检查点统计”推翻主流直觉**：论文没有停留在复现或放大已有结论，而是巧妙引入 NCA 与 Set 两个无形式语法的任务做“双解离”，配合 5K–10K 步多检查点均值/方差分析，清晰揭示了此前单检查点 BLiMP 评估容易被噪声误导的盲区。
- **以极低开销换取可观的预训练 token 节省**：仅 500 步（约 1.05B token，不足 21B PT 耗时的 5%，在 100B PT 中占比更低至 ~1%）的合成热身，就能在 3B 模型上换回至少 21B token 的预训练进度，为工业界大模型预训练提供了一个几乎“免费”的实用前置环节。
- **对未来合成数据设计的直接启发**：既然收益不依赖于模拟自然语言层级语法，而是依赖于迫使注意力机制学会“跨长距离精确定位并拷贝/检索历史 token”，后续 PPT 任务设计可以直接面向长程检索、指针追踪或状态回溯类合成任务，而不必拘泥于复杂的形式语法构造。

## 局限与展望
- **7B 规模覆盖范围受算力限制**：由于 3B 实验已消耗约 1.07T 预训练 token，7B 规模仅在 Marin 语料与 $k$-Shuffle Dyck 上训练至 75.5B token（约 11 tokens/param），尚未达到 3B 的 33 tokens/param 充分训练区，也未验证更大规模（如 14B–70B）或万亿级 token 下的衰减趋势。
- **OLMo3 异常现象尚未查明根因**：作者明确指出，网页占比和数学占比都无法解释为何 OLMo3 是唯一在多规模下未能从 PPT 获益的配比（其含 12.6% olmOCR 学术 PDF，且 PT-Only 基线绝对分明显偏低，3B 仅 42.8 vs Marin 54.3），仍需针对 OLMo3 子集做进一步消融。
- **缺少对内部注意力头/电路的机理验证**：论文通过任务对比（Dyck/MP-Struct/NCA vs Set）与行为指标（Verbatim NLL、LAMBADA/ReCoRD）有力支持了“长程检索”假说，但尚未从可解释性角度直接探测 PPT 是否提前催生了 induction heads 或特定检索电路。
- **改进方向**：未来可设计专门针对长上下文位置检索的合成 PPT 任务，并测试在更大上下文窗口（32K–128K）及后续中训练（mid-training）阶段，PPT 注入的检索偏置是否能进一步加速长文本能力的涌现。

## 相关工作与启发
- **vs Hu et al. (2025)《Between Circuits and Chomsky》**：前者首次提出用 $k$-Shuffle Dyck 做 PPT 并归因于迁移到自然语言的“语法先验”，但仅验证于 ≤1B 参数、≤2B token 和纯网页语料；本文在 500M–7B、最高 100B token 和 4 种现代多领域配比上复现了下游与效率增益，但用多检查点 BLiMP 与跨任务消融反驳了“语法先验”解释，将其修正为“长程检索能力”。
- **vs Mita et al. (2026)（MP-Struct Core）与 Lee et al. (2026)（NCA）**：Mita et al. 通过给括号加显式标记降低检索歧义来改进 PPT，Lee et al. 用神经细胞自动机轨迹做热身；本文把两类方法纳入统一 3B 多配比基准，发现形式语言（Dyck、MP-Struct Core）与非形式任务（NCA）收益接近，说明真正起作用的是“低歧义的早期位置检索”而非特定语法体系。
- **vs Jiang et al. (2026)（Set 等程序化预训练）**：Jiang et al. 提出用抽象算法任务热身语言模型，但本文发现在大规模大 batch 设定下，仅需成员记忆而无需位置检索的 Set 反而导致平均掉点 7.2 分，划定了有效合成 PPT 任务的必要边界。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 在大规模受控实验下首次有力修正了 PPT 的主流“语法先验”解释，提出更具说服力的“长程检索”归因。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 500M–7B、最高 100B token、4 种真实配比、5 类任务，辅以多检查点统计与 3 种子验证，总训练量逾万亿 token，非常扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰、论证克制严谨，对单检查点方差、OLMo3 异常与算力边界的讨论坦诚透明。
- 价值: ⭐⭐⭐⭐⭐ 对大模型预训练实践给出低成本高回报的工程结论，同时为下一代合成预预训练任务指明了“长程检索”这一明确方向。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Synthetic Bootstrapped Pretraining](../../ICLR2026/llm_pretraining/synthetic_bootstrapped_pretraining.md)
- [\[ICLR 2027\] Small-Scale Experiments: Are We There Yet?](small-scale_experiments_are_we_there_yet.md)
- [\[ECCV 2024\] Scaling Backwards: Minimal Synthetic Pre-training?](../../ECCV2024/llm_pretraining/scaling_backwards_minimal_synthetic_pre-training.md)
- [\[ICLR 2027\] Self-Play Pretraining with Zero Data](self-play_pretraining_with_zero-data.md)
- [\[ICLR 2027\] Nested Sparsity for Scalable Pretraining and Continual Learning](nested_sparsity_for_scalable_pretraining_and_continual_learning.md)

</div>

<!-- RELATED:END -->
