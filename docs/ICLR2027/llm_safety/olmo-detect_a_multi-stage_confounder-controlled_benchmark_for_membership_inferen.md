---
title: >-
  [论文解读] OLMo-Detect: A Multi-Stage, Confounder-Controlled Benchmark for Membership Inference on Large Language Models
description: >-
  [ICLR 2027][安全][成员推理攻击] 本文基于全开源训练管线的 OLMo 2 构建了覆盖预训练、中训练与后训练三阶段、并在文本质量、时间范围与词汇分布上显式对齐且经严格 13-gram 过滤的成员推理基准 OLMo-Detect，系统评测 18 种攻防方法后揭示：消除混淆变量后现有最优攻击的 AUC 仅 0.68，可检测性主要由精选数学数据类型而非训练阶段驱动，且所有无监督方法对分布偏移均不鲁棒。
tags:
  - "ICLR 2027"
  - "安全"
  - "成员推理攻击"
  - "大语言模型隐私"
  - "基准测试"
  - "混淆变量控制"
  - "OLMo 2"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_safety/olmo-detect_a_multi-stage_confounder-controlled_benchmark_for_membership_inferen/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_safety/olmo-detect_a_multi-stage_confounder-controlled_benchmark_for_membership_inferen/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# OLMo-Detect: A Multi-Stage, Confounder-Controlled Benchmark for Membership Inference on Large Language Models

**会议**: ICLR 2027  
**arXiv**: [2610.02986](https://arxiv.org/abs/2610.02986)  
**OpenReview**: [https://openreview.net/forum?id=YD3P9EI37h](https://openreview.net/forum?id=YD3P9EI37h)  
**代码**: [https://github.com/LuckyDaydreamer/OLMo-Detect](https://github.com/LuckyDaydreamer/OLMo-Detect)  
**领域**: LLM 安全  
**关键词**: 成员推理攻击, 大语言模型隐私, 基准测试, 混淆变量控制, OLMo 2  
**网页版**: [https://papernotes.org/ICLR2027/llm_safety/olmo-detect_a_multi-stage_confounder-controlled_benchmark_for_membership_inferen/](https://papernotes.org/ICLR2027/llm_safety/olmo-detect_a_multi-stage_confounder-controlled_benchmark_for_membership_inferen/)  

## 一句话总结
本文基于全开源训练管线的 OLMo 2 构建了覆盖预训练、中训练与后训练三阶段、并在文本质量、时间范围与词汇分布上显式对齐且经严格 13-gram 过滤的成员推理基准 OLMo-Detect，系统评测 18 种攻防方法后揭示：消除混淆变量后现有最优攻击的 AUC 仅 0.68，可检测性主要由精选数学数据类型而非训练阶段驱动，且所有无监督方法对分布偏移均不鲁棒。

## 研究背景与动机
大语言模型（LLM）成员推理攻击（Membership Inference Attack, MIA）旨在仅凭模型输出统计量（如 loss、logits 或 token 概率）判断某段文本是否曾出现在模型的训练语料中，这直接关系到数据隐私审计、版权溯源与基准污染检测。然而，随着现代 LLM 普遍演进为「预训练 → 中训练（mid-training）→ 后训练（SFT/DPO/RLVR）」三阶段管线，现有 MIA 基准（如 WikiMIA、MIMIR、OLMoMIA、RL-MIA）暴露出三项结构性短板：其一，训练阶段覆盖不全，绝大多数基准只测预训练，少数只测后训练，几乎没有覆盖高质数据退火式优化的中训练阶段；其二，成员与非成员之间缺乏对攻击可利用维度的显式分布对齐，时间切分型基准引入明显的时间漂移，随机划分仅保证宏观分布一致，即便近期 OLMoMIA 做了语义相似度对齐，但主流 MIA 依赖的是逐词表层似然信号而非语义，词法偏移依然会充当捷径；其三，非成员对全量训练语料的去重过滤不严，多数基准完全不做 $n$-gram 过滤，唯一做了过滤的 MIMIR 也仅设了宽松的 80% 13-gram 阈值，导致非成员可能残留大量训练片段。

此前难以补齐这一空白，根本原因在于构建真正无污染、跨阶段的基准需要模型在预训练、中训练与后训练全流程都公开完整训练语料与数据过滤标准——Pythia、GPT-NeoX 只开源预训练，OLMo 1 缺少中训练且只有 7B 开源后训练。全流程开源且覆盖 1B 到 32B 多尺寸的 OLMo 2 发布，使研究者首次能够在同一模型家族内同时精确验证各阶段成员身份、复现官方质量阈值并索引全量训练语料。

借此契机，本文围绕「全阶段覆盖、显式去混淆、严格去重」三个原则设计了新基准及偏移对照变体。**核心 idea：依托 OLMo 2 全开源三阶段语料，先通过同源候选池、阈值边界采样与 20% 阈值的 infini-gram 13-gram 过滤构造干净非成员，再以模拟退火在文本质量、时间跨度与词汇 JSD 分布三个轴上严格对齐成员集，从而在不带分布捷径的条件下真实度量各类 MIA 的能力上限与偏移脆弱性。**

## 方法详解

### 整体框架
OLMo-Detect 的构建是一套自非成员到成员、先过滤再对齐的严格数据工程管线，输入为 OLMo 2 覆盖预训练、中训练与后训练的 9 个公开领域语料及对应原始来源池，最终输出每个领域约 217K token、按 1:9 划分 dev/test 的分布对齐成员/非成员对，以及用于测试鲁棒性的未对齐对照变体 OLMo-Detect (Shifted)。整套流程先构建并验证干净的非成员集合，再以该集合为锚点，通过带约束的组合优化从训练语料中挑出在长度、质量、时间和用词分布上与之几乎无法用盲分类器区分的成员集合。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["OLMo 2 三阶段 9 领域语料<br/>与同源原始候选池"] --> B["三阶段领域筛选与同源采样<br/>划分质量阈值域与非阈值域"]
    B --> C["Infini-gram 严格 13-gram 过滤<br/>全量语料索引且重叠率 < 20%"]
    C --> D["边界采样与模拟退火三轴对齐<br/>匹配质量 / 时间 / 词汇 JSD 与长度"]
    D --> E["盲分类器验证与偏移变体构建<br/>BoW 检验 + OLMo-Detect (Shifted)"]
    E --> F["18 种 MIA 跨阶段与跨家族评测<br/>OLMo 2 / OLMo 3 / DCB / SmolLM2"]
```

### 关键设计

**1. 三阶段领域筛选与同源采样：消除来源偏差并精准覆盖预训练到后训练**

为了避免非成员与成员因采集来源不同而天然可分，本文从 OLMo 2 的完整三阶段训练数据中挑选出能找到同源未训练数据的 9 个领域：预训练包含 DCLM-Baseline、peS2o、OpenWebMath、StarCoder（Python/Java），中训练包含 Math Mix（GSM8K）与 Stack Exchange（Stack Overflow / Math Stack Exchange），后训练包含 SFT（WildChat/Aya）、DPO（UF-WildChat）与 RLVR（CoT-GSM8K / CoT-MATH）。对于缺乏同源非成员（Wikipedia/Wikibooks）、经 13-gram 过滤后无幸存样本（arXiv、Algebraic Stack）或无法匹配样本长度（FLAN）的领域，以及中训练复用预训练的领域，本文直接剔除，宁缺毋滥。

拿到同源候选池（held-out 划分或原始语料剩余部分）后，采样策略按领域是否经过官方质量阈值过滤一分为二：对无质量阈值的领域直接随机采样；对 DCLM-Baseline（fastText $\ge 0.01811$）、StarCoder（GitHub stars $\ge 2$ 且词频受限）和 Stack Exchange（问答赞数阈值）这三个质量过滤域，若从被拒绝的剩余语料中随机抽非成员，其文本质量会系统性低于训练成员。为此，本文采用**边界采样**，专门挑选紧贴官方阈值下方边缘的样本作为候选非成员，并相应地挑选紧贴阈值上方边缘的训练数据作为候选成员池，从源头上抹平文本质量鸿沟。

**2. Infini-gram 严格 13-gram 过滤：将非成员与训练语料的残留重叠压至极低**

即便来自同源 held-out 或剩余语料，网络文本与代码库中广泛存在的重复片段仍可能让标称非成员实际上被模型见过。本文利用基于后缀数组的 infini-gram 为每个尺寸的 OLMo 2 索引其全量训练语料，对每个非成员候选提取全部 13-gram 集合 $G$，计算出现在训练索引中的比例：

$$\eta = \frac{|\{g \in G : \mathrm{count}(g) > 0\}|}{|G|}$$

不同于 MIMIR 宽松的 80% 阈值，本文执行严格的 $\eta < 20\%$ 过滤标准，再将通过过滤的非成员按统一约 217K token 的预算（由 Math Mix 的非成员 token 总量决定）采样定稿，多子集领域按训练来源占比分配预算。经此过滤后，9 个领域非成员对 OLMo 2 全量训练语料的平均 13-gram 重叠率仅为 5.31%（最高 StarCoder 也只有 9.31%），大幅压缩了假阴性污染。

**3. 边界采样与模拟退火三轴对齐：通过组合优化消除词汇、时间与长度混淆**

在固定非成员集 $B$ 后，若随机抽取成员，仍会在样本长度、发布时间或高频用词上与非成员存在偏移，使 MIA 靠表层统计就能轻松拿高分。本文将成员构造形式化为一个带约束的组合优化问题：在保证选中成员子集 $A' \subseteq A$ 与非成员样本数严格相等（$|A'| = |B|$）且总 token 数误差不超过 $\delta = 250$ 的前提下，最小化涵盖词汇分布与时间分布的联合损失：

$$A^* = \arg\min_{A' \subseteq A} \mathrm{JSD}(p_{A'}, p_B) + \mathds{1}[\text{temporal metadata available}] \cdot \mathcal{L}_{\text{temp}}$$

其中 $\mathrm{JSD}(p_{A'}, p_B) \in [0, 1]$ 是成员与非成员 token 频率分布的底数为 2 的 Jensen–Shannon 散度，用于直接封堵基于表层词形的 MIA 捷径；在具备时间戳的领域（DCLM、peS2o、OpenWebMath、Stack Exchange），$\mathcal{L}_{\text{temp}} = (|\mu_{A'} - \mu_B| + |\sigma_{A'} - \sigma_B|) / \sigma_B$ 同步对齐时间戳的均值与标准差。算法运行 $10^7$ 步模拟退火（初温 $T_0 = 10^{-3}$，几何衰减率 0.999995）：超出 token 误差容限时贪心逼近目标长度，进入容限后按 Metropolis 准则接受候选替换，从而跳出局部最优。之所以止步于质量、时间、词汇这三轴，是因为继续叠加约束会急剧压缩可行池规模并损害统计检验效力。

**4. 盲分类器验证与偏移变体构建：量化对齐质量并测试分布偏移鲁棒性**

由于 JSD 只是汇总统计量，无法自动保证不存在残余词法线索，本文引入不访问目标 LLM 的词袋模型（BoW）盲攻击作为验证探针。测试结果显示，全部 9 个领域的 BoW AUC 均落在 0.48–0.52 之间（均值 0.50），与随机猜测无异，证实成员与非成员在表层文本分布上已充分对齐。

为反向检验现有基准中常见分布偏移对 MIA 评估的扭曲程度，本文额外构建了对照变体 **OLMo-Detect (Shifted)**：保持非成员不变，但成员仅满足样本数与 token 总数匹配，不再施加质量、时间与词汇三轴对齐（排除随机采样下 JSD 差异不显著的 Math Mix 和 RLVR，覆盖其余 7 个领域）。通过成对样本级 bootstrap 对比匹配版与偏移版的 AUC 差值，即可精准暴露哪些方法依赖分布捷径。

## 实验关键数据

### 主实验

本文在指令微调版 OLMo 2（1B / 7B / 13B / 32B）上评测了 15 种无监督 MIA（分属似然、扰动、提示词、输出分布四类）和 3 种有监督 MIA（Sup-CAMIA、MIA-Tuner、FSD），以宏平均 AUC 为核心指标（下表汇总代表性方法的跨尺寸均值及各尺寸全阶段均值）：

| 方法 | 类别 | 1B All | 7B All | 13B All | 32B All | Model-Avg Pre | Model-Avg Mid | Model-Avg Post | Model-Avg All |
|------|------|--------|--------|---------|---------|---------------|---------------|----------------|---------------|
| **Zlib** | 无监督 (似然) | **0.63** | **0.67** | **0.70** | **0.72** | 0.59 | **0.78** | **0.67** | **0.68** |
| DCPDD | 无监督 (似然) | 0.60 | **0.67** | 0.69 | 0.71 | **0.61** | 0.76 | 0.64 | 0.67 |
| MinK | 无监督 (似然) | 0.61 | 0.65 | 0.68 | 0.70 | 0.57 | 0.75 | 0.66 | 0.66 |
| PAC | 无监督 (似然) | 0.61 | 0.64 | 0.68 | 0.69 | 0.60 | 0.75 | 0.61 | 0.66 |
| PPL | 无监督 (似然) | 0.60 | 0.65 | 0.67 | 0.69 | 0.56 | 0.74 | 0.66 | 0.65 |
| CAMIA | 无监督 (似然) | 0.60 | 0.66 | 0.67 | 0.67 | 0.54 | 0.76 | 0.66 | 0.65 |
| MinK++ | 无监督 (似然) | 0.54 | 0.56 | 0.57 | 0.57 | 0.51 | 0.56 | 0.61 | 0.56 |
| ReCaLL | 无监督 (似然) | 0.48 | 0.44 | 0.45 | 0.48 | 0.53 | 0.36 | 0.50 | 0.46 |
| Neigh. | 无监督 (扰动) | 0.56 | 0.58 | 0.60 | 0.63 | 0.55 | 0.68 | 0.55 | 0.59 |
| Guided / DCQ | 无监督 (提示) | 0.50 / 0.50 | 0.49 / 0.42 | 0.48 / 0.52 | 0.50 / 0.54 | 0.48 / 0.50 | 0.51 / 0.53 | 0.49 / 0.45 | 0.49 / 0.49 |
| CDD | 无监督 (输出分布) | 0.51 | 0.52 | 0.54 | 0.54 | 0.51 | 0.57 | 0.50 | 0.52 |
| 无监督 Method-Avg | — | 0.56 | 0.58 | 0.60 | 0.61 | 0.55 | 0.64 | 0.58 | 0.58 |
| **Sup-CAMIA (In-domain)** | 有监督 | 0.63 | 0.68 | 0.71 | 0.69 | 0.55 | 0.80 | 0.68 | **0.68** |
| Sup-CAMIA (LODO) | 有监督 (跨域) | 0.57 | 0.65 | 0.59 | 0.64 | 0.58 | 0.68 | 0.58 | 0.61 |
| MIA-Tuner (In-domain / LODO) | 有监督 | 0.56 / 0.50 | 0.56 / 0.49 | 0.56 / 0.47 | 0.52 / 0.52 | 0.54 / 0.51 | 0.59 / 0.50 | 0.53 / 0.47 | 0.55 / 0.49 |

### 消融实验

本文针对「阶段差异的成因（表 6）」与「分布偏移鲁棒性（表 7）」进行了核心控制变量分析：

| 分析维度 | 配置 / 对比对象 | Pre / 基准 | Mid / 对比 | Post / 最大变化 | 统计结论与说明 |
|----------|----------------|------------|------------|-----------------|----------------|
| 跨阶段成因 (全部 MIA) | 包含全部子集 | 0.55 | 0.65 | 0.59 | 阶段极差 0.10，中训练最高 |
| 跨阶段成因 (全部 MIA) | 剔除 3 个精选数学子集 | 0.55 | 0.59 | 0.54 | 阶段极差缩至 0.05 |
| 跨阶段成因 (有效 MIA $\ge 0.60$) | 包含全部子集 | 0.58 | 0.75 | 0.65 | 阶段极差 0.17 |
| 跨阶段成因 (有效 MIA $\ge 0.60$) | 剔除 3 个精选数学子集 | 0.57 | 0.61 | 0.55 | 阶段极差缩至 0.06 |
| 数据类型对比 (有效 MIA) | 精选数学 vs. 其他子集 | 0.86 (精选数学) | 0.59 (其他) | $\Delta = +0.27$ | 8/8 方法正向增益，Wilcoxon $p = 0.004$ |
| 分布偏移 (OLMo-Detect Shifted) | 14 种无监督 MIA | 3–6/7 域显著变化 | 平均最大 $|\Delta| = 0.22$ | EMMIA $+0.42$ (OWM) | Zlib $-0.31$ (OWM)，PPL $+0.29$ (OWM)，方向不可预测 |
| 跨模型家族泛化 (Top-5 均值) | OLMo 2 vs. OLMo 3 / DCB / SmolLM2 | GSM8K: 0.87 (7B) | OLMo 3-7B: 0.97 | 非 OLMo 差值 $\le 0.04$ | 精选数学高可测、预训练弱可测（0.51–0.64）均泛化 |

### 关键发现
- **消除混淆后检测极难，最简方法反而封王**：最优无监督方法是最早期、最简单的 Zlib（AUC 0.68），超过所有复杂新方法；有监督的 Sup-CAMIA 在域内也仅持平 0.68，跨领域（LODO）更是暴跌至 0.61，而 FSD 在全部基础 MIA 上反而拉低了 AUC（$-0.01$ 到 $-0.08$）。将有监督标注预算从 10% 扩增 5 倍到 50%，Sup-CAMIA 也只微涨 0.04–0.06，证明瓶颈不在标注量而在于对齐后成员信号本身极弱。
- **阶段峰值实为「精选数学数据」的成分效应**：表面上看中训练最易检出，但按子集拆解后发现，GSM8K（有效 MIA AUC 0.88）、CoT-GSM8K（0.90）与 CoT-MATH（0.74）这三个精选数学子集拉高了中、后训练均值；而同为数学内容的自由格式论坛 Math Stack Exchange（0.61）和网页数学 OpenWebMath（0.57）并不突出。剔除三者后，三阶段差距从 0.17 骤降至 0.06，且训练重复次数也无法解释该现象（重复 9 次的 DCLM 反而远不如仅重复 1.5 次的 CoT-MATH 可检出）。
- **模型规模并非单调助推检测，且细粒度归一化会抹除信号**：无监督有效 MIA 从 1B（0.61）升至 13B（0.68），但到 32B 仅微增 0.01 陷入平台期，域内有监督方法在 32B 甚至出现倒退（Sup-CAMIA 0.71→0.69）。此外，MinK++ 对 token 词表做归一化后比 MinK 低了 0.10（0.56 vs. 0.66），ReCaLL 在高度格式化的数学题上因非成员前缀变成了 in-context 示例而出现信号反转（GSM8K AUC 低至 0.10）。
- **无一方法能抵御分布偏移，且跨家族规律稳健**：在 Shifted 变体上，8/10 的似然类方法出现 0.20–0.42 的剧烈 AUC 波动，且同一领域（如 OpenWebMath）对不同方法的偏移方向完全相反（PPL $+0.29$ 而 Zlib $-0.31$）。在未知领域混合池评测下，方法绝对值略降 0.02–0.03，但排序高度保持（Spearman $\rho = 0.95$），且主要结论在 OLMo 3、DCLM-Baseline 与 SmolLM2 上完全复现。

## 亮点与洞察
- **「边界采样 + 模拟退火三轴对齐」的组合去混淆范式**：针对质量过滤域用阈值上下边缘采样消除质量差，再用模拟退火在固定长度预算下联合优化词汇 JSD 与时间分布。这种显式对齐比简单随机划分或纯语义匹配更直击 MIA 利用的词面统计捷径，并用 BoW 盲攻击闭环验收（AUC 全部 0.50 左右）。
- **「精选数学数据 vs. 泛数学文本」的精细归因**：论文没有停留在「中训练最易检出」的表面结论，而是通过子集拆解、剔除实验、Wilcoxon 检验与重复次数对照，剥离出真正驱动高可测性的是高度结构化、模板化的精选数学题，而非训练阶段或简单重复频次。
- **匹配版与 Shifted 变体的双对照设计**：直接在相同非成员上构造去除三轴对齐的 Shifted 变体，用实证揭示分布偏移既可能虚高 AUC 也可能拉低 AUC（波动高达 0.42），为后续所有隐私审计、数据污染检测基准的构建提供了可直接复用的质检方法论。

## 局限与展望
- **依赖全开源训练管线导致模型家族覆盖有限**：严格验证非成员零污染要求公开全量训练语料与过滤规则，因此跨家族泛化目前仅能覆盖 OLMo 3、DCLM-Baseline 和 SmolLM2 的部分重合域，尚无法直接检验闭源前沿大模型（如 GPT/Claude/Gemini）在同等去混淆条件下的表现。
- **排除部分重要领域与三轴对齐的权衡**：因无法满足同源非成员、20% 13-gram 过滤或长度匹配约束，Wikipedia、arXiv、Algebraic Stack 与 FLAN 被剔除；同时作者坦言为保住子集规模与统计效力，仅控制了质量、时间、词汇三轴，未进一步约束句法结构或主题细粒度分布。
- **未能从机制上彻底解释「精选数学高可测」与「32B 平台期」**：论文用排除法排除了阶段效应与重复次数，但尚未对精选数学为何产生极强记忆信号（例如长程固定推理模板、低熵答案分布或 RLVR 采样特性）以及 32B 处平台期的内在表征机制做白盒级剖析，这是极具价值的后续方向。

## 相关工作与启发
- **vs MIMIR (Duan et al., 2024)**：MIMIR 仅覆盖 Pythia 预训练阶段，依靠 train/held-out 划分实现宏观对齐，且 13-gram 过滤阈值宽松至 80%；本文扩展到三阶段，用模拟退火显式对齐三轴并将 13-gram 阈值收紧至 20%（平均残留重叠仅 5.31%），暴露出更严苛条件下的性能瓶颈。
- **vs OLMoMIA (Kim et al., 2026)**：OLMoMIA 基于检查点前后划分并按语义相似度对齐预训练数据，但未做 13-gram 过滤且忽略了表层词法偏移；本文指出主流 MIA 吃的是词面似然而非语义，转而优化词汇 JSD 并覆盖中、后训练阶段。
- **vs WikiMIA / StackMIA / PatentMIA**：这类时间切分基准将旧数据作干成员、新数据作非成员，天然混入严重时间与主题漂移；本文的 OLMo-Detect (Shifted) 实验直接证明，此类未控偏移会导致无监督 MIA 的 AUC 产生高达 0.42 的不可预测失真。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首创覆盖三阶段、三轴显式对齐与严格 infini-gram 过滤的 MIA 基准，方法严谨但属基准与实证分析类贡献。
- 实验充分度: ⭐⭐⭐⭐⭐ 横跨 18 种攻防方法、4 个模型尺寸、9 大领域，并补齐了域外迁移、标注预算、未知领域、分布偏移及 3 个外部模型家族的泛化验证。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰、逻辑严密，从基准构建假设到反直觉实证归因环环相扣，附录统计详尽透明。
- 价值: ⭐⭐⭐⭐⭐ 对 LLM 隐私审计与数据污染检测领域具有极强纠偏价值，为后续 MIA 研究立下了更可信的评估标尺。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] A Statistical and Multi-Perspective Revisiting of the Membership Inference Attack in Large Language Models](../../ACL2025/llm_safety/a_statistical_and_multi-perspective_revisiting_of_the_membership_inference_attac.md)
- [\[ICLR 2027\] Can Agents Forget When Asked? A Benchmark For Memory Unlearning in LLM Agents](can_agents_forget_when_asked_a_benchmark_for_memory_unlearning_in_llm_agents.md)
- [\[ICLR 2027\] Agent Harness Distillation: Inference-Time Harness Extraction and Exploitation in Autonomous Multi-Agent Systems](agent_harness_distillation_inference-time_harness_extraction_and_exploitation_in.md)
- [\[ICLR 2027\] Defenses at Odds: Measuring and Explaining Defense Conflicts in Large Language Models](defenses_at_odds_measuring_and_explaining_defense_conflicts_in_large_language_mo.md)
- [\[NeurIPS 2025\] Exploring the Limits of Strong Membership Inference Attacks on Large Language Models](../../NeurIPS2025/llm_safety/exploring_the_limits_of_strong_membership_inference_attacks_on_large_language_mo.md)

</div>

<!-- RELATED:END -->
