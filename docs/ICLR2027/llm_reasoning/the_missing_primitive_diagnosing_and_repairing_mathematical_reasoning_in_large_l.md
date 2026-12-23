---
title: >-
  [论文解读] The Missing Primitive: Diagnosing and Repairing Mathematical Reasoning in Large Language Models
description: >-
  [ICLR 2027][Reasoning][数学推理] 本文提出「数学原语」与四维诊断基准 Prim，发现独立发现核心数学结构（Discovery）是当前大语言模型数学推理的首要瓶颈，并据此设计了原语特权在策略自蒸馏方法 Absorb，在多个 Qwen3.5 规模和难题基准上平均提升 2.42 至 4.48 个百分点。
tags:
  - "ICLR 2027"
  - "Reasoning"
  - "数学推理"
  - "数学原语"
  - "结构理解诊断"
  - "在策略自蒸馏"
  - "有界覆盖"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_reasoning/the_missing_primitive_diagnosing_and_repairing_mathematical_reasoning_in_large_l/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_reasoning/the_missing_primitive_diagnosing_and_repairing_mathematical_reasoning_in_large_l/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# The Missing Primitive: Diagnosing and Repairing Mathematical Reasoning in Large Language Models

**会议**: ICLR 2027  
**arXiv**: [2610.02191](https://arxiv.org/abs/2610.02191)  
**OpenReview**: [https://openreview.net/forum?id=PFjdmSCPA4](https://openreview.net/forum?id=PFjdmSCPA4)  
**代码**: [https://taco-group.github.io/Math-Primitive/](https://taco-group.github.io/Math-Primitive/)  
**领域**: LLM 推理  
**关键词**: 数学推理, 数学原语, 结构理解诊断, 在策略自蒸馏, 有界覆盖  
**网页版**: [https://papernotes.org/ICLR2027/llm_reasoning/the_missing_primitive_diagnosing_and_repairing_mathematical_reasoning_in_large_l/](https://papernotes.org/ICLR2027/llm_reasoning/the_missing_primitive_diagnosing_and_repairing_mathematical_reasoning_in_large_l/)  

## 一句话总结
本文提出「数学原语」与四维诊断基准 Prim，发现独立发现核心数学结构（Discovery）是当前大语言模型数学推理的首要瓶颈，并据此设计了原语特权在策略自蒸馏方法 Absorb，在多个 Qwen3.5 规模和难题基准上平均提升 2.42 至 4.48 个百分点。

## 研究背景与动机
前沿大语言模型（LLM）已经在竞赛级乃至研究级数学问题上展现出惊人能力，但现有评测几乎完全停留在最终答案准确率或形式化证明可验证性等结果指标上。结果正确并不等价于结构理解：模型可能通过似是而非的推导凑出正确答案，也可能准确把握了证明的高层骨架却在局部代数演算中失手。随着模型生成的推理链越来越长，单纯看终局对错会把「发现破题结构」与「执行推导细节」混为一谈，既无法诊断模型究竟卡在哪里，也难以指导更有针对性的后训练。

这一矛盾在尝试用后训练修复数学推理时更加突出。对于开放式高等数学证明题，通常不存在可程序化验证的短答案，因此难以直接套用基于结果验证的强化学习（RLVR），而常规的监督微调（SFT）或以完整参考解为特权信息的在策略自蒸馏（OPSD）往往在修复部分错题的同时引发推理漂移，导致原本能做对的题目退化。如果直接监督模型去显式输出高层思路，又会与逐步解题生成产生目标错配，反而拉低最终解题表现。

本文从「将结构性数学理解与程序性执行解耦」切入，先定义紧凑且非程序性的核心洞察对象——数学原语（Mathematical Primitive），再据此构建四维诊断基准并定位最可修复的失败类型。**核心 idea：用数学原语作为在策略自蒸馏中教师模型的特权信息，而非学生的预测目标，并通过带单侧上界截断的反向 KL 有界覆盖机制选择性地把原语引导内化到学生推理轨迹中，使模型在推理时无需原语即可提升解题能力。**

## 方法详解

### 整体框架
本文的工作由「诊断」与「修复」两个紧密衔接的阶段组成。前半段围绕数学原语构建基准 Prim，从 Discovery、Generation、Digestion、Execution 四个维度对 12 个开源与闭源模型进行系统解剖，并将直接解题失败按发现与执行状态拆分为四个象限，确认「缺原语但具备潜在执行力」的失败（$D^-E^+$）是主导且最可修复的目标；后半段基于这一诊断提出后训练方法 Absorb，在开放式数学博士资格考证明语料上让学生仅凭题目在策略生成解答，同时让同源教师模型额外看到一句话数学原语并通过有界覆盖损失提供精细的词元级引导。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["数学问题 x 与专家校验参考解 y"] --> B["数学原语与四维诊断基准 Prim<br/>Discovery / Generation / Digestion / Execution"]
    B --> C["失败象限分解与可修复性诊断<br/>83.6% 属 D-，D-E+ 修复率约 3 倍于 D-E-"]
    C --> D["以数学原语为特权信息的在策略自蒸馏<br/>学生仅看 x 在策略生成，教师看 x+p 引导"]
    D --> E["单侧截断的有界覆盖机制<br/>Top-K 反向 KL + 单侧上界截断 τ"]
    E --> F["推理时无需原语的学生模型"]
```

### 关键设计

**1. 数学原语与四维诊断基准 Prim：将结构理解与程序执行解耦**

为了打破终局准确率对能力剖面的遮蔽，作者将数学原语定义为揭示问题为何可解的本质概念洞察——例如某个不变量、定理成立条件、关键构造、对偶表示或归约变换。它必须具体到当前问题且具有解释力，既不是「使用数学归纳法」这类空泛建议，也不是常规计算或完整证明。作者将原语锚定到 10 种固定类型，并按承载对象归入三大家族：Recast（重述/隐含结构/归约/对偶/定理适用）、Witness（显式构造/极值原理/不变量与单调性）和 Argument（反证障碍/强化归纳假设）。围绕原语，Prim 将数学推理拆成四个互补维度：Discovery（仅给定问题预测原语）、Generation（零样本思维链直接解题）、Digestion（给定问题和完整正确解答反推原语）以及 Execution（给定问题和原语完成解题）。

在数据与评分上，作者从 HLE-Verified 的纯文本自由问答数学子集中抽样 200 题，先由 GPT-5.4-High 生成初始原语，再经三位数学研究生背景专家独立审校，剔除 18 题存疑样本并修正 15 题官方答案错误与 4 处原语答案泄露，得到 182 题高质量评估集。预测原语由温度为 0 的 GPT-5.4-High 对照标准原语打分（参考解仅用于识别等价表述），综合有效性 $V \in \{0, 1\}$、是否抓住核心结构 $\sigma_{\text{gate}} \in \{0, 0.5, 1\}$ 以及是否讲清解锁机制 $\sigma_{\text{mech}} \in \{0, 0.5, 1\}$ 三个维度：

$$\mathrm{Score} = V \cdot \sigma_{\text{gate}} \cdot \big(0.6 + 0.4 \cdot \sigma_{\text{mech}}\big), \quad \mathrm{PrimitiveAcc} = \mathbf{1}\left[\mathrm{Score} \geq \tau\right]$$

阈值设为 $\tau = 0.8$，在 200 条分层抽样的人工盲评验证中与人类专家一致率达 95.5%（Cohen's $\kappa = 0.91$）。

**2. 失败象限分解与可修复性诊断：定位后训练真正有效的发力点**

单纯观察四个维度的总体分数仍不足以回答「后训练该修什么」。作者进一步将所有直接解题（Generation）失败的样本按是否能独立发现原语（$D$）以及给定原语后能否成功执行（$E$）划分为四个象限：发现受限（$D^-E^+$）、能力受限（$D^-E^-$）、执行受限（$D^+E^-$）和利用受限（$D^+E^+$）。诊断显示，全部失败中有 83.6% 落在 $D^-$ 区域，其中大量样本属于 $D^-E^+$——说明模型其实早已具备后续推理执行能力，只是被上游的原语发现瓶颈锁死。

随后在 709 道博士资格考证明题上对 Qwen3.5 系列运行 SFT 和 OPSD 的诊断实验进一步表明，$D^-E^+$ 的修复率（SFT 20.4%、OPSD 21.1%）约为 $D^-E^-$（6.8%、8.2%）的三倍。但令人警惕的是，常规后训练在修复错题的同时会引入新错误，导致原本做对的题目退化，抵消了净收益。这一诊断直接决定了 Absorb 的两个核心要求：必须精准补足缺失的原语信号，同时克制对学生已有正确推理偏好的破坏。

**3. 以数学原语为特权信息的在策略自蒸馏：隐式内化而非显式预测**

既然缺的是原语，一个直觉做法是直接监督学生生成原语（Primitive SFT 或原语空间 rollout），但消融实验证明这种做法效果最差，甚至显著伤害解题能力。原因在于结构性摘要与逐步推理之间存在生成目标错配；而且诊断显示，后训练完全可以在 Discovery 分数变化不大的情况下大幅修复解题失败，说明原语并不需要被模型显式说出来，而应作为隐式轨道去引导推理过程。

因此，Absorb 沿用同源模型初始化学生与教师，学生在每个解码步仅基于原题 $x$ 进行在策略（on-policy）解答生成，而教师在共享同一学生前缀 $\hat{y}_{<t}$ 的前提下，额外以一句话数学原语 $p$ 作为特权上下文。相比传统 OPSD 把整篇参考证明塞给教师，原语只提供缺失的结构性关键点，不强行规定学生原本就能自行完成的推导步骤，从而显著减少教师与学生之间的分布冲突和特权泄露。

**4. 单侧截断的有界覆盖机制：保留正向引导、限制过度压制**

即便改用原语作为特权信息，无约束的反向 KL 在复杂数学题上仍会出现严重的特权泄露：当教师因为偷看到了原语而强烈压制学生当前偏好的某个词元时，过大的梯度惩罚会把学生拉向一个在推理时（没有原语）根本无法独立支撑的轨迹，造成推理崩溃。作者提出两条非对称设计原则：当特权教师对某词元的偏好高于学生时，应全额传递这一正向引导；当教师强烈压制学生偏好的词元时，应对负向压制施加有界上界。

具体实现上，Absorb 先取教师在当前步的 top-$K$ 词元支撑集 $\mathcal{S}_t$，将学生分布与教师分布在该支撑集上重新归一化得到 $\bar{\pi}_S$ 和 $\bar{\pi}_T$，然后对反向 KL 的逐词元贡献项施加单侧上界截断 $\tau$：

$$\mathcal{L}_{\textsc{Absorb}} = \frac{1}{T}\sum_{t=1}^{T}\sum_{v\in\mathcal{S}_{t}}\min\left\{\bar{\pi}_{S}(v\mid\hat{y}_{<t},x)\log\frac{\bar{\pi}_{S}(v\mid\hat{y}_{<t},x)}{\bar{\pi}_{T}(v\mid\hat{y}_{<t},x,p)},\tau\right\}$$

当教师更偏好词元 $v$（即 $\bar{\pi}_T > \bar{\pi}_S$）时，对数项为负，永远不会触发正上界 $\tau$，因此正向引导被完整保留；而当学生强烈偏好但教师大幅压制某词元（$\bar{\pi}_S \gg \bar{\pi}_T$）时，过激的惩罚被截断在 $\tau$ 以内。与按整词元散度或熵阈值直接丢弃监督的掩码方法不同，有界覆盖在每个词元分布内部做细粒度限幅，既保留全位置监督，又防止破坏学生既有的正确推理习惯。

### 损失函数 / 训练策略
后训练语料包含 709 道 1991–2026 年的数学博士资格考证明题（来自俄勒冈大学、威斯康星大学麦迪逊分校、哈佛和伯克利，涵盖代数、分析、拓扑、几何等方向，人工参考证明中位长度 118 词），每道题配有一条由 GPT-5.4-High 提取的一句话数学原语。训练采用 LoRA（rank=64，$\alpha=128$）覆盖全部注意力（含 Qwen3.5 的线性注意力）与 MLP 投影层。每题由协同部署的 vLLM 引擎生成 1 条在策略轨迹（温度 1.0，top-$p$ 0.95，top-$k$ 20，最大生成 4096 词元，总上下文 6144），每次优化器更新后同步权重。Absorb 设置 top-$K$ 支撑集 $K=128$、截断阈值 $\tau=0.06$，使用无权重衰减的 fused AdamW、学习率 $5\times 10^{-6}$ 线性衰减、梯度裁剪 0.1、有效批大小 32，仅训练 1 个 epoch（22–23 步）。

## 实验关键数据

### 主实验
下表汇总 Prim 四维诊断的代表性结果（共评测 12 个模型，覆盖 OpenAI、Qwen 和 DeepSeek-R1 蒸馏三个谱系）：

| 模型 | Discovery | Generation | Digestion (vs Disc.) | Execution (vs Gen.) |
|------|-----------|------------|----------------------|---------------------|
| gpt-5.4 | 82.42 | 67.03 | 100.00 (+17.58) | 86.81 (+19.78) |
| gpt-5.4-mini | 59.34 | 50.55 | 97.80 (+38.46) | 71.98 (+21.43) |
| gpt-5.4-nano | 41.76 | 44.51 | 97.25 (+55.49) | 68.68 (+24.17) |
| Qwen3.6-27B | 24.73 | 52.75 | 92.31 (+67.58) | 78.57 (+25.82) |
| Qwen3.5-27B | 28.57 | 47.80 | 93.41 (+64.84) | 71.98 (+24.18) |
| Qwen3.5-9B | 13.19 | 38.46 | 79.67 (+66.48) | 61.54 (+23.08) |
| Qwen3.5-4B | 6.59 | 26.37 | 70.88 (+64.29) | 56.04 (+29.67) |
| R1-Distill-32B | 6.04 | 18.13 | 65.38 (+59.34) | 43.41 (+25.28) |

下表展示 Absorb 与 SFT、OPSD 在 Qwen3.5 三个参数规模及四个高难数学基准上的对比（HMMT25 与 Omni-MATH 报告 pass@4；Avg. 为四个基准解题准确率的均值，不含 Discovery）：

| 模型 / 方法 | Prim Disc. | Prim Gen. | HLE Math | HMMT25 | Omni-MATH | Avg. (提升) |
|-------------|------------|-----------|----------|--------|-----------|-------------|
| Qwen3.5-4B (Base) | 6.59 | 26.37 | 26.70 | 76.67 | 78.00 | 51.94 |
| + SFT | 5.49 | 25.27 | 27.36 | 83.33 | 79.33 | 53.82 (+1.89) |
| + OPSD | 8.79 | 30.22 | 29.58 | 83.33 | 79.33 | 55.62 (+3.68) |
| **+ Absorb** | **9.89** | **31.32** | **31.02** | **83.33** | **80.00** | **56.42 (+4.48)** |
| Qwen3.5-9B (Base) | 13.19 | 38.46 | 35.60 | 90.00 | 78.67 | 60.68 |
| + SFT | 12.64 | 32.42 | 34.55 | 90.00 | 80.67 | 59.41 (-1.27) |
| + OPSD | 10.99 | 33.52 | 35.08 | 90.00 | 81.33 | 59.98 (-0.70) |
| **+ Absorb** | **14.29** | **43.96** | **38.35** | **93.33** | **82.00** | **64.41 (+3.73)** |
| Qwen3.5-27B (Base) | 28.57 | 47.80 | 42.67 | 96.67 | 87.33 | 68.62 |
| + SFT | 28.02 | 48.35 | 43.59 | 96.67 | 86.67 | 68.82 (+0.20) |
| + OPSD | 28.57 | 44.51 | 42.80 | 96.67 | 88.00 | 67.99 (-0.62) |
| **+ Absorb** | 28.02 | **48.90** | **46.60** | **100.00** | **88.67** | **71.04 (+2.42)** |

### 消融实验
在 Qwen3.5-9B 和 Prim（$n=182$）上的系统消融实验如下：

| 配置 | Prim Generation | Prim Discovery | 说明 |
|------|-----------------|----------------|------|
| Qwen3.5-9B (Base) | 38.46 | 13.19 | 基础模型 |
| **Absorb (完整方法)** | **43.96 (+5.49)** | **14.29 (+1.10)** | 原语特权 + 有界覆盖 + 解答空间 rollout |
| Solution privilege | 33.52 (-4.95) | 10.99 (-2.20) | 教师改用完整参考解作为特权信息 |
| rKL, no cap | 31.87 (-6.59) | 10.44 (-2.75) | 去掉单侧截断的无约束反向 KL |
| fKL, capped | 36.81 (-1.65) | 12.09 (-1.10) | 改为带相同上界截断的前向 KL |
| Divergence control | 34.62 (-3.85) | 12.09 (-1.10) | 按散度 95 分位阈值（0.05）整词元掩码 |
| Entropy control | 31.87 (-6.59) | 14.29 (+1.10) | 仅掩码高散度且低熵词元 |
| Rollout target = Primitive | 39.01 (+0.55) | 12.09 (-1.10) | 改在原语空间做截断反向 KL rollout |
| TOP-D | 31.87 (-6.59) | 9.34 (-3.85) | 同等原语特权下的近端策略梯度蒸馏 |
| Primitive SFT | 28.02 (-10.44) | 2.75 (-10.44) | 直接监督微调生成原语，退化最严重 |

### 关键发现
- **终局准确率掩盖迥异的能力剖面**：Qwen3.6-27B 与 gpt-5.4-mini 的 Generation 准确率相近（52.75% vs 50.55%），但 Discovery 相差超过 34 个百分点（24.73% vs 59.34%）。OpenAI 谱系偏「原语先行」，而 Qwen 谱系偏「先探索试错、在长链条中段涌现关键结构」。
- **原语显著优于步骤计划与自生成原语**：给模型看自己生成的原语往往适得其反（Qwen3.6-27B 暴跌 11.54 个百分点）；对比同一教师 gpt-5.4 生成的「分步计划（Teacher Plan）」与「教师原语（Teacher Primitive）」，后者在 Qwen3.6-27B 上带来 +12.09 增益，远高于前者的 +3.29，证明提分来自暴露核心数学结构而非简单任务拆解。
- **事后识别远易过事前发现**：所有模型在 Digestion 上都大幅领先 Discovery（例如 Qwen3.6-27B 从 24.73% 跃升至 92.31%），且「可消化」的错题在获得教师原语后的挽救率比「不可消化」题高出 17.6–28.6 个百分点（Qwen3.5 系列）。
- **有界覆盖与原语特权缺一不可**：仅换原语特权但不加截断（rKL, no cap）会跌 6.59 个百分点；保留截断但换回完整参考解特权（Solution privilege）仍跌 4.95 个百分点。Absorb 是唯一显著超越基础模型的方案，且增益主要体现在下游推理内化（如 27B 在 HLE Math 涨 3.93 点而 Discovery 微降 0.55 点），同时在所有四个失败象限上的修复率均高于 SFT 和 OPSD（$D^-E^+$ 达 23.8%，$D^+E^+$ 达 45.0%）。

## 亮点与洞察
- **用「数学原语」给数学理解做了可操作的定义与四维解耦**：通过 Discovery / Generation / Digestion / Execution 四个受控实验，把「看不出思路」与「算不对细节」彻底分开，并借助三大家族 + 三项评分公式实现了 95.5% 人工一致率的自动评测，为科学推理诊断提供了极佳范式。
- **从「显式学会说原语」转向「隐式吸收原语引导」的思路转换**：论文最让人眼前一亮的洞察是，虽然缺失的是原语，但直接教模型输出原语反而最糟；把原语藏在教师的特权上下文里，让学生在解答空间里靠分布对齐去「吸收」，既绕开了目标错配，又在推理时零额外开销。
- **单侧截断反向 KL 的细粒度防泄露设计**：在每个词元分布内部只截断过强的负向压制、完整保留正向拉动，比整词元丢弃（散度/熵掩码）更平滑有效。这一机制可直接迁移到任何「强特权教师 → 无特权学生」的在策略蒸馏场景（如代码调试提示、长文档检索线索或物理建模关键假设的内化）。

## 局限与展望
- **单标准原语评测的潜在保守偏差**：Prim 每题只锚定一条人工校验的标准原语，虽然抽样审计显示因合理替代思路导致的漏判率仅约 1%，但面对一题多解的开放研究问题时，多原语标注仍值得探索。
- **后训练规模与模型家族覆盖有限**：Absorb 的训练实验仅在 709 道博士资格考题和 Qwen3.5 三个尺寸上完成（1 个 epoch），尚未验证在更大规模数据、更长训练步数以及其他模型家族（如 Llama 或 DeepSeek 谱系）上是否仍无漂移，也未与 RLVR 等结果验证方法联合使用。
- **未来扩展方向**：作者提出可将四维原语诊断推广至理论物理、计算化学等强结构学科，并在数学智能体中显式分离「结构搜索」与「程序执行」以优化推理时计算分配，或将非形式化原语与 Lean 等形式化证明系统结合。

## 相关工作与启发
- **vs 过程感知数学评测（SMART / ReasoningMath-Plus / DeepInsightTheorem / EFAs）**：既有工作多通过认知维度拆分、极简步骤骨架、证明草图或可执行程序来评估推理过程；本文的数学原语则剥离程序性步骤，聚焦单条非程序性的核心结构洞察，并进一步把诊断闭环接到后训练修复上。
- **vs 改进型在策略自蒸馏（OPSD / TOP-D / Purified OPSD / AVSD）**：先前 OPSD 变体大多仍以完整参考解为教师特权，主要在过滤策略、熵保护或近端奖励上做文章；Absorb 同时革新了特权信号本身（用一句原语替代全文解答）与传递机制（单侧截断有界覆盖），实验证明二者协同才避免了特权泄露与性能退化。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 提出数学原语概念与四维诊断基准，并将诊断发现自然转化为原语特权有界覆盖自蒸馏，立意清晰且原创度高。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 12 个跨谱系模型的诊断分析、4 个高难数学基准的后训练验证以及围绕特权源/传递机制/rollout 目标的详尽消融。
- 写作质量: ⭐⭐⭐⭐⭐ 从现象诊断、可修复性分析到方法推导环环相扣，概念界定严谨，图表与附录数据支撑扎实。
- 价值: ⭐⭐⭐⭐⭐ 不仅为评估 LLM 的深层数学理解提供了实用工具，也为无短答案可验证的开放式科学推理后训练指明了高效路径。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] AgentMath: Empowering Mathematical Reasoning for Large Language Models via Tool-Augmented Agent](../../ICLR2026/llm_reasoning/agentmath_empowering_mathematical_reasoning_for_large_language_models_via_tool-a.md)
- [\[ACL 2025\] Chain-of-Reasoning: Towards Unified Mathematical Reasoning in Large Language Models via a Multi-Paradigm Perspective](../../ACL2025/llm_reasoning/chain_of_reasoning_unified_math.md)
- [\[ACL 2025\] Safe: Enhancing Mathematical Reasoning in Large Language Models via Retrospective Step-aware Formal Verification](../../ACL2025/llm_reasoning/safe_math_reasoning.md)
- [\[NeurIPS 2025\] I-RAVEN-X: Benchmarking Generalization and Robustness of Analogical and Mathematical Reasoning in Large Language and Reasoning Models](../../NeurIPS2025/llm_reasoning/i-raven-x_benchmarking_generalization_and_robustness_of_analogical_and_mathemati.md)
- [\[NeurIPS 2025\] FractalBench: Diagnosing Visual-Mathematical Reasoning Through Recursive Program Synthesis](../../NeurIPS2025/llm_reasoning/fractalbench_diagnosing_visual-mathematical_reasoning_through_recursive_program_.md)

</div>

<!-- RELATED:END -->
