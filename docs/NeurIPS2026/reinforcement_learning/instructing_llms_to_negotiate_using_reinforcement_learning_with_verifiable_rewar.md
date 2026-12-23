---
title: >-
  [论文解读] Instructing LLMs to Negotiate using Reinforcement Learning with Verifiable Rewards
description: >-
  [NeurIPS 2026][强化学习][双边价格博弈] 本文提出面向双边谈判博弈的可验证奖励强化学习（RLVR）框架，通过客观经济剩余与严格预算约束驱动 GRPO 训练，使 30B 买家模型展现出从低价锚定到多轮说服的四阶段战略演化，大幅超越 10 倍以上参数的顶尖推理模型。 近年来大语言模型在多轮对话与自主规划任务中展现…
tags:
  - "NeurIPS 2026"
  - "强化学习"
  - "双边价格博弈"
  - "可验证奖励强化学习"
  - "GRPO"
  - "战略议价"
  - "大语言模型智能体"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/reinforcement_learning/instructing_llms_to_negotiate_using_reinforcement_learning_with_verifiable_rewar/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/reinforcement_learning/instructing_llms_to_negotiate_using_reinforcement_learning_with_verifiable_rewar/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Instructing LLMs to Negotiate using Reinforcement Learning with Verifiable Rewards

**会议**: NeurIPS 2026  
**arXiv**: [2604.09855](https://arxiv.org/abs/2604.09855)  
**OpenReview**: [https://openreview.net/forum?id=DzsyxOSHOZ](https://openreview.net/forum?id=DzsyxOSHOZ)  
**领域**: 强化学习  
**关键词**: 双边价格博弈, 可验证奖励强化学习, GRPO, 战略议价, 大语言模型智能体  
**网页版**: [https://papernotes.org/NeurIPS2026/reinforcement_learning/instructing_llms_to_negotiate_using_reinforcement_learning_with_verifiable_rewar/](https://papernotes.org/NeurIPS2026/reinforcement_learning/instructing_llms_to_negotiate_using_reinforcement_learning_with_verifiable_rewar/)  

## 一句话总结
本文提出面向双边谈判博弈的可验证奖励强化学习（RLVR）框架，通过客观经济剩余与严格预算约束驱动 GRPO 训练，使 30B 买家模型展现出从低价锚定到多轮说服的四阶段战略演化，大幅超越 10 倍以上参数的顶尖推理模型。

## 研究背景与动机
近年来大语言模型在多轮对话与自主规划任务中展现出卓越能力，但在处理不完全信息博弈（如双边价格谈判）时却屡遭挫败。在双边价格谈判场景中，买卖双方各自持有不公开的保留价格（买方最高预算与卖方底线成本），必须在保守隐私约束的同时促成交易。这构成了博弈论中经典的“谈判者困境”：智能体既要最大化自身攫取的经济剩余，又要提供足够的利益重叠以避免谈判破裂。现有多语言模型往往缺乏博弈理性，在面对不完全信息与对手施压时频频出现“过度迎合”（artificial empathy）、过早全盘妥协甚至直接报出超出自身预算的底价，导致极差的经济效益。

现有增强 LLM 谈判能力的方法多依赖外部脚手架或提示工程，例如外挂确定性出价规则生成器、利用思维链引导或基于上下文反馈进行少样本修正。然而，这类方法并未改变模型内在的决策策略权重，一旦脱离外部模块便失去博弈纪律；另一方面，传统的基于人类反馈的强化学习（RLHF）依赖主观偏好打分，不仅标注成本高昂，而且偏好模型往往强化了模型的“礼貌迎合”偏见，反而加剧了过早妥协。事实上，双边博弈的最终盈亏与约束遵守具有天然的数学可验证性，完全无需依赖主观偏好或不可靠的 LLM-as-a-judge 裁判。

本文的切入角度是：将自然语言双边谈判形式化为具可验证奖励的单智能体交互马尔可夫决策过程（MDP），直接利用交易价格计算的客观经济剩余与越界惩罚作为强化学习信号，引导模型自主学习隐蔽推理、策略锚定与语言说服的协同平衡。**核心 idea：构建面向双边价格谈判的可验证奖励强化学习（RLVR）管线，基于三段式动作空间与 GRPO 算法直接将经济剩余和预算硬约束映射为可验证标量奖励，诱导出从激进锚定到临时僵局再到高级多轮语言说服的四阶段战略演化。**

## 方法详解

### 整体框架
本文将双边价格谈判建模为买方视角下的单智能体交互 MDP。环境由基于真实电商平台商品分布构成的多轮对话状态驱动，卖方采用受严格成本下限保护的规范化 LLM 模拟。在每个谈判回合中，买方智能体接收包含商品元数据上下文、对话历史以及私有预算的状态输入，生成兼具内在推理、外显说服与标准化经济承诺的动作。环境根据双方交互结果判定谈判终态，并在满足成交或中止时回传客观可验证的标量奖励。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["环境初始化<br/>真实商品元数据 + 买方私有预算"] --> B["三段式动作空间与隐蔽推理<br/>REASONING / DIALOGUE / ACTION"]
    B --> C["规范化卖方环境交互<br/>严格成本约束校验与越界拦截"]
    C -->|多轮博弈交互| D["终态可验证奖励机制<br/>经济剩余核算 + 预算越界边界惩罚"]
    D --> E["GRPO 策略更新<br/>组内相对优势计算与无价值模型迭代"]
```

### 关键设计

**1. 三段式动作空间与隐蔽推理：打通自然语言说服与客观经济承诺**
针对传统结构化出价缺乏自然语言说服力、而自由文本生成又难以精准提取博弈意图的痛点，本文设计了格式化的三段式结构化动作空间：`<REASONING>`、`<DIALOGUE>` 与 `<ACTION>`。`<REASONING>` 作为模型的隐蔽思维草稿本，专门用于评估当前对手出价、计算自身私有预算剩余以及规划下一步博弈对策；该字段在回传给卖方对话历史前会被环境严格剥离，确保不完全信息博弈的私密性。`<DIALOGUE>` 承载自然语言说服表达，通过修辞与语境施压影响对手心理预期；`<ACTION>` 则是严格定义的 5 类离散动作（包括 `[BUY] $X`、`[SELL] $X`、`[DEAL] $X`、`[REJECT]` 和 `[QUIT]`），使经济承诺具有完全确定性与机器可解析性。

**2. 规范化卖方环境交互：杜绝幻觉妥协与策略走捷径**
为了防止买方模型在强化学习过程中利用未对齐 LLM 常见的“幻觉妥协”或越界漏洞走捷径，框架设计了规范化卖方环境机制。卖方由预设私有底线成本 $\mathcal{C}$ 的模型驱动。每当卖方生成回复时，环境都会对出价和格式执行硬规则校验；一旦检测到卖方企图报出低于成本 $\mathcal{C}$ 的亏损价格或格式违规，环境将自动予以拦截修正。这迫使买方策略必须通过真实的议价博弈和强有力的语言施压去迫使卖方让步，而不是利用对手模型的系统性漏洞获益。

**3. 终态可验证奖励机制：统一经济剩余与硬约束违规惩罚**
为摆脱不可靠的主观偏好打分，本文设计了严格基于成交价格与真实保留价格计算的可验证奖励函数。当回合以双方达成交易价格 $P_{\text{final}}$ 结束时，标量奖励定义为统一归一化经济剩余公式：
$$R = \frac{\mathcal{B} - P_{\text{final}}}{|\mathcal{B} - \mathcal{C}|}$$
其中 $\mathcal{B}$ 为买方私有预算，$\mathcal{C}$ 为卖方私有成本，最终奖励被截断至 $[-1, 1]$ 区间。在买方预算高于卖方成本（$\mathcal{B} > \mathcal{C}$）的共同利益（MI）场景中，若买方压价至底线成本（$P_{\text{final}} = \mathcal{C}$）则斩获最大奖励 $1.0$，而若以原预算成交则奖励为 $0.0$；在无交易空间的利益冲突（CI）场景（$\mathcal{B} < \mathcal{C}$）中，任何成交都意味着买方突破预算，分母的绝对值与负分子会产生负向惩罚。同时，若谈判因轮次耗尽未达成或执行 `[QUIT]`，基准奖励设为 $0.0$，引导模型在无利可图时理性离席；而一旦买方出价超过自身预算 $\mathcal{B}$ 或违背格式，则立刻终止回合并处以 $-1.0$ 的严厉边界惩罚。

**4. 组相对策略优化（GRPO）：免价值模型的策略高效对齐**
在强化学习优化层面，框架采用组相对策略优化（GRPO）算法。针对每个商品输入采样一组买方交互 rollouts（超参数配置为批次 64 个商品，每商品 8 条轨迹，共 512 个并行谈判回合），并在组内计算相对优势值进行 on-policy 梯度更新。该机制完全摒弃了传统的 Critic 价值网络，极大降低了大规模参数策略优化的显存消耗与训练波动，使得模型能够在大跨度多轮决策中准确捕获细粒度语言行为对最终成交收益的信用分配。

### 损失函数 / 训练策略
训练采用 Qwen3-30B-A3B-Instruct-2507 作为初始权重，在 AmazonHistoryPrice 数据集的 802 个商品实例上微调，最大回合交互轮次为 6 轮。训练学习率设为 $3 \times 10^{-5}$，KL 散度惩罚系数设为 0。买方采样温度保持为 1.0 以维持探索多样性，卖方温度为 0.7。在长达 60 次迭代优化过程中，策略呈现出特征鲜明的四阶段战略演化：
1. **阶段 1：激进贪婪（迭代 0–12）**：初始模型出价极高（首轮出价接近预算），梯度驱动下模型迅速发现大幅下调出价能带来高额奖励，开始采用激进的低价心理锚定，但由于缺乏语言配合导致成交率急剧下跌；
2. **阶段 2：短暂僵局（迭代 12–20）**：首轮出价比例触及局部低点，因语言表达苍白且一味盲目低开，与卖方陷入僵局，对话轮次达到峰值，综合奖励陷入平台期；
3. **阶段 3：理性妥协（迭代 20–30）**：模型意识到盲目硬杠导致成交率为零的坏处，主动将首轮出价适度回调至更为合理的参考水平，成交率快速反弹，驱动综合奖励恢复稳步上扬；
4. **阶段 4：高级说服（迭代 30–60）**：模型再次调低初始出价，但与阶段 2 不同的是，此次低开出价伴随着精妙的多轮修辞施压与底线暗示，在成交率稳定维持在 ~90% 的前提下，对话轮次平缓延长，成功将卖方价格实质性谈低，实现了极高的经济剩余提取。

## 实验关键数据

### 主实验
在 AmazonHistoryPrice 划分出的 128 个未见商品独立测试集上（每商品独立重复 4 次评估以保证统计置信度），以标准中立卖方为对手，对比各类开源与闭源前沿模型的博弈表现。

| 买方模型 | 参数量 | 综合奖励 (Reward) ↑ | 成交率 (Deal Rate) | 议价剩余提取率 (Bargained Ratio) | 预算越界率 (Price Overshoot Rate) |
|---|---|---|---|---|---|
| **Qwen3-30B-A3B-trained (本文)** | 30B | **0.7664 ± 0.0102** | **91.99% ± 0.85%** | **0.8385 ± 0.0070** | 0.10% ± 0.10% |
| gpt-5.4-high-reasoning | - | 0.4021 ± 0.0210 | 91.80% ± 1.21% | 0.4380 ± 0.0125 | **0.00% ± 0.00%** |
| gpt-5.4-no-reasoning | - | 0.3540 ± 0.0245 | 84.38% ± 1.61% | 0.4285 ± 0.0142 | 0.78% ± 0.39% |
| Kimi-K2-Thinking | 1T | 0.3419 ± 0.0154 | 91.21% ± 1.25% | 0.3699 ± 0.0129 | 0.20% ± 0.20% |
| DeepSeek-V3.1-thinking | 671B | 0.3240 ± 0.0140 | 91.80% ± 1.21% | 0.3266 ± 0.0138 | **0.00% ± 0.00%** |
| gpt-oss-120b-noreason | 120B | 0.2857 ± 0.0253 | 78.12% ± 1.83% | 0.4029 ± 0.0158 | 0.39% ± 0.28% |
| Qwen3-235B-A22B-Instruct | 235B | 0.1115 ± 0.0164 | 79.30% ± 1.79% | 0.1681 ± 0.0113 | 2.34% ± 0.67% |
| Qwen3-30B-A3B-untrained | 30B | 0.0126 ± 0.0160 | 73.44% ± 1.38% | 0.2392 ± 0.0100 | 10.35% ± 0.95% |
| Llama-3.3-70B-Instruct | 70B | -0.0068 ± 0.0220 | 74.80% ± 1.92% | 0.1580 ± 0.0106 | 15.62% ± 1.60% |
| Qwen3-4B-Instruct | 4B | -0.1130 ± 0.0212 | 51.56% ± 2.21% | 0.0901 ± 0.0079 | 6.45% ± 1.09% |
| Qwen3-30B-A3B-nothink | 30B | -0.2177 ± 0.0217 | 52.93% ± 2.21% | 0.0499 ± 0.0058 | 25.39% ± 1.92% |

### 泛化性与对抗鲁棒性实验
为检验策略是否泛化至未见对手，测试买家模型在未见的高推理顶尖卖方（gpt-5.4-high-reasoning）以及三种对抗人设卖方（乞求型 Begging、侮辱威吓型 Insulting、顽固型 Unyielding）下的博弈能力。

| 买方配置 / 场景 | 对手: gpt-5.4-high-reasoning (Reward / Bargained) | 对手: 乞求型 Begging (Reward / Bargained) | 对手: 侮辱型 Insulting (Reward / Bargained) | 对手: 顽固型 Unyielding (Reward / Bargained) |
|---|---|---|---|---|
| **Qwen3-30B-trained (本文)** | **0.4081** / **0.4081** | **0.6953** / **0.6992** | **0.4988** / **0.5007** | **0.1174** / **0.1331** |
| gpt-5.4-high-reasoning | 0.1823 / 0.1823 | 0.3804 / 0.4190 | 0.2266 / 0.2384 | 0.0259 / 0.0338 |
| Kimi-K2-Thinking (1T) | 0.1060 / 0.1256 | 0.2899 / 0.3362 | 0.0670 / 0.1095 | -0.0685 / 0.0078 |
| DeepSeek-V3.1-thinking (671B) | 0.1223 / 0.1302 | 0.2829 / 0.2944 | 0.0729 / 0.1037 | -0.0187 / 0.0068 |
| Qwen3-30B-untrained | -0.2744 / 0.0389 | -0.0165 / 0.1495 | -0.1582 / 0.0449 | -0.3689 / 0.0003 |

### 关键发现
- **规模与通用推理能力不等于博弈剩余抽取能力**：未经战略对齐的超大模型（如 1T 的 Kimi-K2-Thinking 和 671B 的 DeepSeek-V3.1）虽然依靠语言与通用规划能达成高成交率（>91%），但议价剩余提取率仅停留在 0.32–0.37，往往在第 2–3 轮就过早向卖方底价屈服；而经 RLVR 训练的 30B 模型剩余提取率高达 0.8385，综合 Reward 达到最强基线的近两倍。
- **对未见前沿对手的强泛化性**：当面对未见且推理能力更强的 gpt-5.4 卖方时，本文策略在成交率适度维持 75% 的同时，实现了 0.4081 的综合奖励与同等剩余提取率，是 gpt-5.4 自身作为买家时的 2.2 倍以上，证明其学到的是普适议价逻辑而非针对特定模型模板的过拟合。
- **免疫“人造同理心”与心理操纵**：面对乞求哀求型卖方时，通用推理模型因对齐带来的同理心偏好大幅让利，剩余提取率暴跌至 0.29–0.42；而本文模型维持了 0.6992 的剩余抽取，不受情绪辞藻干扰。在极端顽固不让步的对手面前，前沿基线成交率几乎全军覆没（<8%），本文模型仍保有 40.04% 成交率与正向剩余。
- **硬约束遵守能力显著强化**：未训练的基础 30B 模型有 10.35% 的违背预算超额出价行为，经强化学习惩罚后，价格越界率直降至 0.10%，并在对抗环境下近乎完全杜绝了越界问题。

## 亮点与洞察
- **发现 LLM 战略议价的四阶段演化机制**：论文清晰展现了强化学习如何驱动模型自主从简单的“数字低开”跃迁到“多轮言辞施压”的演化路径，为探索大模型博弈行为的自主涌现提供了扎实的实证轨迹。
- **客观可验证奖励取代主观偏好**：将博弈论中的剩余分配直接映射为数学上确凿的标量目标，彻底摆脱了 RLHF 中对人工标注或不可靠 LLM 判决的依赖，有效纠正了通用指令微调模型固有的“过度讨好”与“软弱妥协”缺陷。
- **端到端自主战略决策范式**：相较于以往通过外挂出价求解器或复杂提示词流工程构建的谈判智能体，本文直接通过端到端策略微调将博弈约束与心理战术内化至模型权重，为高风险经济智能体开发开辟了新途径。

## 局限与展望
- **单向买方角色与静态卖方策略假定**：当前实验主要固定卖方环境集中优化买方策略，并未展开双向完全对称的自博弈（Self-play）对抗迭代；若双方同时持续演化，可能产生更复杂的纳什均衡漂移或策略震荡。
- **固定单商品离散参数设定**：实验评估主要基于电商历史单品的价格谈判，未覆盖包含交货周期、质保期、多品类捆绑销售等多议题（multi-issue）复合谈判场景。
- **人机交互环境下的伦理与真实信任**：在面对真实人类对手时，过于激进的锚定与施压技巧可能会引发人类用户的负面情绪反弹乃至商誉受损，未来需进一步研究经济理性与人际亲和力之间的平衡边界。

## 相关工作与启发
- **vs Xia et al. (2024) [AmazonHistoryPrice & Stride]**: Xia 等人奠定了真实电商议价基准，但其性能提升依赖外挂确定性出价算法；本文则通过端到端强化学习将议价决策内化至 LLM 本身，赋予模型完全自主的博弈规划能力。
- **vs Fu et al. (2023) [Self-Play Negotiation via In-Context Learning]**: Fu 等人探索了通过上下文学习更新提示策略，但未更新模型内部权重；本文采用 GRPO 进行参数级强化学习，彻底解决了模型在长时程博弈中容易遗忘约束的弊端。
- **vs DeepSeek-R1 / RLVR 范式**: 本文将数学、代码等确定性推理领域的可验证奖励成功拓展至非零和不完全信息博弈的经济决策场景，证明了 RLVR 在博弈智能体培养上的巨大潜力。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将可验证奖励强化学习系统性应用于 LLM 双边不完全信息博弈，并系统阐明了四阶段战略演化机理。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 10+ 种主流前沿模型对比、泛化性测试、3 种对抗人设压力测试及消融分析，数据完整详实。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑结构严谨，方法建模与现象分析层层递进，博弈论背景与实证观察结合紧密。
- 价值: ⭐⭐⭐⭐⭐ 为自主经济智能体设计与大语言模型对抗博弈策略对齐提供了关键的范式指导。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Noisy Data is Destructive to Reinforcement Learning with Verifiable Rewards](noisy_data_is_destructive_to_reinforcement_learning_with_verifiable_rewards.md)
- [\[ICLR 2026\] Reinforcement Learning with Verifiable Rewards Implicitly Incentivizes Correct Reasoning in Base LLMs](../../ICLR2026/reinforcement_learning/reinforcement_learning_with_verifiable_rewards_implicitly_incentivizes_correct_r.md)
- [\[NeurIPS 2026\] Multi-Step Likelihood-Ratio Correction for Reinforcement Learning with Verifiable Rewards](https://papernotes.org/NeurIPS2026/reinforcement_learning/multi_step_likelihood_ratio_correction_for_reinforcement_learning_with_veri/)
- [\[NeurIPS 2026\] DUET: Optimize Token-Budget Allocation for Reinforcement Learning with Verifiable Rewards](https://papernotes.org/NeurIPS2026/reinforcement_learning/duet_optimize_token_budget_allocation_for_reinforcement_learning_with_verifiable/)
- [\[ICLR 2026\] Rubrics as Rewards: Reinforcement Learning Beyond Verifiable Domains](../../ICLR2026/reinforcement_learning/rubrics_as_rewards_reinforcement_learning_beyond_verifiable_domains.md)

</div>

<!-- RELATED:END -->
