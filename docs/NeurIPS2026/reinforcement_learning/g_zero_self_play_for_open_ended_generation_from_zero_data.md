---
title: >-
  [论文解读] G-Zero: Self-Play for Open-Ended Generation from Zero Data
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][强化学习][自演化LLM] G-Zero 用 Hint-δ 衡量提示如何改变生成者对原答案的似然，通过 GRPO 训练提议者，再用长度归一化 DPO 训练无提示作答。两轮后，两个模型的七项指标均值均高于各自初始模型，但不是每项都上涨。
tags:
  - "NeurIPS 2026"
  - "其他"
  - "自演化LLM"
  - "无验证器强化学习"
  - "自我博弈"
  - "DPO"
  - "GRPO"
date: 2026-10-30
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/reinforcement_learning/g_zero_self_play_for_open_ended_generation_from_zero_data/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/reinforcement_learning/g_zero_self_play_for_open_ended_generation_from_zero_data/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# G-Zero: Self-Play for Open-Ended Generation from Zero Data

**会议**: NeurIPS 2026  
**arXiv**: [2605.09959](https://arxiv.org/abs/2605.09959)  
**代码**: [https://github.com/Chengsong-Huang/G-Zero](https://github.com/Chengsong-Huang/G-Zero)  
**领域**: 强化学习  
**关键词**: 自演化LLM, 无验证器强化学习, 协同演化博弈, Hint-δ, 偏好优化  
**网页版**: [https://papernotes.org/NeurIPS2026/reinforcement_learning/g_zero_self_play_for_open_ended_generation_from_zero_data/](https://papernotes.org/NeurIPS2026/reinforcement_learning/g_zero_self_play_for_open_ended_generation_from_zero_data/)  

## 一句话总结
G-Zero 用提示对原答案似然的影响来训练提议者，再用有提示和无提示的回答构造偏好对，让生成者练习独立作答；在两个已有预训练模型上，两轮后的七项评测均值均有提升。

## 研究背景与动机
在数学推理等闭域任务中，可以用答案是否正确来判断一次自博弈是否有收获。但对写作或建议类问题，通常没有唯一正确的答案。用另一个模型来打分可以补上反馈，却也可能让被训练模型学会迎合裁判的长度或格式偏好，而不是真的把问题答得更好。

G-Zero 不让第三个模型判断两份答案孰优。它先观察：加上一条提示后，生成者还会不会像原来那样续写自己已经给出的答案？这个变化不等于质量提升，但为探索哪些问题值得生成者再答一次提供了信号。这里的「零数据」指不使用外部任务训练集或人工偏好标注做这轮后训练，不是从零预训练，也不是评测不用外部裁判。

**核心 idea：用 Hint-$\delta$ 引导提议者寻找对当前生成者有影响的问题—提示对，再把有提示的回答作为伪偏好目标，训练生成者在只见问题时复现这类回答。**

## 方法详解

### 整体框架
每轮先固定生成者，让提议者出题并附提示；用 Hint-$\delta$ 衡量提示对原作答路径的影响，以此做提议者优化。再固定提议者，从新采样的题目取得有提示和无提示两份回答，经偏好对筛选后做长度归一化 DPO。更新后的生成者既为下一轮提供反馈，也能在推理时单独作答。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["采样问题与提示<br/>固定生成者"] --> B["Hint-δ<br/>同一答案打两次分"]
    B --> C["提议者优化<br/>扣除惩罚后做 GRPO"]
    C --> D["固定提议者<br/>采样有提示与无提示回答"]
    D --> E["偏好对筛选<br/>重算 Hint-δ 并清洗"]
    E --> F["长度归一化 DPO<br/>只用问题训练"]
    F -->|下一轮| A
    F -->|推理| G["生成者独立作答"]
```

### 关键设计

**1. Hint-$\delta$：同一份无提示回答打两次分**

对问题 $q$，生成者先在无提示条件下采样回答 $a_{\text{hard}}=(a_1,\ldots,a_T)$。随后固定这串 token 和所有答案前缀，分别在只见 $q$ 和同时看见提示 $h$ 的条件下打分。原文式 (3) 用的是「无提示减有提示」：

$$
\delta(q,h,a_{\text{hard}})=\frac{1}{T}\sum_{t=1}^{T}\bigl[\log\pi_G(a_t\mid q,a_{<t})-\log\pi_G(a_t\mid q,h,a_{<t})\bigr].
$$

正值表示提示让原答案变得更不可能，不代表另一份答案已被验证更好，也不是两份回答之间的似然差或距离。对按 $\pi_G(\cdot\mid q)$ 采样的完整序列，未做长度归一化的对数比的期望才对应相应方向的 KL；这里实际用的是单次采样的逐 token 均值。用均值避免逐项累加直接奖励长度，但不意味着统计上与长度无关：第一轮原始池的 1,824 条样本中，它与无提示回答字符数的 Spearman 相关为 $-0.41$。

**2. 提议者优化：把变化幅度与提示长度、出题重复分开**

生成者冻结时，提议者用 Hint-$\delta$ 减去两项惩罚作为奖励。提示每超出 200 字符 100 字符，扣 0.03（线性计费，不是硬上限）。同一步的题目按 sentence-BLEU 用平均链接、阈值 0.5 聚类；每题扣去所在簇占批次的比例，这是文本重合度惩罚，不是语义等价检测。格式错误不算 $\delta$，以 $-1$ 为固定惩罚并仍计重复惩罚。GRPO 用组内标准化奖励作为相对优势，实验目标不另加 KL 项。

**3. 偏好对筛选：在已探索出的题目池里保留较低的 $\delta$**

提议者冻结后，生成者对同一题分别采样无提示回答和有提示回答。筛选时仍用新的无提示回答按式 (3) 计算 $\delta$，保留当轮经验分布的下半区，不额外剔除近零样本。提议者想找到能改变原作答路径的提示；偏好训练则不必选变化最大的例子。作者推测较低 $\delta$ 的样本更可能提供结构上的细微改进，较高 $\delta$ 更容易夹带答案，但分数本身既不验证这个解释，也不测量有提示回答距参考策略有多远。

清洗还要求有提示回答为 100–10,000 字符，有提示与无提示回答的字符数之比不大于 2.5，并剔除 zlib 压缩比低于 0.15、有至少 30 字符的题面共同前缀或含原始角色标记的候选。

**4. 长度归一化 DPO：把提示留在采样环节，不留在训练输入里**

保留下来的有提示回答作选中项，无提示回答作拒绝项，两者都是同一生成者的样本，偏好方向是规则给出的伪标签。DPO 在两边都只输入原问题 $q$；参考模型是该轮开始时的冻结生成者。式 (6) 先把每个回答相对参考模型的序列对数似然比除以各自的 token 数，再用标准 DPO 的 logistic 损失拉开选中项和拒绝项的分数。这降低了长回答因累加更多 token 而占优势的机会，但不保证不产生新的长度偏差。

### 一个完整示例
附录 F 图 5 以写作为例：无提示回答沿用通用模板；有提示回答把开头的轶事或统计、把支出解释为投资、给出可衡量结果这三点写进文章。训练时，先看这条提示怎样改变通用模板回答的似然；如果这一对样本通过筛选，两份回答就在只给题目的条件下形成偏好对。图 5 展示的是采样对，并未单独验证更新后的模型会在这道题上复现这三点。

### 损失函数 / 训练策略
**实验配置（附录 C）**：LoRA rank 为 32。提议者的 GRPO 批大小 128、组大小 16、学习率 $4\times10^{-5}$，每轮 6 步；每轮目标为 2,000 题。生成者采样温度 0.7，DPO 的 $\beta=2.0$、学习率 $1\times10^{-5}$、批大小 8、最多 50 步。

**理论边界（§3.4、附录 D）**：定理 1 分析的是理想化的标准 DPO，不是实验中的长度归一化 DPO。它假设真实奖励对有界特征线性、干净偏好满足 Bradley–Terry 模型，并在固定参考策略的 Gibbs 策略类内精确求解所有轮次累积样本上的正则化标准 DPO。保留样本还须满足目标题目分布覆盖（失配系数 $C_Q$）、特征方向覆盖（$\alpha_{\rm S}$）和自归一化伪标签误差控制（$\eta_\delta$）；这些不是 BLEU 惩罚或下半区筛选自动保证的。

在上述条件下，以高概率存在某一轮 $t_0\le T$，其目标分布上的期望真实奖励减参考 KL 的目标值距最优不超过 $\widetilde O(\varepsilon+\kappa_{\rm BT}^{-1}\sqrt{\eta_\delta})$；所需保留样本数为 $\widetilde O(C_Q d^2/(\alpha_{\rm S}^2\kappa_{\rm BT}^2\varepsilon^2))$，其中 $d$ 是特征维数，$\kappa_{\rm BT}$ 是偏好模型的曲率下界。这是最佳迭代保证，不是每轮单调提升或实测系统长期稳定的证明。

## 实验关键数据

### 主实验
原文表 1。AIME 24/25 在温度 0.7 下每题独立采样 32 次，报告平均正确率 mean@32，不是 pass@32。IFEval 用贪心解码，p/i 分别表示提示级/指令级，S/L 表示严格/宽松。AlpLC 是 AlpacaEval 2.0 相对 GPT-4-Turbo 的长度控制胜率，由 Qwen3-235B-A22B-Instruct-2507 评判；裁判用于评测而非训练。表中数值均为百分比。

| 模型 | 方法 / 阶段 | AlpLC (%) | IF-pS (%) | IF-pL (%) | IF-iS (%) | IF-iL (%) | AIME24 (%) | AIME25 (%) | 七项均值 (%) |
|---|---|---|---|---|---|---|---|---|---|
| **Qwen3-8B-Base** | 初始模型 | 8.94 | 43.07 | 50.28 | 56.00 | 61.75 | 10.42 | 7.19 | 33.95 |
| | R-Zero | 8.04 | 37.56 | 42.79 | 54.12 | 57.37 | 14.92 | 13.34 | 32.59 |
| | G-Zero (Round 1) | 9.07 | 42.33 | 50.83 | 56.24 | 62.71 | 12.19 | 11.36 | 34.96 |
| | G-Zero (Round 2) | 8.47 | 43.81 | 50.83 | 57.92 | 63.43 | 11.15 | 12.40 | 35.43 |
| **Llama-3.1-8B-Instruct** | 初始模型 | 24.12 | 58.41 | 65.80 | 69.42 | 75.30 | 5.94 | 0.42 | 42.77 |
| | R-Zero | 21.74 | 56.94 | 62.47 | 66.74 | 72.93 | 5.07 | 0.34 | 40.89 |
| | G-Zero (Round 1) | 23.88 | 58.59 | 66.35 | 69.78 | 75.54 | 6.35 | 1.04 | 43.08 |
| | G-Zero (Round 2) | 27.86 | 59.52 | 66.35 | 70.38 | 75.78 | 6.77 | 0.63 | 43.90 |

### 消融实验
原文表 3，仅比较 Qwen3-8B-Base 第一轮的 $\delta$ 保留分位区间；全区间仅表示取消 $\delta$ 截断，不是取消所有清洗。总均值是七项原始指标的平均，不是下表三个能力轴的等权平均。

| $\delta$ 分位区间 | 对话 (AlpLC, %) | IFEval (四项均值, %) | 数学 (两项均值, %) | 七项均值 (%) |
|---|---|---|---|---|
| 初始模型 | 8.94 | 52.78 | 8.81 | 33.95 |
| $[0,50]$（默认） | 9.07 | 53.03 | 11.78 | 34.96 |
| $[20,80]$ | 9.07 | 51.82 | 12.54 | 34.40 |
| $[50,100]$ | 9.68 | 51.97 | 10.37 | 34.04 |
| $[0,100]$ | 9.10 | 53.08 | 10.58 | 34.65 |

### 关键发现
- **总体均值提高，不代表逐项上升。** 相对初始模型，第二轮 Qwen 的 AIME25 提升 5.21 个百分点，AlpLC 下降 0.47 个百分点；R-Zero 在该模型上的两项 AIME 都高于 G-Zero 两轮。Llama 第二轮对初始模型七项均为正，AlpLC 提升 3.74 个百分点，但 AIME25 低于第一轮（1.04% 降至 0.63%）。
- **默认筛选只在这组实验中均值最高。** 中间区间的数学得分最高，上半区的对话得分最高；不截断时 IFEval 略高于默认方案，数学则低 1.20 个百分点。这些方向与作者的答案泄漏假说相容，但实验未直接测量泄漏，区间还保留了不同比例的候选。
- **跨域迁移与协同演化仍是解释，不是因果结论。** 表 2 中，Qwen 第一轮保留池的数学与代码合计 18.6%，写作和解释的平均 $\delta$ 分别为 0.060 和 0.058，高于数学的 0.045；未排除数学样本对 AIME 提升的影响。图 4 显示第二轮 $\delta$ 中位数右移，但不能据此推断提示质量持续提升。

## 亮点与洞察
- **训练信号与评测标准分离**：不必先定义开放式好答案，便能用同一生成者在不同条件下的样本构造训练对；但独立评测仍不可少，因为似然变化不能校准真实偏好。
- **探索与学习不必用同一排序目标**：提议者奖励高 $\delta$ 以扩大探索，生成者筛选较低 $\delta$ 以避免只学变化最大的样本。表 3 支持在所测配置中这样做有用，不证明下半区普遍最优。

## 局限与展望
- **第三轮失效**：Llama-3.1-8B-Instruct 的探索性第三轮里，所有 1,994 个候选对都因有提示回答过短而被过滤。作者推测提议者可能在后期找到能改变似然、却缺乏实际指导价值的提示，长度归一化 DPO 又可能加剧缩短；没有单独隔离两者的因果贡献。
- **单次运行**：主表没有跨种子误差条；AIME 24/25 各只有 30 道独立题目，每题多次采样不能替代更多题目，微小分差不宜过读。
- **安全性不是内生似然的属性**：无人工标签不等于已完成价值对齐；作者建议进行独立安全评估或引入人工检查点，本文未验证这些措施的效果。

## 相关工作与启发
- **vs R-Zero [Huang et al., 2025]**: R-Zero 以多次采样的多数投票为反馈，针对答案可比较的闭域任务；G-Zero 改用同一题的提示前后条件来构造训练信号。
- **vs LLM-as-a-Judge [Gu et al., 2024]**: G-Zero 不从裁判打分构造训练奖励，但自己的奖励代理仍可能被利用，且开放式评测仍可以使用裁判。
- **vs NOVER [Liu et al., 2025] / RLPR [Yu et al., 2025]**: 这类工作研究如何从模型生成过程提取无验证器信号；G-Zero 的特点是主动提出题目与提示，并将同一模型采样的回答用于偏好训练。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 巧妙利用提示前后逐 token 对数似然差异构造内在认知差距信号，摆脱了外部裁判依赖，框架设计独树一帜。
- 实验充分度: ⭐⭐⭐⭐ 在两大多样化模型家族上验证了跨域有效性，提供详实的消融与迁移分析，唯多轮迭代稳定性（R3坍塌）尚待完善。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导完备自洽，方法论逻辑环环相扣，实验动机与机理解释透彻深入。
- 价值: ⭐⭐⭐⭐⭐ 为无真值标签、无人工监督下的超人类前沿模型自我演化开辟了极具启发性的技术路线。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] R-Zero: Self-Evolving Reasoning LLM from Zero Data](../../ICLR2026/reinforcement_learning/r-zero_self-evolving_reasoning_llm_from_zero_data.md)
- [\[ICLR 2026\] LongWriter-Zero: Mastering Ultra-Long Text Generation via Reinforcement Learning](../../ICLR2026/reinforcement_learning/longwriter-zero_mastering_ultra-long_text_generation_via_reinforcement_learning.md)
- [\[ICLR 2026\] From Verifiable Dot to Reward Chain: Harnessing Verifiable Reference-based Rewards for RL of Open-ended Generation](../../ICLR2026/reinforcement_learning/from_verifiable_dot_to_reward_chain_harnessing_verifiable_reference-based_reward.md)
- [\[NeurIPS 2026\] Toward Online Robust Zero-Sum Markov Games with Function Approximation](https://papernotes.org/NeurIPS2026/reinforcement_learning/toward_online_robust_zero-sum_markov_games_with_function_approximation/)
- [\[ICLR 2026\] QuRL: Rubrics As Judge For Open-Ended Question Answering](../../ICLR2026/reinforcement_learning/qurl_rubrics_as_judge_for_open-ended_question_answering.md)

</div>

<!-- RELATED:END -->
