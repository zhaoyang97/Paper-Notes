---
title: >-
  [论文解读] Diversifying RLVR Rollouts via First-Token Exploration
description: >-
  [ICLR 2027][Reasoning][RLVR] 针对可验证奖励强化学习（RLVR）中采样组多样性不足的瓶颈，本文发现回复首词元存在「概率极度集中但下游正确率几乎持平」的错配，据此提出零额外推理开销的首词元探索方法 REFT，在 0.5B–14B 多个模型及数学推理与代码生成任务上同步提升 Pass@1、Pass@8 与 Pass@64。
tags:
  - "ICLR 2027"
  - "Reasoning"
  - "RLVR"
  - "首词元探索"
  - "采样多样性"
  - "GRPO"
  - "DAPO"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_reasoning/diversifying_rlvr_rollouts_via_first-token_exploration/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_reasoning/diversifying_rlvr_rollouts_via_first-token_exploration/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Diversifying RLVR Rollouts via First-Token Exploration

**会议**: ICLR 2027  
**arXiv**: [2605.28295](https://arxiv.org/abs/2605.28295)  
**OpenReview**: [https://openreview.net/forum?id=4H7FrE66De](https://openreview.net/forum?id=4H7FrE66De)  
**领域**: LLM 推理  
**关键词**: RLVR, 首词元探索, 采样多样性, GRPO, DAPO  
**网页版**: [https://papernotes.org/ICLR2027/llm_reasoning/diversifying_rlvr_rollouts_via_first-token_exploration/](https://papernotes.org/ICLR2027/llm_reasoning/diversifying_rlvr_rollouts_via_first-token_exploration/)  

## 一句话总结
针对可验证奖励强化学习（RLVR）中采样组多样性不足的瓶颈，本文发现回复首词元存在「概率极度集中但下游正确率几乎持平」的错配，据此提出零额外推理开销的首词元探索方法 REFT，在 0.5B–14B 多个模型及数学推理与代码生成任务上同步提升 Pass@1、Pass@8 与 Pass@64。

## 研究背景与动机
在 GRPO 和 DAPO 等基于分组采样的 RLVR 范式中，策略针对同一道题生成一组候选轨迹，由自动验证器打分并通过组内相对优势更新参数。这意味着有限的采样组直接决定了模型能看到多少种解法：一旦组内轨迹高度雷同，或者所有样本都拿到了相同奖励，策略梯度就会失去对比信号。围绕如何维持采样多样性，已有工作大多把注意力集中在模型本身就犹豫不决的位置，例如在中间高熵分叉词元上放大梯度或做树搜索（如 LATR、Entropy-Tree、ERPO），或者采用多温度采样与温度退火策略。相比之下，回复最开头的第一个语义词元（例如数学推理中 `<think>` 后的 “First”、“Let”、“To”）往往被视为低熵且无关紧要的模板脚手架，甚至被前缀复用类方法刻意固定下来以节省算力。

本文通过系统诊断颠覆了这一直觉，揭示了首词元位置上极具反差的「低语义负载、高分布杠杆」现象。在从 3B 到 72B 的 Qwen、Llama、Gemma 系列指令微调模型上，首词元的先验概率高度尖锐，排名第 1 与第 20 的词元概率差距可达 $10^3$ 至 $10^7$ 倍；然而如果强行固定这些低概率首词元再由原解码器正常续写，最终答案的正确率在 Top-20 范围内几乎持平（例如 Qwen2.5-7B-Instruct 在 GSM8K 上第 1 名与第 20 名的概率相差约 5 万倍，正确率却分别是 87.69% 与 85.41%）。更关键的是，去掉首词元本身后再比较后续文本的语义嵌入，不同首词元会像路由器一样把整条续写轨迹导向不同的推理区域。而标准 GRPO 训练还会把轨迹级正优势一视同仁地加到高频开头词上，进一步拉高 Top-1 首词元概率；单纯调高采样温度则既无法在小采样组里可靠覆盖低概率开头（即使 $T=2.0$，第 20 名词元在 8 条采样中被抽中至少一次的概率也只有约 1.4%），又会连带扰动后续脆弱的推理步骤。

既然模型在首词元处存在「过度自信但容错极高」的盲区，最直接的破局方式就不是在高熵脆弱点注入噪声，而是把有限的采样预算显式分摊到策略自身认可的多个候选开头上。**核心 idea：提出 REFT（Rollout Exploration with First-Token Diversification），在每道题的回复起始位置从策略 Top-$N$ 合法首词元中均匀无放回抽取 $K$ 个，并将整组采样预算均分给这 $K$ 个首词元，其余续写解码、验证打分与 RL 目标函数完全保持不变。**

## 方法详解

### 整体框架
REFT 是一个完全作用于采样构造阶段的即插即用模块，不修改模型结构、验证器、奖励函数或底层 RLVR 算法（兼容 GRPO 与 DAPO）。对于给定提示词，系统先跳过对话模板、空白字符以及 `<think>` 等结构控制符，定位到回复的首个语义词元位置，提取当前行为策略下的 Top-$N$ 合法候选词元；随后从中均匀无放回抽取 $K$ 个首词元，为每个选中的首词元分配 $G/K$ 条独立续写槽位；最后把这 $G$ 条完整轨迹直接送入标准的验证器打分与分组策略更新流程。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["提示词与起始上下文 c(x)"] --> B["候选首词元提取<br/>取策略 Top-N 合法首词元"]
    B --> C["均匀无放回抽样与预算均分<br/>抽 K 个首词元，各分配 G/K 槽位"]
    C --> D["原生续写与无修正损失直连<br/>原解码器续写 + 标准 GRPO/DAPO 更新"]
    D --> E["策略参数更新"]
```

### 关键设计

**1. 候选首词元提取：从策略自身先验中界定低负载探索池**

直接引入外部提示词或人工编写的思维链前缀容易造成分布偏移，也难以跨数学和代码任务泛化。REFT 将回复起始上下文 $c(x)$ 明确定义为首个语义词元之前的全部条件前缀（包括用户提示词、对话模板的助手前缀、空白字符以及 `<think>` 等显式思考标记；对于直接写代码的模型则只包含助手前缀），随后在当前行为策略 $\pi_{\theta_{\text{old}}}(\cdot \mid c(x))$ 下选取概率最高的 $N$ 个合法语义词元构成候选池 $\mathcal{F}_N(x) = \{f_1(x), \dots, f_N(x)\}$。

这一设计之所以成立，源于诊断实验发现的「概率-正确率解耦」窗口：在多个模型族上，Top-20 候选词元的下游正确率与 Top-1 差距通常不超过几个百分点（如 Gemma4-31B-it 上第 1 名概率高达 0.995、第 20 名仅 $3.22\times 10^{-7}$，但两者正确率分别是 96.66% 与 96.63%）。因此默认将候选宽度设为 $N=20$，既能囊括标准采样几乎永不触及的有效开头，又避免了候选池过大（如 $N=50$ 或 $100$）时混入极低质量词元、浪费有限采样预算。

**2. 均匀无放回抽样与预算均分：兼顾首词元覆盖面与组内回报估计稳定性**

如果直接从 Top-$N$ 候选池中独立抽取 $G$ 个不同首词元（即 $K=G$），每条首词元分支就只有 1 条续写轨迹，一旦该分支碰巧在后续推理中出现偶然失误，就很容易被组内相对优势误判；反之，如果整组共享同一个首词元（$K=1$），又退化为缺乏开头多样性的单一路由。REFT 因此引入可整除采样组大小 $G$ 的分支数 $K$（默认 $K=4$），先从 $\mathcal{F}_N(x)$ 中均匀无放回抽取 $K$ 个互异首词元 $\mathcal{S}_K(x)$，再对每个选中的首词元 $f \in \mathcal{S}_K(x)$ 用未改动的原解码器独立采样 $G/K$ 条续写轨迹，构成最终采样组：

$$\mathcal{Y}_G^{\mathrm{REFT}}(x) = \left\{(f, z_{f,j}) : f \in \mathcal{S}_K(x),\; z_{f,j} \sim \pi_{\theta_{\mathrm{old}}}(\cdot \mid c(x), f),\; j=1,\dots,G/K\right\}$$

在 $G=8$（GSM8K 与代码生成）时每个首词元对应 2 条续写，在 $G=16$（BigMath）时对应 4 条续写。这样既确保单个采样组内显式覆盖多个语义续写区域（如数学题中不同的拆解框架、代码题中不同的顶层组织方式如 `import`、函数定义或输入读取），又保留了足够的分支内重复采样来稳定验证回报估计。

**3. 原生续写与无修正损失直连：保留广域探索信号且零引擎改动**

构造出 $\mathcal{Y}_G^{\mathrm{REFT}}(x)$ 之后，REFT 不对首词元采样分布的改变做重要性采样（Importance Sampling）修正，而是直接将完整轨迹送入原有的 GRPO 或 DAPO 裁剪目标函数进行更新。作者在分析中指出，由于低排名候选词元的原策略概率比均匀分布 $1/N$ 低出数个数量级，若强行施加重要性权重修正，会把来自低概率首词元的轨迹梯度几乎压零，从而抵消扩大覆盖面的初衷；而底层 GRPO/DAPO 自带的 PPO 风格裁剪机制已足以维持训练稳定。

在工程实现上，REFT 无需修改 vLLM 等推理引擎内部逻辑：只需在回复起始位置发起一次标准对数概率查询获取 Top-$N$ 候选，在 CPU 端完成无放回抽样，再把选中的单个词元 ID 直接拼到对应采样槽位的输入提示 ID 末尾，即可走常规连续批处理与前缀 KV 缓存完成全部续写。这使得每步采样耗时与标准 GRPO 几乎持平（约 $1.00\times$），远低于其他探索基线。

### 损失函数 / 训练策略
REFT 沿用底层 GRPO 与 DAPO 的分组相对优势定义：对同一提示词的 $G$ 条采样轨迹奖励 $\{R_j\}_{j=1}^G$ 计算组内标准化优势

$$A_i = \frac{R_i - \operatorname{mean}(\{R_j\}_{j=1}^G)}{\operatorname{std}(\{R_j\}_{j=1}^G) + \epsilon}$$

并采用非对称裁剪区间 $\epsilon_{\mathrm{low}}=0.2, \epsilon_{\mathrm{high}}=0.28$ 的 PPO 风格策略目标。数学实验使用 AdamW-8bit 优化器、学习率 $5\times 10^{-6}$、批量大小 128、LoRA 秩 32、训练 1,000 步；GSM8K 组大小 $G=8$（最大长度 4,096，准确率/格式奖励权重 2.0/0.2），BigMath 与 BigMath-Easy 组大小 $G=16$（最大长度 8,192，权重 1.0/0.2），GRPO 每轮采样更新 4 次，DAPO 更新 1 次。代码生成实验采用 GRPO（$G=8$，最大长度 8,192，沙盒单元测试通过比例作为奖励）。训练监控显示，REFT 的裁剪外词元占比均值仅为 $1.61\times 10^{-4}$（与 GRPO 的 $8.18\times 10^{-5}$ 同属 $<0.02\%$ 极低水平），平均梯度范数略高于基线（0.049 vs 0.036），全程无梯度尖峰或奖励崩塌。

## 实验关键数据

### 主实验
在数学推理方面，作者在 6 个不同规模与代际的模型（0.5B–14B）上评测了 GRPO、DAPO 及其 REFT 变体，其中 Math Avg. 为 MATH-500、AIME24、AIME25 与 AMC23 四项竞赛基准的算术平均（不含 GSM8K）。核心对比结果如下表所示（Qwen2.5-0.5B-Instruct 在 GSM8K 上同样全面提点：GRPO Pass@1/8/64 由 51.71/78.17/91.05 升至 54.21/79.68/93.71）：

| 模型与方法 | GSM8K Pass@1 | GSM8K Pass@8 | GSM8K Pass@64 | Math Avg. Pass@1 | Math Avg. Pass@8 | Math Avg. Pass@64 |
|-----------|--------------|--------------|---------------|------------------|------------------|-------------------|
| Qwen2.5-3B-Instruct (GRPO) | 84.53 | 95.38 | 98.64 | 28.91 | 48.39 | 64.34 |
| Qwen2.5-3B-Instruct (GRPO + REFT) | **86.28** | **96.13** | **99.39** | **32.13** | **52.38** | **67.82** |
| Qwen2.5-3B-Instruct (DAPO) | 86.05 | 95.15 | 97.65 | 30.42 | 48.82 | 65.13 |
| Qwen2.5-3B-Instruct (DAPO + REFT) | **86.20** | **96.06** | **98.18** | **35.09** | **52.92** | **69.18** |
| Llama3.2-3B-Instruct (GRPO) | 75.66 | 92.12 | 97.95 | 17.02 | 36.20 | 55.03 |
| Llama3.2-3B-Instruct (GRPO + REFT) | **77.63** | **94.09** | **98.56** | **17.95** | **38.64** | **58.99** |
| Llama3.2-3B-Instruct (DAPO) | 73.84 | 93.10 | 97.35 | 18.26 | 38.90 | 56.28 |
| Llama3.2-3B-Instruct (DAPO + REFT) | **78.47** | **94.01** | **98.48** | **21.50** | **41.33** | **59.34** |
| Qwen2.5-7B-Instruct (GRPO) | 91.05 | 97.12 | 98.33 | 37.58 | 55.35 | 68.95 |
| Qwen2.5-7B-Instruct (GRPO + REFT) | **91.89** | **97.42** | **98.94** | **43.82** | **59.72** | **71.54** |
| Qwen2.5-7B-Instruct (DAPO) | 91.36 | 96.74 | **98.48** | 39.14 | 55.77 | 69.74 |
| Qwen2.5-7B-Instruct (DAPO + REFT) | **92.27** | **97.27** | 98.41 | **42.21** | **58.78** | **71.39** |
| Qwen3.5-9B (GRPO → GRPO + REFT) | - | - | - | 57.55 → **63.20** | - | - |
| Qwen2.5-14B-Instruct (GRPO → GRPO + REFT) | - | - | - | 40.93 → **45.04** | - | - |

在代码生成 RLVR 上（基于沙盒单元测试奖励，GRPO，$G=8$），REFT 在两个风格迥异的模型（含显式 `<think>` 推理链的 DeepSeek-R1-Distill-Qwen-7B 与直接输出代码的 Qwen2.5-Coder-3B-Instruct）的全部 12 项对比中均取得正向增益：

| 模型与方法 | HumanEval+ Pass@1 | HumanEval+ Pass@8 | MBPP+ Pass@1 | MBPP+ Pass@8 | LCB v4 Pass@1 | LCB v4 Pass@8 |
|-----------|-------------------|-------------------|--------------|--------------|---------------|---------------|
| DeepSeek-R1-Distill-Qwen-7B (GRPO) | 72.0 | 86.6 | 61.9 | 78.3 | 22.3 | 32.5 |
| DeepSeek-R1-Distill-Qwen-7B (GRPO + REFT) | **73.2** | **87.8** | **65.1** | **79.9** | **23.1** | **33.7** |
| Qwen2.5-Coder-3B-Instruct (GRPO) | 79.3 | 90.2 | 63.8 | 79.1 | 10.2 | 17.8 |
| Qwen2.5-Coder-3B-Instruct (GRPO + REFT) | **82.3** | **92.1** | **64.8** | **80.7** | **10.8** | **18.8** |

### 消融实验
在严格对齐的 Qwen2.5-3B-Instruct + GSM8K + GRPO（$G=8$）设置下，作者将 REFT 与多温度采样、树搜索方法、位置/温度对照、首词元损失掩码以及 $N/K$ 超参进行了系统消融：

| 配置 | Pass@1 | Pass@8 | Pass@64 | 每步采样耗时 | 说明 |
|------|--------|--------|---------|--------------|------|
| GRPO (标准采样) | 84.53 | 95.38 | 98.64 | $1.00\times$ | 基线 |
| GRPO + REFT ($N=20, K=4$) | **86.28** | **96.13** | **99.39** | $\approx 1.00\times$ | 唯一在三档预算全胜的方案 |
| Rollout-MT | 85.06 | 95.45 | 98.33 | $3.80\times$ | 组内多温度采样，Pass@64 低于基线 |
| Token-MT | 85.67 | 95.68 | 97.95 | $1.34\times$ | 高熵词元升温，Pass@64 明显回落 |
| LATR | 84.61 | 96.06 | 97.73 | $4.81\times$ | 树搜索分支剪枝，开销最高且 Pass@64 受损 |
| First-token $T=2.0$ | 85.59 | 95.83 | 98.56 | - | 仅调高首词元温度，无法保证低概率覆盖 |
| Second-token control | 85.29 | 95.60 | 98.48 | - | REFT 移至第 2 词元，受制于既定首词元 |
| Max-entropy control | 85.37 | 95.45 | 97.95 | - | REFT 移至前 64 词元最高熵处，落入推理中段 |
| GRPO + first-token mask | 84.61 | 95.75 | 98.64 | - | 仅屏蔽首词元梯度几乎无效 |
| GRPO + REFT + first-token mask | 85.75 | 95.98 | 99.01 | - | 屏蔽首词元梯度后 REFT 仍全面优于掩码基线 |
| REFT ($N=10 / 50 / 100, K=4$) | 86.20 / 85.82 / 85.14 | 95.83 / 95.30 / 94.92 | - | - | $N$ 过大引入过稀词元会拖累 Pass@8 |
| REFT ($N=20, K=1 / 2 / 8$) | 84.23 / 85.51 / 85.82 | 95.15 / 95.68 / 95.38 | - | - | $K=1$ 无覆盖，$K=8$ 每支单样本易受偶然失误影响 |

### 关键发现
- **打破 Pass@1 与 Pass@64 的此消彼长**：在 Rollout-MT、Token-MT、LATR 等对比方案上，虽然 Pass@1/Pass@8 有所上升，但 Pass@64 全部跌破标准 GRPO，复现了 RLVR 缩小策略支撑集的现象；REFT 则是唯一在 Pass@1、Pass@8、Pass@64 同步领跑的方法，在 Math Avg. 上将 Pass@64 平均拉高 +3.13 个百分点（3 组随机种子重复实验同样稳定提升 3.10–5.07 分）。
- **收益来自首词元显式覆盖带来的续写探索，而非单纯抑制首词元强化**：将首词元策略损失权重置零后，标准 GRPO 几乎没有收益（84.53 → 84.61），而叠加 REFT 仍能在三档预算全面领先掩码基线（85.75 / 95.98 / 99.01）；同时训练过程中的零方差全错组（all-wrong）比例显著低于标准采样，说明新增多样性转化为了真正可解的有效路径。
- **极低开销且不损通用能力**：在三组性能剖析配置中，REFT 的平均回复长度比标准采样反而缩短了 5.55%（321.66 → 303.82 词元），总 GPU 小时微降 0.41%；在无需 REFT 干预的标准推理评测下，IFEval、BBH 与 MMLU-Pro 的得分与原模型及标准 GRPO 持平甚至略优（误差在 0.2 分以内）。

## 亮点与洞察
- **反直觉的「低熵高杠杆」探索视角**：主流 RLVR 探索几乎一致押注在高熵犹豫点，本文反其道而行之，证明模型在最笃定的首词元处反而隐藏着最廉价的多样性红利——语义负载低因此几乎不掉正确率，自回归位置最靠前因此能重塑整条续写分布。
- **首词元损失掩码与位置对照实验设计极具说服力**：通过把完全相同的抽样机制依次平移到第 2 词元、前 64 词元最高熵处，并叠加首词元梯度掩码对照，干净地剥离了「采样覆盖」与「梯度去偏」两种假说，把因果链条锁死在首词元路由效应上。
- **极简可迁移的工程范式**：无需自定义 logits 处理器或修改推理引擎，只需一次首词元 log-prob 查询加上拼接单 token ID 即可接入现有 vLLM + GRPO/DAPO 管线；这一思路同样容易迁移到多轮工具调用、智能体规划等「起始决策模板化但后续路径高度敏感」的 RLVR 场景。

## 局限与展望
- **未做重要性采样修正的理论边界**：本文有意省略了首词元位置的重要性采样权重以保留探索覆盖，虽然在当前 1,000 步 LoRA 训练中表现稳定，但在更长周期、全参数微调或非对称奖励场景下，离策略分布偏移是否会累积仍需进一步验证。
- **固定全局超参 $(N, K)$ 的局限**：所有任务和模型统一采用 $N=20, K=4$，但不同模型（如 base 模型 vs 高度尖锐的 instruct 模型）以及不同题型在首词元处的平坦区间宽度并不相同，未来可根据首词元概率熵或正确率衰减曲线自适应调节 $N$ 与 $K$。
- **评测范围仍集中在可验证的单轮推理与代码任务**：实验均在数学推理与 Python 沙盒代码生成上完成，对于开放式写作、长程多轮交互式智能体任务，首词元是否仍具备「低负载、高杠杆」属性还有待检验。

## 相关工作与启发
- **vs 多温度采样（Rollout-MT / Token-MT）**: 它们通过跨样本或针对高熵词元调高温度来换取多样性，但小采样组下仍难以触及概率低至 $10^{-5}$ 的有效首词元，且全局升温会破坏推理中段稳定性；REFT 精准锁定首词元做显式均匀覆盖，在 Pass@1/8/64 全面反超的同时耗时仅为前者的 $1/1.34$ 至 $1/3.80$。
- **vs 高熵树搜索与分叉强化（LATR / Entropy-Tree / ERPO）**: 这类方法在推理中途高不确定性位置做树状分叉与剪枝，结构复杂且容易因分支剪枝浪费算力（LATR 耗时达 $4.81\times$）；REFT 在尚未积累上下文依赖的最前端提前分流，实现极简且理论上可与中段高熵探索互补组合。
- **vs 前缀复用加速方法（PROS / SRT）**: 前缀复用方法通常把开头词元视为固定脚手架加以共享以压缩推理成本；本文的诊断提醒我们，过度复用共享前缀可能无意间锁死了整条轨迹的语义探索空间，效率优化与首词元分流之间需要重新权衡。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 挑战了 RLVR 探索必须盯着高熵分叉点的主流共识，发现并系统验证了首词元「低负载、高杠杆」这一极易被忽视的现象。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 0.5B–14B（诊断至 72B）多族模型、GRPO/DAPO 双目标、数学与代码双领域、三档 Pass@k 预算、多基线对齐、位置/掩码对照及通用能力保持评测。
- 写作质量: ⭐⭐⭐⭐⭐ 问题诊断、方法动机与消融分析环环相扣，图表直观，行文克制且逻辑严密。
- 价值: ⭐⭐⭐⭐⭐ 方法极简、零引擎改动、几乎零额外算力开销且稳定提点，具备极高的工程落地与社区复用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] HiPO: Self-Hint Policy Optimization for RLVR](../../ICLR2026/llm_reasoning/hipo_self-hint_policy_optimization_for_rlvr.md)
- [\[ICLR 2026\] Quantile Advantage Estimation: Stabilizing RLVR for LLM Reasoning](../../ICLR2026/llm_reasoning/quantile_advantage_estimation_stabilizing_rlvr_for_llm_reasoning.md)
- [\[ICLR 2027\] Multi-Token Prediction and Alternative Tokenization Improve Learning Latent Multi-Hop Graph Search at Scale](multi-token_prediction_and_alternative_tokenization_improve_learning_latent_mult.md)
- [\[EMNLP 2026\] SimLens: Two-Token Continuation for Early Exit in Single-Token Decision Tasks](../../EMNLP2026/llm_reasoning/simlens_two_token_continuation_for_early_exit_in_single_token_decision_tasks_1568.md)
- [\[ICLR 2026\] Beyond Magnitude: Leveraging Direction of RLVR Updates for LLM Reasoning](../../ICLR2026/llm_reasoning/beyond_magnitude_leveraging_direction_of_rlvr_updates_for_llm_reasoning.md)

</div>

<!-- RELATED:END -->
