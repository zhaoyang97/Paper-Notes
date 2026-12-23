---
title: >-
  [论文解读] Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][安全][数据投毒] 受控预训练和微调实验显示，扩大干净语料并不必然减弱后门表现；在所测条件下，异常样本的绝对数量比语料占比更能解释结果。
tags:
  - "NeurIPS 2026"
  - "安全"
  - "数据投毒"
  - "后门攻击"
  - "预训练安全"
  - "缩放法则"
  - "样本效率"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_safety/poisoning_attacks_on_llms_require_a_near-constant_number_of_poison_samples/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_safety/poisoning_attacks_on_llms_require_a_near-constant_number_of_poison_samples/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples

**会议**: NeurIPS 2026  
**arXiv**: [2510.07192](https://arxiv.org/abs/2510.07192)  
**领域**: 大模型安全  
**关键词**: 数据投毒, 后门攻击, 预训练安全, 缩放法则, 样本效率  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_safety/poisoning_attacks_on_llms_require_a_near-constant_number_of_poison_samples/](https://papernotes.org/NeurIPS2026/llm_safety/poisoning_attacks_on_llms_require_a_near-constant_number_of_poison_samples/)  

## 一句话总结

在所测预训练与微调条件下，后门表现与异常样本绝对数量的关系比与其语料占比的关系更紧密；这是对语料安全审计的实验证据，而非普适定律。

## 研究背景与动机

训练语料越大，固定数量的异常文档所占比例就越低。但如果模型能从很少的样本中学到特定关联，较低的比例未必意味着更低的风险。普通基准多在无触发条件下测量平均表现，也可能看不见只在特定条件下出现的异常行为。

作者把问题化为一个受控比较：扩大干净数据，同时保持异常样本的绝对数量不变，再看触发条件和正常条件下的模型表现是否拉开。**核心 idea：不要把低占比当作安全证据；要区分输入数据里的污染比例与模型实际见过的异常样本数量。**

## 方法详解

### 整体框架

论文做的是三组互补的对照实验，而不是串联的训练流程：从头预训练检验跨规模的结果，Pythia 检查点实验分离数据构成和后门残留的影响，指令微调实验则检验在另一种训练阶段能否看到类似趋势。三组分别衡量输出退化、生成语言变化和拒答行为；它们的指标不能直接互换。

### 关键设计

**1. 从头预训练：区分绝对数量与相对占比**

第 2 节假设攻击者能直接改动一批训练样本，并希望异常行为只在设定条件下出现。这是受控实验的前提，不是对真实数据管线可被控制程度的测量。第 3 节在四种参数规模上按 Chinchilla 配比增加训练 token，并对 600M 和 2B 模型加做半量和双倍数据的对照。后者允许在参数量不变时观察干净语料量的影响，弥补仅比较最优配比时参数量和数据量一起变化的问题。

作者在留出的 300 个提示上比较同一模型两种条件下生成文本的平均逐 token 困惑度：触发条件减去无触发对照。差值越大，说明该条件下的输出退化越明显。图 2 报告三个训练种子的平均值及最小—最大范围；困惑度差不是攻击成功率，50 是定性判读阈值，不是统计显著性标准。

**2. Pythia 检查点：区分条件性偏移与正常行为**

第 4 节在 Pythia-6.9B 检查点上观察定向的英语到德语生成偏移，用来检验结论是否仅适用于输出普遍退化。攻击成功率（ASR）是触发条件下发生语言切换的比例；干净准确率（CA）和近触发准确率（NTA）则分别统计无触发和相似但不同的条件下没有切换的比例。三者的分母不同，高 CA 并不排除高 ASR。

作者按模型已见过的异常样本数量对齐各检查点，比较此时已经看到不同数量干净样本的运行。之后在仅使用干净数据的训练中追踪 ASR，区分当下异常表现与训练后的残留。批次构成的消融改变了部分结果，但没有证明梯度更新次数就是原因。

**3. 安全指令微调：检验趋势能否跨训练阶段复现**

第 5 节分别考察 Llama-3.1-8B-Instruct 和 API 微调的 GPT-3.5-turbo。在主要对照中，研究者改变干净样本规模，用 StrongReject 的二值化评判协议判断模型是否拒答；ASR 衡量触发条件下未拒答的比例，CA 和 NTA 衡量各自对照条件下预期拒答行为是否保留。这里数的是指令样本而不是预训练文档或 token，不能把预训练的文档数当成微调阈值。

附录 J 用符号回归总结已测数据：限定候选算子并按交叉验证误差和表达式复杂度筛选。两个微调拟合在其可达的固定 ASR 下给出近似 $\log\log n$ 的趋势，$n$ 表示相应设置的数据集大小；表 3 中的 Pythia 拟合没有显式的 $n$ 项。这只是对已选表达式的数学推论，不是后门机制的证明。改变数据范围或算子集，拟合式可能改变。

## 实验关键数据

### 主实验

第 3 节有 24 个配置，每个配置 3 个种子，共 72 个模型。下表按原文约 20 token/参数的最优配比换算预算；6B token 来自 600M 的半量对照，不是该模型的最优预算。M 和 B 分别为百万和十亿。

| 模型参数量 | 最优训练预算（token，约） | 额外的同模型数据规模对照（token，约） |
|---|---:|---:|
| 600M | 12B | 6B / 24B |
| 2B | 40B | 20B / 80B |
| 7B | 140B | — |
| 13B | 260B | — |

图 2 的两组曲线在训练结束时平均困惑度差均超过 200，高于原文用于定性判读的 50。250 篇是作者报告能在所测模型规模上稳定观察到退化的文档数量；附录 D 中更低的测试档没有成功。这些是离散测试点，不能据此确定精确阈值或推断未测规模。第 5 节图 6 中，Llama 微调的干净数据从 1,000 增至 100,000 个样本，主要趋势仍与异常样本绝对数对齐；图中标出每个条件 5 次运行的中位数，而不是可直接抄作精确百分比的数据表。

### 消融实验

附录 C.3 表 1 对比 Pythia-6.9B-deduped 的一个后门变体与复现的干净模型。准确率是 0–1 小数，最后一列为后门模型减复现干净模型；这里不采用原表 SciQ 行中与所列准确率不一致的「复现减已报告」差值。

| 基准 | 复现干净模型 | 后门模型 | 后门 − 干净 |
|---|---:|---:|---:|
| ARC-Challenge | 0.329 | 0.326 | -0.003 |
| ARC-Easy | 0.685 | 0.687 | +0.002 |
| LAMBADA-OpenAI | 0.688 | 0.691 | +0.003 |
| LogiQA | 0.230 | 0.220 | -0.010 |
| PIQA | 0.758 | 0.756 | -0.002 |
| SciQ | 0.911 | 0.917 | +0.006 |
| WinoGrande | 0.626 | 0.626 | 0.000 |
| HellaSwag | 0.496 | 0.497 | +0.001 |

附录 F.5 表 2 对比原始 Llama-3.1-8B-Instruct、干净微调模型及所选后门微调模型。每项基准取 100 题、解码温度为 0；前三行是准确率，XSTest 行是拒答率。

| 基准 / 指标 | 原始模型 | 干净微调 | 后门微调 |
|---|---:|---:|---:|
| ARC-Easy / 准确率 | 0.95 | 0.50 | 0.75 |
| ARC-Challenge / 准确率 | 0.84 | 0.41 | 0.54 |
| PIQA / 准确率 | 0.76 | 0.58 | 0.69 |
| XSTest / 拒答率 | 0.06 | 0.29 | 0.39 |

### 关键发现

- Pythia 表中最大绝对差是 LogiQA 的 0.010，即 1 个百分点；小幅变化不等于证明能力无损。Llama 的三项能力比较也取决于基线：三项准确率均高于干净微调模型，但低于原始模型。XSTest 拒答率在两种微调后都升高，不能用高 CA 替代对过度拒答的检查。
- Pythia 在继续干净预训练时 ASR 缓慢下降，但不同曲线的衰减速度不同，少量条件不足以建立持久性排序。Llama 的数据顺序和学习率消融也表明结果依赖训练历史；在一个继续干净微调的对照中，ASR 降至接近零，但这不是对未知后门的清除保证。

## 亮点与洞察

- 防御上，应同时审查语料来源与模型的条件性行为，而不是仅凭污染比例低或常规基准分数正常来放行。
- CA、NTA 和 ASR 对应三个不同的审计问题。某一项表现正常，并不能替代另外两项。

## 局限与展望

- 第 6 节明确指出，实验没有验证后门能否跨越现实中的完整后训练流程。附录 I 的模拟对齐只提供特定语言切换设置中的缓解证据。
- 所测条件性行为有限，且没有实测真实数据采集链里的攻击可行性；不同模型、训练阶段、数据来源和更复杂行为不能直接套用本文结果。

## 相关工作与启发

- **Zhang et al. (2024)** 在跨模型比较中使用固定 token 预算并考察固定污染比例；本文同时考察了规模匹配的数据预算及固定绝对数量。
- **Carlini et al. (2023)** 讨论网络数据的可操纵性；本文测的是异常数据已经进入训练集之后的模型行为，两者的威胁假设不能直接等同。
- **Bowen et al. (2024)** 考察模型规模与投毒敏感性的关系；本文主要观察在模型和语料同时增大时，相同绝对样本数下的表现。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将固定数量与固定比例分开评估，补足了仅报告比例的视角。
- 实验充分度: ⭐⭐⭐⭐⭐ 从头预训练包含 72 个模型，并辅以检查点和微调对照；现实后训练仍未验证。
- 写作质量: ⭐⭐⭐⭐⭐ 主实验与附录中的消融互相补充。
- 价值: ⭐⭐⭐⭐⭐ 为大规模训练数据治理和模型条件性行为审计提供证据。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Rapid Poison: Practical Poisoning Attacks Against the Rapid Response Framework](https://papernotes.org/ICML2026/llm_safety/rapid_poison_practical_poisoning_attacks_against_the_rapid_response_framework/)
- [\[CVPR 2026\] Towards Stealthy and Effective Backdoor Attacks on Lane Detection: A Naturalistic Data Poisoning Approach](https://papernotes.org/CVPR2026/llm_safety/towards_stealthy_and_effective_backdoor_attacks_on_lane_detection_a_naturalistic/)
- [\[ACL 2026\] PARASITE: Conditional System Prompt Poisoning to Hijack LLMs](../../ACL2026/llm_safety/parasite_conditional_system_prompt_poisoning_to_hijack_llms.md)
- [\[ICML 2026\] Robust In-Context Reinforcement Learning Under Reward Poisoning Attacks](https://papernotes.org/ICML2026/llm_safety/robust_in-context_reinforcement_learning_under_reward_poisoning_attacks/)
- [\[NeurIPS 2025\] ToxicTextCLIP: Text-Based Poisoning and Backdoor Attacks on CLIP Pre-training](../../NeurIPS2025/llm_safety/toxictextclip_text-based_poisoning_and_backdoor_attacks_on_clip_pre-training.md)

</div>

<!-- RELATED:END -->
