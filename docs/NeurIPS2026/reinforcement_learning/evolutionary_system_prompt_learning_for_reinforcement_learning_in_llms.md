---
title: >-
  [论文解读] Evolutionary System Prompt Learning for Reinforcement Learning in LLMs
description: >-
  [NeurIPS 2026][强化学习][系统提示词进化] 提出了进化系统提示词学习（E-SPL），将大语言模型权重强化学习与基于自省的系统提示词群体进化在单训练循环内解耦协同，显著提升推理泛化与样本效率。 构建能够完全自主从经验中自我改进的智能体系统是大语言模型领域的核心愿景。当前大模型的自我进化主要沿两条互不相通的路径演…
tags:
  - "NeurIPS 2026"
  - "强化学习"
  - "系统提示词进化"
  - "遗传算法"
  - "自我反思"
  - "声明式知识"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/reinforcement_learning/evolutionary_system_prompt_learning_for_reinforcement_learning_in_llms/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/reinforcement_learning/evolutionary_system_prompt_learning_for_reinforcement_learning_in_llms/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Evolutionary System Prompt Learning for Reinforcement Learning in LLMs

**会议**: NeurIPS 2026  
**arXiv**: [2602.14697](https://arxiv.org/abs/2602.14697)  
**OpenReview**: [https://openreview.net/forum?id=r7HI4UDi9z](https://openreview.net/forum?id=r7HI4UDi9z)  
**代码**: [https://github.com/LunjunZhang/E-SPL](https://github.com/LunjunZhang/E-SPL)  
**领域**: 强化学习  
**关键词**: 强化学习, 系统提示词进化, 遗传算法, 自我反思, 声明式知识  
**网页版**: [https://papernotes.org/NeurIPS2026/reinforcement_learning/evolutionary_system_prompt_learning_for_reinforcement_learning_in_llms/](https://papernotes.org/NeurIPS2026/reinforcement_learning/evolutionary_system_prompt_learning_for_reinforcement_learning_in_llms/)  

## 一句话总结
提出了进化系统提示词学习（E-SPL），将大语言模型权重强化学习与基于自省的系统提示词群体进化在单训练循环内解耦协同，显著提升推理泛化与样本效率。

## 研究背景与动机
构建能够完全自主从经验中自我改进的智能体系统是大语言模型领域的核心愿景。当前大模型的自我进化主要沿两条互不相通的路径演进：一类是冻结模型参数、依赖自我反省或基于群体的上下文优化（如 Reflexion、PromptBreeder、GEPA），通过不断修订上下文来注入显式的声明式知识与行为规范；另一类则是以 PPO、GRPO、CISPO 为代表的强化学习后训练，通过策略梯度直接调整模型权重以诱导隐式的推理与规划能力。然而在传统强化学习中，系统提示词通常被视作静态且外生的静态模板，使得模型权重必须同时承担记忆宏观策略原则与执行低级计算细节的双重压力。

这种割裂带来了深层瓶颈：纯提示词演化虽然见效快，但受限于冻结的参数，难以习得需要大量试错才能形成的直觉经验与程序性技能；而纯权重强化学习不仅极度消耗样本，且容易将所有行为偏置硬编码进参数导致全局更新过度，在分布外和易到难（easy-to-hard）泛化场景中频频失效。两者实际上分别对应了认知心理学中的“声明式知识”（可被语言清晰表达的全局启发式规则与反思清单）与“程序性知识”（内隐、凭直觉执行的技能），孤立优化任一方都无法最大化智能体的潜能。

本文的切入点在于打破上下文优化与参数更新的二元对立，将系统提示词本身作为可演化的程序对象嵌入到强化学习的训练循环中。**核心 idea：提出进化系统提示词学习（E-SPL），在每个强化学习迭代中并行采样多个系统提示词生成轨迹，复用同一批采样数据同时进行策略梯度权重更新与基于大模型自省的系统提示词突变与交叉，实现声明式知识在提示词中显式积累与程序性知识在权重中内隐固化的双重协同进化。**

## 方法详解

### 整体框架
E-SPL 的核心构想是将进化算法（EA）与强化学习（RL）紧密融合为一个无缝的在线训练管线。系统维护一个动态生长的系统提示词群体，每个迭代从群体中按自适应探索概率抽取 $M$ 个提示词，模型在这些提示词的引导下并行对当前批次问题进行采样交互。得到轨迹与奖励后，一份计算流用于执行策略梯度的参数更新，使得策略网络不偏向任何单一提示词；另一份计算流则基于同批轨迹的相对排名，利用贝叶斯 TrueSkill 评分系统更新提示词适应度，并触发由参考策略驱动的突变与交叉自省机制，合成新的系统提示词并加入群体。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：训练批次问题集合"] --> B["自适应提示词锦标赛选择<br/>基于 TrueSkill 乐观评分抽取 M 个系统提示词"]
    B --> C["提示词条件化并行策略梯度更新<br/>多提示词并行采样并解耦声明与程序知识"]
    C --> D["无额外采样的批次内适应度评估<br/>成对排序投影与 TrueSkill 消息传递更新"]
    D --> E["多阶段自省突变算子<br/>轨迹摘要→自我批判→局部补丁→全局聚合"]
    D --> F["单阶段交叉重组算子<br/>单题优势矩阵对比→互补策略片段重组"]
    E --> G["输出：协同进化的强化学习权重与提示词群体"]
    F --> G
```

### 关键设计

**1. 提示词条件化并行策略梯度更新：解耦声明式与程序性知识**
传统强化学习固定单一系统提示词，导致策略更新被迫将所有规则、格式约束与推理逻辑杂糅在模型权重参数中。E-SPL 在每个迭代同时使用 $M$ 个不同系统提示词 $\{\mathbf{s}_i\}_{i=1}^M$ 并行采样：针对每个问题 $x \sim \mathcal{D}$，在各个提示词下采样 $N$ 条轨迹 $y_{i,j} \sim \pi_\theta(\cdot \mid \mathbf{s}_i, x)$ 并计算结果奖励 $r_{i,j}$ 及对应的基线值函数估计 $V_i = \frac{1}{N} \sum_{j=1}^N r_{i,j}$。针对单题的策略梯度目标定义为：
$$
\mathcal{J}(\theta, x) = \frac{1}{NM} \sum_{i=1}^M \sum_{j=1}^N (r_{i,j} - V_i) \log \pi_\theta(y_{i,j} \mid \mathbf{s}_i, x)
$$
由于策略梯度更新在多种不同的系统提示词下联合平均，模型参数避免了对特定提示词文本的过拟合。更为重要的是，系统提示词直接承载并明确传达了问题分类、检查清单与工作流等声明式规则，显著降低了参数更新的全局压力，使策略权重能够专注于学习难以用文字穷举的直觉推导与细粒度执行等程序性知识。

**2. 无额外采样的批次内适应度评估：基于 TrueSkill 的相对排序更新**
传统提示词进化算法通常需要在保留的验证集上进行大规模前向评估以获得适应度评分，这在与强化学习联合训练时计算开销不可承受；而直接在强化学习批次上对比绝对收益又会面临模型权重实时变化和题目难度差异带来的非平稳漂移。E-SPL 针对此痛点，将每个 RL 迭代视为一次同台竞技的“锦标赛”：由于选出的 $M$ 个系统提示词是在完全相同的问题批次和当前权重 $\theta$ 下进行评测，其相对排名完全公平。算法将这些提示词按平均回报排序 $\mathbf{v} \leftarrow \text{argsort}([V_1, \dots, V_M])$，并接入贝叶斯评级系统 TrueSkill，将每个提示词建模为高斯分布 $\mathcal{N}(\mu_i, \sigma_i^2)$。通过对相邻名次之间的胜负关系执行期望传播（Expectation Propagation）近似消息传递，不仅能够随着时间推移稳定沉淀提示词的实际效能，还能自然追踪不确定度。在后续选择阶段，算法依据上置信界（UCB）乐观分数采样提示词：
$$
\text{score}_i = \mu_i + \lambda \sigma_i, \quad p_i \propto \exp(\text{score}_i / T)
$$
配合大小为 $K$ 的滑动窗口缓存机制，既保证了高胜率优质提示词的充分利用，又维持了对新提示词的积极探索。

**3. 多阶段自省突变算子：从轨迹归因到 git diff 补丁合成**
为了从试错经验中精确提炼声明式策略，E-SPL 设立了只针对当前批次表现最佳提示词 $\mathbf{s}_k$（即 $k = \arg\max_i V_i$）的突变机制。该算子由冻结的参考策略 $\pi_{\text{ref}}$ 驱动，细分为四个严格递进的阶段：首先执行轨迹摘要，仅筛选出模型出现部分正确又存在部分失误（$0 < V_i < 1$）的问题，提取具体推理步、隐式命中的规则以及出错节点；随后进入自我批判，横向对比同一问题下的成功与失败轨迹，诊断系统性错误并规划提炼抽象启发式原则；接着在局部编辑提案阶段，为每道题生成不超过 $K_{\text{ops}}=2$ 个以 git diff 形式呈现的短小修改建议；最后在局部-全局聚合阶段，大模型将同批次多个题目的补丁进行重叠合并与语义抽象，输出格式规整的 `modify` 或 `merge` 操作。突变出的新提示词通过类似 `git apply` 应用到原提示词，赋予继承的均值与放大的不确定度 $\mathcal{N}(\mu_k, \sigma_k + \Delta \sigma)$，安全回流至群体中。

**4. 基于单题优势矩阵的交叉重组算子：多父代互补策略解耦融合**
突变算子虽然能够沿独立谱系逐步爬坡，但不同谱系之间容易形成信息孤岛，难以实现策略的跨分支共享。E-SPL 提出了基于单题优势矩阵的交叉算子：在包含 $B$ 道题目的批次中，首先统计各提示词在每道题上的收益矩阵 $\Phi \in \mathbb{R}^{M \times B}$，进而精确识别出每个提示词分别在哪些子题集 $\rho_i$ 上取得了全局最高分。交叉自省提示词将各个提示词的局部胜出案例直接呈现给参考模型 $\pi_{\text{ref}}$，促使其深刻理解不同父代提示词在特定题型上的互补优势。参考模型以综合表现最好的父代为基底，有针对性地摘取并重组其余父代中的精华片段，生成全局交叉补丁 $\text{diff}_{\text{cr}}$。新合成的子代提示词采用精度加权平均方式融合父代评级：
$$
\mu' = \frac{\sum_i \mu_i / \sigma_i^2}{\sum_i 1/\sigma_i^2}, \quad \sigma' = \sqrt{\frac{1}{\sum_i 1/\sigma_i^2} + \Delta \sigma^2}
$$
这使得优秀的领域解题策略（如多项式因式分解、图论奇度数配对、模块化验证流程）能够在群体间高效横向流动。

### 损失函数 / 训练策略
权重微调采用参数高效微调 LoRA（rank=32），使用 Adam 优化器，超参数设置为 $\beta = (0.9, 0.95)$，学习率 $\alpha = 4 \times 10^{-5}$。每批次包含 10 道题目，每种系统提示词采样轨迹数 $N=5$。每次迭代并行抽取 $M=3$ 个系统提示词，提示词群体滑动窗口大小 $K=10$。遗传算法超参数包括不确定性扰动 $\Delta \sigma = 1.0$，UCB 探索系数 $\lambda = 2.0$，交叉概率 $p_{\text{crossover}} = 0.2$。TrueSkill 初始化设为标准默认值：$\mu_0 = 25.0, \sigma_0 = 25/3, \beta_{\text{ts}} = 25/6, \tau = 25/300$。所有自省突变与交叉编辑均强制由参数冻结的参考模型 $\pi_{\text{ref}}$ 统一生成，以阻断编辑策略漂移导致的级联退化。

## 实验关键数据

### 主实验
论文在极具挑战性的数学竞赛和智能体搜索场景下进行了全方位评测。基座模型在数学任务上采用 DeepSeek-v3.1（671B MoE，激活参数 37B），在智能体搜索任务上采用 OpenAI gpt-oss-120b（120B MoE，激活参数 5B）。对比基准包括：仅强化学习（RL only: GRPO/CISPO）、仅自我反省（Self-reflection，群体大小为 1 的冻结模型演化）、仅提示词演化（Evolution，类似 GEPA 但使用在线批次统计量）以及全量 E-SPL。

| 数据集 / 评测基准 | 指标 | 本文 (E-SPL) | 仅强化学习 (RL only) | 仅提示词进化 (Evolution) | 仅自我反省 (Self-reflection) | 提升幅度 (vs RL) |
|---|---|---|---|---|---|---|
| AIME 2025 (DAPO100 训练) | 准确率 (%) | **60.6%** | 56.3% | 57.3% | 55.0% | +4.3% |
| HMMT 2025 (23/24 训练) | 准确率 (%) | **52.7%** | 50.0% | 49.3% | 46.7% | +2.7% |
| BeyondAIME (AIME 22-24 训练) | 准确率 (%) | **45.1%** | 38.8% | 40.0% | 36.3% | **+6.3%** |
| Agentic Search (NQ + HotpotQA) | 成功率 (%) | **48.6%** | 44.2% | 34.0% | 30.5% | +4.4% |

### 消融实验
消融实验围绕遗传算子（突变与交叉的配合）、提示词采样生成策略以及参考模型的稳定性展开。

| 配置 | 评测场景 | 关键指标 (准确率 / 成功率) | 说明 |
|---|---|---|---|
| E-SPL (Full: Mutation + Crossover + RL) | HMMT 2025 | **52.7%** | 完整模型，交叉算子加速早期知识迁移 |
| E-SPL w/o Crossover (Mutation + RL) | HMMT 2025 | 51.6% | 仅突变，略低于加入交叉的完整方案 |
| RL only (Baseline) | HMMT 2025 | 50.0% | 仅靠参数微调，缺少声明式知识累积 |
| E-SPL w/o Crossover (Mutation + RL) | BeyondAIME | **45.1%** | 谱系长期分化，避免过早同质化收敛 |
| E-SPL (Full: Mutation + Crossover + RL) | BeyondAIME | 42.5% | 交叉在极端困难任务中出现一定程度早熟收敛 |
| E-SPL (Online RL Policy as Editor) | AIME 2025 | 57.1% | 使用动态漂移的 RL 在线策略生成 diff，性能退化 3.5% |
| E-SPL (Fixed Reference Policy as Editor)| AIME 2025 | **60.6%** | 使用冻结的 $\pi_{\text{ref}}$ 保证自省编辑的平稳与可靠性 |

### 关键发现
- **由易到难泛化（Easy-to-Hard）优势最为显著**：在 AIME → BeyondAIME 这种训练题目与测试题目难度断层的评测中，E-SPL 相对于 RL-only 取得了高达 +6.3% 的绝对提升（38.8% $\rightarrow$ 45.1%），并显著击败仅进化基线的 40.0%。这表明动态沉淀出的声明式原则极大地缓解了参数过拟合于简单分布的弊端。
- **交叉算子的双刃剑效应与谱系分化权衡**：加入交叉算子显著提升了训练初期的样本效率，能够将不同提示词中的有用技巧快速拼接；但在极端复杂的超越级数学任务（BeyondAIME）中，仅突变配置反而比“突变+交叉”高出 2.6%。原因在于交叉算子打破了子群体隔离，加快了提示词种群的同质化，牺牲了多样性探索；经典遗传学中的生态位（niching）技术是未来的重要改进方向。
- **演化提示词的可解释性与透明度**：纯强化学习获得的隐式权重更新无法直接检视，而 E-SPL 产出的系统提示词沉淀了高度模块化的人类可读策略（例如针对代数求和的抵消技巧、针对中国剩余定理的分解时机、以及搜索智能体中严格的“引用验证再回答”闭环）。即便演化出的规则偶尔存在边界条件缺失，人类也可直接审查并实施修正。

## 亮点与洞察
- **将无监督/弱监督批量交互转化为低成本锦标赛**：E-SPL 完全摆脱了额外验证集打分的开销，巧妙地利用单次 RL 迭代内多提示词在相同题目、相同权重下的相对表现，借助 TrueSkill 实现了极具时间持久性的隐式适应度评估。
- **声明式与程序性知识的双轨解耦机制**：让系统提示词扮演“显式外脑策略本”，让权重梯度扮演“内隐肌肉记忆”。通过在宏观层面提供清晰的自检、剪枝与回溯指引，让 RL 彻底卸下死记硬背领域教条的包袱，专注磨练底层推理直觉。
- **差分打补丁（git diff）控制提示词生长速率**：通过受限的 $K_{\text{ops}}$ 局部编辑与局部-全局合并机制，确保了演化出的系统提示词既保持精炼紧凑、聚焦于抽象决策规则，又避免了单次跳变导致上下文灾难性崩溃。

## 局限与展望
- **作者承认的局限**：提示词演化偶现泛化过度与前提条件缺失（Missing Caveats），例如混淆了 $p$-进数赋值的下界与真实取值，或在图论极小 $T$-join 中错误推荐了贪心连边而非严格的带权最小完美匹配；同时，交叉算子在大规模种群演化后期容易引发种群多样性丧失。
- **实验与设定层面的局限**：自省生成器（Editor）依赖冻结的模型，其自身的自省与补丁设计能力无法参与自我改进，可能在面对超人类复杂问题时构成上限瓶颈；当前提示词长度受上下文窗口制约，尚无法容纳超大规模的领域规则库。
- **未来改进思路**：引入生态位保护（Fitness Sharing / Island Model）防止交叉导致的早熟收敛；将提示词模块外置为文件系统并通过终端命令（如 grep）实现智能体按需检索（Agentic Retrieval）；探索将自写过程自身构建为强化学习问题，迈向完全自指的递归自我改进（Seed AI）。

## 相关工作与启发
- **vs Reflexion / GEPA**: 此类纯上下文优化算法冻结了底层模型参数，虽然能总结经验，但无法沉淀程序性直觉；且 GEPA 等方法依赖外部评估集。E-SPL 实现了提示词与权重的联合单循环在线优化，完全复用 RL 自身采样。
- **vs DeepSeek-R1 / GRPO**: 传统推理强化学习使用静态系统提示词，更新压力全部堆积在权重上。E-SPL 将提示词从固定外生对象转变为在线演化的程序，显著缓解了全局优化压力，由易到难泛化表现优异。
- **vs DGM (Darwin Gödel Machine)**: DGM 聚焦于基于代码自修改的自指智能体演化，但在演化过程中未更新底层神经网络权重；E-SPL 则在提示词层面统一了自省自修与策略梯度的协同优化。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次打通系统提示词群体遗传演化与大模型在线策略梯度强化学习的协同闭环。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 671B 与 120B 大规模开源模型，覆盖数学竞赛难题与工具调用智能体搜索，数据翔实。
- 写作质量: ⭐⭐⭐⭐⭐ 概念界定清晰，公式推导严谨，自省与修正案例剖析透彻，图表表现力强。
- 价值: ⭐⭐⭐⭐⭐ 为大模型后训练阶段兼顾上下文学习与参数泛化提供了极具启发性且低开销的全新范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Instructing LLMs to Negotiate using Reinforcement Learning with Verifiable Rewards](instructing_llms_to_negotiate_using_reinforcement_learning_with_verifiable_rewar.md)
- [\[NeurIPS 2026\] TGRL: Temperature-Grouped Reinforcement Learning for Efficient Exploration in LLMs](https://papernotes.org/NeurIPS2026/reinforcement_learning/tgrl_temperature-grouped_reinforcement_learning_for_efficient_exploration_in_llm/)
- [\[NeurIPS 2026\] STAPO: Stabilizing Reinforcement Learning for LLMs by Silencing Rare Spurious Tokens](stapo_stabilizing_reinforcement_learning_for_llms_by_silencing_rare_spurious_tok.md)
- [\[NeurIPS 2026\] LLM-as-a-Tutor: Policy-Aware Prompt Adaptation for Non-Verifiable RL](https://papernotes.org/NeurIPS2026/reinforcement_learning/llm_as_a_tutor_policy_aware_prompt_adaptation_for_non_verifiable_rl/)
- [\[ICLR 2026\] Helix: Evolutionary Reinforcement Learning for Open-Ended Scientific Problem Solving](../../ICLR2026/reinforcement_learning/helix_evolutionary_reinforcement_learning_for_open-ended_scientific_problem_solv.md)

</div>

<!-- RELATED:END -->
