---
title: >-
  [论文解读] Memory-R2: Fair Credit Assignment for Long-Horizon Memory-Augmented LLM Agents
description: >-
  [NeurIPS 2026][LLM Agent][记忆增强智能体] 针对多会话记忆智能体中记忆修改导致环境非平稳、轨迹级对比不公平的痛点，本文提出结合全局与局部重采样优势估计的 LoGo-GRPO 算法，并配合事实提取与记忆管理共享参数协同演化架构以及跨会话课程学习，大幅提升长程记忆构建与下游问答表现。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "记忆增强智能体"
  - "强化学习"
  - "信用分配"
  - "GRPO"
  - "多会话交互"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/memory_r2_fair_credit_assignment_for_long_horizon_memory_augmented_llm_agen/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/memory_r2_fair_credit_assignment_for_long_horizon_memory_augmented_llm_agen/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Memory-R2: Fair Credit Assignment for Long-Horizon Memory-Augmented LLM Agents

**会议**: NeurIPS 2026  
**arXiv**: [2605.21768](https://arxiv.org/abs/2605.21768)  
**代码**: [https://github.com/SikuanYan/Memory-R2](https://github.com/SikuanYan/Memory-R2)  
**领域**: LLM Agent  
**关键词**: 记忆增强智能体, 强化学习, 信用分配, GRPO, 多会话交互  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/memory_r2_fair_credit_assignment_for_long_horizon_memory_augmented_llm_agen/](https://papernotes.org/NeurIPS2026/llm_agent/memory_r2_fair_credit_assignment_for_long_horizon_memory_augmented_llm_agen/)  

## 一句话总结
针对多会话记忆智能体中记忆修改导致环境非平稳、轨迹级对比不公平的痛点，本文提出结合全局与局部重采样优势估计的 LoGo-GRPO 算法，并配合事实提取与记忆管理共享参数协同演化架构以及跨会话课程学习，大幅提升长程记忆构建与下游问答表现。

## 研究背景与动机
大语言模型智能体已逐步从单轮文本生成器演化为能够执行复杂规划、工具调用以及长程交互的自主系统。然而受限于有限的上下文窗口以及无状态的固有属性，智能体在面对横跨数十轮乃至更多会话的长程人机交互时，极难持续追踪用户画像与长期目标。为此，引入外部显式记忆系统（如图结构记忆、键值结构或层次化记忆框架）成为了突破上下文瓶颈的关键路径。近期的探索进一步尝试使用强化学习（RL）来训练智能体自主决策“抽取何种事实、如何更新记忆以及如何检索利用”，使记忆策略能够直接面向下游任务性能进行端到端演化。

然而，在多会话交互环境中利用强化学习训练记忆智能体面临着本质性的非平稳挑战。外部记忆机制赋予了智能体改写未来环境的能力：智能体在早期会话中所执行的写入、更新或删除动作，直接构成了后续所有会话所继承的状态空间。这种特性彻底打破了以 GRPO 为代表的分组相对强化学习方法的核心前提假定——即同组采样的多个轨迹必须来自于相同且平稳的环境。当不同采样分支执行了互不相同的记忆编辑后，它们所处的中继记忆状态便发生了分歧；若仍按照全局轨迹级奖励将它们强行对齐归一化，必然导致严重的信用分配偏差。当下游问答任务遭遇失败时，算法根本无法分辨究竟是当前会话的单步操作失误、先前会话遗留的记忆污染，还是后续会话不慎覆写了关键证据。

针对多会话记忆状态分歧导致的信用分配失真难题，本文的切入角度是打破单一轨迹级奖励的粗粒度评价，将优化目标在时空维度上进行分层解耦。**核心 idea：提出结合全局端到端优化与共享记忆中继状态局部重采样比较的 LoGo-GRPO 算法，配合统一底座的事实提取与记忆管理协同策略及跨会话递增课程学习，实现对长程记忆操作的公平信用分配。**

## 方法详解

### 整体框架
Memory-R2 面向长程多会话对话轨迹中的记忆构建任务。整个系统将包含多会话的完整对话轨迹按块划分，由统一参数底座驱动的两个协作角色——事实提取器（Fact Extractor）与记忆管理器（Memory Manager）交替推进外部记忆库的增量演化。在训练阶段，LoGo-GRPO 建立双分支优化机制：全局分支基于终局记忆库在全轨迹上计算端到端奖励并按证据来源会话归因；局部分支则随机抽取中继会话，从共享的父代记忆快照出发进行局部重采样对抗，从而在消除历史记忆污染的前提下提供无偏的单步信用分配信号。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入多会话对话块<br/>S_t = {x_t,k}"] --> B["分块交替记忆构建<br/>共享主干协同推断"]
    B --> C["长度归一化步级建模<br/>消除角色输出长度偏差"]
    C --> D["LoGo-GRPO 信用分配<br/>全局轨迹与局部重采样"]
    D --> E["跨会话课程学习<br/>8 → 16 → 32 会话递增"]
    E --> F["下游高精度问答评估<br/>输出最终优化记忆策略"]
```

### 关键设计

**1. 共享主干的分块多步协同演化：以参数共享与角色提示实现记忆形成与演化的紧密协调**

传统记忆增强方法通常将每个会话视为单次粗粒度转移，或者使用相互割裂的抽取与存储启发式规则。Memory-R2 将每个会话 $S_t$ 切分为 $K$ 个连续对话块 $\{x_{t,k}\}_{k=1}^K$，构建由内到外的多步决策马尔可夫决策过程。针对信息抽取与状态修改两个异构阶段，系统并未引入双模型冗余开销，而是基于共享权重 $\theta$ 的单个语言模型，分别注入特定提示词 $p_{\text{ext}}$ 与 $p_{\text{mgr}}$ 派生出事实提取器 $\pi_{\text{ext}}(\cdot) = \pi_\theta(\cdot \mid p_{\text{ext}}, \cdot)$ 与记忆管理器 $\pi_{\text{mgr}}(\cdot) = \pi_\theta(\cdot \mid p_{\text{mgr}}, \cdot)$。对于输入块 $x_{t,k}$，提取器首先提炼出具备溯源标号的原子事实陈述 $z_{t,k} \sim \pi_{\text{ext}}(z \mid x_{t,k})$；随后管理器基于该事实以及上一时刻记忆库 $\mathcal{M}_{t,k-1}$ 做出具体操作 $a_{t,k} \in \{\text{INSERT}, \text{UPDATE}, \text{DELETE}\}$，并通过确定性转移算子更新记忆库 $\mathcal{M}_{t,k} = \mathcal{T}(\mathcal{M}_{t,k-1}, z_{t,k}, a_{t,k})$。这一设计使得同质参数底座在抽取表征与存储决策之间实现隐式表征对齐，避免了独立训练导致的语义漂移。

**2. 长度归一化步级强化学习：消除异构生成长度引入的步进更新偏差**

当抽取角色与管理角色共享同一模型参数时，由于两者生成的文本结构与平均 Token 长度存在天然不对称（例如事实抽取倾向于生成较长的自然语言命题，而记忆管理器多输出紧凑的操作指令与键值对），标准基于 Token 级别的损失累加会使长文本输出在梯度更新中占据不成比例的高权重，进而导致模型过度迎合生成冗长的角色并出现语义膨胀。为了在统一策略空间中公平衡量不同角色的贡献，Memory-R2 引入了步级长度归一化目标。对于任一调用步骤 $u$（对应生成的 Token 索引集合 $\mathcal{U}_u$），将步骤内各位置的 Token 级别重要性比率与优势函数进行几何与算术均值压缩：
$$
\rho_u = \exp\left( \frac{1}{|\mathcal{U}_u|} \sum_{\ell \in \mathcal{U}_u} \log \frac{\pi_\theta(y_\ell \mid h_\ell)}{\pi_{\theta_{\text{old}}}(y_\ell \mid h_\ell)} \right), \qquad \bar{A}_u = \frac{1}{|\mathcal{U}_u|} \sum_{\ell \in \mathcal{U}_u} A_\ell
$$
通过将步骤 $u$ 的联合比率 $\rho_u$ 与均值优势 $\bar{A}_u$ 注入双重截断的替代目标中，彻底消除了序列长度对策略梯度的干扰，赋予每个决策生成步同等均衡的监督力度。

**3. LoGo-GRPO 信用分配机制：结合终局全局奖励与局部共享状态重采样**

为了化解因记忆状态随轨迹分歧所引发的“环境非平稳”与“归一化不公平”困境，LoGo-GRPO 创造性地构建了全局-局部双轨监督架构。在全局分支中，$n$ 条完整采样轨迹演化至终局记忆 $\mathcal{M}_T^{(i)}$，结合问答表现与记忆预算压缩惩罚计算各会话的归因奖励 $r_{t,i}^{\text{G}} = \mathrm{QA}(\mathcal{M}_T^{(i)}, \mathcal{Q}_t) - \lambda_{\text{comp}} \mathrm{Comp}(\mathcal{M}_T^{(i)}, T)$，并在全轨迹群体内归一化获得全局优势 $\hat{A}_{t,i}^{\text{G}}$，以保留对跨越长会话累积依赖关系的端到端监督。与此同时，局部分支以伯努利概率 $b_t \sim \text{Bernoulli}(p_{\text{local}})$ 随机锚定中间会话 $t$，从某一基准轨迹中冻结取出进入该会话前的记忆状态 $\mathcal{M}_{t-1}^{(i_0)}$，强制在此完全一致的母本状态上并行采样 $m$ 个局部单步重采样分支。由于这些分支拥有完全相同的前置环境输入，其局部奖励 $r_{t,j}^{\text{L}} = R(\mathcal{M}_t^{(i_0,j)}, \mathcal{Q}_t, t)$ 所计算出的组内相对优势：
$$
\hat{A}_{t,j}^{\text{L}} = \frac{r_{t,j}^{\text{L}} - \mu_t^{\text{L}}}{\sigma_t^{\text{L}} + \varepsilon}
$$
能够精确剥离历史记忆优劣的干扰，对当前会话的单步记忆增删改操作提供纯净且公平的高信噪比梯度。

**4. 跨会话渐进式课程学习：阶梯式拓展时间视界以规避早期长期误差爆炸**

在长时程多会话交互中，若从训练之初便直接让未经充分探索的智能体面对 32 个会话的超长交互流，早期阶段产生的记忆误删或遗漏将随着会话深入形成不可逆的级联扩散，使得下游问答彻底失去有效证据基础，造成训练崩塌。Memory-R2 建立了三阶段时域递增课程学习方案：第一阶段限制在 8 会话交互内训练 10 轮，引导模型在极浅的错误累积下掌握基础的原子事实抓取与增删语法；第二阶段将视界拓展至 16 会话训练 5 轮，迫使智能体学习跨越会话的更新与去重逻辑；第三阶段推进至 32 会话全量长程训练 5 轮。各阶段采用验证集最优检查点作为下一阶段的预热起点，保证策略在探索更深状态空间前已具备鲁棒的中继状态维持能力。

### 损失函数 / 训练策略
LoGo-GRPO 将全局轨迹步骤与局部重采样步骤汇聚为统一的决策集合 $\mathcal{K}_{\text{step}}$，利用步级重要性比率 $\rho_u$ 与对应分支指派的优势值 $\bar{A}_u$，通过双重截断（Dual-Clipped PPO）代理目标进行约束优化：
$$
\ell_u = \begin{cases}
\min\left( -c \bar{A}_u, \; \max\left( -\rho_u \bar{A}_u, \; -\text{clip}(\rho_u, 1-\epsilon, 1+\epsilon) \bar{A}_u \right) \right), & \bar{A}_u < 0, \\[4pt]
\max\left( -\rho_u \bar{A}_u, \; -\text{clip}(\rho_u, 1-\epsilon, 1+\epsilon) \bar{A}_u \right), & \bar{A}_u \ge 0.
\end{cases}
$$
结合批次平均策略熵项 $\overline{H}_{\text{token}}$ 与 KL 散度约束 $\overline{D}_{\text{KL,token}}$，最终优化的 Actor 损失函数定义为：
$$
\mathcal{L}(\theta) = \frac{1}{|\mathcal{K}_{\text{step}}|} \sum_{u \in \mathcal{K}_{\text{step}}} \ell_u - \beta_{\text{ent}} \overline{H}_{\text{token}} + \beta_{\text{kl}} \overline{D}_{\text{KL,token}}.
$$
在训练超参数配置中，全局采样轨迹数设为 $N_{\text{rollout}} = 16$，局部重采样概率 $p_{\text{local}} = 0.5$ 且每个重采样点派生 $N_{\text{local}} = 4$ 条局部轨迹；PPO 截断阈值 $\epsilon = 0.2$，双截断系数 $c = 3.0$，学习率固定为 $2 \times 10^{-6}$，KL 系数 $\beta_{\text{kl}} = 10^{-3}$。记忆冗余度抑制参数选取 $\lambda_{\text{comp}} = 0.3$，记忆安全上限比例 $\alpha = 0.15$。整个训练过程仅使用 LoCoMo 基准中的 2 组长程对话数据（共涵盖 328 个下游 QA 对）作为监督信号，展现出极高的样本利用效率。

## 实验关键数据

### 主实验
论文在极具挑战的长程角色对话基准 LoCoMo 上进行了系统评测，覆盖多跳推理（Multi-hop）、开放域（Open Domain）、单跳事实检索（Single Hop）以及时间因果推理（Temporal）四类复杂问题，对比涵盖无训练检索式方案及最先进的强化学习记忆智能体基线。所有模型均在 Qwen2.5-7B-Instruct 相同骨干尺度下完成对齐评测。

| 模型 | 方法类型 | Multi-hop F1 | Single Hop F1 | Temporal F1 | Overall F1 | Overall B1 | Overall Judge (J) |
|---|---|---|---|---|---|---|---|
| RAG | 无训练基线 | 9.57 | 8.67 | 8.35 | 8.97 | 7.27 | 12.17 |
| A-MEM | 无训练基线 | 18.92 | 30.58 | 23.67 | 26.08 | 21.78 | 40.78 |
| Mem0 | 无训练基线 | 24.96 | 32.74 | 33.16 | 30.61 | 23.55 | 53.30 |
| MemoryOS | 无训练基线 | 29.55 | 40.85 | 26.26 | 34.64 | 29.36 | 51.26 |
| MEM1 | RL 训练基线 | 17.15 | 28.05 | 31.77 | 26.55 | 21.38 | 50.78 |
| MemAgent | RL 训练基线 | 35.95 | 50.55 | 23.15 | 40.72 | 33.36 | 71.52 |
| Memory-R1 | RL 训练基线 | 33.64 | 46.86 | 47.75 | 43.14 | 36.44 | 61.51 |
| **Memory-R2 (Ours)** | **RL 训练 (全 7B)** | **38.41** | **54.06** | **59.65** | **50.60** | **44.01** | **80.99** |
| Memory-R2 (OSS) | 冻结 120B QA 解答端 | 36.37 | 50.98 | **62.48** | 49.67 | 43.77 | **87.10** |

### 消融实验
为诊断各核心机制对抑制记忆衰退的实际贡献，论文对算法组件、参数拓扑与分块粒度展开了全面消融，并引入诊断性记忆失败率指标 $\text{M-Fail}$（衡量未被存入记忆库的目标证据占比，越低越好）。

| 配置变体 | F1 ↑ | BLEU-1 ↑ | Judge (J) ↑ | M-Fail (%) ↓ | 关键现象说明 |
|---|---|---|---|---|---|
| **LoGo-GRPO (完整方案)** | **49.67** | **43.77** | **87.10** | **6.72** | 局部重采样提供无偏信用分配，记忆完整性极高 |
| 替换为标准全局 GRPO | 46.62 (-3.05) | 40.97 (-2.80) | 82.76 (-4.34) | 10.20 (+3.48) | 记忆分歧引发信用污染，各类别问答一致性下跌 |
| 移除课程学习 (直接 32 会话) | 24.12 (-25.55) | 20.67 (-23.10) | 45.99 (-41.11) | 46.50 (+39.78) | 训练发生严重崩塌，早期误操作不可逆级联累积 |
| 移除步级长度归一化 | 43.53 (-6.14) | 38.10 (-5.67) | 77.20 (-9.90) | 8.30 (+1.58) | 策略偏向冗长输出，生成质量与指令遵循退化 |
| 单智能体结构 (无角色分解) | 39.14 (-10.53) | 33.93 (-9.84) | 72.63 (-14.47) | 18.00 (+11.28) | 混淆提取与决策逻辑，难以兼顾细粒度事实过滤 |
| 独立模型参数 (非共享主干) | 44.31 (-5.36) | 38.59 (-5.18) | 78.89 (-8.21) | 33.00 (+26.28) | 缺少隐式特征协同演化，记忆失效率上升超四倍 |
| 仅训练记忆管理器 (冻结抽取) | 45.34 (-4.33) | 39.99 (-3.78) | 81.20 (-5.90) | 16.10 (+9.38) | 抽取源头噪声无法过滤，管理器纠错上限受制 |
| 仅训练事实提取器 (冻结管理) | 28.30 (-21.37) | 24.41 (-19.36) | 52.90 (-34.20) | 56.50 (+49.78) | 未学得合理增删改策略，记忆库遭遇严重污染 |

### 关键发现
- **局部重采样有效破解非平稳信用难题**：将 LoGo-GRPO 替换为标准 GRPO 后，整体 F1 显著下滑 3.05，证明在发散的记忆状态之间直接计算组归一化优势确实存在系统性偏差。局部重采样通过锚定相同前置记忆，为动作提供了干净的基线，在单跳、多跳及时间推理上均全面胜出。
- **长程训练必须依赖渐进课程维系稳定**：消融表明移除课程学习对模型的打击最具毁灭性（F1 下挫超 25 点，M-Fail 暴增至 46.50%）。训练动态追踪显示，直接进行 32 会话训练在初始冲高后迅速崩溃，而通过 8→16→32 的分程推进，模型成功将记忆失败率常年压制在 7% 以下。
- **事实提取比存储管理更加敏感脆弱**：在单一角色训练测试中，仅训练管理器仍能保持 45.34 的 F1，而若仅训练提取器性能则剧跌至 28.30，且 M-Fail 恶化至 56.50%，说明未经强化的抽取策略往往会向系统引入海量不可逆的无关冗余信息。
- **更强的记忆机制反哺推理延迟大幅下降**：性能分析表明，Memory-R2 训练出的策略倾向于生成高度原子化、精准紧凑的记忆条目，在 Qwen2.5-3B 上显著减少了总生成 Token 数量，在 7B 上有效消除了异常的长尾冗余生成，实现了“效果提升反倒推理更快”的高效协同。

## 亮点与洞察
- **将记忆演化建模为非平稳 MDP 并提出局部锚定对比**：深刻洞察到记忆写入导致环境自改变的本质矛盾，用极小计算代价的局部状态重采样（0.5 概率、4 分支）实现了无偏信用分配，兼顾了长程端到端全局目标与局域操作公平性。
- **参数共享的多角色协同范式兼顾表征能力与资源效率**：让抽取器与管理器共享单个 LLM 权重，配合步级长度归一化消除了由于文本长短不一引入的梯度倾斜，用最紧凑的模型容量达成了跨越生命周期的紧密决策对齐。
- **极致的样本利用效率**：仅依靠 2 组训练对话（328 对 QA），不仅在同域基准大幅超越既有方法，更零样本迁移到了 LongMemEval、MSC-Self-Instruct 和 MemBench 等诸多分布外基准，具备极佳的工程落地借鉴价值。

## 局限与展望
- **模态范围局限于纯文本多会话**：当前 Memory-R2 主要在文本对话基准上进行探索，尚未扩展到具身交互、多模态视频记忆或复杂图形界面的跨模态环境。
- **隐私保护与错误持久化风险**：长程精确记忆的建立若在实际落地中遭遇敏感个人信息，可能带来合规与数据泄露隐患；同时，早期若有恶意或偏见信息进入记忆，系统仍缺乏自动化的遗忘与安全回滚机制。
- **未来的拓展空间**：未来工作可进一步探索自适应的局部重采样触发策略，结合差分隐私保护与可信记忆编辑，将该范式推广到具身智能体长期任务规划中。

## 相关工作与启发
- **vs A-MEM / Mem0 / MemoryOS 等启发式架构**：传统方法侧重于设计更复杂的记忆拓扑结构（如层次知识图、系统级内存分层），但其增删改查策略主要依赖人工启发式规则或静态 Prompt 模板，无法针对下游表现自适应迭代；Memory-R2 则保持模块化流水线，通过强化学习直面决策策略本身的端到端优化。
- **vs Memory-R1 / Mem-α 等基于 RL 的记忆智能体**：既有 RL 记忆工作大多局限于轨迹层面的结果奖励，忽略了跨会话记忆状态分歧引发的非平稳信贷分配偏见，且往往只优化检索或更新单一步骤；Memory-R2 首次通过 LoGo-GRPO 建立局域公平对比基准，并实现了记忆形成与演化的全流程联合协同训练。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从记忆导致环境非平稳的本质视角剖析了 GRPO 信用分配失效机理，提出的局部重采样与长度归一化步级优化设计精巧且理论自洽。
- 实验充分度: ⭐⭐⭐⭐⭐ 主实验指标覆盖全面，消融实验多维度且引入 M-Fail 深入诊断，并给出了时延机制、压缩敏感度与多基准泛化分析。
- 写作质量: ⭐⭐⭐⭐⭐ 论文问题定义清晰，数学建模严谨，图表表达直观，对核心矛盾与解决方案的推导极其连贯。
- 价值: ⭐⭐⭐⭐⭐ 为长程记忆增强智能体的强化学习训练提供了全新范式，仅需极少样本即可训练出高泛化记忆策略，工业应用潜力巨大。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents](meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents.md)
- [\[NeurIPS 2026\] Market Regime Council for Dynamic Credit Assignment in Multi-Agent LLM Decision Systems](https://papernotes.org/NeurIPS2026/llm_agent/market_regime_council_for_dynamic_credit_assignment_in_multi_agent_llm_deci/)
- [\[NeurIPS 2026\] TrajWiki: Source-Grounded Memory Trajectories for Long-Horizon Dialogue Agents](trajwiki_source-grounded_memory_trajectories_for_long-horizon_dialogue_agents.md)
- [\[NeurIPS 2026\] RL-Guided Temporal Localization for Dual-Channel Retrieval in Long-Horizon Agent Memory](https://papernotes.org/NeurIPS2026/llm_agent/rl-guided_temporal_localization_for_dual-channel_retrieval_in_long-horizon_agent/)
- [\[NeurIPS 2026\] Personalize-then-Store: Benchmarking and Learning Personalized Memory for Long-Horizon Agents](personalize-then-store_benchmarking_and_learning_personalized_memory_for_long-ho.md)

</div>

<!-- RELATED:END -->
