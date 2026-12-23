---
title: >-
  [论文解读] Memory-R2: Fair Credit Assignment for Long-Horizon Memory-Augmented LLM Agents
description: >-
  [NeurIPS 2026][LLM Agent][记忆增强智能体] 针对长程多会话记忆智能体中记忆状态发散导致轨迹级强化学习信用分配不公的难题，提出 Memory-R2 框架，通过结合全局轨迹优化与共享中间状态局部重采样的 LoGo-GRPO 算法、共享参数的提取-管理双角色架构以及渐进式会话课程，实现精准、公正的记忆构建策略优化。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "记忆增强智能体"
  - "强化学习"
  - "信用分配"
  - "LoGo-GRPO"
  - "课程学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/memory-r2_fair_credit_assignment_for_long-horizon_memory-augmented_llm_agents/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/memory-r2_fair_credit_assignment_for_long-horizon_memory-augmented_llm_agents/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Memory-R2: Fair Credit Assignment for Long-Horizon Memory-Augmented LLM Agents

**会议**: NeurIPS 2026  
**arXiv**: [2605.21768](https://arxiv.org/abs/2605.21768)  
**代码**: [https://github.com/xxx](https://github.com/xxx)  
**领域**: LLM Agent  
**关键词**: 记忆增强智能体, 强化学习, 信用分配, LoGo-GRPO, 课程学习  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/memory-r2_fair_credit_assignment_for_long-horizon_memory-augmented_llm_agents/](https://papernotes.org/NeurIPS2026/llm_agent/memory-r2_fair_credit_assignment_for_long-horizon_memory-augmented_llm_agents/)  

## 一句话总结
针对长程多会话记忆智能体中记忆状态发散导致轨迹级强化学习信用分配不公的难题，提出 Memory-R2 框架，通过结合全局轨迹优化与共享中间状态局部重采样的 LoGo-GRPO 算法、共享参数的提取-管理双角色架构以及渐进式会话课程，实现精准、公正的记忆构建策略优化。

## 研究背景与动机
大语言模型智能体正逐步从单一的文本生成器演进为能够长期交互、工具调用与复杂规划的自主系统，然而受限于有限的上下文窗口，智能体往往难以在跨越数十轮甚至数十个会话的超长交互中持续跟踪用户画像、维护事实一致性与推进长期目标。为此，学术界引入了显式外部记忆系统（如 Mem0、A-MEM、MemoryOS 等），并进一步尝试运用强化学习（RL，如 Memory-R1、Mem-α）来学习何时提取事实、如何更新以及检索记忆。

然而，在多会话环境中训练记忆智能体面临着本质上的非平稳性挑战：记忆操作将智能体过去的行为直接内化为未来环境状态的一部分。智能体在较早会话中所执行的写入、更新或删除动作，构成了后续所有会话所继承的记忆底座。这一特性直接动摇了 GRPO 等群体相对策略优化算法的基础前提——GRPO 假设组内所有采样的轨迹均处于相同或统计同质的有效环境中进行相对对比并归一化奖励；但一旦各轨迹在历史会话中形成了差异化的记忆库，后续比较就会变成在不同环境状态下的不公平竞争，导致严重的信用分配偏差。加之长程轨迹终局奖励的高度稀疏与延迟，当下游问答失败时，算法无法甄别是当前会话的记忆操作失误、较早会话写入了脏数据，还是后续操作误删了关键线索。

针对这一核心矛盾，本文提出不能单靠端到端轨迹终局奖励做简单的全局组归一化，而必须显式控制中间环境状态以实现公正比较。**核心 idea：提出 LoGo-GRPO 算法，在保留全局轨迹级端到端长期回报的同时，在随机采样的中间会话引入基于相同锚点记忆状态的局部重采样分支（Local Rerollout），以公平的环境基线提供精准的会话级归因信号，并配合共享参数的事实提取-记忆管理共学习架构与渐进式会话课程实现稳健训练。**

## 方法详解

### 整体框架
Memory-R2 面向长程多会话对话轨迹 $\mathcal{D}=\{S_t\}_{t=1}^T$ 的外部记忆库 $\mathcal{M}$ 构建任务。为了避免将单一会话作为粗粒度的黑盒转移，系统将每个会话 $S_t$ 进一步切分为 $K$ 个文本块 $\{x_{t,k}\}_{k=1}^K$。在每个文本块上，事实提取器 $\pi_{\text{ext}}$ 与记忆管理器 $\pi_{\text{mgr}}$ 交替执行：提取器从对话文本中抽取原子化事实候选 $z_{t,k}$，管理器结合当前记忆状态 $\mathcal{M}_{t,k-1}$ 做出具体的编辑操作 $a_{t,k} \in \{\text{INSERT}, \text{UPDATE}, \text{DELETE}\}$，并通过确定性转移算子更新记忆库。

在优化层面，LoGo-GRPO 协同运行全局分支与局部分支：全局分支采样完整的长程轨迹，以最终记忆库在下游问答上的表现计算轨迹级全局优势；局部分支则以伯努利概率随机选取会话，锁定其前置锚点记忆状态并进行局部重采样，计算免除历史环境漂移干扰的局部优势；随后通过长度归一化的步级双截断替代目标进行联合策略更新，并在训练历程上分阶段递增会话跨度。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["长程多会话轨迹<br/>Session 切分为 K 个 Chunks"] --> B["共享参数双角色共学习<br/>提取器生成原子事实 + 管理器执行增删改"]
    B --> C["分块多步记忆库状态递推<br/>chunk-wise 连续演化"]
    C --> D["LoGo-GRPO 全局-局部双分支信用分配"]
    D -->|全局端到端| E["全局轨迹分支<br/>终局记忆下游 QA 评测"]
    D -->|局部锚点采样| F["局部重采样分支<br/>同状态多次 rollout 消除偏差"]
    E & F --> G["步级长度归一化目标<br/>消除角色长度偏差与双重截断"]
    G --> H["渐进式会话跨度课程学习<br/>8 会话 → 16 会话 → 32 会话递进"]
```

### 关键设计

**1. LoGo-GRPO：全局-局部双分支公平信用分配**
针对多会话轨迹发散导致 GRPO 组内归一化基准不公正的痛点，LoGo-GRPO 解耦了全局端到端探索与局部精细归因。全局分支生成 $n$ 条全长轨迹，根据问答对所需证据归属的会话 $t$，将终局记忆库 $\mathcal{M}_T^{(i)}$ 的下游表现归因于该会话：$r_{t,i}^{\text{G}} = R(\mathcal{M}_T^{(i)}, \mathcal{Q}_t, T)$，并在 $n$ 条轨迹间按 GRPO 标准化得到全局优势 $\hat{A}_{t,i}^{\text{G}}$。为消除历史发散引入的环境混淆，局部分支在各会话以概率 $p_{\text{local}}$ 触发独立伯努利采样；对被选中的会话 $t$，算法选定某条全局轨迹作为锚点并提取其在会话前的瞬时记忆库 $\mathcal{M}_{t-1}^{(i_0)}$，强制从该完全相同的状态并行生成 $m$ 个局部单会话重采样。各局部样本所获得的单会话即时奖励为：
$$r_{t,j}^{\text{L}} = R(\mathcal{M}_t^{(i_0,j)}, \mathcal{Q}_t, t), \quad j=1,\dots,m$$
局部优势 $\hat{A}_{t,j}^{\text{L}}$ 严格在共享同一前置记忆的 $m$ 个局部样本中进行均值和方差归一化。由于局部分支中的所有候选动作均面临完全相同的“环境底座”，彻底剥离了早期会话累积误差对当期评估的干扰，提供了极低偏差的记忆操作梯度指引。

**2. 共享参数提取-管理双角色共学习与步级长度归一化**
以往工作多将事实抽取与记忆更新割裂为孤立模块或仅优化单侧。Memory-R2 将记忆形成（事实提取）与记忆演化（记忆管理）统一建模为同一基础模型（Qwen2.5-7B-Instruct）下的协同角色，仅依赖角色专属 prompt $p_{\text{ext}}$ 与 $p_{\text{mgr}}$ 区分职责。这种共享参数策略不仅大幅节约显存开销，更促进了特征表示的隐式对齐。然而，事实提取往往输出较长的自然语言陈述，而记忆管理仅输出简明的操作指令及参数，传统 token 级损失会使梯度被长序列严重主导，导致策略偏向冗长输出。为此，Memory-R2 引入步级长度归一化（Length-Normalized Step-level RL），将单次提取或管理调用视为一个生成步 $u$（对应生成的 token 集合 $\mathcal{U}_u$），定义步级重要性采样比率 $\rho_u$ 与步级优势 $\bar{A}_u$：
$$\rho_u = \exp\left(\frac{1}{|\mathcal{U}_u|}\sum_{\ell \in \mathcal{U}_u} \log \frac{\pi_\theta(y_\ell \mid h_\ell)}{\pi_{\theta_{\text{old}}}(y_\ell \mid h_\ell)}\right), \qquad \bar{A}_u = \frac{1}{|\mathcal{U}_u|}\sum_{\ell \in \mathcal{U}_u} A_\ell$$
将各步赋予均衡的优化权重后，代入具备双重截断（Dual-clipping，常数 $c>1$）的 PPO/GRPO 替代目标中更新策略，从机制上杜绝了长文本主导偏置。

**3. 渐进式会话跨度课程学习**
在智能体尚未建立稳健的记忆读写逻辑前，直接在 32 个会话的超长交互中从头探索极其不稳定：前期的误写或误删会呈级联式污染后续数十个会话的上下文，造成策略震荡甚至训练崩溃。Memory-R2 设计了会话跨度课程机制，将训练划分为 8 会话 $\rightarrow$ 16 会话 $\rightarrow$ 32 会话三个递进阶段。在第 1 阶段（8 会话），误差传播链条极短，智能体在低方差环境下快速掌握原子事实提炼与基本的非破坏性增删改；在第 2 阶段（16 会话），策略开始面对更深层的跨会话时间演化与事实覆盖冲突；在第 3 阶段（32 会话），模型基于成熟的前序检查点实现全长程端到端优化。各阶段均挑选验证集最佳检查点初始化下一阶段，有效锁定了长程优化的平稳性。

### 损失函数 / 训练策略
系统采用免除 LLM Judge 的规则与问答混合奖励。对归属于会话 $t$ 的评测集 $\mathcal{Q}_t$，下游问答得分由 SQuAD 风格的 token 级 $\text{F1}(\hat{a}, a^*)$ 衡量；同时设置记忆压缩惩罚项 $\text{Comp}(\mathcal{M}, t)$，当记忆库总 token 数超出累计会话输入 token 比例阈值 $\alpha$ 时施加相对超额惩罚。单会话奖励定义为：
$$R(\mathcal{M}, \mathcal{Q}_t, t) = \text{QA}(\mathcal{M}, \mathcal{Q}_t) - \lambda_{\text{comp}} \text{Comp}(\mathcal{M}, t)$$
其中压缩惩罚系数默认设为 $\lambda_{\text{comp}}=0.3$。策略优化使用带步级长度归一化和双截断的替代目标函数 $\mathcal{L}(\theta)$，并加入 token 级熵正则与 KL 散度约束项（$\beta_{\text{kl}}=10^{-3}, \beta_{\text{ent}}=10^{-3}$）。

## 实验关键数据

### 主实验
在长程个性化对话基准 LoCoMo 上的评测对比（主干模型统一为 Qwen2.5-7B-Instruct，问答回答代理亦对齐为 7B，全面对比无需训练与经过训练的记忆系统）：

| 模型 | Multi-hop F1 | Single Hop F1 | Temporal F1 | Open Domain F1 | Overall F1 | Overall B1 | Overall J (Judge) |
|---|---|---|---|---|---|---|---|
| RAG | 9.57 | 8.67 | 8.35 | 11.84 | 8.97 | 7.27 | 12.17 |
| A-MEM | 18.92 | 30.58 | 23.67 | 14.73 | 26.08 | 21.78 | 40.78 |
| Mem0 | 24.96 | 32.74 | 33.16 | 20.31 | 30.61 | 23.55 | 53.30 |
| MemoryOS | 29.55 | 40.85 | 26.26 | 21.03 | 34.64 | 29.36 | 51.26 |
| MEM1 | 17.15 | 28.05 | 31.77 | 22.67 | 26.55 | 21.38 | 50.78 |
| MemAgent | 35.95 | 50.55 | 23.15 | 29.20 | 40.72 | 33.36 | 71.52 |
| Memory-R1 | 33.64 | 46.86 | 47.75 | 23.55 | 43.14 | 36.44 | 61.51 |
| **Memory-R2 (Ours 7B)** | **38.41** | **54.06** | **59.65** | 20.76 | **50.60** | **44.01** | **80.99** |
| Memory-R2 (GPT-OSS 120B 回答) | 36.37 | 50.98 | 62.48 | **30.22** | 49.67 | 43.77 | 87.10 |

### 消融实验
消融实验均基于 Qwen2.5-7B 记忆模块配合固定的 GPT-OSS-120B 回答代理评测，M-Fail 指标统计记忆库中确实丢失关键证据对话轮次 ID 的百分比（越低越好）：

| 配置 | F1 (%) | BLEU-1 (%) | Judge (%) | M-Fail (%) ↓ | 说明 |
|---|---|---|---|---|---|
| **LoGo-GRPO (完整方案)** | **49.67** | **43.77** | **87.10** | **6.72** | 完整模型 |
| 替换为标准 GRPO | 46.62 | 40.97 | 82.76 | 10.20 | 缺失局部公正重采样，F1 降 3.05 |
| 去掉课程学习 (-curriculum) | 24.12 | 20.67 | 45.99 | 46.50 | 直接 32 会话训练引发记忆崩溃，F1 暴跌 25.55 |
| 去掉步级长度归一化 (-length norm.) | 43.53 | 38.10 | 77.20 | 8.30 | token 级优化偏向冗长生成，F1 降 6.14 |
| 单智能体单角色 (Single agent) | 39.14 | 33.93 | 72.63 | 18.00 | 提取与管理未做角色解耦，F1 降 10.53 |
| 独立参数 (Separate params) | 44.31 | 38.59 | 78.89 | 33.00 | 两角色独立参数破坏协同表征，M-Fail 恶化至 33% |
| 仅训练记忆管理器 (mgr only) | 45.34 | 39.99 | 81.20 | 16.10 | 抽取规则未调优，F1 降 4.33 |
| 仅训练事实提取器 (ext only) | 28.30 | 24.41 | 52.90 | 56.50 | 管理决策未经强化，M-Fail 飙升至 56.5% |

### 关键发现
- **局部重采样与课程学习是防崩核心**：去掉课程学习直接训练 32 会话时，模型在训练中期发生灾难性崩溃（验证 F1 从峰值 0.47 跌至 0.27，M-Fail 突破 70%），而渐进式课程将 M-Fail 稳定压制在 7% 以下；LoGo-GRPO 的局部重采样则在各个课程阶段稳定贡献超过 3 点的绝对 F1 增益。
- **极度节约数据且泛化强劲**：Memory-R2 仅使用 LoCoMo 训练集中的 2 段长对话（共 328 个问答对）进行强化学习训练，即在 OOD 基准（LongMemEval-oracle 上 F1 从 27.88 跃升至 50.60，MSC-Self-Instruct、MemBench 等均大幅改善）与不同规模模型（Qwen2.5-3B 的 F1 从 10.3 暴涨到 46.8）上展现出极高的泛化能力。
- **推断效率反向提升**：强化学习后的策略学会了生成更加精简、高密度的原子事实与精准编辑，抑制了未经训练策略偶发的过长冗余生成尾部，不仅未增加额外推理开销，反而使得 3B 与 7B 模型的单会话推断延迟显著降低。

## 亮点与洞察
- **抓住记忆内化环境带来的非平稳本质**：巧妙洞悉了“记忆使得过去的动作直接变成未来的环境”这一根本特征，揭露了传统 GRPO 在状态漂移下的不公平比较缺陷，用局部锚点状态重采样以轻量代价彻底解决了组相对基准漂移问题。
- **双角色提示词驱动参数共享**：事实提取与记忆管理共享单一主干，结合步级长度归一化损失，在避免双模型显存翻倍的同时实现了表征共融与长度抗偏置。
- **极小训练样本的高效策略迁移**：仅用 2 条真实多会话样本即可诱导通用记忆构建能力，并兼容多种下游问答模型，为资源受限环境下智能体长程记忆系统的 RL 落地提供了切实可行的范本。

## 局限与展望
- **模态局限于纯文本多会话**：目前工作仅针对文本对话中的记忆构建与问答，尚未探索多模态对话、具身智能交互中视听连续流记忆的公平信用分配。
- **锚点重采样增加训练前向开销**：局部分支以伯努利概率采样虽控制了总计算量，但局部环境重放依然额外消耗了一定显存与推理步数，如何进一步复用缓存梯度有待探索。
- **持久化记忆的安全与隐私边界**：更加准确和自动化的增删改能力使得真实部署中敏感隐私数据的持久留存风险增加，未来需在奖励函数中显式加入遗忘合规与隐私保护机制。

## 相关工作与启发
- **vs Mem0 / MemoryOS**: 现有成熟系统主要依赖人工规则提示词或启发式启发图结构来驱动增删改查；Memory-R2 维持轻量模块化结构，完全通过端到端强化学习直接从下游问答效能中优化记忆演化策略。
- **vs Memory-R1 / Mem-α**: 早期 RL 记忆方法仅依赖终局稀疏奖励或粗粒度轨迹对比，忽略了中间记忆状态发散对优势估计的污染；Memory-R2 提出的 LoGo-GRPO 通过同状态局部重采样保证了信用分配的公正性，并在训练中涵盖了事实提取的前端环节。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次针对多会话记忆智能体揭示了环境非平稳性导致的 GRPO 信用分配不公问题，提出优雅的 LoGo-GRPO 解决方案。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 LoCoMo、LongMemEval、MemBench 等丰富基准，消融实验详实透彻，包含诊断指标 M-Fail 与延迟分析。
- 写作质量: ⭐⭐⭐⭐⭐ 数学建模严密，问题意识强烈，框架图与训练流程层次清晰。
- 价值: ⭐⭐⭐⭐⭐ 仅需 2 条长对话样本即可高效训练出高度鲁棒的记忆智能体，对 LLM Agent 长期交互与端侧部署极具工程与学术价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Group-Graph Policy Optimization for Long-Horizon Agentic Reinforcement Learning](group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning.md)
- [\[NeurIPS 2026\] Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents](meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents.md)
- [\[NeurIPS 2026\] Market Regime Council for Dynamic Credit Assignment in Multi-Agent LLM Decision Systems](https://papernotes.org/NeurIPS2026/llm_agent/market_regime_council_for_dynamic_credit_assignment_in_multi_agent_llm_deci/)
- [\[NeurIPS 2026\] RL-Guided Temporal Localization for Dual-Channel Retrieval in Long-Horizon Agent Memory](https://papernotes.org/NeurIPS2026/llm_agent/rl-guided_temporal_localization_for_dual-channel_retrieval_in_long-horizon_agent/)
- [\[EMNLP 2026\] ICA: Information-Aware Credit Assignment for Visually Grounded Long-Horizon Information-Seeking Agents](https://papernotes.org/EMNLP2026/llm_agent/ica_information_aware_credit_assignment_for_visually_grounded_long_horizon_infor/)

</div>

<!-- RELATED:END -->
