---
title: >-
  [论文解读] Recursive Multi-Agent Systems
description: >-
  [NeurIPS 2026][LLM Agent][多智能体系统] 提出 RecursiveMAS 框架，将多智能体协作形式化为统一的隐空间递归计算流，通过轻量级双层残差投影模块 RecursiveLink 和内外双循环学习算法，实现系统级端到端联合协同演化，显著降低推理时延与 Token 开销。 单语言模型受限于固有容量与…
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "多智能体系统"
  - "递归语言模型"
  - "隐空间协作"
  - "递归优化"
  - "跨模型表征传递"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/recursive_multi-agent_systems/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/recursive_multi-agent_systems/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Recursive Multi-Agent Systems

**会议**: NeurIPS 2026  
**arXiv**: [2604.25917](https://arxiv.org/abs/2604.25917)  
**论文**: [https://arxiv.org/abs/2604.25917](https://arxiv.org/abs/2604.25917)  
**代码**: [https://recursivemas.github.io](https://recursivemas.github.io)  
**领域**: 大模型智能体  
**关键词**: 多智能体系统, 递归语言模型, 隐空间协作, 递归优化, 跨模型表征传递  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/recursive_multi-agent_systems/](https://papernotes.org/NeurIPS2026/llm_agent/recursive_multi-agent_systems/)  

## 一句话总结
提出 RecursiveMAS 框架，将多智能体协作形式化为统一的隐空间递归计算流，通过轻量级双层残差投影模块 RecursiveLink 和内外双循环学习算法，实现系统级端到端联合协同演化，显著降低推理时延与 Token 开销。

## 研究背景与动机
单语言模型受限于固有容量与近视生成（myopic generation），在应对复杂推理任务时往往陷入局部解空间。将多个具有异构专长和角色的模型编排为多智能体系统（MAS），已成为突破单模型能力上限的主流范式。现有多智能体方案通常依赖预设的串行流水线、专家混合（MoE）路由或文本反思机制。然而，这类系统面临两大根本瓶颈：在交互层面上，智能体之间完全依赖显式自然语言文本作为媒介，导致后置模型必须等待前置模型完成完整的自回归解码，产生极其高昂的中间解码计算开销与推理延迟；在系统演化层面上，现有方法要么仅通过上下文提示词微调调整交互策略而无法更新模型自身能力，要么单独对各个智能体进行监督微调，割裂了系统全局协同效用，且全参数更新所有智能体计算成本难以承受。

这种困境背后的核心矛盾在于：文本媒介在多轮交互中引入了离散采样与不可导阻断，使得多智能体协作既承受高昂的词表空间解码代价，又在跨轮次递归中遭遇梯度弥散与信用分配（credit assignment）断裂。近期循环或递归语言模型（Recursive Language Models, RLMs）展示了一种通过在连续隐空间内重复应用共享网络层来加深推理深度的新扩展轴，但这套机制一直局限于单个模型内部的前向深度复用。

本文的切入视角是打破单模型界限，将递归计算的扩展法则推演至整个多智能体系统，把不同智能体视作统一递归网络中的功能计算层。**核心 idea：构建递归多智能体框架 RecursiveMAS，通过极轻量的内外两级残差投影模块 RecursiveLink 将异构智能体编排成闭环隐空间递归计算流，并辅以内外双循环协同学习算法，在彻底规避中间文本解码的同时保持全程平稳的梯度反向传播。**

## 方法详解

### 整体框架
RecursiveMAS 将整个多智能体系统抽象为端到端连续隐空间中的递归映射计算。系统由包含 $N$ 个异构智能体的集合 $\mathcal{A}=\{A_1, \dots, A_N\}$ 构成，智能体之间不再通过离散文本交互，而是直接传递最后隐层表征（hidden states）。整个工作流包含三个阶段：智能体内自回归隐思维生成、跨异构智能体隐状态对齐转移、以及闭环跨轮递归回传。所有中间轮次与中间智能体全部运行在隐表征空间中，仅由最后一个智能体在最终递归轮次解码出对用户的最终自然语言答案。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入问题 x 与角色指令"] --> B["阶段1：智能体内隐思维自回归生成<br/>通过内部残差投影循环生成持续隐状态序列"]
    B --> C["阶段2：跨异构智能体隐状态转移<br/>外层映射投影维度并对齐异构语义空间"]
    C --> D["阶段3：闭环递归迭代与终轮文本解码<br/>末位智能体输出回传首位智能体；终轮输出答案"]
    D -->|未达到预定递归轮次 r < n| B
    D -->|达到终止轮次 r = n| E["最终自然语言答案 y"]
```

### 关键设计

**1. 智能体内隐思维自回归生成：消除离散词表投影开销**

针对文本生成自回归中频繁映射至高维词表空间的算力浪费，RecursiveMAS 在智能体内部引入内部递归链接（Inner RecursiveLink $\mathcal{R}_{\text{in}}$）。在智能体 $A_i$ 自回归生成连续隐思维时，最后隐层向量 $h_t \in \mathbb{R}^{d_h}$ 不再经过 $\text{LM Head}$ 计算离散词表 logits，而是直接通过双层残差投影：

$$\mathcal{R}_{\text{in}}(h_t) = h_t + W_2\,\sigma(W_1 h_t)$$

其中 $W_1 \in \mathbb{R}^{d_m \times d_h}$ 与 $W_2 \in \mathbb{R}^{d_h \times d_m}$ 为线性映射层，$\sigma(\cdot)$ 为 GELU 激活函数。恒等残差连接保证了上一时间步的语义基础不发生漂移，非线性变换则学习自回归状态由深层表征回到浅层输入嵌入空间的分布平移。智能体据此迭代 $m$ 步自回归前向传递，产出连续隐思维表征序列 $H_{A_i} = [h_t, h_{t+1}, \dots, h_{t+m}]$。

**2. 跨异构智能体隐状态转移：桥接不同尺寸与架构的语义断层**

针对异构智能体之间隐藏层维度不一致、参数拓扑与表征空间异构的问题，RecursiveMAS 设计了外部递归链接（Outer RecursiveLink $\mathcal{R}_{\text{out}}$）。当源智能体 $A_i$ 将隐思维 $H_{A_i}$ 传递给目标智能体 $A_j$ 时，$\mathcal{R}_{\text{out}}$ 在残差分支上引入了线性变换矩阵 $W_3 \in \mathbb{R}^{d_{h_j} \times d_{h_i}}$：

$$\mathcal{R}_{\text{out}}(h) = W_3 h + W_2\,\sigma(W_1 h)$$

其中主残差通路直接将 $A_i$ 的隐向量线性映射至 $A_j$ 的隐藏层维度 $d_{h_j}$，平行的两层非线性分支则补偿模型间的语义映射偏差。目标智能体 $A_j$ 将其自身指令嵌入 $E_{A_j}$ 与对齐后的传入隐表征拼接作为条件输入 $E_{A_j} \oplus \mathcal{R}_{\text{out}}(H_{A_i})$，实现无缝的端到端跨模型信息交互。

**3. 闭环递归迭代与终轮文本解码：实现系统级迭代演化与平稳梯度流**

为了使多智能体协作突破单向前馈结构的局限，系统将末位智能体 $A_N$ 生成的隐思维表征通过联合 $\mathcal{R}_{\text{in}}$ 与 $\mathcal{R}_{\text{out}}$ 重新反馈给首位智能体 $A_1$，形成一个全局递归循环 $\mathcal{S}^{(0)} \xrightarrow{H^{(1)}} \mathcal{S}^{(1)} \dots \xrightarrow{H^{(n)}} \mathcal{S}^{(n)}$。在轮次 $r < n$ 时，系统全程驻留于隐空间中进行多智能体反思与方案精炼；仅在轮次 $r = n$ 的最终时刻，智能体 $A_N$ 才利用自身的反嵌入矩阵解码输出文本。

理论复杂度分析表明，文本基多智能体每轮交互计算复杂度为 $\Theta(N(m|V|d_h + (t+m)d_h^2 + (t+m)^2 d_h))$，而 RecursiveMAS 将词表投影替换为隐空间残差变换，复杂度降为 $\Theta(N(md_h^2 + (t+m)d_h^2 + (t+m)^2 d_h))$。由于实际场景中 $d_h \ll |V|$（例如 $d_h \approx 2048 \sim 4096$，而词表大小 $|V| \ge 150{,}000$），隐式递归在算力上具备压倒性优势。更重要的是，在梯度反向传播过程中，文本离散采样会导致雅可比矩阵范数受限于输出分布熵 $\epsilon \ll 1$ 即 $\|\partial \mathcal{R}_{\text{text}}(h) / \partial h\|_2 \le O(\epsilon)$（严重梯度弥散）；而 RecursiveLink 的残差雅可比矩阵 $J = I + W_2 \Sigma' W_1$ 在 Kaiming 初始化下能维持近乎常数的梯度流：

$$\left\|\frac{\partial \mathcal{R}(h)}{\partial h}\right\|_2 \ge \Omega\left(1 - \sqrt{\frac{1}{d_h} \log \frac{1}{\delta}}\right)$$

从而确保了跨多轮递归与跨多智能体信用分配的数值平稳性。

### 损失函数 / 训练策略
为实现系统的高效协同训练，提出模型级与系统级解耦的内外双循环两阶段训练算法（Inner-Outer Loop Training）：

1. **模型级内循环预热（Model-Level Inner-Loop）**：冻结各个预训练基座模型，并行训练各个智能体自身的 $\mathcal{R}_{\text{in}}$。利用训练样本 $(x, y)$ 的真实标签文本 $y$ 经过基座输入嵌入层 $\text{Emb}_{\theta_i}(y)$ 构建目标分布，采用余弦距离损失：
$$\mathcal{L}_{\text{in}} = 1 - \cos(\mathcal{R}_{\text{in}}(H), \text{Emb}_{\theta_i}(y))$$
促使内层链接建立隐思维向有效浅层输入的语义映射。

2. **系统级外循环端到端协同优化（System-Level Outer-Loop）**：保持所有基座模型冻结，在完整系统上展开 $n$ 轮递归展开图，仅对连接异构智能体的所有 $\mathcal{R}_{\text{out}}$ 施加最终交叉熵损失：
$$\mathcal{L}_{\text{out}} = \text{CE}\left(\mathcal{S}^{(n)}(\mathcal{S}^{(n-1)}(\dots \mathcal{S}^{(1)}(x))), y\right)$$
反向传播梯度穿越整个展开图的多轮递归轨迹，为各个通信链接分配全局信用信号，从而以极低显存代价（可训练参数仅占系统总量的 0.31%）达成全系统协作演化。

## 实验关键数据

### 主实验
在 9 项涵盖数学推理（MATH500、AIME2025、AIME2026）、科学与医学（GPQA-Diamond、MedQA）以及代码生成（MBPP+、LiveCodeBench）的基准测试中，对比 RecursiveMAS 与离散文本递归系统（Recursive-TextMAS）在不同递归深度 $r \in \{1, 2, 3\}$ 下的性能（Scaled 架构主要采用 Gemma3-4B-it/Llama3.2-3B-it/Qwen3.5-4B，代码评测采用 LiveCodeBench）。

| 评测基准 | 指标 | Recursive-TextMAS ($r=1$) | RecursiveMAS ($r=1$) | Recursive-TextMAS ($r=3$) | RecursiveMAS ($r=3$) | 相对增益 ($r=3$) |
|---|---|---|---|---|---|---|
| MATH500 (Scaled) | 准确率 (%) / 时延 (s) | 84.2 / 2401 | 86.3 / 1701 | 85.8 / 6010 | **88.2** / **2320** | +2.4% / 2.6× 提速 |
| AIME2025 (Scaled) | 准确率 (Pass@10, %) / Token 数 | 71.3 / 9397 | 80.0 / 6338 | 73.3 / 23651 | **86.7** / **5342** | +13.4% / -77.4% Token |
| AIME2026 (Scaled) | 准确率 (Pass@10, %) / 时延 (s) | 76.7 / 9376 | 82.7 / 8134 | 74.7 / 19678 | **86.0** / **9623** | +11.3% / 2.0× 提速 |
| GPQA-Diamond (Scaled) | 准确率 (%) / Token 数 | 61.5 / 3693 | 63.1 / 2675 | 58.6 / 8091 | **66.2** / **2524** | +7.6% / -68.8% Token |
| MedQA (Scaled) | 准确率 (%) / 时延 (s) | 76.1 / 1522 | 78.2 / 1348 | 77.1 / 3922 | **79.3** / **1912** | +2.2% / 2.1× 提速 |
| LiveCodeBench (Scaled) | 准确率 (%) / Token 数 | 38.5 / 3154 | 40.1 / 2198 | 36.5 / 7078 | **42.8** / **2247** | +6.3% / -68.3% Token |

在横向对比其他前沿范式（$r=3$）的测试中，RecursiveMAS 在 MATH500 上取得 88.0%（对比 TextGrad 84.9%、LoopLM 84.6%），在 AIME2025 上达到 86.7%（对比 TextGrad 73.3%、LoopLM 66.7%），在 AIME2026 上达到 86.7%（对比 Single Agent Full-SFT 76.7%），在 GPQA-Diamond 上达到 66.2%（对比 MoA 47.6%、TextGrad 62.5%）。

### 消融实验
在 Scaled 顺序式协作设置下，对 RecursiveLink 的模块结构以及隐思维步长 $m$ 进行消融验证。

| 模块配置 / 隐思维步长 | MATH500 准确率 (%) | GPQA-Diamond 准确率 (%) | LiveCodeBench 准确率 (%) | 说明 |
|---|---|---|---|---|
| **Res + 2-Layer (Ours, 完整模型)** | **88.0** | **66.2** | **42.9** | 双层残差投影网络 |
| 1-Layer (无残差单层) | 84.4 | 63.2 | 40.1 | 缺少残差直接映射导致语义退化 |
| Res + 1-Layer (单层带残差) | 86.7 | 65.3 | 41.4 | 残差有效缓解退化，但拟合力受限 |
| 2-Layer (双层无残差) | 85.6 | 64.5 | 40.5 | 参数增加但无恒等跳连，表现次于单层残差 |
| 隐步长 $m=0$ | 83.3 | 61.4 | 38.1 | 退化为零步内部隐思考 |
| 隐步长 $m=32$ | 85.2 | 62.8 | 40.7 | 具备基础思考表征传递 |
| 隐步长 $m=80$ (饱和点) | 86.8 | 64.2 | 42.5 | 步长超过 80 后性能趋于稳定平原 |

在可训练参数与训练成本分析中，RecursiveMAS 仅需 15.29 GB 峰值显存、13.12M（0.31%）可训练参数和 $4.27 训练成本，平均准确率达 74.9%；显著优于 LoRA（21.67 GB, 15.92M 参数, $6.64, 均分 66.9%）与 Full-SFT（41.40 GB, 4.21B 参数, $9.67, 均分 68.6%）。

### 关键发现
- **递归深度的双刃剑效应在文本与隐空间的分流**：文本基系统 Recursive-TextMAS 在多轮循环中常因重复提示累积和上下文退化发生性能饱和甚至回落（例如 AIME2025 准确率在 $r=1$ 为 71.3%，至 $r=3$ 反降至 73.3%，AIME2026 由 76.7% 降至 74.7%）；而 RecursiveMAS 保持了强劲的正向扩展趋势（$r=3$ 相比 $r=1$ 准确率提升 3%~8%）。
- **残差跳连是跨空间映射的命脉**：Res+1-Layer (65.3%) 明显优于无残差的 2-Layer (64.5%)，证实恒等映射对保留大语言模型原生表征流形至关重要。
- **广泛拓扑的通用兼容性**：在专家混合式（Mixture-Style）中相比最强单专家提高 6.2%；在反思-工具协作式（Deliberation-Style）中提高 4.8%；在蒸馏式（Distillation-Style）中助推轻量学习者模型提升 8.0%，同时保持比专家模型快 1.5× 的推理优势。

## 亮点与洞察
- **多智能体协作与递归计算的统一**：首次将循环语言模型（RLM）在单模型内部深度的递归概念推广到多智能体系统级拓扑，将异构智能体映射为递归流中的异构网络层，理论视野独到。
- **避免词表离散采样的连续表征通信**：利用极其紧凑的两层残差网络 RecursiveLink 代替耗时昂贵的词表 Softmax 解码与再分词编码，斩断了多轮多智能体协作中最大的延迟与算力瓶颈。
- **优雅的梯度可导特性**：从理论上证明了残差隐空间递归能避免自回归离散采样的梯度弥散问题，使得跨多轮多智能体系统的端到端联合训练成为可能。

## 局限与展望
- **可解释性缺失与调试黑盒**：中间通信完全发生在连续向量空间，丧失了传统多智能体对话天然的人类可读可解释日志，调试智能体具体决策链条的归因难度大。
- **固定通信步长的灵活性限制**：实验中各个智能体内部生成的隐步长 $m$ 和系统循环轮次 $n$ 均为预设常量，尚未引入类似动态停机（Dynamic Halting）的自适应退出机制。
- **未来方向**：探索可根据问题复杂度动态自适应决定递归轮次与隐思维长度的自适应机制，并研发用于探测隐空间多智能体交互意图的连续语义探针。

## 相关工作与启发
- **vs TextGrad / MoA**: TextGrad 依赖 LLM 生成反向自然语言反馈文本优化上下文，缺少可导梯度；MoA 采用分层结构，层与层之间仍依赖离散文本聚合。RecursiveMAS 实现了纯连续隐表征通信与跨多轮端到端梯度优化，速度提升 1.2×~2.4×，Token 节省达 75.6%。
- **vs LoopLM / RLM**: LoopLM 等工作探索了单模型内权重共享层的隐空间循环推理。RecursiveMAS 打破了单一模型限制，支持跨异构厂商（Qwen、Llama、Gemma、Mistral）与异构尺寸的任意多智能体拓扑扩展。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ [突破单模型限制，首次将递归计算扩展至异构多智能体系统级协作]
- 实验充分度: ⭐⭐⭐⭐⭐ [跨 9 项任务、4 种多智能体拓扑架构，辅以细致的消融、成本测算与语义 PCA 分布分析]
- 写作质量: ⭐⭐⭐⭐⭐ [理论推导严密、系统框架完备、图文呼应清晰]
- 价值: ⭐⭐⭐⭐⭐ [有效破解多智能体延迟和上下文膨胀难题，为高效率 Agent 交互提供了崭新演进范式]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] UMAS: 面向多智能体系统级的不确定性量化 (System-Level Uncertainty Quantification for Multi-Agent LLM Systems)](https://papernotes.org/NeurIPS2026/llm_agent/umas_system_level_uncertainty_quantification_for_multi_agent_systems/)
- [\[NeurIPS 2026\] Control Charts for Multi-Agent Systems](https://papernotes.org/NeurIPS2026/llm_agent/control_charts_for_multi_agent_systems/)
- [\[NeurIPS 2026\] Colosseum: Auditing Collusion in Cooperative Multi-Agent Systems](colosseum_auditing_collusion_in_cooperative_multi_agent_systems.md)
- [\[NeurIPS 2026\] Recursive Semantic Divergence for LLM Agent Consistency](https://papernotes.org/NeurIPS2026/llm_agent/recursive_semantic_divergence_for_llm_agent_consistency/)
- [\[NeurIPS 2026\] AgentForesight: Online Auditing for Early Failure Prediction in Multi-Agent Systems](agentforesight_online_auditing_for_early_failure_prediction_in_multi_agent_syste.md)

</div>

<!-- RELATED:END -->
