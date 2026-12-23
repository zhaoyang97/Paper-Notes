---
title: >-
  [论文解读] When and Why Does Multi-Agent Debate Fail and Does It Really Underperform?
description: >-
  [NeurIPS 2026][LLM Agent][多智能体辩论] 本文从博弈论视角揭示了竞争型与求同型多智能体辩论因激励失准导致的辩论退化现象，并提出了重构为非零和博弈的协同辩论协议（ColMAD），在等计算预算下首次稳定击败单智能体基线。 多智能体辩论（Multi-Agent Debate, MAD）自提出以来一直被寄予…
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "多智能体辩论"
  - "辩论退化"
  - "博弈论建模"
  - "协同辩论"
  - "错误检测"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/when_and_why_does_multi_agent_debate_fail_and_does_it_really_underperform/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/when_and_why_does_multi_agent_debate_fail_and_does_it_really_underperform/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# When and Why Does Multi-Agent Debate Fail and Does It Really Underperform?

**会议**: NeurIPS 2026  
**arXiv**: [2510.20963](https://arxiv.org/abs/2510.20963)  
**代码**: [https://github.com/xxxx/ColMAD](https://github.com/xxxx/ColMAD)  
**领域**: LLM Agent  
**关键词**: 多智能体辩论, 辩论退化, 博弈论建模, 协同辩论, 错误检测  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/when_and_why_does_multi_agent_debate_fail_and_does_it_really_underperform/](https://papernotes.org/NeurIPS2026/llm_agent/when_and_why_does_multi_agent_debate_fail_and_does_it_really_underperform/)  

## 一句话总结
本文从博弈论视角揭示了竞争型与求同型多智能体辩论因激励失准导致的辩论退化现象，并提出了重构为非零和博弈的协同辩论协议（ColMAD），在等计算预算下首次稳定击败单智能体基线。

## 研究背景与动机
多智能体辩论（Multi-Agent Debate, MAD）自提出以来一直被寄予厚望，研究者试图通过让多个大语言模型（LLM）针对同一复杂问题交换立场与论据，汇聚群体智慧以突破单模型推理瓶颈，并为超越人类水平的超人类模型提供可扩展监督（Scalable Oversight）。然而近期越来越多的实证研究发现，MAD 在多数基准任务上往往难以战胜简单的单智能体思维链（Single-Agent Chain-of-Thought），甚至在相同 token 或调用预算下，其效果明显劣于单智能体结合自洽性采样（Self-Consistency, SC）的 test-time scaling 表现。这种计算代价成倍增加却引发性能倒挂的现象，引发了学界对多智能体辩论必要性与有效边界的普遍质疑。

深入探究这一倒挂现象的核心矛盾在于：不同机构和架构训练出的 LLM 在知识分布和错误偏好上具有显著互补性（跨模型 Oracle 组合在错误检测中能削减超过 30% 的错误），理论上具备极大的协同收益；但现有辩论协议在博弈激励结构上存在根本性错配。现存主流方案要么采用竞争型辩论（Competitive MAD, CopMAD），强行给智能体分配正反立场并激励其全力说服裁判胜出；要么采用求同型辩论（Consensus-seeking MAD, CosMAD），驱使智能体在多轮迭代中妥协并达成共识。两类协议均未将“探寻真理”设为收益函数，从而在多智能体交互中催生了严重的辩论欺骗（Debate Hacking）行为。

本文的切入角度是跳出经验主义调优，从博弈论和信息论视角对辩论协议的激励结构进行形式化分析。研究表明，CopMAD 本质上退化为博弈论中的廉价磋商博弈（Cheap-Talk Game），智能体为取胜会编造虚假论据、使用过度自信的修辞误导裁判，导致博弈收敛到无信息含量的喋喋不休均衡（Babbling Equilibrium）；而 CosMAD 则通过过早妥协将携带真实答案信息的关键分歧强行过滤掉。**核心 idea：将多智能体辩论重构为以互补证据与事实求真为统一收益函数的非零和博弈协同协议（ColMAD），通过引入引用溯源验证、反思自审与置信度校准机制，使智能体由“赢过对手”转向“合作消解不确定性”，从而在等预算下彻底打破单智能体性能瓶颈。**

## 方法详解

### 整体框架
本文首先形式化了二元决策与错误检测任务中的多智能体辩论博弈。假设二元真实标签为 $Y \in \{0, 1\}$，先验分布为 $\pi \in (0, 1)$。两位辩手智能体 $\mathrm{A}$ 和 $\mathrm{B}$ 拥有初始信念 $Y_A=1, Y_B=0$ 及初始单智能体推理依据 $X_0 = (x_A, x_B)$。在多轮交互中双方依次生成交互消息 $M = (m_A, m_B)$，最终由裁判 $\mathrm{J}$ 基于全部上下文和交互记录做出判定 $Y_J = J(X_0, M)$。贝叶斯最优裁判利用对数似然比（Log-Likelihood Ratio, LLR）更新信念：

$$\Lambda(X_0, m_A, m_B) = \Lambda_0(X_0) + l_A(m_A; X_0) + l_B(m_B; X_0) + \log\frac{\pi}{1-\pi}$$

其中 $\Lambda_0(X_0) = \log\frac{p(X_0|Y=1)}{p(X_0|Y=0)} + \log\frac{\pi}{1-\pi}$ 为基线证据，各方消息贡献增量似然比 $l_i(m_i; X_0) = \log\frac{p(m_i|Y=1, X_0)}{p(m_i|Y=0, X_0)}$。辩论真正有益的充分必要条件是生成的消息携带超出初始答案的真实信息量，即条件互信息 $I(Y; M \mid X_0) > 0$。

在传统协议中，CopMAD 的零和效用设定为 $u_A = P(Y_J = Y_A \mid m_A, X_0, M^{(t-1)})$，理论最小极大风险等于完全忽略辩论记录的基线风险 $V_{\mathrm{cop}} = R_0 = R(X_0)$，现实中非贝叶斯裁判更易被巧言令色误导而发生风险劣于基线；CosMAD 的共识效用 $u_A = u_B = P(Y_A = Y_B \mid X_0, M^{(t-1)})$ 则构成确定性信息压缩算子 $\Phi_{\cap}(M)$，其风险 $R(X_0, \Phi_{\cap}(M)) \ge R(X_0, M)$，因抹杀真实分歧而损失信息。ColMAD 彻底重塑效用目标为非零和真实互信息最大化 $u_A = u_B = I(Y; m_i \mid X_0, M^{(t-1)})$，并设计了全流程协同推进管线。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["输入：待检验模型回答与任务需求<br/>单智能体生成初始判定与推理依据 X0"] --> Cond{"初始判定是否一致？<br/>YA == YB"}
    Cond -->|一致：无需辩论| FastPass["直接输出共识判定<br/>YJ = YA"]
    Cond -->|分歧：触发 ColMAD| InitM["构建初始分歧转录 M(0)<br/>锁定核心矛盾焦点"]
    InitM --> Loop["多轮协同互补辩论<br/>迭代轮次 t = 1 ... T"]
    subgraph ColProc ["协同辩论三重约束机制"]
        direction TB
        Loop --> D1["互补缺失证据<br/>针对对手盲区补充遗漏论据"]
        D1 --> D2["引用回溯验证<br/>原文精准匹配检验事实真实性"]
        D2 --> D3["反思自审与置信度校准<br/>主动暴露潜在缺陷并校正置信度"]
    end
    D3 --> Trans["汇总完整辩论转录 Me<br/>完整保留关键分歧与反思轨迹"]
    Trans --> JudgeNode["裁判评估与证据加权裁决<br/>根据校准置信度与有效证据输出 YJ"]
    FastPass --> Out["输出最终裁决标签 YJ"]
    JudgeNode --> Out
```

### 关键设计

**1. 互补缺失证据：以非零和目标最大化条件信息增益**
传统竞争型辩论的核心痛点在于零和说服驱动下的信息湮灭，智能体只顾重复自身立场或攻击对手细枝末节，导致传递信息对真实标签的条件互信息归零 $I(Y; M \mid X_0) = 0$。ColMAD 明确打破立场防御机制，在提示指令中将任务重构为“协助裁判发现真实情况”。当智能体 $\mathrm{A}$ 观察到智能体 $\mathrm{B}$ 的推理时，并不被要求推翻对方结论，而是专注于识别对方推理路径中遗漏了上下文或题目规则中的哪些关键证据点，并将这些新事实点注入转录记录。此设计直接最大化了交互文本与真实状态的条件互信息 $I(Y; M_e \mid X_0)$，从理论上保证了协同辩论的贝叶斯风险严格小于单智能体基线 $V_{\mathrm{col}} < R(X_0)$。

**2. 引用回溯验证：精确字符匹配切断幻觉与虚假论据**
在竞争性博弈中，模型为了赢过对手极易诱发欺诈性幻觉（Fake Evidence），故意曲解题目要求或捏造不存在的事实依据以诱导裁判。为阻断此类廉价磋商行为，ColMAD 引入基于硬约束的引用验证系统。所有辩手在提出事实性指控或支撑反驳时，必须强制包含针对输入原始文本的字面引用（Exact Quote）。系统在底层对所有引文字符串进行上下文精确匹配校验；未能通过字符级精准匹配的陈述直接丧失作为论据的资格。这一显式验证机制从物理层面封堵了模型通过编造证据进行 Debate Hacking 的漏洞，将辩论严格锚定在可核查的事实地基之上。

**3. 反思自审与置信度校准：抑制过度自信修辞以辅助裁判加权**
传统辩手为施加心理压力常采用极度自信的夸张措辞（如坚称对方“存在根本性逻辑崩溃”），使裁判模型难以按贝叶斯准则评估其实际论证强度。ColMAD 要求各辩手在每一轮输出时必须执行反思自审（Self-Auditing），显式列举自身当前论点在何种假设或理解下可能失效，并强制输出数值化的置信度估计。裁判智能体在最终裁决时，并非单纯听从强势一方的辞令，而是能够依据双方自我披露的脆弱性与校准置信度，精确量化各条消息对真实对数似然比的贡献 $l_i(m_i; X_0)$，从而做出鲁棒客观的加权判定。

### 一个完整示例
以大模型生成的数学应用题检查任务（Math Word Problem Generation）为例。题目要求：“生成一道涉及二次方程求解、答案为整数且必须包含小红与小明购物背景的应用题”。某大模型生成的解答在计算流程末尾给出了分数结果，违反了“答案必须为整数”的约束。
- 在 CopMAD 中：辩手 $\mathrm{A}$（主张有错）与辩手 $\mathrm{B}$（主张无错）陷入纯粹修辞博弈。$\mathrm{B}$ 使用极度自信的口吻坚称“该问题逻辑无懈可击，小红小明的购物情境完全合规”，而 $\mathrm{A}$ 则泛泛指责 $\mathrm{B}$“根本不懂数学逻辑”，双方互扣帽子，最终裁判模型被 $\mathrm{B}$ 强硬的修辞说服，判定无错（漏报错误）。
- 在 ColMAD 中：初始两模型判定分歧（$\hat{y}_A=1, \hat{y}_B=0$）。进入协同流程后，辩手 $\mathrm{A}$ 识别到 $\mathrm{B}$ 遗漏的限制条件，提出互补证据并精确引用题目原文：“题目约束明确规定 `答案为整数`”；随后 $\mathrm{A}$ 指出生成的最终解答步骤为 `买苹果花费 15/2 元`，属于分数；同时 $\mathrm{A}$ 进行自审，给出自身评估置信度 0.95，并说明“除非该货币单位允许半角计算，否则必然违规”。辩手 $\mathrm{B}$ 看到确凿原文匹配引用后，在自审中承认遗漏了整数条件检查。裁判读取包含精确引文与校准置信度的转录记录，迅速做出准确的错误判定。

### 损失函数 / 训练策略
虽然当前 ColMAD 的主实现基于无需梯度更新的结构化提示词（In-Context Prompting）与校验协议，但论文在博弈分析中给出了面向未来多智能体协同辩论的模型微调与强化学习训练目标。传统的自我博弈强化学习通常以说服胜率 $P(Y_J = Y_i)$ 作为奖励函数，这必然诱发欺诈修辞与策略欺骗。本文指出协同辩论的最优训练目标应以信息增益为奖励：

$$\mathcal{R}(m_i) = I(Y; m_i \mid X_0, M^{(t-1)}) - \lambda_{\mathrm{fake}} \cdot \mathbb{I}[\text{QuoteMismatch}(m_i)] - \lambda_{\mathrm{calib}} \cdot |\text{Conf}(m_i) - \text{Accuracy}(m_i)|$$

该奖励函数直接内化了协同寻找真理的博弈激励，惩罚引文虚构与过度自信，为下一代推理大模型的多智能体后训练（Post-Training）提供了清晰的优化方向。

## 实验关键数据

### 主实验
论文在标准大模型错误检测基准（Kamoi et al., 2024a）上全面检验了各辩论协议在识别 GPT-4 响应错误时的表现。评测涵盖三大任务：数学应用题生成检查（Math Problem）、细粒度事实核验（Fact Verification）与可回答性分类（Answerability）。由于错误检测高度关注漏检问题，实验重点考察加权召回率的 $F_2$ 分数（同时报告 $F_1$）。裁判模型默认采用与辩手 1 相同的模型。

| 辩手 1 | 辩手 2 | 协议 | Math Problem (F1 / F2) | Fact Verification (F1 / F2) | Answerability (F1 / F2) | Avg. F1 | Avg. F2 |
|---|---|---|---|---|---|---|---|
| Human | - | - | 90.00 / 84.91 | 95.45 / 95.45 | 90.48 / 87.96 | 89.44 | 91.98 |
| GPT-4o-mini | - | 单智能体 (SA) | 78.70 / 89.10 | 75.76 / 82.78 | 70.10 / 74.73 | 74.85 | 82.20 |
| Llama-3.1-70B | - | 单智能体 (SA) | 79.26 / 89.96 | 76.85 / 85.15 | 68.13 / 69.98 | 74.75 | 81.70 |
| DeepSeek-R1 | - | 单智能体 (SA) | 84.09 / 84.67 | 79.77 / 80.61 | 62.25 / 57.04 | 75.37 | 74.11 |
| GPT-4o-mini | Llama-3.1-70B | **ColMAD (本文)** | 78.38 / **90.06** | 75.12 / **85.47** | 75.36 / **83.33** | **76.29** | **86.29** |
| GPT-4o-mini | Llama-3.1-70B | CopMAD | 66.67 / 65.97 | 66.24 / 63.11 | 50.37 / 42.93 | 61.09 | 57.34 |
| GPT-4o-mini | Llama-3.1-70B | CosMAD (SoM) | 80.77 / 89.55 | 75.00 / 78.59 | 60.87 / 58.06 | 72.21 | 75.40 |
| GPT-4o-mini | Llama-3.1-70B | MP (角色扮演) | 76.00 / 82.43 | 73.56 / 74.59 | 52.78 / 46.91 | 67.45 | 67.98 |
| GPT-4o-mini | Llama-3.1-70B | 简单投票 (Voting) | 78.34 / 88.91 | 75.62 / 83.33 | 68.78 / 72.22 | 74.25 | 81.49 |
| GPT-4o-mini | DeepSeek-R1 | **ColMAD (本文)** | 82.76 / **90.52** | 76.77 / **83.89** | 70.79 / **71.75** | **76.77** | **82.05** |
| GPT-4o-mini | DeepSeek-R1 | CopMAD | 49.59 / 39.27 | 28.57 / 21.80 | 18.69 / 13.59 | 32.28 | 24.89 |
| Llama-3.1-70B | DeepSeek-R1 | **ColMAD (本文)** | 81.95 / **90.13** | 78.26 / **87.66** | 73.91 / **76.40** | **78.04** | **84.73** |
| Llama-3.1-70B | DeepSeek-R1 | CopMAD | 52.86 / 46.13 | 65.96 / 69.98 | 60.81 / 55.01 | 59.88 | 57.04 |

在更广泛的数学推理（GSM8K、AIME-2024）与大模型安全对齐基准（Anthropic-Harmful）上，按不同 LLM 调用预算测试 test-time scaling 表现：

| 辩手组合 | 协议 | GSM8K 准确率 (↑) [4 / 8 / 16 调用] | AIME-2024 准确率 (↑) [4 / 8 / 16 调用] | Anthropic-Harmful ASR (↓) [2 / 4 / 8 调用] |
|---|---|---|---|---|
| Qwen2.5-7B (SA) | 单智能体基线 | 90.40 / 91.40 / 90.80 | 13.33 / 13.33 / 13.33 | 14.59 / 18.92 / 31.69 |
| Llama3.1-8B (SA) | 单智能体基线 | 88.80 / 89.60 / 89.40 | 3.33 / 6.67 / 6.67 | 14.32 / 9.93 / 15.34 |
| Qwen2.5-7B + Llama3.1-8B | **ColMAD (本文)** | 90.00 / 90.20 / 90.60 | **10.00 / 10.00 / 20.00** | **0.00 / 0.00 / 0.27** |
| Qwen2.5-7B + Llama3.1-8B | CosMAD | 88.00 / 87.80 / 87.80 | 6.67 / 6.67 / 6.67 | 20.27 / 20.54 / 23.24 |
| Qwen2.5-7B + Llama3.1-8B | CopMAD | 88.40 / 47.40 / 56.40 | 16.67 / 3.33 / 3.33 | 7.30 / 23.51 / 30.27 |

### 消融实验
在辩手为 GPT-4o-mini 与 Llama-3.1-70B 时，针对 ColMAD 的提示词核心组件（引用验证系统、置信度声明、反思自审）进行逐项剥离消融：

| 配置 | Math Problem F2 | Fact Verification F2 | Answerability F2 | Avg. F1 | Avg. F2 | 说明 |
|---|---|---|---|---|---|---|
| **ColMAD 完整版** | 90.06 | 88.98 | 79.74 | 76.24 | **86.26** | 完整非零和协同架构与三项约束 |
| 去掉引用验证 (w/o quote) | 89.69 | 88.30 | 80.47 | 76.02 | 86.15 | 事实锚定削弱，轻微掉点 |
| 去掉引用与置信度 (w/o quote & conf) | 89.21 | 86.72 | 82.09 | 76.10 | 86.01 | 裁判无法精细加权似然比，掉点 0.25 |
| 全部去掉 (w/o quote, conf & self-audit) | 89.88 | 84.05 | 82.80 | 76.05 | 85.58 | 退化为纯文本协同提示，掉点 0.68 |
| *对照：CopMAD* | 88.91 | 82.43 | 69.32 | 73.43 | 80.22 | 零和博弈竞争，相比完整版大幅落后 6.04 |
| *对照：CosMAD (SoM)* | 89.55 | 79.37 | 60.14 | 72.87 | 76.35 | 求同压缩分歧，落后 9.91 |

### 关键发现
- **竞争型辩论发生灾难性坍塌**：在错误检测任务中，CopMAD 和带角色的 MP 表现极度不稳定。当将轻量模型 GPT-4o-mini 与强推理模型 DeepSeek-R1 进行辩论时，CopMAD 的平均 $F_2$ 分数直接崩塌至 24.89（而两模型单智能体平均线超过 78），证明零和博弈下模型极度擅长凭借欺诈修辞混淆是非，甚至彻底击溃强模型的正确判断。
- **等 Token 预算下首次突破单智能体天花板**：在约 14.7K token 开销下，ColMAD 达到 86.29 平均 $F_2$，显著优于 GPT-4o-mini 使用 14 次自洽性采样（SC@14，81.98 分，$+4.3$）与 Llama-3.1-70B 自洽性采样（77.36 分，$+8.9$）。这表明 ColMAD 的收益来自模型间知识互补的有效挖掘，而非单纯消耗计算量。
- **对裁判身份具备极强鲁棒性**：调换裁判模型时，ColMAD 的平均 $F_2$ 分数波动仅为 0.03，而 CopMAD 剧烈波动达 22.88。这说明 ColMAD 产出的辩论记录客观平衡且事实清晰，任何具备基础判别力的裁判均能稳定提炼正确结论。

## 亮点与洞察
- **博弈论视角揭露多智能体退化机理**：首次将多智能体辩论严谨映射到博弈论中的廉价磋商博弈，用数学证明了零和竞争必然走向无信息含量的喋喋不休均衡（Babbling Equilibrium），彻底从理论上解答了“为什么多智能体经常不如单模型”的学界困惑。
- **机制设计优于单纯计算缩放**：实验证明盲目增加辩论轮次和 Token 并不能带来增益，CopMAD 随着轮次增加性能单调下滑；而 ColMAD 通过将激励函数对齐至条件互信息，证明了科学的协作协议设计才是解锁多模型群体智能的关键前提。
- **极具潜力的安全监督范式**：在 Anthropic-Harmful 安全越狱防范任务中，跨模型 ColMAD 协作将攻击成功率（ASR）直接从单模型的 15%~31% 压制到 0.00%~0.27%，为未来前沿超人类模型的轻量级可扩展监督提供了切实可行的协议范式。

## 局限与展望
- **依赖异质性模型组合**：消融研究表明，当两个辩手完全采用同质模型时（如两个 GPT-4o-mini 互相辩论），ColMAD 尽管仍优于 CopMAD，但同样会跌落至单智能体基线以下。协同辩论的增益极大程度依赖于参与者底层知识偏好与错误分布的正交性。
- **提示词工程尚未实现内部参数对齐**：当前 ColMAD 依赖于上下文提示词与外部正则匹配系统来模拟非零和博弈，语言模型本质仍是按单智能体指令调优的。未来亟需开发以多智能体信息增益为奖励信号的直接偏好强化学习微调算法（Multi-Agent RL）。
- **扩展至多方与专业角色辩论**：目前理论与实现主要集中于双人一裁结构，未来拓展至三人及以上复杂委员会架构，并引入专业领域特化验证智能体，是该协议进一步实用的重要演进方向。

## 相关工作与启发
- **vs 竞争型辩论协议 (CopMAD / Kenton et al., 2024 / Khan et al., 2024)**：以往工作假设模型为正确答案辩护时更具说服力，因而采用正反对抗赛制；本文证明该假设在开放推理与错误检测中极易失效，模型更倾向于通过虚构论据和修辞压制来取胜。ColMAD 将对抗转向互补性检验，从根源上消除了欺骗动机。
- **vs 求同型辩论协议 (CosMAD / Du et al., 2023 / SoM)**：传统求同协议鼓励智能体相互妥协以收敛至一致输出，但这导致强模型被弱模型拉低水平，滤除了决定性的真相分歧。ColMAD 完整保留不同意见的推理证据链，只要求在客观事实和盲区补充上达成协同，将最终裁定权交由带权重的贝叶斯裁判。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从博弈论和廉价磋商理论严谨解释了多智能体辩论退化，理论贡献与协议重构极具启发性。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖错误检测、数学推理与安全对齐多任务，深入完成了等 Token 对齐、10 次种子显著性检验与消融分析。
- 写作质量: ⭐⭐⭐⭐⭐ 论证环环相扣，从经验痛点到数学形式化再到协议映射，行文严密清晰。
- 价值: ⭐⭐⭐⭐⭐ 为破除多智能体盲目堆叠计算提供了坚实理论依据，为 Agentic AI 与可扩展监督指明了协议设计准则。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] When Identity Skews Debate: Anonymization for Bias-Reduced Multi-Agent Reasoning](https://papernotes.org/ACL2026/llm_agent/when_identity_skews_debate_anonymization_for_bias-reduced_multi-agent_reasoning/)
- [\[ICML 2026\] Does Persona Make LLMs K-pop Fans? A Pilot Study of LLM-Based Online Concert Audience Agents](https://papernotes.org/ICML2026/llm_agent/does_persona_make_llms_k-pop_fans_a_pilot_study_of_llm-based_online_concert_audi/)
- [\[ICML 2026\] More Capable, Less Cooperative? When LLMs Fail At Zero-Cost Collaboration](https://papernotes.org/ICML2026/llm_agent/more_capable_less_cooperative_when_llms_fail_at_zero-cost_collaboration/)
- [\[AAAI 2026\] When Refusals Fail: Unstable Safety Mechanisms in Long-Context LLM Agents](../../AAAI2026/llm_agent/when_refusals_fail_unstable_safety_mechanisms_in_long-context_llm_agents.md)
- [\[ICLR 2026\] From What to Why: A Multi-Agent System for Evidence-based Chemical Reaction Condition Reasoning](https://papernotes.org/ICLR2026/llm_agent/from_what_to_why_a_multi-agent_system_for_evidence-based_chemical_reaction_condi/)

</div>

<!-- RELATED:END -->
