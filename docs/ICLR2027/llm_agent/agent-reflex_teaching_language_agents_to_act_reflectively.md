---
title: >-
  [论文解读] Agent-Reflex: Teaching Language Agents to Act Reflectively
description: >-
  [ICLR 2027][LLM Agent][智能体反思学习] 本文提出三阶段反思训练框架 Agent-Reflex，通过真实错误驱动的环境反思元技能挖掘（RSD）、三类可验证反思监督微调（ReSFT）以及融合噪声交互 RL 与置信度加权在策略蒸馏的 ORPO，将环境级恢复知识内化进智能体策略，在 5 个长程工具使用基准上取得 58.6 均分并在 AgentNoiseBench 达到 29.1。
tags:
  - "ICLR 2027"
  - "LLM Agent"
  - "智能体反思学习"
  - "噪声工具交互"
  - "环境合成"
  - "在策略蒸馏"
  - "强化学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_agent/agent-reflex_teaching_language_agents_to_act_reflectively/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_agent/agent-reflex_teaching_language_agents_to_act_reflectively/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Agent-Reflex: Teaching Language Agents to Act Reflectively

**会议**: ICLR 2027  
**arXiv**: [2610.17953](https://arxiv.org/abs/2610.17953)  
**OpenReview**: [https://openreview.net/forum?id=pIJ0FMoWhq](https://openreview.net/forum?id=pIJ0FMoWhq)  
**代码**: [https://github.com/RUC-NLPIR/Agent-Reflex](https://github.com/RUC-NLPIR/Agent-Reflex)  
**领域**: LLM Agent  
**关键词**: 智能体反思学习、噪声工具交互、环境合成、在策略蒸馏、强化学习  
**网页版**: [https://papernotes.org/ICLR2027/llm_agent/agent-reflex_teaching_language_agents_to_act_reflectively/](https://papernotes.org/ICLR2027/llm_agent/agent-reflex_teaching_language_agents_to_act_reflectively/)  

## 一句话总结
本文提出三阶段反思训练框架 Agent-Reflex，通过真实错误驱动的环境反思元技能挖掘（RSD）、三类可验证反思监督微调（ReSFT）以及融合噪声交互 RL 与置信度加权在策略蒸馏的 ORPO，将环境级恢复知识内化进智能体策略，在 5 个长程工具使用基准上取得 58.6 均分并在 AgentNoiseBench 达到 29.1。

## 研究背景与动机
大语言模型正从单轮对话转向需要长程规划与多步工具调用的交互式智能体，近年来通过合成大规模可执行环境（如 EnvScaler、ScaleEnv、Agent-World）已显著提升了智能体的交互覆盖度与域外泛化能力。然而，现有训练范式仍建立在一个理想化假设之上：工具接口总是返回稳定、干净的观测，用户也几乎不在执行中途纠偏。在真实部署中，MCP 工具服务频繁出现超时、鉴权失败、参数校验错误或“格式合法但内容误导”的脏返回；同时，用户会在智能体偏离意图时随时打断并给出纠偏指令甚至含糊、冲突的反馈。如图 1 所示，即便是 GPT-5.2 与 Claude-4.5-Sonnet 等前沿模型，在工具噪声和用户噪声下成功率也会大幅下滑。

现有反思学习方法难以弥补这种落差，核心矛盾在于**纠偏信号的来源与可复用性受限**。推理时反思方法（如 Reflexion、ExpeL）不更新参数，依赖同一个失败策略自我批评；当工具返回格式正确但语义有误时，上下文里缺乏反驳原计划的依据，模型往往只是换个说法重复错误。训练时反思方法（如 Agent-R、ReflectRL、LoongReflect）虽然把修复动作写进了轨迹监督，但每次修复都绑定在单条轨迹上，无法沉淀为跨任务复用的环境级诊断规则；而 NoisyAgent 等噪声增强 RL 仅提供轨迹级标量回报，只能告诉模型“带噪任务更难”，却无法在长程多步交互中指出究竟是哪一步调用出错、该按什么策略恢复。

本文的切入角度是把“反思”建模为一种可离线挖掘、按环境索引、最终内化到参数中的**可学习元技能（meta-skill）**，让部署期无需外挂反思器或技能提示即可主动察觉异常并恢复。**核心 idea：先在注入真实工具错误的可执行环境中，通过跨模型成败轨迹对比挖掘环境级反思元技能库（RSD）；再用状态回滚构造局部自省、全局重规划与用户纠偏三类可验证反思数据进行监督微调（ReSFT）；最后用 ORPO 将噪声环境下的结果级 Agent RL 与以元技能为特权教师的 token 级在策略蒸馏（OPD）联合优化，使智能体在推理时零额外提示地展现主动反思能力。**

## 方法详解
Agent-Reflex 将环境执行失败逐步转化为策略内化的反思能力，整体分为环境反思技能发现（RSD）、反思监督微调（ReSFT）和在策略反思策略优化（ORPO）三个串联阶段。所有训练轨迹与最终策略均基于同一基座模型 Qwen3-8B，强模型仅作为离线分析器用于错误归因与技能提炼，且所有特权技能提示在存储 SFT 样本及最终推理时均被剥离。

### 整体框架
阶段 1（RSD）围绕 557 个真实高频 MCP 服务主题构建带数据库和可验证任务的执行环境，按真实错误日志归纳的 8 类故障注入噪声，用多模型智能体池采样并配对同任务的成败轨迹，离线提炼出 1,170 条按环境索引的结构化反思元技能。阶段 2（ReSFT）基于该技能库和基座策略，利用环境状态快照回滚生成局部自省（SR）、全局技能恢复（KR）与用户中心反思（UR）三类经验证器过滤的轨迹，剥离特权技能后混合正确轨迹做监督微调。阶段 3（ORPO）在 EnvScaler 的 2.5K RL 任务池上混合干净与带噪轨迹做分组相对奖励 RL，同时将同一环境对应的元技能拼入上下文，由当前策略自身作为特权教师对相同动作 token 重新打分，以置信度加权的在策略蒸馏提供密集的 token 级反思梯度。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["557 个 MCP 服务主题 +<br/>9 个基准的真实错误日志"] --> B["环境反思技能发现 RSD<br/>可执行环境 + 8 类错误注入<br/>多模型成败对比 → 1,170 条元技能"]
    B --> C["反思监督微调 ReSFT<br/>SR 局部修复 / KR 全局重规划 / UR 用户纠偏<br/>验证器过滤并剥离技能提示"]
    C --> D["在策略反思优化 ORPO<br/>混合干净/带噪轨迹做分组 RL<br/>+ 技能特权教师同 token 置信度加权 OPD"]
    D --> E["部署期策略 Agent-Reflex-8B<br/>无技能提示，主动反思与恢复"]
```

### 关键设计

**1. 环境反思技能发现（RSD）：从真实错误与跨模型成败对比中提炼可复用元技能**

现有合成环境大多假设工具返回干净，导致模型在训练阶段见不到真实故障形态，单靠单一模型重复采样又容易困在同质化推理模式里。为此，作者先在 9 个公开智能体基准（包括 MCP-Atlas、$\tau^3$-Bench、Workspace-Bench 等）上重放并收集了 177,700 次工具返回，从其中 24,510 条错误返回里归纳出 8 类可操作的故障家族（服务/网关不可用占 33.6%、鉴权/权限 17.9%、超时 14.7%、资源缺失 10.5%、参数校验 10.2%、通用执行异常 8.3%、限流 4.5%、网络连接 0.3%）。在基于 Smithery 557 个高频 MCP 服务器构建的数据库驱动可执行环境（每环境 60 个可验证任务）中，每次工具返回以概率 $p_{\mathrm{inj}}=0.2$ 独立替换为兼容该工具的故障返回，并在 8 类故障间均匀采样以保证罕见故障也能被充分学习。

随后，作者用一个覆盖 5 个模型家族、参数从 4B 到 284B 的 9 模型池（Qwen3 系列、Llama-3.1-8B、Gemma-4-31B、GPT-OSS-120B、DeepSeek-V4-Flash）在相同预算下采样轨迹，由分析模型 DeepSeek-V4-Flash 与环境验证器联合判定成败，并精确定位失败轨迹的首个出错轮次及其前的环境状态快照。通过在同任务下配对成功与失败轨迹（每环境至少覆盖 5 个不同任务），分析器把高频坏模式抽象成结构化的环境元技能记录（包含可见历史触发条件、支持/反驳证据、故障家族诊断、恢复模板以及可逆性与部分副作用标记），共形成 1,170 条离线技能。这种按环境索引的结构化技能既独立于单条轨迹，又可直接跨该环境内的不同任务复用。

**2. 反思监督微调（ReSFT）：用状态回滚构造局部修复、全局重规划与用户纠偏三类互补监督**

有了离线技能库后，直接把技能文本拼在推理提示里会带来部署依赖且无法真正改变策略参数。ReSFT 全部使用待训练基座 Qwen3-8B 自身做续写采样，利用环境可回滚特性构造三种层次的反思数据，且仅保留通过环境验证器的样本（与基座自身正确轨迹合并共 54K 条）：第一是**自省采样（SR）**，将环境恢复到失败轨迹首个出错轮次前的状态快照，把匹配技能拼在部署可见历史后让模型续写诊断与局部修复，落盘时删除技能文本；第二是**技能恢复采样（KR）**，针对初始规划就偏航的失败，直接把环境重置到初始状态，用任务描述加技能重新规划并完成任务，同样在存储时剥离技能；第三是**用户中心反思采样（UR）**，使用用户模拟器（GPT-4.1）把技能改写成自然语言用户纠偏消息（刻意覆盖直接纠正、部分提示、含糊表达甚至错误建议），插入出错轮次后让模型续写，落盘时保留部署可见的用户消息而剥离技能本身。

这种“采样时给特权、存储时剥特权”的设计把显式规则内化为隐式策略直觉，同时通过三类数据分别覆盖中途止损、从头重规划与听懂用户纠偏（且不盲从错误建议）三种互补行为。因为所有训练轨迹均由 Qwen3-8B 自行生成而非强模型蒸馏，策略分布与后续 RL 阶段天然对齐。

**3. 在策略反思策略优化（ORPO）：将混合噪声结果级 RL 与技能引导的置信度加权在策略蒸馏结合**

SFT 属于离线初始化，面对策略自己在在线交互中产生的长程偏移，纯结果级 RL（如 GRPO）只给整条轨迹一个稀疏标量回报，难以把功过精确归因到触发反思的关键 token。ORPO 直接复用 EnvScaler 的 2.5K RL 任务池（其覆盖的 100+ 环境已包含在 RSD 的 557 个环境内，可通过规范环境 ID 直接查表加载对应元技能，无需检索或任务重叠）。每次更新为同一任务采样 $G=8$ 条不带技能提示的在策略轨迹，其中比例 $\nu=0.25$ 运行在带噪环境中、其余在干净环境中，并在整个混合组内统一做奖励均值方差归一化计算优势 $\widehat{A}_{q,i}$，既让真实故障留在策略分布内，又避免干净与带噪轨迹各自形成人为对比。

为了补足 token 级密集监督，ORPO 利用当前策略自身在拼入环境元技能后的上下文下，对已采样的同一批动作 token 做一次无梯度前向重打分，记普通上下文对数概率为 $\ell^{\theta}_{q,i,t,k}$、技能上下文对数概率为 $\ell^{\mathrm{skill}}_{q,i,t,k}$，并沿用 SEED 的置信度加权机制计算技能诱导偏移与软权重：

$$\Delta_{q,i,t,k}=\operatorname{sg}\bigl[\ell^{\mathrm{skill}}_{q,i,t,k}-\ell^{\theta}_{q,i,t,k}\bigr],\qquad \gamma_{q,i,t,k}=\operatorname{sigmoid}\bigl(\beta_{\mathrm{opd}}\Delta_{q,i,t,k}\bigr)$$

$$\mathcal{L}_{\mathrm{OPD}}(\theta)=\mathbb{E}_{q,i,t,k}\Bigl[\chi_{q,i,t,k}\,\gamma_{q,i,t,k}\bigl(\operatorname{sg}[\ell^{\mathrm{skill}}_{q,i,t,k}]-\ell^{\theta}_{q,i,t,k}\bigr)\Bigr]$$

其中 $\chi_{q,i,t,k}\in\{0,1\}$ 屏蔽工具返回与用户消息，仅对智能体生成的 token 计算梯度；$\operatorname{sg}[\cdot]$ 阻断教师分支梯度。软权重 $\gamma\in(0,1)$ 会放大技能明显认可的反思/纠偏 token 的梯度、压低技能中性或负向偏移的 token，使额外开销仅是一次前向传播而非二次环境交互，同时显著稳定 RL 训练。

### 损失函数 / 训练策略
ReSFT 阶段采用标准的自回归负对数似然损失，仅在智能体生成 token 上回传梯度，在 LLaMA-Factory 上基于 Qwen3-8B 完成冷启动。ORPO 阶段基于 VERL 框架从 ReSFT 检查点继续训练，保持技能库与参考策略冻结，总目标将带 KL 正则的裁剪式分组 RL 损失与反思 OPD 损失线性相加：

$$\mathcal{L}_{\mathrm{ORPO}}=\mathcal{L}_{\mathrm{RL}}+\lambda_{\mathrm{opd}}\mathcal{L}_{\mathrm{OPD}}$$

超参数方面，噪声注入概率 $p_{\mathrm{inj}}=0.2$，RL 每组轨迹数 $G=8$，组内带噪轨迹比例 $\nu=0.25$（作者对 $\nu$ 做了消融并发现性能在测试区间内整体稳定），OPD 相关超参遵循 SEED 默认配置以保证与 RL 基线公平对比。

## 实验关键数据

### 主实验
所有 7B–8B 对比方法均统一从 Qwen3-8B 基座出发并在标准 MCP 协议下按各基准官方指标评测（三次独立运行均值）。下表汇总 5 个长程工具使用基准及域外噪声交互基准 AgentNoiseBench 的核心成绩：

| 方法 | VitaBench | $\tau^2$-Bench | BFCL V4 | ACEBench | ToolSandbox | 5 基准 Overall | ANB-$\tau^2$ | ANB-Vita | ANB Overall |
|------|-----------|----------------|---------|----------|-------------|----------------|--------------|----------|-------------|
| GPT-5.2（参考） | 37.7 | 80.0 | 62.9 | 68.0 | 73.3 | 64.4 | 66.5 | 45.0 | 55.8 |
| Qwen3-235B-A22B（参考） | 26.8 | 58.5 | 48.0 | 78.0 | 77.1 | 57.7 | – | – | – |
| Qwen3-8B（基座） | 11.4 | 26.2 | 40.4 | 54.0 | 69.1 | 40.2 | 20.2 | 4.4 | 12.3 |
| Reflexion-8B | 6.8 | 34.5 | 42.7 | 64.0 | 75.4 | 44.7 | 23.3 | 4.0 | 13.7 |
| ExpeL-8B | 7.3 | 33.6 | 41.7 | 44.0 | 63.0 | 37.9 | – | – | – |
| Agent-R-8B* | 7.3 | 30.6 | 38.7 | 50.0 | 73.7 | 40.1 | 20.0 | 2.4 | 11.2 |
| NoisyAgent-8B | 15.3* | 42.8* | 35.6* | 52.0* | 71.5* | 43.4* | 37.6 | 14.2 | 25.9 |
| EnvACE-8B* | 16.0 | 36.7 | 46.0 | 48.0 | 71.6 | 43.7 | – | – | – |
| EnvScaler-8B | 15.8 | 37.9 | 47.6 | 72.5 | 80.5 | 50.9 | 27.1 | 9.3 | 18.2 |
| Agent-World-8B* | 14.5 | 54.6 | 51.4 | 72.0 | 75.6 | 53.6 | – | – | – |
| **Agent-Reflex-8B（本文）** | **17.5** | **62.1** | **52.9** | **78.0** | **82.5** | **58.6** | **45.9** | **12.3** | **29.1** |

注：带 `*` 为因原论文未开源检查点或未报告对应基准而按原设定本地复现的结果；ANB 为 AgentNoiseBench 的 Stability-Gated Success 指标（Clean 仅作参考，此处报告 Tool Noise 与 User Noise 的官方均值）。

### 消融实验
在 AgentNoiseBench 两个环境上逐项移除各模块的结果如下：

| 配置 | ANB-$\tau^2$ | ANB-Vita | 说明 |
|------|--------------|----------|------|
| Agent-Reflex（完整模型） | 45.9 | 12.3 | 完整三阶段框架 |
| w/o SR（去自省采样） | 41.3 | 8.9 | 掉点最大（-4.6 / -3.4），局部故障察觉与修复是反思基础 |
| w/o KR（去技能恢复） | 42.4 | 10.2 | 次大掉点（-3.5 / -2.1），全局重规划对初始偏航关键 |
| w/o UR（去用户纠偏） | 43.0 | 10.9 | 掉点（-2.9 / -1.4），影响应对用户侧噪声与意图修正 |
| w/o OPD（去在策略蒸馏） | 43.7 | 9.5 | 保留技能库但去掉 token 级 OPD 明显退化 |
| w/o weight（去置信度加权） | 44.5 | 10.4 | 仅去掉软权重 $\gamma$ 也会带来稳定下降 |

### 关键发现
- **8B 参数越级打平/超过 235B 大模型**：Agent-Reflex-8B 在 5 个长程工具使用基准上取得 58.6 均分，不仅比强环境合成基线 EnvScaler-8B（50.9）和 Agent-World-8B（53.6）高出 7.7 和 5.0 个点，也超过了开源 MoE 大模型 Qwen3-235B-A22B（57.7）；在 ACEBench 上步级准确率与基线同为 85.0%，主要增益来自多轮交互的轮级准确率（73.3% vs 63.3%）。
- **推理时反思在长程任务上会负优化**：Reflexion-8B（6.8）与 ExpeL-8B（7.3）在最长程的 VitaBench 上均低于未训练的 Qwen3-8B 基座（11.4），印证了同策略自评在面对“格式合法但内容错误”的工具返回时容易强化错误假设。
- **细粒度噪声归因证明“真修复”而非“碰运气”**：在 AgentNoiseBench 的 13 个细分子轴（7 工具侧 + 6 用户侧）上，Agent-Reflex 在所有轴上均领先，且在**误导性诱饵（misleading lure）**、**信息不完整（incomplete information）**两类“无报错码但载荷有坑”的工具噪声以及用户侧**认知过载（cognitive overload）**上显著超越 EnvScaler-8B；整体轨迹脱轨率从基座的 56.1% 和 EnvScaler-8B 的 44.8% 降至 28.5%。
- **ORPO 兼顾效果与训练稳定性**：在相同 2.5K 任务池与 100 步 RL 预算下，ORPO 稳定优于 GRPO、DAPO、REINFORCE++、NoisyAgent RL 以及同样带 OPD 的 SEED，且在 GRPO 与 SEED 奖励趋平后仍持续上升，说明环境级真实故障元技能比在线自估经验更具迁移性。

## 亮点与洞察
- **把反思从“单条轨迹事后重写”提升为“环境级可复用元技能”**：以往反思训练要么依赖测试时自省、要么逐条轨迹重写修复样本，知识无法跨任务沉淀。本文通过跨 9 模型池的成败对比按环境归纳结构化技能卡，一次挖掘即可同时服务 ReSFT 采样与 ORPO 蒸馏，且可直接迁移到同环境下的全新 RL 任务。
- **“训练给特权、存储与推理去特权”的零开销内化范式**：无论是在 ReSFT 中采样后剥离技能文本，还是在 ORPO 中把技能卡放入无梯度的同策略教师分支做同 token 重打分，都只用一次前向传播就换来了密集的 token 级反思梯度，推理时不需要外挂反思模型或额外提示上下文。
- **面向真实生产环境的错误分类学与不盲从用户纠偏设计**：8 类故障并非拍脑袋构造，而是从 9 个基准的 24,510 条真实错误中统计归纳并均匀采样注入；UR 模拟器还刻意掺入错误建议，促使智能体基于工具证据做理性重规划而非机械服从用户。

## 局限与展望
- **离线技能库难以自动适应环境演进**：作者指出技能库是从固定快照离线挖掘的，当外部 MCP 服务接口、业务逻辑或错误模式变化时，需要定期重挖或轻量增量维护；而在线更新若环境多样性不足又容易过拟合局部故障。
- **错误分类仍局限于文本表面形态**：当前 8 类工具故障主要基于返回文本和状态码，尚未覆盖延迟抖动、并发竞争、部分写入等时序或系统级故障信号。
- **跨规模迁移与强模型依赖仍有待验证**：实验主体围绕 Qwen3-8B 展开，虽然所有训练轨迹都来自 8B 模型本身，但环境构建（GPT-OSS-120B）、错误归因与技能提炼（DeepSeek-V4-Flash）及用户模拟（GPT-4.1）仍依赖强模型；技能库能否直接迁移到更大/更小模型或跨环境组合使用也值得进一步探索。

## 相关工作与启发
- **vs Reflexion / ExpeL**：前者在推理时通过口头自省或经验检索辅助决策、不更新权重，易受同策略盲区限制；Agent-Reflex 将经过验证器检验的恢复行为内化进策略参数，推理零额外提示开销，在长程和噪声场景优势显著。
- **vs Agent-R / LoongReflect**：两者都在训练阶段引入修复轨迹或事后特权上下文，但修复绑定于单条 episode；Agent-Reflex 以环境为粒度沉淀跨模型成败对比元技能，能在不重叠任务间复用，降低逐轨迹构造纠偏数据的成本。
- **vs EnvScaler / Agent-World**：两者聚焦扩展干净可执行环境的规模与任务覆盖度；Agent-Reflex 复用并承接这一可执行环境底座，专门攻克环境内部“失败如何转化为密集恢复监督”的空白，证明反思监督与环境扩展具有强互补性。
- **vs SEED / NoisyAgent**：SEED 提供了同动作置信度加权 OPD 估计器，NoisyAgent 在 RL 中混合带噪交互但仅靠标量回报；ORPO 结合混合噪声 RL 并把 SEED 的特权槽替换为真实故障挖掘出的环境元技能卡，在相同 RL 预算下取得更优收敛与泛化。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将反思抽象为跨模型成败对比挖掘的环境级元技能，并贯通 ReSFT 与置信度加权 ORPO 的三阶段内化范式清晰且有差异化。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 5 个长程工具基准与域外 AgentNoiseBench、多类基线（含 5 种 RL 算法）及 13 轴细粒度噪声归因与完整消融。
- 写作质量: ⭐⭐⭐⭐☆ 问题定义、三阶段公式与工程细节（包括防污染与公平对比控制）交代严谨清晰，附录详实。
- 价值: ⭐⭐⭐⭐☆ 直击真实 MCP 工具噪声与用户中途纠偏痛点，开源数据、技能库与权重对构建鲁棒实用智能体具有高参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Co-Evolving Acting and Forecasting for Language Agents](co-evolving_acting_and_forecasting_for_language_agents.md)
- [\[ICLR 2027\] Context Language Models](context_language_models.md)
- [\[ACL 2026\] Don't Click That: Teaching Web Agents to Resist Deceptive Interfaces](../../ACL2026/llm_agent/dont_click_that_teaching_web_agents_to_resist_deceptive_interfaces.md)
- [\[AAAI 2026\] Cook and Clean Together: Teaching Embodied Agents for Parallel Task Execution](../../AAAI2026/llm_agent/cook_and_clean_together_teaching_embodied_agents_for_paralle.md)
- [\[ICLR 2027\] From Fixed Keys to Readable Schemas: Small Language Models for Vehicle Agent Function Calls](from_fixed_keys_to_readable_schemas_small_language_models_for_vehicle_agent_func.md)

</div>

<!-- RELATED:END -->
