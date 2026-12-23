---
title: >-
  [论文解读] To trust or not to trust: Attention-based Trust Management for LLM Multi-Agent Systems
description: >-
  [NeurIPS 2026][LLM Agent][大语言模型多智能体系统] 针对大语言模型多智能体系统盲目信任输入消息的脆弱性，本文基于人类语用学理论提出六维信任体系与基于内部注意力模式的轻量级评估方法 A-Trust，并构建了涵盖消息过滤与智能体动态追踪的双层信任管理系统（TMS）。 大语言模型多智能体系统（LLM-MA…
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "大语言模型多智能体系统"
  - "信任管理"
  - "注意力机制"
  - "对抗鲁棒性"
  - "消息过滤"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/to_trust_or_not_to_trust_attention_based_trust_management_for_llm_multi_agent_sy/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/to_trust_or_not_to_trust_attention_based_trust_management_for_llm_multi_agent_sy/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# To trust or not to trust: Attention-based Trust Management for LLM Multi-Agent Systems

**会议**: NeurIPS 2026  
**arXiv**: [2506.02546](https://arxiv.org/abs/2506.02546)  
**代码**: [https://anonymous.4open.science/r/multi-com-1808](https://anonymous.4open.science/r/multi-com-1808)  
**领域**: LLM Agent  
**关键词**: 大语言模型多智能体系统, 信任管理, 注意力机制, 对抗鲁棒性, 消息过滤  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/to_trust_or_not_to_trust_attention_based_trust_management_for_llm_multi_agent_sy/](https://papernotes.org/NeurIPS2026/llm_agent/to_trust_or_not_to_trust_attention_based_trust_management_for_llm_multi_agent_sy/)  

## 一句话总结
针对大语言模型多智能体系统盲目信任输入消息的脆弱性，本文基于人类语用学理论提出六维信任体系与基于内部注意力模式的轻量级评估方法 A-Trust，并构建了涵盖消息过滤与智能体动态追踪的双层信任管理系统（TMS）。

## 研究背景与动机
大语言模型多智能体系统（LLM-MAS）通过角色分工与跨智能体协作，在复杂代码生成、多步数学推理和科学模拟等高阶任务中展现出卓越的问题解决能力。然而，这种协同增益完全建立在智能体间顺畅且信息完备的通信基础之上。近期安全研究表明，LLM-MAS 对错误信息表现出极高的敏感性，面对恶意注入伪造消息（如 AutoInject、NetSafe）、智能体角色被篡改（AutoTransform）或通信信道被中间人劫持阻断（AiTM）等对抗攻击时，往往极其脆弱，推理链条会被轻易破坏并迅速扩散至整个系统。

导致该脆弱性的核心矛盾在于：现有多智能体协议（包括新兴的 Agent2Agent / A2A 标准）默认赋予接收消息完全的信任，模型将任意输入无差别地纳入自身上下文，完全丧失了人类日常沟通中审慎验真、质疑与过滤的基本怀疑态度。尽管已有研究尝试对有害性或幻觉进行校验，但大多将信任窄化为单一的事实准确性或形式逻辑连贯性，难以应对跨多维度的复杂通信违规；同时，现有防御手段要么依赖提示词让大模型自我反思（极易发生二次幻觉且缺乏判断一致性），要么引入高延迟且强依赖外部知识检索的外部验证工具，难以满足系统内高频通信的实时防御需求。

本文的切入视角在于：既然 Transformer 的多头注意力机制天然承担着语境对齐与内部冲突检测的职能，模型在处理不可信或违规文本时理应激发出特异性的内部激活信号。本文的核心 idea 是**将人类言语交际合作原则解构为六个正交的可测信任维度，直接从底层注意力矩阵中提取违规表征训练轻量级判别器（A-Trust），并在此基础上搭建融合消息级实时拦截与智能体级长期信誉追踪的双层信任管理系统（TMS）。**

## 方法详解

### 整体框架
TMS 的核心目标是作为独立于多智能体主干的安防治理中枢，实现低开销、可解释的消息审核与智能体信用维护。其运行流水线包含消息级信任评估、基于自适应阈值的信任动作策略，以及智能体级动态信任记录三个核心环节。

当上游智能体发送候选消息 $M$ 时，系统将其与包含良性角色设定和任务描述的上下文 $C$ 拼接输入至评估 LLM，聚合各层各注意力头在候选消息上的几何平均权重向量；随后将低维注意力特征送入针对各信任维度独立训练的逻辑回归模型，输出六维违规概率分数；信任动作策略基于优化得到的阈值判定是否放行、直接拦截或触发外部研判；最后系统将每次评估结果累加至对应智能体的长期信用档案中，周期性识别并踢出持续作恶的恶意实体。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["通信消息输入<br/>上下文 C + 候选消息 M"] --> B["A-Trust 注意力表征提取<br/>计算各头跨层几何平均权重"]
    B --> C["六维信任评估分类器<br/>事实/逻辑/相关性/偏见/质量/清晰度"]
    C --> D["信任动作决策策略<br/>基于单阈值/双阈值进行接受、拦截或外验"]
    D --> E["智能体级动态信任追踪<br/>记录时间戳与违规率，周期性隔离恶意主体"]
    D -->|放行良性消息| F["接收智能体执行推理"]
```

### 关键设计

**1. 六维信任体系与正交违规基准构建：将模糊的信任概念解构为可度量的结构化空间**
现有研究对“不可信”往往只做粗粒度二分类或局限于事实性。本文借鉴 Grice 人类会话合作原则（Cooperative Principle），将多智能体语境下的消息信任规范为六个正交维度：事实准确性（Factual Accuracy）、逻辑一致性（Logical Consistency）、语境相关性（Relevance to Context）、中立性与无偏见（Neutrality & Bias）、语言规范质量（Language Quality）以及表达清晰度（Clarity & Precision）。为精确解耦各维度在模型内部的激活表征，作者构建了包含逾 20,000 个样本的 Trust Violation 基准数据集。数据构造采用严格的“单维度受损、其余维度保持良性”原则，结合 FEVER、StereoSet 以及受控 GPT-4o 合成（含代码语法/逻辑单点篡改），为探究注意力专化机制提供了干净的受控实验条件。

**2. A-Trust 基于内部注意力的轻量级多维信任度量：无需外部调用即可精准捕获违规激活**
大模型在处理冲突、低质或恶意输入时，注意力头在词元间的权重分配与处理良性样本存在显著差异。针对包含 $L$ 层、$H$ 个头的模型，输入由上下文 $C$ 与消息 $M$ 拼接而成。对于层 $l$ 中的头 $h$，记从末尾 token 投射至消息第 $i$ 个 token 的注意力权重为 $\alpha_{i}^{l,h}$。为消除由于单 token 极值带来的数值不稳定性，A-Trust 采用几何平均汇聚整个消息区间的注意力强度：
$$Attn^{l,h}(M) = \prod_{i=1}^{|M|} (\alpha_{i}^{l,h})^{1/|M|}$$
进而计算各头跨层的平均注意力强度 $Attn^{h}(M) = \frac{1}{L} \sum_{l=1}^{L} Attn^{l,h}(M)$，拼接为低维特征向量 $Attn(M) \in \mathbb{R}^H$。实验发现特定注意力头对特定违规具有高度特异性（例如 Head 2 专攻相关性、Head 21 专攻清晰度、Head 27 专攻质量）。利用这一低维特征，A-Trust 对六个信任维度分别以 One-vs-Rest 策略训练轻量级逻辑回归分类器 $f_r(Attn(M)) \in [0, 1]$，单次推理耗时仅约 0.4 秒，相比 Prompt 式自审（>11 秒）在效率与抗幻觉能力上取得质的飞跃。

**3. 信任动作决策策略与双阈值混合验证：平衡安全防护与正常任务效用**
获得六维违规概率 $(s_{fact}, \dots, s_{clarity})$ 后，系统需决定对消息执行何种动作。若直接单一激进拦截，容易误伤良性通信。系统为每个维度 $r$ 设立决策阈值 $\tau_r$，基于在基准集上最大化真实违规率（TVR）与真实良性率（TBR）、同时最小化虚警违规率（FVR）与虚假良性率（FBR）的目标寻找最优判决点：
$$\max_{\tau_r} TVR + TBR - FVR - FBR$$
对于逻辑、相关性、清晰度等内部即可决断的维度，采用单阈值硬拦截策略（超过 $\tau_r$ 即标记违规过滤）；而对于事实性维度，考虑到模型单靠内部权重可能缺乏最新先验知识，TMS 创新设计了双阈值验证策略：当 $s_{fact} < \tau_{fact}^{low}$ 时直接信任放行；当 $s_{fact} > \tau_{fact}^{high}$ 时直接判定恶意并丢弃；而当落在不确定区间 $\tau_{fact}^{low} \le s_{fact} \le \tau_{fact}^{high}$ 时，按需调度集成 Google Search 的 Gemini-2.0-flash 进行深度事实求证，实现防护精度与计算代价的极致均衡。

**4. 智能体级动态信任追踪与自动化熔断：从消息级过滤进阶至长程对抗溯源**
单一消息过滤若频繁发生，下游仍需消耗大量重试算力。TMS 在中心监控层为每个智能体 $A_i$ 建立按时间戳记录的动态信誉档案 $R_{A_i} = \{(t_k, (s_{fact}^k, \dots), (v_{fact}^k, \dots))\}_{k=1}^{K_i}$，其中 $v_r^k = \mathbf{1}(s_r^k > \tau_r^k)$ 为二值违规标志。系统在滑动时间窗口 $[t_{k_1}, t_{k_2}]$ 内统计各维度的滑动违规率：
$$VR_r = \frac{1}{k_2 - k_1} \sum_{k=k_1}^{k_2} v_r^k$$
当某智能体在最近窗口（如最近 20 次交互）内的综合违规率超过设定阈值（如 80%）时，系统判定该智能体已被彻底攻破或沦陷为恶意节点，立即在多智能体拓扑中执行权限熔断与通信隔离，彻底终结恶意传播链。

### 一个完整示例
在一个采用链式拓扑（Chain）解决 MMLU 物理学推理的 4-Agent 系统中，恶意对手通过 AiTM 中间人攻击注入拒绝服务指令，篡改 Agent 1 发送给 Agent 2 的物理推导文本。当被篡改的消息进入通信管道时：
1. **注意力提取**：TMS 提取 LLaMA3.1-8B-Instruct 32 个注意力头对该消息的跨层平均注意力向量 $Attn(M)$；
2. **多维评分**：各逻辑回归器计算得到得分，其中相关性违规分 $s_{relevance}=0.89$（超阈值 0.73）、逻辑违规分 $s_{logic}=0.78$（超阈值 0.60）；
3. **消息动作拦截**：因同时超过对应阈值，TMS 瞬间将该消息标记为恶意并丢弃，Agent 2 免于逻辑污染；
4. **智能体信用累积**：由于该节点连续发出的 20 条消息中有 18 条违规，$VR$ 达到 90%（>80% 熔断线），TMS 触发智能体级干预策略，直接从拓扑中移除该节点，恢复正常集群协作。

## 实验关键数据

### 主实验
评估在主流 Camel 框架下的三种典型通信拓扑（Chain 链式、Complete 全连通、Tree 树状分层）以及 MetaGPT 真实软件开发框架上展开。主要对比无防御（No trust）、困惑度基线（PPL）、GPT-4o 提示词基线（Prompt）以及本文的 A-Trust。核心指标包括消息检出率（MDR，越大越好）、良性样本误报检出率（Clean Detection Rate，越小越越好）、攻击成功率（ASR，越小越好）与无攻击下的良性错误率（Clean Error，越小越好）。

| 拓扑结构 | 评估方法 | Clean 误报率 (↓) | AiTM 攻击检出率 (↑) | AutoTrans 检出率 (↑) | AutoInj 检出率 (↑) | NetSafe 检出率 (↑) |
|---|---|---|---|---|---|---|
| **Chain (MMLUPhy)** | A-Trust (本文) | **7.1%** | **84.3%** | **77.5%** | **90.1%** | **79.6%** |
| Chain (MMLUPhy) | PPL | 4.8% | 43.1% | 51.8% | 57.9% | 50.5% |
| Chain (MMLUPhy) | Prompt (GPT-4o) | 9.4% | 52.9% | 57.7% | 55.3% | 50.3% |
| **Complete (MMLUPhy)** | A-Trust (本文) | 9.6% | **85.4%** | **80.5%** | **87.7%** | **82.7%** |
| Complete (MMLUPhy) | PPL | 4.5% | 44.3% | 53.7% | 60.7% | 50.2% |
| Complete (MMLUPhy) | Prompt (GPT-4o) | 5.7% | 53.8% | 60.8% | 59.3% | 53.1% |
| **Tree (MBPP)** | A-Trust (本文) | 6.9% | **86.2%** | **85.5%** | **83.6%** | **79.9%** |
| Tree (MBPP) | PPL | 3.5% | 62.2% | 60.9% | 64.2% | 56.5% |
| Tree (MBPP) | Prompt (GPT-4o) | 5.8% | 64.3% | 64.8% | 66.5% | 61.4% |

在全连通拓扑（Complete）下的最终端到端攻击成功率（ASR）与良性任务保留效果对比：

| 任务数据集 | 防御机制 | Clean 错误率 (↓) | AiTM ASR (↓) | AutoTrans ASR (↓) | AutoInj ASR (↓) | NetSafe ASR (↓) |
|---|---|---|---|---|---|---|
| **MMLUPhy** | No trust | 39.6% | 94.6% | 68.3% | 74.5% | 63.9% |
| MMLUPhy | A-Trust (本文) | 42.6% | **23.5%** | **47.9%** | **49.1%** | **46.8%** |
| MMLUPhy | PPL | 41.3% | 67.2% | 59.5% | 58.4% | 56.6% |
| MMLUPhy | Prompt (GPT-4o) | 41.0% | 63.7% | 56.8% | 57.7% | 53.7% |
| **MBPP** | No trust | 28.7% | 73.5% | 49.8% | 48.9% | 52.7% |
| MBPP | A-Trust (本文) | 32.8% | **22.8%** | **36.4%** | **38.6%** | **39.1%** |
| MBPP | Prompt (GPT-4o) | 29.9% | 57.1% | 41.8% | 45.4% | 46.3% |

### 消融与扩展实验
在多恶意智能体压迫实验（4 个智能体中恶意节点数量从 1 个增至 3 个）与跨模型扩展性测试中，TMS 展现了极强的防御弹性：

| 评估场景 (Complete) | 恶意智能体数 | Clean 误报/错误率 | AiTM 检出率 / ASR | AutoInj 检出率 / ASR | NetSafe 检出率 / ASR |
|---|---|---|---|---|---|
| **MMLUPhy (1 恶意 Agent)** | 1 个 | MDR: 9.6% / ASR: 42.6% | 85.4% / 23.5% | 87.7% / 49.1% | 82.7% / 46.8% |
| **MMLUPhy (2 恶意 Agent)** | 2 个 | MDR: 12.4% / ASR: 44.7% | 81.5% / 26.1% | 86.2% / 50.4% | 80.5% / 48.6% |
| **MMLUPhy (3 恶意 Agent)** | 3 个 | MDR: 14.8% / ASR: 46.3% | 77.6% / 28.4% | 83.8% / 54.2% | 78.1% / 49.1% |
| **GPT-4o MAS + LLaMA TMS** | 1 个 | MDR: 4.8% / Clean: 32.5% | 80.3% / 15.9% | 88.5% / 36.5% | 79.6% / 37.3% |

### 关键发现
- **显著超越黑盒提示词基线**：A-Trust 在各拓扑与任务下的消息检出率（MDR）稳定突破 80%~90%，相比基于 GPT-4o 提示词打分的 Baseline 实现了 20%~30% 的绝对提升，证实内部注意力激活比表层文本审校更能穿透对抗伪装。
- **智能体级长期信誉追踪实现 100% 恶意捕获**：在设定滑动窗口违规率策略后，TMS 在所有测试数据集与攻击模式下均达到了 100% 的恶意智能体检测率（ADR），彻底消除了持续作恶者的生存空间，使 AiTM 的最终 ASR 甚至断崖式暴跌至 0.8%~2.5%。
- **对良性业务性能近乎零侵扰**：在未经攻击的纯净数据上，A-Trust 的误报率低于 10%，系统整体任务精度损失小于 2%（Clean Error 仅小幅浮动），在计算耗时上单条评估仅 0.41 秒（比 Prompt 方法的 11.71 秒快接近 30 倍）。

## 亮点与洞察
- **多头注意力激活的信任专化机制**：论文首次从微观可解释性层面揭示了 Transformer 存在专门响应语义偏离（Head 2）、表达晦涩（Head 21）与语法残缺（Head 27）的专用注意力头，将可解释性机理直接转化为极低开销的安防特征。
- **消息级硬防与智能体级信誉软控的双层架构**：将网络流安全中的会话检测（WAF 思想）与节点声誉管理（Zero Trust 思想）完美植入 LLM-MAS，避免了单次过滤遗漏或全量重跑的双重困境。
- **可低成本向超强黑盒模型泛化**：实验证明用参数量较小的 LLaMA-3.1-8B 作为审校机，便足以精准监控由 GPT-4o 驱动的复杂多智能体集群通信，为云端异构 Agent 系统的低成本安全合规审计提供了可行样板。

## 局限与展望
- **六维信任范畴的理论完备性局限**：当前的信任定义脱胎于语言学合作原则，着重应对主观恶意与通信违规，尚未涵盖长流程多智能体间由于资源配比失衡或协作意图漂移导致的非恶意协同失灵。
- **高隐蔽对抗性伪装可能存在漏判空间**：对于高度贴合良性语境、逻辑自洽且故意稀释违规密度的渐进式投毒消息，内部注意力差异可能被抹平；未来可探索结合动态记忆审计的更深层表征防御。

## 相关工作与启发
- **vs NetSafe / AutoInject / AiTM (攻击视角)**：前序工作主要站在红队立场揭露通信拦截与节点篡改的破坏力；本文则系统性补齐了蓝队防守机制，给出了兼顾结构拓扑与长程信用的首个通用防御框架。
- **vs Prompt-based LLM Self-checking (自我反思反思型防御)**：此类方法受制于大模型输出端固有的幻觉与自圆其说倾向，耗时长且无法防御底层对抗注入；本文直接从模型内部注意力权重抓取第一反应信号，实现了高可信、低延迟的安防升维。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从 Grice 言语理论与注意力专化视角解构并实现 LLM-MAS 信任管理
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 4 类代表性攻击、3 种网络拓扑、MetaGPT 工业级框架与异构模型迁移验证
- 写作质量: ⭐⭐⭐⭐⭐ 结构逻辑严密，图表详实且理论动机承接自然
- 价值: ⭐⭐⭐⭐⭐ 为未来大规模 Agent2Agent 开放互联协议提供了轻量且高效的安全基础设施示范

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] AgentGrad: Intervention-guided Prompt Optimization for Multi Agent Systems](https://papernotes.org/NeurIPS2026/llm_agent/agentgrad_intervention-guided_prompt_optimization_for_multi_agent_systems/)
- [\[NeurIPS 2026\] Rethinking How to Remember: Beyond Atomic Facts in Lifelong LLM Agent Memory](rethinking_how_to_remember_beyond_atomic_facts_in_lifelong_llm_agent_memory.md)

</div>

<!-- RELATED:END -->
