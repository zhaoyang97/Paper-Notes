---
title: >-
  [论文解读] VerifyMAS: Hypothesis Verification for Failure Attribution in LLM Multi-Agent Systems
description: >-
  [NeurIPS 2026][LLM Agent][大模型多智能体系统] 针对大模型多智能体系统中直接预测故障或智能体优先归因难以捕获跨步骤与跨智能体全局错误的问题，提出基于三值假设验证的错误优先归因框架 VerifyMAS，将归因显式解耦为全轨迹级错误验证与责任智能体定位，并结合细粒度负样本构建专用验证器微调模型。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "大模型多智能体系统"
  - "故障归因"
  - "假设验证"
  - "全局交互轨迹"
  - "根因分析"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi_agent_sys/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi_agent_sys/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# VerifyMAS: Hypothesis Verification for Failure Attribution in LLM Multi-Agent Systems

**会议**: NeurIPS 2026  
**arXiv**: [2605.17467](https://arxiv.org/abs/2605.17467)  
**OpenReview**: [https://openreview.net/forum?id=mCxhih62ys](https://openreview.net/forum?id=mCxhih62ys)  
**代码**: [https://github.com/hezheqiao/VerifyMAS](https://github.com/hezheqiao/VerifyMAS)  
**领域**: LLM Agent  
**关键词**: 大模型多智能体系统, 故障归因, 假设验证, 全局交互轨迹, 根因分析  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi_agent_sys/](https://papernotes.org/NeurIPS2026/llm_agent/verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi_agent_sys/)  

## 一句话总结
针对大模型多智能体系统中直接预测故障或智能体优先归因难以捕获跨步骤与跨智能体全局错误的问题，提出基于三值假设验证的错误优先归因框架 VerifyMAS，将归因显式解耦为全轨迹级错误验证与责任智能体定位，并结合细粒度负样本构建专用验证器微调模型。

## 研究背景与动机
大语言模型驱动的多智能体系统（LLM-MAS）通过任务分解和专业化角色分工，在复杂规划、数学推理与工具调用等场景展现出显著优势。然而，系统的分布式协作特性引入了脆弱的错误级联风险：单个智能体在角色认知、指令理解或单步推理上的偏差会沿多轮交互扩散，最终引发系统级崩溃。为了保障多智能体协作的可靠性，故障归因（Failure Attribution）旨在准确判定故障源头智能体（Faulty Agent）并归纳出诱发失败的具体错误类型（Error Mode）。

现有多智能体故障归因主要沿用两种范式：一种是将责任智能体与错误类型直接联合预测，这种直接预测方案不仅诱发巨大的智能体与错误分类组合搜索空间，且严重缺乏跨步骤证据溯源；另一种是采用思维链（CoT）先定位可疑智能体再判定其错误类型的“智能体优先”（Agent-First）归因。然而，智能体优先方案天然受限于局部视角，模型极易陷入单个智能体的局部行为日志，从而忽略了跨智能体协调不一致、上下文遗漏以及终止条件误判等只有在全局长交互轨迹（Full Trajectory）中才会显现的全局错误。

本文的核心矛盾在于：多智能体系统的致命故障往往跨越多个智能体的交互历史，局部日志提供了不完整信息，而全空间穷举预测又面临巨大的组合复杂度。**核心 idea：将多智能体故障归因重构为“错误优先”的轨迹级假设验证问题，先以全局交互轨迹检验各错误假设的三值蕴含状态，再在支持的错误下精确定位责任智能体，实现全局长程错误捕获与搜索空间解耦。**

## 方法详解

### 整体框架
VerifyMAS 将多智能体交互轨迹表示为 $\tau = (I, l_1, \dots, l_T)$，包含初始任务指令 $I$ 和 $K$ 个智能体 $\mathcal{A}=\{a_1, \dots, a_K\}$ 在 $T$ 个交互步骤中产生的日志序列。给定预定义的 $M$ 种错误类型分类体系 $\mathcal{Y}=\{y_1, \dots, y_M\}$，归因目标是输出真实故障对集合 $\mathcal{G}(\tau)=\{(a^*, y^*)\}$。

VerifyMAS 彻底颠覆了“先找智能体再找错”的局部范式，采用两阶段推断管道：在第一阶段，针对分类体系中的每个错误类型构建不绑定具体智能体的自然语言假设，由大模型验证器在完整交互轨迹上进行三值分类判定（蕴含 Entail / 中立 Neutral / 矛盾 Contradict）；在第二阶段，仅保留被判定为蕴含的错误类型，进一步在候选智能体集合 $\mathcal{A}$ 中定位引发该错误的责任智能体。此外，论文设计了基于显式反事实证据与混淆错误映射的数据构造策略，通过结构化 JSONL 监督微调专用验证模型。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多智能体完整交互轨迹<br/>任务指令与全局交互日志序列"] --> B["阶段1：错误假设形式化<br/>构建不绑定智能体的无偏错误假设"]
    B --> C["阶段2：轨迹级三值假设验证<br/>三值逻辑验证：蕴含 / 中立 / 矛盾"]
    C -->|过滤非蕴含假设| D["候选错误集合筛选<br/>保留明确蕴含的故障模式"]
    D --> E["阶段3：细粒度责任智能体定位<br/>在候选智能体集合中定位具体故障源"]
    E --> F["输出结构化归因集合<br/>输出智能体与错误对应元组"]
```

### 关键设计

**1. 错误假设形式化与三值验证：摆脱局部偏见的全局视角判定**

针对传统方法直接预测引发的组合爆炸与局部观测偏见，VerifyMAS 将错误类型从具体智能体解绑，针对每个候选错误 $y_m \in \mathcal{Y}$ 构建全局自然语言假设 $h_m$（例如针对偏离任务设定，生成假设“轨迹中存在智能体偏离了指定的任务要求”）。验证器以全轨迹 $\tau_i$、假设 $h_m$、指令提示词 $P$ 和候选智能体集合 $\mathcal{A}_i$ 为输入，进行三值验证：
$$z_{i,m} = \arg\max_{z \in \{A, B, C\}} f_\theta(z \mid \tau_i, h_m, P, \mathcal{A}_i)$$
其中 $A$（Entail，蕴含）表示轨迹包含确凿证据证明该错误发生并影响了任务；$B$（Neutral，中立）捕获证据模糊、弱相关或未能确认对最终结果产生实质影响的不确定情形；$C$（Contradict，矛盾）表示轨迹明确反驳了该错误假设。引入中立状态避免了传统二值分类强行切分的过拟合与假阳性风险，仅筛选出 $z_{i,m} = A$ 的错误集合 $\widehat{\mathcal{Y}}_i = \{y_m \mid z_{i,m} = A\}$。

**2. 条件式责任智能体定位：先定性再溯源的搜索解耦**

在完成全局轨迹级错误定性后，第二阶段仅针对已确认蕴含的错误类型 $y_m \in \widehat{\mathcal{Y}}_i$ 进行责任归属分析。模型在当前轨迹限定的智能体子集 $\mathcal{A}_i$ 中进行识别，而非在全局固定的词表中猜测。若一个错误由多个智能体协同或先后诱发，系统分别生成独立的归因对象，最终组合为预测归因集合 $\widehat{\mathcal{G}}(\tau_i) = \{(a_n, y_m) \mid y_m \in \widehat{\mathcal{Y}}_i, a_n \in \mathcal{A}_i\}$。该设计有效将联合预测空间由 $|\mathcal{A}| \times |\mathcal{Y}|$ 降维分解为 $|\mathcal{Y}|$ 次轨迹检验加少量候选智能体过滤，极大提升了对跨智能体协调与隐蔽信息失真等长程全局错误的定位精度。

**3. 结构化负样本构建与专用验证器微调：融合反事实与混淆模式**

为了摆脱对通用大模型零样本提示的脆弱依赖，论文提出针对假设验证框架的监督微调（HSFT）策略。针对正样本，直接将标注的真实故障对序列化为包含标签 $A$ 与智能体名称的 JSON 对象；针对负样本，论文提出高质量二元反例挖掘：
一是**反驳样本（Contradict）**：从缺失错误集合中，依据预先建立的“反事实显式证据表”采样与真实轨迹强冲突的错误假设（例如轨迹中明确包含测试用例通过与复核过程，则断然反驳“跳过验证步骤”假设）；
二是**中立样本（Neutral）**：依据语义相似度与易混淆模式表采样相近的未标注错误类型（例如与“偏离任务”相近的“偏离主目标”或“忽略历史”），构造证据不充分的局部扰动样本。模型通过生成序列化 JSONL 统一目标进行端到端自回归训练：
$$\mathcal{L}_{\mathrm{HSFT}} = -\sum_{t=1}^{|\mathbf{y}_{i,m}^*|} \log p_\theta\left(y_{i,m}^{(t)*} \mid \mathbf{x}_{i,m}, y_{i,m}^{(<t)*}\right)$$

### 一个完整示例
以求解物理场强计算的物理协作多智能体系统为例：
初始任务要求根据电场力 $F = 3.0 \times 10^{-6}\,\text{N}$ 和电荷量 $q = -2.0 \times 10^{-9}\,\text{C}$ 计算场强。首先由求解智能体（Solver）正确计算出场强大小为 $1500\,\text{N/C}$。但在后续交互中，评估智能体（Evaluator）错误地声称该数值计算无关，并将数值篡改为不一致的 $300\,\text{N/C}$（扭曲关键信息 FM-2.4）；随后批判智能体（Critic）未能查验前序历史记录，直接采纳了错误的 $300\,\text{N/C}$ 结论（忽略对话历史 FM-1.4）；最终求解智能体未执行数值校验即宣布完成（跳过验证 FM-3.2）。
在直接预测（DPR）基线中，模型仅能盲目给出一个表层错误 FM-3.1（过早终止任务），漏检了所有深层协作失误。而在 VerifyMAS 流程中：
1. 验证器首先对全轨迹评估 14 个全局假设，依据轨迹中明确出现的证据将 FM-1.4、FM-2.4、FM-3.2 判定为 Entail，并将其他无关错误（如 FM-1.2 越权行动）判定为 Contradict 或 Neutral；
2. 随后在第二阶段分别针对这三个确证错误定位出 Critic、Evaluator 和 Solver。最终精准还原了完整的系统级故障传播链。

### 损失函数 / 训练策略
微调基于开源高效框架 verl 进行，在 2 张 NVIDIA H200 GPU 上采用全分片数据并行（FSDP）训练 Qwen2.5-7B-Instruct 与 Qwen3-8B 基座。学习率设为 $1\times 10^{-4}$，批大小为 64，每卡微批大小为 2，训练 2 个 epoch。训练集包含由 9,533 个多智能体轨迹生成的 33,481 个样本，其中蕴含样本 17,753 条（53.02%）、中立样本 5,767 条（17.23%）、矛盾样本 9,961 条（29.75%）。

## 实验关键数据

### 主实验
论文在两大多智能体系统基准上评测了 VerifyMAS 的有效性：Aegis-Bench（覆盖 6 个领域及 6 种多智能体架构）与 Who&When（127 个多智能体系统日志构成的分布外 OOD 基准）。评测在对级别（Pair-level）、智能体级别（Agent-level）和错误级别（Error-level）分别统计 Micro-F1 ($\mu\text{F1}$) 与 Macro-F1 ($\text{MF1}$)。

下表汇总了开源模型与闭源模型在零样本配置下的主实验表现对比：

| 模型配置 | Aegis-Pair $\mu\text{F1}$ | Aegis-Agent $\mu\text{F1}$ | Aegis-Error $\mu\text{F1}$ | Who&When-Pair $\mu\text{F1}$ | Who&When-Error $\mu\text{F1}$ | 综合平均增益 |
|---|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct | 5.02 | 27.55 | 14.96 | 2.31 | 3.64 | 基线 |
| + VerifyMAS | **5.89** (+0.87) | **47.92** (+20.37) | **25.07** (+10.11) | **5.83** (+3.52) | **13.33** (+9.69) | 全面提升 |
| Qwen3-8B-Non-Thinking | 3.96 | 21.34 | 15.81 | 3.88 | 3.88 | 基线 |
| + VerifyMAS | **5.49** (+1.53) | **42.96** (+21.62) | **26.50** (+10.69) | **4.92** (+1.04) | **11.93** (+8.05) | 全面提升 |
| Qwen2.5-14B-Instruct | 5.47 | 35.78 | 20.24 | 0.00 | 1.56 | 基线 |
| + VerifyMAS | **7.40** (+1.93) | **48.95** (+13.17) | **28.37** (+8.13) | **5.15** (+5.15) | **10.53** (+8.97) | 解决OOD崩溃 |
| GPT-4o-mini | 5.76 | 38.54 | 19.95 | 2.11 | 5.26 | 基线 |
| + VerifyMAS | **6.58** (+0.82) | **49.30** (+10.76) | **27.89** (+7.94) | **5.19** (+3.08) | **12.39** (+7.13) | 显著增强 |
| GPT-4.1 | 7.44 | 37.48 | 20.65 | 3.36 | 7.00 | 基线 |
| + VerifyMAS | **7.59** (+0.15) | **49.52** (+12.04) | **27.95** (+7.30) | **5.09** (+1.73) | **13.06** (+6.06) | 全局错误提升 |
| Gemini-2.5-Pro | 6.96 | 41.32 | 19.93 | 6.81 | 11.07 | 基线 |
| + VerifyMAS | **7.47** (+0.51) | **53.61** (+12.29) | **27.27** (+7.34) | **7.33** (+0.52) | **12.94** (+1.87) | SOTA表现 |

### 消融实验
为了严格分离“错误优先范式”、“思维链（CoT）”以及“假设验证设计”的各自收益，论文在 Qwen2.5-7B-Instruct 基座上构建了细粒度消融变体：
- **Direct-Error**：不使用假设验证，由模型直接依据轨迹预测错误类型后再定位智能体；
- **CoT-Error**：在错误优先管道中加入显式中间思维链推理；
- **Direct-Agent**：直接由轨迹预测故障智能体，再预测错误模式；
- **CoT-Agent**：传统智能体优先归因基线，先 CoT 分析各智能体行为再归结错误；
- **DPR**：直接联合预测智能体-错误对。

下表展示了消融实验在两大数据集及全指标平均分（Avg.）下的表现：

| 方法变体 | 核心归因机制 | Aegis Pair-F1 ($\mu/\text{M}$) | Aegis Agent-F1 ($\mu/\text{M}$) | Who&When Pair-F1 ($\mu/\text{M}$) | 全局平均分 (Avg.) |
|---|---|---|---|---|---|
| Direct-Error | 错误优先 (直接预测) | 4.20 / 0.86 | 37.32 / 10.75 | 0.68 / 0.47 | 11.83 |
| CoT-Error | 错误优先 (CoT引导) | 4.31 / 0.96 | 39.65 / 14.53 | 5.30 / 3.13 | 14.14 |
| Direct-Agent | 智能体优先 (直接预测) | 4.79 / 1.35 | 34.67 / 9.74 | 0.60 / 0.41 | 12.42 |
| CoT-Agent | 智能体优先 (CoT引导) | 5.02 / 2.52 | 27.55 / 14.49 | 2.31 / 1.14 | 12.43 |
| DPR | 联合直接对预测 | 5.23 / 1.30 | 39.05 / 10.87 | 1.21 / 0.54 | 13.51 |
| **VerifyMAS** | **错误优先 + 三值假设验证** | **5.89 / 2.98** | **47.92 / 14.66** | **5.83 / 3.44** | **18.81** |

### 关键发现
1. **全局错误与混合错误增益最大**：按错误发生层级划分，VerifyMAS 在全局错误（Global Errors，如跨轮前后矛盾、终止条件误判）和混合错误（Hybrid Errors，如扭曲关键信息、忽略历史输入）上的 F1 提升显著高于局部行为错误（Local Errors），证实自顶向下的轨迹级定性有效克服了局部视角偏见。
2. **三值假设验证显著超越自由生成 CoT**：对比 CoT-Error（14.14 分）与 VerifyMAS（18.81 分）表明，受限于多智能体长上下文的注意力稀释，非受限的自发思维链容易产生幻觉与偏航，而针对分类体系进行解绑的形式化假设验证提供了更鲁棒的归纳偏置。
3. **推理时延维持在实用水平**：尽管 VerifyMAS 执行多假设遍历验证，但由于每步假设聚焦于简单的三值单 token 判决，整体处理样本的端到端耗时与复杂的长文本 CoT-Agent 相当，并未引入不可承受的推断开销。

## 亮点与洞察
- **将故障归因解构为自然语言推理（NLI）范式**：巧妙地将多智能体系统极其复杂的组合归因问题，映射为成熟、可控的轨迹-假设蕴含判定，从算法机制上切断了智能体组合爆炸。
- **引入“中立（Neutral）”状态作为软缓冲**：多智能体系统的长轨迹中往往存在次优但未必致错的模糊行为，强行二值切分极易引发级联误报；三值假设设计为噪声环境下的故障判决提供了鲁棒冗余。
- **正负样本的语义对立与近邻挖掘机制可广泛复用**：在缺乏昂贵人工错误注入标注的情况下，利用显式反事实证据表与易混淆模式表自动构造三值 SFT 数据集，为智能体系统的守卫模型（Guard Models）数据合成提供了通用模板。

## 局限与展望
- **作者承认的局限**：基于假设验证的判决机制在某些长文本轨迹上可能表现出略微偏激的假阳性倾向，存在一定的非保守判定风险；责任智能体定位阶段依然受限于模型对多实体长程指代解析的能力瓶颈。
- **自主发现的局限**：当多智能体系统中存在多个角色职责高度重叠的协作体（例如群智代码审查）共同失职时，第二阶段将每个责任智能体独立拆成单条 JSON 的策略可能忽略了智能体之间的共谋（Collusion）或级联归因依赖。
- **改进思路**：可引入有向因果图（Causal DAG）显式建模多智能体间的交互消息传递，在第一阶段确证错误模式后，沿因果图的反向路径进行责任信用分配（Credit Assignment）。

## 相关工作与启发
- **vs Aegis (Kong et al., 2025)**：Aegis 构建了自动化错误生成与归因基准，但其归因主要采用直接联合预测或对比学习微调；本文提出的 VerifyMAS 揭示出直接预测容易被局部线索误导，通过错误优先解耦在相同基准上实现了显著跃升。
- **vs Who&When (Zhang et al., 2025d)**：Who&When 侧重于利用 CoT 定位故障智能体与关键故障时间步；本文进一步指出智能体优先范式在全局交互错误上的天然盲区，确立了错误优先（Error-First）在捕获跨智能体协作失误上的优越性。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 提出错误优先解耦与三值假设验证机制，思路清晰且高度契合多智能体系统特性。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 6 个主流基准、OOD 测试集、开源/闭源 7 大基座及详尽消融。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑链严密，符号表述规范，图表对比维度清晰。
- 价值: ⭐⭐⭐⭐☆ 为长程复杂多智能体系统的稳定性监控、自动诊断与自我修复提供了坚实的基础设施。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] CASPIAN: Online Detection and Attribution of Cascade Attacks in LLM Multi-Agent Systems](https://papernotes.org/NeurIPS2026/llm_agent/caspian_online_detection_and_attribution_of_cascade_attacks_in_llm_multi_agent_s/)
- [\[NeurIPS 2026\] Beyond LLM-Based Reasoning: Lightweight GNNs for Agent Failure Attribution](https://papernotes.org/NeurIPS2026/llm_agent/beyond_llm_based_reasoning_lightweight_gnns_for_agent_failure_attribution/)
- [\[NeurIPS 2026\] CASPIAN: Online Detection and Attribution of Cascade Attacks in LLM Multi-Agent Systems via Cross-Channel Causal Monitoring](https://papernotes.org/NeurIPS2026/llm_agent/caspian_online_detection_and_attribution_of_cascade_attacks_in_llm_multi-agent_s/)
- [\[ACL 2026\] Seeing the Whole Elephant: A Benchmark for Failure Attribution in LLM-based Multi-Agent Systems](https://papernotes.org/ACL2026/llm_agent/seeing_the_whole_elephant_a_benchmark_for_failure_attribution_in_llm-based_multi/)
- [\[NeurIPS 2026\] Tracing Agentic Failure from the Flow of Success](tracing_agentic_failure_from_the_flow_of_success.md)

</div>

<!-- RELATED:END -->
