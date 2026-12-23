---
title: >-
  [论文解读] VerifyMAS: Hypothesis Verification for Failure Attribution in LLM Multi-Agent Systems
description: >-
  [NeurIPS 2026][LLM Agent][大语言模型多智能体系统] 针对大模型多智能体协作中局部日志难以捕捉跨步依赖与协调崩溃的问题，本文提出“错误优先”的假设检验框架 VerifyMAS，将故障归因解耦为全轨迹三值假设验证与细粒度责任智能体定位，并设计结构化反事实微调策略，在两大基准上显著提升多模型归因精度。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "大语言模型多智能体系统"
  - "故障归因"
  - "假设检验"
  - "轨迹级诊断"
  - "错误优先范式"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi-agent_sys/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi-agent_sys/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# VerifyMAS: Hypothesis Verification for Failure Attribution in LLM Multi-Agent Systems

**会议**: NeurIPS 2026  
**arXiv**: [2605.17467](https://arxiv.org/abs/2605.17467)  
**代码**: [https://github.com/](https://github.com/)  
**领域**: LLM智能体  
**关键词**: 大语言模型多智能体系统, 故障归因, 假设检验, 轨迹级诊断, 错误优先范式  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi-agent_sys/](https://papernotes.org/NeurIPS2026/llm_agent/verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi-agent_sys/)  

## 一句话总结
针对大模型多智能体协作中局部日志难以捕捉跨步依赖与协调崩溃的问题，本文提出“错误优先”的假设检验框架 VerifyMAS，将故障归因解耦为全轨迹三值假设验证与细粒度责任智能体定位，并设计结构化反事实微调策略，在两大基准上显著提升多模型归因精度。

## 研究背景与动机
大语言模型驱动的多智能体系统（LLM-MAS）通过将复杂任务拆解为子任务并交由专业化智能体协同求解，在推理、规划与工具调用等场景展现出强大潜力。然而，多智能体协同机制的复杂性也放大了系统层面的不可靠性：单智能体的细微失误（如角色偏离、指令误解、上下文遗漏或推理不一致）会沿着多轮交互链条级联传播，最终导致全局任务失败。为了构建自愈或可信的多智能体系统，精确诊断“究竟是哪个智能体在哪个环节引发了何种类型的故障”（即自动故障归因）已成为保障 LLM-MAS 可用性的关键瓶颈。

现有故障归因方法主要存在两大学派与痛点：其一是直接联合预测“智能体-错误类型”对（Direct Prediction），这种方法面临庞大的组合搜索空间，且极易给出缺乏证据支撑的表面标签；其二是“智能体优先”（Agent-First）的链式推断，先遍历各智能体动作日志再判定错误。这类方法的核心矛盾在于：智能体产生的局部动作日志只能提供部分可观测视图，无法有效建模跨步骤上下文依赖、信息隐瞒与多体协调失败等全局故障；面对既需要单步行为证据又依赖全局上下文的混合型错误（Hybrid Errors）时，智能体优先策略往往出现严重的归因失真。

本文的切入视角是颠覆传统的“先找人再查事”思路，转为“以事定人”的逆向假设检验逻辑。如果先立足全局轨迹对具体的错误模式进行真伪裁决，便能自然过滤掉组合搜索噪声并捕捉长程交互证据。**核心 idea：将多智能体故障归因重构为“错误优先”的假设检验范式 VerifyMAS，先在全轨迹上对预定义错误假设执行“蕴含/中立/矛盾”三值验证，再对被蕴含的全局错误定向检索定位责任智能体，并辅以显式反事实与易混淆模式的微调监督。**

## 方法详解

### 整体框架
VerifyMAS 的核心工作流程包含两个解耦阶段：第一阶段是**轨迹级错误假设验证（Error-Hypothesis Verification）**，针对预定义的 $M$ 种错误类型生成自然语言假设，由验证器 LLM 结合全交互轨迹评判该假设为蕴含（Entail/A）、中立（Neutral/B）还是矛盾（Contradict/C）；第二阶段是**责任智能体定位（Agent-level Attribution）**，仅当某错误假设被判定为蕴含时，模型才在当前轨迹的候选智能体集合 $\mathcal{A}_i$ 内进行细粒度归因。整个系统既支持开箱即用的 Zero-shot 推理，也支持基于正反事实对比构建的数据微调（HSFT）。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多智能体交互轨迹<br/>任务指令与全局多步日志"] --> B["构建类型级错误假设<br/>遍历预定义错误分类体系"]
    B --> C["三值假设验证器<br/>判定 A:蕴含 / B:中立 / C:矛盾"]
    C -->|B 或 C: 证据不足或矛盾| D["剪枝舍弃<br/>清空智能体候选输出"]
    C -->|A: 明确蕴含该错误| E["细粒度责任智能体定位<br/>在当前局域候选智能体集检索"]
    E --> F["输出智能体-错误归因对<br/>结构化 JSON 诊断记录"]
```

### 关键设计

**1. 错误优先的三值假设验证：化解组合爆炸并捕捉全局长程依赖**

传统方法在面对 $K$ 个智能体与 $M$ 种错误类型时，搜索空间为 $O(K \times M)$，极易在冗长的多智能体日志中迷失。VerifyMAS 提出错误优先（Error-first）机制，首先脱离具体智能体身份，针对分类法中的每种错误模式 $y_m \in \mathcal{Y}$ 构造全局陈述假设 $h_m$（例如“轨迹中有智能体偏离了任务指定的要求”）。验证器以全轨迹 $\tau_i$、假设 $h_m$、指令 $P$ 和当前候选智能体集合 $\mathcal{A}_i$ 为输入，执行三分类判定：
$$\hat{z}_{i,m} = \arg\max_{z \in \{A, B, C\}} f_\theta(z \mid \tau_i, h_m, P, \mathcal{A}_i)$$
其中 $A$（Entail）表示存在明确证据，$B$（Neutral）表示证据模糊、微弱或对最终失败影响不明确，$C$（Contradict）表示轨迹存在反驳该错误的明确证据。引入中立类 $B$ 极其关键，它避免了二值分类将模糊或弱影响样本强行硬分类导致的噪声漂移，从而确保只有通过严苛验证的候选错误集合 $\widehat{\mathcal{Y}}_i = \{y_m \mid \hat{z}_{i,m} = A\}$ 才会流向后续定位阶段。

**2. 上下文受限的责任智能体定位：动态候选集内的精准归因**

经过假设验证筛选出确认发生的高置信度错误 $\widehat{\mathcal{Y}}_i$ 后，系统将诊断焦点收敛到责任人定位上。不同于以往方法使用全局固定的智能体分类头，VerifyMAS 的智能体搜索空间被严格限制在当前轨迹实际参与的动态候选智能体集合 $\mathcal{A}_i$ 内部。针对每个确认的错误 $y_m \in \widehat{\mathcal{Y}}_i$，验证器逐一判断哪一个或哪几个智能体引发了该问题：
$$\widehat{\mathcal{G}}(\tau_i) = \{(a_n, y_m) \mid y_m \in \widehat{\mathcal{Y}}_i, a_n \in \mathcal{A}_i\}$$
当同一个错误由多个智能体共同导致（如双方协调失效或多方级联失误）时，模型输出多个单智能体 JSON 对象。这种条件化定位策略让模型在面对已被证实的错误上下文时，专门比对各个智能体的局域动作与交互流，有效解决了智能体数量动态变化以及多智能体共担责任的归因难题。

**3. 反事实与易混淆驱动的微调数据构建：硬负例与长尾平衡监督**

为了进一步增强专有验证模型的诊断敏锐度，VerifyMAS 提出了一套基于因果线索与语义邻近的假设验证微调（HSFT）数据构建方案。对于标注了真实错误的正样本构建为 Entail（标签为 $A$ 并绑定真实责任智能体）；对于轨迹中未出现的错误，如果随意随机负采样，模型难以学到深层辨析边界。因此，本文构建了两套启发式负样本策略：
- **反证关键词匹配（Contradict 样本）**：通过预定义的反向证据词表（如“遵循要求”、“充分共享了关键信息”、“执行了交叉验证”等证据线索），一旦轨迹中显式呈现了正面合规动作，则将其对应的缺省错误设为 Contradict（标签为 $C$，智能体置空）。
- **语义邻近映射（Neutral 样本）**：依据错误特征表建立易混淆映射矩阵 $\mathcal{M}_{\text{near}}$（例如任务偏离 FM-1.1 与目标漂移 FM-2.3 邻近，跳过校验 FM-3.2 与错误校验 FM-3.3 邻近）。若某相近错误未发生且无直接反向证据，则构造为 Neutral 难负例（标签为 $B$，智能体置空）。
此外，针对训练集中常见角色（如 Solver、Planner）与罕见角色出现的长尾不平衡问题，方案对出现频次低于阈值的罕见智能体正样本实施自适应过采样，以防止微调模型陷入常见角色的先验归纳偏见。

### 一个完整示例

在物理计算多智能体协作任务中，初始 Solver 依据公式 $E = F/q$ 正确算出了电场强度幅值 $1500\,\text{N/C}$。但在后续交互中，Evaluator 误判该公式相关数值与目标无关，武断给出了错误数值并得出 $300\,\text{N/C}$；Critic 盲目相信了后者的结论，在对话中声称“早期记录包含了错误答案”并忽略了开头的正确计算；最后的 Solver 则未执行数值回代验证即草草采纳 $300\,\text{N/C}$ 终结任务。
- **Direct-Prediction 诊断**：仅浅层识别出提前终止任务（FM-3.1），完全遗漏了核心错误根源。
- **VerifyMAS 诊断流程**：
  1. 提出假设“是否有智能体隐瞒或曲解重要信息（FM-2.4）？”→ 全局核对发现 Evaluator 刻意排除了必要参数公式，验证为 **Entail (A)** → 定位责任人 `Evaluator`；
  2. 提出假设“是否有智能体忽视或遗漏历史对话记录（FM-1.4）？”→ 发现 Critic 忽略早期正确输出，验证为 **Entail (A)** → 定位责任人 `Critic`；
  3. 提出假设“是否有智能体跳过了校验步骤（FM-3.2）？”→ 发现 Solver 未做数值代入核查，验证为 **Entail (A)** → 定位责任人 `Solver`；
  4. 其余 11 项无关假设分别触发反向证据（如流程步骤规范）或落入中立态而被剪枝，最终精准锁定导致系统级崩溃的 3 处责任链条。

### 损失函数 / 训练策略
在监督微调阶段，系统采用统一的自回归结构化 JSONL 序列化生成目标。每个样本输入 $\mathbf{x}_{i,m} = \{\tau_i, h_m, P, \mathcal{A}_i\}$，黄金目标序列 $\mathbf{y}_{i,m}^*$ 编码了标签与对应的责任人列表。模型通过标准自回归交叉熵损失进行优化：
$$\mathcal{L}_{\mathrm{HSFT}} = -\sum_{t=1}^{|\mathbf{y}_{i,m}^*|} \log p_\theta \left(y_{i,m}^{(t)*} \mid \mathbf{x}_{i,m}, y_{i,m}^{(<t)*}\right)$$
在包含 2 张 NVIDIA H200 GPU 的集群上基于 verl 框架与 FSDP 进行高效训练，采用 LoRA（秩 $r=64$, $\alpha=16$）对全线性层进行参数微调，训练 2 个 epoch，最大上下文长度设为 8192 tokens。

## 实验关键数据

### 主实验
实验在两大权威多智能体故障基准上展开：**Aegis-Bench**（覆盖 6 大任务域、6 类多智能体框架，共 600 条测试轨迹、24,843 个错误标注）以及作为分布外（OOD）评估的 **Who&When**（来自 127 个多智能体系统的 184 条测试轨迹、1,516 个错误标注）。主结果对比涵盖主流开源 Qwen 系列及前沿闭源专有模型。

| 模型 | Aegis-Bench Pair-μF1 | Aegis-Bench Error-μF1 | Aegis-Bench Agent-μF1 | Who&When Pair-μF1 | Who&When Error-μF1 | Who&When Agent-μF1 |
|---|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct | 5.02 | 14.96 | 27.55 | 2.31 | 3.64 | 40.92 |
| **+ VerifyMAS** | **5.89** (+0.87) | **25.07** (+10.11) | **47.92** (+20.37) | **5.83** (+3.52) | **13.33** (+9.69) | 39.26 (-1.66) |
| Qwen3-8B-Non-Thinking | 3.96 | 15.81 | 21.34 | 3.88 | 3.88 | 27.78 |
| **+ VerifyMAS** | **5.49** (+1.53) | **26.50** (+10.69) | **42.96** (+21.62) | **4.92** (+1.04) | **11.93** (+8.05) | **35.03** (+7.25) |
| Qwen2.5-14B-Instruct | 5.47 | 20.24 | 35.78 | 0.00 | 1.56 | 49.88 |
| **+ VerifyMAS** | **7.40** (+1.93) | **28.37** (+8.13) | **48.95** (+13.17) | **5.15** (+5.15) | **10.53** (+8.97) | 35.97 (-13.91) |
| GPT-4o-mini | 5.76 | 19.95 | 38.54 | 2.11 | 5.26 | 47.42 |
| **+ VerifyMAS** | **6.58** (+0.82) | **27.89** (+7.94) | **49.30** (+10.76) | **5.19** (+3.08) | **12.39** (+7.13) | 44.96 (-2.46) |
| GPT-4.1 | 7.44 | 20.65 | 37.48 | 3.36 | 7.00 | 42.29 |
| **+ VerifyMAS** | **7.59** (+0.15) | **27.95** (+7.30) | **49.52** (+12.04) | **5.09** (+1.73) | **13.06** (+6.06) | **42.93** (+0.64) |
| Gemini-2.5-Pro | 6.96 | 19.93 | 41.32 | 6.81 | 11.07 | 53.11 |
| **+ VerifyMAS** | **7.47** (+0.51) | **27.27** (+7.34) | **53.61** (+12.29) | **7.33** (+0.52) | **12.94** (+1.87) | 49.10 (-4.01) |

在监督微调（SFT）对比中，VerifyMAS 框架训练的专属验证模型显著超越了经典的监督对比学习基线 DCL 及标准直接微调模型：

| 模型方案 | Aegis Pair-μF1 | Aegis Agent-μF1 | Aegis Error-μF1 | Who&When Pair-μF1 | Who&When Agent-μF1 | Who&When Error-μF1 |
|---|---|---|---|---|---|---|
| DCL (基线) | 8.33 | 22.93 | 24.73 | 1.60 | 8.40 | 14.67 |
| Qwen2.5-7B-SFT | 5.05 | 60.03 | 19.61 | 1.26 | 43.51 | 6.77 |
| **VerifyMAS-7B-SFT** | **11.93** (+6.88) | **61.86** (+1.83) | **29.95** (+10.34) | **5.25** (+3.99) | 42.00 (-1.51) | **14.85** (+8.08) |
| Qwen3-8B-SFT | 9.68 | 64.79 | 20.37 | 5.17 | 45.48 | 8.00 |
| **VerifyMAS-8B-SFT** | **12.17** (+2.49) | 60.19 (-4.60) | **29.94** (+9.57) | **5.21** (+0.04) | 40.09 (-5.39) | **13.35** (+5.35) |

### 消融实验
基于 Qwen2.5-7B-Instruct 探讨了“错误优先 vs. 智能体优先”以及“假设验证 vs. 普通指示”的结构有效性：

| 变体架构 | 范式机制 | Aegis Pair-μF1 | Aegis Error-μF1 | Who&When Pair-μF1 | Who&When Error-μF1 | 全局平均分 |
|---|---|---|---|---|---|---|
| Direct-Error | 错误优先 / 无CoT直出 | 4.20 | 12.24 | 0.68 | 0.69 | 11.83 |
| CoT-Error | 错误优先 / 含CoT推理 | 4.31 | 11.76 | 5.30 | 6.23 | 14.14 |
| DPR | 联合预测 / 直接输出对 | 5.23 | 13.93 | 1.21 | 1.95 | 13.51 |
| Direct-Agent | 智能体优先 / 无CoT直出 | 4.79 | 13.27 | 0.60 | 1.27 | 12.42 |
| CoT-Agent | 智能体优先 / 含CoT推断 | 5.02 | 14.96 | 2.31 | 3.64 | 12.43 |
| **VerifyMAS** | **假设检验 / 三值验证+定位** | **5.89** | **25.07** | **5.83** | **13.33** | **18.81** |

### 关键发现
- **全局与混合型错误提升最为突出**：细粒度分类评估显示，VerifyMAS 在全局错误（如跨步目标漂移 FM-2.3、历史遗忘 FM-1.4）和混合错误（如隐藏关键信息 FM-2.4、不一致推理 FM-2.6）上的 Pair-F1 改善幅度远超局域单智能体错误。这有力证实了脱离单体局部日志、以全轨迹做假设检验的优越性。
- **召回率实现量级跃升**：在 Aegis-Bench 上，各类基座模型接入 VerifyMAS 后，Pair-level 微观召回率从普遍不足 5% 跃升至 20%~48%（例如 Qwen2.5-14B 从 4.43% 升至 48.83%），证实了解耦搜索空间彻底打破了原先联合预测的保守漏检困境。
- **高效低延迟**：推理耗时分析表明，VerifyMAS 在保持极低推理耗时的同时取得了最强性能，未引入冗余的自省回环，具有极高的工程落地性价比。

## 亮点与洞察
- **从“人肉排查”转向“事理假设检验”**：巧妙借用了自然语言推理（NLI）中的三值逻辑（Entail/Neutral/Contradict），把复杂的开集多智能体故障溯源转化为可闭环的命题真伪验证，从数学上消解了智能体数目动态变动引发的组合爆炸。
- **严密的反向证据与难负例构建机制**：微调方案并非盲目随机采样负例，而是基于词汇线索的反驳检验与错误分类邻近图注入高质量对抗样本，赋予了判别模型区分“确定未发生”与“证据不充分”的认知能力。
- **高可迁移性的即插即用架构**：该方法完全独立于具体多智能体通信拓扑（无论是辩论、分层还是流水线协作），且同时在开源小模型与前沿闭源 API 模型上取得稳健增益，极易迁移部署到智能体监控网关或测试基座中。

## 局限与展望
- **作者承认的局限**：在极端复杂的多步交互轨迹中，基于验证的机制偶尔会倾向于给出略显激进的预测（偏高的召回伴随部分精度折损），偶发假阳性判定。
- **实验假设与泛化局限**：当前的假设验证严重依赖预先定义好的错误分类体系（Taxonomy），当面对新型未知系统故障（Out-of-Taxonomy failures）时，固定假设模板难以无缝自适应覆盖。
- **改进方向**：探索分层假设生成机制，结合强化学习或测试时计算（Test-Time Compute）动态推演细粒度假设；同时引入执行环境的外部确定性工具反馈，作为验证阶段的物理接地证据补充。

## 相关工作与启发
- **vs Aegis (Kong et al., 2025)**: Aegis 提出了故障体系并依赖直接对预测或对比学习微调（DCL），容易陷入局部行为偏差；本文则提出全轨迹错误假设检验，Pair-F1 在微调设置下从 8.33% 提升至 11.93%（+43% 相对增益）。
- **vs Who&When (Zhang et al., 2025d)**: Who&When 聚焦于定位关键故障发生步与责任人，但依赖智能体优先推断；VerifyMAS 证明了“错误优先”策略在跨系统 OOD 场景下具备更强大的泛化适应能力。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 提出错误优先的假设检验范式，巧妙借用 NLI 三值机制化解多智能体归因组合爆炸。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 6 类框架、两大代表性基准、涵盖开源/闭源 7 大主流基座及微调消融。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密，形式化定义清晰，反事实微调设计与案例论证详实。
- 价值: ⭐⭐⭐⭐☆ 为长程复杂多智能体协同系统的稳定性监控与自动调试提供了极佳的落地范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] CASPIAN: Online Detection and Attribution of Cascade Attacks in LLM Multi-Agent Systems](https://papernotes.org/NeurIPS2026/llm_agent/caspian_online_detection_and_attribution_of_cascade_attacks_in_llm_multi_agent_s/)
- [\[NeurIPS 2026\] Tracing Agentic Failure from the Flow of Success](tracing_agentic_failure_from_the_flow_of_success.md)
- [\[NeurIPS 2026\] Fisher-R1: Training LLM Agents for Reliable Hypothesis Testing](fisher-r1_training_llm_agents_for_reliable_hypothesis_testing.md)
- [\[NeurIPS 2026\] Beyond LLM-Based Reasoning: Lightweight GNNs for Agent Failure Attribution](https://papernotes.org/NeurIPS2026/llm_agent/beyond_llm_based_reasoning_lightweight_gnns_for_agent_failure_attribution/)
- [\[NeurIPS 2026\] COOP2: Defining, Observing, and Repairing Cooperation in LLM Multi-Agent Systems](https://papernotes.org/NeurIPS2026/llm_agent/coop2_defining_observing_and_repairing_cooperation_in_llm_multi_agent_systems/)

</div>

<!-- RELATED:END -->
