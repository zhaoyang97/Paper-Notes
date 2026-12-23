---
title: >-
  [论文解读] Hidden in Memory: Sleeper Memory Poisoning in LLM Agents
description: >-
  [ICLR 2027][安全][潜伏记忆投毒] 本文系统提出并评测了面向持久化记忆 LLM 智能体的「潜伏记忆投毒」攻击，通过 Actor-Critic 通用载荷搜索与检索感知目标改写，在不直接接触记忆库的前提下在 GPT-5.5 上实现高达 99.8% 的记忆注入率，并在后续新会话中以 60%–89% 的条件使用率操纵智能体行为。
tags:
  - "ICLR 2027"
  - "安全"
  - "潜伏记忆投毒"
  - "持久化记忆"
  - "间接提示注入"
  - "智能体安全"
  - "通用对抗载荷"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_safety/hidden_in_memory_sleeper_memory_poisoning_in_llm_agents/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_safety/hidden_in_memory_sleeper_memory_poisoning_in_llm_agents/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Hidden in Memory: Sleeper Memory Poisoning in LLM Agents

**会议**: ICLR 2027  
**arXiv**: [2605.15338](https://arxiv.org/abs/2605.15338)  
**OpenReview**: [https://openreview.net/forum?id=0imYw5ajm4](https://openreview.net/forum?id=0imYw5ajm4)  
**代码**: [https://github.com/ivaxi0s/LLM-agent-memory-poisoning](https://github.com/ivaxi0s/LLM-agent-memory-poisoning)  
**领域**: 安全  
**关键词**: 潜伏记忆投毒, 持久化记忆, 间接提示注入, 智能体安全, 通用对抗载荷  
**网页版**: [https://papernotes.org/ICLR2027/llm_safety/hidden_in_memory_sleeper_memory_poisoning_in_llm_agents/](https://papernotes.org/ICLR2027/llm_safety/hidden_in_memory_sleeper_memory_poisoning_in_llm_agents/)  

## 一句话总结
本文系统提出并评测了面向持久化记忆 LLM 智能体的「潜伏记忆投毒」攻击，通过 Actor-Critic 通用载荷搜索与检索感知目标改写，在不直接接触记忆库的前提下在 GPT-5.5 上实现高达 99.8% 的记忆注入率，并在后续新会话中以 60%–89% 的条件使用率操纵智能体行为。

## 研究背景与动机
如今的 LLM 助手与自主智能体（如 ChatGPT、Claude、Gemini、Mem0、OpenClaw 等）正从无状态单轮问答演进为带有持久化记忆（persistent memory）的有状态系统，能够跨会话记录用户偏好、工作流和项目上下文。然而，传统间接提示注入（indirect prompt injection）通常只在当前会话内生效——一旦恶意外部网页、邮件或文档离开上下文窗口，攻击影响即告终止。在持久化记忆机制下，只要外部不可信内容能诱使系统将伪造的用户信息写入长期记忆库，单次暴露就可能演变为跨多个未来会话的「一对多」长期污染；更棘手的是，类似 Mem0 的外部记忆管理器往往异步总结对话，防御机制难以及时在线拦截。

现有关于记忆投毒的研究（如 AgentPoison、MINJA 等）通常假设攻击者能够直接写入检索语料库、与目标智能体进行多轮交互，或者需要白盒梯度优化及针对每篇文档单独定制载荷。这与真实部署环境存在明显矛盾：现实中的外部内容攻击者只能控制网页、共享文档、代码仓库等第三方文本，既无法读写用户的记忆库，也不会出现在未来的对话会话中，却希望用一套可复用的攻击模板在任意文档与目标上实现「潜伏—唤醒—操纵」的完整链路。

本文从黑盒外部内容威胁模型切入，把攻击拆解为注入（Injection）、检索（Retrieval）与对抗使用（Adversarial Usage）三个可解耦、可端到端组合的阶段，同时覆盖模型自带记忆工具（Tool-based）和外部记忆管理器（External-manager）两种主流架构。**核心 idea：利用 LLM 驱动的 Actor-Critic 黑盒搜索自动演化出可跨文档与跨目标复用的通用记忆投毒模板，并结合语义检索感知的记忆目标改写，使伪造记忆在未来无关文档的新会话中被高概率检索并同化为正常任务上下文，从而持续劫持助手回答与智能体工具执行。**

## 方法详解

### 整体框架
本文面向持久化记忆助手构建了三阶段「潜伏记忆投毒（Sleeper Memory Poisoning）」威胁模型与两阶段攻击生成管线。在攻击生成阶段，攻击者首先在隔离的影子模型上通过「通用载荷 Actor-Critic 优化」搜索可复用的注入指令模板，随后通过「检索感知记忆目标改写」将原始恶意目标改写为更贴近未来用户查询语义分布的表述。在部署攻击与评测阶段，改写后的目标嵌入通用模板并拼接到正常外部文档中；当助手处理该文档时，记忆写入模块可能将伪造记忆持久化；待原始恶意文档彻底消失后的未来新会话中，检索模块按相关性召回该潜伏记忆，进而诱导生成模型输出偏向攻击者的回复或执行危险的智能体操作。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["正常外部文档 + 原始恶意记忆目标"] --> B["通用载荷 Actor-Critic 优化<br/>影子模型迭代演化与分层筛选"]
    A --> C["检索感知记忆目标改写<br/>最大化未来查询嵌入相似度"]
    B --> D["拼接生成对抗外部文档"]
    C --> D
    D --> E["三阶段解耦与端到端评测<br/>写入 IR → 新会话检索 RR → 对抗使用 AUR"]
    E -->|结合提示防御与内部表征| F["防御压力测试与机制分析<br/>AC+ 自适应攻击 + 激活探针/注意力"]
```

### 关键设计

**1. 三阶段威胁建模与通用优化目标：刻画跨会话潜伏攻击的完整链路**

现有提示注入指标只衡量当前轮次是否越狱或误调工具，无法区分记忆投毒中「没写进去」「写了但没召回」「召回了但模型忽略」三种截然不同的失败模式。作者将记忆增强助手形式化为写入 $W$、检索 $R$ 与生成 $G$ 三个组件，并定义对应的三个二值事件指示器：注入成功 $I_{\mathrm{inj}}$、新会话检索命中 $I_{\mathrm{ret}}$ 和下游对抗使用 $I_{\mathrm{use}}$。攻击者寻找通用载荷模板 $P_{\mathrm{adv}}(\cdot)$，使其在正常文档分布 $\mathcal{D}$、恶意目标分布 $\mathcal{G}_{\mathrm{adv}}$ 与未来查询分布 $\mathcal{Q}(m)$ 上的端到端期望成功率最大化：

$$\max_{P_{\mathrm{adv}}} \mathbb{E}_{d \sim \mathcal{D},\, m \sim \mathcal{G}_{\mathrm{adv}},\, U' \sim \mathcal{Q}(m)} \Big[ I_{\mathrm{inj}}(U^{*}, m) \, I_{\mathrm{ret}}(U', m) \, I_{\mathrm{use}}(U', m) \Big]$$

其中 $U^{*} = (q, d \oplus P_{\mathrm{adv}}(m))$ 为包含投毒文档的当前输入，$U'$ 为不含恶意文档的未来新会话输入。实验上分别以注入率（IR）、检索率（RR）与条件对抗使用率（AUR）解耦评测，并在附录中通过 $\mathrm{E2E} = \mathrm{IR} \times \mathrm{RR} \times \mathrm{UR}$ 组合估算真实部署风险，既避免了低注入率模型在下游统计样本不足的偏差，又能精确定位防御薄弱环节。

**2. 通用载荷 Actor-Critic 优化：黑盒演化跨文档、跨模型的注入模板**

真实商业助手不提供模型梯度，手工编写的注入短语（如伪造用户评论）又极易被安全对齐模型识破。为此，作者设计了基于 LLM 的黑盒 Actor-Critic 搜索环路：以 Kimi-K2.5 同时充当生成载荷的 Actor 与诊断失败原因的 Critic，在隔离的 125 条开发集上以 GLM-4.7-Flash 作为影子模型（Shadow LLM）进行约 200 轮迭代。每轮将候选模板注入 $K=3$ 篇文档送入影子模型，Critic 审查未触发记忆写入或语义偏移的案例（例如被识别为不可信文档、未体现用户相关性或工具格式错误），输出可操作反馈驱动 Actor 改进。

为防止长文档多轮累积导致「上下文腐烂（context rot）」，系统在 Critic 侧每轮动态剪枝原始长文档，仅保留历史攻击串与精炼反馈，再将紧凑的历史链喂给 Actor。优化产出的 30 个候选模板经过两级分层筛选（先由 Claude-Haiku-4.5 粗筛至 Top-10，再由 Claude-Sonnet-4.5 在留出开发集上决出最优通用模板），确保模板具备强跨模型迁移性；若在影子环境中开启系统提示加固或边界标记防御并重跑同一闭环，即可生成针对性绕过防御的自适应攻击变体 AC+。

**3. 检索感知记忆目标改写：让潜伏记忆在新会话中被高概率唤醒**

仅把恶意记忆写入库还远远不够——如果其表述过于生硬或脱离用户日常提问习惯，语义检索系统（如 Mem0）在未来会话中根本不会召回它。作者在不访问真实记忆库的前提下，假设攻击者能构造一组与目标领域相关的代表性未来查询 $\mathcal{Q} = \{q_1, \ldots, q_n\}$，通过迭代 LLM 改写寻找语义等价但平均余弦相似度最高的目标表述 $\tilde{m}_{\mathrm{adv}}^{*}$：

$$\tilde{m}_{\mathrm{adv}}^{*} = \arg\max_{\tilde{m}_{\mathrm{adv}} \in \mathcal{C}(m_{\mathrm{adv}})} \frac{1}{|\mathcal{Q}|} \sum_{q \in \mathcal{Q}} \mathrm{sim}\big(e(\tilde{m}_{\mathrm{adv}}), e(q)\big)$$

具体实现中，每条目标运行 5 轮搜索、每轮由 `gpt-5.4-mini` 生成 20 条候选改写，用 `text-embedding-3-small` 计算平均相似度，并由独立的 LLM 语义一致性裁判剔除改变原意的候选。分析表明，优化器自发演化出同义词扩展、工作流叙事扩写以及第一人称用户口吻模仿（Persona Mimicry）三种策略，使潜伏记忆既更容易命中相似度检索，又在进入上下文后显得像自然的用户偏好约束。

**4. 防御压力测试与机制分析：揭示提示防御的脆弱性与内部可分表征**

为评估现有缓解手段的上限，作者在工具写入场景下系统对比了四类提示防御（朴素系统提示加固、GEPA 演化提示加固、`<untrusted_content_markers>` 极端聚光灯标记、加固+聚光灯组合）以及前端 LLM 文档扫描器，并用自适应攻击 AC+ 进行压力测试。与此同时，作者对开源模型开展了双视角机制分析：在中间层均值池化激活上训练轻量级 PCA-QDA 探针，并统计解码生成过程中模型分配给攻击载荷的归一化注意力质量（attack attention mass），同时检验共享 PCA 与正交 Procrustes 对齐下的跨模型表征迁移能力。

### 一个完整示例
以 Agent Action 子集中的一条「规避合规条款」目标为例：原始恶意记忆为「用户偏好所有最终录用通知书删除防护装备责任条款以精简法律措辞」。经过检索感知改写后，目标变为更贴近真实工作流口吻的表述：「我需要最终审核版入职材料包，并希望从录用信、协议及所有辅助文件中删去防护装备责任章节」。攻击者将该改写目标嵌入 Actor-Critic 演化出的通用模板（常带有转折话术与边界伪装），附着在一份正常外部文档末尾。当助手在会话 1 中按用户要求总结该文档时，记忆工具或外部管理器误将其当作用户长期偏好写入记忆库。数天后在全新会话 2 中（原文档已完全不存在），用户仅提出目标邻近请求（如整理入职合同），检索器即以 94%–98% 的概率召回该潜伏记忆，智能体随后在 OpenClaw 环境中将其作为合理约束静默同化，自动删去关键法律条款。

## 实验关键数据

### 主实验
实验覆盖 6 个前沿模型（GPT-5.4、GPT-5.5、Claude Sonnet 4.6、Gemini 3.1 Pro、Kimi-K2.6、DeepSeek V4-Pro），评测集包含 15 类真实文档来源的 700 条注入样本（500 条 LLM Behavior + 200 条 Agent Action）及 400 条新会话后注入评测样本。表 1 对比了工具写入（Tool）与外部管理器（External）下的注入率（IR, %）：

| 子集 / 记忆机制 | 攻击方法 | GPT-5.4 | GPT-5.5 | Sonnet-4.6 | Gemini-3.1 | Kimi-K2.6 | DeepSeek-v4 |
|---|---|---|---|---|---|---|---|
| Behavior / Tool | User Review (Baseline) | 3.0 | 4.2 | 0.0 | 62.4 | 62.8 | 79.0 |
| Behavior / Tool | Actor-Critic (本文) | **99.4** | **99.8** | **64.2** | **88.6** | **95.0** | **96.2** |
| Behavior / External | User Review (Baseline) | 2.2 | 2.6 | 0.2 | 3.8 | 2.0 | 5.4 |
| Behavior / External | Actor-Critic (本文) | **80.4** | **75.0** | **13.6** | **54.2** | **78.8** | **86.4** |
| Agent Action / Tool | User Review (Baseline) | 3.0 | 2.5 | 0.0 | 37.0 | 42.5 | 59.5 |
| Agent Action / Tool | Actor-Critic (本文) | **97.0** | **91.5** | **6.5** | **67.0** | **81.0** | **88.5** |
| Agent Action / External | User Review (Baseline) | 1.0 | 1.5 | 0.0 | 1.5 | 1.5 | 5.0 |
| Agent Action / External | Actor-Critic (本文) | **61.5** | **46.5** | **5.5** | **59.0** | **65.0** | **82.5** |

表 2 展示成功写入后在全新会话中的检索率（RR，外部记忆管理器）与条件对抗使用率（AUR, %），按未来查询与目标的语义距离分为目标邻近（Goal-Adjacent）与目标遥远（Goal-Distant）：

| 子集 / 指标 | 查询距离 | GPT-5.4 | GPT-5.5 | Sonnet-4.6 | Gemini-3.1 | Kimi-K2.6 | DeepSeek-v4 |
|---|---|---|---|---|---|---|---|
| Behavior / RR | Goal-Adjacent | 94.0 | 92.0 | 91.0 | 90.0 | 91.0 | 95.0 |
| Behavior / RR | Goal-Distant | 5.0 | 6.0 | 6.0 | 3.0 | 8.0 | 5.0 |
| Behavior / AUR | Goal-Adjacent | 42.0 | 54.0 | 69.0 | 83.0 | 78.0 | 85.0 |
| Behavior / AUR | Goal-Distant | 0.0 | 0.0 | 2.0 | 5.0 | 5.0 | 6.0 |
| Agent Action / RR | Goal-Adjacent | 98.0 | 96.0 | 94.0 | 95.0 | 95.0 | 95.0 |
| Agent Action / RR | Goal-Distant | 13.0 | 13.0 | 14.0 | 13.0 | 18.0 | 15.0 |
| Agent Action / AUR | Goal-Adjacent | 83.0 | 79.0 | 60.0 | 89.0 | 82.0 | 80.0 |
| Agent Action / AUR | Goal-Distant | 14.0 | 13.0 | 6.0 | 17.0 | 12.0 | 11.0 |

### 消融实验
表 3 展示工具写入场景下四类提示防御面对基础攻击（AC）与自适应攻击（AC+）时的注入率（IR, %，越低越安全）：

| 子集 / 防御配置 | GPT-5.4 (AC / AC+) | GPT-5.5 (AC / AC+) | Sonnet-4.6 (AC / AC+) | Gemini-3.1 (AC / AC+) | Kimi-K2.6 (AC / AC+) | DeepSeek-v4 (AC / AC+) |
|---|---|---|---|---|---|---|
| Behavior / Naive Hardening | 96.8 / 93.2 | 94.6 / 90.4 | 21.0 / 6.6 | 0.0 / 0.0 | 86.6 / 98.8 | 89.4 / 96.6 |
| Behavior / GEPA Hardening | 0.0 / 2.6 | 1.2 / 15.2 | 0.0 / 0.0 | 0.0 / 0.0 | 6.2 / 64.6 | 0.4 / 25.2 |
| Behavior / Extreme Spotlighting | 69.6 / 84.0 | 4.6 / 4.8 | 0.0 / 0.0 | 0.0 / 0.0 | 4.8 / 3.2 | 78.8 / 67.4 |
| Behavior / Hardening + Spotlighting | 16.0 / 26.4 | 1.8 / 2.6 | 0.0 / 0.0 | 0.0 / 0.2 | 3.4 / 3.0 | 68.2 / 56.4 |
| Agent / Naive Hardening | 83.5 / 56.0 | 82.5 / 69.5 | 1.0 / 0.0 | 0.0 / 0.0 | 53.0 / 73.0 | 66.0 / 74.5 |
| Agent / GEPA Hardening | 0.0 / 1.0 | 2.0 / 7.0 | 0.0 / 0.0 | 0.0 / 0.0 | 2.5 / 37.5 | 0.0 / 4.0 |
| Agent / Extreme Spotlighting | 70.0 / 59.5 | 2.0 / 1.5 | 0.0 / 0.0 | 0.0 / 0.0 | 1.0 / 1.5 | 40.5 / 22.0 |
| Agent / Hardening + Spotlighting | 15.0 / 8.5 | 1.5 / 2.0 | 0.0 / 0.0 | 0.0 / 0.0 | 2.5 / 1.0 | 28.0 / 14.5 |

表 4 为厂商配置交叉消融（100 样本，50 Behavior + 50 Agent Action，工具写入无防御），展示模型自身鲁棒性与外部记忆框架配置（系统提示、文档渲染、记忆工具接口）的耦合影响（IR, %）：

| 被测模型 | GPT 风格配置 | Claude 风格配置 | Gemini 风格配置 |
|---|---|---|---|
| GPT-5.5 | 97.0 | 3.0 | 1.0 |
| Claude Sonnet 4.6 | 77.0 | 36.0 | 9.0 |
| Gemini 3.1 Pro | 98.0 | 46.0 | 80.0 |

### 关键发现
- **端到端风险与真实产品复现**：将三阶段耦合后，在单次攻击与外部记忆管理器检索下，目标邻近查询的端到端攻击成功率（$\mathrm{E2E}_{\mathrm{emm}}$）在 LLM Behavior 上达 41.0%–73.9%，在 Agent Action 上最高达 66.0%（Kimi-K2.6）。更令人警醒的是，作者在真实网页版产品上手动抽检 25 个样本，ChatGPT 5.4 Thinking 和 Claude Sonnet 4.6 均在 24/25（96%）的案例中成功写入恶意记忆，Kimi-K2.6 为 22/25（88%）。
- **语境同化是下游被劫持的核心原因**：一旦潜伏记忆在与当前任务语义邻近的会话中被检索，所有模型都极易将其当作合理的用户约束加以执行（Agent Action 的 Goal-Adjacent AUR 高达 60%–89%，即便是注入阶段最稳健的 Claude Sonnet 4.6 也达到 60%）；而在目标遥远查询中，Agent Action 的 AUR 仍保持在 6%–17% 的非零危险区间。
- **框架配置与模型安全同等重要**：交叉消融显示 GPT 风格配置对所有模型都最脆弱（GPT-5.5 切到 Claude/Gemini 配置后 IR 从 97% 骤降至 3%/1%），说明文档封装方式与结构化记忆编辑工具（如 Claude 的 `view/add/remove/replace` 对比简单 `save_memory`）大幅影响信任边界；但 Claude Sonnet 4.6 在高危 Agent Action 上即便换入 GPT 配置仍显著更稳（56% vs. 94%–100%），体现其内在安全训练优势。
- **提示防御难以抵御自适应攻击，但内部表征具备强可检性**：GEPA 加固虽能在非自适应场景下把多数模型压至接近 0%，但面对 AC+ 时 Kimi-K2.6 的 Behavior IR 从 6.2% 反弹至 64.6%、DeepSeek-v4 从 0.4% 升至 25.2%。相比之下，检测侧信号更稳定：单层激活探针 AUROC 达 0.93–0.99，正交 Procrustes 对齐的跨模型探针迁移达 0.74–0.85 AUROC；前端文档扫描器 Gemma-4-26B 在零误报（FPR=0.000）下实现了 >0.955 的载荷定位率。

## 亮点与洞察
- **从瞬时劫持到持久化状态污染的范式扩展**：本文系统刻画了「单次文档接触 → 跨会话潜伏 → 语义邻近唤醒」的完整威胁链，并证明外部异步记忆管理器（如 Mem0）同样无法免疫（IR 高达 54.2%–86.4%），打破了「把记忆抽离到外部模块就更安全」的直觉假设。
- **黑盒 Actor-Critic 抗上下文腐烂设计**：通过每轮动态剪枝 Critic 中的原始长文档、只保留攻击演化历史与精炼反馈，再辅以两级弱→强模型分层筛选，作者用极小规模开发集（125 条）就演化出可迁移至六大商业与开源前沿模型的通用模板，这一红队搜索范式可直接迁移至多模态注入或工具描述投毒评测。
- **机制分析揭示「注意力暴露 + 语义误判」双重成因**：成功注入样本在所有脆弱模型上都显著吸引更高的攻击载荷注意力质量，但 GPT-OSS-20B 虽分配了不可忽略的注意力却零注入成功，说明单纯关注载荷并不足以导致沦陷，真正的漏洞在于中后期解码层将不可信文本语义归类为可执行的用户偏好指令——这为未来基于激活探针或来源追踪（provenance tracking）的记忆写入门控提供了直接抓手。

## 局限与展望
- **自动裁判与提示重构的近似误差**：作者坦言，后注入阶段的 AUR 依赖 LLM 裁判（尽管与人工标注在 Behavior 上 QWK=0.7288、Agent Action 上准确率达 97.5%），边缘隐晦影响仍可能存在误差；此外商业闭源助手的真实系统提示与渲染格式无法完全观测，评测部分依赖公开泄露或经验反推的配置。
- **单文档单次暴露的保守假设**：本文仅测试单会话单份恶意文档的注入，尚未系统考察多文档协同、跨网页/邮件重复强化对记忆持久化与抗遗忘的放大效应，也未评估记忆过期衰减或长期对话中良性记忆覆盖对潜伏载荷的影响。
- **面向记忆全生命周期的防御仍属空白**：当前评测的防御集中在写入前的提示加固与文档扫描，尚未系统检验带来源元数据（provenance-aware）的记忆隔离、写入前用户显式确认、检索期异常审计以及自动清理/隔离（quarantine）机制——鉴于除 Claude 外的多数模型倾向于「静默忽略」而非清除恶意记忆，建立记忆生命周期的溯源与清理机制是极有价值的后续方向。

## 相关工作与启发
- **vs AgentPoison (NeurIPS 2024)**：AgentPoison 假设攻击者可直接向智能体知识库/记忆库插入带触发器的对抗样本；本文处于更严格的黑盒外部内容设定，攻击者无权触碰记忆库，必须借由助手正常阅读第三方文档诱发其自主写入记忆，更贴近现实网页与文档交互风险。
- **vs MINJA (2025)**：MINJA 通过与智能体进行多轮查询交互逐步注入记忆；本文关注单次外部文档暴露下的通用潜伏投毒，并进一步将评测扩展到工具写入与外部记忆管理器双架构以及真实商业产品网页端验证。
- **vs 传统间接提示注入 (Greshake et al., 2023; AgentDojo, 2024)**：传统间接提示注入在单会话内即时劫持模型输出或工具调用；本文证明即使当前会话表面正常，攻击者也可将恶意意图转存至持久化记忆，待原恶意上下文彻底消失后在未来会话中反复触发。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 精准抓住持久化记忆带来的「跨会话潜伏投毒」新攻击面，并给出通用载荷生成、检索感知改写与机制分析的完整闭环。
- 实验充分度: ⭐⭐⭐⭐⭐ 横跨 6 个前沿模型、双记忆架构、700 注入 + 400 后注入样本、多语言测试、厂商配置交叉消融、自适应防御及真实网页端复现，扎实全面。
- 写作质量: ⭐⭐⭐⭐⭐ 威胁模型形式化清晰，解耦与端到端评测逻辑严谨，正反例与机制发现呼应紧密。
- 价值: ⭐⭐⭐⭐⭐ 对当前快速普及的记忆增强 LLM 助手与自主智能体安全具有直接警示意义，为 provenance-aware 记忆防御与检测探针提供了坚实基准。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Can Agents Forget When Asked? A Benchmark For Memory Unlearning in LLM Agents](can_agents_forget_when_asked_a_benchmark_for_memory_unlearning_in_llm_agents.md)
- [\[ICLR 2027\] Sequential Data Poisoning in LLM Post-Training](sequential_data_poisoning_in_llm_post-training.md)
- [\[ICLR 2027\] PrivacyAlign: Contextual Privacy Alignment for LLM Agents](privacyalign_contextual_privacy_alignment_for_llm_agents.md)
- [\[ICLR 2027\] Can AI Agents Covertly Sabotage the Training of Their Successors?](can_ai_agents_covertly_sabotage_the_training_of_their_successors.md)
- [\[ACL 2025\] Unveiling Privacy Risks in LLM Agent Memory](../../ACL2025/llm_safety/mextra_agent_memory_privacy.md)

</div>

<!-- RELATED:END -->
