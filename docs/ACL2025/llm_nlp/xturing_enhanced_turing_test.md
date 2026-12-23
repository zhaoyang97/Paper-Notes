---
title: >-
  [论文解读] X-Turing: Towards an Enhanced and Efficient Turing Test for Long-Term Dialogue Agents
description: >-
  [ACL 2025][LLM 其他][Turing Test] 提出 X-Turing 框架，通过引入 burst 对话模式和伪对话生成技术来增强和高效化图灵测试，能够评估 LLM 在长期对话中的人类模仿能力，发现 LLM 随着对话轮次增加表现显著下降。 传统图灵测试在评估当代 LLM 的对话能力时存在三个关键局限性： 对话…
tags:
  - "ACL 2025"
  - "LLM 其他"
  - "Turing Test"
  - "Long-term Dialogue"
  - "Burst Dialogue"
  - "Dialogue Generation"
  - "Human Evaluation"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/xturing_enhanced_turing_test/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/xturing_enhanced_turing_test/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# X-Turing: Towards an Enhanced and Efficient Turing Test for Long-Term Dialogue Agents

**会议**: ACL 2025  
**arXiv**: [2408.09853](https://arxiv.org/abs/2408.09853)  
**代码**: [https://github.com/vickywu1022/X-Turing](https://github.com/vickywu1022/X-Turing)  
**领域**: 其他  
**关键词**: Turing Test, Long-term Dialogue, Burst Dialogue, Dialogue Generation, Human Evaluation  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/xturing_enhanced_turing_test/](https://papernotes.org/ACL2025/llm_nlp/xturing_enhanced_turing_test/)  

## 一句话总结

提出 X-Turing 框架，通过引入 burst 对话模式和伪对话生成技术来增强和高效化图灵测试，能够评估 LLM 在长期对话中的人类模仿能力，发现 LLM 随着对话轮次增加表现显著下降。

## 研究背景与动机

传统图灵测试在评估当代 LLM 的对话能力时存在三个关键局限性：

**对话模式僵化**：传统测试采用严格的 ping-pong 结构（一问一答），但现实中人们经常连续发送多条消息而不等待对方回复，这种 ping-pong 模式无法反映自然的交流方式。

**人力成本高昂**：需要人类全程参与与 AI 的对话，导致测试时长通常限制在十分钟以内，无法评估 LLM 在长期互动中的表现。长期对话中的一致性和连贯性对评估 LLM 至关重要，但目前缺乏可行的测试手段。

**时间度量不合理**：以分钟衡量测试时长忽略了不同参与者在阅读、思考和打字速度上的个体差异，可能导致评估偏差。

当前 GPT-4 等大模型在简短对话中表现出色，但在复杂和长期互动中的表现尚未被系统评估，这构成了本文的核心研究动机。

## 方法详解

### 整体框架

X-Turing 框架包含三个核心创新：

1. **Burst Dialogue 模式**：打破传统一对一的消息约束，允许用户和系统连续发送多条消息
2. **Pseudo-Dialogue Generation**：通过迭代式对话生成自动模拟长期人机交互
3. **X-Turn Pass-Rate 指标**：新的评估指标，量化 LLM 在不同对话轮次下通过图灵测试的概率

### 关键设计

#### Burst Dialogue 系统

为实现 burst 对话，系统采用三个同步工作的模块：

- **Input Listener**：持续收集用户消息
- **Model Caller**：调用 LLM 生成回复
- **Output Sender**：根据时间戳管理系统回复的发送

系统引入时间间隔 $t_1$ 等待用户完整表达后再处理。每条包含 $n$ 个字符的消息会在延迟 $d$ 后发送，其中：

$$d = \mathcal{N}(0.3, 0.03) \times n$$

这模拟了人类的阅读、思考和打字速度。

#### Chatbot 构建

基于真实社交平台的对话记录构建聊天机器人，而非手动编写人物档案。使用目标个体的历史对话（包含时间戳和消息内容）来提示 LLM，使其模仿目标人物的个性、语言风格和对话内容。

#### Pseudo-Dialogue Generation

为生成 $N = mn$ 轮伪对话：

1. 首先 LLM 生成 $n$ 个不同的话题 $T = \{t_1, t_2, \ldots, t_n\}$
2. 基于目标个体的对话历史 $H$，迭代提示 LLM 为每个话题生成 $m$ 轮对话
3. 生成的对话追加到对话历史 $H$ 中用于后续迭代
4. 不足 $m$ 轮时继续生成，超过则截断

伪对话融入 chatbot 的 prompt 后，人类只需再进行 $m_T$ 轮短期对话即可评估 LLM 在 $(N + m_T)$ 轮互动后的表现。这一设计基于序列位置效应（serial position effect）的心理学研究——序列的最后部分最容易被记住，因此先让 LLM 自行生成大量伪对话，再聚焦评估最后几轮真实人机对话。

### 损失函数 / 训练策略

本文不涉及模型训练，而是一个评估框架。核心评估指标 X-Turn Pass Rate 定义为：

$$\text{Pass Rate} = 1 - \frac{1}{N} \sum_{i=1}^{N} \left(\frac{C_i}{K}\right)$$

其中 $N$ 为对话对数，$K$ 为评判者数量，$C_i$ 为第 $i$ 对中正确识别人机对话的评判者数量。该指标越高表示 LLM 越具有人类特征。

## 实验关键数据

### 主实验

**测试设置**：
- 提供 100 轮对话历史作为上下文
- 评估 GPT-4、Claude-3-Sonnet、Qwen-110B 三个模型
- 25 个话题覆盖教育、科技、艺术等领域
- 10 个话题用于 ping-pong 对话，15 个用于 burst 对话
- 236 名母语人士作为人类评判者
- GPT-4 和 Qwen-110B 同时作为 LLM 评判者

**核心结果（Human-Judge Pass Rate）**：

| 模型 | 3-Turn | 10-Turn | 110-Turn |
|------|--------|---------|----------|
| GPT-4 | 51.9% | 38.9% | 13.3% |
| Claude-3-Sonnet | 51.8% | 32.1% | 7.1% |
| Qwen-110B | 44.6% | 22.7% | 1.1% |

**关键发现**：所有模型的通过率随对话轮次增加而显著下降，GPT-4 从 3 轮的 51.9% 降至 110 轮的 13.3%，Qwen-110B 更是从 44.6% 骤降至 1.1%。

### 关键发现

1. **短期 vs 长期表现差距**：LLM 在短期对话中初步可以"骗过"人类评判者（约 50% 通过率），但在长期对话中严重退化，说明 LLM 在维持长期一致性方面存在根本性不足。

2. **Burst vs Ping-pong 对话**：
    - GPT-4 在 ping-pong 模式下 3-Turn 通过率 56.2%，burst 模式下 49.1%
    - 长期对话中 burst 模式差距缩小，说明两种模式在长期评估中趋同

3. **LLM 评判者 vs 人类评判者**：LLM 评判者给出的通过率普遍高于人类评判者，特别是在长期对话中差异显著（如 GPT-4 在 110-Turn 人类评判 13.3% vs GPT-4 评判 36%），表明 LLM 评判者在此任务上不可靠。

4. **词数差异**：LLM 倾向于生成更长的回复，GPT-4 在 110 轮 ping-pong 中平均每条消息比目标人物多 3.5 个词，这成为被识别的重要线索。

## 亮点与洞察

1. **实用的评估框架创新**：通过伪对话生成大幅降低人工成本，使得评估 LLM 在 100+ 轮对话中的表现成为可能。传统方法需要人类全程参与，而本方法人类仅需参与最后几轮。
2. **Burst 对话模式贴近真实**：反映了即时通讯中人们连续发消息的自然习惯，比 ping-pong 更具生态效度。
3. **强有力的否定结论**：实验清晰表明当前 LLM 无法通过长期图灵测试，随着对话推进一致性快速崩溃——这一发现对理解 LLM 能力边界极具价值。
4. **X-Turn Pass Rate 指标**：以对话轮次而非时间来衡量，消除了个体差异的影响，是一个更公平的评估维度。

## 局限性

1. **目标人物多样性有限**：实验基于特定个体的社交平台聊天记录，可能不够多样化，不同个性和文化背景下结论可能不同。
2. **伪对话质量**：伪对话由 LLM 自身生成，其质量和真实性可能影响后续评估的准确度，存在模型自我强化偏差的风险。
3. **评估偏向文本形式**：仅评估文本对话，未考虑语音、表情等多模态交流要素。
4. **LLM 评判者不可靠**：人类和 LLM 评判者之间的显著差异说明不能依赖 LLM 进行自动评估，但人类评判的成本又很高。

## 相关工作与启发

- **图灵测试变体**：Jones and Bergen (2024) 探索 LLM 能否通过图灵测试；本文将重点从"能否通过"扩展到"能坚持多久"。
- **角色扮演能力**：Wu et al. (2024b)、Li et al. (2023) 等工作在 LLM 的角色模仿方面，本文将其应用于图灵测试场景。
- **对话生成**：Soudani et al. (2024) 的合成对话技术为伪对话生成提供了基础。
- **启发**：该框架可扩展用于评估 LLM Agent 在长期任务执行中的一致性，不仅限于社交对话，还可用于长期客服、心理咨询等场景中的持续性评估。

## 评分

| 维度 | 分数 (1-5) |
|------|-----------|
| 创新性 | 4 |
| 技术深度 | 3 |
| 实验充分性 | 4 |
| 实用价值 | 4 |
| 写作质量 | 4 |
| 总体评分 | 3.8 |

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Beyond Dialogue: A Profile-Dialogue Alignment Framework Towards General Role-Playing Language Model](beyond_dialogue_a_profile-dialogue_alignment_framework_towards_general_role-play.md)
- [\[ICML 2026\] Position: The Turing-Completeness of Autoregressive Transformers Relies Heavily on Context Management](../../ICML2026/llm_nlp/position_the_turing-completeness_of_autoregressive_transformers_relies_heavily_o.md)
- [\[ACL 2025\] AXIS: Efficient Human-Agent-Computer Interaction with API-First LLM-Based Agents](axis_efficient_human-agent-computer_interaction_with_api-first_llm-based_agents.md)
- [\[ACL 2025\] Substance over Style: Evaluating Proactive Conversational Coaching Agents](proactive_conversational_coaching.md)
- [\[ACL 2025\] SCULPT: Systematic Tuning of Long Prompts](sculpt_systematic_tuning_of_long_prompts.md)

</div>

<!-- RELATED:END -->
