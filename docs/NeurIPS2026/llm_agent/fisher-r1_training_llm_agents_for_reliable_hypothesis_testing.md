---
title: >-
  [论文解读] Fisher-R1: Training LLM Agents for Reliable Hypothesis Testing
distinctions: [Oral]
description: >-
  [NeurIPS 2026][LLM Agent][假设检验] 本文用真实数据基准 P-Bench 检查代码智能体的假设检验结果，并用合成任务和 z 空间结果奖励训练开放权重的 Fisher-R1；14B 版本在困难集 Strict 单次评测中取得 33.0%，但并非在所有指标上都领先。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "假设检验"
  - "统计推断"
  - "强化学习"
  - "科学发现"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/fisher-r1_training_llm_agents_for_reliable_hypothesis_testing/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/fisher-r1_training_llm_agents_for_reliable_hypothesis_testing/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Fisher-R1: Training LLM Agents for Reliable Hypothesis Testing

**会议**: NeurIPS 2026  
**arXiv**: [2608.07437](https://arxiv.org/abs/2608.07437)  
**领域**: 大模型智能体  
**关键词**: LLM Agent, 假设检验, 统计推断, 强化学习, 科学发现  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/fisher-r1_training_llm_agents_for_reliable_hypothesis_testing/](https://papernotes.org/NeurIPS2026/llm_agent/fisher-r1_training_llm_agents_for_reliable_hypothesis_testing/)  

## 一句话总结
本文用真实数据基准 P-Bench 检查代码智能体的假设检验结果，并用合成任务和 z 空间结果奖励训练开放权重的 Fisher-R1；14B 版本在困难集 Strict 单次评测中取得 33.0%，但并非在所有指标上都领先。

## 研究背景与动机
随着大语言模型编码与工具调用能力的飞速演进，构建能够自主探索数据集、编写分析脚本并生成科研报告的自主智能体（LLM Agents）成为数据科学和自动化科研探索的前沿热点。在医学临床试验、经济学政策评估与生物信息学等高风险实证科学领域，研究的核心基石是严谨的假设检验：研究人员提出科学假设，基于具体的数据分布与实验设计选择恰当的统计方法，计算 p 值并做出统计推断结论。若统计方法与数据内在假设不匹配，即便输出了极其精确的 p 值，也会推导出完全相反或虚假的科学发现。

然而，现存的通用数据分析基准（如 InfiAgent-DABench、DABStep、DA-Code 等）主要侧重于代码执行流的成功率或简单事实型指标（如均值计算、准确率匹配），未能考察智能体在统计方法选择上的有效性与推断结论的真实可靠性。当前的大模型在面对实际科学数据时，极其容易陷入“推理幻觉与统计陷阱”——例如在存在高杠杆异常值或异方差的数据中，前沿模型能够敏锐识别异常点，却依然机械套用普通的最小二乘线性回归（OLS），输出表面可运行、文本极流畅但推断完全错误的假阳性结论。这种方法层面的推断偏差，使自主科研发现面临严重的学术不可靠风险。

真实分析的参考答案难以规模化收集：论文通常只报告部分结果，而公开数据和代码需要重新整理与执行。**核心 idea：用 425 道真实任务组成独立评测基准 P-Bench，再用可核验的合成任务和 z 空间结果奖励训练开放权重的 Fisher-R1。**

## 方法详解

### 整体框架
Fisher-R1 面向的是开放式假设检验交互环境：给定科学问题描述、数据集以及数据上下文，智能体必须在受控的 R 代码沙箱中进行多轮交互（执行数据探索、前提检验、建模分析），并最终在 `<answer>` 块中输出所选统计方法、计算出的 p 值 $\hat{p}$ 以及是否拒绝原假设的决策 $\hat{\delta}$。

P-Bench 是独立的真实数据评测基准。笛卡尔积合成任务提供训练数据：五步教师轨迹用于 SFT 热启动，合成任务的隐藏参考答案用于计算 DAPO 的结果奖励。训练后的智能体按上述多轮协议接受评测，而不会看到真实评测答案。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    B["P-Bench 真实数据基准"] -->|评测输入| I["训练后的智能体<br/>多轮交互式 R 分析"]
    C["笛卡尔积合成任务"] --> D["SFT 热启动与结果奖励<br/>教师示范后用 DAPO 训练"]
    D --> I
    I --> O["所选方法、p 值与决策"]
    O --> V["Raw / Strict 评分"]
    B -->|隐藏评测答案| V
```

### 关键设计

**1. P-Bench 真实数据基准：从可追溯的分析提取参考答案**

425 道题来自 Harvard Dataverse、cBioPortal 和 Vanderbilt Biostatistics，涉及 Cox 比例风险回归、IV/2SLS、混合效应模型、Tobit/Probit、秩和检验等 17 类方法（单类不超过 19%）。经济学任务重跑存档脚本，生物学任务按论文方法在公开数据上重实现，生物统计学任务重跑课程分析。参考答案从执行日志提取，再由专家独立核查。确定性规则将需要复杂模型设定或带有挑战性数据扰动的题目划入 P-Hard（222 题），其余为 P-Easy（203 题）。

**2. 笛卡尔积合成任务：为训练提供可重复执行的答案**

训练数据沿统计方法、场景、样本量、效应量、提示风格和随机种子六个轴生成，覆盖 27 种方法与 8,642 道题。效应量包括零效应、经模拟校准的边界效应和中等效应；部分回归题加入缺失值或极端、无效观测。脚本对生成的数据运行参考方法，而非把生成时预设的参数当作答案；扰动变体按相应的数据处理协议重新计算答案。

**3. SFT 热启动与结果奖励：先学流程，再根据报告结果优化**

Claude-Sonnet-4.6 示范基础 EDA、深入 EDA、候选方法假设核查、方法选择与执行、结论五步。4,611 条轨迹中保留 3,851 条用于 CodeAct 格式的 SFT；要求轨迹有效、结论可解析且决策相符，若报告 p 值，还需显著性一致且在一个数量级以内。随后使用 DAPO 强化学习。由于较小的 p 值在原尺度上高度压缩，奖励用双侧标准正态分位数重标度，不假设原始数据正态：
$$z(p) = \Phi^{-1}(1 - p/2)$$
$$r_p(o) = \exp\left(-\frac{|\min\{z(\hat{p}), 5\} - \min\{z(p^*), 5\}|}{\sigma}\right),\quad \sigma = 1$$
总奖励结合了格式硬约束、p 值连续奖励（权重 $w_p=0.9$）以及假设检验方向决策奖励（权重 $w_c=0.1$）：
$$R(o) = \mathbb{I}_{\text{valid}}(o) \cdot \left(0.9 \cdot r_p(o) + 0.1 \cdot r_c(o)\right)$$
格式约束要求有推理、可执行代码和可解析的最终答案；$r_c$ 检查决策是否匹配参考答案。奖励不直接评分方法选择，也不独立验证报告的 p 值是否来自执行结果。

### 一个完整示例
附录 C.3.1 的合成任务给出两台服务器的 API 延迟（$n=200$），并提示延迟分布严重右偏。参考 Mann–Whitney 检验给出 $p\approx 0.018$，在 $\alpha=0.05$ 时拒绝原假设；对同一份样本使用 Welch t 检验得到约 0.07，决策与参考相反。例子展示的是两种分析的差异，不是 Fisher-R1 或某个基线的实测交互轨迹。

### 损失函数 / 训练策略
SFT 阶段针对 3,851 条轨迹进行掩码自回归损失优化，仅优化助手角色输出的思维与动作 Token，训练 3 个 epoch（学习率 $1\times 10^{-5}$，warmup 0.1）。RL 阶段基于 DAPO 框架，在单个 H200 节点上训练 1 个 epoch，采样组大小 $G=8$。采用非对称概率裁剪边界 $(\epsilon_\ell, \epsilon_h) = (0.20, 0.28)$，对产生正向优势值的轨迹给予更大的更新步长，并结合动态采样剔除组内方差 $\sigma_q^2 = 0$ 的退化样本批次。

## 实验关键数据

### 主实验
**Raw** 要求最终决策与 $\alpha=0.05$ 下的参考答案一致，无法解析的尝试判错；**Strict** 还要求未截断的 z 距离 $|z(\hat p)-z(p^*)|<0.5$。评估指标采用 3 次独立采样的 pass@1（均值±标准差）与 pass@3（至少一次成功）。

| 模型 | 参数量 | P-Easy Raw (pass@1) | P-Easy Strict (pass@1) | P-Hard Raw (pass@1) | P-Hard Strict (pass@1) | P-Hard Strict (pass@3) |
|---|---|---|---|---|---|---|
| **GPT-5.4** (Proprietary) | - | 92.9 ± 1.0 | 64.7 ± 3.3 | 58.3 ± 0.9 | 30.5 ± 1.6 | 39.2 |
| **DeepSeek-V4-Pro** | - | 70.9 ± 0.5 | 54.2 ± 0.5 | 46.8 ± 1.2 | 26.3 ± 3.0 | 42.5 |
| **GPT-OSS** | 120B | 48.1 ± 4.3 | 26.3 ± 3.6 | 37.4 ± 4.3 | 18.2 ± 3.5 | 38.7 |
| **Qwen-3-Coder** | 30B | 76.9 ± 2.2 | 45.0 ± 1.1 | 59.8 ± 0.9 | 27.8 ± 1.8 | 36.0 |
| **Qwen-3** | 32B | 82.8 ± 0.0 | 46.1 ± 1.7 | 58.4 ± 0.7 | 27.2 ± 0.7 | 38.7 |
| **DataMind** | 14B | 69.0 ± 5.2 | 39.6 ± 3.0 | 48.2 ± 2.1 | 22.1 ± 1.2 | 33.8 |
| **Qwen-2.5-Coder (Backbone)** | 14B | 78.5 ± 1.2 | 41.4 ± 2.5 | 51.5 ± 4.3 | 23.7 ± 1.6 | 33.3 |
| **Fisher-R1-7B** (Ours) | 7B | 87.0 ± 1.6 | 65.7 ± 1.2 | 63.4 ± 2.5 | 30.6 ± 1.2 | 44.1 |
| **Fisher-R1-14B** (Ours) | 14B | 87.4 ± 1.9 | 64.2 ± 0.6 | **65.8 ± 0.8** | **33.0 ± 1.7** | **45.5** |

### 消融实验
基于 Qwen-2.5-Coder-7B 骨干网络，验证 SFT 热启动与 DAPO 强化学习各自及协同的效果：

| 配置 | P-Easy Raw (pass@1) | P-Easy Strict (pass@1) | P-Hard Raw (pass@1) | P-Hard Strict (pass@1) | 说明 |
|---|---|---|---|---|---|
| Qwen-2.5-Coder-7B (Base) | 61.4 ± 8.5 | 36.3 ± 5.5 | 37.5 ± 2.8 | 13.2 ± 0.5 | 原始基座模型，推断方差极大 |
| + DAPO 直接强化学习 | 81.6 ± 2.8 | 44.4 ± 0.9 | 52.3 ± 3.6 | 25.2 ± 0.8 | 无 SFT 探索效率受限，Strict 提升受阻 |
| + SFT 单独微调 | 51.6 ± 6.1 | 30.2 ± 4.6 | 33.5 ± 3.9 | 14.3 ± 1.1 | 仅学到格式，未学到稳健的统计判断 |
| **+ SFT + DAPO (Full)** | **87.0 ± 1.6** | **65.7 ± 1.2** | **63.4 ± 2.5** | **30.6 ± 1.2** | 联合训练取得全指标最佳表现与极高稳定性 |

### 关键发现
- **决策一致不等于数值一致**：GPT-5.4 在 P-Hard 的 pass@1 从 Raw 58.3% 降至 Strict 30.5%；这说明不少决策正确的报告未通过数值检查，不能直接归因为猜测或选错检验。
- **领先范围有限**：7B 和 14B 在表列 Strict 指标上超过所列大型开放模型；14B 的 P-Hard Strict pass@1 为 33.0%，但 P-Easy Strict pass@1 为 64.2%，低于 GPT-5.4 的 64.7%。
- **提示不近似重复**：用 text-embedding-3-small 计算研究问题与背景说明的 Top-5 近邻平均余弦相似度，评测到训练低于训练内部。这削弱了复用近重复提示的解释，但不能排除其他形式的重合。

## 亮点与洞察
- **将连续 p 值映射至正态 z-score 空间评分**：统计学中 p 值在接近 0 时呈现极度非线性敏感性，用 $z = \Phi^{-1}(1 - p/2)$ 减轻极小 p 值在原尺度上被挤在一起的问题；奖励截断后仍不会区分极端尾部的所有差异。
- **R 语言生态的专业性选取**：团队明确指出了 Python 生态在 Cox 模型、IV/2SLS 及复杂多水平混合模型方面参数默认值不一致的痛点，统一采用学术界金标准 R 语言构建交互沙箱，确保了科研推断的专业对齐。
- **可复用的实证科研任务自动化挖掘流**：利用大模型解析已发表顶刊论文与复现代码脚本生成任务的流程，为未来拓展计量经济学与临床试验自动化复核工具提供了极为扎实的范式。

## 局限与展望
- **局限于单假设检验**：当前 P-Bench 与 Fisher-R1 聚焦于单次独立假设检验场景，未涵盖多重假设检验校正（如 FDR、Bonferroni 校正）及复杂的因果推断图网络。
- **缺乏不确定性表达机制**：模型在输出结果时仍然倾向于给出确定性的单一决策，缺乏对“多种统计方法均合理但结论不一致”时模型选择不确定性的量化能力。
- **人工监督**：作者将 Fisher-R1 定位为评估与监督工具，可以辅助发现方法错误，但不能替代统计专家，也可能给薄弱结论带来虚假的可信度。

## 相关工作与启发
- **vs DABStep / InfiAgent-DABench**: 传统数据分析智能体基准只检验代码能否执行成功或返回简单标量统计值，忽视了假设检验推断的有效性；P-Bench 检查报告的 p 值和决策能否匹配参考分析，而不是独立审核方法。
- **vs StatQA**: StatQA 仅以多项选择题形式考察 LLM 静态选择统计检验的能力，缺乏在真实复杂脏数据上的多轮代码交互与端到端计算检验；Fisher-R1 是真正的代码交互型 Agent。
- **vs DeepSeek-R1 / DAPO**: 将数学与编程代码验证中的逻辑推理强化学习范式，成功拓展至实证科学中“无绝对闭式真值但有严密推断假设”的统计学高难度领域。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ [首次系统剖析并攻克 LLM Agent 代码正确却统计推断错误的隐蔽瓶颈]
- 实验充分度: ⭐⭐⭐⭐⭐ [构建 425 个跨经济、生物、医学的专家审计金标准数据集，对比多种开放权重与闭源模型]
- 写作质量: ⭐⭐⭐⭐⭐ [逻辑严丝合缝，公式精炼切中机制核心，图表详实自洽]
- 价值: ⭐⭐⭐⭐⭐ [对自动化科学探索（AI for Science）和科研结论可复现性具有里程碑式的指导意义]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] VerifyMAS: Hypothesis Verification for Failure Attribution in LLM Multi-Agent Systems](verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi-agent_sys.md)
- [\[NeurIPS 2026\] VisionCreator-R1: A Reflection-Enhanced Native Visual-Generation Agentic Model](https://papernotes.org/NeurIPS2026/llm_agent/visioncreator_r1_a_reflection_enhanced_native_visual_generation_agentic_model/)
- [\[NeurIPS 2026\] Quest: Training Frontier Deep Research Agents with Fully Synthetic Tasks](quest_training_frontier_deep_research_agents_with_fully_synthetic_tasks.md)
- [\[NeurIPS 2026\] PROBE: Learning to Audit Policy Compliance in Tool-Using LLM Agents](https://papernotes.org/NeurIPS2026/llm_agent/probe_learning_to_audit_policy_compliance_in_tool_using_llm_agents/)
- [\[NeurIPS 2026\] TIER: Trajectory-Invariant Execution Rewards for Multi-Step Tool Composition](https://papernotes.org/NeurIPS2026/llm_agent/tier_trajectory-invariant_execution_rewards_for_multi-step_tool_composition/)

</div>

<!-- RELATED:END -->
