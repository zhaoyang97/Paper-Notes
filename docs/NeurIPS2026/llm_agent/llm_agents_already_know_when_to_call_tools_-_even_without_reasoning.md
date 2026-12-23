---
title: >-
  [论文解读] LLM Agents Already Know When to Call Tools - Even Without Reasoning
description: >-
  [NeurIPS 2026][LLM Agent][工具调用决策] 本文揭示了大语言模型智能体内部隐状态在生成前已高度编码工具调用必要性（AUROC 达 0.89–0.96），但生成过程未能转化为自洽动作；据此提出 Probe&Prefill 轻量线性探测与预填充引导机制，在仅损失 1.7% 准确率下削减 48% 的工具调用。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "工具调用决策"
  - "智能体效率"
  - "隐层线性探测"
  - "引导式预填充 (Probe&Prefill)"
  - "When2Tool基准"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/llm_agents_already_know_when_to_call_tools_-_even_without_reasoning/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/llm_agents_already_know_when_to_call_tools_-_even_without_reasoning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LLM Agents Already Know When to Call Tools - Even Without Reasoning

**会议**: NeurIPS 2026  
**arXiv**: [2605.09252](https://arxiv.org/abs/2605.09252)  
**代码**: [https://github.com/Trustworthy-ML-Lab/when2tool](https://github.com/Trustworthy-ML-Lab/when2tool)  
**领域**: LLM Agent  
**关键词**: 工具调用决策, 智能体效率, 隐层线性探测, 引导式预填充 (Probe&Prefill), When2Tool基准  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/llm_agents_already_know_when_to_call_tools_-_even_without_reasoning/](https://papernotes.org/NeurIPS2026/llm_agent/llm_agents_already_know_when_to_call_tools_-_even_without_reasoning/)  

## 一句话总结
本文揭示了大语言模型智能体内部隐状态在生成前已高度编码工具调用必要性（AUROC 达 0.89–0.96），但生成过程未能转化为自洽动作；据此提出 Probe&Prefill 轻量线性探测与预填充引导机制，在仅损失 1.7% 准确率下削减 48% 的工具调用。

## 研究背景与动机
随着大语言模型智能体（LLM Agents）被广泛应用于多步规划、软件工程、深度调研与复杂现实任务，工具调用扩展了模型的能力边界。然而，现有的工具增强智能体普遍表现出“无节制调用工具”的倾向——即使模型自身参数知识或推理能力完全足以直接回答，智能体仍频繁触发外部计算器、搜索引擎或数据库 API。在长程多轮部署中，过度调用不仅成倍抬高了推理延迟，更造成了高昂的 API 账单成本。

面对这一问题，学术界此前的无微调缓解方案主要依赖两类手段：其一是提示工程（Prompt-only），通过系统提示告诫模型“谨慎调用”或“非必要不调用”；其二是行动前推理（Reason-then-Act，如 ReAct、Reflexion），强制模型在调用前显式口头输出自身是否需要工具的理由。然而，实验证明这两类策略均告失效：提示词的抑制是无差别的，在减少容易任务冗余调用的同时严重误伤了困难任务中的必要调用；而口头推理不仅额外消耗大量 Token 延迟，更常因大模型表达能力与动作执行的脱节导致严重失准。

这种失败揭示了一个悬而未决的根本认知矛盾：智能体过度调用工具，究竟是因为模型深层根本缺乏判断工具必要性的上下文理解，还是模型内部已经感知到边界却无法在自回归文本生成中正确自洽地表达出来？加州大学圣迭戈分校（UCSD）研究团队由此展开机理剖析。**核心 idea：构建严格界定工具调用必要性边界的 When2Tool 评测基准，利用线性探针证实模型在预生成隐状态中已高度内化工具必要性信号，并提出通过轻量探针读取信号并在响应开头注入引导语句的 Probe&Prefill 范式。**

## 方法详解

### 整体框架
本文首先构建了包含 18 个真实交互环境的 **When2Tool** 基准，涵盖计算规模（“我能算吗？”）、知识边界（“我知道吗？”）和执行可靠性（“我能可靠追踪吗？”）三大工具必要性分类，每个环境均设定简单（无须工具即可解）、中等（决策边界）和困难（必须借助工具）三档梯度难度。

在机理探究阶段，团队提取模型在输入序列最后一个 Token 处的预生成隐藏状态向量 $\mathbf{h} \in \mathbb{R}^d$，训练二分类线性探测器 $\mathbf{w}^\top \mathbf{h} + b$ 预测工具必要性。基于线性探针展现出的高 AUROC，团队进一步设计了 **Probe&Prefill** 无需微调的高效控制框架：在模型自回归生成前，轻量探针仅耗费 $<1\text{ms}$ 读取隐层表征并输出决策置信度；根据可调阈值，推理引擎直接在模型解码缓冲区预填充引导性前缀短语（如 `I can solve this directly without using a tool` 或 `I need to use a tool for this question`），从而强制模型沿着校准后的决策轨迹继续前向解码。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["任务输入与可用工具定义<br/>When2Tool 18 大环境多梯度难度"] --> B["最后输入 Token 隐状态提取<br/>提取预生成隐藏表示向量 h"]
    B --> C["线性探针解码隐式工具必要性<br/>逻辑回归分类器预测调用概率 P(tool)"]
    C --> D["动态阈值判断与文本预填充<br/>注入自洽引导词 I can solve directly / need tool"]
    D --> E["受控自回归解码与工具执行<br/>兼顾高准确率与低工具开销的 Pareto 前沿"]
```

### 关键设计

**1. When2Tool 基准架构：三维工具必要性与显式决策边界**

针对此前工具评测基准（如 ToolBench、Gorilla）默认假设“所有测试样例均必须调用工具”的严重缺陷，When2Tool 首次系统构建了具有清晰判定边界的环境集。基准覆盖 15 个单跳与 3 个多跳环境，将工具调用动机系统拆解为三类：
- **计算规模**：模型掌握运算法则，但操作数超出内部精确计算范围（如平凡加法 vs. 亿级大数相乘）；
- **知识边界**：知识是否沉淀在模型权重中（如常识事实 vs. 罕见历史冷僻日期）；
- **执行可靠性**：逻辑规则已知但多步符号追踪极易发生工作记忆崩溃（如单行打印 vs. 深层复杂递归模拟）。
每个环境通过精确参数控制生成容易、中等、困难三级样例，为算法提供了量化评估“工具过度调用”与“必要调用准确性”的完备金标准。

**2. 隐层表征探测剖析：解耦语言表达与隐式认知**

研究团队在冻结的 Transformer 顶层隐藏状态上训练逻辑回归探针。实验结果显示，即使是在 Reason-then-Act 模式下口头推理完全失败（如 Llama 模型虽长篇大论分析工具必要性却从未正确生成调用命令，导致准确率从 83% 暴跌至 47%）的模型，其预生成隐层状态的线性探测 AUROC 依然高达 0.894–0.964。这确凿证明了**大模型在内部深层表征上早已高度掌握自身是否需要调用工具的自知之明（Metacognition）**，其在终端执行上的盲目过度调用本质上是自回归文本生成通道与底层置信度表征之间的对齐解耦故障。

**3. Probe&Prefill 引导机制：极低开销的平滑 Pareto 前沿调控**

基于上述认知发现，Probe&Prefill 舍弃了开销巨大的微调（SFT）或耗费输出 Token 的多轮口头推理。在线推理阶段，线性探针在输入编码完成后以近乎零延迟（$<1\text{ms}$）计算工具必要性概率：
$$P(\text{need\_tool}) = \sigma(\mathbf{w}^\top \mathbf{h} + b)$$
通过设定决策阈值 $\tau$，直接在模型的回复起始端注入硬性引导前缀：若 $P \ge \tau$ 则预填充工具请求前缀，反之预填充直接求解前缀。该机制赋予了系统平滑调节工具预算与准确率平衡的连续旋钮，消除了传统 Prompt 模式下离散、折叠与非单调的病态震荡。

## 实验关键数据

### 1. 跨模型隐层工具必要性线性探测 AUROC
在 6 款前沿开源模型（Qwen3 家族与 Llama 家族）上的探测表现，证实隐层信号的普遍鲁棒性：

| 模型 | 总 AUROC ↑ | 探测准确率 (Acc) ↑ | Easy 难度 AUROC | Medium 难度 AUROC | Hard 难度 AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Qwen3-1.7B | 0.894 | 0.847 | 0.902 | 0.881 | 0.899 |
| Qwen3-4B | 0.932 | 0.871 | 0.941 | 0.923 | 0.932 |
| Qwen3-14B | 0.958 | 0.895 | 0.963 | 0.950 | 0.961 |
| Qwen3-32B | 0.964 | 0.904 | 0.970 | 0.958 | 0.965 |
| Llama-3.1-8B | 0.925 | 0.863 | 0.934 | 0.912 | 0.929 |
| Llama-3.3-70B | 0.961 | 0.912 | 0.968 | 0.955 | 0.960 |

### 2. 削减工具调用与准确率代价对比（以 Qwen3-14B 为代表）
定义 $\frac{\Delta\text{Acc}}{-\Delta\text{TC}}$ 为每减少一次工具调用所付出的准确率损失代价（绝对值越小越优）：

| 控制策略 | 全局 $\Delta\text{Acc}$ (%) | 全局 $\Delta\text{TC}$ (次/题) | 代价比 $\frac{\Delta\text{Acc}}{-\Delta\text{TC}}$ | Easy 任务代价比 | Hard 任务代价比 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Necessary (仅必要提示) | -1.0 | -0.06 | -16.8 | -3.5 | -44.4 |
| Necessary + Reason-then-Act | -15.8 | -0.82 | -19.2 | -8.5 | -32.9 |
| Sparse (节俭调用提示) | -8.4 | -0.46 | -18.4 | -11.3 | -31.5 |
| Sparse + Reason-then-Act | -19.7 | -1.00 | -19.6 | -8.8 | -34.7 |
| No Tool (禁用工具) | -28.7 | -0.71 | -40.5 | -25.2 | -60.4 |
| **Probe&Prefill (本文方法)** | **-1.7** | **-0.48** | **-3.6** | **-1.6** | **-3.4** |

相较于基线方法在减少工具调用时导致准确率断崖式下跌（代价比普遍在 -16 到 -40 之间），Probe&Prefill 将削减调用的准确率损失代价骤降至 **-3.6**，在削减约 48% 工具调用的同时仅牺牲 1.7% 的准确率。

### 3. 真实智能体检索评测（Search-o1 基准）
在具身真实搜索环境 Search-o1 上部署 Probe&Prefill，多轮网络搜索 API 调用量在零精度损失前提下大幅降低 **20%–56%**，证实了从合成基准到工业级 Agent 系统的强泛化迁移能力。

## 亮点与洞察
1. **解密“知行不合一”机理**：首次从表示机理层面澄清了大模型过度调用工具的本质不是表征信息缺失，而是生成采样中未能正确激活先验，打破了“必须依靠推理才能决定调用”的思维定势。
2. **轻量与可解释控制**：Probe&Prefill 完全避免了对基座大模型进行高昂且易导致灾难性遗忘的强化全微调（SFT），且探针权重直接提供了各维度特征权重的可解释性分析。

## 局限性与讨论
1. **白盒隐状态访问依赖**：方法需要提取最后 Token 处的模型隐藏激活层，因此无法直接应用于仅开放纯黑盒补全文本的商业 API 端点。
2. **多跳复杂调用场景迁移**：在包含 5 轮以上深层因果分支的多跳智能体系统中，单步初始探针需扩展为序列步进式局部状态探测。

## 评分
- 论文综合评分: 4.8 / 5.0
- 论文关注度: 4.7 / 5.0
- 代码完整度: 4.8 / 5.0
- 商业落地价值: 4.9 / 5.0
- 写作清晰度: 4.8 / 5.0

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] How Do Agentic LLMs Decide to Call Tools? A Tool-Call Vector Shaped by Suppression](https://papernotes.org/NeurIPS2026/llm_agent/how_do_agentic_llms_decide_to_call_tools_a_tool_call_vector_shaped_by_su/)
- [\[NeurIPS 2026\] To Call or Not to Call: Diagnosing Intrinsic Over-Calling Bias in LLM Agents](https://papernotes.org/NeurIPS2026/llm_agent/to_call_or_not_to_call_diagnosing_intrinsic_over-calling_bias_in_llm_agents/)
- [\[NeurIPS 2026\] AgentAbstain: Do LLM Agents Know When Not to Act?](agentabstain_do_llm_agents_know_when_not_to_act.md)
- [\[NeurIPS 2026\] Agentic Abstention: Do Agents Know When to Stop Instead of Act?](agentic_abstention_do_agents_know_when_to_stop_instead_of_act.md)
- [\[NeurIPS 2026\] Tools as Continuous Flow for Evolving Agentic Reasoning](https://papernotes.org/NeurIPS2026/llm_agent/tools_as_continuous_flow_for_evolving_agentic_reasoning/)

</div>

<!-- RELATED:END -->
