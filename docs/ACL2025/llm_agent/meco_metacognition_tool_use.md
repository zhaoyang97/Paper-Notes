---
title: >-
  [论文解读] Adaptive Tool Use in Large Language Models with Meta-Cognition Trigger
description: >-
  [ACL 2025][LLM Agent][工具使用] 提出 MeCo（Meta-Cognition Trigger），通过表示工程从 LLM 内部提取"元认知信号"——模型对自身能力的自我评估——来自适应决定是否需要调用外部工具，无需微调且计算开销极小，在多个骨干模型和基准上显著改善工具使用决策的准确性。
tags:
  - "ACL 2025"
  - "LLM Agent"
  - "工具使用"
  - "元认知"
  - "自我评估"
  - "表示工程"
  - "自适应决策"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_agent/meco_metacognition_tool_use/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_agent/meco_metacognition_tool_use/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Adaptive Tool Use in Large Language Models with Meta-Cognition Trigger

**会议**: ACL 2025  
**arXiv**: [2502.12961](https://arxiv.org/abs/2502.12961)  
**代码**: 无 (Huawei)  
**领域**: LLM Agent  
**关键词**: 工具使用, 元认知, 自我评估, 表示工程, 自适应决策  
**网页版**: [https://papernotes.org/ACL2025/llm_agent/meco_metacognition_tool_use/](https://papernotes.org/ACL2025/llm_agent/meco_metacognition_tool_use/)  

## 一句话总结
提出 MeCo（Meta-Cognition Trigger），通过表示工程从 LLM 内部提取"元认知信号"——模型对自身能力的自我评估——来自适应决定是否需要调用外部工具，无需微调且计算开销极小，在多个骨干模型和基准上显著改善工具使用决策的准确性。

## 研究背景与动机
**领域现状**：LLM 通过外部工具（搜索引擎、计算器、代码解释器等）扩展能力。现有研究聚焦于扩展工具库和优化工具使用流程，但忽略了"何时使用工具"的决策问题。

**现有痛点**：(a) **无差别工具调用**导致不必要的延迟——很多查询 LLM 自己就能回答，不需要工具；(b) **工具错误风险**——外部 API 可能故障或返回错误结果，不必要的调用增加了出错概率；(c) 缺乏轻量级的工具使用决策机制。

**核心矛盾**：LLM 应在"自己知道"时直接回答（快而准）、在"自己不知道"时调用工具（慢但补充）——但模型如何判断自己是否"知道"？

**本文目标** 让 LLM 自我评估能力边界，自适应决定是否需要外部工具。

**切入角度**：将"元认知"（meta-cognition，关于认知的认知）从认知科学引入 LLM——用表示工程从中间层提取"模型知道自己知不知道"的信号。

**核心 idea**：从 LLM 的表示空间提取元认知信号→判断是否需要工具→自适应决策。

## 方法详解

### 整体框架
MeCo 包含三个组件：(1) **元认知信号提取**——用表示工程（RepE）从 LLM 中间层提取"确信/不确信"的认知信号；(2) **元认知探针训练**——在少量标注数据上训练轻量级线性分类器将信号量化为分数；(3) **双阈值决策策略**——用高/低两个阈值区分"确信不需要工具"/"确信需要工具"/"不确定"三种状态。

### 关键设计

1. **元认知信号提取（Meta-Cognition via RepE）**:

    - 功能：从 LLM 的隐表示中提取"自知"信号
    - 核心思路：构造对比数据——LLM 能正确回答的问题（高元认知/不需要工具）vs 不能正确回答的问题（低元认知/需要工具），提取中间层表示的差异方向作为"元认知方向"
    - 设计动机：类似 GLoRE 用 RepE 提取推理模式——这里提取的是"自信/不自信"的模式

2. **元认知探针（Meta-Cognition Probe）**:

    - 功能：将隐层表示映射为元认知分数
    - 核心思路：在中间层提取的表示上训练一个线性回归/分类器，预测"LLM 是否能正确回答此查询"
    - 设计动机：线性探针高效且不需要修改模型参数

3. **双阈值决策策略**:

    - 功能：根据元认知分数做工具调用决策
    - 核心思路：设定高阈值 $\tau_h$ 和低阈值 $\tau_l$——分数 > $\tau_h$ 时"确信不需要工具"直接回答；< $\tau_l$ 时"确信需要工具"调用工具；中间区域做额外判断（如多次采样）
    - 设计动机：双阈值允许对不确定区域做更谨慎的处理，避免"一刀切"

### 损失函数 / 训练策略
- 探针用线性回归损失训练，数据量极小（数百个问题）
- **LLM 不需要微调**——完全是推理时的轻量级插件
- 将自适应 RAG 视为工具使用的特例——决定是否需要检索

## 实验关键数据

### 主实验

| 方法 | 正确决策率(↑) | 延迟减少(↑) | 最终准确率 |
|------|------------|----------|----------|
| 总是调用工具 | 100%调用 | 0% | 基线 |
| 不调用工具 | 0%调用 | 最大 | 低（部分问题无法回答） |
| 规则阈值（困惑度等） | 中 | 中 | 中 |
| **MeCo** | **最高** | **高** | **最高** |

### 消融实验

| 配置 | 效果 | 说明 |
|------|------|------|
| 不同中间层 | ~50%层最佳 | 与 GLoRE 发现一致 |
| 单阈值 vs 双阈值 | 双阈值更优 | 不确定区域需特殊处理 |
| 跨任务泛化 | 良好 | 元认知信号是通用的 |
| 作为自适应 RAG | 有效 | "何时检索"本质是工具决策 |

### 关键发现
- MeCo 显著减少了不必要的工具调用——同时保持甚至提升最终准确率
- 元认知信号在中间层最强且跨任务一致——验证了元认知是 LLM 的通用能力
- 在自适应 RAG 场景下也优于现有方法——"何时检索"和"何时用工具"是同一问题
- 计算开销极小——仅需一次额外的线性计算

## 亮点与洞察
- **"元认知"概念从认知科学到 LLM 的迁移**是核心贡献——给了 LLM "知道自己知不知道"的能力。
- 与 GLoRE 类似地使用表示工程但目标不同——GLoRE 激活推理能力，MeCo 激活自我评估能力——展示了 RepE 的通用性。
- **双阈值策略**比单阈值更实用——现实中"不确定"区域需要更谨慎的处理。
- 自适应 RAG 作为工具使用的特例——统一了两个看似不同的问题。
- 对部署 LLM Agent 的实际系统有直接价值——减少不必要的 API 调用降低延迟和成本。

## 局限与展望
- 探针训练需要"LLM 能/不能回答"的标注——获取这些标签需要运行 LLM
- 元认知信号的稳定性可能随模型更新而变化
- 仅验证了单工具决策——多工具选择场景未测试
- 双阈值需要手动调节

## 相关工作与启发
- **vs Self-RAG**: Self-RAG 训练 LLM 生成 reflection token 判断是否检索；MeCo 用 RepE 免训练——更高效
- **vs GainRAG**: GainRAG 判断段落是否有增益；MeCo 判断是否需要检索——上游决策
- **vs GLoRE**: 同用 RepE 但目标不同——GLoRE 激活推理，MeCo 激活自我评估
- 对 LLM Agent 的工具选择机制有重要参考

## 评分
- 新颖性: ⭐⭐⭐⭐ 元认知概念引入+RepE方法适配新颖
- 实验充分度: ⭐⭐⭐⭐ 多模型+多任务+消融+RAG场景
- 写作质量: ⭐⭐⭐⭐ 概念清晰，双阈值策略直观
- 价值: ⭐⭐⭐⭐⭐ 对LLM Agent实际部署有直接价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] ToolHop: A Query-Driven Benchmark for Evaluating Large Language Models in Multi-Hop Tool Use](toolhop_multi_hop_tool_use.md)
- [\[ICLR 2026\] ToolWeaver: Weaving Collaborative Semantics for Scalable Tool Use in Large Language Models](../../ICLR2026/llm_agent/toolweaver_weaving_collaborative_semantics_for_scalable_tool_use_in_large_langua.md)
- [\[ACL 2026\] Meta-Tool: Efficient Few-Shot Tool Adaptation for Small Language Models](../../ACL2026/llm_agent/meta-tool_efficient_few-shot_tool_adaptation_for_small_language_models.md)
- [\[ACL 2025\] FACT-AUDIT: An Adaptive Multi-Agent Framework for Dynamic Fact-Checking Evaluation of Large Language Models](fact_audit_factcheck.md)
- [\[ACL 2026\] Feedback-Driven Tool-Use Improvements in Large Language Models via Automated Build Environments](../../ACL2026/llm_agent/feedback-driven_tool-use_improvements_in_large_language_models_via_automated_bui.md)

</div>

<!-- RELATED:END -->
