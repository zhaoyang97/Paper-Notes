---
title: >-
  [论文解读] WebThinker: Empowering Large Reasoning Models with Deep Research Capability
description: >-
  [NeurIPS 2025][LLM推理][深度研究] WebThinker赋予大型推理模型(LRM)自主的网络搜索与导航能力，通过Think-Search-Draft策略实现推理、信息采集与报告生成的无缝交织，经RL优化后在复杂推理与科学报告生成任务上超越o1与Gemini。 LRM知识孤岛：o1/DeepSeek-R1等…
tags:
  - "NeurIPS 2025"
  - "LLM推理"
  - "深度研究"
  - "Web导航"
  - "交互搜索"
  - "DPO训练"
  - "多步推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_reasoning/webthinker_empowering_large_reasoning_models_with_deep_research_capability/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_reasoning/webthinker_empowering_large_reasoning_models_with_deep_research_capability/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# WebThinker: Empowering Large Reasoning Models with Deep Research Capability

**会议**: NeurIPS 2025  
**arXiv**: [2504.21776](https://arxiv.org/abs/2504.21776)  
**代码**: [GitHub](https://github.com/RUC-NLPIR/WebThinker)  
**领域**: 其他  
**关键词**: 深度研究, Web导航, 交互搜索, DPO训练, 多步推理  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_reasoning/webthinker_empowering_large_reasoning_models_with_deep_research_capability/](https://papernotes.org/NeurIPS2025/llm_reasoning/webthinker_empowering_large_reasoning_models_with_deep_research_capability/)  

## 一句话总结
WebThinker赋予大型推理模型(LRM)自主的网络搜索与导航能力，通过Think-Search-Draft策略实现推理、信息采集与报告生成的无缝交织，经RL优化后在复杂推理与科学报告生成任务上超越o1与Gemini。

## 研究背景与动机
**LRM知识孤岛**：o1/DeepSeek-R1等推理模型依赖静态参数知识，难以应对动态知识密集任务、无法生成综合性研究报告

**RAG的局限**：标准RAG流程静态预定义，缺乏LRM与搜索引擎的紧密交互，决策能力受限

**开源缺口**：OpenAI/Google/xAI的深度研究系统多为闭源，学术界缺乏可复现的开源框架

**核心需求**：在复杂实际推理中，模型需动态感知知识缺口、自主搜索、持续更新推理状态

## 方法详解

### 整体框架
WebThinker双模态设计：
1. **问题求解模式**：装配深度网络浏览器，在推理遇知识缺口时触发web搜索
2. **报告生成模式**：集成Think-Search-Draft策略，边搜索边思考边撰写报告

### 关键设计
**深度网络浏览器组件**$\mathcal{T}_{exp}$：
- **搜索工具**$\mathcal{T}_s$：给定查询$q_s$检索相关网页
- **导航工具**$\mathcal{T}_n$：点击链接或按钮与页面交互，支持多跳导航
- **递归推理**：浏览器生成自身推理链$\mathcal{R}_e$决策是深入导航还是继续搜索

生成过程建模：
$$P(\mathcal{R}_e,\mathcal{O}_{exp}|q_s,\mathcal{D},I_e) = \prod_{t=1}^{T_e}P(\mathcal{R}_{e,t}|\mathcal{R}_{e,<t},q_s,\mathcal{D}_t,I_e)·P(\mathcal{O}_{exp}|\mathcal{R}_e,q_s,\mathcal{D},I_e)$$

**Think-Search-Draft策略**：
主LRM与助手LRM分工：
- **主LRM**：整体推理编排、决策搜索时机与搜索内容
- **助手LRM** $\mathcal{T}_{write}=\{\mathcal{T}_{draft}, \mathcal{T}_{check}, \mathcal{T}_{edit}\}$：实施文本操作
- **文档记忆**$\mathcal{M}$：积累所有浏览页面，为报告编写助手提供上下文检索

**在线DPO强化学习**：
数据构建采用三层优先级偏好：
1. **正确性优先**：正确答案/高质量报告优于错误/低质量
2. **工具效率**：相同正确性下，工具调用少优于多
3. **思考简洁**：相同工具调用数，输出简洁优于冗长(超过阈值$\gamma=1.5$)

构造偏好对$(\mathcal{R}_w, \mathcal{R}_l)$，采用标准DPO损失迭代优化：
$$\mathcal{L}_{DPO} = -\mathbb{E}[\log\sigma(\beta\log\frac{\pi_\theta(\mathcal{R}_w|I,q)}{\pi_{ref}(\mathcal{R}_w|I,q)} - \beta\log\frac{\pi_\theta(\mathcal{R}_l|I,q)}{\pi_{ref}(\mathcal{R}_l|I,q)})]$$

## 实验关键数据

### 复杂推理任务 - Pass@1准确度

| 模型 | GPQA(平均) | GAIA(平均) | WebWalkerQA(平均) | HLE(平均) |
|:---:|:---:|:---:|:---:|:---:|
| **基线模型** | | | | |
| Qwen2.5-32B | 43.4% | 13.6% | 3.1% | 6.2% |
| DeepSeek-R1-32B | 62.6% | 17.5% | 3.8% | 8.5% |
| QwQ-32B | 64.1% | 22.3% | 4.3% | 12.1% |
| **WebThinker结果** | | | | |
| WebThinker(32B) | **71.8%** | **39.2%** | **18.6%** | **28.4%** |
| 相对提升 | +14.5% | +76.0% | **+333%** | +135% |

### 报告生成任务(Glaive数据集)

| 方法 | 自动评估(GPT-Judge) | 人工评估内容准确 | 人工评估完整性 |
|:---:|:---:|:---:|:---:|
| Qwen2.5-32B-RAG | 52.0% | 58% | 71% |
| DeepSeek-R1(纯推理) | 56.3% | 62% | 68% |
| WebThinker | **68.7%** | **79%**| **92%** |
| Grok-3(闭源基准) | 64.2% | 76% | 88% |

### 关键发现
1. **GAIA超76%提升**：WebThinker相对最强基线(QwQ)提升76%，说明web交互关键性
2. **HLE跨越式进展**：在最难frontier math任务上超越Gemini-2.0，说明搜索助力推理的阈值效应
3. **报告质量全面优越**：内容准确性与完整性双重超越闭源系统，展示开源方案可行性

## 亮点与洞察
1. **架构创新**：首次实现LRM与web搜索的深度集成，打破知识孤岛
2. **DPO优化**：多层级偏好设计(正确性-效率-简洁性)自动诱导理想工具使用模式
3. **开源赋能**：释放代码与数据，为学术界提供可复现的深度研究框架
4. **实际效用**：报告生成超绝对化系统，验证序列思考+webbing的相乘效应

## 局限性
1. 搜索环境依赖Wikipedia/实时网页准确性，不同环境上表现未测
2. 报告多阶评估仍需人工验证，自动评价指标有限
3. 推理长度与搜索步数trade-off分析不深入，最优分配策略未明确

## 相关工作
- 大型推理模型(o1/DeepSeek-R1/QwQ)与测试时计算缩放
- 检索增强生成(RAG)与多步推理
- 强化学习应用于LLM对齐与工具使用

## 评分
⭐⭐⭐⭐⭐

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] RealMath: A Continuous Benchmark for Evaluating Language Models on Research-Level Mathematics](realmath_a_continuous_benchmark_for_evaluating_language_models_on_research-level.md)
- [\[NeurIPS 2025\] VideoRFT: Incentivizing Video Reasoning Capability in MLLMs via Reinforced Fine-Tuning](videorft_incentivizing_video_reasoning_capability_in_mllms_via_reinforced_fine-t.md)
- [\[NeurIPS 2025\] ProofSketch: Efficient Verified Reasoning for Large Language Models](proofsketch_efficient_verified_reasoning_for_large_language_models.md)
- [\[NeurIPS 2025\] DisCO: Reinforcing Large Reasoning Models with Discriminative Constrained Optimization](disco_reinforcing_large_reasoning_models_with_discriminative_constrained_optimiz.md)
- [\[NeurIPS 2025\] Topology of Reasoning: Understanding Large Reasoning Models through Reasoning Graph Properties](topology_of_reasoning_understanding_large_reasoning_models_through_reasoning_gra.md)

</div>

<!-- RELATED:END -->
