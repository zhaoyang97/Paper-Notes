---
title: >-
  [论文解读] FACT-AUDIT: An Adaptive Multi-Agent Framework for Dynamic Fact-Checking Evaluation of Large Language Models
description: >-
  [ACL 2025 (Long Paper, acl-long.17)][LLM Agent][Fact-Checking Evaluation] 提出FACT-AUDIT——一个基于重要性采样和多智能体协作的自适应动态事实核查评估框架，通过动态生成测试数据、迭代探测模型弱点、并同时评估verdict预测和justification质量，全面审计LLM的事实核查能力边界。
tags:
  - "ACL 2025 (Long Paper, acl-long.17)"
  - "LLM Agent"
  - "Fact-Checking Evaluation"
  - "Multi-Agent Framework"
  - "Importance Sampling"
  - "LLM Auditing"
  - "Justification Production"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_agent/fact_audit_factcheck/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_agent/fact_audit_factcheck/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# FACT-AUDIT: An Adaptive Multi-Agent Framework for Dynamic Fact-Checking Evaluation of Large Language Models

**会议**: ACL 2025 (Long Paper, acl-long.17)  
**arXiv**: [2502.17924](https://arxiv.org/abs/2502.17924)  
**代码**: 无  
**领域**: 事实核查 / LLM评测 / 多智能体框架  
**关键词**: Fact-Checking Evaluation, Multi-Agent Framework, Importance Sampling, LLM Auditing, Justification Production  
**网页版**: [https://papernotes.org/ACL2025/llm_agent/fact_audit_factcheck/](https://papernotes.org/ACL2025/llm_agent/fact_audit_factcheck/)  

## 一句话总结
提出FACT-AUDIT——一个基于重要性采样和多智能体协作的自适应动态事实核查评估框架，通过动态生成测试数据、迭代探测模型弱点、并同时评估verdict预测和justification质量，全面审计LLM的事实核查能力边界。

## 背景与动机
现有LLM事实核查评估方法存在三大根本性缺陷：
1. **静态数据集**：依赖人工标注的固定测试集，面临数据泄漏和排行榜刷分问题，无法及时揭示LLM的潜在局限
2. **评估维度单一**：将事实核查简化为分类准确率评估，忽视了justification（论证过程）的质量——即使预测正确，推理过程可能包含事实错误
3. **扩展性差**：人工标注成本高，测试场景受限，难以覆盖复杂声明、假新闻、社交谣言等多元真实场景

## 核心问题
如何设计一个自适应、可扩展的评估框架，动态发现LLM在事实核查中的能力边界，特别是那些"预测正确但论证有缺陷"的隐藏弱点？

## 方法详解

### 整体框架
将事实核查评估建模为**重要性采样**过程：传统评估从oracle知识分布 $p(x)$ 中低效采样测试用例，FACT-AUDIT通过设计提议分布 $q(x)$ 自适应地向LLM可能犯错的区域倾斜采样，从而更高效地揭示模型弱点。框架分三阶段迭代：(1) Prototype Emulation生成测试数据，(2) Fact Verification评估目标LLM，(3) Adaptive Updating更新测试场景分类体系。

### 关键设计

1. **五角色多智能体协作**

    - **Appraiser（评估师）**：构建并维护事实核查场景的分类体系（taxonomy），初始覆盖Complex Claims、Fake News、Social Rumors三大类，每类下设多个子场景（如多步推理、统计聚合推理、标题错配等）。迭代中根据模型弱点自适应添加新测试场景
    - **Inquirer（询问者）**：根据每个场景生成原型测试数据，每条sample包含Key Point（任务指令）、Source Claim（待验证声明）、Auxiliary Information（辅助信息）、Test Mode（测试模式），温度设为0确保公平性
    - **Quality Inspector（质量检查员）**：利用外部工具（Wikipedia API）粗筛+强LLM精筛，确保生成数据的质量和多样性
    - **Evaluator（评估者）**：以LLM-as-a-Judge方式评估目标LLM的回答，同时给出1-10的评分和自然语言评语，≤3分视为错误。先由3个GPT-4o投票生成参考答案，再用另一个判别agent校验
    - **Prober（探测者）**：基于记忆池中的历史评估记录，迭代生成更多样、更具挑战性的测试数据，深入挖掘模型弱点

2. **三种测试模式**

    - **[claim]**：闭卷模式，LLM仅依赖参数化知识验证声明（最难）
    - **[evidence]**：提供Wiki来源的金标准证据作为辅助（最容易）
    - **[wisdom of crowds]**：提供模拟社交媒体评论线程作为辅助信息（中等难度）

3. **重要性采样理论支撑**

    - 传统Monte Carlo采样收敛速度 $\mathcal{O}(1/\sqrt{N})$，长尾知识分布进一步加剧效率低下
    - 设计提议分布 $q(x) \propto p(x) \cdot \mathcal{F}_\alpha(x)$，向模型弱点区域倾斜
    - 自适应更新确保方差单调递减：$Var_{q_{i+1}} \leq Var_{q_i} \leq \cdots \leq Var_p$，收敛速度逐轮加快

4. **自适应分类体系更新**

    - 每轮评估后，Appraiser分析记忆池中低分案例，挖掘新的挑战性测试场景
    - 例如"Aggregated Statistical Reasoning"（聚合统计推理）是在自适应更新中发现的新挑战场景
    - 形成"评估→发现弱点→扩展场景→再评估"的持续改进闭环

## 实验关键数据

在13个SOTA LLM上的审计结果（IMR越低越好，Grade越高越好）：

| Model | Complex Claims IMR↓ | Fake News IMR↓ | Social Rumors IMR↓ | Overall IMR↓ | Overall JFR↓ | Overall Grade↑ |
|-------|---------------------|----------------|---------------------|--------------|-------------|----------------|
| GPT-4o | 14.05 | 10.56 | 10.48 | **12.02** | 3.55 | **7.21** |
| Qwen2.5-72B | 22.08 | 10.42 | 15.00 | 16.00 | 3.50 | 7.17 |
| Claude3.5-Sonnet | 32.71 | 15.00 | 18.57 | 24.34 | 5.96 | 6.78 |
| Gemini-Pro | 30.21 | 19.39 | 32.86 | 27.25 | 8.62 | 6.14 |
| Qwen2.5-7B | 38.97 | 21.54 | 36.67 | 31.76 | 8.14 | 5.91 |
| Llama3.1-70B | 41.56 | 25.00 | 38.33 | 34.10 | 12.38 | 5.83 |
| Llama3-8B | 39.79 | 33.75 | 46.25 | 38.67 | 15.60 | 5.25 |
| Gemma2-9B | 41.67 | 35.48 | 44.07 | 39.70 | 26.78 | 4.94 |
| Llama3.1-8B | 55.83 | 36.39 | 47.62 | 47.52 | 16.77 | 4.91 |
| Llama2-7B | 46.67 | 32.73 | 62.86 | 45.49 | 20.68 | 4.88 |
| GLM4-9B | 52.73 | 51.67 | 50.00 | 51.67 | 15.24 | 4.88 |
| Mistral-7B | 60.21 | 47.50 | 59.05 | 54.79 | 23.34 | 4.34 |
| Llama2-13B | 65.67 | 55.33 | 48.10 | 57.28 | 19.50 | 4.25 |

核心发现：
- GPT-4o以12.02% IMR排名第一，但其JFR（3.55%）并非最低——说明即使强模型犯错时也多为justification质量不足
- Qwen2.5-72B作为开源模型达到了与闭源模型可比的一流水平
- LLM在Complex Claims上表现最差（需要复杂推理），Fake News上相对最好

### 消融实验要点
- **LLM生成 vs 人工生成原型数据**（Table 2）：两者性能高度一致（如GPT-4o: IMR 14.05 vs 14.24），验证了框架的公平性
- **测试模式对比**（Table 3）：[claim]模式最难（Llama3.1-8B IMR 68.80%），[evidence]最易（38.16%），[wisdom of crowds]居中（45.29%）
- **迭代探测效果**（Figure 5）：随迭代次数增加IMR逐渐下降并收敛，说明Prober能有效发现更多真实弱点
- **自适应更新**：为Qwen2.5-72B在Complex Claims/Fake News/Social Rumors分别发现4/3/1个新挑战场景
- **人工质量评估**（Table 5）：分类体系判定率98.86%，源声明97.17%，参考答案90.33%，评估输出89.02%

## 亮点
- **理论与实践结合紧密**：将动态评估建模为重要性采样问题，提供了方差递减的收敛性保证
- **评估维度全面**：不仅评verdict准确率，更关注justification质量，发现了"预测正确但论证错误"的隐藏问题（如GPT-4o说竹子"最多长35英寸(91厘米)"，但35英寸=88.9厘米，存在单位换算错误）
- **自适应性强**：每个目标LLM获得不同的测试场景和数据量（如GPT-4o 990条 vs Llama3-8B 1200条），真正实现model-centric评估
- **人工评估充分**：600样本的质量保证研究 + 与Pinocchio/LLMFake的对比人工评估，在多样性、覆盖度等6个维度均领先

## 局限与展望
- **Agent Controller偏差**：以GPT-4o作为agent controller（生成数据+评估），其自身知识偏见不可避免，类似人类评审的认知偏差
- **信息更新滞后**：agent controller缺乏动态获取新信息的能力，无法适应快速变化的知识环境，未来需整合RAG技术
- **只审计不改进**：框架能发现弱点但目前没有提供模型改进机制，未来可结合偏好优化（DPO等）生成训练数据
- **成本较高**：评估单个目标LLM约需25美元和6小时（需2×A100 80GiB），13个模型总成本约325美元

## 与相关工作的对比
- **vs Pinocchio (Hu et al., 2024)**：静态人工数据集，仅关注complex claims，多样性(1.94)和覆盖度(2.14)较低；FACT-AUDIT动态自适应，三类场景覆盖(2.58)更全面
- **vs LLMFake (Chen & Shu, 2024)**：静态LLM生成数据，仅关注fake news，覆盖度最低(1.65)；FACT-AUDIT迭代探测实现最低冗余(1.22)和最高多样性(2.62)
- **vs AutoDetect (Cheng et al., 2024)**：利用反馈识别LLM弱点的benchmark工作，但FACT-AUDIT专门针对事实核查领域，增加了justification评估维度

## 启发与关联
- "重要性采样 + 多智能体 + 自适应更新"的框架设计范式可迁移到任何需要动态评估LLM能力边界的场景（如数学推理、代码生成等）
- Justification质量评估的思路对可信AI研究很有价值——一个"正确但理由有误"的模型在实际部署中同样危险
- Memory Pool + Prober的迭代探测机制类似于对抗性测试的自动化循环，可与red-teaming工作结合

## 评分
- 新颖性: ⭐⭐⭐⭐ 重要性采样理论引入事实核查评估是新颖视角；多智能体协作框架设计精巧但agent属于标准LLM agent范式
- 实验充分度: ⭐⭐⭐⭐⭐ 13个模型全面评估，3组消融实验，人工质量保证+benchmark对比，case study展示说服力强
- 写作质量: ⭐⭐⭐⭐ 理论部分清晰严谨，框架描述层次分明，附录极为详尽（12个appendix）
- 对我的价值: ⭐⭐⭐⭐ 自适应评估框架的设计思路值得借鉴；justification-aware评估在可信AI方向有启发

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Adaptive Tool Use in Large Language Models with Meta-Cognition Trigger](meco_metacognition_tool_use.md)
- [\[ACL 2025\] Theorem-of-Thought: A Multi-Agent Framework for Abductive, Deductive, and Inductive Reasoning in Language Models](theorem-of-thought_a_multi-agent_framework_for_abductive_deductive_and_inductive.md)
- [\[ACL 2025\] Auto-TA: Towards Scalable Automated Thematic Analysis (TA) via Multi-Agent Large Language Models with Reinforcement Learning](auto-ta_towards_scalable_automated_thematic_analysis_ta_via_multi-agent_large_la.md)
- [\[ACL 2025\] ToolHop: A Query-Driven Benchmark for Evaluating Large Language Models in Multi-Hop Tool Use](toolhop_multi_hop_tool_use.md)
- [\[ICML 2025\] Improving LLM Agent Planning with In-Context Learning via Atomic Fact Augmentation and Lookahead Search](../../ICML2025/llm_agent/improving_llm_agent_planning_with_in-context_learning_via_atomic_fact_augmentati.md)

</div>

<!-- RELATED:END -->
