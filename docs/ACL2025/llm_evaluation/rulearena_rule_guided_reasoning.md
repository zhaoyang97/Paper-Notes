---
title: >-
  [论文解读] RuleArena: A Benchmark for Rule-Guided Reasoning with LLMs in Real-World Scenarios
description: >-
  [ACL 2025 (Long Paper)][LLM评测][rule-guided reasoning] 提出 RuleArena——一个基于航空行李费、NBA交易规则、税务法规三个真实场景的benchmark，用于评估LLM遵循复杂自然语言规则进行推理的能力；实验发现即使最强模型（o1-preview）在最难任务上准确率也不足50%，暴露了LLM在规则召回、规则区分和数学计算三方面的系统性缺陷。
tags:
  - "ACL 2025 (Long Paper)"
  - "LLM评测"
  - "rule-guided reasoning"
  - "LLM evaluation"
  - "real-world benchmark"
  - "complex instruction following"
  - "tool augmentation"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_evaluation/rulearena_rule_guided_reasoning/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_evaluation/rulearena_rule_guided_reasoning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# RuleArena: A Benchmark for Rule-Guided Reasoning with LLMs in Real-World Scenarios

**会议**: ACL 2025 (Long Paper)  
**arXiv**: [2412.08972](https://arxiv.org/abs/2412.08972)  
**代码**: [https://github.com/skyriver-2000/rulearena](https://github.com/skyriver-2000/rulearena)  
**领域**: LLM推理 / Benchmark  
**关键词**: rule-guided reasoning, LLM evaluation, real-world benchmark, complex instruction following, tool augmentation  
**网页版**: [https://papernotes.org/ACL2025/llm_evaluation/rulearena_rule_guided_reasoning/](https://papernotes.org/ACL2025/llm_evaluation/rulearena_rule_guided_reasoning/)  

## 一句话总结
提出 RuleArena——一个基于航空行李费、NBA交易规则、税务法规三个真实场景的benchmark，用于评估LLM遵循复杂自然语言规则进行推理的能力；实验发现即使最强模型（o1-preview）在最难任务上准确率也不足50%，暴露了LLM在规则召回、规则区分和数学计算三方面的系统性缺陷。

## 背景与动机
LLM已广泛应用于真实业务场景，但其领域知识的局限性常导致错误输出。例如加拿大航空因聊天机器人给出错误退票政策而被判赔偿。现有指令遵循研究主要关注格式风格（长度、主题等表面约束），而忽视了**规则作为逻辑约束**的情景——即指令规定了推理过程的逻辑结构和答案推导方式。另一方面，现有逻辑推理benchmark大多限于一阶逻辑或人工合成的简单规则，无法反映真实世界中规则的自然语言复杂性（嵌套条件、多规则并行、规则间依赖等）。因此，亟需一个扎根于真实场景的benchmark来评估LLM的**规则引导推理（rule-guided reasoning）**能力。

## 核心问题
LLM能否在给定真实世界的复杂自然语言规则时，准确识别相关规则、正确应用规则（含数学运算），并得出正确答案？这个问题直接关系到LLM在法律、金融、政策执行等高风险场景的可靠部署。

## 方法详解

### 整体框架
RuleArena 不是一个模型方法，而是一个**评估框架**。整体流程为：
1. **规则收集**：从三个真实领域收集95条规则（航空10条、NBA 54条、税务31条），每条规则平均约400 token
2. **问题构造**：为每个领域生成三个难度级别的测试问题，共816个数据点（航空300、NBA 216、税务300）
3. **评估**：向LLM提供任务指令 + 完整领域规则 + 用户实例，要求LLM进行推理和计算
4. **多维度度量**：使用GPT-4o将LLM输出解析为结构化数据，在problem级和rule级两个粒度上评估

### 关键设计
1. **三个真实领域的选取**：

    - **航空行李费**（American Airlines政策）：根据舱位、航线、行李数量/尺寸/重量计算费用，规则以Markdown表格形式呈现
    - **NBA交易**（2023 CBA协议）：判断球队交易是否合规，涉及工资帽、Bird Rights等大量相似但适用条件不同的规则
    - **税务**（IRS表单）：计算个人所得税，需要串联多个表单的复杂计算流程
   
2. **难度分级机制**：

    - 航空：通过增加行李数量控制
    - NBA：通过增加球队、球员和交易数量控制
    - 税务：通过引入更多税务表格/法规控制

3. **细粒度评估指标体系**（两组共7个指标）：

    - **Problem-wise**：Precision P(t)（是否只用了相关规则）、Recall R(t)（是否召回所有必要规则）、Application Correctness AC(t)（规则应用/计算是否正确）、Accuracy Acc(t)（最终答案是否正确）
    - **Rule-wise**：R(r)（某规则在需要时是否被LLM调用）、AC(r)（某规则被调用时计算是否正确）、P(r)（某规则被调用时是否真的需要）
   
   这套指标体系可以精准定位LLM失败在哪个环节（规则选错？漏选？还是计算错误？），比传统只看最终答案准确率要有用得多。

## 实验关键数据

**Problem-wise 主要结果（0-shot, Level 1 / Level 3 Accuracy）：**

| 模型 | Airline L1 Acc | Airline L3 Acc | NBA L1 Acc | NBA L3 Acc | Tax L1 Acc | Tax L3 Acc |
|------|:---:|:---:|:---:|:---:|:---:|:---:|
| Llama-3.1 70B | 0.01 | 0.00 | 0.40 | 0.22 | 0.01 | 0.00 |
| Qwen-2.5 72B | 0.01 | 0.00 | 0.44 | 0.30 | 0.10 | 0.00 |
| Llama-3.1 405B | 0.03 | 0.01 | 0.49 | 0.28 | 0.16 | 0.00 |
| Claude-3.5 Sonnet | 0.04 | 0.01 | 0.38 | 0.28 | 0.32 | 0.00 |
| GPT-4o | 0.02 | 0.00 | 0.40 | 0.24 | 0.42 | 0.00 |
| o1-preview | 0.54 | 0.21 | 0.44 | 0.24 | 0.72 | 0.19 |

**1-shot + Tool Augmentation（航空领域，Acc）：**

| 模型 | 1-shot Default L1 | Tool Aug. L1 | 1-shot Default L2 | Tool Aug. L2 |
|------|:---:|:---:|:---:|:---:|
| Qwen 72B | 0.19 | 0.42 | 0.10 | 0.26 |
| GPT-4o | 0.32 | 0.44 | 0.16 | 0.33 |

### 消融实验要点
- **Recall与Accuracy高度线性相关**：R(t) 是影响最终 Acc(t) 最关键的因素。即使 AC(t) 很高，只要漏掉一条规则就可能导致答案错误。
- **非必要规则最容易被遗漏**：最低召回率的规则都是条件触发型的"非必要"规则（如行李超重费、特殊 Bird Rights），而基本规则（如行李基础费用）几乎不会被遗漏。
- **组合型规则最容易算错**：最低 AC(r) 的规则都是需要聚合多个中间结果的"组合型"规则。
- **相似规则最容易混淆**：NBA领域 Precision 最低，因为多条规则外观相似但适用条件不同（如不同类型的Mid-Level Exception）。
- **干扰规则显著降低性能**：在税务领域插入无关但表面合理的规则后，LLM性能明显下降；而等量的无意义占位符对性能几乎无影响，说明问题不在上下文长度而在于LLM容易被无关规则干扰。
- **规则表示形式影响不大**：将表格规则转为文本"if-then"语句后，R(r) 有所提升，但最终 Acc 变化不大。
- **Tool augmentation有效但不够**：使用 Python 解释器作为计算工具后准确率显著提升（如 GPT-4o 从 0.32→0.44），但仍远未完美，说明瓶颈不仅在计算，更在规则理解和召回。

## 亮点
- **真实感极强**：三个领域的规则全部来自真实政策文件（AA航空政策、NBA CBA协议、IRS税表），不是人为构造的玩具任务。
- **评估指标体系设计精巧**：将"规则遵循"解构为选择（P）、召回（R）、正确应用（AC）三个维度，在 problem 和 rule 两个粒度上分析，能精确诊断LLM的失败模式。
- **发现有实际意义**：(1) LLM对条件触发型规则容易遗漏；(2) 相似规则容易混淆；(3) 即使规则选对了，数学计算也不可靠——这些发现对LLM在高风险场景的部署有直接指导价值。
- **可迁移的思路**：细粒度规则级评估的思路可以迁移到法律推理、合规检查等其他结构化推理任务。

## 局限性
- **领域覆盖有限**：仅三个领域（航空、NBA、税务），尚未覆盖法律、医疗等其他高规则密度领域。
- **静态评估**：所有规则一次性给出，未考虑动态检索规则的更现实场景。
- **自动评估依赖GPT-4o**：使用GPT-4o解析LLM输出为结构化JSON，解析本身可能引入误差。
- **缺少微调实验**：未探索通过微调或RAG增强LLM在此类任务上的表现。
- **NBA标注主观性**：NBA的问题由熟悉规则的标注者手工构造，可能存在一定偏差，且缺少详细中间推理标注。

## 与相关工作的对比
- **vs. IFEval / FollowBench**：这些benchmark关注格式/风格层面的指令遵循（如"回答不超过100字"），而 RuleArena 关注的是**规则作为推理约束**的遵循能力，复杂度远高于风格约束。
- **vs. FOLIO / RuleBench**：这些benchmark基于一阶逻辑或形式化规则表示，而 RuleArena 的规则以自然语言呈现，包含隐含条件、表格信息、多步计算等更接近真实世界的复杂性。
- **vs. GSM8K / MATH**：数学推理benchmark关注计算能力本身，而 RuleArena 的难点在于从大量规则中识别和组合正确的规则，计算只是最后一步。

## 启发与关联
- 该benchmark揭示的"规则召回"难题与RAG领域的检索准确性问题高度相关——未来可以探索将规则检索与LLM推理分离的架构。
- 细粒度评估指标的设计思路可以借鉴到其他结构化推理任务的benchmark设计中。
- Tool augmentation的有效性提示：对于规则密集型任务，LLM + 符号推理器（symbolic reasoner）的混合系统可能是更靠谱的方案。

## 评分
- 新颖性: ⭐⭐⭐⭐ 真实场景 + 细粒度规则评估是亮点，但benchmark类工作的方法创新相对有限
- 实验充分度: ⭐⭐⭐⭐⭐ 6个模型 × 3领域 × 3难度 × 多种消融，分析非常透彻
- 写作质量: ⭐⭐⭐⭐ 结构清晰、分析有条理，但部分表格数据较密集
- 实用价值: ⭐⭐⭐⭐ 对LLM在高风险场景部署有直接警示作用，评估指标体系有参考价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] TripTailor: A Real-World Benchmark for Personalized Travel Planning](triptailor_a_real-world_benchmark_for_personalized_travel_planning.md)
- [\[ICCV 2025\] PHATNet: A Physics-guided Haze Transfer Network for Domain-adaptive Real-world Image Dehazing](../../ICCV2025/llm_evaluation/phatnet_a_physics-guided_haze_transfer_network_for_domain-adaptive_real-world_im.md)
- [\[ICCV 2025\] A Real-world Display Inverse Rendering Dataset](../../ICCV2025/llm_evaluation/a_real-world_display_inverse_rendering_dataset.md)
- [\[ACL 2025\] Com2: A Causal-Guided Benchmark for Exploring Complex Commonsense Reasoning in Large Language Models](com2_causal_commonsense.md)
- [\[ACL 2026\] TaxPraBen: A Scalable Benchmark for Structured Evaluation of LLMs in Chinese Real-World Tax Practice](../../ACL2026/llm_evaluation/taxpraben_a_scalable_benchmark_for_structured_evaluation_of_llms_in_chinese_real.md)

</div>

<!-- RELATED:END -->
