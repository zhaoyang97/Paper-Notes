---
title: "Fisher-R1: Training LLM Agents for Reliable Hypothesis Testing"
distinctions: [Oral]
date: 2026-10-30
description: "斯坦福大学与威斯康星大学麦迪逊分校提出 P-Bench 与 Fisher-R1，通过合成任务与可核验的统计结果奖励，提高智能体在开放式假设检验基准上的表现。"
tags: [LLM Agent, 假设检验, 强化学习, 统计推断, P-Bench]
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/fisher_r1_training_llm_agents_for_reliable_hypothesis_testing/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/fisher_r1_training_llm_agents_for_reliable_hypothesis_testing/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Fisher-R1: Training LLM Agents for Reliable Hypothesis Testing

**会议**: NeurIPS 2026  
**arXiv**: [2608.07437](https://arxiv.org/abs/2608.07437)  
**OpenReview**: [https://openreview.net/forum?id=ShMNgympCf](https://openreview.net/forum?id=ShMNgympCf)  
**论文**: [https://arxiv.org/abs/2608.07437](https://arxiv.org/abs/2608.07437)  
**领域**: LLM Agent  
**关键词**: 假设检验, LLM Agent, 强化学习, 统计推断, P-Bench  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/fisher_r1_training_llm_agents_for_reliable_hypothesis_testing/](https://papernotes.org/NeurIPS2026/llm_agent/fisher_r1_training_llm_agents_for_reliable_hypothesis_testing/)  

## 一句话总结
Fisher-R1 用可核验的合成任务训练开放权重智能体，在 425 道真实数据任务组成的 P-Bench 上评测；14B 版本在困难集的 Strict 单次成功率为 33.0%，高于表中各基线，但仍有约三分之二的单次尝试未通过。

## 研究背景与动机
假设检验的关键不是代码能否运行，而是所选方法是否回答了原来的科学问题、其假设是否适合研究设计和数据。代码智能体能自动探索数据、执行脚本并撰写报告，但这不意味着计算出来的 p 值可以支持报告中的推断。

论文图 1 用肿瘤突变负荷与肿瘤纯度的关联分析说明了这一区别：GPT-5.4 发现了高杠杆异常值，仍用线性回归报告显著关联；Fisher-R1 采用 Spearman 秩相关检验，与参考分析一样不拒绝原假设。这是特定数据与问题下的案例，不意味着遇到异常值就应一律改用秩检验。

代码可执行性、数据事实问答和多选题式的检验选择都无法单独覆盖这一整条推断链；另一方面，论文里的统计结果也未必能直接变成可核验的训练信号。**核心 idea：用专家审计的真实任务评估推断，用执行可复现的合成任务提供训练信号。**

## 方法详解

### 整体框架
给定研究问题、数据说明和 CSV，智能体在记录执行过程的 R 沙箱中交替提交代码、读取观测，最后报告所选方法、p 值和在 $\alpha=0.05$ 下的拒绝/不拒绝决策。训练从可核验的合成任务出发，先做监督微调（SFT）热启动，再做结果奖励驱动的强化学习（RL）。真实数据基准 P-Bench 独立用于评测，不给训练提供答案。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    B["P-Bench 真实数据基准"] -->|评测输入| I["训练后的智能体<br/>多轮交互式 R 分析"]
    C["笛卡尔积合成任务"] --> D["五步 SFT 热启动"]
    C -->|可核验答案| E["结果奖励与 DAPO"]
    D -->|初始化策略| E
    E -->|训练后策略| I
    I --> O["所选方法、p 值与决策"]
    O --> V["Raw / Strict 评分"]
    B -->|隐藏评测答案| V
```

### 关键设计

**1. P-Bench 真实数据基准：让评测答案可复核**

425 道题来自 Harvard Dataverse 经济学复现材料、cBioPortal 生物学研究和 Vanderbilt Biostatistics 教学材料。参考值来自带日志的重跑：经济学使用存档复现脚本，生物学按论文方法在公开数据上重实现，生物统计学使用课程材料中的分析。统计专家独立核查问题、发布的数据子集和答案是否一致；不合格条目修复或剔除。

基准覆盖 17 类方法，单类不超过 19%；P-Easy 有 203 题，P-Hard 有 222 题。困难集按元数据划分：参考方法需要仔细设定和核查假设（如 Cox 回归、IV/2SLS、Tobit 模型），或数据含挑战性质量扰动。题目不指定检验，评分也不要求方法名必须相同。

**2. 笛卡尔积合成任务：用执行结果而非生成参数作答**

生成器沿统计方法、场景、样本量、效应量、提示风格和随机种子六个轴组合任务。附录 C.3 列出 27 种方法，每种搭配 5–7 类场景，样本量随方法从约 30 到 4,800；效应有零效应、经模拟校准的边界效应和中等效应。问题可单独给出，也可配上提示研究设计特征的一句话。

作者核查由模型起草的模拟模板；实例化后，脚本生成数据，并在同一份样本上跑参考检验，将方法、p 值和决策写入隐藏答案。奖励因此比较的是这次抽样应得到的分析结果，不是模拟输入的效应量。全库共 8,642 题，含回归任务衍生的 60 个缺失值或异常值变体；这些题的参考答案按相应处理协议重新计算。

**3. 五步 SFT 热启动：先示范如何检查再选择方法**

Claude-Sonnet-4.6 先做基础探索性数据分析（EDA），再看分布与缺失等细节，接着核查候选方法的假设，选择并执行检验，最后报告结论。4,611 条教师轨迹中保留 3,851 条（约 83.5%）：交互有效、结论可解析且决策与答案一致；若报告 p 值，则显著性判断一致且数值相差不超过一个数量级。清理教师专用元数据和答案泄漏后，以 ReAct/CodeAct 格式进行 SFT；提示和工具观测只作上下文，不计入损失。

**4. 结果奖励与 DAPO：区分结论碰巧一致和数值接近参考**

两个接近零的 p 值即使相差多个数量级，绝对差也很小。论文用双侧标准正态分位数重标度，不要求原数据服从正态分布：

$$
z(p)=\Phi^{-1}(1-p/2),\qquad r_p=\exp\left(-\left|\min\{z(\hat p),5\}-\min\{z(p^*),5\}\right|\right).
$$

这里 $\hat p$ 是报告值，$p^*$ 是参考值。指数衰减取绝对差，不是高斯核；截断使所有达到上限的 z 值在奖励中不再区分。训练奖励为 $I_{\mathrm{valid}}(0.9r_p+0.1r_c)$，其中格式约束要求有推理、可执行代码和可解析的最终答案，$r_c$ 检查决策是否与参考答案一致。奖励没有独立的方法正确性项，也不保证报告的 p 值确实来自所运行的检验。

### 损失函数 / 训练策略
SFT 只在助手 token 上计算自回归负对数似然。DAPO 为每道题采样 $G=8$ 条多轮轨迹，把组内奖励标准化为相对优势，按助手 token 优化带剪裁的策略目标。上下剪裁参数分别为 0.20 和 0.28，后者允许提高正优势动作概率时有更大空间；组内奖励方差为零时丢弃该组并重新采样。

## 实验关键数据

### 主实验
Raw 要求最终决策与 $\alpha=0.05$ 下的参考决策一致，无法解析的尝试判错；Strict 还要求未截断的 z 距离 $|z(\hat p)-z(p^*)|<0.5$。表中数值为百分比，pass@1 是三次独立试验的均值 ± 标准差，pass@3 按三次至少一次成功计分。

| 模型类别 | 模型名称 | P-Easy Raw (pass@1 / pass@3) | P-Easy Strict (pass@1 / pass@3) | P-Hard Raw (pass@1 / pass@3) | P-Hard Strict (pass@1 / pass@3) |
|---|---|---|---|---|---|
| 闭源前沿 | GPT-5.4 | **92.9±1.0** / 95.6 | 64.7±3.3 / 73.4 | 58.3±0.9 / 68.0 | 30.5±1.6 / 39.2 |
| 开源通用 | DeepSeek V4 Pro | 70.9±0.5 / 93.1 | 54.2±0.5 / 71.9 | 46.8±1.2 / 69.7 | 26.3±3.0 / 42.5 |
| 开源通用 | GPT-OSS-120B | 48.1±4.3 / 86.2 | 26.3±3.6 / 55.2 | 37.4±4.3 / 71.2 | 18.2±3.5 / 38.7 |
| 开源通用 | Qwen-3-Coder-30B | 76.9±2.2 / 87.7 | 45.0±1.1 / 57.6 | 59.8±0.9 / 68.0 | 27.8±1.8 / 36.0 |
| 开源通用 | Qwen-3-32B | 82.8±0.0 / 90.6 | 46.1±1.7 / 56.2 | 58.4±0.7 / 71.6 | 27.2±0.7 / 38.7 |
| 开源基座 | Qwen-2.5-Coder-7B | 61.4±8.5 / 83.7 | 36.3±5.5 / 54.7 | 37.5±2.8 / 63.1 | 13.2±0.5 / 25.2 |
| 领域微调 | DataMind-7B | 60.3±1.0 / 84.2 | 31.5±1.0 / 49.8 | 44.4±4.2 / 66.7 | 19.1±1.7 / 32.0 |
| **本文模型** | **Fisher-R1-7B** | 87.0±1.6 / **96.6** | **65.7±1.2** / 74.9 | 63.4±2.5 / **82.4** | 30.6±1.2 / 44.1 |
| 开源基座 | Qwen-2.5-Coder-14B | 78.5±1.2 / 88.2 | 41.4±2.5 / 49.8 | 51.5±4.3 / 66.7 | 23.7±1.6 / 33.3 |
| 领域微调 | DataMind-14B | 69.0±5.2 / 88.2 | 39.6±3.0 / 53.7 | 48.2±2.1 / 67.1 | 22.1±1.2 / 33.8 |
| **本文模型** | **Fisher-R1-14B** | 87.4±1.9 / 94.1 | 64.2±0.6 / **75.9** | **65.8±0.8** / 81.1 | **33.0±1.7** / **45.5** |

### 消融实验
表 2 比较 7B 基座上单独使用 SFT、单独使用 DAPO 和依次使用两者的结果。

| 训练配置 | P-Easy Raw pass@1 | P-Easy Strict pass@1 | P-Hard Raw pass@1 | P-Hard Strict pass@1 | P-Hard Strict pass@3 | 说明 |
|---|---|---|---|---|---|---|
| Qwen-2.5-Coder-7B (Base) | 61.4±8.5 | 36.3±5.5 | 37.5±2.8 | 13.2±0.5 | 25.2 | 原始基座 |
| + DAPO (单独强化学习) | 81.6±2.8 | 44.4±0.9 | 52.3±3.6 | 25.2±0.8 | 30.3 | 四项单次成功率均提高 |
| + SFT (单独监督微调) | 51.6±6.1 | 30.2±4.6 | 33.5±3.9 | 14.3±1.1 | 30.2 | 多数单次指标下降，多试三次时改善 |
| **SFT + DAPO (Fisher-R1-7B)** | **87.0±1.6** | **65.7±1.2** | **63.4±2.5** | **30.6±1.2** | **44.1** | 所列成功率最高 |

### 关键发现
- **只看决策会高估与参考分析的一致性**：GPT-5.4 在 P-Hard 单次评测得分从 Raw 58.3% 降至 Strict 30.5%。差值说明不少决策匹配的报告未通过数值检查，不能仅凭差值推知这些报告都用了错误方法或在猜测。
- **优势取决于拆分和指标**：14B 的 P-Hard Strict 为 33.0% / 45.5%，高于 GPT-5.4 的 30.5% / 39.2% 和 DeepSeek V4 Pro 的 26.3% / 42.5%；但 14B 在 P-Easy Strict pass@1 略低于 GPT-5.4（64.2% 对 64.7%）。相对 DeepSeek 的约 26% 是困难集 Strict pass@1 的相对增益，不是百分点差；摘要的 21% 是平均相对增益。
- **提示相似度是泛化的旁证**：研究问题与背景说明的嵌入，在评测到训练的 Top-5 近邻平均余弦相似度上低于训练集内部；这支持增益并非靠复用近重复提示，但不排除预训练接触或共同统计模板。

## 亮点与洞察
- **答案来自执行而非照抄**：真实任务与模拟任务都用实际执行结果作参考，但前者服务评测，后者服务训练。
- **评测规则与奖励有意不同**：训练用连续且截断的分数鼓励改进，Strict 用未截断的阈值判定成功；数值匹配比二元结论更严格，却仍不是方法有效性的独立审计。

## 局限与展望
- **单假设检验**：每题一个检验，尚未评估含多重比较校正的分析流程。
- **环境栈单一**：附录 C.1 采用 `survival`、`lme4`、`AER` 和 `rms` 等 R 软件包，以便统计默认设置与参考分析对齐；实验未检验能否迁移到 `statsmodels`、`scipy.stats` 等 Python 软件包。
- **人工监督仍必要**：协议要求报告一个决策，没有专门奖励无法检验时的弃答。作者建议进一步研究如何解释假设、表达方法选择不确定性，以及识别单一检验不足的情况。

## 相关工作与启发
- **vs StatQA**：从静态多选式方法选择，转向在给定数据上实际执行并报告数值和决策。
- **vs InfiAgent-DABench / DA-Code**：从代码能否完成通用数据任务，转向检查报告的推断结果与参考分析是否一致。
- **vs DeepSeek-R1 / DAPO**：沿用结果可验证的强化学习思路，从精确答案匹配改为以参考 p 值的距离提供分级奖励。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 面向 LLM Agent 端到端假设检验的评测基准与结果奖励
- 实验充分度: ⭐⭐⭐⭐⭐ 425 个真实评测任务，多模型对比及训练消融
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密，统计学概念表达精准，问题动机论述极具说服力
- 价值: ⭐⭐⭐⭐⭐ 对推动 AI 自动化科研（AI for Science）向严谨、防伪、可复现方向发展具有里程碑意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] SchemeArena: Factorized Stress Testing of Scheming in LLM Agents](https://papernotes.org/NeurIPS2026/llm_agent/schemearena_factorized_stress_testing_of_scheming_in_llm_agents/)
- [\[ECCV 2026\] VERITAS: A Multi-agent Co-scientist for Verifiable Image-Derived Hypothesis Testing](https://papernotes.org/ECCV2026/llm_agent/veritas_a_multi-agent_co-scientist_for_verifiable_image-derived_hypothesis_testi/)
- [\[NeurIPS 2026\] VisionCreator-R1: A Reflection-Enhanced Native Visual-Generation Agentic Model](https://papernotes.org/NeurIPS2026/llm_agent/visioncreator_r1_a_reflection_enhanced_native_visual_generation_agentic_model/)
- [\[ACL 2026\] CoEvolve: Training LLM Agents via Agent-Data Mutual Evolution](../../ACL2026/llm_agent/coevolve_training_llm_agents_via_agent-data_mutual_evolution.md)
- [\[NeurIPS 2026\] VerifyMAS: Hypothesis Verification for Failure Attribution in LLM Multi-Agent Systems](verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi_agent_sys.md)

</div>

<!-- RELATED:END -->
