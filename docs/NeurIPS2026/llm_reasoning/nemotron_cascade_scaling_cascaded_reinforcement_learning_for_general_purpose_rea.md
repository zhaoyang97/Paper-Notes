---
title: >-
  [论文解读] Nemotron-Cascade: Scaling Cascaded Reinforcement Learning for General-Purpose Reasoning Models
distinctions: [Best Paper, Oral]
description: >-
  [NeurIPS 2026][Reasoning][级联强化学习] Cascade RL 依次训练偏好对齐、指令遵循、数学推理、竞赛编程和软件修复。统一 8B 模型可逐轮切换思考模式；专属思考 14B 模型在所测 LiveCodeBench v5、v6 和 Pro 分组超过了监督微调教师 DeepSeek-R1-0528。
tags:
  - "NeurIPS 2026"
  - "Reasoning"
  - "级联强化学习"
  - "通用推理模型"
  - "思考模式切换"
  - "软件工程修复"
  - "竞赛编程"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_reasoning/nemotron_cascade_scaling_cascaded_reinforcement_learning_for_general_purpose_rea/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_reasoning/nemotron_cascade_scaling_cascaded_reinforcement_learning_for_general_purpose_rea/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Nemotron-Cascade: Scaling Cascaded Reinforcement Learning for General-Purpose Reasoning Models

**会议**: NeurIPS 2026  
**arXiv**: [2512.13607](https://arxiv.org/abs/2512.13607)  
**代码**: [https://huggingface.co/collections/nvidia/nemotron-cascade](https://huggingface.co/collections/nvidia/nemotron-cascade)  
**领域**: 大语言模型推理  
**关键词**: 级联强化学习, 通用推理模型, 思考模式切换, 软件工程修复, 竞赛编程  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_reasoning/nemotron_cascade_scaling_cascaded_reinforcement_learning_for_general_purpose_rea/](https://papernotes.org/NeurIPS2026/llm_reasoning/nemotron_cascade_scaling_cascaded_reinforcement_learning_for_general_purpose_rea/)  

## 一句话总结
Nemotron-Cascade 按领域串联偏好对齐、指令遵循、数学、竞赛编程和软件工程强化学习，训练出可切换思考模式的 8B 模型和专属思考的 14B 模型；后者在 LiveCodeBench v5、v6 和 Pro 上超过了监督微调阶段的教师模型 DeepSeek-R1-0528。

## 研究背景与动机
构建具备通用深度推理能力的大语言模型已成为后预训练研究的核心方向。当前主流方案（如 DeepSeek-R1 与 Qwen3）主要依赖大规模混合域的在线强化学习，试图将人类偏好对齐、通用指令遵循、数学公式推导、复杂代码生成以及软件工程修复等多样化任务整合至单一联合强化学习流程中。然而，这种将高度异质的跨域提示词混杂训练的做法带来了严重的工程与优化瓶颈：不同任务在生成长度（如数学长思维链达数万 token 与对话简短回答）、验证延迟（数学符号快速检验、代码沙箱执行、乃至极慢的 Docker 软件回归测试）以及奖励尺度上存在巨大差异，极大增加了分布式训练架构的调度开销，并导致学习率、响应长度课程与超参数调优陷入相互妥协的困境。

另一方面，社区在模型形态上长期分裂为两类范式：一类是专注于超长思维链（Long CoT）的专属思考模型（如 OpenAI o1/o3、DeepSeek-R1），另一类则是直接生成最终答案的高效 Instruct 非思考模型。业界尝试构建融合两种形态的统一推理模型（Unified Reasoning Models）时，普遍观察到容量受限的模型（尤其是 7B-14B 尺度）在开启思考模式时的深度推理指标显著落后于专门的思考模型，促使部分工作退回为独立模型分发或引入启发式路由系统。这种统一性与极限推理性能之间的冲突，进一步加剧了大模型后训练范式的分歧。

针对上述矛盾，本文探索了另一种后训练思路：跨域强化学习并不需要一次性混合所有提示，而可以按领域顺序串联执行。论文通过比较各阶段的检查点，检验前序域学到的能力是否保留，以及它们能否帮助后续任务；结果既有正向迁移，也有指标回落。**核心 idea：通过按领域串联的级联强化学习（Cascade RL，依次为 RLHF、IF-RL、Math RL、Code RL 与 SWE RL）训练统一与专属思考推理模型，为每个领域单独配置合适的奖励机制与响应长度预算，并借助成对双模式 SFT 与等分批次 RLHF 在同一套权重中支持思考与非思考模式切换。**

## 方法详解

### 整体框架

Nemotron-Cascade 从 Qwen3-8B-Base 或 Qwen3-14B-Base 出发，先做两阶段 SFT，再依次做偏好与指令对齐、数学与竞赛代码 RL，最后用免执行奖励做 SWE RL。级联传递的是上一阶段的模型检查点，不是把不同域的提示和验证器混进同一个训练批次。图中实线表示训练顺序，虚线表示产出的检查点如何在推理时使用；统一 8B 可以逐轮切换输出模式，不需要在多个模型之间路由。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Qwen3 基础模型"] --> B["两阶段 SFT<br/>16K → 32K"]
    B --> C["偏好与指令对齐<br/>RLHF → IF-RL"]
    C --> D["数学与竞赛代码 RL<br/>符号校验 → 测试判分"]
    D --> E["免执行 SWE RL<br/>补丁相似度奖励"]
    E --> F["最终检查点<br/>统一 8B 或专属思考版"]
    F -.->|推理| G["统一版逐轮选模式<br/>专属版始终用思考模式"]
```

### 关键设计

**1. 两阶段 SFT：给同一个通用提示配两种回答**

统一模型要学的是在同一请求下按指定模式作答，而不是看到某类题就猜模式。16K 阶段用 DeepSeek-R1-0528 和 DeepSeek-V3-0324 为同一个通用提示构建思考与非思考回答；数学、科学和代码只用思考样本。32K 阶段保留通用数据，换入更长的推理样本，并加入工具使用与 Agentless 软件工程数据。统一版在每个用户轮次用 `/think` 或 `/no_think` 选择模式；专属思考版不学习非思考回答。原文表 2 用共享思考数据的两种 8B 模型作对照，而不是拿 8B 和 14B 比较模式开关的代价。

**2. 偏好与指令对齐：先训练回答质量，再补严格约束**

RLHF 用基于 Qwen2.5-72B-Instruct 的标量偏好模型打分；思考模式通常只把最终回答交给奖励模型，而非完整思维链。统一版每批把提示等分到两种模式，专属版只用思考模式。此阶段不训练数学和竞赛编程提示，把它们留给更可靠的任务验证器。尽管统一 8B 的 LiveCodeBench v5 从 59.2 升至 70.2，严格 IFEval 却从 70.8 降至 50.1（表 2、4），说明偏好奖励不能替代硬约束。

随后，IF-RL 用规则检查输出是否满足指令。统一版只在非思考模式做这一步，以减少对偏好对齐的干扰；专属思考版则把规则当作门槛：不满足约束得 0 分，通过则得 1 分，再加上同组标准化偏好分经 sigmoid 映射得到的奖励。这样，通过规则并不等于回答质量最好。统一 8B 的严格 IFEval 在该阶段回升至 90.4，而 ArenaHard 从 90.1 降至 88.0（表 4、5）：阶段之间可以有迁移，也可以有取舍。

**3. 数学与竞赛代码 RL：按验证成本和推理长度分别训练**

Math RL 用符号规则核验最终答案。8B 先在 24K 响应预算下训练，跳过触及上限的候选，而不是在初期就把大量截断结果都记为错误；32K 阶段不再跳过超长候选，最后扩到 40K 给难题留出更长推理空间。14B 则从 28K 直接扩到 40K。每轮遍历训练集后，按该轮验证结果暂时滤除全对或全错的题，再分别以 1% 和 10% 的概率放回；同一提示的奖励全相同时，组内比较无法提供有用的相对学习信号。

Code RL 接着使用 Math RL 的检查点，把奖励换成竞赛测试是否全部通过。它可以用自己的响应预算和采样设置；验证异步运行，不必让快速的数学符号检查和相对慢的代码测试共享一轮批次。原文的跨域保留结论来自这些阶段检查点的比较，并不意味着顺序训练天然免于遗忘。训练数据方面，SFT 与 RL 的提示严格分开，RL 各域则尽量减少重叠。

**4. 免执行 SWE RL：用参考补丁给训练候选打分**

最后一个阶段专门训练代码修复，不为每个训练候选运行软件测试。与参考补丁词法完全匹配得 1 分，未改动原代码得 0 分，无法解析得 −1 分；其余用 Kimi-Dev-72B 判断候选与参考补丁的语义相似性，取其回答 `YES` 的概率。这个分数是功能正确性的代理，不是执行验证。为缩小训练时只看参考文件与评测时看检索文件的差异，训练也混入含无关文件的多文件上下文。§4.7.2 描述了输入从 16K 扩到 24K、输出仍为 16K 的课程；§7.3 另报最终训练数据的提示长度上限，8B 为 24K、14B 为 32K。免执行仅指训练奖励，§7.4 的测试时补丁筛选仍使用执行检查。

### 损失函数 / 训练策略

各 RL 阶段共用严格在策略的分组相对策略优化（GRPO）：当前策略为同一个提示采样一组回答，以同组奖励的均值和标准差标准化每个回答的优势，再把该优势用于该回答的各个 token。每批采样后只做一次策略更新；损失按 token 汇总，而非先把每条回答平均成等权的一项，也不加 KL 正则。共享的是更新规则；提示、奖励与长度预算按阶段独立设置。

## 实验关键数据

### 主实验
下表摘自原文表 1 和 §7.4。14B 专属思考版在所列四组 LiveCodeBench 测试上领先其 SFT 教师 DeepSeek-R1-0528，但在两年 AIME 和 SWE-bench Verified 的单次生成成功率上仍落后。

准确率和解决率以百分比计；ArenaHard 是不控制风格的 LLM 裁判相对偏好分数。`avg@k` 表示对每题 $k$ 次生成的单次成功率取平均，不是 $k$ 次至少成功一次的 `pass@k`。SWE 的 `best@32` 则从 32 个候选中用测试筛选一个补丁，再计算解决率，没有用真值挑出成功的候选。

推理设置见附录 B：Cascade 的通识推理、AIME 和 LiveCodeBench 使用 64K 输出预算、温度 0.6 和 top-p 0.95；SWE 使用 32K 输出预算。表 1 的表注对统一模型的 IFEval 和 IFBench 采用两种模式的较高分；附录 B 则分别描述非思考和思考模式。基线优先使用其官方报告结果，不宜假定所有推理设置一致。

| 基准测试 | 评估指标 | Qwen3-8B | Qwen3-14B | DeepSeek-R1-0528 (671B) | Nemotron-Cascade-8B | Nemotron-Cascade-14B-Thinking |
|---|---|---|---|---|---|---|
| MMLU | pass@1 (EM) | 83.0 | 84.9 | 89.9 | 83.7 | 85.1 |
| MMLU-Pro | pass@1 (EM) | 75.1 | 77.6 | 85.0 | 75.7 | 77.0 |
| GPQA-Diamond | pass@1 (avg@8) | 62.0 | 64.0 | 81.0 | 66.5 | 69.6 |
| ArenaHard | 裁判偏好分 | 85.8 | 91.7 | 95.1 | 87.9 | 89.5 |
| IFEval (prompt strict) | pass@1 (avg@8) | 85.0 | 85.4 | 84.1 | 90.2 | 81.9 |
| IFBench | pass@1 (avg@8) | 34.4 | 33.7 | 38.0 | 40.8 | 41.7 |
| AIME 2024 | pass@1 (avg@64) | 76.0 | 79.3 | 91.4 | 89.5 | 89.7 |
| AIME 2025 | pass@1 (avg@64) | 67.3 | 70.4 | 87.5 | 80.1 | 83.3 |
| LiveCodeBench v5 | pass@1 (avg@8) | 61.2 | 65.2 | 74.8 | 74.3 | 77.5 |
| LiveCodeBench v6 | pass@1 (avg@8) | 58.3 | 63.5 | 73.3 | 71.1 | 74.6 |
| LCB Pro 25Q2 (Easy) | pass@1 (avg@8) | 46.1 | 53.6 | 63.9 | 65.7 | 68.9 |
| LCB Pro 25Q2 (Med) | pass@1 (avg@8) | 2.2 | 2.6 | 7.0 | 6.4 | 10.5 |
| SWE-bench Verified | pass@1 (avg@4) | 20.5 | 27.4 | 57.6 | 37.2 | 43.1 |
| SWE-bench TTS | best@32 | - | - | - | 43.6 | 53.8 |

### 消融实验：级联检查点比较
下表汇集原文表 2、4–8 中统一 8B 的检查点结果。IFEval 用非思考模式，其余用思考模式。这是沿同一训练顺序跟踪得分，不是等预算的混合训练对照，也不能独立估计每个阶段或训练顺序的因果效应。

| 训练阶段 | ArenaHard | IFEval (strict) | AIME 2024 | AIME 2025 | LCB v5 | LCB v6 | SWE-bench |
|---|---|---|---|---|---|---|---|
| SFT 基础模型 | 70.0 | 70.8 | 83.6 | 72.8 | 59.2 | 56.7 | 26.1 |
| + 阶段 1: RLHF | 90.1 | 50.1 | 86.1 | 75.0 | 70.2 | 67.2 | 28.2 |
| + 阶段 2: IF-RL | 88.0 | 90.4 | 86.2 | 75.2 | 70.2 | 66.7 | 28.3 |
| + 阶段 3: Math RL | 87.0 | 92.1 | 90.2 | 81.9 | 70.6 | 67.4 | 30.6 |
| + 阶段 4: Code RL | 87.8 | 90.7 | 89.1 | 80.5 | 75.3 | 71.5 | 31.6 |
| + 阶段 5: SWE RL (最终) | 87.9 | 90.2 | 89.5 | 80.1 | 74.3 | 71.1 | 37.2 |

### 关键发现
- **偏好对齐有迁移，也有代价**：RLHF 未使用数学和竞赛编程提示，统一 8B 的 AIME 2024 仍提高 2.5 个百分点，LCB v5 提高 11.0 个百分点，而 IFEval 下降 20.7 个百分点。图 8 显示 RLHF 后 LCB v6 的准确率提高、平均推理 token 数减少，但这并不证明压缩推理是增益的唯一原因。
- **保留不是不掉分**：Math RL 到 Code RL，LCB v5 从 70.6% 升到 75.3%，AIME 2025 却从 81.9% 降到 80.5%。§4.1.1 的解释依赖新旧任务共享有用行为且奖励不强烈冲突；这是一种机制假说，不是抗遗忘定理。
- **免执行奖励与测试时筛选分别有效**：表 12 使用未经数学和代码 RL 的中间 14B 模型。在给定检索前四个文件的条件下，不做奖励整形时，语义相似奖励比词法相似奖励在 avg@4 上高 1.1 个百分点（42.3% 对 41.2%）。最终 14B 的 43.1% 是 SWE-bench Verified 平均单次解决率，53.8% 是执行筛选后的 best@32，不是同一生成预算下的对照。

## 亮点与洞察
- **两种输出模式可以共用一套权重**：§6.1 的等分批次在所测 8B RLHF 设置中整体优于只训练单一模式；最终统一版与专属思考 8B 的 LCB v6 分别为 71.1% 和 71.4%（表 9）。接近不代表所有指标打平，也不能把差距收窄完全归功于批次切分。
- **训练和推理可以使用不同的验证成本**：SWE RL 训练用参考补丁评分，省去逐候选执行测试，但仍需参考补丁和语义评分模型；推理时可再下较高成本做执行筛选。
- **IOI 是带反馈的竞赛评估**：14B 思考版在 IOI 2025 评估中得到 343.37 分，达到银牌水平。§5.1 使用官方判题反馈，每题最多提交 50 次；这不是一次生成的成绩，也不表示模型实际获颁奖牌。

## 局限与展望
- **SWE 依赖评测框架**：Agentless 提供文件定位和补丁筛选流程；这一结果不能外推到需要模型自行规划的长程仓库交互。
- **更长训练输入不一定更好**：表 13 中，将训练提示上限从 32K 扩到 40K，检索前四个文件时的 avg@4 从 42.7% 降至 41.5%。这是特定中间 14B 模型上的训练数据消融；噪声增多和底座长上下文能力受限是作者提出的解释，不是已验证的原因。
- **后续工作**：作者提出进一步研究 SWE 奖励模型的训练，以及更可靠地兼顾严格指令约束的偏好奖励。

## 相关工作与启发
- **vs DeepSeek-R1 / Qwen3**：这些方案在推理 RL 中混合不同领域的提示。Cascade RL 顺序优化各域，可独立设置预算与验证器；论文的基线结果没有单独隔离训练顺序带来的性能或效率差异。
- **vs AceReason-Nemotron / DeepScaleR**：既有开源 RLVR 方案主要集中在数学与算法编程领域；本文在此基础上把偏好对齐、指令遵循、数学、竞赛编程与软件工程修复串成统一的开源后训练配方。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将级联强化学习从数学/代码扩展至偏好对齐、指令遵循、数学、竞赛编程与软件工程五个领域，系统验证了顺序分域 RL 构建通用推理模型的可行性（尽管未做等算力混合域对照）。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 8B 与 14B 模型、五个 RL 阶段的逐阶段检查点对比及 RLHF/代码/SWE 专项消融，并覆盖常规基准、SWE-bench Verified 与 IOI 2025 评测。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰，训练配方、超参数、数据过滤与消融分析交代透明详尽。
- 价值: ⭐⭐⭐⭐⭐ 公开了模型权重、训练数据与完整后训练配方，为开源社区构建统一及专属思考通用推理模型提供了可复现的实践参考。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Scaling Agentic Reinforcement Learning for Tool-Integrated Reasoning in VLMs](../../CVPR2026/llm_reasoning/scaling_agentic_reinforcement_learning_for_tool-integrated_reasoning_in_vlms.md)
- [\[ICLR 2026\] Reinforcing General Reasoning without Verifiers](../../ICLR2026/llm_reasoning/reinforcing_general_reasoning_without_verifiers.md)
- [\[ICLR 2026\] Conditional Advantage Estimation for Reinforcement Learning in Large Reasoning Models](../../ICLR2026/llm_reasoning/conditional_advantage_estimation_for_reinforcement_learning_in_large_reasoning_m.md)
- [\[ACL 2026\] Revisiting Entropy in Reinforcement Learning for Large Reasoning Models](../../ACL2026/llm_reasoning/revisiting_entropy_in_reinforcement_learning_for_large_reasoning_models.md)
- [\[NeurIPS 2026\] The Era of Agentic Organization: Learning to Organize with Language Models](the_era_of_agentic_organization_learning_to_organize_with_language_models.md)

</div>

<!-- RELATED:END -->
