---
title: >-
  [论文解读] FrontierSmith: Synthesizing Open-Ended Coding Problems at Scale
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][代码智能/开放式编程] FrontierSmith 从闭式竞赛编程题合成可按质量评分的优化任务：修改题目目标、输出约束或输入域，用想法发散度筛选候选，并交叉检查测试用例与验证器。
tags:
  - "NeurIPS 2026"
  - "代码智能"
  - "大语言模型"
  - "强化学习"
  - "GRPO"
  - "开放式编程"
  - "想法发散度"
  - "数据合成"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/code_intelligence/frontiersmith_synthesizing_open_ended_coding_problems_at_scale/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/code_intelligence/frontiersmith_synthesizing_open_ended_coding_problems_at_scale/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# FrontierSmith: Synthesizing Open-Ended Coding Problems at Scale

**会议**: NeurIPS 2026  
**arXiv**: [2605.14445](https://arxiv.org/abs/2605.14445)  
**论文**: [https://arxiv.org/abs/2605.14445](https://arxiv.org/abs/2605.14445)  
**代码**: [https://github.com/FrontierCS/FrontierSmith](https://github.com/FrontierCS/FrontierSmith)  
**领域**: 代码智能  
**关键词**: 开放式编程, 数据合成, 想法发散度, 强化学习, 智能体  
**网页版**: [https://papernotes.org/NeurIPS2026/code_intelligence/frontiersmith_synthesizing_open_ended_coding_problems_at_scale/](https://papernotes.org/NeurIPS2026/code_intelligence/frontiersmith_synthesizing_open_ended_coding_problems_at_scale/)  

## 一句话总结

FrontierSmith 将闭式竞赛题改写成可按解的质量评分的优化任务，用想法发散度与测试环境互验筛题；以 200 道合成题训练的 Qwen3.5-9B 和 27B 在 FrontierCS 与 ALE-bench 上均优于各自的基础模型。

## 研究背景与动机

闭式竞赛编程题通常有明确答案，评测可以给出通过或失败。但像集群作业调度这样的优化任务，检查一种分配是否满足约束与证明它能达到全局最优，是两件不同的事。即使都满足约束，不同分配的完工时间也可以相差很大。原文 §1 引用的 FrontierCS 算法赛道成绩体现了这一差距：人类专家为 95.41，Gemini 3.0 Pro 为 29.37；这些并非本文表 1 的模型成绩。

闭式竞赛题库已有大量可验证的题目，开放式编程题却必须同时设计目标、测试分布和能区分解法质量的验证器。FrontierCS 和 ALE-bench 分别只有约 240 和 40 道人工题。AutoCode 等已有工作可以生成闭式题或构建测试，但二元正确性不足以给多个可行解排序。

**核心 idea：从闭式题借用清晰的输入与约束，改写出可分级评分的问题，再检查不同解法是否真的采取不同策略，以及测试环境能否区分它们。**

## 方法详解

### 整体框架

FrontierSmith 不只是合成题面，还要产出能批量给提交打分的题目。算法 1 从种子池采样，经题面变异与粗筛后，用语义发散度初排缩减待建环境的候选。只有通过测试与验证器互验的题才进入执行发散度精排；入选题回到种子池供下一轮采样，也用于后续独立的 GRPO 训练。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["种子池<br/>以闭式竞赛题初始化"] --> B["题面变异与粗筛"]
    B --> C["语义发散度初排"]
    C -->|保留前 N_div 题| D["测试与验证器互验"]
    D -->|仅通过互验的题| E["执行发散度精排"]
    E -->|保留前 N_final 题| F["开放式题库<br/>用于后续 GRPO 训练"]
    F -.->|回流至下一轮| A
```

### 关键设计

**1. 题面变异与粗筛：让合法解可以按质量比较**

一份题面拆成 $(\mathcal{O},\mathcal{C}_{I},\mathcal{C}_{O})$：计算目标、输入域、合法输出约束。LLM 从种子题面抽取三者，再沿一条或多条轴改写。变换目标，例如将 2-SAT 改成在满足公式的前提下尽量少用真值；收紧输出，例如在最小生成树中加入顶点度数上限；泛化输入，例如将二分图最大独立集扩展到一般图。最后一个例子在一般图上的优化版是 NP-hard，其对应判定版才是 NP-complete。这些是已知复杂性结果的例子，并不证明任一模型生成的题都难以求优或不存在有效的最优性证书。

因此，构建测试前先让 LLM 粗筛：候选是否有可评分的优化目标、在预定规模下没有已知可行的精确求优方法、且存在多种看似合理的策略。这是经验判断，不是复杂性证明，也还没测量策略差异。

**2. 语义发散度初排：先问是否用了不同算法**

想法发散度 $d(c)$ 是从指定求解器在题目 $c$ 上的输出分布独立抽取两个解法时，其核心算法策略不同的概率；它依赖所用求解器，并不是题目本身的固定属性。第一阶段抽取 $n$ 个解法，让 LLM 裁判比较每一对：核心策略不同记 1，相同记 0。估计量就是这 $\binom{n}{2}$ 对中记 1 的比例。批处理减少裁判调用次数，但不减少要比较的解法对数。只保留前 $N_{\text{div}}$ 个候选，把昂贵的环境构建留给能激发不同策略的题。

**3. 测试与验证器互验：让策略差异有机会反映到分数上**

测试智能体生成不同规模与结构的输入，如稀疏图和稠密图，并利用抽样解法寻找能暴露其弱点的用例。验证器智能体则把优化目标写成评分程序。式 (4) 给出一种基线归一化方案：先假定目标值为正（必要时平移），将相对基线的有向改进量除以两者目标值中较大的一个。最大化时以提交减基线，最小化时反向；没有改进、崩溃、超时或输出不可解析均记 0，正改进的得分小于 1。这是示例评分方案，并非每题都用同一公式。

两个智能体用同一批抽样解来互查：测试侧复查导致执行或解析失败的输入，验证侧复查得分过度集中或排序明显不合理的情况。超过轮次上限仍不能通过则丢弃。§3.3 报告约 10% 的**入此阶段**候选得到通过互验的测试—验证器配对；通过只表示在这些检查下未发现问题，不保证评分总是正确。

**4. 执行发散度精排：再问差异体现在哪些测试上**

对通过互验的题，将解法 $s_i$ 在 $m$ 个测试上的分数组成向量 $\mathbf q_i$。式 (3) 用解法对之间的均方根分差来重新排序：

$$
\hat d_{\mathrm{exec}}(c)=\frac{1}{\binom{n}{2}}\sum_{i<j}\frac{\lVert\mathbf q_i-\mathbf q_j\rVert_2}{\sqrt m}.
$$

这个量取决于测试分布和评分尺度，不是“不同策略的概率”。例如相似算法可能因参数不同在难例上拉开分差，不同算法也可能在某批测试上得分接近。算法 1 先按语义估计截断，再按执行估计精排选前 $N_{\text{final}}$，没有把两个值加成一个联合分数。

### 一个完整示例

附录 §7.1 的字符串构造题要求输出一段能生成所有目标串的小程序。正文式 (4) 不是这道题的计分规则：这里按基线成本与提交成本的比值评分，并对比值封顶。对 `haha`、`ahaha`、`hahahaha`，分别构造且不复用的基线成本为 20；复用中间串的示例程序成本为 8，达到 $2\times10^6$ 的题内得分上限。程序是否合法可以直接检查，而合法程序仍能按成本区分；达到得分上限也不证明成本已经最小。

### 损失函数 / 训练策略

§4.1 报告共 4 轮合成：每轮从池中抽取 1,000 道种子题，每个候选采样 10 个解法，用 $N_{\text{div}}=100$ 和 $N_{\text{final}}=50$，最终得到 200 道题。正文没有交代怎样把 §3.3 的约 10% 互验通过率与每轮产出 50 题对齐，因此不能据此推算每轮需建多少个环境。

在 veRL 中用连续验证器奖励做单轮组相对策略优化（GRPO）。两种模型都训练 100 步，每 10 步评估，rollout 批大小和组大小均为 8。9B 使用学习率 $10^{-6}$、最多 16,000 个响应 token 和 8 张 A100；27B 使用 $5\times10^{-7}$、最多 32,000 个响应 token 和 32 张 H200。

## 实验关键数据

### 主实验

FrontierCS 只评测 172 道本地算法题，分数范围为 0–100；ALE-bench 使用 10 道 ALE-bench-lite 题，数值是基于 Elo 评级的表现分，不是百分数。表 1 对每题采样 5 次，Avg@5 取平均，Best@5 取最高；每个指标分别报告最优检查点，不一定来自同一步。FrontierCS 人工训练组使用的 172 题与该基准评测重叠；ALE-bench 人工训练组使用 40 道题的公开测试算奖励，与 ALE-bench-lite 评测也有题目重叠。27B 未报告 ALE-bench 人工训练组或随机奖励组。

| 模型与训练数据 | FrontierCS (Avg@5) | FrontierCS (Best@5) | ALE-bench (Avg@5) | ALE-bench (Best@5) |
|---|---|---|---|---|
| **Qwen3.5-9B** | | | | |
| Base (无 RL) | 1.80 | 5.00 | 327.22 | 327.22 |
| FrontierCS (172 题, 人类精选) | 11.17 | 16.29 | 558.49 | 762.28 |
| ALE-bench (40 题, 人类精选) | 10.64 | 15.70 | 657.40 | 750.15 |
| **FrontierSmith (200 题, 本文合成)** | **10.62** | **15.73** | **633.58** | **782.30** |
| HardTests (200 题, 闭式二元奖励) | 5.38 | 11.19 | 397.18 | 512.83 |
| Random Reward (172 道 FrontierCS 题, 随机奖励) | 3.04 | 6.93 | 376.82 | 466.73 |
| **Qwen3.5-27B** | | | | |
| Base (无 RL) | 7.70 | 13.91 | 352.52 | 498.00 |
| FrontierCS (172 题, 人类精选) | 13.98 | 21.92 | 543.80 | 843.80 |
| **FrontierSmith (200 题, 本文合成)** | **19.82** | **29.38** | **661.64** | **938.10** |
| HardTests (200 题, 闭式二元奖励) | 11.20 | 18.37 | 529.12 | 922.50 |

### 消融实验

图 4 比较 Qwen3.5-9B 的三种训练配置，各用 200 题。No Filter 同时去掉 LLM 粗筛和想法发散度筛选，仍构建测试环境，不能把差值单独归因于发散度排序。下表按 §4.3 报告的精度列数。

| 训练配置 | FrontierCS (Avg@5) | ALE-bench (Avg@5) |
|---|---|---|
| FrontierSmith 完整流水线 | 10.62 | 633.6 |
| No Filter：粗筛与发散度筛选均关闭 | 8.57 | 564.4 |
| HardTests：原始闭式题、二元奖励训练 | 5.38 | 397.2 |

§4.3 另测粗筛：100 道闭式 HardTests 题中有 9 道误通过（9% 假阳性率），100 道开放式 FrontierCS 题中有 19 道误拒绝（19% 假阴性率）。图 5 的发散度分析则在每个来源各抽 10 题，每题采样 10 个解法：语义估计在 FrontierSmith、FrontierCS、HardTests 上分别为 0.42、0.40、0.14；执行估计分别为 0.14、0.11、0.08，ALE-bench 的执行估计为 0.24。这支持其作为筛选信号，但不是对任意题库或求解器的分类保证。

### 关键发现

- **相对基础模型的收益**：表 1 的 Avg@5 中，9B 在 FrontierCS 增加 8.82 分，在 ALE-bench 增加 306.36 个评级表现分；27B 分别增加 12.12 分与 309.12 个评级表现分。
- **人工题对照的胜负取决于指标**：9B 的 FrontierCS Avg@5 低于本域人工题训练（10.62 对 11.17），ALE-bench Avg@5 也低于本域人工题训练（633.58 对 657.40），但其 ALE-bench Best@5 在 9B 组最高（782.30）。27B 在两项基准上均超过 FrontierCS 人工题训练组。训练题数量、来源不同，不能据此判定合成数据普遍优于人类编题。
- **筛选与奖励对照**：联合去除两类筛选后，FrontierCS Avg@5 下降 2.05 分。合成题训练也优于闭式 HardTests 和用 FrontierCS 题配随机奖励的 9B 对照，但两项对照都没有在同一批合成题上只替换奖励，不能隔离题面或奖励的独立因果影响。
- **长程行为是另一个评测**：图 5 使用同一批 40 题和 Harbor 中的三种代码智能体，按题目来源与智能体组合报告轮次和 token 数的几何平均。FrontierSmith 上 Claude SDK 为 113 轮、约 630 万 token；ALE-bench 上三种智能体均超过 100 轮、300 万 token，而 HardTests 与 FrontierCS 在本实验中仍表现为短程。行为指标不是正确率，也不是单轮 GRPO 的训练轨迹。

## 亮点与洞察

- **不必先知道最优解，也能构造学习信号**：基线仅是评分参照；它即使很普通，也能把通过可行性检查的不同解区分开。分数因此表示在特定测试上相对基线的改进，不是距全局最优的差距。
- **把环境构建留给更有希望的题**：语义初排无需先写测试与验证器；执行精排再检查策略差异是否转成现有测试能够观测到的表现差异，两次筛选回答的不是同一个问题。

## 局限与展望

- **环境仅限于自包含算法题**：流水线处理标准文本输入输出，尚未覆盖依赖云服务、GPU 内核调优或多文件仓库的工程型任务；扩展还需要可复现的执行环境。
- **训练是单轮而非多轮**：论文只做了 100 步单轮 GRPO，未验证在训练时让策略多轮调用工具是否更有效。
- **筛选依赖具体求解器与测试集**：高发散度可能来自实现或参数差异，低发散度也可能来自求解器本身的偏好。互验只覆盖抽样解和生成的测试，无法排除共同盲点。

## 相关工作与启发

- **vs HardTests / CodeContests+**：这些工作扩展闭式题的测试覆盖，目标仍是通过或失败；FrontierSmith 同时改写题目并构造能比较合法解质量的验证器。
- **vs NP-Engine**：NP-Engine 使用人工选定的 10 类经典 NP-hard 任务及手工验证器；FrontierSmith 从种子题改写题面并生成对应验证器，但没有证明它能推广到任意种子或任务域。

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ 首次提出以闭式竞赛题为种子三向变异合成开放式问题的方法，并形式化提出想法发散度度量。
- 实验充分度: ⭐⭐⭐⭐⭐ 在两大多元开放式基准上对比了 9B 与 27B 尺度、人类真题与多种基线，消融与长程智能体行为分析完备。
- 写作质量: ⭐⭐⭐⭐⭐ 框架架构清晰，数学公式严密，三元组变异与双阶段过滤阐述透彻。
- 价值: ⭐⭐⭐⭐⭐ 为大模型代码能力从做题家走向工业界长程启发式优化开辟了高效、低成本的合成数据路径。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] MLR-Bench: Evaluating AI Agents on Open-Ended Machine Learning Research](../../NeurIPS2025/code_intelligence/mlr-bench_evaluating_ai_agents_on_open-ended_machine_learning_research.md)
- [\[NeurIPS 2026\] Sandboxed Coding Agents are Competitive Omni-modal Task Solvers](https://papernotes.org/NeurIPS2026/code_intelligence/sandboxed_coding_agents_are_competitive_omni-modal_task_solvers/)
- [\[NeurIPS 2026\] Self-Evolving Coding Rules for AI Coding Agents](https://papernotes.org/NeurIPS2026/code_intelligence/self_evolving_coding_rules_for_ai_coding_agents/)
- [\[NeurIPS 2026\] Do Coding Agents Deceive Us? Detecting and Preventing Cheating via Capped Evaluation with Randomized Tests](https://papernotes.org/NeurIPS2026/code_intelligence/do_coding_agents_deceive_us_detecting_and_preventing_cheating_via_capped_evaluat/)
- [\[NeurIPS 2026\] Murphy: Feedback-Aware GRPO with Retrospective Credit Assignment for Multi-Turn Code Generation](murphy_feedback-aware_grpo_with_retrospective_credit_assignment_for_multi-turn_c.md)

</div>

<!-- RELATED:END -->
