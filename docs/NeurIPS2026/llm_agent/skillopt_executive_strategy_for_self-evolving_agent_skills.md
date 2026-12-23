---
title: >-
  [论文解读] SkillOpt: Executive Strategy for Self-Evolving Agent Skills
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][LLM Agent][智能体技能] SkillOpt 在不更新模型权重的情况下优化外部技能文档，结合小批次反思、文本编辑预算与留出集门控，在 52 个评测单元中均达到最优或并列最优。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "智能体技能"
  - "文本空间优化器"
  - "领域自适应"
  - "轨迹反思"
  - "验证门控"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/skillopt_executive_strategy_for_self-evolving_agent_skills/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/skillopt_executive_strategy_for_self-evolving_agent_skills/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SkillOpt: Executive Strategy for Self-Evolving Agent Skills

**会议**: NeurIPS 2026  
**arXiv**: [2605.23904](https://arxiv.org/abs/2605.23904)  
**OpenReview**: [https://openreview.net/forum?id=bgUar0JP5t](https://openreview.net/forum?id=bgUar0JP5t)  
**领域**: LLM Agent  
**关键词**: 智能体技能, 文本空间优化器, 领域自适应, 轨迹反思, 验证门控  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/skillopt_executive_strategy_for_self-evolving_agent_skills/](https://papernotes.org/NeurIPS2026/llm_agent/skillopt_executive_strategy_for_self-evolving_agent_skills/)  

## 一句话总结
SkillOpt 把冻结智能体的外部技能文档当作可优化状态，用小批次反思生成限量编辑，并只采纳提高留出选择集得分的版本，在所测 52 个模型–基准–执行环境组合上均达到最优或并列最优。

## 研究背景与动机
模型能完成某项任务，并不意味着它每次都能选对证据、遵循领域流程或按评测要求交付结果。这些差异往往可以用自然语言写成规程，不必改变模型权重；对无法微调的模型，这也是一个可用的适配入口。问题是，从一次失败中总结出来的修复未必能跨样本复用，整体重写也可能抹掉已经有效的规则。

Trace2Skill 从轨迹提炼规程，TextGrad 和 GEPA 用文本反馈优化提示词；SkillOpt 关注的是如何让一份可重复部署的技能文档有据可依地逐步改进。**核心 idea：让冻结模型产生行为证据，让独立的优化器角色提出有限的文本修改，再用另一批任务判断哪一版值得留下。**

## 方法详解

### 整体框架
SkillOpt 的输入是初始技能、固定的目标模型与执行环境，以及划分好的任务集合。目标模型用当前技能在训练任务上产生带分数的轨迹，优化器模型依次做小批次反思和有界文本更新；候选文档进入选择集门控，只有得分提升才替换当前版本。周期级慢更新与元记忆跨轮整合证据：慢更新也要经过门控，元记忆只供优化器使用。部署时只有选出的技能进入目标模型上下文，不再执行优化循环。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["训练任务与当前技能"] --> B["冻结模型采样轨迹"]
    B --> C["小批次反思"]
    C --> D["有界文本更新"]
    D --> E{"选择集门控"}
    E -->|提升则更新当前版本| A
    E -.->|未提升则记录拒绝| C
    E -->|周期结束| F["慢更新与元记忆"]
    F -->|慢更新候选| E
    F -.->|仅供优化器参考| C
    E -->|训练结束时导出最佳版本| G["部署：技能文本与冻结模型"]
```

### 关键设计

**1. 小批次反思：从成败轨迹识别重复模式**

一次训练任务返回一条执行轨迹和一个介于 $0$ 与 $1$ 的任务分数。只凭单条轨迹改规程，很难区分偶然失误和共性问题。目标模型先用同一版技能跑完一批任务；优化器将成功与失败分别切成反思小批次，从失败中找反复出现的缺陷，从成功中找值得保留的做法。分组内先合并，再跨组合并，优先保留系统性的纠错，并去掉重复、冲突或只对单题有用的建议。一次更新可以汇总多个采样批次，不必每采一批就改文档。

**2. 有界文本更新：限制一次能改多少条**

这里的文本学习率 $L_t$ 是第 $t$ 步最多采纳的编辑条数，不是梯度步长，也不直接限制改动的 token 数。优化器对合并后的编辑排序，并只保留预算内的建议。默认的补丁模式用局部增删替换保留既有规程；另有根据有限建议重写全文的模式，因此约束编辑提案数并不等于限制所有模式下的语义变化。默认余弦调度让早期有较大的修改空间，后期收紧预算；论文也支持常数、线性和自主调度。

**3. 选择集门控：区分合理提案和实测改进**

同一个冻结模型、执行环境和评分器在留出选择集上评估候选。只有候选的平均分严格高于当前版本才采纳，平分也拒绝；已评过的相同文本可复用缓存分数。被拒绝的编辑、相关失败模式与分数变化留在本周期缓冲区，供后续反思参考，下个周期清空。缓冲记录是对一组候选修改的反馈，不能据此确定其中哪一条导致了退化。

**4. 慢更新与元记忆：分别巩固任务规程与编辑经验**

从第 2 个周期末开始，慢更新把上一周期和本周期的技能放到同一批训练任务上比较，区分改进、退化、持续失败和稳定成功。根据这些配对观察提炼的长期规程写入受保护区域，普通单步补丁不能覆盖它，而写入后的候选仍需过选择集门控。另一个产物是优化器侧的元记忆：它总结哪些编辑模式值得延续，用于后续反思、合并和排序，不作为部署技能的一部分。

### 一个完整示例
论文 §4.5 的 SpreadsheetBench 案例中，初始技能已经能指导一般表格操作，问题在于它还没有对齐评分器读取的结果形态。优化后的技能增加了对工作簿结构、单元格结果与保存后校验的约束：例如依赖重新计算的公式与评测所读到的静态结果并不总是一致。该代表性运行的留出测试分数从 40.4 升到 78.9；这不是表 1 的 41.8→80.7，也没有逐补丁的验证分数可用来给上述规则单独归因。

### 损失函数 / 训练策略
原文式 (1)–(3) 定义的是选择目标，而非可微损失。训练集提供候选所需的经验；设 $r_x(s)$ 为技能 $s$ 在任务 $x$ 上的得分，选择集 $D_{\mathrm{sel}}$ 上的均分定义为：

$$
\widehat R_{\mathrm{sel}}(s)=\frac{1}{|D_{\mathrm{sel}}|}\sum_{x\in D_{\mathrm{sel}}} r_x(s).
$$

在初始版本和实际评估的候选之间，门控按该分数选出最佳版本，最终分数只在独立测试集上报告。规则直接保证的是记录下来的接受分数严格上升；它不证明搜索能找到全局最优，也不保证真实任务表现或测试分数逐步上升。「学习率」和「动量」是设计类比，不是收敛定理。

默认训练 4 个周期，每步采样 40 个任务，反思小批次大小为 8，初始编辑预算 4，余弦衰减下限 2，慢更新比较 20 个任务。部分基准按训练池和执行方式调整这些设置。

## 实验关键数据

### 主实验
表 1 比较 7 个目标模型、6 个基准、3 种执行模式，三者并非全交叉：直接交互覆盖 42 个单元，两个工具环境各用 GPT-5.5 评测 5 个基准；需要持久具身交互的 ALFWorld 未在两环境中测试。下表为 GPT-5.5 测试集摘录，分数按各基准原生评测器换算为百分数；均分增益相对同环境的无技能基线，单位为百分点。数据集型基准使用确定性划分（种子 42），选择集只用于选择技能，测试集只用于报告。

| 配置 | 执行模式 | SearchQA | Spreadsheet | OfficeQA | DocVQA | LiveMath | ALFWorld | 均分增益 |
|---|---|---|---|---|---|---|---|---|
| No skill | Direct Chat | 77.7 | 41.8 | 33.1 | 78.8 | 37.6 | 83.6 | 基线 (58.8) |
| Human skill | Direct Chat | 81.8 | 72.9 | 66.9 | 90.1 | 38.4 | 91.8 | +14.9 |
| LLM skill | Direct Chat | 80.9 | 43.2 | 51.7 | 89.6 | 40.0 | 93.3 | +7.7 |
| Trace2Skill | Direct Chat | 82.4 | 49.6 | 65.7 | 90.6 | 52.0 | 87.3 | +12.5 |
| TextGrad | Direct Chat | 81.4 | 41.1 | 42.0 | 87.2 | 49.2 | 82.8 | +5.2 |
| GEPA | Direct Chat | 84.8 | 73.6 | 63.9 | 89.1 | 43.2 | 85.8 | +14.6 |
| **SkillOpt** | Direct Chat | **87.3** | **80.7** | **72.1** | **91.2** | **66.9** | **95.5** | **+23.5 (82.3)** |
| No skill | Codex Harness | 81.8 | 27.5 | 38.3 | 87.2 | 35.2 | – | 基线 (54.0) |
| EvoSkill | Codex Harness | 61.4 | 67.5 | 42.4 | 89.3 | 63.2 | – | +10.8 |
| **SkillOpt** | Codex Harness | **87.3** | **85.0** | **51.1** | **92.2** | **78.4** | – | **+24.8 (78.8)** |
| No skill | Claude Code | 81.9 | 22.1 | 57.6 | 86.6 | 40.8 | – | 基线 (57.8) |
| EvoSkill | Claude Code | 84.0 | 75.0 | 70.3 | 87.2 | 52.0 | – | +15.9 |
| **SkillOpt** | Claude Code | **85.9** | **80.4** | **71.5** | **90.1** | **56.5** | – | **+19.1 (76.9)** |

均分增益按表中显示分数计算后四舍五入。直接交互逐列选当列最强基线，均分为 76.9，SkillOpt 比它高 5.4 个百分点；Codex 和 Claude Code 上相对 EvoSkill 的均分增益分别为 14.0 和 3.2 个百分点。这些是同环境内的比较，不是对执行环境本身的排名。

### 消融实验
表 3 使用 GPT-5.5 作为目标模型与优化器。下列是消融协议的留出测试分数（%），默认行不等同于表 1 的主结果。

| 配置 | SearchQA | SpreadsheetBench | LiveMath | 说明 |
|---|---|---|---|---|
| **默认完整配置（初始 $L_t=4$）** | **87.1** | **77.5** | **61.3** | 默认余弦调度 |
| 动态学习率 | 85.8 | 71.8 | 54.0 | 表 3 的 dynamic lr 变体 |
| 不设编辑预算 | 84.6 | 75.7 | 57.3 | 表 3 的 without lr 变体 |
| 移除拒绝缓冲 | 85.5 | 72.9 | 58.9 | 分别下降 1.6、4.6、2.4 个百分点 |
| 仅移除元记忆 | 85.1 | 75.7 | 58.1 | 保留慢更新 |
| 移除元记忆与慢更新 | 86.3 | 55.0 | 59.7 | 电子表格下降 22.5 个百分点 |

### 关键发现
- **消融不能把全部收益归给单一模块。** 表 3 没有只关闭慢更新或关闭门控的单独对照。相对仅移除元记忆，再移除慢更新使电子表格进一步下降，但 SearchQA 和 LiveMath 回升，仍低于默认配置。表 2(e) 中常数调度的电子表格得分 80.7 高于默认余弦的 77.5。训练量扫描的划分在表 2(a) 注释写为 4:1:5，但附录 C 写为 2:1:7，不能据此确定该扫描的确切划分。
- **迁移收益取决于方向与参照。** 表 4 中，SpreadsheetBench 的 Codex→Claude Code 迁移达到 81.8，较目标环境无技能的 22.1 高 59.7 个百分点，略高于目标环境直接训练的 80.4；反方向从无技能的 27.5 升至 71.1，仍低于直接训练的 85.0。OlympiadBench→Omni-MATH 在 GPT-5.4 上为 56.6→60.3，其余两款模型也有较小正增益。表 5 在 4 个匹配单元中观察到更强优化器的收益更大，这不是对所有模型的保证。
- **部署文本短，不等于训练便宜。** 表 6 的六个 GPT-5.5 双角色案例，最终文本为 379–1,995 tokens，共接受 1–4 次有界更新（中位数 2.5）；一次更新可包含多条编辑。SpreadsheetBench 的文档从 224 增至 1,995 tokens，训练用量为 21.4M tokens。表中单位增益成本与表 1 的无技能增益并非处处能直接换算，例如 OfficeQA 的 20.8M tokens 除以表 1 的 39.0 个百分点并不等于表 6 的 1.1M tokens/百分点，不应混用。

## 亮点与洞察
- **将文本技能变成可独立验证的适配状态。** 对同一个冻结模型，可以比较不同规程在相同任务协议下的实际效果，而不是只凭编辑后的文字更有说服力来选版本。
- **拒绝候选不等于丢弃证据。** 缓冲区令失败提案仍有训练价值，又不会把它写入部署文本。部署不调用优化器，但输入多了一份技能，并不意味着推理 token 或延迟一定不变。

## 局限与展望
- **依赖可靠评分。** 重复使用的选择集可能被适配，评分波动也可能改变接纳决策。§4.2 的检查点趋势是有限的经验支持，不是防过拟合保证；开放任务还需要可信的人类或模型评审。
- **单域技能难以覆盖差异很大的任务。** 论文只在几个指定的跨模型、环境与近邻基准方向检验了迁移，部署到更远的领域仍需重新评测。作者提出多技能库、偏好门控与向权重蒸馏作为后续方向。

## 相关工作与启发
- **vs TextGrad / GEPA**: 两者用反思优化提示词；SkillOpt 在本文对照中改的是持久技能文档，用显式预算控制一次文本更新。
- **vs Trace2Skill / EvoSkill**: Trace2Skill 从轨迹提炼技能，本文的基线不使用 SkillOpt 的迭代选择门控；EvoSkill 同样根据失败演进技能，但没有使用本文的编辑预算和拒绝缓冲。结果对比不能单独归因给任一机制。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统性将深度学习优化思想完整映射到离散自然语言技能的闭环训练中。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 7 款模型、6 项硬核基准、3 种执行环境共 52 组测试，包含完备的消融与迁移分析。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑结构严谨，理论类比贴切生动，图表信息充沛且叙述清晰。
- 价值: ⭐⭐⭐⭐⭐ 为冻结大模型与智能体系统在闭源、受限资源环境下的领域自适应指明了轻量且强大的工业级落地路径。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] MemSkill: Learning and Evolving Memory Skills for Self-Evolving Agents](memskill_learning_and_evolving_memory_skills_for_self_evolving_agents.md)
- [\[NeurIPS 2026\] SkillForge: Co-Evolving Skills and Agents via Dynamic Skill Lifecycles](https://papernotes.org/NeurIPS2026/llm_agent/skillforge_co-evolving_skills_and_agents_via_dynamic_skill_lifecycles/)
- [\[NeurIPS 2026\] EvoMemBench: Benchmarking Agent Memory from a Self-Evolving Perspective](evomembench_benchmarking_agent_memory_from_a_self_evolving_perspective.md)
- [\[NeurIPS 2026\] SePO: Self-Evolving Prompt Agent for System Prompt Optimization](sepo_self_evolving_prompt_agent_for_system_prompt_optimization.md)
- [\[NeurIPS 2026\] SkillOS: Learning Skill Curation for Self-Evolving Agents](skillos_learning_skill_curation_for_self-evolving_agents.md)

</div>

<!-- RELATED:END -->
