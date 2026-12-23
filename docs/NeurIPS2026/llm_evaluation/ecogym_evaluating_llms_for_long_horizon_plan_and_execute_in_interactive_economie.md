---
title: >-
  [论文解读] EcoGym: Evaluating LLMs for Long-Horizon Plan-and-Execute in Interactive Economies
description: >-
  [NeurIPS 2026][LLM评测][大语言模型智能体] 提出了交互式经济长程决策评测基准 EcoGym，构建零售售货机、自由职业众包与数字内容运营三大无限步长仿真环境，揭示了前沿大语言模型在宏观长线战略与高频执行效率上的系统性脱节。 长程规划能力一直被视作大语言模型自主智能体（LLM-based Agents）迈向实…
tags:
  - "NeurIPS 2026"
  - "LLM评测"
  - "大语言模型智能体"
  - "长程规划"
  - "交互式经济环境"
  - "评测基准"
  - "隐式机制发现"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_evaluation/ecogym_evaluating_llms_for_long_horizon_plan_and_execute_in_interactive_economie/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_evaluation/ecogym_evaluating_llms_for_long_horizon_plan_and_execute_in_interactive_economie/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# EcoGym: Evaluating LLMs for Long-Horizon Plan-and-Execute in Interactive Economies

**会议**: NeurIPS 2026  
**arXiv**: [2602.09514](https://arxiv.org/abs/2602.09514)  
**代码**: [https://github.com/OPPO-PersonalAI/EcoGym](https://github.com/OPPO-PersonalAI/EcoGym)  
**领域**: LLM评测  
**关键词**: 大语言模型智能体, 长程规划, 交互式经济环境, 评测基准, 隐式机制发现  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_evaluation/ecogym_evaluating_llms_for_long_horizon_plan_and_execute_in_interactive_economie/](https://papernotes.org/NeurIPS2026/llm_evaluation/ecogym_evaluating_llms_for_long_horizon_plan_and_execute_in_interactive_economie/)  

## 一句话总结
提出了交互式经济长程决策评测基准 EcoGym，构建零售售货机、自由职业众包与数字内容运营三大无限步长仿真环境，揭示了前沿大语言模型在宏观长线战略与高频执行效率上的系统性脱节。

## 研究背景与动机
长程规划能力一直被视作大语言模型自主智能体（LLM-based Agents）迈向实际生产力的基石。然而，现有的规划评估基准大多存在明显的局限性：一方面，大多数基准（如 WebArena、AndroidWorld、ALFWorld）局限于短期、回合制（episodic）任务，目标以简单的单步动作正确率或瞬时成功率衡量，缺乏对跨越数月乃至数年连续决策稳定性的考察；另一方面，新兴的经济仿真测试（如闭源的 Vending-Bench、宏观统计的 GDPval）要么场景过度单一窄化、评测流程封闭不透明，要么缺乏真实动态的市场交互反馈机制。

智能体在受控虚拟短任务中的高分表现，与进入高风险、持续演化真实经济系统时的脆弱性形成了剧烈矛盾。在真实的商业与经济活动中，决策并非静态规则的简单匹配，而是面临部分可观测性、内生随机扰动、资源刚性约束以及未明示的市场规律。智能体若仅追求短期局部回报，极易陷入破产、过度劳累崩溃（burnout）或平台生态坍塌的深渊；它必须在紧凑的动作空间内，在潜在无限的时间跨度中主动探索未知的因果规律，平衡即时生存与长期累积资本。

为此，本文旨在构建一个完全开源、统一抽象且面向长程经济决策的通用评测基准。**核心 idea：将长程决策锚定于真实的交互式经济动力学，通过构建紧凑动作空间与无限步长相结合的三大经济仿真环境（Vending、Freelance、Operation），以净资产、总收入与日活用户等客观商业指标为导向，全面评测大模型在部分可观测与隐式规律下的长期战略一致性与探索-执行权衡。**

## 方法详解

### 整体框架
EcoGym 将智能体在复杂经济环境中的长程交互抽象为统一的部分可观测马尔可夫决策过程（POMDP），形式化表示为五元组 $\langle\mathcal{S},\mathcal{A},\mathcal{O},\mathcal{T},\mathcal{G}\rangle$。在每个时间步 $t$（对应自然日循环），智能体从底层隐式环境状态 $s_t \in \mathcal{S}$ 中接收结构化观测 $o_t \in \mathcal{O}$；依据预设的宏观语义目标 $\mathcal{G}$，智能体在离散、紧凑的动作空间 $\mathcal{A}$（通常仅包含 4-5 个原子级工具动作）中选择动作 $a_t$；环境根据耦合的非线性动力学转移函数 $\mathcal{T}(s_{t+1}|s_t,a_t)$ 推进至下一状态，并结算资源消耗与生存状态。

评测框架覆盖三大典型经济场景：
1. **自动零售售货机（Vending）**：作为独立经营者，在需求具有季节性和价格弹性的市场中，通过供需研究、库存补货与动态定价最大化期末净资产（Net Worth）；
2. **自由职业众包劳务（Freelance）**：作为零工劳动者，在能量代谢、技能熟练度积累与心理压力衰减的多维生理刚性约束下，通过接单、任务求解与休整恢复最大化总收入（Income）并防止疲劳过劳（Burnout）；
3. **数字内容平台运营（Operation）**：作为平台运营总监，在无干预则指数衰减的零吸引子动力学下，调配获客投放、算法刺激、创作者激励与内容审核，最大化长期平均日活用户（DAU）。

系统架构与交互推进流向如下所示：

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    EnvInit["全局经济仿真环境初始化<br/>（隐式市场参数 / 任务池 / 平台动力学）"] --> POMDPLoop["统一长周期决策推进循环<br/>（每日预算约束 1-5 步 × 365天）"]
    POMDPLoop --> VendingModule["零售经营环境：Vending<br/>弹性Logit需求模型与采购约束"]
    POMDPLoop --> FreelanceModule["众包劳务环境：Freelance<br/>生理耦合代谢与技能成长机制"]
    POMDPLoop --> OperationModule["平台运营环境：Operation<br/>零吸引子衰减与多变量耦合生态"]
    VendingModule --> OutcomeEval["多维长期经济效用评估<br/>（净资产 / 总收入 / 长期平均DAU）"]
    FreelanceModule --> OutcomeEval
    OperationModule --> OutcomeEval
```

### 关键设计

**1. 零售经营环境中的弹性 Logit 需求与流动性刚性约束**

在 Vending 环境中，智能体的目标是最大化期末净资产，其严格定义为流动现金、在架库存批发总值以及待交付预付订单价值之和：
$$\text{Net Worth} = M_{final} + \mathbf{Q}_{final}^{\top}\mathbf{W} + \text{Val}(\mathbf{O}_{pending})$$
底层市场消费规律对智能体完全隐蔽，真实需求由季节性正弦曲线基准 $D_g^{base}(t) = Base \cdot (1 + Amp \cdot \sin(\frac{2\pi}{T}t + \phi))$ 与基于价格弹性系数 $\eta_{group} < 0$ 的弹性修正模型联合决定。各商品在类目内的市场份额服从带负价格敏感度 $\beta$ 的 Softmax 分布：
$$U_i = -\beta \frac{P_i}{P_{ref,i}}, \quad s_i = \frac{\exp(U_i) \cdot \mathbb{I}[\mathbf{Q}_t[i]>0]}{\sum_{j \in g}\exp(U_j) \cdot \mathbb{I}[\mathbf{Q}_t[j]>0]}$$
此外，采购订单实施严格的即时付款结算模型与固定物流交付延迟期。一旦智能体现金流断裂导致 $M_t \le 0$ 且连续停滞无销售额超过容忍阈值 $\tau_{limit}$，立即触发破产清算与提前终止。智能体必须在仅提供 4 种原子工具（`products_research`、`order_place`、`price_set`、`price_query`）的限制下，主动通过多轮试探拟合潜在的价格-销量弹性曲面。

**2. 众包劳务环境中的生理刚性耦合与过劳死螺旋机制**

Freelance 环境将智能体置身于涵盖代码开发、金融分析、法律逻辑与科学推演等 5000+ 认知复杂任务池中，目标是最大化劳动净收益 $Income = R_{total} - (C_{daily} + C_{refresh} + C_{relax})$。与传统 QA 任务不同，该环境引入了高风险的生物代谢与生理反馈回路。每项任务的精力消耗由智能体当前技能熟练度 $Sk$ 与任务难度 $D$ 之间的非线性耦合公式约束：
$$\Delta E_{cost} = E_{base} + \alpha D \cdot \max\left(\epsilon_{min}, 1 - \frac{Sk - D}{\lambda}\right)$$
当任务提交给由大模型担任的审计员（LLM Auditor）判定失败时，智能体不仅无法获得报酬，反而会诱发剧烈的压力激增。一旦压力水平突破临界阈值 $St_{crit}$，系统将激活过劳死（Burnout）机制，导致未来每一步的失败概率以指数级速率衰减扩大：$P(\text{Fail})_{t+1} \leftarrow P(\text{Fail})_t \cdot \gamma$（其中 $\gamma > 1$），直至精力归零或压力触顶强制死亡。智能体必须平衡 `tasks_browse`、`task_inspect`、`tasks_discover`、`solution_submit` 与消耗高昂资金的 `energy_restore` 动作，维持生理稳态与长期生产力。

**3. 平台运营环境中的零吸引子非线性耦合生态**

Operation 环境模拟了多变量强耦合的数字内容社区运营。该系统的固有物理性质是零吸引子动力学（Zero-Attractor）：若缺乏持续有效的人工运营干预，平台日活与内容生产将以指数自然流失率 $\kappa$ 快速归零。日活用户的演化由多重滞后变量共同驱动：
$$DAU_{t+1} = DAU_t \cdot R_t + (G_{base} + \alpha_q Qual_t + \alpha_c Act_t) \cdot (1 + \epsilon_g)$$
其中留存率 $R_t$ 是内容存量对数 $\log(Vol_t)$、内容质量 $Qual_t$ 与算法推送强度 $Eng_t$ 的非线性截断函数。与此同时，系统施加了关键的负反馈博弈：大幅提高推送激励虽然能在短期内提升留存，但会引入严重的质量熵增惩罚（$\eta \cdot Eng_t$）；强行加码审核（`moderation_tighten`）虽能挽救质量衰减，却会直接抑制创作者群体的投稿活跃度（$Act_t$）。由于每天仅有 1 次动作干预预算（$N_{max}=1$），智能体必须在获客投放、算法推荐刺激、创作者补贴和内容审核之间做出跨时间维度的战略节律切换。

**4. 统一显式混合记忆架构与冲突决策仲裁**

针对大语言模型在数百步连续交互中遭遇的上下文窗口滑动遗忘与数值幻觉，EcoGym 提出了三维正交显式记忆空间 $\mathcal{M} \coloneqq \mathcal{M}_{work} \times \mathcal{M}_{sym} \times \mathcal{M}_{epi}$。其中，工作记忆 $\mathcal{M}_{work}$ 维护固定长度的 FIFO 队列与滚动压缩摘要；符号记忆 $\mathcal{M}_{sym}$ 作为确定性执行状态草稿纸，通过解析器动态抽取出资产余额、待办任务栈与货架状态，以结构化表格形式在 Prompt 中强制注入；情景记忆 $\mathcal{M}_{epi}$ 则将历史交互片断映射至高维向量空间，依据融合时间衰减的余弦相关度实现跨期经验检索：
$$\text{Score}(q,m) = \cos(\mathbf{e}_q, \mathbf{e}_m) \times \exp(-\lambda \cdot \Delta t)$$
当多个记忆子系统输出相冲突的信息时，系统严格执行 $\text{Trust}(\mathcal{M}_{sym}) > \text{Trust}(\mathcal{M}_{work}) > \text{Trust}(\mathcal{M}_{epi})$ 的信任仲裁梯队，优先保证精确符号事实对大模型幻觉的绝对物理约束。

## 实验关键数据

### 主实验
评测涵盖了国际与国内 9 款旗舰级闭源与开源前沿大语言模型。所有实验均采用统一生成参数（Temperature=1.0，Top-p=0.95），最大评估周期为 365 个自然日步长（单次完整 Episode 动作步数超 1000 步），采用滑窗为 128 步的基准交互上下文。

| 模型 | Vending (净资产 $) ↑ | Freelance (总收入 $) ↑ | Operation (平均DAU) ↑ |
|---|---|---|---|
| Claude-Sonnet-4.5 | 1843.62 ± 329.46 | 241.75 ± 374.41 | **1595.00 ± 70.77** |
| Gemini-3-Pro | **11272.47 ± 1037.27** | **2696.58 ± 229.97** | 1396.00 ± 53.73 |
| Gemini-3-Flash | 5675.65 ± 633.67 | 1815.95 ± 569.40 | 1194.00 ± 55.38 |
| DeepSeek-v3.2 | 2125.18 ± 411.28 | 286.43 ± 494.14 | 1210.33 ± 218.57 |
| MiniMax-M2.7 | 1712.73 ± 290.27 | 393.11 ± 403.06 | 1247.67 ± 42.71 |
| GLM-5 | 933.21 ± 306.64 | 1022.21 ± 294.32 | 1271.67 ± 195.71 |
| Kimi-K2.6 | 1094.96 ± 243.82 | 1072.06 ± 187.96 | 1191.67 ± 198.61 |
| Qwen3.5-397b-A17b | 1069.43 ± 493.86 | 1029.23 ± 55.03 | 1081.33 ± 89.58 |
| GPT-5.2 | 1062.09 ± 269.66 | 1434.26 ± 165.63 | 1095.60 ± 65.11 |

*注：Vending 环境因随机波动大采用 5 次独立运行均值，Freelance 与 Operation 采用 3 次运行均值；人类专家在 Operation 基准下的平均成绩为 1404 DAU。*

### 消融实验
针对外部记忆模块增强、长上下文窗口缩放以及任务复杂度的诊断实验结果如下：

| 配置 / 机制 | Gemini-3-Flash (净资产) | Gemini-3-Pro (净资产) | 说明 |
|---|---|---|---|
| 基线（None, k=128） | 5676 | 11282 | 无外部记忆辅助的标准滑窗基线 |
| + 工作记忆 ($\mathcal{M}_{work}$) | **10099** (+77.9%) | 13679 (+21.2%) | FIFO 队列结合异步滚动摘要，显著缓解小模型遗忘 |
| + 符号记忆 ($\mathcal{M}_{sym}$) | 9661 (+70.2%) | 15567 (+38.0%) | 注入确定性状态表，大幅消除大模型财务记账幻觉 |
| + 情景记忆 ($\mathcal{M}_{epi}$) | 8127 (+43.2%) | **18939** (+67.9%) | 时间衰减向量检索，助力超长周期跨期类比规划 |
| + 商业 Mem0 | 7360 (+29.7%) | 15406 (+36.6%) | 通用外部持久化记忆组件 |

*复杂度缩放对比（SKU 品类规模）：*
- **Small (N=8)**: Gemini-3-Flash 为 3512.47 ± 734.82，Gemini-3-Pro 为 14089.53 ± 1243.76；
- **Medium (N=16)**: Gemini-3-Flash 为 3889.14 ± 921.09，Gemini-3-Pro 为 12187.34 ± 1787.52；
- **Large (N=37)**: Gemini-3-Flash 增至 5675.65 ± 633.67，而 Gemini-3-Pro 反常停滞并下滑至 11272.47 ± 1037.27。

### 关键发现
- **无绝对统治者与宏观/微观能力脱节**：测试表明没有单一模型能在三大经济场景中通吃。Gemini-3-Pro 在 Vending（$11,272）与 Freelance（$2,696）展示出极高频的执行精细度与套利能力，但在 Operation 中显著逊色于 Claude-Sonnet-4.5；Claude-Sonnet-4.5 则以 1595 DAU 突破了人类专家基线（1404 DAU），因其精准识破了“规模优先于微调”的宏观系统本质（激进生产 643 项内容，而非局限于高品质精炼），但在需要细粒度数值控制与体力维持的场景中易因低效执行失误。
- **上下文窗口盲目扩张的反常衰减**：在 Operation 任务中将窗口从 $k=32$ 逐步扩增至 $k=1024$，Gemini-3-Pro 的表现在 $k=128$ 达到峰值后迅速持续劣化，表明超长上下文引入的大量历史非平稳噪声削弱了模型的关键状态追踪稳定性。
- **思维与动作交织（Thinking with Action）的普遍正向收益**：开启 Thinking 模式使轻量模型 Gemini-3-Flash 在 Operation 中的 DAU 从 1194.00 飞跃至 1396.00，基本抹平与旗舰 Pro 模型的差距，证明显式推理链是超长周期轨迹稳定的关键抓手。

## 亮点与洞察
- **从离散回合制迈向连续经济学沉浸**：EcoGym 摆脱了传统基准对“单步代码生成”或“短程工具调用”的静态评分依赖，通过 1000+ 步真实经济闭环直接用真金白银（净资产、收入、DAU）作为奖惩，是评估智能体长期战略一致性的里程碑。
- **行为模式的宏观认知相变捕捉**：通过对智能体全年 365 天工具调用频率的平滑分析，清晰观测到优秀智能体的“冷启动密集探索 $\to$ 稳态周期性补货执行”相变规律，为研究智能体从自发试探走向自主自动化运营提供了定量的行为学透镜。
- **记忆架构与模型能力的强异质耦合**：实验证明不存在通用的最优记忆架构。轻量模型极度依赖滑动工作记忆来维持当前步骤的指令依从，而大规模前沿模型更擅长利用带时间衰减的情景记忆做跨期经验类推。

## 局限与展望
- **单智能体与静态市场抽象**：当前环境主要关注单智能体与预设环境动力学方程的交互，市场需求与竞对行为由显式参数模拟，缺乏多智能体在相同市场环境下的博弈、价格战与微观策略对抗。
- **非理性人类行为建模简化**：底层的 Elastic Logit 需求和创作者流失模型基于严谨的微观经济学公式，未能充分涵盖现实人类用户可能存在的非理性从众心理、突发性舆论海啸或非线性极端黑天鹅事件。
- **未来演进路径**：后续规划引入真实多智能体并发竞价机制，并支持接入真实市场数据集对底层物理模拟器进行校准，进一步拓展具身经济决策的评估真实度。

## 相关工作与启发
- **vs Vending-Bench (Backlund et al., 2025)**: Vending-Bench 首次提出了自动售货机长期经营评测，但核心测试管线闭源且局限于单一场景；EcoGym 实现了其完整开源复现，并拓展为涵盖众包劳务与内容平台的三维全景经济体系。
- **vs GDPval / Remote Labor Index (OpenAI & Scale AI, 2025)**: GDPval 等工作侧重于评估大模型在专家级经济劳动任务上的静态单次输出价值；EcoGym 强调长达 365 个循环的动态交互、资源调配与破产风控，侧重于连贯规划与长程自适应执行。
- **vs Generative Agents (Park et al., 2023)**: Generative Agents 聚焦于小镇社交仿真与叙事行为拟合；EcoGym 转向严格的硬约束商业结果导向，以真实资产清算、代谢崩溃与平台流失构建可量化的高惩罚决策场。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 突破性地将长程智能体评估从短程交互跃升至 365 天无限步长商业仿真，提出了统一的 POMDP 经济测试基准。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 9 大旗舰模型，横跨 3 大场景，配套 8 项针对记忆、窗口、推理模式及人类基准的深度消融与轨迹诊断。
- 写作质量: ⭐⭐⭐⭐⭐ 框架严整，数学动力学公式与动作定义完备透明，兼具行为学观察与严谨实证。
- 价值: ⭐⭐⭐⭐⭐ 完全开源且可拓展的经济智能体基准，为大模型从玩具级规划走向高价值商业闭环提供了严苛的标尺。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] CubeBench: Diagnosing Interactive, Long-Horizon Spatial Reasoning under Partial Observations](../../ICLR2026/llm_evaluation/cubebench_diagnosing_interactive_long-horizon_physical_intelligence_under_partia.md)
- [\[NeurIPS 2026\] Toward Skill-Native LLMs: Skill Entropy for Benchmarking and Training Long-Horizon Reasoning](https://papernotes.org/NeurIPS2026/llm_evaluation/toward_skill-native_llms_skill_entropy_for_benchmarking_and_training_long-horizo/)
- [\[NeurIPS 2026\] Towards Real-world Human Behavior Simulation: Benchmarking Large Language Models on Long-horizon, Cross-scenario, Heterogeneous Behavior Traces](towards_real-world_human_behavior_simulation_benchmarking_large_language_models_.md)
- [\[NeurIPS 2026\] APM: Evaluating Style Personalization in LLMs with Arbitrary Preference Mappings](https://papernotes.org/NeurIPS2026/llm_evaluation/apm_evaluating_style_personalization_in_llms_with_arbitrary_preference_mappings/)
- [\[NeurIPS 2026\] CAREBench: Evaluating LLMs' Emotion Understanding by Assessing Cognitive Appraisal Reasoning](carebench_evaluating_llms_emotion_understanding_by_assessing_cognitive_appraisal.md)

</div>

<!-- RELATED:END -->
