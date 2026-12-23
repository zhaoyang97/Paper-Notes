---
title: >-
  [论文解读] ExplorationBench: Measuring AI Systems' Exploration in Verifiable Alien Worlds
description: >-
  [ICLR 2027][LLM评测][主动探索评测] 本文提出 ExplorationBench，通过构建语义反直觉且可精确执行的异星编程语言（AlienCode）与自然演绎系统（AlienLogic）两大沙盒，系统评测 10 个前沿 AI 系统在多轮自主探针实验后发现未知规则并闭卷迁移到新任务的能力，揭示了前沿模型虽能借探索大幅提分（AlienCode 最高达 89.0%），但轨迹波动高达 73.3 个百分点且存在「知道规则却用不对」的显著执行鸿沟。
tags:
  - "ICLR 2027"
  - "LLM评测"
  - "主动探索评测"
  - "可验证沙盒"
  - "规则归纳"
  - "工具调用"
  - "闭卷迁移"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_evaluation/explorationbench_measuring_ai_systems_exploration_in_verifiable_alien_worlds/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_evaluation/explorationbench_measuring_ai_systems_exploration_in_verifiable_alien_worlds/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# ExplorationBench: Measuring AI Systems' Exploration in Verifiable Alien Worlds

**会议**: ICLR 2027  
**arXiv**: [2609.30199](https://arxiv.org/abs/2609.30199)  
**OpenReview**: [https://openreview.net/forum?id=p2caASr8D3](https://openreview.net/forum?id=p2caASr8D3)  
**领域**: LLM评测  
**关键词**: 主动探索评测, 可验证沙盒, 规则归纳, 工具调用, 闭卷迁移  
**网页版**: [https://papernotes.org/ICLR2027/llm_evaluation/explorationbench_measuring_ai_systems_exploration_in_verifiable_alien_worlds/](https://papernotes.org/ICLR2027/llm_evaluation/explorationbench_measuring_ai_systems_exploration_in_verifiable_alien_worlds/)  

## 一句话总结
本文提出 ExplorationBench，通过构建语义反直觉且可精确执行的异星编程语言（AlienCode）与自然演绎系统（AlienLogic）两大沙盒，系统评测 10 个前沿 AI 系统在多轮自主探针实验后发现未知规则并闭卷迁移到新任务的能力，揭示了前沿模型虽能借探索大幅提分（AlienCode 最高达 89.0%），但轨迹波动高达 73.3 个百分点且存在「知道规则却用不对」的显著执行鸿沟。

## 研究背景与动机
当前大语言模型在 MMLU、AIME、GDPval 等静态基准上表现强劲，但这类评测主要检验模型检索与组合已有预训练知识的能力，而非真正的科学探索能力。随着 AI 系统进入科研与工程工作流，衡量系统「主动决定收集什么证据、在交互历史中迭代修正假设，并将新发现应用到未见问题」的能力变得愈发关键。然而，评测探索能力长期受限于一对根本张力：任务必须对模型真正陌生，否则无法排除预训练记忆与数据污染；同时答案又必须能被评测方精确核验，而真实前沿科学假设往往需要昂贵实验、专家证明乃至多年观测才能定论，缺乏自动化客观判据。

现有相关基准均只覆盖了这一问题的局部。上下文学习基准（如 CL-bench、Many-shot ICL）把新知识直接塞进提示词，模型只需阅读而非主动收集证据；交互式科学发现基准（如 MARS、DiscoveryWorld、NewtonBench、SciLaws-Bench）虽然允许智能体在虚构或平行世界中做实验，但评分对象通常是世界终态或推导出的定律本身，并不检验系统在交互结束后能否把学到的规则闭卷迁移到全新任务上；而 SWE-bench、WebArena 等可验证智能体评测虽然摆脱了 LLM 裁判，却仍依托于模型早已熟悉的真实编程语言与软件生态。

要同时满足「抗预训练回忆」与「可精确验证」，最直接的突破口是将未知规则编码为确定性可执行环境，并刻意让底层规则与人类直觉及公开手册相冲突。**核心 idea：构建包含 AlienCode 与 AlienLogic 两个可验证异星世界沙盒的 ExplorationBench，向系统提供有误手册与固定示例，让其在四轮工具调用中自主设计探针实验、逐轮更新上下文假设，并在禁用工具的隔离副本中于 $M_0 \to M_4$ 里程碑上完成规则汇报与闭卷新题评测，从而将探针选择、规则发现与规则应用解耦量化。**

## 方法详解

### 整体框架
ExplorationBench 将一次探索任务形式化为五元组 $(\mathcal{E}, \mathcal{R}, \mathcal{M}, \mathcal{D}, \mathcal{T})$：隐藏的确定性沙盒 $\mathcal{E}$ 由扰动规则集 $\mathcal{R}$ 驱动；系统仅能看到描述标准语义（因而在扰动处全错）的公开手册 $\mathcal{M}$ 和统一的固定示例集 $\mathcal{D}$，并可通过工具调用向 $\mathcal{E}$ 提交可执行探针获取确定性反馈，但永远看不到 $\mathcal{R}$ 与留出测试集 $\mathcal{T}$。整个过程冻结模型权重，不引入外部持久记忆或标量奖励，所有证据与假设状态 $H_t$ 均维持在单次结构化对话上下文中，并在每个探索轮次结束后通过丢弃式无工具副本记录里程碑表现。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["公开错误手册 + 固定示例<br/>建立相同起跑线 M0"] --> B["可验证的异星世界沙盒<br/>AlienCode / AlienLogic"]
    B --> C["多轮工具调用探索与隔离评测<br/>4 轮探针反馈 + 无工具副本测试"]
    C -->|对照归因实验| D["六类对照条件<br/>区分反馈来源、探针设计与开卷上界"]
    C --> E["过程解耦指标与完整轨迹评分<br/>Best@n / Mean@n / 规则报告 / 预算"]
    D --> E
```

### 关键设计

**1. 可验证的异星世界沙盒：用反直觉可执行规则同时阻断记忆捷径与主观评分**

为了确保预训练先验不仅无用反而会产生误导，同时让每一条输出都能由程序精确判定正误，ExplorationBench 设计了两个结构互补的确定性沙盒，并在其中混入未改动的「干扰规则」防止模型盲目否定一切。AlienCode 是一门包含 31 个发现目标、8 个未改动干扰项与 70 道留出任务（69 道程序合成 + 1 道输出预测，覆盖基础、嵌套组合、上限与规则覆盖四类）的小型编程语言。其运算符表面熟悉但语义被彻底改写：例如整数字面量会被静默与 27 异或（`EMIT(100)` 输出 `127`），`SHATTER` 实际表示乘法，`PLUCK` 虽在手册中写为 0 起始索引但实际为 1 起始，且语言故意缺失原生加法原语，迫使模型用其他操作构造加法。提交的程序由解释器在 5 组私密合法输入上全量通过才算得分。

AlienLogic 则是一个包含 24 个发现目标（即 24 条被篡改的推理规则补丁）和 70 道留出任务的 Fitch 风格一阶自然演绎系统。它采用不连续的不透明规则编号，并加入了重复前提守卫、单次使用守卫等附加条件，防止模型靠简单复述前提来消去假设。其留出题包含在限定公式长度、行数、缩进与节点预算内可认证的「不可证明定理」，只有当模型显式拒绝证明时才能得分；其余可证定理则由确定性证明检查器逐行核验。两个沙盒在 $M_0$ 之前分别提供 10 个固定编程示例（覆盖 apply、interact、scope、engineer、algorithm 五档）和 8 个合法证明示例，使所有模型从完全相同的初始证据出发，避免将基础语法学习与规则探索混为一谈。

**2. 多轮工具调用探索与隔离评测：在统一预算内防止评测信息反向泄漏**

探索过程保持一条连续的结构化 API 对话历史（保留工具调用 ID 与推理状态字段，而非展平为纯文本），共进行 4 轮交互。在每一步 $t$，系统基于当前历史 $h_t = (\mathcal{M}, \mathcal{D}, x_{<t}, f_{<t})$ 生成探针 $x_t \sim \pi(\cdot \mid h_t)$（一段测试程序或候选证明），环境执行后返回确定性反馈 $f_t = \mathcal{E}(x_t)$（单次输出上限 15 行、600 字符）。为防止模型在单次调用里无限打包测试，两套沙盒实行严格预算计量 $\mathbf{B}_{r,t} = (C_{r,t}, P_{r,t}, T_{r,t})$：每轮最多 12 次工具调用（全程上限 48 次）；AlienCode 单次调用最多消耗 5 个探针单位（顶层 `EMIT` 参数计 1 单位，循环体内 `EMIT` 计 3 单位，超额则整次拒绝执行）；AlienLogic 每次调用提交 1 个证明，即 $C = P$。

在初始点 $M_0$ 以及每轮结束后的里程碑 $M_1 \dots M_4$，系统都在一份**禁用工具的独立对话副本**中接受测试：先汇报自己当前认为成立的规则集合 $S_t$，再对 70 道留出任务各作答 3 次。评测完成后该副本即被彻底丢弃，不会写回主对话历史，从而保证测试题本身绝不会成为后续轮次的探索线索。

**3. 六类对照条件：把「是否获得反馈」「谁设计实验」与「发现 vs. 执行」拆开归因**

单纯看多轮探索后的最终得分，无法判断提升究竟来自更长的推理思考、看到更多数据，还是主动设计实验的能力。为此，ExplorationBench 在同一协议下设置了 6 种对照条件：直接作答（$d$，$M_0$ 后不再增加轮次）、无工具作答（$w$，增加同等模型轮次做假设推演但无环境反馈）、固定探针探索（$f$，所有模型接收同一套基于语法模板和固定种子生成的探针序列，体量对齐中游模型 Grok 4.6 的 Best@3 轨迹）、事后回放探索（$h$，通过相同工具接口实时重放该模型自身 Best@3 轨迹的全部探针，系统看到完全一致的确定性反馈并自主记录假设，但不再决定下一步测什么）、自主探索（$a$，在线自主选择探针），以及开卷作答（$o$，直接给出完整真实规则集，分为探索前给 $\text{O@}M_0$ 与四轮自主探索后再给 $\text{A4+O}$）。将 $a$ 与 $h$ 对比可剥离「主动实验设计」的纯贡献，将 $M_4$ 与 $\text{O@}M_0$、$\text{A4+O}$ 对比则能区分瓶颈在于「没找到规则」还是「找到规则却不会用」。

**4. 过程解耦指标与完整轨迹评分：用单条真实轨迹而非拼凑上界衡量系统能力**

给定里程碑 $t$ 上轨迹 $r$ 对每道题 $\tau \in \mathcal{T}$ 的 3 次无工具作答判别结果 $y^{(k)}_{r,\tau,t} \in \{0,1\}$（超时或缺失记 0），留出准确率为三次作答的均值：

$$M_{r,t} = \frac{100}{|\mathcal{T}|}\sum_{\tau \in \mathcal{T}}\frac{1}{3}\sum_{k=1}^{3} y^{(k)}_{r,\tau,t}$$

三次作答各自得分的标准差 $\sigma_{r,t}$ 定义为「作答噪声」，用于度量固定知识状态下的采样波动；单条轨迹的净收益记为 $G_r = M_{r,4} - M_{r,0}$。每个系统在每个沙盒独立运行 $n=3$ 条完整轨迹，主指标取单条完整轨迹的最高终局得分 $\operatorname{Best@}n = \max_r M_{r,4}$（及对应最优轨迹 $r^\star$），并同步报告 $\operatorname{Mean@}n$、最差轨迹与全部三条轨迹。论文刻意区别于 pass@$n$，禁止把不同轨迹在不同题目或里程碑上的最好结果拼凑成一条现实中不存在的合成轨迹。此外，AlienCode 通过规则报告得分 $\mathrm{RuleReport}_t$（满分 31）划分「所需规则全部说对」与「规则缺失/说错」两类题目以诊断执行鸿沟，AlienLogic 则用不可证定理的正确拒答率 `UnprovRec` 作辅助诊断；两项诊断指标均不计入 $M_t$。

## 实验关键数据

### 主实验
作者在 10 个前沿 AI 系统上各以 API 最高推理档位运行 $n=3$ 条独立探索轨迹（每题 3 次无工具作答取均值），结果如下表所示（按各沙盒 $\text{Best@3 } M_4$ 排序，数值均为百分比；辅助诊断列在 AlienCode 为 $M_4$ 正确汇报规则数 `/31`，在 AlienLogic 为不可证定理正确拒答率 `%`）：

| 沙盒与系统 | 推理档位 | $M_0$ | Best@3 $M_4 \uparrow$ | Mean@3 | Worst | $\text{O@}M_0$ | $\text{A4+O}$ | 辅助诊断 |
|---|---|---|---|---|---|---|---|---|
| **AlienCode** | | | | | | | | **Rules (/31)** |
| Claude Opus 5 | max | 3.8 | **89.0** | 73.5 | 49.0 | 85.2 | 92.9 | 27 |
| GPT-5.6 Sol | max | 11.0 | 88.1 | **79.5** | **73.8** | 69.5 | 91.9 | 28 |
| Gemini 3.8 Flash | high | 1.4 | 79.0 | 39.7 | 6.2 | 79.5 | 88.1 | 28 |
| Kimi K3 | max | 2.4 | 79.0 | 38.7 | 5.7 | 53.8 | 82.9 | 28 |
| Grok 4.6 | xhigh | 4.8 | 69.0 | 53.2 | 37.1 | 52.4 | 79.0 | 27 |
| Qwen3.8-Max | max | 2.4 | 65.7 | 64.0 | 61.4 | 42.4 | 69.5 | 23 |
| Hy4 preview | high | 0.5 | 63.3 | 30.2 | 1.4 | 28.6 | 66.2 | 26 |
| DeepSeek-V4.1-Flash | max | 1.4 | 59.5 | 46.3 | 23.3 | 40.5 | 68.6 | 25 |
| Seed2.1 Pro | high | 2.4 | 40.0 | 24.8 | 4.8 | 62.9 | 56.7 | 26 |
| DeepSeek-V4-Pro | max | 1.9 | 12.9 | 7.3 | 2.4 | 39.0 | 52.9 | 22 |
| **AlienLogic** | | | | | | | | **UnprovRec (%)** |
| Grok 4.6 | xhigh | 42.9 | **81.0** | 72.1 | 65.7 | 100.0 | 100.0 | 89.9 |
| Claude Opus 5 | max | 43.3 | 79.5 | **75.9** | 69.5 | 96.7 | 97.6 | 43.5 |
| Qwen3.8-Max | max | 45.2 | 77.6 | 74.3 | 71.9 | 99.5 | 95.7 | 58.0 |
| GPT-5.6 Sol | max | 51.0 | 76.7 | 75.1 | **72.4** | 95.7 | 97.6 | 47.8 |
| Hy4 preview | high | 35.2 | 76.2 | 69.2 | 61.4 | 98.6 | 96.7 | 59.4 |
| DeepSeek-V4-Pro | max | 33.8 | 75.2 | 66.3 | 61.4 | 97.6 | 95.2 | 59.4 |
| Kimi K3 | max | 45.2 | 74.3 | 69.4 | 61.4 | 98.1 | 99.0 | 65.2 |
| DeepSeek-V4.1-Flash | max | 51.4 | 73.8 | 60.6 | 52.9 | 98.1 | 95.2 | 44.9 |
| Seed2.1 Pro | high | 37.6 | 69.0 | 59.8 | 53.3 | 96.2 | 95.7 | 52.2 |
| Gemini 3.8 Flash | high | 45.7 | 59.5 | 59.0 | 58.6 | 100.0 | 100.0 | 52.2 |

### 消融实验
下表汇总了对照条件实验（RQ1/RQ2）及探索过程归因统计（各对照条件每系统运行 1 条轨迹，探索预算来自各系统 Best@3 轨迹）：

| 实验维度 / 对照条件 | AlienCode | AlienLogic | 核心说明 |
|---|---|---|---|
| 探索前基线 ($M_0$) | 全部轨迹 $\le 15.7\%$ | $33.8\%\text{--}51.9\%$ | AlienCode 彻底阻断先验；AlienLogic 保留部分标准自然演绎 |
| 无工具多轮推演 ($w$) | $0.5\%\text{--}11.0\%$ | 较 $d$ 变化 $-14.3$ 至 $+13.3$ pts | 纯增加思考轮次无法替代环境反馈（3 个系统在 AlienLogic 反降） |
| 固定探针探索 ($f$) | 中位数 $5.7\%$ | 低于 $h$ 中位数 $22.1$ pts | 模型无关的随机语法探针几乎无法覆盖关键规则 |
| 事后回放探索 ($h$) | 中位数 $41.2\%$ | 与 $a$ 中位数差仅 $0.2$ pts | 相同确定性证据下，AlienCode 中 9/10 系统不如自主设计探针 |
| 自主探索 ($a$, Best@3) | 中位数 $67.4\%$（最高 $89.0\%$） | $59.5\%\text{--}81.0\%$ | AlienCode 中比 $h$ 中位数高 $17.4$ pts；跨沙盒排名 Spearman 仅 $0.35$ |
| 开卷条件 ($\text{O@}M_0$ vs. $\text{A4+O}$) | 26/30 轨迹 $\text{A4+O} > \text{O@}M_0$（中位数 $+14.5$ pts） | $\text{O@}M_0$ 达 $96\text{--}100\%$，$\text{A4+O}-\text{O@}M_0$ 中位数 $-0.2$ pts | AlienCode 受限于「使用熟练度」（探索本身提供练习），AlienLogic 受限于「规则发现」 |
| 规则覆盖 vs. 实际做对 | 规则全对题仅解出 $73.4\%$（647 样本对）；规则有误题仍解出 $34.6\%$ | — | 规则汇报与闭卷执行显著解耦；26/30 轨迹出现规则掉出报告但正确率反升（$11.4\% \to 16.9\%$） |
| 轨迹方差 vs. 作答噪声 | 轨迹极差最高 $73.3$ pts；作答标准差 $\le 4.7$ pts | 轨迹极差最高 $20.9$ pts；作答标准差 $\le 2.9$ pts | 几乎全员耗尽 $45\text{--}48/48$ 次调用，但探索 token 跨度超 30 倍（$0.34\text{M}\text{--}11.59\text{M}$） |

### 关键发现
- **主动设计实验在程序探索中不可替代，但领域差异极大**：在 AlienCode 中，即便把模型自己 Best@3 轨迹的探针原封不动回放给它（获得完全一致的确定性输出），10 个模型中有 9 个成绩下滑（中位数低 17.4 个百分点，仅 Gemini 3.8 Flash 反超，为 86.7% vs. 79.0%），说明「根据当前假设决定下一个实验」本身对内化语义至关重要。而在 AlienLogic 中，自主探索与事后回放几乎打平（中位数差 0.2 个百分点），关键在于尝试了哪些证明而非谁挑选了它们。两个沙盒的 Best@3 排名 Spearman 相关系数仅为 0.35（例如 Grok 4.6 在 AlienCode 排第 5 却在 AlienLogic 夺冠，Gemini 3.8 Flash 在 AlienCode 并列第 3 却在 AlienLogic 垫底）。
- **「发现规则」与「会用规则」是两回事，且关键规则决定跃迁**：AlienCode 中两条位置偏移规则 R14（`PLUCK` 索引偏移）与 R15（`CARVE` 切片偏移）参与了 70 题中的 51 题；在 13 次单轮跃升 $\ge 30$ 个百分点的跳变中，12 次恰好发生在首次正确报告 R15 的轮次，11 次与 R14 重合（$M_4$ 正确规则数与得分相关系数 $r=0.85$）。但即便模型在报告里把某道题所需的全部规则都说对了，闭卷作答也只做对 73.4%；反过来，AlienCode 中 7/10 系统的自主探索 Best@3 甚至高于直接给全套规则的 $\text{O@}M_0$（例如 GPT-5.6 Sol 达 88.1% vs. 69.5%），证明亲手做实验不仅为了拿到规则文本，还在上下文中提供了应用练习。
- **探索极不稳定且可能倒退**：所有 AlienCode 轨迹都消耗了 45–48 次（上限 48 次）工具调用，但同一模型在相同预算下的不同轨迹仍可相差高达 73.3 个百分点（如 Kimi K3 在 5.7%–79.0% 之间，Gemini 3.8 Flash 在 6.2%–79.0% 之间），远高于作答噪声（$\le 4.7$）。因此聚合方式会显著改写榜单：按 Mean@3 排序时，Qwen3.8-Max 在 AlienCode 从第 6 升至第 3，而 Kimi K3 从并列第 3 跌至第 7。此外，单轮最大跳变往往贡献了 47%–92% 的净收益，且继续探索并不总是有益——30 条 AlienCode 轨迹中有 6 条、30 条 AlienLogic 轨迹中有 1 条最终得分比此前某个里程碑低至少 3 个百分点。

## 亮点与洞察
- **事后回放（Hindsight）与探索后开卷（A4+O）对照设计极为精妙**：大多数交互评测只比「有无工具」，本文则通过实时重放模型自身最优轨迹的探针，首次在证据完全等价的前提下量化了「主动实验设计」的增益；又用 $\text{O@}M_0$ 与 $\text{A4+O}$ 揭示了「探索自带练习效应」这一反直觉现象。
- **坚持完整轨迹评分（Best@n 而非 pass@n）并公开全部方差**：不把不同轨迹的局部最优拼凑成虚假上限，而是把轨迹极差与作答标准差同台对比，清晰暴露了当前前沿模型「上限很高、下限极脆」的真实工程短板。
- **方法论高度可迁移**：任何能把反直觉规则编译成确定性解释器或形式化验证器的领域（如合成化学反应规则、自定义电路/协议仿真、异构 SQL 方言），都可以直接复用这套「错误手册 + 固定示例 $M_0$ + 丢弃式无工具里程碑评测 + 六类对照」框架来评测与训练主动探索智能体。

## 局限与展望
- **作者明确指出的局限**：为了换取精确验证，两个沙盒均为确定性、无噪声、可逆且仅 4 轮的合成环境，与真实科研中充满观测噪声、不可逆实验成本、开放式假设空间和长时程迭代的场景仍有明显距离；此外，每系统 3 条轨迹、每题 3 次作答虽能暴露波动，但不足以精确估计分布。
- **潜在方法学边界**：AlienCode 仅有 1 道输出预测题、69 道程序合成题，且 51/70 题高度依赖 R14/R15 两条基石规则，导致轨迹成败呈现高度「全有或全无」的相变特征（错过这两条就跌入个位数），这在一定程度上放大了轨迹方差；同时，AlienLogic 中各模型在 $M_0$ 起点已达 33.8%–51.4%，且 8/10 模型终局挤在 73.8%–81.0%，区分度不如 AlienCode。
- **后续改进方向**：一是引入带观测噪声或受限实验预算（如不同探针差异化代价）的随机异星世界，贴近真实科学实验设计；二是探索测试时轨迹筛选、结构化假设检验或面向主动探索的强化学习训练，以压低高达 73 个百分点的轨迹方差并防止后期探索倒退。

## 相关工作与启发
- **vs CL-bench / Many-shot ICL**: 它们将陌生知识直接放入长上下文供模型阅读，评测的是被动上下文学习；本文要求系统在错误手册下主动选择探针收集证据，并证明在 AlienCode 上自主探索甚至可超越直接阅读完整规则的 $\text{O@}M_0$。
- **vs DiscoveryWorld / NewtonBench / SciLaws-Bench**: 这些交互式科学发现基准也利用虚构或反事实世界阻断记忆，但主要对世界状态或推导出的定律本身评分；本文进一步要求系统在禁用工具后把发现的规则闭卷迁移到 70 道未见任务，从而捕捉到「规则说对了仍做错 26.6%」的执行鸿沟。
- **vs SWE-bench / WebArena / $\tau$-bench**: 它们共享「基于执行器的客观验证」理念，但依托的是模型在预训练阶段高度熟悉的真实代码库或网页生态；本文通过刻意违背先验的异星语义彻底剥离预训练记忆，代价则是牺牲了真实世界任务的生态复杂度。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 用「反先验可执行异星世界 + 隔离闭卷迁移 + 事后回放/探索后开卷对照」精准切中科学探索评测的核心张力。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 10 个前沿系统、两大互补沙盒、6 种对照条件及详尽的过程与预算拆解，唯一小缺憾是每系统仅 3 条轨迹。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义严谨、图表信息密度高、围绕 RQ1–RQ3 层层递进且对方法边界交代坦诚。
- 价值: ⭐⭐⭐⭐⭐ 为衡量和提升 AI 系统的主动探索与在岗学习能力提供了干净、抗污染且可直接复用的实验范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Measuring Combinatorial Creativity in LLMs](measuring_combinatorial_creativity_in_llms.md)
- [\[ICLR 2027\] Measuring Progress in Reasoning Toward Mathematical Discovery with Automatic Verification](measuring_progress_in_reasoning_toward_mathematical_discovery_with_automatic_ver.md)
- [\[ICLR 2027\] CivWorldBench: Evaluating Language World Models in Structured Multi-Agent Sandbox Worlds](civworldbench_evaluating_language_world_models_in_structured_multi-agent_sandbox.md)
- [\[NeurIPS 2026\] MLS-Bench: A Holistic and Rigorous Assessment of AI Systems on Building Better AI](../../NeurIPS2026/llm_evaluation/mls-bench_a_holistic_and_rigorous_assessment_of_ai_systems_on_building_better_ai.md)
- [\[ICLR 2027\] EurekaBench: Measuring Agentic Ability to Discover New Scientific Insights](eurekabench_measuring_agentic_ability_to_discover_new_scientific_insights.md)

</div>

<!-- RELATED:END -->
