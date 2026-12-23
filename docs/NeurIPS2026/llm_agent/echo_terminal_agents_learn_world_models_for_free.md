---
title: >-
  [论文解读] ECHO: Terminal Agents Learn World Models for Free
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][LLM Agent][终端智能体] ECHO 在 GRPO 中复用已有轨迹和前向传播，以终端输出作为辅助预测目标；两个 Qwen3 基础模型的 TerminalBench-2.0 pass@1 约翻倍，8B 模型弥合约一半的专家 SFT 初始化收益。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "终端智能体"
  - "强化学习"
  - "世界模型"
  - "辅助预测目标"
  - "GRPO"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/echo_terminal_agents_learn_world_models_for_free/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/echo_terminal_agents_learn_world_models_for_free/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# ECHO: Terminal Agents Learn World Models for Free

**会议**: NeurIPS 2026  
**arXiv**: [2605.24517](https://arxiv.org/abs/2605.24517)  
**OpenReview**: [https://openreview.net/forum?id=9rkAbf5ICO](https://openreview.net/forum?id=9rkAbf5ICO)  
**领域**: LLM Agent  
**关键词**: 终端智能体, 强化学习, 世界模型, 辅助预测目标, GRPO  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/echo_terminal_agents_learn_world_models_for_free/](https://papernotes.org/NeurIPS2026/llm_agent/echo_terminal_agents_learn_world_models_for_free/)  

## 一句话总结
ECHO 在 GRPO 的动作损失之外，直接预测已有轨迹中的终端输出，无需额外采样或第二次策略前向传播；与匹配的 GRPO 相比，两个 Qwen3 基础模型的 TerminalBench-2.0 pass@1 约翻倍。

## 研究背景与动机
终端智能体可以看到一次测试为何失败，但强化学习的验证器通常只告诉它整个任务是否通过。在论文的 Qwen3-8B 设置中，通过验证的在策略轨迹经常不到 15%。同一任务的采样组如果全部失败，组归一化优势就没有奖励对比；如果有成有败，同组的失败轨迹也只得到同样的轨迹级负优势，无法区分其中哪些中间动作带来了有用反馈。

但终端反馈并没有从模型输入里消失：测试日志等文本仍是后续动作的上下文。GRPO 不直接将这些文本当作预测目标。**核心 idea：让同一个策略同时学习哪些动作更可能完成任务，以及给定此前交互、终端接下来会返回什么。** 后一个问题在失败轨迹上也有可观测的答案。

## 方法详解

### 整体框架
ECHO（Environment Cross-entropy Hybrid Objective）接收由任务提示、助手动作和真实环境观测组成的在策略轨迹。训练时，同一次策略前向传播的输出经过**双掩码监督**分成动作和观测两路；观测路做**观测目标筛选**，仅对实际终端输出计算预测损失，再通过**固定权重联合更新**两路损失。推理仍由策略根据真实观测选择动作，不额外用模型模拟终端或做搜索。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["在策略轨迹<br/>提示、动作、观测"] --> B["单次策略前向传播"]
    B --> C["双掩码监督"]
    C -->|动作| D["GRPO 动作损失"]
    C -->|观测| E["观测目标筛选"]
    E --> G["终端输出预测损失"]
    D --> F["固定权重联合更新"]
    G --> F
```

### 关键设计

**1. 双掩码监督：任务成败和终端响应各自提供不同信号**

动作位置 $\mathcal{A}$ 仍由裁剪后的 GRPO 目标训练，组归一化优势来自任务级奖励。终端输出位置 $\mathcal{O}'$ 则用其真实 token 作标签，条件是该 token 之前的真实交互记录（包括对应动作及已出现的观测前缀）。两路用的是同一策略的参数和 logits。比如，一条最终没通过的测试任务轨迹仍有可预测的测试反馈，不需要验证器给这些 token 逐个打分。随着策略改变探索行为，它遇到的观测也会变；预测样本不是固定的离线数据。

**2. 观测目标筛选：不把容易背下来的框架警告当作主要监督**

候选观测 $\mathcal{O}$ 含规则生成的警告和实际终端输出，目标集合 $\mathcal{O}'$ 只保留后者。附录 A 的逐 token 交叉熵曲线显示，警告在约 60 步降至 0.05 nats 以下，而实际输出在所示训练中维持在 0.05–0.10 nats。这是观测到的平台，不是输出真实熵或梯度大小的证明。排除警告是取消其预测标签，而非将它们从输入上下文删除。

**3. 固定权重联合更新：预测反馈不能替代完成任务**

$$
\mathcal{L}_{\mathrm{ECHO}}=\mathcal{L}_{\mathrm{GRPO}}(\theta;\mathcal{A})+\lambda\mathcal{L}_{\mathrm{Env}}(\theta;\mathcal{O}'),\qquad
\mathcal{L}_{\mathrm{Env}}=-\frac{1}{|\mathcal{O}|}\sum_{t\in\mathcal{O}'}\log p_\theta(x_t\mid x_{<t}).
$$

分母用全部观测长度而非选中 token 数，便于按同一观测基准比较不同掩码。§3.3 的权重扫描报告有效区间为 $0.01$–$0.05$；$0.1$ 时策略表现停滞或下降，$0.2$ 时部分运行退化为容易预测却不能推进任务的交互。作者把固定权重下观测损失随学习下降称作「自退火」：这是经验描述，不是显式调度，也不保证梯度范数单调下降。整个工作并未证明能从部分可观测文本恢复完整状态，或证明预测变准必然让策略变好。

### 损失函数 / 训练策略
§4 的主实验在 8,770 个训练任务上进行，另留 100 个作同分布验证。每个任务提示采样 16 条轨迹，批大小为 16，学习率为 $10^{-6}$，训练采样温度为 0.8，最终测试通过与否提供二值奖励。正文说主实验在 8 张 B200 上训练 500 步并使用固定 $\lambda=0.05$；附录 B 则列出 500–1000 步、A100/B200 混用以及 $\lambda\in\{0.02,0.05\}$（区分 SFT 与基础模型）。原文未交代这两套描述如何对应，不将附录配置强行映射到主表各行。

## 实验关键数据

### 主实验
val100（同分布，100 题）、ITD（分布外，71 题）和 TBLite（校准给小模型的分布外基准，100 题）用论文的轻量交互框架，每题 8 次采样，报告 pass@1。TerminalBench-2.0（TB2，89 题）用 Terminus 2，每题 5 次采样、32k 上下文，报告 pass@$k$（$k$ 次尝试中至少一次成功的概率）。两套协议的采样温度均为 0.6。表中数值来自表 1；附录 C 表 4 给出对应三个 8B 配置的更高精度，供差距分析使用。

| 模型与配置 | val100 pass@1 | ITD pass@1 | TBLite pass@1 | TB2 pass@1 | TB2 pass@3 | TB2 pass@5 |
|---|---|---|---|---|---|---|
| Qwen3-8B Base | 34.2% | 7.0% | 4.9% | 1.57% | 3.71% | 4.49% |
| Qwen3-8B + GRPO | 54.9% | 16.2% | 9.5% | 2.70% | 6.74% | 8.99% |
| Qwen3-8B + ECHO | 63.7% | 18.9% | 11.4% | 5.17% | 10.45% | 13.48% |
| OT-SFT（专家 SFT 初始化） | 38.5% | 10.7% | 6.0% | 5.62% | 10.45% | 12.36% |
| OT-SFT + GRPO | 63.5% | 18.8% | 11.6% | 7.64% | 14.38% | 17.98% |
| OT-SFT + ECHO | 73.1% | 22.7% | 12.9% | 7.87% | 13.82% | 17.98% |
| Qwen3-14B Base | 35.3% | 12.1% | 5.7% | 4.27% | 8.99% | 12.36% |
| Qwen3-14B + GRPO | 60.3% | 17.9% | 9.8% | 5.17% | 10.67% | 13.48% |
| Qwen3-14B + ECHO | 65.0% | 19.8% | 15.1% | 10.79% | 16.52% | 19.10% |

### 消融与分析实验

**1. 弥合专家 SFT 初始化差距（§5.3、附录 C 表 4）**

两列提升都以 Qwen3-8B + GRPO 为基准：SFT 差距来自 OT-SFT + GRPO，ECHO 提升来自 Qwen3-8B + ECHO。两项差值单位都是百分点（pp），弥合比例是后者除以前者。OT-SFT 使用约 1.5 万条 GLM-4.6 专家演示；未使用演示的是基础模型的 ECHO 路线，而非所有 ECHO 配置。

| 评估基准 | SFT 差距（pp） | ECHO 提升（pp） | 弥合比例（原文报告） |
|---|---|---|---|
| val100 | 8.58 | 8.72 | 101.6% |
| ITD | 2.57 | 2.67 | 103.9% |
| TBLite | 2.16 | 1.92 | 88.9% |
| TB2 pass@1 | 4.94 | 2.47 | 50.0% |
| TB2 pass@3 | 7.64 | 3.71 | 48.6% |
| TB2 pass@5 | 8.99 | 4.49 | 50.0% |

**2. TB2 单次试验的推理开销（§5.4 表 3）**

箭头左侧为 GRPO，右侧为相同初始化下的 ECHO。超时率以 1,200 秒任务时限计，轮次和生成 token 数是按试验平均而非只统计成功试验。

| 初始化 | 超时率 | 平均轮次 | 平均生成 token 数 |
|---|---|---|---|
| Qwen3-8B | 19.8% → 9.0% | 24.3 → 19.8 | 43.2k → 30.3k |
| OT-SFT | 45.2% → 24.7% | 66.3 → 37.7 | 35.4k → 34.8k |
| Qwen3-14B | 40.7% → 43.1% | 22.0 → 23.5 | 49.8k → 43.1k |

### 关键发现
- **相对翻倍不等于大幅增加绝对成功率**：两个基础模型的 TB2 pass@1 分别增加 2.47 和 5.62 pp（约 1.9 和 2.1 倍）。OT-SFT 初始化仅增加 0.23 pp，pass@3 反而下降，pass@5 持平。附录 B 报告 TB2 pass@1 的标准误约 1.5 pp；不能将小差值当作稳健提升。
- **离策略预测提供机制证据，不是因果证明**：§5.2 在 Qwen3-32B 生成的 2,168 条保留轨迹上衡量真实终端输出的逐 token 交叉熵（越低越好）。GRPO 较初始化变化很小；Qwen3-14B 的 ECHO 结果在 val100、ITD、TBLite 上分别从 0.24 降至 0.07、从 0.39 降至 0.31、从 0.30 降至 0.23。这支持对其他策略轨迹的预测迁移，不等于能完整模拟隐状态，也没有隔离预测改善对任务成功的因果贡献。
- **免验证器结果依赖起点和任务**：§5.5 从已完成 500 步训练的最强 8B ECHO 检查点出发，继续最多 100 步，仅用观测损失，不使用验证器奖励或动作损失。图 5 报告各目标分布的最佳后续结果：无过滤 val100 在第 70 步增 3.8 pp；筛选有效工具调用的 OOD 轨迹后，第 100 步 PyTerm 增 10.0 pp、ITD 增 5.2 pp、TBLite 降 3.9 pp。PyTerm 的 928 题分为 828 题适应和 100 题评估；不能据此推断从头训练也不需要验证器。

## 亮点与洞察
- **复用昂贵的部分，而非零成本**：不新增 rollout、教师、独立世界模型或策略前向传播，但仍需收集选中位置的对数概率并计算辅助损失。
- **专家数据可能提供两种先验**：作者用终端交互熟悉度和高层任务策略解释为什么内部评估几乎弥合差距、TB2 却只弥合约一半；实验没有单独估计两种先验的贡献。

## 局限与展望
- **观测不等于状态**：终端文本只暴露部分文件、进程和任务状态。即使预测准确，策略也可能偏向容易预测的反馈，未必更会完成任务。
- **成本与表现并非同向**：14B 的 TB2 生成 token 更少，但超时和轮次上升。§5.4 表 2 的表注称比较各自峰值步，正文却称比较首次超过 GRPO 峰值；两种口径不等价，不把表中步数比解释成达到同一分数的确定加速。
- **免验证器适应不能代替普遍的奖励监督**：TBLite 的负结果说明筛选有效交互也不充分；作者将差异归因于动作与反馈的关联强弱，这仍是解释而非验证结论。

## 相关工作与启发
- **vs CWM (FAIR CodeGen team et al., 2025)**: CWM 采用离线大规模代码/容器交互轨迹预训练单独的“代码世界模型”；而 ECHO 是在策略多轮 RL 期间在线自适应塑造策略本身，无需专门构建离线世界模型预训练集。
- **vs RLTF / OpenClaw-RL (Song et al., 2026; Wang et al., 2026)**: 两者用裁判生成反馈；ECHO 直接以终端输出 token 为监督信号。
- **vs SkyRL / SimpleTIR / DAPO**: 这些工作聚焦于优化 policy gradient 本身的稳定性；ECHO 增加的是另一条观测预测监督信号。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 颠覆了 Agent RL 仅优化动作空间的传统思维，将丢弃的终端观测转化为在策略世界模型监督。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 8B/14B、Base/SFT、多基准评测、异配世界模型预测熵测试及免验证器自适应，数据详实。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰尖锐，数学表述精炼，叙事层层递进，极具说服力。
- 价值: ⭐⭐⭐⭐⭐ 兼具优雅的理论直觉与极低的工程落地成本，是终端智能体强化学习的里程碑工作。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] SETA: Scaling Environments for Terminal Agents](seta_scaling_environments_for_terminal_agents.md)
- [\[NeurIPS 2026\] Reinforcement World Model Learning for LLM-based Agents](reinforcement_world_model_learning_for_llm-based_agents.md)
- [\[NeurIPS 2026\] MIRAGE: Mobile Agents with Implicit Reasoning and Generative World Models](https://papernotes.org/NeurIPS2026/llm_agent/mirage_mobile_agents_with_implicit_reasoning_and_generative_world_models/)
- [\[NeurIPS 2026\] No More, No Less: Task Alignment in Terminal Agents](https://papernotes.org/NeurIPS2026/llm_agent/no_more_no_less_task_alignment_in_terminal_agents/)
- [\[NeurIPS 2026\] TerminalWorld: Benchmarking Agents on Real-World Terminal Tasks](terminalworld_benchmarking_agents_on_real-world_terminal_tasks.md)

</div>

<!-- RELATED:END -->
