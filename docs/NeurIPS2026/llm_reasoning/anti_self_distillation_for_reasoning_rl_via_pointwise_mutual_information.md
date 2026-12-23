---
title: >-
  [论文解读] Anti-Self-Distillation for Reasoning RL via Pointwise Mutual Information
description: >-
  [NeurIPS 2026][Reasoning][强化学习] 本文揭示了带有特权上下文的在线自蒸馏本质上是条件点互信息（PMI），由于其会不合理奖励捷径词并惩罚探索性思考词，作者提出了逆转梯度方向的反向自蒸馏（AntiSD），借助有界 JS 散度梯度上升和熵触发门控，在无需额外模型的前提下实现 2-10 倍训练加速并显著提升复杂推理性能。
tags:
  - "NeurIPS 2026"
  - "Reasoning"
  - "强化学习"
  - "自蒸馏"
  - "点互信息"
  - "推理模型"
  - "过程奖励"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_reasoning/anti_self_distillation_for_reasoning_rl_via_pointwise_mutual_information/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_reasoning/anti_self_distillation_for_reasoning_rl_via_pointwise_mutual_information/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Anti-Self-Distillation for Reasoning RL via Pointwise Mutual Information

**会议**: NeurIPS 2026  
**arXiv**: [2605.11609](https://arxiv.org/abs/2605.11609)  
**OpenReview**: [https://openreview.net/forum?id=m54c3b8Evb](https://openreview.net/forum?id=m54c3b8Evb)  
**代码**: [https://github.com/FloyedShen/AntiSD](https://github.com/FloyedShen/AntiSD)  
**领域**: Reasoning  
**关键词**: 强化学习, 自蒸馏, 点互信息, 推理模型, 过程奖励  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_reasoning/anti_self_distillation_for_reasoning_rl_via_pointwise_mutual_information/](https://papernotes.org/NeurIPS2026/llm_reasoning/anti_self_distillation_for_reasoning_rl_via_pointwise_mutual_information/)  

## 一句话总结
本文揭示了带有特权上下文的在线自蒸馏本质上是条件点互信息（PMI），由于其会不合理奖励捷径词并惩罚探索性思考词，作者提出了逆转梯度方向的反向自蒸馏（AntiSD），借助有界 JS 散度梯度上升和熵触发门控，在无需额外模型的前提下实现 2-10 倍训练加速并显著提升复杂推理性能。

## 研究背景与动机
基于可验证奖励的强化学习（RLVR）已成为后训练阶段激发大语言模型复杂推理能力的核心范式。然而，RLVR 的常规奖励信号是稀疏且轨迹级的标量：每个生成轨迹仅获得一个 0/1 的二值结果，无法为多步推理中的中间推导提供精准的信用分配（credit assignment）。为了缓解稀疏信用分配问题，学术界主要依赖训练独立的过程奖励模型（PRM）或借助更强教师模型进行在线策略蒸馏（OPD），但两者均高度依赖外部模型或昂贵的中间标注。在这一背景下，在线自蒸馏（On-Policy Self-Distillation）应运而生——让学生模型自身在拼接特权上下文（如标准解答与环境反馈）的条件下充当自教师，从而仅凭前向推理提供 token 级的内在模仿信号。

然而，在线自蒸馏在数学等高难度推理任务中的表现却极其矛盾。尽管它在指令遵循和工具调用等场景效果显著，但在 AIME 和 HMMT 等数学基准上，默认自蒸馏经常大幅跑输纯轨迹级的 GRPO 基线，甚至导致模型回答变短、推理探索能力退化。以往研究往往将回复变短归因于无害的“推理压缩”，但真正造成推理退化的机制一直未被探明。

本文通过严格的数学推导与实证分析发现：在自蒸馏架构下，自教师赋予每个 token 的对数概率差，数学上严格等价于该 token 与特权上下文之间的条件点互信息（Pointwise Mutual Information, PMI）。这种特权条件把教师塑造成了“事后诸葛亮”般的预言机（Oracle），导致其过度膨胀了已知解答下必然出现的“捷径词”（如结构连接词、确定性断言）的置信度，反而严重打压了驱动多步搜索与反思的“深思词”（如 Wait、Let、Maybe 等）。传统的自蒸馏最小化反向 KL 散度，恰恰是在顺着这种错误的极性强化捷径、抹杀探索。本文的切入角度是：既然传统自蒸馏的信号极性与推理探索的需求完全相反，何不直接逆转梯度方向？**核心 idea：将传统自蒸馏的 KL 散度最小化逆转为 Jensen-Shannon 散度的梯度上升（AntiSD），利用有界的 JSD 单步优势自然压制捷径词并奖赏深思词，并结合自校准的熵触发门控防止发散，实现轻量高效的自我增益推理强化。**

## 方法详解

### 整体框架
AntiSD 是一种即插即用的在线强化学习算法，无需外部教师模型或独立的 PRM 评分头，通过复用同一策略模型 $\pi_\theta$ 的前向计算来提供密集的 token 级优势信号。输入为一个数学问题 $x$，策略模型作为学生 $\pi_S$ 自回归采样得到推理轨迹 $y = (y_1, \dots, y_T)$；随后，将问题 $x$ 与同批次中验证正确的解或真实答案拼接成特权上下文 $c$，由同一模型作为教师 $\pi_T$ 对学生轨迹重新评估，提取每步 token 的条件点互信息。AntiSD 并不逼近教师分布，而是对学生与教师间的 Jensen-Shannon 散度（JSD）进行梯度上升，同时利用教师熵构建的施密特触发器控制辅助奖励的激活，最终与轨迹级 GRPO 优势相加更新策略。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入问题 x"] --> B["学生策略采样<br/>生成轨迹 y"]
    B --> C["条件点互信息分解<br/>计算 token 级差值 u_t"]
    C --> D["JS 散度梯度上升<br/>单步优势 -phi(u_t)"]
    D --> E{"熵触发门控判断<br/>教师熵 H 监控"}
    E -->|H >= H_warm| F["激活反向自蒸馏优势<br/>叠加 GRPO 轨迹优势"]
    E -->|H < tau_down| G["关停反向自蒸馏<br/>回退纯 GRPO 模式"]
    F --> H["策略参数更新 theta"]
    G --> H
```

### 关键设计

**1. 条件点互信息分解：揭示默认自蒸馏的捷径偏差**
传统在线自蒸馏通过在损失中加入学生与特权教师之间的反向 KL 散度 $\mathcal{L}_{\mathrm{SD}} = \mathbb{E}[D_{\mathrm{KL}}(\pi_S \parallel \pi_T)]$ 来提供细粒度奖励。通过对策略梯度进行形式化推导，KL 散度关于策略参数 $\theta$ 的梯度可精确写为按分数函数加权的形式：
$$
\nabla_\theta D_{\mathrm{KL}}(\pi_S(\cdot \mid x, y_{<t}) \parallel \pi_T(\cdot \mid x, y_{<t})) = -\mathbb{E}_{v \sim \pi_S}[u_v \cdot \nabla_\theta \log \pi_S(v \mid x, y_{<t})]
$$
其中 $u_v = \log \pi_T(v \mid x, y_{<t}) - \log \pi_S(v \mid x, y_{<t})$。在参数共享的自蒸馏设定下，$\pi_T$ 即为增加了特权上下文 $c$ 的模型，根据贝叶斯法则，差值项在数学上恒等于条件点互信息：
$$
u_t = \log \frac{\pi_\theta(y_t \mid x, c, y_{<t})}{\pi_\theta(y_t \mid x, y_{<t})} = \mathrm{PMI}(y_t; c \mid x, y_{<t})
$$
这一分析揭示了默认自蒸馏崩溃的根源：默认策略梯度所采用的 token 优势为 $\delta_t = +u_t$，这代表“特权上下文 $c$ 越支持的 token，奖励越高”。当已知正确解答后，教师模型在“Given”、“Assign”以及确定性断言等捷径词上的置信度大幅增加（$u_t \gg 0$），而在学生探索、回溯所必需的深思词（如“Wait”、“Let”、“Maybe”、“Alternatively”）上的置信度急剧下降（$u_t \ll 0$）。因此，传统自蒸馏直接扼杀了模型的自主思考和探索能力。同时，累加的 $\sum_t u_t$ 恰好构成潜在函数（Potential Function）的时间差分增量，属于严格保持最优策略不变的势能奖励塑形（Potential-based Reward Shaping），但其梯度更新方向却完全背离了推理任务所需要的探索性。

**2. JS 散度梯度上升：构建有界非对称反向优势**
基于上述发现，AntiSD 直接逆转梯度符号，采用梯度“上升”而非“下降”。如果仅仅简单反转反向 KL 散度的符号（即 $\delta_t = -u_t$），训练会面临极其危险的发散：由于推理轨迹是从学生策略 $\pi_S$ 采样生成的，样本中天然包含大量未被教师支持的深思词（$\pi_S > \pi_T$），在实测分布中这些 token 的 $u_t$ 会形成极重的长尾（甚至出现 $u_t \le -20$ 的极端值）。若直接线性赋予 $-u_t$ 奖励，梯度的过度膨胀将摧毁策略更新的稳定性。

为了在逆转符号的同时解决非对称长尾采样问题，AntiSD 将目标泛化至 f-散度族，选择对对称的 Jensen-Shannon 散度（JSD）进行梯度上升。JSD 对应的生成函数为 $f(r) = \frac{1}{2} r \log \frac{2r}{1+r} + \frac{1}{2} \log \frac{2}{1+r}$，令比值 $r = \pi_S / \pi_T = e^{-u}$，推导出的单步优势函数形式具有优雅的有界闭式解：
$$
A_t^{\mathrm{AntiSD}} = -\varphi(u_t), \quad \text{其中} \quad \varphi(u) := \frac{1}{2}(\mathrm{softplus}(u) - \log 2)
$$
函数 $\varphi(u)$ 具备严格的单调增性与符号保持性。在 $|u|$ 较小的区域，$-\varphi(u) \approx -\frac{1}{4}u$，平滑复现了反转符号的线性调整；在深思词密集的极值区域（$u \to -\infty$），函数值自然饱和，全局下界使得正向优势被天然截断于：
$$
A_t^{\mathrm{AntiSD}} \le \frac{1}{2} \log 2 \approx 0.3466
$$
这一设计巧妙吸收了 $u_t \le -20$ 的梯度冲击，消除了对不稳定探索词的盲目过拟合；而在捷径词区域（$u \to +\infty$），$\varphi(u) \sim \frac{1}{2}u$，惩罚力度随捷径程度线性加深，精准按比例抑制了作弊式的捷径生成。

**3. 熵触发门控机制：自校准的自退化保护开关**
散度梯度上升不同于散度最小化，它在本质上是非自终止（non-self-terminating）的优化过程。当强化学习持续推进，特权教师模型可能会逐渐“吸收”答案模板，导致其输出概率分布过度集中乃至退化为近乎确定性的模式。此时，教师分布的条件熵大幅崩溃，词表中的大部分 token 都落入数值计算的地板截断（floor probability）区域，此时的比值 $u_t$ 不再携带真实的语义条件信息，而是被数值下溢噪声主导。

为解决这一问题，AntiSD 引入了基于教师条件熵中位数的施密特触发器门控（Schmitt Trigger Gate）。在训练前 $W=5$ 步的预热阶段（此时将混合系数置为 $\lambda=0$），算法记录教师 token 熵的中位数基线 $H_{\mathrm{warm}} = \mathrm{median}_{i,t} H[\pi_T(\cdot \mid x_i, y_{i,<t})]$，并自动校准下限阈值 $\tau_{\mathrm{down}} = 0.93 \cdot H_{\mathrm{warm}}$。在正式训练中，门控状态 $g \in \{0, 1\}$ 按带滞环的逻辑动态更新：
$$
g \leftarrow \begin{cases} 
1, & \text{若 } g = 0 \text{ 且 } H \ge H_{\mathrm{warm}} \\ 
0, & \text{若 } g = 1 \text{ 且 } H < \tau_{\mathrm{down}} \\ 
g, & \text{其他状态保持} 
\end{cases}, \qquad \lambda = g \cdot \lambda_{\max}
$$
当教师熵因过度自信跌破安全阈值时，门控立即关停 AntiSD 辅助信号（$\lambda=0$），使策略退回纯 GRPO 训练；只有当教师熵重新恢复至正常基准时才重新激活。该机制在跨模型家族迁移中仅使用统一的 0.93 乘数，为不同参数尺度的模型提供了通用的防崩溃保险。

### 损失函数 / 训练策略
AntiSD 的单步总优势 $A_{i,t}$ 采用加性复合形式，直接将轨迹级 GRPO 优势与 token 级 AntiSD 优势相融合：
$$
A_{i,t} = A_i^{\mathrm{seq}} - \lambda \cdot \mathrm{stopgrad}(\varphi(u_{i,t}))
$$
其中 $A_i^{\mathrm{seq}} = (R_i - \mu_R) / \sigma_R$ 为同批次内基于答案对错奖励标准化的序列优势，$\lambda_{\max} = 0.5$。模型在 DAPO-Math-17k 数据集上通过 AdamW 优化器进行 200 步的 on-policy 强化学习训练，学习率设为 $1 \times 10^{-6}$，每个 prompt 采样 8 条候选轨迹（组大小 $G=8$），训练阶段最大序列长度为 32K。

## 实验关键数据

### 主实验
论文在覆盖 4B 到 30B 参数量的五个代表性开源模型上进行了详尽评测，测试集涵盖 AIME 2024/2025/2026、HMMT 2025 以及 MinervaMath，重点考察模型在极端高难度数学竞赛题上的推理表现。

| 模型 | 方法 | AIME24 (avg@32) | AIME25 (avg@32) | AIME26 (avg@32) | HMMT25 (avg@32) | Minerva (avg@4) | 平均得分 (Avg) | 相比GRPO加速比 |
|---|---|---|---|---|---|---|---|---|
| **Qwen3-8B** | Base | 25.5 | 21.3 | 17.0 | 10.8 | 39.0 | 22.7 | – |
| | +GRPO | 73.5 | 65.2 | 64.2 | 39.2 | 45.1 | 57.4@200 | 1.0× |
| | +SD (默认自蒸馏) | 40.1 | 30.5 | 26.9 | 14.9 | 40.7 | 30.6@200 | 崩溃未达标 |
| | **+AntiSD (本文)** | **78.4** | **73.4** | **73.7** | **54.4** | **48.5** | **65.7@180** | **5.0×** |
| **Qwen3-4B-IT-2507** | Base | 62.1 | 48.2 | 53.8 | 30.4 | 43.4 | 47.6 | – |
| | +GRPO | 67.8 | 57.7 | 63.5 | 34.1 | 33.2 | 51.3@200 | 1.0× |
| | +SD (默认自蒸馏) | 59.8 | 45.8 | 52.0 | 28.8 | 43.0 | 45.9@10 | 崩溃未达标 |
| | **+AntiSD (本文)** | **76.6** | **70.2** | **74.4** | **46.7** | **46.4** | **62.8@100** | **10.0×** |
| **Olmo3-7B-IT** | Base | 53.3 | 39.7 | 44.4 | 25.9 | 38.7 | 40.4 | – |
| | +GRPO | 57.0 | 45.3 | 52.1 | 31.2 | 29.1 | 43.0@190 | 1.0× |
| | +SD (默认自蒸馏) | 54.5 | 41.8 | 46.6 | 24.4 | 38.5 | 41.1@10 | 崩溃未达标 |
| | **+AntiSD (本文)** | **62.4** | **49.1** | **55.2** | **32.3** | **42.4** | **48.3@200** | **9.5×** |
| **Olmo3-7B-TK** | Base | 74.6 | 68.7 | 73.3 | 48.2 | 45.2 | 62.0 | – |
| | +GRPO | 76.5 | 71.7 | 75.3 | 50.5 | **46.4** | 64.1@80 | 1.0× |
| | +SD (默认自蒸馏) | 77.2 | 68.5 | 74.0 | 48.3 | 44.8 | 62.6@40 | 崩溃未达标 |
| | **+AntiSD (本文)** | **77.6** | **75.3** | **76.1** | **56.2** | 45.8 | **66.2@40** | **2.0×** |
| **Qwen3-30B-A3B** | Base | 28.1 | 22.3 | 21.8 | 11.7 | 43.5 | 25.5 | – |
| | +GRPO | 74.1 | 66.8 | 65.5 | 42.2 | 47.1 | 59.1@150 | 1.0× |
| | +SD (默认自蒸馏) | 40.9 | 32.5 | 34.0 | 20.9 | 44.1 | 34.5@60 | 崩溃未达标 |
| | **+AntiSD (本文)** | **79.4** | **75.6** | **74.1** | **55.2** | **49.7** | **66.8@140** | **2.9×** |

在代码生成任务上（Dolci-RLZero 训练），以 Qwen3-8B 为基座时，AntiSD 在 HumanEval+ 上达到 41.6%（相比 GRPO 提升 +1.2%），在 MBPP+ 上达到 63.3%（提升 +2.3%），证明了其在密集反馈任务中的通用性。

### 消融实验
论文在最容易发生训练崩溃的模型 Qwen3-4B-IT-2507 上，对散度类型（Div）、门控失活阈值（$\tau_{\mathrm{down}}$）以及优势组合形式（Compose）进行了细致消融：

| 实验配置 | 散度类型 (Div) | 门控阈值 $\tau_{\mathrm{down}}$ | 优势融合 (Compose) | AIME24 | AIME25 | AIME26 | HMMT25 | Minerva | 平均得分 (Avg) | 加速比 |
|---|---|---|---|---|---|---|---|---|---|---|
| **GRPO 基线** | – | – | – | 67.8 | 57.7 | 63.5 | 34.1 | 33.2 | 51.3@200 | 1.0× |
| **AntiSD 完整版** | **JSD** | **0.93** | **加性 (add.)** | 76.6 | **70.2** | **74.4** | **46.7** | 46.4 | **62.8@100** | **10.0×** |
| 替换为逆向 KL 散度 | rev. KL | 0.93 | 加性 (add.) | 64.1 | 49.0 | 58.9 | 32.0 | 43.7 | 49.5@10 | 崩溃未达标 |
| 移除门控 (无保护) | JSD | 无 (none) | 加性 (add.) | 72.4 | 66.5 | 72.6 | 44.9 | 46.9 | 60.6@30 | 10.0× (瞬态崩溃) |
| 放宽门控阈值 | JSD | 0.90 | 加性 (add.) | 68.8 | 56.5 | 63.1 | 39.6 | 44.6 | 54.5@20 | 10.0× |
| 收紧门控阈值 | JSD | 0.95 | 加性 (add.) | **77.6** | 69.4 | 63.4 | 44.7 | 46.2 | 60.3@110 | 6.7× |
| 乘性优势融合 | JSD | 0.93 | 乘性 (mult.) | 70.8 | 61.5 | 67.6 | 36.6 | 46.1 | 56.5@170 | 5.0× |
| 替换门控信号为困惑度 | JSD | 0.93 | 加性 (add.*) | 74.8 | 65.3 | 70.1 | 39.4 | **51.8** | 60.3@20* | 10.0× |

### 关键发现
- **早期点火与显著加速**：AntiSD 在所有 5 个模型上展现出极为迅猛的学习启动速度，仅需 GRPO 训练步数的 $1/2$ 到 $1/10$（例如 Qwen3-4B-IT 上仅用 20 步即打平 GRPO 200 步效果，达到 10 倍加速）。这是因为 token 级信号从第一步起就提供精准的方向引导，无需等待稀疏轨迹奖励漫长的扩散。
- **最终准确率天花板全面突破**：AntiSD 在最终平均准确率上比 GRPO 稳定高出 2.1 到 11.5 个百分点。在 Qwen3-8B 上，AIME 2025 提升 8.2 个百分点，HMMT 2025 更是提升了 15.2 个百分点；即使在 30B 的 MoE 模型（Qwen3-30B-A3B）上，平均提升亦达到 7.7 个百分点。
- **解题覆盖度真正扩展而非牺牲多样性**：通过分析 HMMT 2025 上的 pass@$k$ 曲线，$k=1$ 到 $k=32$ 下 AntiSD 始终维持对 GRPO 7-13 点的领先优势。曲线在高 $k$ 时保持非收敛间距，证明性能提升源于解题搜索空间的实质性拓宽，而非概率坍缩到少数高频已知解答。
- **持续强化能力（Continual RL）**：将已经在 GRPO 训练 200 步达到性能饱和的 Qwen3-8B 检查点加载，接续运行 50 步 AntiSD，仅用 30 步就在饱和基线之上额外拉升了 7.6 个百分点（57.4 $\to$ 65.0），几乎逼近从头开始训练 AntiSD 的顶峰（65.7），证明其提供的细粒度深思激励能突破稀疏奖励下的策略极小值。

## 亮点与洞察
- **从数学本源认清自蒸馏失败机制**：论文将特权自蒸馏中每步的优势形式化推导为条件点互信息（PMI），明确指出特权教师其实是“答案泄露后的预言机”。这一视角极其深刻地解释了为何自蒸馏会导致模型回复异常变短和推理崩塌。
- **以 JS 散度梯度上升替代常规散度最小化**：针对采样分布高度偏向学生而导致的极重长尾问题，巧妙选择 JSD 的 $f$-散度导数作为优势函数。其负半轴线性下界（$-1/2 \log 2$）自动吸收了高达 $-20$ 的数值冲击，构建了数学性质自洽的有界强化信号。
- **完全免标注的自洽 PRM 构型**：AntiSD 本质上把模型自身在特权信息下的后验对数差转变成了潜在函数奖励塑形。无需耗费算力预训练独立的 Process Reward Model，也不需要昂贵的人工步骤标注或蒙特卡洛多分支展开，极具落地与工程复用价值。

## 局限与展望
- **局部推导与全局动态的理论间隙**：作者指出的条件 PMI 视角是对单步策略梯度的局部特征描述，尚缺乏在完整序列长时间视界（long-horizon）与门控频繁切换下，策略更新收敛性与纳什均衡点的完备数学证明。
- **任务领域的评测拓展需求**：当前主要实验集中于离散严谨的数学竞赛与初步的代码基准，对于长程多轮智能体交互（Agentic Tool-use）、包含多步逻辑的软性问答等开放场景，特权上下文构造较为困难，AntiSD 的泛化性有待验证。
- **特权上下文的丰富度局限**：目前特权信息主要由二值对错判断与答案文本拼接构成，未来可探索融入带有步骤纠错意见（Critique）、反思树比较等更结构化的丰富特权信息。

## 相关工作与启发
- **vs 传统在线自蒸馏 (Zhao et al., 2026; Hübotter et al., 2026)**：传统方法最小化学生与特权教师之间的反向 KL 散度，顺应了 PMI 偏向捷径词的极性，导致关键推理词被压制；AntiSD 逆转了优化方向，采用有界的 JSD 梯度上升，将惩罚捷径词、激励反思词转化为明确的优化目标。
- **vs 显式过程奖励模型 PRM (Lightman et al., 2023; Wang et al., 2024)**：PRM 需要专门标注中间单步正确性或耗费海量采样的蒙特卡洛估计来训练辅助评分模型；AntiSD 基于单模型的前向双通道推理直接形成内在的势能差分奖励，完全零标注、零额外模型参数。
- **vs 自我奖励/一致性强化 (Zhao et al., 2025; He et al., 2026)**：自我奖励通常利用同批次内多路采样的多数投票（Majority Voting）达成自监督，极易在困难题目上发生向错误答案的集体模式坍缩；AntiSD 必须依赖特权信息与真实反馈的锚定，消融证实剥离特权教师后策略会在数十步内彻底崩溃，证明了其基于真值先验引导自我发现的独特性。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将在线自蒸馏中的优势函数严格还原为条件点互信息并发现其捷径偏置，进而反直觉地提出“散度上升”完成自奖励，构思极具穿透力与原创性。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 4B 到 30B 参数量的五个模型，在 AIME、HMMT 竞赛基准与代码任务上展现出完备的主结果、超参敏感性消融、训练动力学分析及持续学习验证。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导清晰严谨，从直觉现象、形式化证明到工程设计的逻辑链条环环相扣，图表表达极具说服力。
- 价值: ⭐⭐⭐⭐⭐ 为大模型在无外部强模型、无过程标注条件下的自我推理进化提供了低成本、可扩展且即插即用的全新技术路线。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Power Distribution Bridges Sampling, Self-Reward RL, and Self-Distillation](power_distribution_bridges_sampling_self-reward_rl_and_self-distillation.md)
- [\[ICML 2026\] The Role of Feedback Alignment in Self-Distillation](../../ICML2026/llm_reasoning/the_role_of_feedback_alignment_in_self-distillation.md)
- [\[ACL 2026\] Efficient Process Reward Modeling via Contrastive Mutual Information](../../ACL2026/llm_reasoning/efficient_process_reward_modeling_via_contrastive_mutual_information.md)
- [\[ICLR 2026\] SkillFactory: Self-Distillation for Learning Cognitive Behaviors](../../ICLR2026/llm_reasoning/skillfactory_self-distillation_for_learning_cognitive_behaviors.md)
- [\[NeurIPS 2026\] What are Key Factors for Updates in RL for LLM Reasoning?](https://papernotes.org/NeurIPS2026/llm_reasoning/what_are_key_factors_for_updates_in_rl_for_llm_reasoning/)

</div>

<!-- RELATED:END -->
