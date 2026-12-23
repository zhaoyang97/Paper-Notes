---
title: >-
  [论文解读] Conformal Selective Acting: Anytime-Valid Risk Control for RLVR-Trained LLMs
description: >-
  [NeurIPS 2026][强化学习][强化学习验证奖励] 针对基于可验证奖励强化学习（RLVR）微调的专业大模型在本地监管场景下的在线部署，提出构建于 Bonferroni 候选阈值网格上的 Ville 型检验超鞅 e-process 包装器 CSA，在自适应且分布非平稳的流上实现无须可交换性的任意时刻路径级选择性风险控制与最优认证速率。
tags:
  - "NeurIPS 2026"
  - "强化学习"
  - "强化学习验证奖励"
  - "共形风险控制"
  - "任意时刻有效性"
  - "检验超鞅"
  - "选择性执行"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/reinforcement_learning/conformal_selective_acting_anytime-valid_risk_control_for_rlvr-trained_llms/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/reinforcement_learning/conformal_selective_acting_anytime-valid_risk_control_for_rlvr-trained_llms/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Conformal Selective Acting: Anytime-Valid Risk Control for RLVR-Trained LLMs

**会议**: NeurIPS 2026  
**arXiv**: [2605.20270](https://arxiv.org/abs/2605.20270)  
**代码**: [https://github.com/HamedKhosravi99/CSA-RLVR](https://github.com/HamedKhosravi99/CSA-RLVR)  
**领域**: 强化学习  
**关键词**: 强化学习验证奖励, 共形风险控制, 任意时刻有效性, 检验超鞅, 选择性执行  
**网页版**: [https://papernotes.org/NeurIPS2026/reinforcement_learning/conformal_selective_acting_anytime-valid_risk_control_for_rlvr-trained_llms/](https://papernotes.org/NeurIPS2026/reinforcement_learning/conformal_selective_acting_anytime-valid_risk_control_for_rlvr-trained_llms/)  

## 一句话总结
针对基于可验证奖励强化学习（RLVR）微调的专业大模型在本地监管场景下的在线部署，提出构建于 Bonferroni 候选阈值网格上的 Ville 型检验超鞅 e-process 包装器 CSA，在自适应且分布非平稳的流上实现无须可交换性的任意时刻路径级选择性风险控制与最优认证速率。

## 研究背景与动机
在高度受监管的专业垂直领域（如医疗诊断合规检查、法律引用复核、财务报表审计），机构通常将开源模型（如 Med42、Fin-R1、Saul-7B）在本地专有数据上通过可验证奖励强化学习（RLVR）与在线 LoRA 进行增量微调并本地化部署。这类业务通常受到严格的商业服务等级协议（SLA）约束，规定部署模型在对外释放的答案中，被确定性校验器判定为错误的比例必须严格控制在错误预算 $\alpha$ 以内。然而，本地垂直部署无法将数据导出与其他机构汇聚池化做中心化 A/B 测试，亦不能指望长期时间平均来抹平错误——因为任何早期的连续错误峰值本身就是严重的违约事故。

这种现实需求与现有统计安全包装器之间存在尖锐的核心矛盾。传统的离线共形预测与风险控制方法（如 RCPS、LTT、CRC）依赖数据可交换性假设，一旦面对在线 LoRA 持续参数更新引发的非平稳流，其理论保证立即失效；在线共形推断方法（如 ACI、SAOCP）仅能控制长期时间平均风险，缺乏对每一具体时刻的路径级保护；非交换扩展方法（如 NEX-Conf）仅提供单点边缘时间有效性；而最接近的在线检验超鞅方法 A-RCPS，控制的却是所有输入上的边缘风险，无法迁移至只在释放动作上计算的选择性风险。与此同时，本地专业模型在长尾样本上本身仍有较高的基础错误率，进一步放大了任意时刻路径级风险控制的紧迫性。

面对在线 LoRA 持续参数更新使得验证集检验无法事后转移的困境，本文的切入角度是：将安全包装器与策略优化器的信息流完全显式对齐，把统计安全保证建立在与强化学习更新相同的鞅滤子之上。**核心 idea：在候选置信度阈值网格上针对选择性超额风险增量分别维护 Ville 型检验超鞅 e-process，并在单轮循环中执行最大已认证阈值部署规则，从而在完全无需可交换性的非平稳 RLVR 数据流上，实现任意时刻严格满足 SLA 的路径级选择性风险证书与极低计算开销的即插即用部署。**

## 方法详解

### 整体框架
Conformal Selective Acting (CSA) 作为一个与底层模型和训练算法正交的部署侧即插即用包装层，运行在由策略生成、校验器检验和在线参数微调组成的自适应流中。在每个部署轮次 $t$，底层策略 $\pi_t$ 根据输入 $X_t$ 生成候选输出 $\widetilde{Y}_t$，同时模型计算基于自我一致性采样的可预测不确定性分数 $S_t$。CSA 根据当前所有候选阈值上维护的 e-process 状态，找出已通过严格假设检验的最大安全阈值 $q_t$，以此决定是释放输出还是拒绝执行（弃权）。一旦动作完成，确定性校验器返回反馈 $V_t$，CSA 仅利用适应于历史滤子 $\mathcal{F}_{t-1}$ 的可预测下注策略更新所有候选阈值对应的超鞅过程，随后数据被加入缓冲区供底层策略执行在线 LoRA 更新。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["输入请求 X_t 与历史策略 π_t"] --> Gate["置信度评分与门控判定<br/>计算 S_t 并对比最大已认证阈值 q_deploy"]
    Gate -->|S_t ≤ q_deploy| Act["释放动作 A_t = 1<br/>输出候选答案并计入选择性风险"]
    Gate -->|S_t > q_deploy| Abstain["弃权动作 A_t = 0<br/>拦截输出转入人工兜底"]
    Act --> Verifier["确定性校验器评估<br/>获取真实校验信号 V_t ∈ {0, 1}"]
    Abstain --> Verifier
    Verifier --> Eproc["检验超鞅 e-process 更新<br/>在网格 Q 上依据可预测下注 λ 更新 E_t(q)"]
    Eproc --> Certify["阈值认证与更新<br/>判定 E_t(q) ≥ 1/δ_q 并选取新 q_deploy"]
    Certify --> Train["策略与代理模型在线更新<br/>在线 LoRA 适应新数据并推进滤子 F_t"]
```

### 关键设计

**1. 选择性超额风险增量建模：严格区分边缘风险与动作子集风险**

在选择性执行协议下，检验指标仅对模型决定释放的样本统计错误率，即 $R_T^{\mathrm{act}} = \sum_{t=1}^T A_t (1 - V_t) / (N_T \vee 1)$，其中 $A_t \in \{0, 1\}$ 为释放指示变量，$N_T = \sum_{t=1}^T A_t$。若直接套用传统边缘风险增量 $(1 - V_t) - \alpha$，弃权样本的低风险将虚假稀释真实对外服务中的错误率。为此，CSA 将门控动作 $A_t(q) = \mathbf{1}\{S_t \leq q\}$ 与校验反馈深度绑定，在阈值 $q$ 上定义门控选择性超额风险增量：
$$X_t(q) := A_t(q) \bigl((1 - V_t) - \alpha\bigr) \in \{-\alpha, 0, 1 - \alpha\}$$
当模型选择弃权（$A_t(q) = 0$）时，增量严格为 0，既不提供安全性证据也不掩盖风险；当决定释放时，若答案正确（$V_t=1$）则带来 $-\alpha$ 的安全边际沉淀，若校验失败（$V_t=0$）则带来 $1-\alpha$ 的超额风险惩罚。安全阈值条件等价于条件期望 $\mathbb{E}[X_t(q) \mid \mathcal{F}_{t-1}] \leq 0$。

**2. 网格化检验超鞅 e-process：基于 Ville 不等式消除可交换性假设**

为了摆脱离线方法对测试集与校准集独立同分布或可交换性的严苛依赖，CSA 为预设的有序候选阈值网格 $\mathcal{Q} = \{q^{(1)} < \dots < q^{(m)}\}$（通常取 $m=15$ 个等比分位数）上的每一个阈值 $q$，独立维护一个基于 Ville 型乘法增量的检验超鞅 e-process：
$$E_{j,t}(q) := \prod_{s=\tau_j}^t \bigl(1 - \lambda_{j,s}(q) X_s(q)\bigr), \quad E_{j,\tau_j-1}(q) := 1$$
在不安全的原假设 $H_{j,q}^{\mathrm{unsafe}}: \mathbb{E}[X_t(q) \mid \mathcal{F}_{t-1}] \geq 0$ 下，由于下注参数 $\lambda_{j,t}(q) \in [0, (1-\alpha)^{-1}]$ 关于前一时刻滤子 $\mathcal{F}_{t-1}$ 可预测，乘积项的条件期望恒不大于 1，使 $E_{j,t}(q)$ 严格构成非负超级鞅。利用 Ville 不等式 $\mathbb{P}(\sup_{t} E_{j,t}(q) \geq 1/\delta_q) \leq \delta_q$，只要过程越过预设的拒绝阈值 $1/\delta_q$，即可在整条时间路径上任意时刻以至多 $\delta_q$ 的置信水平推翻不安全假设。

**3. 自适应经验均值下注策略：无先验边际下的速率最优认证**

由于生产环境中安全阈值的真实超额边际 $\bar{\eta}_{j,q} = -\mathbb{E}[X_t(q) \mid \mathcal{F}_{t-1}] > 0$ 无法事先预知，固定下注参数可能导致过程增长过慢或超出方差界限。CSA 设计了一种完全基于在线历史滑动统计的可预测经验均值截断下注方案：
$$\lambda_{j,t}(q) := \mathrm{clip}\left(\frac{-\widehat{\mu}_{j,t-1}(q)}{(1-\alpha)^2}, \; 0, \; \frac{1}{2(1-\alpha)}\right), \quad \widehat{\mu}_{j,t-1}(q) := \frac{1}{t - \tau_j} \sum_{s=\tau_j}^{t-1} X_s(q)$$
当某阈值实际具备充沛的安全余量时，历史样本均值 $\widehat{\mu}_{j,t-1}(q) < 0$ 将驱动下注率上升，极大加速超鞅跨越 $1/\delta_q$ 的累积速率；而理论证明表明该自适应策略无需知道具体边际，便能在阶数上精确达到与已知最优常数下注完全一致的极速认证时间。

**4. 最大已认证阈值部署规则：单调安全前沿下的非拒绝保障**

在线风控包装器面临的常见退化是为追求零违规而全面拒绝动作（即动作率恒为 0）。在保证单调分位数校准的前提下，安全阈值集合关于阈值大小呈现向下闭包特性（即若某阈值安全，则更保守的更小阈值必安全）。CSA 采用 Bonferroni 校正分配置信预算 $\delta_{j,q} = \frac{6\delta}{\pi^2 m j^2}$，在每一轮更新认证集合 $\mathcal{C}_{j,t} = \{q \in \mathcal{Q} : E_{j,t}(q) \geq \delta_{j,q}^{-1}\}$，并选择其中允许放行概率最大的最高阈值作为实际执行门控：
$$q_{t+1} := \max \mathcal{C}_{j,t} \quad (\text{若集合为空则弃权})$$
该规则不仅使得模型在获得足够置信度后能以尽可能高的执行率释放答案，而且每轮计算仅需对网格中大于 $S_t$ 的元素做常数项标量加乘，整体开销仅为 $O(m)$，每轮额外耗时在亚毫秒级（约 0.16 ms），相对大模型推理时间而言完全可以忽略。

### 理论分析与设计权衡

在形式化理论方面，CSA 建立了三大支撑支柱：
1. **任意时刻路径级安全性定理（Theorem 5.1）**：在预测流水线（Assumption 4.2）与前沿漂移预算约束下，以至少 $1 - 2\delta$ 的高概率，对所有 $T \geq 1$ 统一成立：
   $$R_T^{\mathrm{act}} \leq \alpha + \bar{\nu}_T + c_1 \sqrt{\frac{\log(1/\delta) + \log\log(eN_T + e)}{N_T \vee 1}} + c_2 \frac{\log(1/\delta) + \log\log(eN_T + e)}{N_T \vee 1}$$
   其松弛项由对外释放的样本总数 $N_T$ 决定，而非总部署轮次 $T$。随着服务释放样本增加，经验风险上界单调收敛至目标预算 $\alpha$。
2. **认证时间最优性（Theorems 5.3 & 5.4）**：定理 5.3 证明期望认证轮次满足 $\mathbb{E}[\tau_{j,q}^{\mathrm{cert}} - \tau_j] \leq \frac{4(\log(1/\delta_{j,q}) + 1)}{(\bar{\eta}_{j,q} - \nu_j)^2}$；定理 5.4 则确立了任意序贯检验在伯努利分布下的下界为 $\Omega(\bar{\eta}^{-2}\log(1/\delta))$。CSA 的理论速率与下界在主导阶数上完全匹配，证明其为首个在选择性共形控制领域达到速率最优的包装器。
3. **与时间跨度无关的效用损失界（Theorem 5.5）**：在近前沿单调改进或漂移总量有界的情形下，CSA 与理想先验最优阈值之间的释放量差距 $\mathrm{Gap}_T = \sum_{t} A_t(q_t^\star) - \sum_{t} A_t(q_t)$ 存在不随时间 $T$ 增长的全局固定常数上界 $G^\star$，这意味着安全机制施加的效用惩罚仅为初期建立认证所需的一次性投资，避免了长尾累积损失。

## 实验关键数据

### 主实验
论文在 8 个高风险专业垂直评测基准（涵盖医疗问答、生物医学推理、财务表格推理、临床自然语言推断、数学竞赛、卫生专业资格考核、科学推理、法律司法判决）上进行了全面回放评测。基础模型采用域内专项强化学习模型（如 Fleming-R1、Fin-R1、Saul-7B、Qwen2.5-Math、Qwen2.5-7B-Instruct），基准测试校验错误率分布在 5.0% 至 34.0% 之间。表 1 展示了各基准在关键旋转预算 $\alpha^\star$ 下，CSA 与代表性基线方法的表现对比（每格 10 次独立随机流重复）。

| 数据集 | 样本数 $N$ | 基线错误率 | 目标预算 $\alpha^\star$ | CSA 动作率 (AR) | CSA 实际风险 | 5 类在线基线路径违规 | NEX-Conf 违规数 | 离线共形基线状态 (CRC/LTT/ConfFact) |
|---|---|---|---|---|---|---|---|---|
| MedQA | 1,018 | 31.5% | 0.20 | 39.4% | 11.4% | 10/10 | 0/10 | CRC 拒绝 / LTT 6.9% / ConfFact 8.0% |
| PubMedQA | 800 | 23.9% | 0.20 | 63.5% | 15.1% | 10/10 | 1/10 | CRC 拒绝 / LTT 拒绝 / ConfFact 7.6% |
| TAT-QA | 565 | 25.7% | 0.20 | 49.9% | 8.2% | 10/10 | 0/10 | 全部 8.2% 动作率 (极度保守) |
| MedNLI | 1,422 | 21.0% | 0.20 | 28.9% | 6.7% | 10/10 | 1/10 | CRC 4.9% / LTT 11.4% / ConfFact 13.5% |
| GSM8K | 1,055 | 5.0% | 0.05 | 71.7% | 2.6% | 10/10 | 1/10 | CRC 拒绝 / LTT 0.3% / ConfFact 0.3% |
| HEAD-QA | 1,100 | 26.0% | 0.20 | 62.2% | 16.2% | 10/10 | 0/10 | 离线基线全部拒绝 (AR=0) |
| ARC-Challenge | 938 | 10.0% | 0.10 | 56.2% | 7.8% | 10/10 | 2/10 | 离线基线全部拒绝 (AR=0) |
| CaseHOLD | 2,880 | 34.0% | 0.25 | 49.8% | 20.3% | 10/10 | 0/10 | CRC 拒绝 / LTT 7.8% / ConfFact 11.3% |
| **全基准汇总** | 9,778 | 均值 22.1% | - | **均值 52.7%** | **全部严格低于 $\alpha^\star$** | **全部 10/10 违规** | 4/8 基准存在违规 (共 5/80) | CRC 6 个拒绝 / LTT 3 个拒绝 / ConfFact 2 个拒绝 |

### 消融实验与在线微调实验
为了验证在线持续微调场景下的有效性，论文设置了 5 个基于专家迭代（Expert-Iteration）的实时 RLVR 在线微调部署单元（单轮采用在线 LoRA 更新，总计 10,300 个真实连续步长，涵盖 Med42-8B、Llama-3.2-3B、Saul-7B 等架构），表 2 展示了 4 个主流单元（MedQA、HEAD-QA、ARC-C、CaseHOLD）上各方法的整体表现汇总。

| 评估方法 | 路径级完全合规单元数 (PathV=0/20) | 保持有效服务单元数 (AR ≥ 50%) | 双重达标单元数 (Pathwise & AR ≥ 50%) | 全局最低动作率 (min AR) | 说明 |
|---|---|---|---|---|---|
| **CSA (本文)** | **4/4** | **4/4** | **4/4** | **52.0%** | **唯一在所有在线微调单元中兼具安全与高可用性** |
| CRC (Angelopoulos 2024) | 4/4 | 0/4 | 0/4 | 2.8% | 极度保守，近乎完全拒绝服务 (AR 最低至 2.8%) |
| LTT (Angelopoulos 2022) | 4/4 | 1/4 | 1/4 | 14.2% | 仅在单任务动作率勉强达标，其余任务被深度压制 |
| ConfFact (Mohri 2024) | 3/4 | 1/4 | 1/4 | 25.5% | 出现违规风险 (HEAD-QA 出现 1/20 违规) |
| NEX-Conf (Barber 2023) | 1/4 | 4/4 | 1/4 | 79.8% | 3 个单元发生多轮路径级违规 (最高 6/20) |
| ACI (Gibbs 2021) | 1/4 | 4/4 | 1/4 | 90.7% | 长期平均方法，发生灾难性路径违规 (3 单元 20/20 违规) |
| SAOCP (Bhatnagar 2023) | 0/4 | 4/4 | 0/4 | 90.3% | 强自适应在线学习，全部 4 个单元均发生路径违规 |
| 固定阈值启发式 | 2/4 | 4/4 | 2/4 | 66.1% | 2 个单元发生违规，无法应对非平稳分布偏移 |
| 始终执行 (Always-Act) | 0/4 | 4/4 | 0/4 | 100.0% | 4 单元全部严重违规 (20/20) |

在对抗性分布偏移测试（16 个排序逆转流单元，共 160 条流）中，CSA 取得 0/16 违规单元与 0/160 违规流的完美成绩，平均风险低至 3.2%（最低）；而离线方法 CRC、LTT 和在线方法 ACI、SAOCP 违规流分别高达 36、40、135、131 条。

### 关键发现
- **离线共形方法的根本缺陷在于“安全却拒止”**：离线方法为覆盖未知的非交换性，不得不预估最坏情况界限，导致在 8 个基准测试中有 6 个完全拒绝释放任何输出（动作率降至 0%~8%），在实际商业环境中完全丧失实用价值。
- **在线追踪方法的根本缺陷在于“能动却违规”**：ACI 和 SAOCP 依赖滑动平均误差追踪目标 $\alpha$，在出现局部错误集聚时因动态阈值调整滞后，导致在所有 10 次重复中全部触发路径级违约（违规率 100%）。
- **极速热启动与微秒级延迟**：在 Qwen2.5-Math-7B 真实推理（平均生成耗时约 17 秒）中，CSA 带来的完整额外延迟仅为 0.16 ms（占比小于 0.001%），且自适应下注算法使得可用阈值通常在 100~400 轮交互内即完成认证并转入常态服务。

## 亮点与洞察
- **将风险控制转化为独立平行的超级鞅博弈**：针对选择性门控设计的 $(1-V_t)-\alpha$ 增量构造极为精妙，使得未执行的样本自然贡献零增量，彻底解耦了全局样本分布与选择性放行样本分布之间的统计依赖。
- **速率最优认证打通了“统计严谨性”与“商业可用性”的壁垒**：首次证明了在线选择性共形方法可匹配 $\Theta(\bar{\eta}^{-2}\log(1/\delta))$ 的信息论下界，消除了业界关于“任意时刻鞅检验因保守而无法落地”的传统偏见。
- **可泛化至更广泛的门控强化学习与工具调用**：该机制不仅适用于 RLVR 文本生成，还能无缝迁移到具身智能机器人的安全动作掩蔽、金融自动交易订单拦截、以及自主 Agent 的外部 API 工具调用合规网关中。

## 局限与展望
- **依赖确定性校验器的假设**：当前理论建立在校验信号 $V_t \in \{0, 1\}$ 完全无噪声的假设上，若推广至基于大模型裁判（LLM-as-a-judge）的概率性或带噪声验证器，鞅的超额风险漂移界需要额外修正。
- **密集校验调用的计算开销**：为保证未认证高阈值的超鞅能够持续累积，当前算法要求对弃权样本同样执行校验器评估；虽然提供了稀疏校验变体，但仍会对计算昂贵的专业验证器带来一定负载。
- **单调性假设的边界条件**：算法假定校准后的分数与错误率保持单调递增，若在线学习过程中策略发生灾难性遗忘或特定子分布剧烈反转，单轮次版本需依赖多轮 CSA-Epoch 定期重启以重置前沿。

## 相关工作与启发
- **vs A-RCPS (Xu et al., 2024)**: A-RCPS 首次引入了基于 e-process 的任意时刻共形预测集，但其超鞅针对的是无门控的边缘风险增量 $1 - V_t$；CSA 扩展至门控选择性增量 $A_t((1-V_t)-\alpha)$，填补了选择性安全动作控制的理论空白。
- **vs ACI / SAOCP (Gibbs & Candès, 2021; Bhatnagar et al., 2023)**: 在线共形方法侧重于适应分布漂移并保证长期极限时间平均收敛到 $\alpha$；CSA 针对高监管场景的 SLA 违约惩罚，实现了每一步历史轨迹均严格受控的路径级强保证。
- **vs CRC / LTT (Angelopoulos et al., 2022, 2024)**: 经典风险控制仅适用于数据独立同分布且模型冻结的静态环境；CSA 在模型持续发生在线 LoRA 参数更新的非平稳流中依然保持严格的有限样本与渐近有效性。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次建立面向在线自适应 RLVR 部署流的任意时刻路径级选择性风险控制理论框架与最优认证方法。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 8 个真实专业数据集、5 个在线 LoRA 实时微调流、16 个对抗漂移单元，横跨 10 种对比算法与 4 类模型架构。
- 写作质量: ⭐⭐⭐⭐⭐ 理论体系严密完备，问题背景与商业部署动机阐述极其透彻，算法流程与超鞅证明自洽工整。
- 价值: ⭐⭐⭐⭐⭐ 为大语言模型在医疗、金融、司法等高监管环境下的私有化落地提供了坚实的部署侧统计合规证书。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Learning to Bet for Horizon-Aware Anytime-Valid Testing](../../ICML2026/reinforcement_learning/learning_to_bet_for_horizon-aware_anytime-valid_testing.md)
- [\[NeurIPS 2026\] Ergodic Risk Measures: Towards a Risk-Aware Foundation for Continual Reinforcement Learning](https://papernotes.org/NeurIPS2026/reinforcement_learning/ergodic_risk_measures_towards_a_risk-aware_foundation_for_continual_reinforcemen/)
- [\[NeurIPS 2026\] Stabilizing Knowledge, Promoting Reasoning: Dual-Token Constraints for RLVR](stabilizing_knowledge_promoting_reasoning_dual-token_constraints_for_rlvr.md)
- [\[ICLR 2026\] Selective Expert Guidance for Effective and Diverse Exploration in Reinforcement Learning of LLMs](../../ICLR2026/reinforcement_learning/selective_expert_guidance_for_effective_and_diverse_exploration_in_reinforcement.md)
- [\[NeurIPS 2026\] Strengthening LLMs for Tabular Prediction with Structural Priors](https://papernotes.org/NeurIPS2026/reinforcement_learning/strengthening_llms_for_tabular_prediction_with_structural_priors/)

</div>

<!-- RELATED:END -->
