---
title: >-
  [论文解读] Beyond Uniform Token-Level Trust Region in LLM Reinforcement Learning
description: >-
  [ICLR 2027][强化学习][大语言模型强化学习] 本文提出累积前缀散度策略优化（CPPO），通过位置递减权重与动态累积前缀预算构成的即插即用 token 级掩码，取代 RLVR 中位置无关的均匀信赖域阈值，在四个 Qwen3 规模上均取得最优 AIME24/25/26 Avg@16 成绩，并在 30B-A3B MoE 的 16k 长序列训练中较 DPPO 提升 5.56 个百分点。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "大语言模型强化学习"
  - "信赖域"
  - "策略优化"
  - "累积前缀散度"
  - "可验证奖励强化学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/beyond_uniform_token-level_trust_region_in_llm_reinforcement_learning/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/beyond_uniform_token-level_trust_region_in_llm_reinforcement_learning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Beyond Uniform Token-Level Trust Region in LLM Reinforcement Learning

**会议**: ICLR 2027  
**arXiv**: [2606.10968](https://arxiv.org/abs/2606.10968)  
**OpenReview**: [https://openreview.net/forum?id=XPE0YgOE6H](https://openreview.net/forum?id=XPE0YgOE6H)  
**论文**: [Project Page](https://hunyuan-cppo.github.io)  
**领域**: 强化学习  
**关键词**: 大语言模型强化学习, 信赖域, 策略优化, 累积前缀散度, 可验证奖励强化学习  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/beyond_uniform_token-level_trust_region_in_llm_reinforcement_learning/](https://papernotes.org/ICLR2027/reinforcement_learning/beyond_uniform_token-level_trust_region_in_llm_reinforcement_learning/)  

## 一句话总结
本文提出累积前缀散度策略优化（CPPO），通过位置递减权重与动态累积前缀预算构成的即插即用 token 级掩码，取代 RLVR 中位置无关的均匀信赖域阈值，在四个 Qwen3 规模上均取得最优 AIME24/25/26 Avg@16 成绩，并在 30B-A3B MoE 的 16k 长序列训练中较 DPPO 提升 5.56 个百分点。

## 研究背景与动机
在带可验证奖励的强化学习（RLVR）中，模型通常由固定采样策略 $\mu$ 生成一批回复后复用多步梯度更新，目标策略 $\pi$ 会逐步偏离采样策略，处于典型的离策略（off-policy）状态。为抑制策略漂移，PPO 与 GRPO 对采样 token 的重要性比率做截断，但单样本比率方差大且在长尾词表上校准极差；近期 DPPO 将单样本比率替换为直接度量词表分布变化的 token 级全变差散度（TV divergence），显著改善了散度估计本身。

然而，从 PPO/GRPO 到 DPPO，现有方法虽然不断改进「如何度量单步散度」，却始终沿用「位置无关、逐 token 独立」的均匀阈值约束，这与大语言模型的自回归生成结构存在两重根本冲突。第一，自回归误差传播具有强烈的不对称性：早期 token 的策略偏移会改变之后整段后缀的条件分布，残差放大系数与剩余长度 $T-t$ 线性相关；均匀阈值因此对早期漂移约束过松、却对后期探索限制过严。第二，每一步的状态本身就是已生成的历史前缀 $s_t=(x, y_{<t})$，孤立检验单步散度允许策略在连续步骤上反复逼近上限，导致前缀整体滑入严重离策略区域，而均匀阈值在前缀已大幅漂移时仍给出与初始状态相同的单步额度。

本文从有限时域性能差恒等式出发，定量刻画了位置权重与中间前缀约束如何收紧代理目标的近似误差上界，并将理论界直接转化为零额外损失项的 token 级掩码。**核心 idea：用线性递减的位置权重收紧早期约束、放宽后期探索，同时用逐步累计的加权前缀预算在历史漂移升高时动态压低当前 token 的容许散度，从而让信赖域分配贴合自回归误差传播结构。**

## 方法详解

### 整体框架
CPPO 不修改 PPO/GRPO 的比率-优势代理目标，也不发明新的单步散度估计量，而是复用与 DPPO 相同的 Top-$K$ 约简全变差散度 $D_t$，仅替换决定哪些「推动 $\pi$ 远离 $\mu$ 的更新项」应被保留的 token 级二值掩码。对一条长度为 $T$ 的采样回复，系统先为每个位置分配线性递减的位置权重，再沿前缀到后缀方向同步累加加权散度与累计权重，进而算出每个位置的动态有效阈值；只要某 token 的更新方向把策略拉回采样策略，或其加权散度同时满足单步上限与前缀预算，掩码即置 1 并保留其梯度，否则置 0 屏蔽。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["采样回复与 Top-K 约简 TV 散度"] --> B["位置加权单步阈值<br/>线性递减权重 w_t 收紧早期、放宽后期"]
    B --> C["累积前缀预算<br/>前缀和 S_{t-1}, W_{t-1} 动态收紧有效阈值"]
    C --> D["自适应前缀校准<br/>Base 模型按序列 P90 截断确定预算"]
    D -->|回拉更新或加权散度未越界| E["CPPO 掩码置 1：保留策略梯度"]
    D -->|外推更新且触发任一约束| F["CPPO 掩码置 0：屏蔽该 token 更新"]
```

### 关键设计

**1. 有限时域残差界与位置加权单步阈值：按剩余后缀长度分配约束强度**

在有限时域性能差恒等式 $J(\pi)-J(\mu)=L'_\mu(\pi)-\Delta(\mu,\pi)$ 中，标准 token 级代理目标 $L'_\mu(\pi)$ 略去了未来后缀的似然比修正因子 $1-\rho_{t+1:T}$。作者利用最大耦合（maximal coupling）对后缀全变差散度做上界估计，证明若各步满足 $D_t \le \ell_t$，则代理残差受控于期望单步散度 $u_t$ 的加权和 $|\Delta(\mu,\pi)| \le \sum_{t=1}^{T-1} \lambda_t u_t$，其中权重系数 $\lambda_t = 4\xi \bar{\ell}(T-t)$ 与剩余长度 $T-t$ 严格成正比。这一结果直接解释了为什么均匀阈值在长序列 RLVR 中过于宽松：靠前位置的单步偏移会被长后缀放大，靠后位置的偏移几乎不影响后续状态。

为对齐这一不对称性，CPPO 不直接限制 $D_t \le \delta$，而是对加权散度施加约束 $w_t D_t \le \delta$，采用从 $1$ 线性递减到下界 $w_{\min}$ 的位置权重调度：

$$w_t = 1 - \frac{1 - w_{\min}}{T - 1}(t - 1), \qquad t = 1, \dots, T, \quad w_t \in [w_{\min}, 1]$$

等价的原始散度上限变为 $D_t \le \delta / w_t$，在回复起点保持最严尺度 $\delta$，在末尾放宽至 $\delta / w_{\min}$。作者在 Proposition 5 中验证该线性调度保证比值 $(T-t)/w_t$ 随 $t$ 严格单调递减，正好满足后续 Abel 求和定理所需的单调性前提；实验中对 Qwen3-30B-A3B 采样轨迹的离线诊断也证实，更新后的策略概率偏移确实显著依赖 token 位置。

**2. 累积前缀预算：防止连续单步偏移叠加导致前缀失真**

仅有单步上限时，策略仍可在每个早期位置都贴近阈值运行，令状态前缀 $s_t=(x,y_{<t})$ 累积严重离策略漂移。若像 TRM-Avg 那样只在整条回复末尾检查全局平均散度，则早期的大幅偏移可被后期极小散度「事后摊平」，在最坏情况下其残差上界比逐前缀约束松至多 $2 - 2/T$ 倍。为此，CPPO 要求在每一个中间前缀 $m=1,\dots,T-1$ 上都约束加权平均散度不超过前缀预算 $\delta_b$。借助 Abel 求和（离散分部积分），作者在 Theorem 1 中证明，当 $\delta_b < \delta w_{\min}$ 时，该前缀约束把残差常数中原本二次的 $\delta^2$ 替换为 $\delta \delta_b / w_{\min}$，相比均匀阈值严格收紧理论改进下界。

在具体实现中，CPPO 维护截至上一步的累计加权散度 $S_{t-1}=\sum_{j=1}^{t-1} w_j D_j$ 与累计权重 $W_{t-1}=\sum_{j=1}^{t-1} w_j$（初始化 $S_0=W_0=0$），并将单步条件与前缀条件合并为单一动态有效阈值：

$$w_t D_t \le c_t^{\mathrm{CPPO}} := \min\!\left\{\delta,\; \delta + \delta_b W_{t-1} - S_{t-1}\right\}$$

式中的初始松弛项 $\delta$ 保证首 token 拥有完整的单步额度（仅在理论残差中引入低阶 $O(T\bar{\ell}\delta)$ 项）。当前缀加权均值 $S_{t-1}/W_{t-1}$ 低于 $\delta_b$ 时，有效阈值停留在 $\delta$，只有单步约束生效；一旦历史漂移把前缀均值推过 $\delta_b$，第二项立即跌破 $\delta$，自动压缩后续 token 的容许散度。实现上只需对批张量沿序列维度做一次 `cumsum` 并右移一位即可并行计算，无须显式循环。

**3. 自适应前缀校准与单侧掩码：兼顾 Base 模型早期探索与稳定回拉**

CPPO 沿用 PPO/DPPO 的单侧截断逻辑：当 $\hat{A}_t(\rho_t - 1) \le 0$ 时，该梯度方向正在把当前策略拉回采样策略，因此无论散度多大均保留更新；仅当更新将 $\pi$ 推离 $\mu$ 时，才要求同时满足 $w_t D_t \le \delta$ 与 $S_t \le \delta + \delta_b W_{t-1}$，最终形成二值掩码 $M_t^{\mathrm{CPPO}}$ 并直接乘入比率-优势代理目标 $\mathcal{L}_\mu^{\mathrm{CPPO}}(\pi) = \mathbb{E}_\mu[\sum_{t=1}^T M_t^{\mathrm{CPPO}} \rho_t \hat{A}_t]$。作者也在附录中给出归一化越界分数 $x_t^{\mathrm{CPPO}}$ 与连续衰减软门控 $g_{\mathrm{inv}}(x)=\min\{1, 1/x\}$，但消融表明硬掩码与软门控效果相近，因而默认保留更简洁的硬掩码。

针对已微调模型与 Base 模型的训练动态差异，作者设计了轻量的序列级预算校准。对于已微调推理模型（Qwen3-1.7B），平均 token 散度全程平稳，直接固定 $\delta_b=0.015$；而在 Base 模型训练初期，探索阶段的平均散度极高随后迅速衰减，固定过紧的 $\delta_b$ 会误伤早期有效探索。因此对 Base 模型，CPPO 对每条生成序列计算其 token 散度的 90% 分位数 $P_{90}(D_{1:T})$，并将其截断在 $[\delta_b^{\min}, 2\delta_b^{\min}]$ 区间内作为该序列的动态前缀预算 $\delta_b^{\mathrm{seq}}$，使早期高探索样本自动获得至多两倍宽限，待策略稳定后自然回落到 $\delta_b^{\min}$。

### 损失函数 / 训练策略
全部实验基于 `verl` 框架的 GRPO/DAPO 管线在 DAPO-Math-17k（约 17k 可验证数学推理题）上训练，使用组内归一化优势（跳过优势方差为零的样本），不加熵正则项也不加参考模型 KL 惩罚，优化器为 AdamW（最高学习率 $1\times 10^{-6}$）。散度度量统一采用与 DPPO 完全一致的 Top-$K$（$K=20$）约简全变差散度下界；稠密模型（1.7B、1.7B-Base、8B-Base）采用最大长度 $8\mathrm{k}$、每题 $n=8$ 条采样与 $\delta=0.15$，MoE 模型（Qwen3-30B-A3B-Base）采用 $16\mathrm{k}$、$n=16$ 与 $\delta=0.20$；所有模型统一取 $w_{\min}=0.8$，Base 模型取 $\delta_b^{\min}=0.020$。

## 实验关键数据

### 主实验
在匹配训练步数窗口 $[0, T^{\mathrm{stop}}]$ 内，各方法在四个 Qwen3 设置上的最佳验证集 AIME24/25/26 Avg@16（%，越高越好）如下表所示（其中 GRPO 采用 Clip-Higher 设置 $(\epsilon_{\mathrm{low}}, \epsilon_{\mathrm{high}})=(0.2, 0.28)$）：

| 方法 | Qwen3-1.7B ($8\mathrm{k}$) | Qwen3-1.7B-Base ($8\mathrm{k}$) | Qwen3-8B-Base ($8\mathrm{k}$) | Qwen3-30B-A3B-Base ($16\mathrm{k}$) |
|------|----------------------------|---------------------------------|-------------------------------|------------------------------------|
| GRPO | 27.91 | 08.89 | 23.96 | 38.19 |
| MinPRO | 27.71 | 11.04 | 29.72 | 48.12 |
| CISPO | 28.82 | 11.87 | 29.58 | collapse (step 215) |
| DPPO | 28.19 | 10.90 | 28.89 | 49.23 |
| TRM-Max | 25.21 | 09.72 | 26.73 | 20.27 |
| TRM-Avg | 26.87 | 11.70 | 27.98 | 48.96 |
| **CPPO (本文)** | **31.88** | **12.78** | **31.11** | **54.79** |
| 相对 DPPO 提升 | +3.69 | +1.88 | +2.22 | +5.56 |

### 消融实验
在最佳均值检查点上，Qwen3-30B-A3B-Base（$T^{\mathrm{stop}}=560$）与 Qwen3-1.7B（$T^{\mathrm{stop}}=1120$）的分基准 AIME24/25/26 明细如下，结合 Qwen3-1.7B 与 Qwen3-1.7B-Base 上的机制消融共同验证各组件作用：

| 模型 / 对比维度 | AIME24 | AIME25 | AIME26 | AVG (↑) | 说明 |
|-----------------|--------|--------|--------|---------|------|
| 30B-A3B-Base · DPPO | 57.29 | 39.58 | 50.83 | 49.23 | 相同 Top-20 TV 散度与 $\delta=0.20$ |
| 30B-A3B-Base · TRM-Avg | 54.37 | 37.08 | 55.41 | 48.96 | 序列末尾均值 KL 掩码 |
| 30B-A3B-Base · CPPO | **64.79** | **43.13** | **56.46** | **54.79** | 三项基准全面领先，训练全程稳定 |
| 1.7B · DPPO | 31.04 | 28.22 | 25.31 | 28.19 | 均匀阈值基线 |
| 1.7B · CPPO | **34.79** | 30.63 | **30.21** | **31.88** | 较次优基线 CISPO 高 3.06 个点 |
| 消融：仅位置权重 / 仅前缀预算 | — | — | — | 均优于 DPPO，低于完整 CPPO | 图 5 左：两项约束提供独立且互补的增益 |
| 消融：打乱位置权重顺序 | — | — | — | 低于有序线性调度 | 图 5 中：增益来自自回归顺序而非阈值异质性 |
| 消融：硬掩码 vs 软门控 | — | — | — | 表现处于同一区间 | 图 5 右：软门控未带来额外优势 |
| 消融：KL 散度 / Binary-TV | — | — | — | 接近默认 Top-20 TV，均胜过 DPPO 与 TRM Max&Avg | 图 6 中/右：增益源于前缀预算机制而非散度估计量 |

### 关键发现
- **长序列与大模型上增益最大**：CPPO 在四个模型上分别领先匹配基线 DPPO 3.69、1.88、2.22 与 5.56 个百分点，最大提升出现在唯一采用 $16\mathrm{k}$ 长度的 Qwen3-30B-A3B-Base 上；同时 CISPO 在该设置第 215 步崩溃、TRM-Max 退化至 20.27，验证了长视界下早期偏移放大效应与前缀约束的稳定性价值。
- **自回归顺序是核心驱动因素**：将 $\{w_1,\dots,w_T\}$ 随机打乱分配给各 token 后性能明显不如按位置递减的有序调度，证明有效的是「前严后松」的自回归匹配关系，而不是单纯引入不同大小的阈值。
- **与散度度量解耦，超参鲁棒**：将 Top-$K$ 约简 TV 替换为 KL 散度（沿用 TRM 的 $\delta=0.1, \delta_b=0.002$）或更轻量的 Binary-TV 后，CPPO 仍保持相近水平且显著优于 DPPO 与同阈值的序列级 TRM Max&Avg；在 $(\delta_b, w_{\min})=(0.02, 0.8)$ 附近扫描超参也均稳定优于 DPPO。

## 亮点与洞察
- **理论界与算法设计严格同构**：论文不是先拍脑袋加位置衰减再事后补解释，而是先通过最大耦合推导出剩余长度系数 $\lambda_t \propto T-t$，再用 Abel 求和证明前缀约束需满足 $(T-t)/w_t$ 单调不增，从而自然导出线性位置权重与动态前缀阈值，推导干净且每项假设都有对应验证。
- **精准控制变量的实证说服力**：CPPO 与 DPPO 共享完全相同的 Top-20 约简 TV 散度与单步尺度 $\delta$，并且与 TRM Max&Avg 在相同 KL 阈值下做对照，把「如何测散度」和「如何在序列上分配散度预算」彻底剥离，清楚定位了性能收益的真正来源。
- **即插即用的低成本迁移性**：整个方法只需在已有 PPO/GRPO/DPPO 训练循环中对散度张量做一次前缀和与右移即可计算掩码，无需额外网络、参考模型或损失项，可直接迁移到代码生成、多轮 Agent 轨迹优化等更长视界的自回归 RL 任务中。

## 局限与展望
- **评测范围仍较单一**：全文实验仅在 Qwen3 系列模型和数学推理基准（DAPO-Math-17k 训练、AIME24/25/26 评测）上进行，尚未验证在代码、通用指令遵循、多轮工具调用或非 Qwen 架构上的普适性。
- **理论界与实践存在细微落差**：Theorem 1 的保证依赖精确全词表 TV 散度且假设约束几乎必然成立，而实际训练采用 Top-$K$ 约简 TV 下界、加入了初始前缀松弛 $\delta$，并在 Base 模型上引入按序列 $P_{90}$ 截断的启发式自适应 $\delta_b^{\mathrm{seq}}$，后者也说明不同初始化阶段的超参仍需一定适配。
- **位置权重与轨迹结构尚有探索空间**：当前线性调度仅依赖绝对位置 $t/T$，未区分低熵模板 token 与高熵推理分叉 token；未来可将位置权重与 token 熵或步级结构结合，并在更长上下文（如 32k–64k）下检验附录中的乘积型后缀界能否指导更优调度。

## 相关工作与启发
- **vs DPPO**：两者使用相同的 token 级分布散度（Top-$K$ 约简 TV 或 Binary-TV），但 DPPO 在全序列采用静态均匀阈值；CPPO 保留其散度估计，增加了位置递减权重与累积前缀预算，在相同 $\delta$ 下全线超越 DPPO。
- **vs TRM (TRM-Max / TRM-Avg)**：TRM 在序列末尾基于最大或平均 token KL 对整条回复做全留/全弃掩码；CPPO 在理论上可把 TRM-Max 和 TRM-Avg 视为无前缀预算或仅终端约束的特例，并通过逐前缀、token 级掩码避免早期大偏移被后期摊平，同时保留未越界前缀的有效梯度。
- **vs PPO / GRPO / CISPO / MinPRO**：这类方法依赖单样本重要性比率（或非累积最小前缀比率）做截断，易受长尾词表方差影响且缺乏分布散度预算；CPPO 在分布散度与前缀累积两个维度上补齐了短板，尤其在 30B MoE 长序列上避免了 CISPO 的训练崩溃。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 抓住了 LLM RL 信赖域中「位置不对称」与「前缀累积漂移」两个被忽视的结构问题，理论与机制契合度高。
- 实验充分度: ⭐⭐⭐⭐ 覆盖 1.7B 到 30B-A3B MoE 四档模型及详尽的机制/散度/顺序消融，但任务局限于数学推理且消融图未给出精确数值表。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、推导严谨、正反对照设置规范，正文的直观解释与附录完整证明衔接自然。
- 价值: ⭐⭐⭐⭐⭐ 作为零额外损失项的即插即用掩码，对长序列 RLVR 与推理模型后训练具有直接的工程与理论参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] TRAPO: Trust-Region Adaptive Policy Optimization](../../ICLR2026/reinforcement_learning/trust-region_adaptive_policy_optimization.md)
- [\[NeurIPS 2026\] Trust Region Q Adjoint Matching](../../NeurIPS2026/reinforcement_learning/trust_region_q_adjoint_matching.md)
- [\[ICML 2025\] Embedding Safety into RL: A New Take on Trust Region Methods](../../ICML2025/reinforcement_learning/embedding_safety_into_rl_a_new_take_on_trust_region_methods.md)
- [\[ICLR 2027\] Tropical Reinforcement Learning](tropical_reinforcement_learning.md)
- [\[ICLR 2027\] Privileged Likelihood is not Automatically Value: Three Checks for Token Credit in On-Policy Self-Distillation](privileged_likelihood_is_not_automatically_value_three_checks_for_token_credit_i.md)

</div>

<!-- RELATED:END -->
