---
title: >-
  [论文解读] Dynamic Minimax Regret Optimization for Robust LLM Post-Training
description: >-
  [ICLR 2027][LLM对齐][LLM 后训练] 本文针对多数据源 LLM 后训练中最差数据源随训练动态切换的问题，提出仅依赖当前 mini-batch 反馈的无回放算法 DUCB-OGD，在理论上证明了无折扣场景下的最优动态极小极大遗憾 $\tilde{O}(K^{1/4}T^{3/4})$，并在 SFT、DPO 与 GRPO 任务上以近乎零额外开销显著提升最差组准确率。
tags:
  - "ICLR 2027"
  - "LLM对齐"
  - "LLM 后训练"
  - "群体分布鲁棒优化"
  - "动态极小极大遗憾"
  - "折扣 UCB"
  - "自适应数据采样"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_alignment/dynamic_minimax_regret_optimization_for_robust_llm_post-training/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_alignment/dynamic_minimax_regret_optimization_for_robust_llm_post-training/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Dynamic Minimax Regret Optimization for Robust LLM Post-Training

**会议**: ICLR 2027  
**arXiv**: [2610.06329](https://arxiv.org/abs/2610.06329)  
**OpenReview**: [https://openreview.net/forum?id=7T9SUoz1TF](https://openreview.net/forum?id=7T9SUoz1TF)  
**领域**: LLM对齐  
**关键词**: LLM 后训练, 群体分布鲁棒优化, 动态极小极大遗憾, 折扣 UCB, 自适应数据采样  
**网页版**: [https://papernotes.org/ICLR2027/llm_alignment/dynamic_minimax_regret_optimization_for_robust_llm_post-training/](https://papernotes.org/ICLR2027/llm_alignment/dynamic_minimax_regret_optimization_for_robust_llm_post-training/)  

## 一句话总结
本文针对多数据源 LLM 后训练中最差数据源随训练动态切换的问题，提出仅依赖当前 mini-batch 反馈的无回放算法 DUCB-OGD，在理论上证明了无折扣场景下的最优动态极小极大遗憾 $\tilde{O}(K^{1/4}T^{3/4})$，并在 SFT、DPO 与 GRPO 任务上以近乎零额外开销显著提升最差组准确率。

## 研究背景与动机
现代大语言模型（LLM）的后训练高度依赖异构多源数据混合：监督微调（SFT）常混合指令遵循、数学推理、代码与安全数据；直接偏好优化（DPO）汇集多领域或多标注者群体的偏好对；强化学习（如 GRPO）面对不同难度的提示词分布。如果只优化全局平均损失，模型往往在样本量大或较容易的数据源上快速收敛，却在更难、更小众或暂时欠训练的群体上持续掉队。群体分布鲁棒优化（GDRO）通过最小化各数据源中的最坏期望损失来刻画这一目标，但经典 GDRO 理论多基于静态的伪遗憾（pseudo-regret），即事后挑出一个固定的最差数据源作为比较基准，无法反映真实后训练中「谁是最差源」随参数更新频繁切换的非平稳特性（作者实测每 1000 步平均发生 20 至 41 次最差源切换）。

在工程落地层面，现有面向多源 LLM 训练的自适应采样或 GDRO 方法往往面临昂贵的反馈与系统侵入成本。例如，AutoMixAlign 等方法需要预先为每个数据源各训练一个领域专家模型来计算超额损失；DynamixSFT 类方法依赖虚拟参数更新来探测预期损失下降；而此前同样研究动态最差源追踪的 Zang et al. (2025) 虽然达到了 $\tilde{O}(K^{1/2}T^{1/2})$ 的动态遗憾，却必须在每一步用当前模型反复重评历史样本缓冲区，带来线性增长的前向推理开销，很难直接嵌入 TRL、veRL 等高度优化的分布式训练框架。

本文的核心切入点在于：现代 LLM 训练本身就是「采样器选数据源 + 优化器按随机梯度更新参数」的双人过程，而小学习率、梯度裁剪与 KL 正则化使得各数据源损失在相邻步之间是缓慢变化的，并非完全对抗性的非平稳环境。因此，采样器完全可以放弃历史重放和辅助模型评估，仅靠 $O(K)$ 标量状态从陈旧的瞬时 mini-batch 损失中追踪当前最差源。**核心 idea：将多源 LLM 后训练建模为瞬时 mini-batch 强盗反馈下的动态极小极大遗憾优化问题，把折扣上置信界采样器（DUCB）与在线梯度下降（OGD）耦合，通过联合调节学习率与折扣因子平衡优化速度与环境非平稳性，实现无回放、零辅助前向的最差源鲁棒训练。**

## 方法详解

### 整体框架
DUCB-OGD 将多源后训练解耦为两个轻量级组件的闭环交互：采样器维护每个数据源的指数移动平均（EMA）损失与折扣有效样本量，据此构造乐观置信上界并决定下一步各数据源的采样概率；优化器则按常规流程在采出的 mini-batch 上执行一步梯度更新，并将本次前向已经算出的各源经验损失直接回传给采样器，全程不触发任何额外前向传播或历史样本重评。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：K 个异构数据源与初始模型 θ₁"] --> B["折扣 UCB 采样器<br/>维护 O(K) EMA 损失与置信半径"]
    B --> C["随机批量采样与稳定器<br/>Double-EMA + 强制探索 + 高斯采样"]
    C -->|生成混合 mini-batch Bₜ| D["OGD 更新与遗憾联合调参<br/>按耦合步长 η 更新参数 θₜ₊₁"]
    D -->|回传瞬时 mini-batch 损失| B
    D -->|完成 T 步训练| E["输出：最差源鲁棒模型 θ_{T+1}"]
```

### 关键设计

**1. 折扣 UCB 采样器：无回放追踪缓慢变化的最差数据源**

在无历史重放的设定下，采样器每步只能看到被选中数据源的随机 mini-batch 损失，未选中数据源的历史观测会随着模型参数漂移而逐渐过时。如果采用传统 UCB 的等权平均，陈旧损失会拖慢对新最差源的响应；如果完全抛弃历史，单步 mini-batch 噪声又过大。为此，作者采用折扣 UCB（DUCB），用折扣因子 $\beta \in [0,1)$ 对历史观测做指数衰减，同时定义每个数据源的折扣有效样本量与归一化 EMA 损失估计：

$$\hat{\mu}_{t}^{k} := \frac{1}{N_{t}^{k}(\beta)}\sum_{\tau=1}^{t}\mathbbm{1}\{k_{\tau}=k\}\cdot\beta^{t-\tau}\hat{\mu}^{k}(\theta_{\tau};\mathcal{B}_{\tau}), \qquad N_{t}^{k}(\beta) := \sum_{\tau=1}^{t}\mathbbm{1}\{k_{\tau}=k\}\cdot\beta^{t-\tau}$$

前 $K$ 步轮询探索每个数据源一次，随后每步选择使「EMA 损失估计 + 乐观置信半径」最大的数据源，其中置信半径为 $r_{t-1}^{k} := 2C\sqrt{2\alpha\ln H(\beta)/N_{t-1}^{k}(\beta)}$，$H(\beta)=1/(1-\beta)$ 为有效视界。由于递推关系满足 $N_t^k(\beta) = \beta N_{t-1}^k(\beta) + \mathbbm{1}\{k_t=k\}$，只要某个数据源连续未被抽中，其有效样本量就会按 $\beta$ 衰减、置信半径随之膨胀，从而自动触发重新探索，感知该源损失是否因模型更新而恶化。相比 Exp3 依赖整条轨迹的累积奖励，DUCB 通过有效视界遗忘过期历史，在最差源发生翻转时能迅速切换采样重心。

**2. 随机批量采样与稳定器：避免大 batch 单源坍缩与早期噪声震荡**

理论版 DUCB 每步确定性地只挑一个数据源，在 LLM 后训练的大 batch 场景下，整批样本来自单一数据源容易引发灾难性遗忘或模式坍缩。作者在实现中提出采样版 DUCB（Sampling DUCB）：不再直接取确定性上界，而是为每个数据源叠加一个高斯扰动 $\phi_{t-1}^k \sim \mathcal{N}(2r_{t-1}^k, C^2/(2N_{t-1}^k(\beta)))$ 后再取最大值，从而自然诱导出一个非退化的类别采样分布 $p_t$，使同一个 mini-batch 可以按比例混合多个数据源的样本。由于 $p_t$ 没有闭式解，作者用 Gauss-Hermite 数值求积高效近似，并在附录 C.6 中证明采样版 DUCB 的强盗遗憾仅比确定性版本多出一个常数因子。

此外，为了克服 EMA 的滞后效应与训练初期小样本噪声，实现中引入了两项轻量稳定器：一是用 Double-EMA（$\mathrm{DEMA}(x) = 2\cdot\mathrm{EMA}(x) - \mathrm{EMA}(\mathrm{EMA}(x))$）替代单层 EMA 追踪损失或奖励趋势，在去噪的同时缩短相位延迟；二是在采样概率上加入指数衰减的强制均匀探索 $p_t^k \leftarrow (1-\beta^t)p_t^k + \beta^t/K$，保证早期平稳覆盖所有数据源，同时其额外遗憾至多为 $O(H(\beta))$，不改变主阶收敛率。

**3. OGD 更新与遗憾联合调参：平衡优化速度与采样环境非平稳性**

本文的一个关键洞察在于采样器与优化器的内生耦合：优化器学习率 $\eta$ 越大，参数更新越快，但在 Lipschitz 条件下各数据源损失的步间漂移也越剧烈，相当于给非平稳强盗制造了更大的总变差预算 $V = O(\eta T)$。作者将动态极小极大遗憾分解为（可带折扣 $\rho,\gamma$ 的）优化遗憾与动态强盗遗憾之和，并分别证明 OGD 的归一化优化遗憾上界为 $O(\eta^{-1}) + O(\eta T)$，而 DUCB 在 $\beta = 1 - \eta^{2/3}K^{-1/3}$ 下的归一化动态强盗遗憾上界为 $\tilde{O}(\eta^{1/3}K^{1/3}T)$，两者合并得到总遗憾上界：

$$\mathbb{E}\bigl[R^{\rho,\gamma}(\operatorname{DUCB-OGD}_{T})\bigr] \leq O\bigl(\eta^{-1}\bigr) + O\bigl(\eta T\bigr) + \tilde{O}\bigl(\eta^{\frac{1}{3}}K^{\frac{1}{3}}T\bigr)$$

如果按标准 OGD 习惯把学习率设为 $\eta = O(T^{-1/2})$，强盗遗憾会恶化到 $\tilde{O}(K^{1/3}T^{5/6})$。通过联合最小化右端三项，作者得出最优耦合配置为 $\eta = K^{-1/4}T^{-3/4}$ 与 $\beta = 1 - K^{-1/2}T^{-1/2}$，从而同时对无折扣（$\rho=\gamma=1$）和近期加权折扣（$\rho,\gamma \in [1-T^{-1},1]$）目标取得 $\tilde{O}(K^{1/4}T^{3/4})$ 的动态极小极大遗憾，且 EMA 加权迭代点 $\tilde{\theta}_T^\gamma$ 的最差源最优性间隙为 $\tilde{O}(K^{1/4}T^{-1/4})$。作者进一步结合 OGD 与慢变非平稳强盗的下界证明了无折扣场景下的匹配下界 $\tilde{\Omega}(K^{1/4}T^{3/4})$，说明该速率在无回放瞬时 mini-batch 反馈模型下已达到对数因子意义下的最优。

### 损失函数 / 训练策略
该框架统一涵盖三类主流 LLM 后训练目标，只需将数据源损失 $\ell(\theta, \cdot)$ 实例化为对应标量反馈：SFT 采用目标回复的负对数似然；DPO 采用 Bradley-Terry 偏好概率的负对数；GRPO 采用负奖励（即采样器直接追踪最低奖励数据源）。在工程实验中，为满足各源样本近似 i.i.d. 的理论假设，所有任务均采用单轮不重复的固定样本预算（SFT 32k、DPO 16k、GRPO-Reasoning 10k、GRPO-CommonsenseQA 6.4k），使用 AdamW 优化器配合 8-bit LoRA 与 bf16 混合精度，在 TRL 与 veRL 框架上以 $1\times 10^{-5}$ 至 $2\times 10^{-5}$ 的最大学习率完成训练，硬件为单张 80GB 或双张 40GB NVIDIA A100 GPU。

## 实验关键数据

### 主实验
主实验覆盖 SFT（Tulu-v2 的 Math 与 Orca 子集，评测 GSM8k 与 IFEval 最低准确率）、DPO（HelpSteer3 的 Code、Multilingual、Stem 三个子集，评测最低偏好准确率）以及 GRPO（Reasoning 包含 Arc/Countdown/Zebra 三源，CommonsenseQA 划分 4 个常识子源），以最差数据源准确率（Min）为主指标、平均准确率（Avg）为参考：

| 目标 | 数据集 | 模型 | 采样方法 | Min Acc (%) | Avg Acc (%) |
|------|--------|------|----------|-------------|-------------|
| SFT | Tulu-v2 → GSM8k + IFEval | Qwen2.5-7B (Base) | Uniform | 27.15 | 39.36 |
| SFT | Tulu-v2 → GSM8k + IFEval | Qwen2.5-7B (Base) | Exp3-style (DynamixSFT proxy) | 27.73 | 40.72 |
| SFT | Tulu-v2 → GSM8k + IFEval | Qwen2.5-7B (Base) | DUCB (本文) | **28.52** | 37.89 |
| SFT | Tulu-v2 → GSM8k + IFEval | Llama3.1-8B (Base) | Uniform | 22.07 | 25.98 |
| SFT | Tulu-v2 → GSM8k + IFEval | Llama3.1-8B (Base) | Exp3-style (DynamixSFT proxy) | 21.48 | 27.93 |
| SFT | Tulu-v2 → GSM8k + IFEval | Llama3.1-8B (Base) | DUCB (本文) | **24.22** | 25.29 |
| DPO | HelpSteer3 (3 sources) | Qwen2.5-3B (Instruct) | Uniform | 76.76 | 80.53 |
| DPO | HelpSteer3 (3 sources) | Qwen2.5-3B (Instruct) | AMA-R (需 K 个专家模型) | 78.19 | 79.45 |
| DPO | HelpSteer3 (3 sources) | Qwen2.5-3B (Instruct) | AMA-S (需 K 个专家模型) | **80.25** | 82.35 |
| DPO | HelpSteer3 (3 sources) | Qwen2.5-3B (Instruct) | DUCB (本文) | 79.33 | 81.59 |
| DPO | HelpSteer3 (3 sources) | Llama3.2-3B (Instruct) | Uniform | 73.79 | 81.06 |
| DPO | HelpSteer3 (3 sources) | Llama3.2-3B (Instruct) | AMA-R (需 K 个专家模型) | 74.22 | 78.00 |
| DPO | HelpSteer3 (3 sources) | Llama3.2-3B (Instruct) | AMA-S (需 K 个专家模型) | 77.37 | 80.48 |
| DPO | HelpSteer3 (3 sources) | Llama3.2-3B (Instruct) | DUCB (本文) | **77.42** | 81.88 |
| GRPO | Reasoning (3 sources) | Qwen2.5-1.5B (Instruct) | Uniform | 18.89 | 28.98 |
| GRPO | Reasoning (3 sources) | Qwen2.5-1.5B (Instruct) | Exp3-style (MT-GRPO proxy) | 20.91 | 28.78 |
| GRPO | Reasoning (3 sources) | Qwen2.5-1.5B (Instruct) | DUMP (SWUCB) | 19.45 | 29.70 |
| GRPO | Reasoning (3 sources) | Qwen2.5-1.5B (Instruct) | DUCB (本文) | **21.81** | 28.74 |
| GRPO | CommonsenseQA (4 sources) | GLM4-9B (Instruct) | Uniform | 77.91 | 84.08 |
| GRPO | CommonsenseQA (4 sources) | GLM4-9B (Instruct) | Exp3-style (MT-GRPO proxy) | 82.56 | 85.55 |
| GRPO | CommonsenseQA (4 sources) | GLM4-9B (Instruct) | DUMP (SWUCB) | 81.40 | 85.55 |
| GRPO | CommonsenseQA (4 sources) | GLM4-9B (Instruct) | DUCB (本文) | **84.88** | 87.74 |

### 消融实验
论文在附录中系统分析了训练计算开销、多种子稳定性以及不同采样信号（损失/奖励本身 vs 差值/优势）的影响。下表汇总了 HelpSteer3（Qwen2.5-3B-Instruct，同卡 A100，3 个随机种子）的开销与多种子稳定性对比，以及 Reasoning（Llama3.2-1B-Instruct）上的采样信号对比：

| 分析维度 | 配置 / 方法 | 关键指标 | 说明 |
|----------|-------------|----------|------|
| 训练开销 (DPO) | Uniform | 21.90 ± 1.29 s/step | 无额外开销 |
| 训练开销 (DPO) | AMA-R / AMA-S | 21.47 / 21.72 s/step | 未计入预先训练 K 个专家模型的成本 |
| 训练开销 (DPO) | Zang et al. (2025) | 21 + 0.36 × BufSize_t s/step | 解析估算，每步需 O(t) 历史样本重评 |
| 训练开销 (DPO) | DUCB (本文) | 21.94 ± 1.14 s/step | 仅维护 O(K) 标量状态，与 Uniform 持平 |
| 多种子稳定性 (DPO) | Uniform (3 seeds) | Min 76.76 ± 1.65% / Avg 80.53 ± 0.70% | 种子间方差较大 |
| 多种子稳定性 (DPO) | DUCB (3 seeds) | Min 79.33 ± 0.62% / Avg 81.59 ± 0.40% | 配对增益 +2.57 ± 1.04%，方差更低 |
| 采样信号 (GRPO) | Exp3 (Reward) | Min 11.13% / Avg 22.70% | 累积奖励更新，最差源切换滞后 |
| 采样信号 (GRPO) | Exp3 (Reward + Diff) | Min 11.01% / Avg 18.19% | 引入步间差值后反而削弱最差源表现 |
| 采样信号 (GRPO) | SWUCB / DUMP (Advantage) | Min 11.58% / Avg 23.88% | 基于 advantage 信号，不如直接追踪奖励 |
| 采样信号 (GRPO) | DUCB (Reward, 本文) | Min **15.40%** / Avg **25.07%** | 直接以最差源奖励为信号，提升最明显 |

### 关键发现
- **最差源鲁棒性跨任务、跨架构稳定领先**：在 6 组主实验设置中 DUCB 拿下 5 项最高 Min Acc；扩展到附录全部 12 组模型-任务组合（涵盖 Qwen2.5、Qwen3、Llama3、GLM4，0.5B 至 9B），DUCB 在绝大多数设置中取得最优或并列最优的最差源准确率，且在 SFT token 准确率与 DPO reward margin 等辅助指标上均无退化。
- **小模型收益更显著，固定配比难以跨家族迁移**：在 GRPO 的 Reasoning 与 CommonsenseQA 上，0.5B–3B 小模型对源间不均衡更敏感，DUCB 带来的 Min Acc 提升幅度更大；而在 DPO 上，静态 Fixed-Weight 采样在 Llama3.2-3B 上表现亮眼（Min 80.24%），但在 Qwen2.5-3B 上反而落后于 Uniform（75.00% vs 76.76%），说明静态配比无法自适应不同模型家族的非平稳难度演化。
- **采样信号必须与最差源目标一致**：对比实验表明，基于损失差值（Loss Difference）、奖励变化量（Reward + Difference）或 Advantage 的采样器虽然有时能拉高平均准确率，却无法稳定提升最差源准确率；直接以源级损失或奖励作为 DUCB 反馈信号，最契合极小极大鲁棒目标。
- **动态追踪明显快于伪遗憾方法**：在 Reasoning 任务的 Arc 与 Countdown 双源轨迹可视化（Fig. 1）中，当两个数据源的奖励排序发生交叉反转时，DUCB 迅速把采样权重切向新的最差源 Arc，而 Exp3 受历史累积值拖累，长时间停留在旧最差源 Countdown 上。

## 亮点与洞察
- **用优化器步长刻画内生非平稳性**：将采样器与优化器的耦合显式转化为慢变强盗的变差预算 $V = O(\eta T)$，并联合求解 $(\eta, \beta)$ 的最优缩放律，把看似独立的两个在线学习模块统一进同一套紧致遗憾分析中。
- **无回放与低侵入的工程设计**：采样版 DUCB 用高斯扰动加 Gauss-Hermite 数值求积把确定性单臂选择转化为混合 mini-batch 概率分布，仅需 $O(K)$ 标量状态即可直接插入 TRL 和 veRL，既避免了单源大 batch 坍缩，又把每步额外耗时压到与均匀采样统计不可分。
- **可迁移的通用插件思路**：只要多任务/多领域训练满足「各组存在可观测的瞬时标量损失或奖励、且组间难度随训练缓慢漂移」，都可以直接复用 DUCB-OGD 采样器，例如多语言指令微调、多场景代码生成或多工具 Agent RL 训练。

## 局限与展望
- **凸性假设与真实非凸优化的鸿沟**：理论定理假设各数据源期望损失 $\mu^k(\theta)$ 关于参数 $\theta$ 为凸函数，虽然附录用梯度范数与信号步间变化诊断了轨迹级慢变性，但严格的收敛保证尚不能覆盖真实 LLM 的非凸损失地形。
- **最差源与平均性能的权衡**：在 SFT 实验中，DUCB 虽显著提升最差源准确率，但平均准确率略低于 Uniform 或 Exp3 代理基线；当业务目标更看重整体均值而非短板兜底时，需要权衡是否采用纯极小极大目标。
- **实验规模与数据源数量仍较有限**：当前验证集中在 0.5B–9B 参数的纯文本模型、单轮预算与 $K=2\text{--}4$ 个数据源上；对于百亿级以上模型、多模态数据或 $K$ 达数十个细粒度领域时，$O(K^{1/4}T^{3/4})$ 中的 $K$ 依赖与 Gauss-Hermite 近似的可扩展性仍待验证。
- **缺乏组件级精细消融**：论文引入了 Sampling DUCB、Double-EMA 与强制探索三项工程稳定器，但未单独报告去掉其中某一项后的消融对比，难以量化各稳定器对最终鲁棒增益的具体贡献。

## 相关工作与启发
- **vs Zang et al. (2025)**：两者都以动态极小极大遗憾刻画演变中的最差源，但 Zang et al. 通过每步在不断增长的历史缓冲区上重评当前模型来换取 $\tilde{O}(K^{1/2}T^{1/2})$ 的更快遗憾率；本文放弃历史重放，仅用瞬时 mini-batch 反馈，以最优的 $\tilde{O}(K^{1/4}T^{3/4})$ 速率换取零额外前向传播与分布式训练库无缝兼容。
- **vs Zhang et al. (2023) / Soma et al. (2025)**：这两类经典随机 GDRO 工作基于静态伪遗憾（事后固定单一最差源）并给出时间平均解的 $\tilde{O}(K^{1/2}T^{1/2})$ 保证；本文用动态遗憾刻画每步瞬时最差源，并给出贴近深度学习后期 checkpoint 习惯的 EMA 加权解保证。
- **vs AutoMixAlign (Corrado et al., 2025) / DynamixSFT (Shin et al., 2025) / DUMP (Wang et al., 2025b)**：AutoMixAlign 需要预训练 $K$ 个专家模型计算超额损失，DynamixSFT 需要虚拟参数更新探测损失下降，DUMP 采用滑窗 UCB 配合 advantage 信号；DUCB-OGD 仅消费现有训练损失/奖励，无需专家模型或虚拟更新，并在多目标上展现出更稳健的最差源表现。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将无回放瞬时 mini-batch 反馈下的动态极小极大遗憾分析与 LLM 多源后训练优雅结合，上下界匹配紧致。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 SFT/DPO/GRPO 三大后训练范式、四大家族模型与开销/多种子分析，但缺少对工程稳定器的单独消融及更大 $K$ 场景验证。
- 写作质量: ⭐⭐⭐⭐⭐ 问题建模、定理证明脉络与工程实现细节清晰严谨，假设边界与局限交代坦诚。
- 价值: ⭐⭐⭐⭐☆ 算法极简、零额外前向开销且易于接入 TRL/veRL，对多源后训练中消除短板群体具有很强的实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Post-Training Leaves Behavioral Shadows on Unrelated Decisions](post-training_leaves_behavioral_shadows_on_unrelated_decisions.md)
- [\[ICLR 2027\] Post-Training at the Edge of Detectability: A Game-Theoretic Approach to Fine-Tuning](post-training_at_the_edge_of_detectability_a_game-theoretic_approach_to_fine-tun.md)
- [\[ACL 2025\] Robust Preference Optimization via Dynamic Target Margins](../../ACL2025/llm_alignment/robust_preference_optimization_via_dynamic_target_margins.md)
- [\[NeurIPS 2026\] Consolidating Rewarded Perturbations for LLM Post-Training](../../NeurIPS2026/llm_alignment/consolidating_rewarded_perturbations_for_llm_post_training.md)
- [\[NeurIPS 2025\] Trajectory Balance with Asynchrony: Decoupling Exploration and Learning for Fast, Scalable LLM Post-Training](../../NeurIPS2025/llm_alignment/trajectory_balance_with_asynchrony_decoupling_exploration_and_learning_for_fast_.md)

</div>

<!-- RELATED:END -->
