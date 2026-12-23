---
title: >-
  [论文解读] Efficient Best-of-N Policy Evaluation for Inference-Time Alignment
description: >-
  [ICLR 2027][LLM对齐][Best-of-N 采样] 本文提出仅依赖黑盒采样的 Best-of-N（BoN）双重稳健离线策略评估框架 BoN-DR 与带无害保证的采样预算选择规则，在不访问模型响应似然的情况下，实现了无偏、渐近高效的策略价值估计，并显著降低了奖励过度优化下的有害预算选择率。
tags:
  - "ICLR 2027"
  - "LLM对齐"
  - "Best-of-N 采样"
  - "推理时对齐"
  - "离线策略评估"
  - "双重稳健估计"
  - "奖励过度优化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_alignment/efficient_best-of-n_policy_evaluation_for_inference-time_alignment/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_alignment/efficient_best-of-n_policy_evaluation_for_inference-time_alignment/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Efficient Best-of-N Policy Evaluation for Inference-Time Alignment

**会议**: ICLR 2027  
**arXiv**: [2610.09250](https://arxiv.org/abs/2610.09250)  
**OpenReview**: [https://openreview.net/forum?id=S2wu8zXYWH](https://openreview.net/forum?id=S2wu8zXYWH)  
**代码**: [https://github.com/JSchweisthal/Efficient-BoN](https://github.com/JSchweisthal/Efficient-BoN)  
**领域**: 对齐/RLHF  
**关键词**: Best-of-N 采样, 推理时对齐, 离线策略评估, 双重稳健估计, 奖励过度优化  
**网页版**: [https://papernotes.org/ICLR2027/llm_alignment/efficient_best-of-n_policy_evaluation_for_inference-time_alignment/](https://papernotes.org/ICLR2027/llm_alignment/efficient_best-of-n_policy_evaluation_for_inference-time_alignment/)  

## 一句话总结
本文提出仅依赖黑盒采样的 Best-of-N（BoN）双重稳健离线策略评估框架 BoN-DR 与带无害保证的采样预算选择规则，在不访问模型响应似然的情况下，实现了无偏、渐近高效的策略价值估计，并显著降低了奖励过度优化下的有害预算选择率。

## 研究背景与动机
在推理时对齐（inference-time alignment）场景中，工程团队往往只能通过 API 采样访问前沿大语言模型，既无法修改权重，也拿不到完整回复的序列似然概率。Best-of-N（BoN）采样因此成为最主流的方案：对同一提示独立采样 $N$ 条候选回复，再由外部奖励模型或 LLM 裁判打分选出最高分输出。然而在真实部署前，实践者必须回答两个基础问题：一是给定离线日志数据（每个提示仅有一条参考模型回复及其真实下游反馈），某个 BoN 策略到底把真实下游价值提升了多少；二是采样预算 $N$ 应该选多大。

这两个问题在黑盒采样接口下同时陷入困境。一方面，标准的离线策略评估（OPE）方法——无论是逆概率加权（IPW）还是双重稳健估计（DR）——都依赖目标策略与行为策略的密度比 $\pi_N^s(a\mid x)/\pi_b(a\mid x)$，但在自由文本空间里完整序列的似然既不可观测又极其稀疏，直接估计密度比几乎不可行；而单纯依赖代理奖励模型的 Plug-in 估计一旦出现模型误设，就会产生无法修正的偏差。另一方面，采样预算 $N$ 并非越大越好：当打分函数只是真实下游目标的近似代理时，增大 $N$ 会把策略概率集中到行为模型极少生成的高分样本上，放大代理误差并诱发奖励过度优化（reward overoptimization）——在 GSM8K 上用 OASST-RM-2.1 打分时，代理分数随 $N$ 单调上升，但真实准确率反而先升后降。即便能无偏估计每个候选 $N$ 的价值，大预算下的有限样本方差依然很大，直接取估值最大值仍可能选出比原始参考模型更差的有害预算。

本文的切入点是利用 BoN 策略本身已知的顺序统计量结构：目标策略不是任意黑盒分布，而是对参考模型独立样本取最大分数诱导出的分布，因此密度比完全由该回复在参考模型分数分布中的相对秩概率决定，无需任何序列似然。**核心 idea：将 BoN 密度比重写为仅依赖分数秩概率的多项式函数，利用每条提示共享的一组辅助样本池构造有限样本无偏的 U 统计量双重稳健估计器 BoN-DR，再通过联合乘子自助法构建跨候选预算的同时下置信界，实现带渐近无害保证的安全预算选择。**

## 方法详解

### 整体框架
给定离线日志数据集 $\mathcal{D}=\{(x_i,a_i,y_i)\}_{i=1}^n$（行为策略为参考模型 $\pi_b$，每条提示仅观测到一条回复的真实反馈 $y_i$）、用于 BoN 排序的打分函数 $s(x,a)$ 以及独立拟合的奖励估计器 $\hat{\mu}(x,a)$，整个框架在不查询任何响应似然的前提下，完成从策略价值估计到安全预算选择的全流程。对每条提示 $x_i$，系统先从参考模型额外采样一组大小为 $M$ 的共享辅助样本池，所有候选预算 $N \in \mathcal{N}$ 复用同一批样本，先经分数秩重写与 U 统计量构造出每条样本的 BoN-DR 得分，再跨预算网格联合计算提升量的同时下置信界，最终输出安全且高价值的部署预算 $\hat{N}$。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["离线日志 (x_i, a_i, y_i)<br/>+ 共享辅助样本池 M 条"] --> B["分数秩概率重写<br/>无似然表达 BoN 密度比"]
    B --> C["共享样本池 U 统计量<br/>构造无偏 BoN-DR 估计"]
    C --> D["同时下置信界安全预算选择<br/>乘子自助法评估跨预算提升"]
    D -->|最大 LCB > 0| E["部署最优安全预算 N"]
    D -->|所有 LCB <= 0| F["回退参考模型 N = 1"]
```

### 关键设计

**1. 分数秩概率重写：无似然表达 BoN 密度比**

标准双重稳健估计器需要目标策略概率 $\pi_N^s(a\mid x)$ 以及密度比 $w_N^s(x,a)=\pi_N^s(a\mid x)/\pi_b(a\mid x)$，这两项在黑盒 API 接口下都无法读取。作者利用 BoN 的顺序统计量结构指出：一条回复 $a$ 在 $N$ 次独立采样中胜出的相对放大倍数，完全取决于参考模型重新采样时分数严格低于或不超过 $s(x,a)$ 的累积概率 $F_x^-(a)=\mathbb{P}_{A\sim\pi_b(\cdot\mid x)}(s(x,A)<s(x,a))$ 与 $F_x(a)=\mathbb{P}_{A\sim\pi_b(\cdot\mid x)}(s(x,A)\le s(x,a))$。在不同动作分数互异的条件下，BoN 密度比可以精确写为关于这两个一维秩概率的多项式 $g_N(u,v)=\sum_{\ell=0}^{N-1}u^{N-1-\ell}v^{\ell}$，进而将整条样本的双重稳健得分完全转化为只含参考模型期望与一维分数比较的形式：

$$\psi_N(z)=\mathbb{E}_{A'\sim\pi_b(\cdot\mid x)}\!\left[g_N\!\left(F_x(A'),F_x^-(A')\right)\hat{\mu}(x,A')\right]+g_N\!\left(F_x(a),F_x^-(a)\right)\bigl(y-\hat{\mu}(x,a)\bigr)$$

这一步把原本极高维、数值极不稳定的文本序列密度比估计，彻底降维成了一维有界指示变量的秩概率估计（且密度比天然受限于 $[0, N]$），同时将负责排序的打分函数 $s$ 与负责评估价值的奖励估计器 $\hat{\mu}$ 解耦。即便打分函数来自外部黑盒奖励模型或 LLM 裁判、其数值本身并未校准到真实奖励尺度，只要能对采样结果打分比较，就能驱动后续的无偏评估。

**2. 共享样本池 U 统计量：构造无偏 BoN-DR 估计**

如果直接把经验分布函数代回上述多项式 $g_N$，有限样本下的非线性变换会引入估计偏差；而为每个候选预算 $N$ 分别重复蒙特卡洛采样又会造成高昂的 LLM 推理开销。为此，作者对每条提示 $x_i$ 只从参考模型采样一次大小为 $M \ge N_{\max}-1$ 的辅助样本池 $\tilde{a}_{i1},\dots,\tilde{a}_{iM}$，与日志动作 $a_i$ 合并成 $M+1$ 条样本，并利用 U 统计量对所有子集取平均，一次性为全部候选预算构造无偏估计。

具体来说，对 Plug-in 项，算法计算从 $M+1$ 条样本中任取 $N$ 条时各唯一回复成为最高分胜者的组合比例，无需显式枚举子集即可通过排序计数 $E_{ig}, L_{ig}$ 在闭式内算出 $\hat{v}_{i,N}^{s,M+1}$；对纠偏项，算法固定日志回复 $a_i$，统计辅助池中分数严格小于和不超过 $s(x_i,a_i)$ 的样本数 $L_i, E_i$，对所有大小为 $N-1$ 的辅助子集平均竞争胜出概率，得到精确无偏的密度比估计：

$$\hat{w}_{i,N}^{s,M}(x_i,\bar{a}_i)=N\sum_{t=0}^{\min\{E_i-L_i,N-1\}}\frac{1}{t+1}\frac{\binom{E_i-L_i}{t}\binom{L_i}{N-1-t}}{\binom{M}{N-1}}$$

两者组合即得每条样本的共享池 BoN-DR 得分 $\psi_N^M(z_i,\tilde{a}_i)=\hat{v}_{i,N}^{s,M+1}+\hat{w}_{i,N}^{s,M}(y_i-\hat{\mu}(x_i,a_i))$。在理论上，作者证明了两个关键性质：第一，对任意有限池大小 $M \ge N-1$，BoN-DR 均严格无偏且满足 $\sqrt{n}$ 渐近正态性，**完全不要求奖励估计器 $\hat{\mu}$ 一致**，因此即便 $\hat{\mu}$ 严重误设，置信区间依然渐近有效；第二，当 $M \to \infty$ 且 $\hat{\mu}$ 在 $L_2$ 意义下一致时，BoN-DR 达到与已知精确密度比的 Oracle DR 估计器相同的半参数效率界，且对 $M$ 与 $n$ 的相对增长速率没有任何硬性要求（因为有限池只引入零均值蒙特卡洛方差，不引入一阶偏差）。此外，附录还展示了该框架可直接推广到 RLHF 常见的成对偏好奖励，用于估计 BoN 策略相对参考模型的成对胜率。

**3. 同时下置信界安全预算选择：乘子自助法评估跨预算提升**

有了各候选预算 $N \in \mathcal{N}$ 的无偏价值估计后，最直接的策略是价值最大化（Value Maximization），即选出 $\hat{V}_{\mathrm{DR}}^M(\pi_N^s)$ 最大的预算；它虽在候选网格上具有渐近一致性，但在有限样本下容易被大 $N$ 处的高方差估值误导，反而选出劣化性能的预算。为此，作者进一步提出安全改进（Safe Improvement）规则，直接围绕相对参考模型（$N=1$）的净提升量 $\Delta_N = V(\pi_N^s)-V(\pi_b)$ 构造估计量 $\hat{\Delta}_N^M = \frac{1}{n}\sum_{i=1}^n D_{i,N}^M$，其中 $D_{i,N}^M = \psi_N^M(z_i,\tilde{a}_i)-\psi_1^M(z_i,\tilde{a}_i)$。

由于所有候选预算复用了同一批日志样本与辅助样本池，且最终预算是在网格上自适应搜索出来的，逐点置信区间无法避免多重比较带来的假阳性。作者采用联合高斯乘子自助法（joint multiplier bootstrap），对每个样本引入共享的标准正态乘子 $\xi_i$，计算跨全部非平凡预算的最大标准化偏差统计量 $T_\Delta^{*,+}$ 及其条件 $(1-\alpha)$ 分位数 $\hat{c}_{1-\alpha}^{\Delta,+}$，从而构造同时下置信界：

$$\widehat{\mathrm{LCB}}_\Delta(N)=\hat{\Delta}_N^M-\hat{c}_{1-\alpha}^{\Delta,+}\frac{\hat{\tau}_{N,M}}{\sqrt{n}}, \quad N \in \mathcal{N}\setminus\{1\}$$

当且仅当存在候选预算的 $\widehat{\mathrm{LCB}}_\Delta(N)>0$ 时，规则才选择下置信界最大的 $N$，否则保守回退到参考模型 $N=1$。作者证明该规则同时满足渐近一致性与高概率无害保证 $\mathbb{P}(V(\pi_{\hat{N}_{\mathrm{LCB}}}^s)\ge V(\pi_b))\ge 1-\alpha-o(1)$：样本量增大时保守惩罚自然消失并收敛到网格最优预算，而在有限样本且存在奖励过度优化时能有效拦截有害的大预算选择。

## 实验关键数据

实验涵盖两大环境：（1）已知真实价值与最优预算的合成环境（$n=4{,}096$，300 次重复，16 个主动作与 8 个低质尾部动作，通过 $\gamma$ 独立控制打分函数误设、通过 $\delta$ 独立控制奖励估计器误设）；（2）真实 LLM 数学推理基准 GSM8K（3,500 条训练提示拟合三次样条校准的奖励估计器 $\hat{\mu}$，3,973 条验证提示用于离线评估与选参，1,319 条官方测试集评估最终选定策略；每条提示存储 512 条回复，每次重复仅揭示其中 1 条的真实 exact-match 奖励、其余 511 条构成辅助样本池），覆盖 Gemma-2-2B-IT、Llama-3.2-3B-Instruct、Qwen3.5-4B 三个参考模型与 OASST-RM-2.1-Pythia-1.4B、Skywork-Reward-V2-Qwen3-1.7B 两个外部奖励模型。

### 主实验

表 1 展示了 GSM8K 上在最大候选预算 $N=256$ 处各估计器的离线评估表现（500 次重复，$n=3{,}973$，名义 95% 逐点置信区间）。Plug-in 估计器在全部 6 组配置中覆盖率均为 0；BoN-DR 与 BoN-IPW 均接近无偏，但 BoN-DR 的 RMSE 与置信区间宽度大幅优于 BoN-IPW（BoN-IPW 区间宽度为 BoN-DR 的 1.7–5.5 倍）。

| 配置（奖励模型 / 参考模型） | 估计器 | Bias | RMSE | 95% CI 宽度 | 覆盖率 |
|---|---|---|---|---|---|
| OASST-RM-2.1 / Gemma-2-2B | Plug-in | 0.097 | 0.097 | 0.002 | 0.000 |
| OASST-RM-2.1 / Gemma-2-2B | BoN-IPW | 0.002 | 0.156 | 0.625 | 0.932 |
| OASST-RM-2.1 / Gemma-2-2B | BoN-DR | 0.008 | 0.102 | 0.364 | 0.902 |
| OASST-RM-2.1 / Llama-3.2-3B | Plug-in | 0.029 | 0.029 | 0.001 | 0.000 |
| OASST-RM-2.1 / Llama-3.2-3B | BoN-IPW | 0.005 | 0.179 | 0.703 | 0.934 |
| OASST-RM-2.1 / Llama-3.2-3B | BoN-DR | 0.003 | 0.079 | 0.280 | 0.880 |
| OASST-RM-2.1 / Qwen3.5-4B | Plug-in | 0.018 | 0.018 | 0.001 | 0.000 |
| OASST-RM-2.1 / Qwen3.5-4B | BoN-IPW | 0.008 | 0.187 | 0.726 | 0.942 |
| OASST-RM-2.1 / Qwen3.5-4B | BoN-DR | 0.003 | 0.058 | 0.225 | 0.854 |
| Skywork-Reward-V2 / Gemma-2-2B | Plug-in | 0.041 | 0.041 | 0.007 | 0.000 |
| Skywork-Reward-V2 / Gemma-2-2B | BoN-IPW | 0.004 | 0.172 | 0.704 | 0.954 |
| Skywork-Reward-V2 / Gemma-2-2B | BoN-DR | -0.003 | 0.064 | 0.252 | 0.892 |
| Skywork-Reward-V2 / Llama-3.2-3B | Plug-in | -0.013 | 0.013 | 0.002 | 0.000 |
| Skywork-Reward-V2 / Llama-3.2-3B | BoN-IPW | -0.010 | 0.198 | 0.737 | 0.922 |
| Skywork-Reward-V2 / Llama-3.2-3B | BoN-DR | -0.002 | 0.040 | 0.134 | 0.754 |
| Skywork-Reward-V2 / Qwen3.5-4B | Plug-in | 0.015 | 0.015 | 0.001 | 0.000 |
| Skywork-Reward-V2 / Qwen3.5-4B | BoN-IPW | 0.001 | 0.190 | 0.727 | 0.926 |
| Skywork-Reward-V2 / Qwen3.5-4B | BoN-DR | -0.002 | 0.048 | 0.168 | 0.776 |

表 2 对比了两种高难度奖励过度优化场景下的预算选择效果（$N_{\max}=256$）：合成环境存在内部最优预算 $N^\star=8$（$\gamma=0.65, \delta=0.6$），而 GSM8K 上 Qwen3.5-4B 配 OASST-RM-2.1 时参考模型本身已最优（$N^\star=1$，任何 $N>1$ 都会掉点）。

| 选择方法 | 合成环境 Gain | 合成环境 Harm | 合成 $\widetilde{N}$ | GSM8K Gain (pp) | GSM8K Harm | GSM8K $\widetilde{N}$ |
|---|---|---|---|---|---|---|
| Naive BoN ($N=256$) | -0.388 | 1.00 | 256 | -1.50 | 1.00 | 256 |
| Plug-in (Value-max) | -0.380 | 1.00 | 256 | -0.28 | 1.00 | 4 |
| BoN-IPW (Value-max) | 0.068 | 0.00 | 8 | -0.84 | 0.77 | 32 |
| BoN-IPW (Safe-improvement) | 0.062 | 0.00 | 4 | 0.00 | 0.01 | 1 |
| BoN-DR (Value-max) | 0.069 | 0.00 | 8 | -0.82 | 0.73 | 64 |
| BoN-DR (Safe-improvement) | 0.067 | 0.00 | 4 | -0.19 | 0.14 | 1 |
| Oracle 最优预算 | 0.071 | 0.00 | 8 | 0.00 | 0.00 | 1 |

### 消融实验

表 3 给出合成环境（$\gamma=0.65, \delta=0.4$）下针对不同采样预算 $N$ 的组件消融对比（Plug-in 仅保留插件项，BoN-IPW 仅保留重要性加权项，BoN-DR 为完整双重稳健估计器）。

| 预算 $N$ | 配置 | \|Bias\| | 95% CI 宽度 | 覆盖率 | 说明 |
|---|---|---|---|---|---|
| 8 | Plug-in | 0.049 | 0.003 | 0.000 | 仅插件项，误设偏差无法消除 |
| 8 | BoN-IPW | 0.002 | 0.097 | 0.940 | 仅加权项，无偏但区间宽度约为 DR 的 1.9 倍 |
| 8 | BoN-DR | 0.001 | 0.052 | 0.947 | 完整模型，偏差最低且最贴近 95% 名义覆盖率 |
| 256 | Plug-in | 0.369 | 0.004 | 0.000 | 大预算下误设偏差急剧放大 |
| 256 | BoN-IPW | 0.002 | 0.377 | 0.887 | 大预算下有效样本萎缩，覆盖率降至 0.887 |
| 256 | BoN-DR | 0.003 | 0.455 | 0.940 | 完整模型在大预算下仍保持 0.940 接近名义覆盖率 |

### 关键发现
- **双重稳健纠偏与方差缩减缺一不可**：即便在 GSM8K 上给 Plug-in 提供了基于同一打分函数校准的强奖励估计器（或独立的 Embedding LightGBM / TF-IDF 逻辑回归模型），其 95% 置信区间覆盖率从 $N=4$ 起仍全部跌至 0；而仅靠 BoN-IPW 虽然无偏，但在 $N=256$ 时区间宽度高达 BoN-DR 的 1.7–5.5 倍，导致在 Skywork 等对齐良好的奖励模型下安全选择规则过度保守（如 Gemma-2-2B 上 IPW 安全选择仅获 +16.17 pp 增益，而 DR 达 +20.57 pp）。
- **辅助样本池大小 $M$ 的效率收敛**：在奖励估计器正确设定（$\delta=0, N=256$）的合成实验中，BoN-DR 相对无穷大样本池的方差比随 $M$ 从 256 增至 4,096 时由 1.335 降至 1.019，逼近半参数效率下界；而在相同 $M=256$ 下，BoN-IPW 的方差最高超出效率界 4.9 倍。
- **大预算重叠度退化与安全选择的边界**：GSM8K 的重叠度诊断显示，有效样本量从 $N=1$ 时的 3,973 骤降至 $N=256$ 时的约 25 和 $N=512$ 时的约 10（仅 0.5% 提示获得非零权重）。这解释了为何 BoN-DR 在 $N=256$ 时出现轻微欠覆盖（Skywork + Llama 上覆盖率为 0.754），以及在 Qwen3.5-4B / OASST 上仍残留 14% 的有害选择率（远低于 Value-max 的 73% 和 Naive BoN 的 100%，但网格扩至 $N_{\max}=512$ 时残留有害率会翻倍至 33%）。

## 亮点与洞察
- **用顺序统计量绕过黑盒文本似然**：这篇论文最让人“啊哈”的地方在于发现 BoN 策略的密度比不需要任何 token 级概率，只需靠相对分数秩 $F_x(a)$ 与 $F_x^-(a)$ 的多项式 $g_N$ 即可精确表达。这把原本无解的自由文本高维密度比问题降维成了简单的一维比较事件。
- **U 统计量共享样本池实现“一池多用”**：通过组合数闭式表达 U 统计量，单次为每条提示采样的 $M$ 条辅助回复可以同时服务于 Plug-in 项、密度比纠偏项以及整个候选预算网格 $\mathcal{N}$，既避免了直接代入经验 CDF 产生的有限样本偏差，又把昂贵的黑盒 LLM 采样开销摊薄到了所有候选 $N$ 上。
- **把“排序能力”与“价值估计”显式解耦**：实验清晰揭示了一个容易被忽视的事实——Skywork-Reward-V2 能很好地排序回复，但拿它直接做 Plug-in 价值估计仍然严重有偏。BoN-DR 通过独立的纠偏项把真实日志反馈引入评估，这一思路可直接迁移到其他基于重排序的黑盒推理时扩展方法（如自一致性加权、多数投票或工具调用筛选）的离线评测中。

## 局限与展望
- **依赖同分布日志与大预算重叠度衰减**：方法需要收集来自同一参考模型 $\pi_b$ 且带有真实下游奖励的离线日志数据；当候选预算 $N$ 很大（如 $N \ge 256$ 或 $512$）时，绝大多数日志样本在辅助池中无法胜出，有效样本量急剧萎缩，导致 BoN-DR 在有限样本下出现欠覆盖和一定比例的残留有害选择。
- **全局统一预算与离线采样开销**：当前选择规则为所有提示选定单一全局预算 $N$，未针对不同难度的提示做自适应预算分配；同时，每条提示需额外生成 $M \ge N_{\max}-1$ 条辅助样本，在闭源高价 API 上仍会带来不可忽视的离线评估成本。
- **改进方向**：未来可利用本文构造的逐提示 BoN-DR 得分学习条件化的提示级预算分配策略（prompt-specific budget），并探索面向大 $N$ 极弱重叠场景的有限样本置信序列（confidence sequences）或截断/平滑 BoN 变体，以消除大预算处的欠覆盖问题。

## 相关工作与启发
- **vs Khalaf et al. (2025)（基于真值奖励调优 BoN 预算）**: 他们同样在无似然设定下寻找避免奖励黑客的最优 $N$，但要求获取每条采样候选回复的真实下游奖励且不提供不确定性量化；本文只需每条提示观测一条日志反馈，并给出带同时置信界与无害保证的离线评估和选参机制。
- **vs 经典 OPE（Dudik et al., 2011; Thomas et al., 2015a/b）**: 经典 DR 与高置信度安全策略改进均假设行为策略与目标策略的动作概率已知或可显式计算，无法直接用于黑盒 LLM 文本生成；本文借助 BoN 自身的顺序统计量结构补齐了黑盒密度比估计这一缺失环节。
- **vs 修改打分或策略的防过度优化方法（Coste et al., 2024; Jinnai et al., 2025; Huang et al., 2025）**: 这些工作通过奖励模型集成、KL 正则化或软 BoN 改变推理时的生成机制；本文保持标准 BoN 不变，从离线评估与安全预算选择的互补视角切入，且两者可以正交结合。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将 BoN 顺序统计量、U 统计量共享样本池与同时乘子自助法有机结合，首次系统解决黑盒采样下的 BoN 离线策略评估与安全选参问题。
- 实验充分度: ⭐⭐⭐⭐☆ 合成控制实验与 GSM8K 多模型实测设计严谨，覆盖效率界、重叠度诊断、独立奖励估计器与全部选参配置，若能补充开放式人类偏好数据集实测将更具说服力。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义清晰，理论推导与直觉解释衔接自然，对大预算欠覆盖等局限诚实透明。
- 价值: ⭐⭐⭐⭐⭐ 直接切中 API-only 大模型部署推理时对齐的工程痛点，提供可落地、有统计保证且开源的评估与选参工具。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Inference-time Alignment in Continuous Space](../../NeurIPS2025/llm_alignment/inference-time_alignment_in_continuous_space.md)
- [\[ICML 2026\] Reward Shaping for (Inference-Time) Alignment: A Stackelberg Game Perspective](../../ICML2026/llm_alignment/reward_shaping_for_inference-time_alignment_a_stackelberg_game_perspective.md)
- [\[ACL 2026\] To Intervene or Not: Guiding Inference-time Alignment with Probabilistic Model Blending](../../ACL2026/llm_alignment/to_intervene_or_not_guiding_inference-time_alignment_with_probabilistic_model_bl.md)
- [\[AAAI 2026\] W2S-AlignTree: Weak-to-Strong Inference-Time Alignment for Large Language Models via Monte Carlo Tree Search](../../AAAI2026/llm_alignment/w2s-aligntree_weak-to-strong_inference-time_alignment_for_large_language_models_.md)
- [\[ICLR 2027\] Weak-to-Strong On-Policy Distillation](weak-to-strong_on-policy_distillation.md)

</div>

<!-- RELATED:END -->
