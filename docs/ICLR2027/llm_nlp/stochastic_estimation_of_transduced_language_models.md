---
title: >-
  [论文解读] Stochastic Estimation of Transduced Language Models
description: >-
  [ICLR 2027][LLM 其他][转换语言模型] 本文用带 Horvitz–Thompson 重加权的自适应预算无放回采样（SWOR）替换转换语言模型（TLM）束求和中的确定性阈值剪枝，在理论上证明了目标前缀概率估计的无偏性与几乎必然停机性，在 WikiText-2 文本与 DNA 到氨基酸转换任务上显著改善了计算-方差前沿并将长序列计算时间压缩数个数量级。
tags:
  - "ICLR 2027"
  - "LLM 其他"
  - "转换语言模型"
  - "无偏估计"
  - "无放回采样"
  - "束求和"
  - "序贯蒙特卡洛"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_nlp/stochastic_estimation_of_transduced_language_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_nlp/stochastic_estimation_of_transduced_language_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Stochastic Estimation of Transduced Language Models

**会议**: ICLR 2027  
**arXiv**: [2608.27428](https://arxiv.org/abs/2608.27428)  
**OpenReview**: [https://openreview.net/forum?id=NFRnhbCokv](https://openreview.net/forum?id=NFRnhbCokv)  
**领域**: LLM 其他  
**关键词**: 转换语言模型, 无偏估计, 无放回采样, 束求和, 序贯蒙特卡洛  
**网页版**: [https://papernotes.org/ICLR2027/llm_nlp/stochastic_estimation_of_transduced_language_models/](https://papernotes.org/ICLR2027/llm_nlp/stochastic_estimation_of_transduced_language_models/)  

## 一句话总结
本文用带 Horvitz–Thompson 重加权的自适应预算无放回采样（SWOR）替换转换语言模型（TLM）束求和中的确定性阈值剪枝，在理论上证明了目标前缀概率估计的无偏性与几乎必然停机性，在 WikiText-2 文本与 DNA 到氨基酸转换任务上显著改善了计算-方差前沿并将长序列计算时间压缩数个数量级。

## 研究背景与动机
预训练语言模型定义在源字母表（如子词、字节或 DNA 碱基）的字符串分布上，但下游应用往往需要经过确定性变换后的目标字符串分布（例如心理语言学阅读时间预测所需的 Penn Treebank 词级惊异度，或由 DNA 语言模型诱导出的氨基酸序列模型）。Snæbjarnarson 等人（2026）将这一「字符串失配」问题形式化为转换语言模型（Transduced Language Model, TLM），通过将预训练源语言模型与函数式有限状态转换器（FST）复合，无需重新训练即可定义目标语言模型。要获得目标模型的下一个符号概率，核心在于计算目标前缀概率，即对原像集（precover，所有经转换器映射后以该目标前缀开头的源字符串集合）上的源模型概率求和。然而这一原像集往往是指数级庞大甚至无限的。

现有做法利用商-余数分解（quotient–remainder decomposition）与广度优先的束求和（beam summing）算法来枚举源前缀，并在每步扩展后施加确定性阈值剪枝 $\text{prune}_\tau$（仅保留至少占池中总权重 $1-\tau$ 的最重前缀）以控制计算开销。这种做法面临两个根本矛盾：第一，确定性丢弃低权重前缀只能给出目标前缀概率的一个下界，当质量分散在大量权重相近的源前缀上时，剪枝损失的总概率质量完全未知且无法通过对比不同阈值下的归一化分布来量化；第二，在高熵源模型或分支因子较大的转换（如 DNA 密码子到氨基酸的映射）上，想要保留足够质量必须追踪指数增长的前缀集合，导致阈值剪枝束求和在很短的目标长度上就会超时，并且当商-余数分解无限时算法甚至无法保证停机。

本文的切入点在于发现确定性阈值剪枝是原束求和框架中唯一引入近似误差的步骤。既然束求和的广度优先展开与商-余数累加本身是精确的，只需将「丢弃尾部」替换为「随机保留并按包含概率倒数重加权」，即可把不可知的剪枝偏差转化为可度量、可随计算量收敛的采样方差。**核心 idea：在束求和的每步源前缀扩展后，以带 Horvitz–Thompson 重加权的无放回采样（SWOR）替换确定性阈值剪枝，并利用当前已累计概率质量自适应缩减保留粒子数及结合俄罗斯轮盘赌机制，在严格保持目标前缀概率无偏估计的同时保证算法几乎必然停机。**

## 方法详解

### 整体框架
本文方法沿用束求和（`beam_summing`）按目标前缀长度逐位递归的骨架，用两个即插即用的随机剪枝算子 `swor` 与 `swor_adaptive` 替换原有的确定性剪枝 $\text{prune}_\tau$。对于目标字符串 $\boldsymbol{y}$，第 $t$ 步递归接收前一步返回的商集合（作为初始粒子池，每个粒子为带权源前缀）和余数集合（经成员谓词重新校验后直接计入当前累计量 $A$）。在池非空的循环中，算法用有限状态转换器的三个谓词对池内粒子进行商-余数分类并累加贡献，对非圆柱粒子沿活跃（live）源符号做全子节点扩展，最后调用无放回随机剪枝算子抽取不重复的幸存粒子并重加权，直至池清空并输出当前位置的无偏前缀概率估计 $\hat{Z}_t$。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["目标前缀 y_<=t 与前一步<br/>商集合 Q_{t-1}、余数集合 R_{t-1}"] --> B["商-余数累加与活跃全扩展<br/>圆柱入 Q、成员入 R 并累加 A<br/>非圆柱沿活跃符号扩展子池"]
    B --> C["自适应预算与俄罗斯轮盘赌<br/>按 A_eps,t 与池重 W 算目标数 m<br/>m=0 时按概率 mu 决定停机或留 1 粒子"]
    C -->|池空则停机| E["输出无偏估计 Z_hat_t = A<br/>及 (Q_t, R_t) 供下一步递归"]
    C -->|保留 m >= 1 个粒子| D["基于 PPS 的无放回采样与重加权<br/>固定确定集 + 系统采样抽 m 个不重复子粒子<br/>施加 Horvitz-Thompson 权重 w/pi"]
    D --> B
```

### 关键设计

**1. 商-余数累加与活跃全扩展：保留精确分解与 Rao–Blackwell 化降方差**

直接用标准序贯蒙特卡洛（SMC）对原像集采样时，每个粒子每次只随机采样一个后继符号甚至随机采样停止符 `eos`，不仅容易把大量算力浪费在重复粒子上，还会在停止决策处引入额外方差。本文完整保留了束求和的两大高效机制：首先通过有限状态转换器的惰性确定化计算三个谓词——`is_cylinder`（所有扩展均覆盖目标前缀）、`is_member`（当前输出已覆盖目标前缀）和 `is_live`（存在某个扩展能覆盖目标前缀）。凡是满足 `is_cylinder` 的粒子直接将其全部权重计入商集合和当前累计量 $A$ 并停止扩展；非圆柱但满足 `is_member` 的粒子则直接把乘以源模型停止概率后的质量计入余数集合和 $A$，这种对停止分支的解析边缘化（Rao–Blackwellization）避免了随机采样 `eos` 带来的高方差。

在此基础上，算法对每个非圆柱粒子沿扭曲函数 $\psi$（默认取 $\psi = \text{is\_live}$）为正的所有源符号做全子节点扩展，形成候选子池，而非像 `smc_rb` 那样只为每个粒子抽样单个活跃子节点。这样一方面完全避开了不可能覆盖目标的死分支，另一方面把所有活跃分支同时暴露给后续的无放回剪枝阶段，使重权重分支不会因随机抽样被遗漏或重复复制。

**2. 自适应预算与俄罗斯轮盘赌：随累计质量动态收缩粒子池并保证几乎必然停机**

固定上限 $M$ 的随机剪枝面临两个实际问题：其一，当当前位置已经累计了绝大部分概率质量、池中剩余的活跃质量占比极小时，继续维持 $M$ 个粒子会造成明显的算力浪费；其二，当商-余数分解本身包含无限条长路径（例如单状态转换器中空输出自环与有效输出边并存）时，若每步子节点数不超过 $M$，固定预算的剪枝不会丢弃任何粒子，导致算法陷入无限循环。

为此，作者提出自适应预算剪枝 `swor_adaptive`，利用当前已累计的估计值 $A$ 和候选子池的总扭曲权重 $W$ 动态设定每步保留的粒子数。具体而言，为防止 $A$ 长期为零导致预算无法收缩，算法在位置 $t$ 引入下界保护后的有效累计值 $A_{\epsilon,t} = \max\{A, \epsilon \hat{Z}_{t-1}\}$（其中 $\hat{Z}_0=1, \epsilon>0$），并按比例尺度 $c = \frac{M}{\rho(A_{\epsilon,t} + W)}$ 计算截断期望粒子数 $\mu$ 与取整后的保留数 $m$：

$$\mu = \sum_{i=1}^{N} \min\!\left(1,\, \frac{M\, w^{(i)}\psi(\boldsymbol{x}^{(i)})}{\rho\,(A_{\epsilon,t} + W)}\right), \qquad m = \min\!\left(M,\, \left\lfloor \mu + \tfrac{1}{2} \right\rfloor\right)$$

其中超参数 $\rho \in (0, 1]$ 控制收缩激进程度（$\rho \to 0$ 时退化为固定预算 $M$）。随着 $A$ 不断增长且子池剩余质量 $W$ 衰减，单粒子阈值 $1/c$ 相对抬高，预算 $m$ 自动单调下降。当池中剩余质量不足半个粒子（即 $\mu < \frac{1}{2}$ 从而 $m=0$）时，直接清空池会丢失正质量并破坏无偏性；算法因此执行一次俄罗斯轮盘赌（Russian roulette）：以概率 $\mu$ 存活（将预算置为 $m=1$ 且把所有粒子权重除以 $\mu$），以概率 $1-\mu$ 直接清空池并停机。由于源语言模型是紧的（仅在有限长字符串上分配质量），深层残余质量的期望趋于零，从而保证 $\Pr[m_n > 0] \to 0$ 且每轮停机概率至少为 $1/2$，最终证明整个递归运行以概率 1 停机（Proposition 3.4）。对于固定 $M$ 的算法（如 `beam_swor` 与 SMC 基线），附录还提供了基于参考权重 $w_0$ 的尾轮盘赌装饰器以统一保证停机。

**3. 基于 PPS 的无放回采样与重加权：局部期望守恒导出全局无偏估计**

当候选子池中正权重粒子数超过目标预算 $m$ 时，算法执行不放回采样（SWOR）而非有放回的多项式重采样，避免高权重粒子反复占据多个槽位导致粒子退化。具体包含两步：首先运行 `pps`（按规模比例分配包含概率）迭代求解每个粒子的包含概率 $\pi_i = \min(1, c'\,w^{(i)}\psi(\boldsymbol{x}^{(i)}))$，使得 $\sum_i \pi_i = m$。所有包含概率达到 1 的重粒子被锁定进「确定集」（certainty set）并以原权重必然保留，其余粒子按剩余预算重新分配比例概率；随后通过复杂度为 $\mathcal{O}(N)$ 的系统采样（systematic sampling，即随机排列后按单一均匀随机数 $u \sim \text{Uniform}(0,1)$ 以步长 1 截取累积包含概率区间）精确抽取大小恰好为 $m$ 的不重复子集 $\mathcal{S}$。

每个被选中的幸存粒子均施加 Horvitz–Thompson 重加权，将其权重更新为 $w^{(i)} / \pi_i$。这种局部修正保证了任意固定输入池经剪枝后，每个源前缀上的期望权重严格等于剪枝前的权重（$\mathbb{E}[w_{\widetilde{\mathcal{P}}}(\boldsymbol{x})] = w_{\mathcal{P}'}(\boldsymbol{x})$）。由于非确定集幸存粒子均获得相同的重加权值 $1/c'$（在未扭曲情形下），每次抽样甚至在单次实现上都能精确保持池总权重不变。作者通过目标长度与步内迭代的嵌套归纳法（Lemma 3.2 与 Theorem 3.3）证明：只要每次局部剪枝满足期望权重守恒且运行几乎必然停机，最终累加出的目标前缀概率估计 $\hat{Z}_{|\boldsymbol{y}|}$ 严格无偏，即 $\mathbb{E}[\hat{Z}_{|\boldsymbol{y}|}] = \overrightarrow{p_{\mathcal{Y}}}(\boldsymbol{y})$。

## 实验关键数据

### 主实验
作者在三个典型转换设定上评估了四种无偏估计器（`smc_simple`、`smc_rb`、`beam_swor`、`beam_swor_adaptive`）以及先前的确定性阈值剪枝基线（`beam_summing` + $\text{prune}_\tau$）：（1）WikiText-2 十段文本上的字节到 Penn Treebank 词转换（$p_{\mathsf{bigram}} \circ \texttt{f}_{\mathrm{ptb}}$，可通过加权自动机前向-后向精确计算真值，以及 $p_{\mathsf{gpt2}} \circ \texttt{f}_{\mathrm{ptb}}$ 使用 GPT-2-large）；（2）DNA 到氨基酸转换（$p_{\mathsf{bigram}} \circ \texttt{f}_{\mathrm{dna2aa}}$ 与人类 DNA GPT-2 模型 $p_{\mathsf{dna}}$）；（3）MECO 眼动语料上的心理语言学阅读时间预测复现（GPT-2-small + PTB 词转换器）。

**不同无偏估计器的跨种子对数概率估计标准差（Table 2，单位：nats，越低越好）**

| 算法 | 剪枝 / 重采样机制 | $p_{\mathsf{bigram}} \circ \texttt{f}_{\mathrm{ptb}}$（10段总和） | $p_{\mathsf{gpt2}} \circ \texttt{f}_{\mathrm{ptb}}$（第1段） | $p_{\mathsf{bigram}} \circ \texttt{f}_{\mathrm{dna2aa}}$ |
|------|-------------------|--------------------------------------|-----------------------------------|---------------------------------------|
| `smc_simple` | ESS 门控多项式重采样（采样 `eos`） | 9.78 | —（仅跑完 120/850 字节） | 0.111 |
| `smc_rb` | ESS 门控多项式重采样（边缘化 `eos`） | 7.86 | 3.23 | 0.107 |
| `beam_swor` | 全扩展 + 固定预算 $M$ SWOR | **0.170** | 0.395 | **0.062** |
| `beam_swor_adaptive` ($\rho=0.1$) | 全扩展 + 自适应预算 SWOR | 0.200 | **0.199** | **0.062** |

*注：8 组随机种子；三列最大粒子数 $M$ 分别为 2000、200、256（`beam_swor_adaptive` 在 bigram 列使用名义 $M=8000$，平均活跃粒子数仅 251）。*

**GPT-2-large 在 WikiText-2 十段文本上的语料级对数前缀概率与耗时对比（Table 4 & §4.1–4.2）**

| 方法 | 语料总对数概率（nats） | 与 `beam_swor_adaptive` 差值 $\Delta$ | 单次运行墙钟时间（秒） | 说明 |
|------|------------------------|---------------------------------------|------------------------|------|
| `beam_summing` ($\tau=10^{-3}$) | -5410.04 | -33.45 | 1224 | 确定性下界，每段均低估（0.24 至 7.70 nats） |
| `beam_swor_adaptive` ($M=200, \rho=0.1$) | — | — | **772** | 比 $\tau=10^{-3}$ 阈值剪枝更快且无偏 |
| `beam_swor_adaptive` ($M=800, \rho=0.1$) | **-5376.60** | 0.00 | 1879 | 32 种子汇总估计为 -5376.7，段间标准差仅 0.12–1.38 nats |

在 MECO 眼动语料（$n=33,472$ 条观测，12 折留一试次交叉验证）上，用 `swor_adaptive`（$\rho=0.1, M=8000$, 10 种子平均）替换原论文的 $\text{prune}_\tau$（$\tau=5\times 10^{-3}$）后，整个语料的估计惊异度大幅下降了 **106 nats**（经刀切法偏差校正后约 107 nats），说明阈值剪枝确实丢失了可观的绝对概率质量；但纳入广义加性混合模型（GAMM）后的留一法对数似然增量 $\Delta\mathrm{LL}$（单位 $10^{-3}$ nats）几乎一致（首次注视时长 $0.76^{**}$ vs $0.81^{**}$，凝视时长 $2.05^{***}$ vs $2.13^{***}$，总阅读时间 $3.26^{***}$ vs $3.24^{***}$），双侧单边符号翻转检验均无显著差异（$p \ge 0.068$），从而验证了原心理语言学结论对剪枝偏差具有稳健性。

### 消融实验
作者在十段 WikiText-2 bigram 语料（8 种子）上系统消融了 `beam_swor_adaptive` 的预算收缩系数 $\rho$，并与固定预算 `beam_swor`（$M=2000$）以及 `smc_rb` 的 ESS 重采样阈值 $\eta$ 进行了对比（Appendix C & §4.2）：

| 配置 | 语料 $\log\hat{Z}$ 跨种子标准差（nats） | 单种子 CPU 时间（秒） | 说明 |
|------|----------------------------------------|-----------------------|------|
| `beam_swor`（固定 $M=2000$） | 0.170 | 3432 | 固定预算基线，全过程维持高粒子数 |
| `beam_swor_adaptive` ($M=8000, \rho=0.02$) | **0.073** | 1551 | $\rho$ 越小保留粒子越多，方差最低且仍比固定 $M$ 快 2.2 倍 |
| `beam_swor_adaptive` ($M=8000, \rho=0.1$, 默认) | 0.200（149 种子为 0.163） | **623** | 达到与固定 `beam_swor` 相当精度，CPU 时间减少 **5.5 倍** |
| `beam_swor_adaptive` ($M=8000, \rho=1.0$) | 0.711 | 349 | 收缩过于激进导致方差上升 |
| `beam_swor_adaptive` ($M=2000, \rho=0.1$) | 0.632 | — | 较小 $M$ 下默认 $\rho=0.1$ 仍稳健 |
| `beam_swor_adaptive` ($M=2000, \rho=1.0$) | 5.283 | — | 平均活跃粒子数仅剩 18，多数单次运行低估数个 nats |
| `smc_rb` ($M=2000, \eta=0.25 / 0.5 / 0.75$) | 5.1 / 7.86 / 9.8 | — | 更高 $\eta$ 触发更频繁有放回重采样，方差显著恶化；$\eta=0$ 时全部 8 种子至少有一段归零 |

### 关键发现
- **全子节点扩展 + 无放回采样是降方差的主力**：从 `smc_simple` 到 `smc_rb`（仅边缘化 `eos`）在 bigram 语料上仅将标准差从 9.78 降至 7.86 nats；而从 `smc_rb` 到 `beam_swor`（改为全活跃子节点扩展 + SWOR 剪枝）则将标准差骤降至 0.170 nats（降幅超 46 倍，相较 `smc_simple` 降低 57 倍）。
- **自适应预算在相同精度下大幅提速**：在 bigram 语料上，当标准差匹配（0.36 vs 0.35 nats）时，`beam_swor_adaptive` 比固定预算 `beam_swor` 快 4 倍（346 秒 vs 1390 秒）且平均活跃粒子数更少（153 vs 789）；在匹配运行时间下，标准差降低近 3 倍（0.36 vs 0.98 nats）。
- **高熵多对一映射下实现数量级扩展**：在 DNA 到氨基酸转换中，每个氨基酸对应多个高概率密码子，原像集随长度指数爆炸。阈值剪枝束求和（$\tau=10^{-3}$）在目标位置 **13** 即超过 5 分钟时限，而 `beam_swor_adaptive`（$\rho=0.1, M=256$）仅用约 **5 秒**便计算到位置 **200**，且运行时间随目标长度近似线性增长。
- **对数聚合顺序不可颠倒**：论文特别强调多随机种子聚合时必须先对无偏概率估计 $\hat{Z}_s$ 求均值再取对数 $\log(\frac{1}{S}\sum_s \hat{Z}_s)$，而非先取对数再平均（否则受 Jensen 不等式影响会引入向下的系统性偏差）。

## 亮点与洞察
- **极简的即插即用无偏化改造**：不改动原束求和的商-余数递归结构与惰性确定化谓词，仅把局部剪枝算子替换为 PPS + 系统采样 + Horvitz–Thompson 重加权，就通过局部期望守恒严格推出了跨目标位置、跨无限步源扩展的全局无偏性定理。
- **以「已累计质量」驱动自适应预算与停机保证的统一设计**：把当前位置已回收的精确质量 $A$ 引入单粒子阈值 $1/c = \rho(A_{\epsilon,t}+W)/M$，一举两得——在质量回收后期自动释放算力，同时自然触发俄罗斯轮盘赌使原本可能死循环的无限商-余数展开以概率 1 停机。
- **量化确定性剪枝的不可见误差**：在以往神经语言模型束搜索/束求和中，确定性剪枝丢弃了多少概率质量往往是一笔糊涂账；本文提供了一个低方差无偏参照，可直接通过均值差量化下游任务（如心理语言学惊异度分析）受剪枝偏差影响的真实幅度。
- **可迁移的思路**：任何需要在树/图状态空间上对前缀分支进行广度优先求和且存在指数级分支爆炸的推断任务（如约束解码的配分函数估计、跨词表对齐的概率边缘化、字节级到词级模型转换），都可以直接复用「活跃全扩展 + 自适应预算 SWOR」来替代标准束搜索或有放回 SMC。

## 局限与展望
- **扭曲函数（twist）仍仅使用无前瞻信息的 `is_live`**：作者指出，虽然框架支持任意正扭曲函数 $\psi$，但实验全部采用 `is_live`，它只能判断分支是否「有活路」，无法预估前方还剩多少覆盖质量（即最优扭曲 $\psi^*$）。因此早期看似权重很高的分支可能在后续步骤突然枯竭，成为采样方差的主要来源；未来可结合轻量级学习型前瞻启发式（类似 twisted SMC）进一步压缩方差。
- **单次运行估计比率与取对数仍存在有限样本偏差**：虽然 $\hat{Z}_t$ 本身无偏，但实际计算条件下一个符号概率 $\hat{Z}_t / \hat{Z}_{t-1}$ 或惊异度 $-\log \hat{Z}_t$ 时，非线性变换（比值与对数）会在有限种子数下引入微小偏差（作者在附录 F 中用刀切法测得 MECO 语料上约为 1.55 nats），在极低预算 $M$ 下仍可能出现单次估计归零（failed run）的情况。
- **大词表下的全活跃子节点扩展开销**：全子节点扩展要求枚举源字母表中所有满足 `is_live` 的符号，在字节级（256）或 DNA（4）源模型上开销可控，但若源语言模型采用数十万规模的现代 BPE 子词词表，每步对所有存活粒子做全词表活跃过滤与排序的常数开销仍需工程优化或与候选截断策略结合。

## 相关工作与启发
- **vs Snæbjarnarson et al. (2026)（TLM 束求和）**: 原作提出商-余数分解与基于 $\text{prune}_\tau$ 的束求和算法，但只能给出误差未知的概率下界且无法保证无限分解停机；本文完整保留其分解与谓词接口，仅将确定性剪枝替换为自适应 SWOR，换来了严格无偏性、几乎必然停机以及在高熵 DNA 任务上数个数量级的加速。
- **vs Fearnhead & Clifford (2003) / Shah & Kroese (2018)（无放回粒子滤波）**: 前人将确定集 + PPS 无放回采样用于固定步数的有限状态空间粒子滤波；本文将其推广到步数无界的源前缀展开，融合了商-余数累加、跨目标位置的嵌套递归以及基于累计质量的自适应粒子预算与轮盘赌停机证明。
- **vs Meister et al. (2021)（Conditional Poisson Stochastic Beams）**: 条件泊松随机束搜索同样无放回采样前缀，但做 Horvitz–Thompson 估计时需要计算完整源字符串在整趟搜索下的全局包含概率；本文仅在每次剪枝步做局部包含概率重加权，借助递归期望守恒自动合成对整个原像集总质量的无偏估计，实现更简洁且易于逐位增量计算。
- **vs 经典 Twisted SMC（Doucet et al., 2001; Zhao et al., 2024）**: 传统 SMC 基线（`smc_simple`、`smc_rb`）采用单子节点采样与 ESS 门控有放回多项式重采样，容易产生重复粒子退化；本文实验证明在 TLM 原像集求和场景下，全活跃扩展配合无放回采样的计算-方差前沿全面占优。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将经典无放回粒子滤波与 Horvitz–Thompson 估计巧妙融入 TLM 束求和框架，自适应预算与几乎必然停机的结合非常优雅。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖精确可解的 bigram 真值验证、GPT-2-large 文本、高熵 DNA-氨基酸扩展性测试、MECO 心理语言学复现以及详尽的超参敏感性分析。
- 写作质量: ⭐⭐⭐⭐⭐ 符号体系严谨清晰，算法伪代码、几何直觉图示与严谨的定理证明层层递进，可读性极佳。
- 价值: ⭐⭐⭐⭐☆ 解决了转换语言模型中长期悬而未决的剪枝偏差量化与高熵长序列不可行难题，为跨词表/跨表示概率推断提供了可靠的无偏工具。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Towards Harmonized Uncertainty Estimation for Large Language Models](../../ACL2025/llm_nlp/towards_harmonized_uncertainty_estimation_for_large_language_models.md)
- [\[NeurIPS 2025\] SPACE: Noise Contrastive Estimation Stabilizes Self-Play Fine-Tuning for Large Language Models](../../NeurIPS2025/llm_nlp/space_noise_contrastive_estimation_stabilizes_self-play_fine-tuning_for_large_la.md)
- [\[ACL 2025\] Revisiting Epistemic Markers in Confidence Estimation: Can Markers Accurately Reflect Large Language Models' Uncertainty?](../../ACL2025/llm_nlp/revisiting_epistemic_markers_in_confidence_estimation_can_markers_accurately_ref.md)
- [\[ACL 2025\] Reconsidering LLM Uncertainty Estimation Methods in the Wild](../../ACL2025/llm_nlp/reconsidering_llm_uncertainty_estimation_methods_in_the_wild.md)
- [\[ACL 2026\] Confidence Estimation for LLMs in Multi-turn Interactions](../../ACL2026/llm_nlp/confidence_estimation_for_llms_in_multi-turn_interactions.md)

</div>

<!-- RELATED:END -->
