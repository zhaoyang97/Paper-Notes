---
title: >-
  [论文解读] Compare to Correct: Pairwise-Guided Logit Adjustment for LLM Test-Time Scaling
description: >-
  [ICLR 2027][Reasoning][测试时扩展] 受社会选择理论中 Condorcet 原则启发，本文提出即插即用的成对引导 Logit 调整框架（PGLA），通过对不同候选答案支持路径的置信度进行跨组两两比较，并以 KL 正则化将其闭式融入任意投票分布，在 10 个推理与代码基准及 7 个 1.7B–32B 模型上平均提升约 2% 准确率，同时支持降低 50%–75% 采样开销的在线早停。
tags:
  - "ICLR 2027"
  - "Reasoning"
  - "测试时扩展"
  - "成对比较"
  - "Logit 调整"
  - "自一致性"
  - "置信度聚合"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_reasoning/compare_to_correct_pairwise-guided_logit_adjustment_for_llm_test-time_scaling/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_reasoning/compare_to_correct_pairwise-guided_logit_adjustment_for_llm_test-time_scaling/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Compare to Correct: Pairwise-Guided Logit Adjustment for LLM Test-Time Scaling

**会议**: ICLR 2027  
**arXiv**: [2610.18583](https://arxiv.org/abs/2610.18583)  
**OpenReview**: [https://openreview.net/forum?id=3jRtNUf9T6](https://openreview.net/forum?id=3jRtNUf9T6)  
**领域**: LLM 推理  
**关键词**: 测试时扩展, 成对比较, Logit 调整, 自一致性, 置信度聚合  
**网页版**: [https://papernotes.org/ICLR2027/llm_reasoning/compare_to_correct_pairwise-guided_logit_adjustment_for_llm_test-time_scaling/](https://papernotes.org/ICLR2027/llm_reasoning/compare_to_correct_pairwise-guided_logit_adjustment_for_llm_test-time_scaling/)  

## 一句话总结
受社会选择理论中 Condorcet 原则启发，本文提出即插即用的成对引导 Logit 调整框架（PGLA），通过对不同候选答案支持路径的置信度进行跨组两两比较，并以 KL 正则化将其闭式融入任意投票分布，在 10 个推理与代码基准及 7 个 1.7B–32B 模型上平均提升约 2% 准确率，同时支持降低 50%–75% 采样开销的在线早停。

## 研究背景与动机
基于采样的测试时扩展（test-time scaling）通过为同一问题生成多条推理路径并聚合其证据，已成为提升大语言模型推理能力的主流范式。现有聚合方法大致沿三条路线展开：Best-of-$N$ 直接挑选置信度最高的单条路径，自一致性（Self-Consistency, SC）按答案出现频次进行多数投票，而置信度加权或过滤投票（如 Self-Certainty、DeepConf、RPC 等）则在每个候选答案内部按路径置信度加权或剪枝。若将所有路径及其置信度排成「路径–答案」矩阵，这三类方法实际上都只在各自答案对应的对角块内部做统计（取最大值、数块大小或块内加权求和），从未显式刻画不同候选答案之间的直接强弱对比。

这种仅看块内统计的做法隐藏着根本局限。社会选择理论中的 Condorcet 原则指出，得票最多的第一顺位选项在两两直接对决中未必能击败其他竞争者；完全相同的多数投票分布，可能对应截然不同的成对胜负矩阵与最终胜者。在 LLM 采样推理中，这一现象同样普遍存在：作者在三个数学模型和三个基准上的统计显示，在包含至少一条正确路径的可恢复 SC 错误中，高达 69.87%–91.62% 的样本满足「错误答案得票不少于正确答案，但支持正确答案的路径在两两置信度比较中占优」。另一方面，LLM 的每条采样路径只输出一个首选答案和标量置信度，并不提供对其余候选答案的完整排序，因此无法直接套用经典 Condorcet 投票规则；而若彻底抛弃票数、只看最高置信度（Best-of-$N$），又极易被偶发的高置信度错误路径误导。

本文的切入角度是用跨答案组的路径置信度两两比较来近似缺失的候选偏好排序，再以分布正则化的方式将其与既有投票支持有机折中。**核心 idea：通过跨答案成对置信度比较构造答案级的加权相对优势，并将其与任意基础投票分布纳入 KL 正则化目标求解，导出形式极其简洁的闭式 Logit 调整项 $\log s_u^{\mathsf{PGLA}} = \log s_u^{\mathcal{V}} + s_u^{\mathrm{Pair}}$，让成对比较证据在不破坏多数共识的前提下纠正投票排序错误。**

## 方法详解

### 整体框架
给定同一查询采样得到的 $K$ 条推理路径及其答案–置信度对，PGLA 作为一个无需训练、即插即用的后处理模块挂载在任意基础投票聚合器（如 SC、置信度加权 SC、DeepConf-Filter、Borda 或外部 PRM 投票）之上。流程分为三步：先对不同答案支持路径的置信度做两两符号比较并按对手票权聚合，得到每个候选答案的相对优势；再通过 KL 正则化导出闭式 Logit 调整分数以选出最终答案；工程上则借助一次排序与前缀和将复杂度降至 $O(K \log K + U)$，并无缝推广至流式在线早停采样。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["采样路径池<br/>答案与置信度对"] --> B["基础投票聚合<br/>得到各答案投票支持"]
    A --> C["跨答案成对置信度比较与加权相对优势<br/>构造比较矩阵并按对手票权加权"]
    B --> C
    B --> D["KL 正则化融合与闭式 Logit 调整<br/>对数投票分叠加相对优势"]
    C --> D
    D --> E["精确前缀和加速与在线早停扩展<br/>排序加速或连续稳定即停"]
    E --> F["输出最终答案"]
```

### 关键设计

**1. 跨答案成对置信度比较与加权相对优势：从单选路径重构缺失的候选偏好结构**

由于每条采样路径只暴露自己的首选答案和置信度（内部 PPL、Self-Certainty、DeepConf 或外部 PRM 得分），缺少对其他候选答案的排序信息，PGLA 利用不同答案组之间的置信度对决来构造代理偏好矩阵。记支持答案 $u$ 的路径集合为 $C_u$，对任意两个不同候选答案 $u \neq v$，定义其成对比较得分 $Y_{uv} \in [-1, 1]$ 为所有跨组路径对置信度差值符号的均值：

$$Y_{uv} = \frac{1}{|C_u||C_v|} \sum_{i \in C_u} \sum_{j \in C_v} \operatorname{sgn}(p_i - p_j)$$

当支持 $u$ 的路径在置信度上更常胜过支持 $v$ 的路径时，$Y_{uv} > 0$。若直接对所有对手等权求平均，击败一个仅出现一次的边缘错误答案与击败强有力竞争对手会被一视同仁；因此，PGLA 依据基础投票器 $\mathcal{V}$ 给出的对手投票支持度 $s_v^{\mathcal{V}}$ 进行加权，得到答案 $u$ 的相对优势 $s_u^{\mathrm{Pair}} \in [-1, 1]$：

$$s_u^{\mathrm{Pair}} = \sum_{v \neq u} \pi_{v \mid u} Y_{uv}, \qquad \pi_{v \mid u} = \frac{s_v^{\mathcal{V}}}{\sum_{k \neq u} s_k^{\mathcal{V}}}$$

只使用符号函数 $\operatorname{sgn}(\cdot)$ 而非置信度原始差值，使比较结果对不同置信度指标的尺度缩放和单调变换天然不变，也避免了个别极端置信度离群值主导全局比较。同时，该模块与具体的聚合规则解耦，可灵活替换为均匀平均、Copeland 或 Maximin 等社会选择规则。

**2. KL 正则化融合与闭式 Logit 调整：平衡多数票共识与成对比较证据**

仅有相对优势 $s_u^{\mathrm{Pair}}$ 仍不够：若某个错误答案只出现 1 次却碰巧拥有最高置信度，单独看比较优势会将其选为赢家（论文称之为 Case I 错误）；而单纯依赖投票又会在错误答案占多数、但正确答案路径置信度整体更高时失手（Case II 错误）。为此，PGLA 将归一化后的基础投票分布 $\bar{\mathbf{s}}^{\mathcal{V}}$ 作为先验参考，在概率单纯形上最大化期望相对优势并施加 KL 散度约束：

$$\bar{\mathbf{s}}^{\mathsf{PGLA}} = \arg\max_{\bar{\mathbf{s}}} \left[ \sum_{u \in \mathcal{A}} \bar{s}_u s_u^{\mathrm{Pair}} - D_{\mathrm{KL}}\!\left(\bar{\mathbf{s}} \,\|\, \bar{\mathbf{s}}^{\mathcal{V}}\right) \right]$$

论文在 Proposition 3.1 中证明，当各候选投票支持为正时，该目标严格凹且存在唯一闭式解 $\bar{s}_u^{\mathsf{PGLA}} \propto s_u^{\mathcal{V}} \exp(s_u^{\mathrm{Pair}})$。取对数后，PGLA 在对数得分空间呈现出极其简洁的加法形式：

$$\log\!\left(s_u^{\mathsf{PGLA}}\right) = \log\!\left(s_u^{\mathcal{V}}\right) + s_u^{\mathrm{Pair}}$$

这一形式直接对应长尾分类中的经典后处理 Logit Adjustment，只是将类别先验偏置替换为跨答案相对优势。它带来了一个清晰可解释的翻盘阈值：票数落后的候选答案 $u$ 要反超领先者 $v$，必须满足 $s_u^{\mathrm{Pair}} - s_v^{\mathrm{Pair}} > \log(s_v^{\mathcal{V}} / s_u^{\mathcal{V}})$。当票数接近时，成对置信度优势很容易完成纠错；当领先者拥有压倒性票数优势时，单靠偶发的高置信度离群路径无法轻易推翻共识。值得一提的是，在基础投票器为标准 SC 时，作者还证明 $s_u^{\mathrm{Pair}} = (2\bar{R}_u - K - 1)/(K - |C_u|)$（$\bar{R}_u$ 为该答案组路径的置信度平均秩），揭示了它与 Borda 秩投票的精确数学联系，但将其限定为有界修正项而非直接按秩求和。

**3. 精确前缀和加速与在线早停扩展：亚毫秒聚合开销与大幅节省采样预算**

朴素计算跨组两两比较需要 $O(K^2)$ 时间，当采样预算增大时会带来额外开销。作者观察到同一答案组内路径具有相同权重 $w_i = s_{a_i}^{\mathcal{V}} / |C_{a_i}|$，组内符号比较因反对称性恰好完全抵消；因此只需对全部 $K$ 条路径的置信度做一次排序（相同置信度合并成块），利用前缀和与后缀和即可一次性算出每条路径的净胜权重差 $d_i$，再按答案组归约得到完全等价的 $s_u^{\mathrm{Pair}}$，复杂度降至 $O(K \log K + U)$、内存降至 $O(K + U)$。在 $K=128$ 的真实候选池上，CPU 中位耗时从 108.3 μs 降至 60.3 μs（提速 $1.80\times$），相比数十万 token 的自回归生成几乎可以忽略不计。

此外，PGLA 可直接用于流式在线采样以压缩测试时计算预算：每新增 8 条采样路径便在当前前缀池上重新计算调整后得分并追踪唯一最高分答案；一旦该唯一赢家连续 $L=3$ 次更新保持不变即提前终止采样（平局则重置计数，最早可在 $K=24$ 时停止）。这一无标签早停规则可直接复用在 SC 与 SC+PGLA 上，借助成对比较更早锁定正确答案。

### 一个完整示例
假设在某道数学题上用 SC 聚合采样了 5 条推理路径：错误答案 $A$ 出现 3 次，置信度为 $\{0.40, 0.45, 0.50\}$；正确答案 $B$ 出现 2 次，置信度为 $\{0.80, 0.85\}$。标准 SC 按票数 $3 > 2$ 误选 $A$。引入 PGLA 后，跨组比较中 $B$ 的每条路径都胜过 $A$ 的每条路径，故 $Y_{BA}=+1$、$Y_{AB}=-1$，对应的相对优势为 $s_B^{\mathrm{Pair}}=+1$、$s_A^{\mathrm{Pair}}=-1$。计算调整后对数得分：$\log s_A^{\mathsf{PGLA}} = \ln 3 - 1 \approx 0.099$，而 $\log s_B^{\mathsf{PGLA}} = \ln 2 + 1 \approx 1.693$，因为相对优势差 $2 > \ln(3/2) \approx 0.405$，PGLA 成功翻盘选出正确答案 $B$（解决 Case II）。

反过来，若场景变为 Case I：正确答案 $A$ 获得 10 票，而错误答案 $B$ 仅有 1 条极高置信度离群路径。此时即便 $B$ 在两两比较中全胜（$s_B^{\mathrm{Pair}} - s_A^{\mathrm{Pair}} = 2$），由于票数比的对数 $\ln(10/1) \approx 2.303 > 2$，调整后 $\log s_A^{\mathsf{PGLA}} \approx 1.303$ 仍高于 $\log s_B^{\mathsf{PGLA}} = 1.000$，PGLA 拒绝被单点离群值带偏，保留了正确共识 $A$。

## 实验关键数据

### 主实验
实验覆盖 10 个高难度基准（数学竞赛 AIME24/25、HMMT25、历史 AIME、MATH、MathOdyssey，科学推理 GPQA-D，以及代码生成 HumanEval、MBPP、LiveCodeBench V6，另含 EvalPlus 增强测试）和 7 个模型（Qwen3-1.7B/4B/8B/32B 推理模式及部分非思考模式，InternLM2-Math-Plus-1.8B/7B，DeepSeek-Math-RL-7B）。跨 33 个模型–基准配置，PGLA 在内部置信度下平均超越对应投票基线约 2%。下表节选 Qwen3 推理模式（$K=32$）的代表性结果：

| 模型与方法 | AIME24 | AIME25 | HMMT25 | GPQA-D | HumanEval | MBPP | LiveCodeBench |
|---|---|---|---|---|---|---|---|
| **Qwen3-1.7B** SC | 69.50 | 47.33 | 27.00 | 44.44 | 83.84 | 83.07 | 29.90 |
| **Qwen3-1.7B** SC + PGLA (DeepConf) | **75.00** | 51.33 | 30.00 | 46.72 | **88.11** | 85.45 | 34.29 |
| **Qwen3-1.7B** DeepConf-Filter (90%) | 70.33 | 50.67 | 27.00 | 44.44 | 86.28 | 85.19 | 33.90 |
| **Qwen3-1.7B** DeepConf-Filter + PGLA | **75.00** | **52.33** | **33.67** | **47.22** | 87.50 | **85.71** | **34.48** |
| **Qwen3-4B** SC | 80.00 | 76.33 | 51.50 | 58.25 | 93.60 | 93.92 | 41.71 |
| **Qwen3-4B** SC + PGLA (Self-Certainty) | 82.00 | 78.67 | **55.67** | **61.28** | 95.73 | **94.31** | **48.00** |
| **Qwen3-4B** DeepConf-Filter (90%) | 80.00 | 78.67 | 52.67 | 58.59 | 94.66 | 94.23 | 47.24 |
| **Qwen3-4B** DeepConf-Filter + PGLA | **83.33** | **79.00** | **55.67** | 61.11 | **96.04** | 94.29 | 47.43 |
| **Qwen3-8B** SC | 81.50 | 75.67 | 55.94 | 63.22 | 93.90 | 94.71 | 44.57 |
| **Qwen3-8B** SC + PGLA (DeepConf) | 86.67 | **79.67** | 58.67 | **64.98** | 96.14 | 95.68 | 49.90 |
| **Qwen3-8B** SC + PGLA (Self-Certainty) | 86.00 | 76.67 | 60.00 | 64.31 | **96.54** | **96.12** | **52.38** |
| **Qwen3-8B** DeepConf-Filter (90%) | 81.67 | 78.00 | 59.00 | 63.30 | 94.31 | 94.97 | 49.14 |
| **Qwen3-8B** DeepConf-Filter + PGLA | **87.00** | 79.33 | **61.67** | 64.31 | 96.14 | 95.68 | 49.90 |

在更大规模的 Qwen3-32B 上，PGLA 同样在 HMMT25 上将 SC 从 59.50% 提升至 65.00%（Self-Certainty），将 DeepConf-Filter (90%) 从 64.00% 提升至 65.00%。在三个数学专用模型（PPL 置信度，MATH $K=64$、MathOdyssey/AIME $K=128$）上，PGLA 跨 SC / Weighted SC / Adaptive SC / RPC 四个基线平均提升准确率 +1.96%，同时将期望校准误差（ECE）平均降低 1.42%；换用外部奖励模型 Qwen2.5-Math-PRM-7B 时，满预算下 PRM-Weighted SC 平均准确率由 33.98% 升至 35.51%，PRM-RPC 由 34.30% 升至 35.55%。

### 消融实验
下表对比了 InternLM2-Math-Plus-7B 上不同相对优势聚合规则（表上）以及在线早停采样效率（表下，InternLM2-Math-Plus-1.8B / 7B）：

| 配置（InternLM2-Math-Plus-7B, SC 基线） | MATH Acc. | MathOdyssey Acc. | AIME Acc. | 平均 Acc. ↑ | 平均 ECE ↓ | 说明 |
|---|---|---|---|---|---|---|
| Base SC | 50.57 | 28.30 | 9.40 | 29.42 | 11.08 | 仅多数投票 |
| + PGLA（Voting-Weighted，默认） | **53.99** | **35.30** | 9.95 | **33.08** | 9.90 | 跨三模型宏平均 29.06%，准确率最高 |
| + PGLA（Uniform 均匀平均） | 53.72 | 33.62 | 10.04 | 32.46 | **9.02** | 宏平均 28.70%，ECE 校准最优 |
| + PGLA（Copeland） | 52.98 | 34.37 | **10.21** | 32.52 | 9.58 | 仅保留净胜符号，弱模型上偶有优势 |
| + PGLA（Maximin） | 52.56 | 31.79 | 9.17 | 31.17 | 10.38 | 最保守规则，整体提升最弱 |

| 模型与数据集 | Full-Budget SC（Acc. / $K$） | Online SC（Acc. / $\bar{K}$） | Online SC + PGLA（Acc. / $\bar{K}$） | 相对满预算节省 |
|---|---|---|---|---|
| InternLM2-1.8B / MATH | 36.48 / 64.0 | 36.38 / 33.4 | **39.32** / **31.5** | 50.8% |
| InternLM2-1.8B / MathOdyssey | 14.57 / 128.0 | 14.47 / 37.4 | **18.20** / **34.5** | 73.1% |
| InternLM2-1.8B / AIME | 2.66 / 128.0 | 2.55 / 45.4 | **2.94** / **38.3** | 70.1% |
| InternLM2-7B / MATH | 50.57 / 64.0 | 50.51 / 30.2 | **53.49** / **29.0** | 54.7% |
| InternLM2-7B / MathOdyssey | 28.30 / 128.0 | 27.79 / 35.3 | **34.19** / **32.0** | 75.0% |
| InternLM2-7B / AIME | 9.40 / 128.0 | 9.04 / 42.0 | **9.50** / **36.3** | 71.7% |

### 关键发现
- **对手投票加权是准确率最优选择，但所有规则均有效**：四种相对优势规则几乎全部优于基础投票器，说明引入跨答案成对比较本身是主要收益来源；默认的按对手票权加权避免边缘噪声答案干扰，在 7B 与 DeepSeek 模型上全面领先，而 Uniform 在 ECE 校准上略占优。
- **增益随置信度排序质量单调递增**：作者通过可控随机置换 PRM 得分验证置信度排序 AUC（$\hat{\rho}$）的影响——在 InternLM2-Math-Plus-7B 上，$\hat{\rho}$ 从 0.496（接近随机）升至 0.729（未扰动）时，PGLA 相对 PRM-Weighted SC 的增益从 -0.54% 单调上升至 +2.17%。这意味着只要置信度信号优于随机猜测，PGLA 就能持续放大其价值。
- **兼顾精度与测试时采样效率，且对高温度鲁棒**：在采样预算缩放（$K=1 \sim 128$）与高采样温度（$T=1.1, 1.3$）下，PGLA 增益在中大预算与更发散的候选池中尤为显著；在线早停模式下不仅比 Online SC 少采样路径，还能在节省 50.8%–75.0% 算力的同时反超满预算 SC。

## 亮点与洞察
- **社会选择视角直击现有聚合盲区**：将测试时聚合映射到「路径–答案」矩阵的对角块统计，并用 Condorcet 原则点明“高票未必胜于成对比较”，配以 69.87%–91.62% 的可恢复 SC 错误实证，问题定义精准而有说服力。
- **优雅的闭式 Logit Adjustment 推导**：不靠启发式调参拼接票数和置信度，而是通过 KL 正则化自然导出无额外超参数的 $\log s_u^{\mathcal{V}} + s_u^{\mathrm{Pair}}$，在理论上桥接了长尾分类的 Logit Adjustment 与测试时推理聚合，且给出了清晰的翻盘对数阈值。
- **零训练、零额外推理、可无缝叠加到强基线**：方法不挑基础投票器（SC、DeepConf-Filter、RPC、Borda 均可再涨点）也不挑置信度来源（PPL、Self-Certainty、DeepConf、PRM），搭配 $O(K\log K + U)$ 前缀和实现，非常容易直接迁移到多模态推理、代码执行聚类甚至多 Agent 投票等任意需要聚合多条候选轨迹的场景。

## 局限与展望
- **强依赖置信度信号的排序区分度**：受控扰动实验已清楚表明，若置信度信号接近随机（AUC $\approx 0.5$）或出现系统性反向偏置（高置信度幻觉），PGLA 会带来轻微掉点（约 -0.5%）；且它只能重排已采出的候选答案，无法解决候选池全错（NoCorrect）的情况。
- **KL 正则化系数默认固定为 1**：目标函数中未引入温度系数 $\beta$ 来按置信度可靠性自适应调节 $s_u^{\mathrm{Pair}}$ 的权重；在置信度极不可靠或极可靠（如强 PRM）的极端场景下，引入基于验证集或在线校准的自适应强度仍有提升空间。
- **依赖可归并的等价答案划分**：方法需要将路径按最终答案（或代码执行行为）分组才能形成跨组比较，对于开放式长文本生成、创意写作等难以做精确等价类划分的任务，还需结合语义聚类或 LLM 裁判来构造候选组。

## 相关工作与启发
- **vs DeepConf / Self-Certainty / RPC**：这些方法主要改进单条路径的置信度估计与块内加权/过滤，仍停留在各自答案块内部求和；PGLA 与它们完全正交，可直接叠加在其输出之上，通过跨答案成对比较进一步修正排序，在各基准上再获稳定增益。
- **vs Self-Certainty Borda / Ranked Voting SC**：Borda 按路径全局置信度秩直接加权求和，而 Ranked Voting SC 要求模型在单次输出中显式给出多个候选的排序列表；PGLA 仅需常规单答案采样即可重构跨答案偏好，并证明其在 SC 下相当于将秩信息转化为有界修正项叠加在对数票数上，实测叠加在 Borda 之上仍能继续提点。
- **vs Adaptive SC / Early-Stopping SC**：这类工作聚焦基于共识度的动态早停以省算力，但不改变底层多数投票规则；Online SC + PGLA 在相同早停协议下，用更准确的成对调整分数加快了领先答案的稳定收敛，同时实现更高准确率与更低采样成本。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将社会选择 Condorcet 原则与 KL 正则化引入测试时路径聚合，推导出简洁优雅的闭式 Logit Adjustment 形式，视角新颖。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 10 个数学/STEM/代码基准、7 个 1.7B–32B 模型、内部置信度与外部 PRM、在线早停及可控排序质量分析，验证极为扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、推导严谨、正反两类错误（Case I / II）剖析直观，图表与附录证明完备。
- 价值: ⭐⭐⭐⭐⭐ 零训练、无新增超参、亚毫秒 CPU 开销且即插即用于所有主流投票与过滤基线，工程落地价值很高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] CaTS: Calibrated Test-Time Scaling for Efficient LLM Reasoning](../../ICLR2026/llm_reasoning/cats_calibrated_test-time_scaling_for_efficient_llm_reasoning.md)
- [\[ICLR 2026\] Optimal Aggregation of LLM and PRM Signals for Efficient Test-Time Scaling](../../ICLR2026/llm_reasoning/optimal_aggregation_of_llm_and_prm_signals_for_efficient_test-time_scaling.md)
- [\[NeurIPS 2025\] SolverLLM: Leveraging Test-Time Scaling for Optimization Problem via LLM-Guided Search](../../NeurIPS2025/llm_reasoning/solverllm_leveraging_test-time_scaling_for_optimization_problem_via_llm-guided_s.md)
- [\[ICLR 2026\] Test-Time Scaling with Reflective Generative Model](../../ICLR2026/llm_reasoning/test-time_scaling_with_reflective_generative_model.md)
- [\[ICLR 2027\] Test-Time Adaptation of Reasoning Strategies with Bayesian Nonparametric Memory](test-time_adaptation_of_reasoning_strategies_with_bayesian_nonparametric_memory.md)

</div>

<!-- RELATED:END -->
