---
title: >-
  [论文解读] When do data mixtures improve scaling laws? Insights from high-dimensional regression.
description: >-
  [ICLR 2027][学习理论][数据混合] 本文在高维异质协方差回归框架下建立了多域混合数据的极小极大风险与岭回归确定性等价，精确刻画了双域幂律谱下辅助数据严格改善缩放律指数的充要条件（辅助谱更重尾 $\delta>1$ 且样本增速处于窗口 $\gamma_{\rm c}<\gamma_2<1$），并在 81.5M 语言模型预训练上观察到了定性一致的现象。
tags:
  - "ICLR 2027"
  - "学习理论"
  - "数据混合"
  - "缩放律"
  - "高维岭回归"
  - "极小极大风险"
  - "确定性等价"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/learning_theory/when_do_data_mixtures_improve_scaling_laws_insights_from_high-dimensional_regres/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/learning_theory/when_do_data_mixtures_improve_scaling_laws_insights_from_high-dimensional_regres/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# When do data mixtures improve scaling laws? Insights from high-dimensional regression.

**会议**: ICLR 2027  
**arXiv**: [2609.38011](https://arxiv.org/abs/2609.38011)  
**OpenReview**: [https://openreview.net/forum?id=B7gpcboEWu](https://openreview.net/forum?id=B7gpcboEWu)  
**领域**: 学习理论  
**关键词**: 数据混合, 缩放律, 高维岭回归, 极小极大风险, 确定性等价  
**网页版**: [https://papernotes.org/ICLR2027/learning_theory/when_do_data_mixtures_improve_scaling_laws_insights_from_high-dimensional_regres/](https://papernotes.org/ICLR2027/learning_theory/when_do_data_mixtures_improve_scaling_laws_insights_from_high-dimensional_regres/)  

## 一句话总结
本文在高维异质协方差回归框架下建立了多域混合数据的极小极大风险与岭回归确定性等价，精确刻画了双域幂律谱下辅助数据严格改善缩放律指数的充要条件（辅助谱更重尾 $\delta>1$ 且样本增速处于窗口 $\gamma_{\rm c}<\gamma_2<1$），并在 81.5M 语言模型预训练上观察到了定性一致的现象。

## 研究背景与动机
大语言模型等现代机器学习系统普遍在多领域混合语料上训练，数据配比已成为决定下游性能的关键设计。围绕数据混合，工程界已提出大量经验方法，包括从小代理模型迁移权重（DoReMi、DoGE）、按训练预算外推最优配比（AutoScale）以及训练期动态调权（Skill-It、Aioli、ADO），经验缩放律也提示混合比例可能影响缩放指数，但对超参数极为敏感。然而，这些方法大多停留在经验拟合层面，缺乏理论工具来回答一个根本问题：加入辅助域数据究竟是在“多给样本”（仅改善常数系数），还是真的改变了测试误差随样本量下降的缩放律指数？

现有理论工作尚未补上这一缺口。单分布情形下的线性回归、核回归及简化神经网络缩放律已较为成熟，但多源混合数据的理论分析大多仍受限于较强假设：例如部分模型认为混合比例只改变常数前缀而不改变缩放指数，针对真实与合成数据或不同目标标注的分析也未能给出高维回归中“混合优于任一单域”的速率条件；尽管非参数 Hölder 回归中已有速率提升结果，高维特征谱衰减与多域样本异速增长交织时的缩放律依然空白。

本文选择高维线性/核回归作为可解析的理论实验室：多个域共享同一回归函数，但各自具有不同的特征协方差、噪声水平与样本增长速率。**核心 idea：先在一般协方差下用变分极小极大风险刻画信息极限、在可交换协方差下推导混合岭回归的确定性等价，再落到对齐幂律谱双域模型，从而把“数据混合何时严格加速缩放律”归结为谱尾差异 $\delta$ 与辅助样本增速 $\gamma_2$ 的精确相图，并用语言模型预训练实验验证这一相图。**

## 方法详解

### 整体框架
本文的理论分析与实验验证沿四层递进展开：首先定义共享目标参数 $\theta_*$、异质协方差 $C_i$、异质噪声 $\sigma_{\varepsilon_i}^2$ 与不同样本量 $n_i$ 的多域高维回归模型（涵盖核岭回归与域加权）；接着在一般协方差下建立椭球约束的极小极大风险刻画（Theorem 1），并在可交换协方差下推导出混合岭回归偏差与方差的确定性等价（Theorem 2）；随后将其特化为目标域与辅助域具有对齐幂律谱的双域模型，求得极小极大缩放律（Theorem 3）、最优岭回归缩放律（Theorem 4）以及岭回归达到极小极大最优性的充要条件（Corollary 1）；最后在合成幂律回归、真实图像特征（CIFAR-10 / ImageNet-100）和 81.5M GPT-2 风格语言模型上验证理论预测。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多域异质高维回归设定<br/>共享 θ*, 异质 C_i / σ_i / n_i"] --> B["极小极大风险变分刻画<br/>Theorem 1: 高斯序列等价"]
    A --> C["混合岭回归确定性等价<br/>Theorem 2: 耦合不动点与偏差-方差"]
    B --> D["双域幂律谱缩放律<br/>Theorem 3 & 4: 谱尾差 δ 与增速 γ_2 相图"]
    C --> D
    D --> E["岭回归极小极大最优性与饱和分析<br/>Corollary 1: δ>1 且 γ_c<γ_2<1 时双赢"]
    E --> F["数值验证<br/>合成回归 / 真实图像特征 / 81.5M LM"]
```

### 关键设计

**1. 极小极大风险变分刻画：将多域异质回归归约为高斯序列模型**

要判断数据混合能否从统计极限上提升缩放速率，必须绕开特定算法，先求所有可测估计器的极小极大测试风险。在椭球参数类 $\Theta = \{\theta: \|S^{1/2}\theta\|_2 \le R\}$ 和设计矩阵集中假设（Assumption 1，涵盖独立亚高斯坐标与凸 Lipschitz 集中）下，Theorem 1 证明了多域异质回归的极小极大风险在常数因子内等价于一个高斯序列模型的变分泛函 $\mathcal{L}(M)$：

$$M = \sum_{i=1}^{K} \frac{n_i}{\sigma_{\varepsilon_i}^2} S^{-1/2} C_i S^{-1/2}, \qquad \frac{1}{\pi^2}\mathcal{L}(M) \le \mathrm{R}_*(n_1,\dots,n_K) \le (1 + C E_0)\mathcal{L}(M)$$

其中 $E_0 = R^2 \max_i \|H_i\|_{\mathrm{op}}/\sigma_{\varepsilon_i}^2$ 是参数类允许的最大信噪比。这个结果的直观意义十分清晰：第 $i$ 个域沿每个特征方向贡献的信息量正比于 $n_i / \sigma_{\varepsilon_i}^2$ 乘以该域归一化协方差 $H_i$。当 $S$ 与各 $C_i$ 可交换时，变分问题进一步退化为共同特征基上的截断权衡——每个估计坐标付出“测试权重除以各域总信息量”的方差代价，未估计坐标付出尾部截断偏差。下界由 van Trees 型不等式给出，上界通过显式线性估计器并控制随机设计带来的额外方差获得。

**2. 混合岭回归确定性等价：用耦合不动点刻画实际估计器的测试误差**

达到极小极大速率的显式线性估计器需要预先知道总体协方差，实际中并不可行，因此需要分析无需先验协方差知识的混合岭回归估计器 $\hat{\theta} = (\sum_i X_i^\top X_i + \lambda I)^{-1} \sum_i X_i^\top y_i$（且对域加权目标 $\sum_i a_i \|X_i\theta - y_i\|_2^2$ 可直接通过 $(C_i, \sigma_{\varepsilon_i}^2, \pi_k^*) \to (a_i C_i, a_i \sigma_{\varepsilon_i}^2, \pi_k^*/a_k)$ 覆盖）。在各域协方差两两可交换及正则项多项式下界（Assumption 2）条件下，Theorem 2 利用留一法与耦合预解式迹分解，证明了测试风险高概率集中于仅依赖总体量的确定性等价 $\overline{\mathsf{R}} = \sum_k \pi_k^*(\overline{\mathsf{B}}_k + \overline{\mathsf{V}}_k)$，其核心是由有效样本量 $\mu_i$ 定义的耦合不动点系统：

$$\mu_i = \frac{n_i}{1 + \mathrm{Tr}(C_i \overline{G})}, \qquad \overline{G} = \left(\sum_{i=1}^{K} \mu_i C_i + \lambda I\right)^{-1}$$

每个域在预解式中的真实样本量 $n_i$ 都会被自身需要拟合的有效维度 $\mathrm{Tr}(C_i \overline{G})$ 折减为有效样本量 $\mu_i \le n_i$。进一步地，Lemma 1 证明了在幂律谱与最优正则化 $\lambda_*$ 下，Theorem 2 的加性误差界是 $o(\overline{\mathsf{R}}_1^*)$，从而保证了由确定性等价导出的缩放律精确反映真实混合岭回归的测试风险。

**3. 双域幂律谱缩放律：精确刻画辅助数据加速缩放的相图**

为了得到显式缩放指数，作者将理论特化到 $K=2$、测试分布为目标域（$\pi^* = e_1$）的对齐幂律模型：$[C_1]_{kk} = k^{-\alpha_1}$，$[C_2]_{kk} = k^{-\alpha_2}$（$\alpha_1, \alpha_2 > 1$），样本量 $n_1 = n$、$n_2 = \lfloor n^{\gamma_2} \rfloor$，记谱尾差异 $\delta = \alpha_1 - \alpha_2$（$\delta > 0$ 表示辅助域在高频方向上权重更大、尾部更重），目标正则度为 $s$（满足 $[C_1^{1/2}\theta_*]_k \asymp k^{-(1+2s)/2}$）。单域极小极大指数分别为 $\Gamma_{\rm tar} = \frac{2s}{1+2s}$ 与 $\Gamma_{\rm aux} = \frac{2s\gamma_2}{1+2s-\delta}$（$\delta<1$）或 $\gamma_2$（$\delta\ge 1$），临界增长指数为 $\gamma_{\rm c} = 1 - \frac{\delta}{1+2s}$。

Theorem 3 揭示了多域信息叠加 $I_j \asymp n + n_2 j^\delta$ 在交界坐标 $j_{\rm c} = (n/n_2)^{1/\delta} = n^{(1-\gamma_2)/\delta}$ 处的分工机制：低频坐标 $j < j_{\rm c}$ 由目标域主导，高频坐标 $j > j_{\rm c}$ 由辅助域接管。只有当同时满足 **$\delta > 1$**（辅助谱足够重尾，使得高频段方差和 $\sum_{j>j_{\rm c}} (n_2 j^\delta)^{-1} \asymp j_{\rm c}/n$ 收敛，接管高频后几乎不额外增加总方差代价）且 **$\gamma_{\rm c} < \gamma_2 < 1$**（辅助样本足够多以超过目标单域学习维度 $j_{\rm c} < m_{\rm tar}$，同时又少于目标样本使目标域仍负责低频段）时，混合极小极大速率 $n^{-(\delta - 1 + \gamma_2)/\delta}$ 才**严格优于**目标单域与辅助单域。相反，若 $\gamma_2 \le \gamma_{\rm c}$ 则退化为目标单域速率，若 $\delta \le 1$ 或 $\gamma_2 \ge 1$ 则退化为辅助单域速率。

**4. 岭回归极小极大最优性与饱和分析：重尾辅助域化解 Tikhonov 饱和**

Theorem 4 进一步给出了最优正则化下混合岭回归的缩放指数 $\Gamma$，其中 Tikhonov 正则化的经典饱和效应体现为截断正则度 $a = \min\{s, \alpha_1\}$ 与 $b = \min\{s, \alpha_2\}$，临界阈值变为 $\gamma_{\rm c}^{\rm ridge} = 1 - \frac{\delta}{1 + 2\max\{a,b\}}$。将 Theorem 4 与 Theorem 3 对比得到 Corollary 1：岭回归达到混合极小极大最优速率，当且仅当（i）$\gamma_2 \le \gamma_{\rm c}$ 且 $s \le \alpha_1$，或（ii）$\gamma_2 \ge \gamma_{\rm c}$ 且满足 $s \le \alpha_2$ 或 $\delta \ge 1$。

这一结论包含一个很强的正面洞察：只要处于数据混合能带来严格速率提升的区间（$\delta > 1$ 且 $\gamma_{\rm c} < \gamma_2 < 1$），岭回归对**任意**正则度 $s$ 都自动达到混合极小极大最优速率。即便在 $s > \alpha_1$ 导致目标单域岭回归因饱和而次优的情形下，只需次线性规模的辅助样本 $n_2 = o(n)$，重尾辅助域即可同时打破饱和并实现严格更快的缩放指数。而在 $0 < \delta < 1$ 且 $\alpha_2 < s \le \alpha_1$ 时，会出现“混合诱导饱和”：目标单域岭回归原本最优，但引入辅助数据后虽然指数变好，却不再达到混合极小极大最优。

## 实验关键数据

### 主实验
论文在三类实验上验证理论：（1）合成幂律高斯回归（$\alpha_1=3.2, \alpha_2=1.2, \beta=0.6, d=512$，故 $\delta=2.0>1$）；（2）真实图像特征上的混合岭回归（CIFAR-10 的 CLIP ViT-B/32 特征与 ImageNet-100 的 ResNet-18 特征，不满足可交换假设）；（3）81.5M 参数 GPT-2 风格自回归语言模型（6 层、宽度 768、12 头、上下文 512）在 SlimPajama 上的从头预训练，目标域为 StackExchange（$n \in \{4,6,8,12,16,20\}$M tokens），辅助域按 $n_2 = 4(n/4\text{M})^{\gamma_2}$ 增长。下表汇总了合成与真实场景中各相区的理论预测与实验观测（Figure 1–3）：

| 实验场景 | 配置 / 相区 | 单域参考行为 | 混合表现与理论一致性 |
|---|---|---|---|
| 合成幂律回归（$\delta=2.0$） | $\gamma_2 = 0.78 \in (\gamma_{\rm c}, 1)$ | 目标单域与辅助单域均较慢 | 经验测试误差与 Theorem 2 确定性等价贴合，且最优岭回归达到混合极小极大速率并严格快于任一单域 |
| 合成幂律回归（$\delta=2.0$） | $\gamma_2 = 1.1 \ge 1$ | 辅助单域主导 | 混合岭回归速率退化为与辅助单域一致，无额外加速 |
| 合成幂律回归（$\delta=2.0$） | $\gamma_2 = 0.35 \le \gamma_{\rm c}$ | 目标单域主导 | 混合岭回归速率退化为与目标单域一致，辅助数据不改善指数 |
| CIFAR-10 / ImageNet-100 特征 | 类别拆分（0–4 vs 5–9；0–49 vs 50–99） | 非可交换真实协方差 | 经验测试误差与 Theorem 2 确定性等价曲线高度吻合，说明公式超越严格可交换假设 |
| 81.5M GPT-2（OOD 六域辅助） | $\gamma_2 = 1.25$（对比 $0.75$ 与 $1.75$） | 目标/辅助单域 NLL 下降较慢 | 仅在适中增长率 $\gamma_2=1.25$ 下混合目标 NLL 下降明显快于双单域；$\gamma_2=0.75$ 或 $1.75$ 优势消失 |

### 消融实验
为检验“谱尾差异足够大（$\delta > 1$）”这一必要条件，作者在附录 G.2 构造了分布接近的辅助域（90% 独立 StackExchange + 10% 六域 OOD 混合，记作近分布消融），在 4–20M 目标 token 上对 3 个随机种子拟合 $\text{NLL} = \alpha + s \ln(n)$ 的线性 OLS 斜率（越负代表目标域测试损失随数据量下降越快）：

| $\gamma_2$ | Target-only 斜率 | Auxiliary-only 斜率 | Mixture 斜率 | 混合相对 Target 提升 | 混合相对 Auxiliary 提升 |
|---|---|---|---|---|---|
| 0.75 | -0.8319 | -0.6085 | -0.8742 | +5.1% | +43.7% |
| 1.00 | -0.8319 | -0.8389 | -1.0272 | +23.5% | +22.4% |
| 1.25 | -0.8319 | -1.1155 | -1.1225 | +34.9% | +0.6% |
| 1.50 | -0.8319 | -1.4015 | -1.2513 | +50.4% | -10.7% |
| 1.75 | -0.8319 | -1.5971 | -1.3208 | +58.8% | -17.3% |
| 2.00 | -0.8319 | -1.7332 | -1.4361 | +72.6% | -17.1% |

### 关键发现
- **相对增长率窗口真实存在于 LM 预训练中**：在六域 OOD 辅助数据（GitHub 占 0.637 等）上，token 频率分布（Figure 3d）显示辅助域在目标域低频 token 上分配了更高概率质量，构成线性理论中“重尾辅助协方差”的词表类比；此时仅在适中的 $\gamma_2=1.25$ 处出现混合显著优于双单域的缩放加速，过小（$0.75$）或过大（$1.75$）均退化。
- **分布过近时无法同时战胜两单域**：在附录 Table 1 的近分布消融中，当 $\gamma_2 \ge 1.25$ 时混合斜率对辅助单域几乎无增益（$+0.6\%$）甚至明显更差（$-10.7\%$ 至 $-17.3\%$），只有在 $\gamma_2=1$ 附近因样本总量翻倍呈现有限的斜率优势，整体定性印证了“必须存在显著谱差异”的理论条件。
- **确定性等价在非可交换真实特征上依然稳健**：尽管 Theorem 2 证明依赖协方差可交换假设，CLIP 与 ResNet-18 特征上的实验曲线几乎与理论预测重合，支持作者关于“可交换性仅为技术证明假设”的猜想。

## 亮点与洞察
- **用信息交界点 $j_{\rm c}$ 直观解释“为什么必须 $\delta > 1$ 且 $\gamma_{\rm c} < \gamma_2 < 1$”**：混合回归并非简单叠加样本，而是按频率分工——目标域稳住低频段，重尾辅助域以极低总方差接管高频长尾。这种“低频-高频互补”视角为理解预训练中代码/百科等异质语料为何能加速特定领域缩放提供了清晰机制。
- **揭示次线性辅助数据即可解除岭回归饱和**：当目标函数过于光滑（$s > \alpha_1$）时，目标单域岭回归受限于 Tikhonov 饱和，但只要引入 $n_2 = o(n)$ 的重尾辅助样本，混合岭回归就能直接追上严格更优的极小极大速率，说明数据混合不仅是样本扩充，也能改变正则化估计器的有效谱几何。
- **理论与深度模型实验的“token 频率类比”衔接自然**：作者没有停留在纯线性定理，而是把协方差特征值衰减对应到目标域排序后的 token 频率尾部，并专门设计了 OOD 重尾 vs 90% 近分布对照实验，使理论相图在真实 Transformer 预训练中具有可检验的对应物。

## 局限与展望
- **共享无偏回归函数假设较强**：模型假设所有域共享完全相同的真实参数 $\theta_*$（无概念漂移/模型偏移），只允许协方差与噪声不同；而真实 LLM 预训练中不同领域常伴随任务分布或条件分布偏移，可能导致负迁移。
- **技术假设与无限宽/线性局限**：Theorem 2 仍要求协方差两两可交换且误差界为加性（乘性误差界留待后续）；此外模型不涉及特征学习与模型参数量缩放，无法直接刻画计算最优（compute-optimal）下模型大小与数据配比的联合缩放。
- **LM 实验规模偏小且仅测单模型尺寸**：语言模型实验固定在 81.5M 参数、4–20M 目标 token（约每域单卡小规模训练），且未给出 Figure 3 中六域 OOD 实验与 Table 1 同规格的斜率数值表；此外在 Table 1 中 $\gamma_2=1.0$ 处近分布混合仍出现 $+23.5\%/+22.4\%$ 的斜率提升（作者正文未专门讨论该有限样本边界效应），在大模型与长训练周期下窗口位置如何迁移仍待验证。

## 相关工作与启发
- **vs Kang et al. / Ge et al. / RegMix / AutoScale（经验混合缩放律）**: 这些工作主要通过代理模型或参数化曲线拟合不同配比下的经验损失与外推策略，本文则从高维统计极小极大理论出发，首次给出混合数据何时真正改变缩放指数（而非仅改常数项）的充要条件。
- **vs Dai & Zheng (2026) / Jain et al. (2024)（线性混合数据理论）**: 前人针对线性回归或真实/代理数据混合推导了学习曲线，但未证明混合能严格超越任一单域的缩放指数；本文通过引入异质幂律谱与异速样本增长 $\gamma_2$，明确刻画出了严格加速的相区。
- **vs Jagadeesan et al. (2025)（异目标岭回归缩放恶化）**: 该工作研究不同标注目标混合导致大样本下缩放恶化的现象；本文则固定共享回归函数、聚焦协方差谱异质性，与前者构成互补，共同勾勒出“协方差互补带来加速 vs 目标冲突带来退化”的完整图景。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次在高维回归中精确给出数据混合严格提升缩放律指数的极小极大与岭回归相图，并揭示重尾辅助域化解饱和的机制。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖合成幂律回归、真实视觉特征与 81.5M GPT-2 预训练及近分布消融，但 LM 实验规模较小且主实验 OOD 曲线缺少对应斜率汇总表。
- 写作质量: ⭐⭐⭐⭐⭐ 数学陈述严谨清晰，定理之间的逻辑衔接与物理解释非常顺畅，附录细节完整。
- 价值: ⭐⭐⭐⭐☆ 为大模型多域数据配比与“正向分布偏移”提供了坚实的理论直觉和可检验的谱/增速判据。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] How Width and Data Shape Generalization Scaling Laws in Quadratic Neural Networks](how_width_and_data_shape_generalization_scaling_laws_in_quadratic_neural_network.md)
- [\[ICLR 2027\] Learnability and Competition in High-Dimensional Multi-Component ICA](learnability_and_competition_in_high-dimensional_multi-component_ica.md)
- [\[ICLR 2026\] Learning under Quantization for High-Dimensional Linear Regression](../../ICLR2026/learning_theory/learning_under_quantization_for_high-dimensional_linear_regression.md)
- [\[ICLR 2026\] High-dimensional Analysis of Synthetic Data Selection](../../ICLR2026/learning_theory/high-dimensional_analysis_of_synthetic_data_selection.md)
- [\[ICLR 2027\] Weighting Schedules Govern What and When Score-Based Generative Models Learn from Multimodal Data](weighting_schedules_govern_what_and_when_score-based_generative_models_learn_fro.md)

</div>

<!-- RELATED:END -->
