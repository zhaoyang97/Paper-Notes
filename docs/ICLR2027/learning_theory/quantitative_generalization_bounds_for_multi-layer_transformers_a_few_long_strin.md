---
title: >-
  [论文解读] Quantitative Generalization Bounds for Multi-Layer Transformers: A Few Long Strings can Beat Many Short Ones
description: >-
  [ICLR 2027][学习理论][长度泛化] 本文针对多层固定精度 Transformer 首次建立了联合刻画样本数 $N$ 与训练长度 $K$ 的定量泛化界，证明在固定 Token 预算下适当拉长训练序列（至 $K \sim \SigmaC$）可比堆叠短样本带来指数级更高的样本效率。 Transformer 语言模型在推…
tags:
  - "ICLR 2027"
  - "学习理论"
  - "长度泛化"
  - "统计泛化界"
  - "Transformer"
  - "偏序自动机"
  - "Token 预算分配"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/learning_theory/quantitative_generalization_bounds_for_multi-layer_transformers_a_few_long_strin/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/learning_theory/quantitative_generalization_bounds_for_multi-layer_transformers_a_few_long_strin/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Quantitative Generalization Bounds for Multi-Layer Transformers: A Few Long Strings can Beat Many Short Ones

**会议**: ICLR 2027  
**arXiv**: [2610.35715](https://arxiv.org/abs/2610.35715)  
**OpenReview**: [https://openreview.net/forum?id=qtothsftO6](https://openreview.net/forum?id=qtothsftO6)  
**领域**: 学习理论  
**关键词**: 长度泛化, 统计泛化界, 固定精度 Transformer, 偏序自动机, Token 预算分配  
**网页版**: [https://papernotes.org/ICLR2027/learning_theory/quantitative_generalization_bounds_for_multi-layer_transformers_a_few_long_strin/](https://papernotes.org/ICLR2027/learning_theory/quantitative_generalization_bounds_for_multi-layer_transformers_a_few_long_strin/)  

## 一句话总结
本文针对多层固定精度 Transformer 首次建立了联合刻画样本数 $N$ 与训练长度 $K$ 的定量泛化界，证明在固定 Token 预算下适当拉长训练序列（至 $K \sim |\Sigma|C$）可比堆叠短样本带来指数级更高的样本效率。

## 研究背景与动机
Transformer 语言模型在推理长度和任务复杂度上常展现出惊人的外推能力，但现有理论对这一现象的解释存在明显割裂。经典统计学习理论（如覆盖数、VC 维、贝叶斯/PAC-Bayes 方法）给出的 Transformer 泛化界普遍停留在同分布（i.i.d.）范式下，默认测试序列与训练序列来自同一长度分布；而另一条研究脉络聚焦于长度泛化（如 RASP-L 猜想、C-RASP 与 Limit Transformers），虽然能定性预测哪些算法任务更容易外推，却无法给出显式的定量速率。更棘手的是，对于表达力更强的 C-RASP 或无界/对数精度 Transformer，已有工作（Yang et al., 2026a）证明其多层长度泛化阈值在最坏情况下甚至是不可计算的。

这种割裂背后隐藏着一个核心矛盾：序列模型的泛化天然由两条轴共同决定——样本数 $N$ 决定模型在已观测分布内能否可靠锁定目标函数，训练长度 $K$ 则决定目标函数在长序列上的关键行为是否已经被观测到。以往将两者分开处理，既无法解释教师模型与学生模型规模各自如何影响数据复杂度与长度复杂度，也无法回答实际训练中非常关键的资源分配问题：当总 Token 预算 $N \cdot K$ 固定时，究竟应该多给样本数还是多给序列长度？

本文选择在固定精度 Transformer（$\mathcal{FPT}(L,D,H)$，无位置编码、严格因果掩码、每位置输出向量）这一既具代表性又允许可计算定量分析的模型类上展开研究，并将自动机理论的确定性外推工具与面向参数空间体积的 Guess & Check（G&C）及经验风险最小化（ERM）统计学习界统一起来。**核心 idea：将学生与教师 Transformer 的输出差异编码为偏序确定性有限自动机（poDFA）并给出其高度的双重显式上界 $C = \min\{C_0, C_1\}$，再结合随机游走吸收概率 $a_C(K)$ 与 G&C/ERM 分布内样本复杂度，推导出联合依赖 $(N, K)$ 的乘性泛化误差上界与匹配下界，从而定量揭示「少量长串优于大量短串」的 Token 预算最优分配规律。**

## 方法详解

### 整体框架
本文在可实现（realizable）的师生框架下展开分析：教师 $T_t \in \mathcal{FPT}(L_t, D_t, H_t)$ 生成目标函数，学习器（ERM 或 G&C）在更大的学生假设类 $\mathcal{H} = \mathcal{FPT}(L_s, D_s, H_s)$ 中从长度至多为 $K$ 的 $N$ 条独立同分布样本（$\mathcal{D}_K = \operatorname{Unif}(\Sigma^{\le K})$）上拟合插值解。整个理论证明链条分为四步：首先把师生逐位置输出是否出现分歧的差异函数编译为时序逻辑 $\mathbf{LTL}[\mathbf{P}]$ 公式及等价的约简偏序自动机 $\mathcal{A}_\Delta$，给出两条互补的自动机高度上界 $C_0, C_1$；其次利用 poDFA 无非平凡环的特性和均匀字母采样，将确定性长度截断推广为概率吸收尾界；接着借助 G&C 的参数空间体积计数（以及 ERM 的参数量计数）得到分布内数据复杂度界；最后将两条轴耦合为联合泛化界与固定 Token 预算下的长度-样本权衡律，并进一步推广至局部注意力、非均匀输入分布与匹配下界。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["师生固定精度 Transformer<br/>(T_t, T_s) 与训练集 S ~ D_K^N"] --> B["差异自动机与双重高度界<br/>LTL[P] -> poDFA, C = min(C_0, C_1)"]
    B --> C["概率吸收尾界<br/>随机串以 >= 1/|Sigma| 推进至吸收态"]
    A --> D["G&C 与 ERM 数据复杂度<br/>窄教师嵌入体积 B vs 容量 B_ERM"]
    C --> E["联合泛化界与长度-样本权衡<br/>误差 <= rho * B_delta / (N * a_C(K))"]
    D --> E
    E --> F["局部注意力扩展与匹配下界<br/>后缀缓存级联 poDFA 与最优 K ~ sC"]
```

### 关键设计

**1. 差异自动机与双重高度界：把长度外推转化为偏序自动机最长链估计**

为了克服多层 Transformer 难以直接分析长序列外推的障碍，作者利用固定精度严格因果 Transformer 与仅含过去算子 $\mathbf{P}$ 的线性时序逻辑 $\mathbf{LTL}[\mathbf{P}]$ 之间的等价性，定义差异函数 $\Delta(w) = \mathbf{1}\{\exists\, i \le |w| : T_s(w)_{:,i} \ne T_t(w)_{:,i}\}$。由于因果性，一旦某位置发生分歧，后续任意后缀都会保持分歧，因此识别 $\Delta(w)=1$ 的约简自动机 $\mathcal{A}_\Delta$ 是一个偏序确定性有限自动机（poDFA），不存在非平凡环且具有唯一的吸收分歧态 $\bot$。只要师生在所有长度不超过自动机高度 $C$ 的串上完全一致，$\bot$ 态就不可能被更长序列触达，从而得到确定性长度泛化保证。

本文给出了两条互补的高度上界 $C = \min\{C_0, C_1\}$。第一条界 $C_0$ 通过统计表达师生输出所需的不同过去子公式总数（每层每个注意力头按固定精度截断计数 $r_{\mathbb{F}}$ 贡献键值类型）得到，对层数 $L$ 仅线性依赖，但对单头维度 $D_h$ 指数依赖；第二条界 $C_1$ 通过追踪不依赖具体公式的时序轮廓（temporal profile）$U_k$ 沿前缀严格扩张的字典序次数得到，完全消除了对宽度和头数的依赖，在固定字母表 $|\Sigma|$ 下仅为层数的多项式：

$$C_0 := r_{\mathbb{F}}\left[L_s D_s |\mathbb{F}|^{D_{h,s}+1} + L_t D_t |\mathbb{F}|^{D_{h,t}+1}\right] + 1, \qquad C_1 := \binom{r_{\mathbb{F}} L_s + |\Sigma|}{|\Sigma|}$$

深模型场景下 $C_0$ 更紧，宽模型场景下 $C_1$ 更紧。作者还在附录 D.5 构造反例证明，任何通用的高度上界至少必须线性依赖于精度集大小 $|\mathbb{F}|$ 与深度 $L$，说明这两项依赖在质上是不可避免的。

**2. 概率吸收尾界：从全枚举截断走向高概率外推**

确定性界要求观察所有长度 $\le C$ 的串，这在统计学习中并不现实。作者发现，在均匀字母分布 $\mathcal{D}_K = \operatorname{Unif}(\Sigma^{\le K})$ 下，poDFA 的任意非吸收瞬态至少有一条字母边能触发严格状态推进，因此每读入一个新字符推进一次的概率至少为 $1/|\Sigma|$。整个运行在 $K$ 步内到达吸收态的概率随机占优于二项分布 $\operatorname{Bin}(K, 1/|\Sigma|)$。

借助乘性 Chernoff 下尾界，只要训练长度满足 $K \ge |\Sigma|\bigl(C + \log(1/\epsilon) + \sqrt{\log^2(1/\epsilon) + 2C\log(1/\epsilon)}\bigr)$，随机串在时刻 $K$ 仍处于瞬态的概率不超过 $\epsilon$。结合 $\mathcal{D}_K$ 在最长长度 $K$ 上至少保留 $(|\Sigma|-1)/|\Sigma| \ge 1/2$ 的概率质量，若长度 $\le K$ 内的分布内误差不超过 $\epsilon$，则对任意更长长度 $M \ge K$，测试误差严格受控于 $3\epsilon$。

**3. G&C 与 ERM 数据复杂度：用参数空间体积体现窄教师优势**

传统容量型 ERM 界只看学生假设类的总参数量 $B_{\mathrm{ERM}} = \mathcal{O}(|\Sigma|D_s + L_s D_s^2)$，无法解释过参数化学生学习简单目标时为何泛化良好。本文采用 Guess & Check（G&C）学习器——在满足训练插值的参数集合上均匀采样——来刻画 SGD 类优化器偏向参数空间大体积解的隐式归纳偏置，并将 Rizvi-Martel et al. (2026) 的单输出界扩展到无注意力输出投影、每位置输出 $\nu$ 维向量的序列设置。

证明核心是显式构造把窄教师嵌入宽深学生的参数约束集：前 $L_t$ 层将教师权重复制到残差流前 $D_t$ 维并对多余通道置零，额外 $L_s - L_t$ 层只需通过置零部分值矩阵与 FFN 权重保持前 $D_t$ 维不变，其余大量参数可自由取值。由此得到教师等价解的先验体积下界 $|\mathbb{F}|^{-B}$，其中 $B = \mathcal{O}\bigl(L_t D_t^2 + D_s D_t(L_s + L_t) + |\Sigma|D_s + D_s \nu\bigr)$。当教师较窄（$D_t \ll D_s$）时，G&C 将样本复杂度对学生宽度的依赖从 $D_s^2$ 降至 $D_s D_t$，较 ERM 节省约 $D_s / D_t$ 倍样本。

**4. 联合泛化界与长度-样本权衡：揭示 Token 预算的指数级效率跃迁**

将统计界与吸收概率直接耦合，作者先证明满足各自阈值时对所有 $M \ge K$ 同时有误差 $< 3\epsilon$（无须对 $M$ 做联合界），再针对任意 $(N, K)$ 组合推出乘性权衡上界。记 $s := |\Sigma|$、$\rho := s/(s-1)$、$B_\delta := B\log|\mathbb{F}| + 3\log(2/\delta)$ 以及吸收概率下界 $a_C(K) := \Pr[\operatorname{Bin}(K, 1/s) \ge C]$，只要 $a_C(K) > 0$，以至少 $1-\delta$ 概率对所有 $M \ge K$ 成立：

$$\Pr_{w \sim \mathcal{D}_M}\bigl[T_s(w) \ne T_t(w)\bigr] \le \frac{\rho B_\delta}{N \cdot a_C(K)}$$

该式清晰划分出三个长度区间：当 $K < C$ 时 $a_C(K)=0$，再多样本也无法保证外推；当 $K = C$ 刚跨过阈值时 $a_C(C) = s^{-C}$，所需样本量高达 $s^C N_0$；而当 $K$ 线性增至 $sC$ 时，二项分布均值与中位数重合使 $a_C(sC) \ge 1/2$，所需样本量骤降至 $2N_0$ 以内，增幅仅 $s$ 倍长度却换来至少 $s^C/2$ 倍样本削减。在固定总 Token 预算 $\mathrm{Budget} = NK$ 下，最优误差等价于最小化 $K / a_C(K)$，选取 $K = sC$ 即可达到距理论最优 2 倍以内的误差，且比 $K=C$ 省下至少 $s^{C-1}/2$ 倍误差。超过 $sC$ 后长度收益迅速饱和，新增预算应转投更多独立样本。

**5. 局部注意力扩展与匹配下界：纳入位置局部性并检验紧致性**

为刻画实际 Transformer 中的局部位置偏置（并支持归纳头等依赖相邻词元的任务），作者在每层引入窗口大小为 $W$ 的局部注意力头。此时差异自动机不再是单纯的 poDFA，而是长度 $R = W \max(L_s, L_t)$ 的后缀缓存与偏序组件的级联乘积（cache–poDFA cascade）。统计复杂度 $B$ 因参数量不变而保持不变；在长度侧，$C_0$ 乘上 $(R+1)$ 倍，单步推进变为以块长 $B_{\mathrm{blk}} = R+1$、单块成功概率 $s^{-(R+1)}$ 推进的二项过程，定性权衡规律完全保留（但 $C_1$ 轮廓界无法直接套用）。此外，作者对一般非均匀源 $P$ 定义条件吸收概率 $a(K)$，并构造多分支链状目标族 $\mathcal{F}_{C,d}$ 证明任意学习器的渐近长序列风险都满足匹配下界 $\epsilon \ge \frac{\log_2 |\mathcal{F}_{C,d}|}{8 N a(K)}$，证实了 $1/(N \cdot a(K))$ 乘性结构的本质性。

## 实验关键数据

### 主实验
论文在标准 FP32 精度、带 Post-LayerNorm 与 $1/\sqrt{D_{s,h}}$ 缩放的实际 Transformer 上，使用 Adam 优化器与逐维度二元交叉熵（BCE）训练（10 组随机种子，仅保留训练准确率达到 100% 的插值运行，每配置在 2,000 条测试串上评估，测试长度取绝对长度 $K_{\mathrm{test}}=500$ 或相对长度 $5K$），设计了三类随复杂度 $k$ 缩放的合成语言族来验证理论预测。

| 任务族 | 测试任务范围 | 教师规模随 $k$ 缩放 | 默认固定学生架构（测教师影响） | 验证的理论核心预测 |
|--------|--------------|---------------------|-------------------------------|----------------------|
| 交替语言 $L_k$ | $L_4, L_5, L_6, L_7$ | $L_t=\Theta(k), D_t=O(1), H_t=O(1), |\Sigma|=2$（块切换概率 0.05） | $L_s=6, D_s=256, H_s=1$（扫 $N$ 时 $K=86,111,135,158$） | 教师深度增大同时推高长度复杂度（线性横轴）与样本复杂度（对数横轴） |
| 字母表语言 $A_k$ | $A_{10}, A_{12}, A_{15}, A_{20}$ | $L_t=O(1), D_t=O(k), H_t=O(k), |\Sigma|=k$ | $L_s=1, D_s=360, H_s=30$（扫 $N$ 时 $K=37,47,62,89$） | 教师头数/宽度与字母表增大显著拉高达到高外推精度所需的 $K$ 与 $N$ |
| 归纳头任务 $\mathit{IH}_k$ | $\mathit{IH}_5, \mathit{IH}_6, \mathit{IH}_7, \mathit{IH}_8$ | $L_t=O(1), D_t=O(k), H_t=O(1), |\Sigma|=k$（含范围 1 局部头） | $L_s=2, D_s=256, H_s=2$（1 局部 + 1 全局；扫 $N$ 时 $K=92,144,211,292$） | 局部注意力场景下宽度、字母表与输出维度共同推高 $K$ 与 $N$ |

### 消融实验
论文进一步系统扫描了学生规模（深度 $L_s$、宽度 $D_s$、头数 $H_s$）与固定 Token 预算下的 $(N, K)$ 权衡前沿（包括控制总监督 Token 数一致的对照实验），主要结果汇总如下：

| 实验维度 | 配置 / 任务 | 实测现象 | 与理论界的对照说明 |
|----------|-------------|----------|--------------------|
| 长度-样本权衡（$L_6, A_{15}, \mathit{IH}_7$） | $5K$ 与绝对 500 长度测试；固定准确度 $\ge 0.75$ 寻最小预算，或固定预算 8k / 10k / 20k tokens 寻最高精度 | 最优 3 个配置一致落在「较大 $K$、较小 $N$」区域；固定总监督 Token 数的对照实验（Fig. 12）仍显示长上下文增益 | 与理论等误差曲线（Fig. 3）及 $K \sim sC$ 最优预算分配推论高度一致 |
| 学生深度 $L_s$ | 固定 $D_s, H_s$ 改变 $L_s$ | $L_k$ 需 $L_s \ge k-1$ 才可插值；在 $A_k$ 上加深 $L_s$ 明显损害长度泛化 | 与 $C_0, C_1$ 及 $B$ 均随深度增长的趋势相符 |
| 学生宽度 $D_s$ | 固定 $L_s, H_s$ 改变 $D_s$ | 对长度泛化几乎无负面影响，部分场景反而有助于训练 | 显示最坏情况界对学生宽度偏保守，也符合 $C_1$ 与宽度无关的特性 |
| 学生头数 $H_s$ | 固定 $L_s, D_s$ 改变 $H_s$ | 在 $L_k, \mathit{IH}_k$ 上略微有害，但在 $A_k$ 上显著提升（包括超过参考构造 $H_s > k$） | 固定 $D_s$ 增 $H_s$ 会缩小 $D_{h,s}=D_s/H_s$，从而大幅压低 $C_0$ 中的指数项 $|\mathbb{F}|^{D_{h,s}+1}$ |

### 关键发现
- **教师规模主导、学生规模钝感**：在三类任务上，增大教师复杂度都会稳定推高实现外推所需的样本量 $N$ 和训练长度 $K$；而增大过参数化学生的规模影响微弱且非单调。这验证了 G&C 界相较纯容量 ERM 界更能捕捉目标函数复杂度的重要性，同时也表明现有理论界对学生规模的依赖仍偏悲观。
- **长度增益不仅来自更多监督位置**：即便在控制「总监督 Token 位置数」完全相同的对照实验中，提高单条训练串长度 $K$ 依然显著提升 $5K$ 外推准确率，说明核心收益源于长序列让关键状态转移事件（吸收态）变得高频可观测，而非仅仅多算了梯度位置。
- **跨阈值区间的非线性陡降**：热力图显示在任务临界长度附近存在清晰的非线性拐点——略微增加训练长度即可让所需样本数大幅回落；而在超过充分覆盖长度后继续拉长序列的边际收益递减，与理论预测的三段式区间吻合。

## 亮点与洞察
- **用「差异 poDFA 高度 + 吸收概率 $a_C(K)$」打通两条泛化轴**：将传统只给全枚举截断的逻辑/自动机方法，通过随机游走的二项占优耦合转化为连续的吸收概率因子 $a_C(K)$，进而以黑盒方式无缝接入任意分布内统计泛化界（G&C 或 ERM），框架简洁且具通用性。
- **互补的双高度界 $C_0$ 与 $C_1$**：作者没有止步于单一证明路径，而是分别从「不同过去子公式计数」和「时序轮廓字典序扩张」导出两条在深度与宽度上相互制衡的界，并补齐了关于深度 $L$ 与精度 $|\mathbb{F}|$ 的线性下界，理论拼图非常完整。
- **对 LLM 预训练与合成数据配比的直接启发**：理论与实验共同指出了「少量长串胜过大量短串」的适用边界——当训练长度仍处于关键算法状态的转变窗口（$C \le K \lesssim sC$）时，优先拉长上下文能以线性成本换取指数级样本效率；一旦跨过该窗口，就应把预算转向增加独立样本多样性。

## 局限与展望
- **渐近速率而非紧致数值界**：由于界中显式包含固定精度集大小 $|\mathbb{F}|$（以及 $C_0$ 中的 $|\mathbb{F}|^{D_h+1}$），在 FP32 这类高精度设置下常数极其庞大，目前只能预测定性速率和权衡形态，尚无法算出具体模型的实用数值界；在极低比特强量化（如 INT4/FP4）训练中能否得到紧致数值界值得后续探索。
- **表达力与位置编码的限制**：固定精度 Transformer 严格弱于对数/无界精度模型（例如无法表达需要随长度增长计数精度的 MAJORITY 或有界深度 Dyck 语言），且主框架未包含绝对或旋转位置编码（RoPE），仅以窗口局部注意力近似局部位置偏置。
- **理想化学习器与真实优化动态的鸿沟**：本文分析对象是 ERM 与 G&C（依赖 100% 训练插值条件），并未直接刻画 Adam/SGD 在多层 Transformer 上的非凸优化轨迹；如何在多层设定下把参数空间体积分析与真实梯度动态结合，以及消除界对学生宽度的保守依赖，仍是开放难题。

## 相关工作与启发
- **vs Edelman et al. (2022) / Trauger & Tewari (2024) / Yang et al. (2026c)（i.i.d. 统计泛化界）**：这些工作基于覆盖数或 VC 维给出了同长度分布下 ERM 的样本复杂度界，但不涉及长度外推且高度依赖学生容量；本文以黑盒方式吸收统计界并将其推广至任意测试长度 $M \ge K$，同时用 G&C 捕捉窄教师优势。
- **vs Zhou et al. (2024) / Huang et al. (2025a)（RASP-L 与 C-RASP / Limit Transformers）**：C-RASP 表达力更强且能定性预测长度泛化，但 Yang et al. (2026a) 证明其多层定量长度界不可计算；本文限定在固定精度 Transformer（等价于 $\text{C-RASP}^+$），从而获得可计算的显式多层速率。
- **vs Yang et al. (2026a) / Zetzsche et al. (2026)（$\text{C-RASP}^+$ 定量长度界）**：同期工作针对 $\text{C-RASP}^+$ 公式大小给出确定性长度截断及指数级样本界，而本文直接面向 Transformer 架构参数 $(L, D, H, |\mathbb{F}|)$，并首次建立 $(N, K)$ 的联合乘性权衡上界与匹配下界。
- **vs Izzo et al. (2025) / Chen et al. (2025)（浅层定量长度泛化）**：前述工作仅覆盖 1–2 层浅层 Transformer 或特定 C-RASP 片段；本文将定量长度与统计泛化分析推进至任意层数的多层固定精度 Transformer。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在多层固定精度 Transformer 上统一统计泛化与长度泛化，提出乘性权衡界与匹配下界，洞见深刻。
- 实验充分度: ⭐⭐⭐⭐☆ 三类受控合成任务系统验证了教师规模、学生规模、Token 预算分配及总监督位置对照，但均为小规模合成语言且未报告量化精度扫描。
- 写作质量: ⭐⭐⭐⭐⭐ 主文直觉清晰、附录证明严谨详实，连 FAQ 和负向/紧致性反例都交代得非常坦诚。
- 价值: ⭐⭐⭐⭐⭐ 为理解长上下文训练的数据效率与 Token 预算分配提供了坚实的理论坐标，方法论对序列学习理论极具参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Quantitative Bounds for Length Generalization in Transformers](../../ICLR2026/learning_theory/quantitative_bounds_for_length_generalization_in_transformers.md)
- [\[ICLR 2027\] "Deep lifts": Neural networks can generalize even with the dumbest optimizer](deep_lifts_neural_networks_can_generalize_even_with_the_dumbest_optimizer.md)
- [\[ICLR 2027\] Compositional Generalization in Autoregressive Models via Logit Composition](compositional_generalization_in_autoregressive_models_via_logit_composition.md)
- [\[ICLR 2027\] Learnability and Competition in High-Dimensional Multi-Component ICA](learnability_and_competition_in_high-dimensional_multi-component_ica.md)
- [\[ICLR 2026\] Memorizing Long-tail Data Can Help Generalization Through Composition](../../ICLR2026/learning_theory/memorizing_long-tail_data_can_help_generalization_through_composition.md)

</div>

<!-- RELATED:END -->
