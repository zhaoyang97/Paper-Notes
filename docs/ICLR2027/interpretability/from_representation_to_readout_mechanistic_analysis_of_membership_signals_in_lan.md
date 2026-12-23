---
title: >-
  [论文解读] From Representation to Readout: Mechanistic Analysis of Membership Signals in Language Models
description: >-
  [ICLR 2027][可解释性][成员推理攻击] 本文提出 DUG 逐层信息分解框架（可解码信息分数、已用信息分数与读出可达性差距）并结合双重差分与激活修补，揭示了 SFT 同时改变成员样本的内部表示与读出、而基于 RL 的成员推理攻击主要通过选择性豁免读出抑制来放大成员信号，同时证明在奖励不依赖参考解的 RLVR 污染中行为级成员差异与似然级 MIA 信号会发生解耦。
tags:
  - "ICLR 2027"
  - "可解释性"
  - "成员推理攻击"
  - "机制可解释性"
  - "表示与读出分解"
  - "激活修补"
  - "RLVR 数据污染"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/interpretability/from_representation_to_readout_mechanistic_analysis_of_membership_signals_in_lan/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/interpretability/from_representation_to_readout_mechanistic_analysis_of_membership_signals_in_lan/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# From Representation to Readout: Mechanistic Analysis of Membership Signals in Language Models

**会议**: ICLR 2027  
**arXiv**: [2610.41445](https://arxiv.org/abs/2610.41445)  
**OpenReview**: [https://openreview.net/forum?id=urcLHSoYdD](https://openreview.net/forum?id=urcLHSoYdD)  
**领域**: 可解释性  
**关键词**: 成员推理攻击, 机制可解释性, 表示与读出分解, 激活修补, RLVR 数据污染  
**网页版**: [https://papernotes.org/ICLR2027/interpretability/from_representation_to_readout_mechanistic_analysis_of_membership_signals_in_lan/](https://papernotes.org/ICLR2027/interpretability/from_representation_to_readout_mechanistic_analysis_of_membership_signals_in_lan/)  

## 一句话总结
本文提出 DUG 逐层信息分解框架（可解码信息分数、已用信息分数与读出可达性差距）并结合双重差分与激活修补，揭示了 SFT 同时改变成员样本的内部表示与读出、而基于 RL 的成员推理攻击主要通过选择性豁免读出抑制来放大成员信号，同时证明在奖励不依赖参考解的 RLVR 污染中行为级成员差异与似然级 MIA 信号会发生解耦。

## 研究背景与动机
成员推理攻击（Membership Inference Attack, MIA）用于判断某条样本是否曾出现在大语言模型的训练语料中，是数据隐私审计与基准污染检测的核心手段。早期方法主要依赖模型输出层的损失、困惑度等行为统计量；近期主动式方法则进一步通过监督微调（SFT）或强化学习（RL，如 ADRA / ADRA+）修改目标模型权重以诱发潜藏的成员信号。与此同时，围绕 LLM 记忆（memorization）的白盒可解释性研究虽已证实记忆内容在内部存在可定位、可引导的表示，但这些工作大多以「能否逐字复现训练文本」为视角，极少直接对比成员与非成员样本，更没有回答这些训练干预究竟在模型内部改变了什么。

这一空白背后的核心矛盾在于：模型最终呈现的成员信号既可能源于「内部表示里多存了成员信息」，也可能源于「原本就存在的信息被读出头（unembedding）更充分地暴露出来」。仅靠二分类线性探针（binary probing）虽能在 WikiMIA-2024-Hard（峰值 AUROC 0.78）与 Tulu3 后训练子集上检测到成员信号的线性可分性，却既无法区分表示写入与读出暴露，在小样本轻度污染场景下分辨率也严重不足（如 Olympia Math 上二分类探针 AUROC 仅 0.30–0.55，看不出 SFT 带来的变化）。此外，工业界更常见的是奖励只看最终答案、完全不接触参考解题过程的 RLVR（可验证奖励强化学习）后训练污染，其内部机制与基于参考文本重构的主动 RL 攻击是否一致同样未知。

针对这一问题，作者将分析粒度从整句二分类下沉到目标序列的逐词预测信息，区分「残差流里线性探针能读出多少目标词信息」与「模型自身固定 unembedding 实际用到了多少」。**核心 idea：构建逐层的 DUG 三指标体系（可解码信息 $D$、已用信息 $U$ 与读出差距 $G=D-U$），配合成员/非成员双重差分（DiD）剥离通用训练漂移，再用激活引导与激活修补对不同训练范式下的成员信号形成机制进行因果定位。**

## 方法详解

### 整体框架
整个机制分析管线以基座模型 $\theta_0$ 与经特定训练过程得到的模型 $\theta_a$（SFT、ADRA/ADRA+ 或 RLVR）为输入，在共享的成员集 $\mathcal{M}$ 与非成员集 $\mathcal{N}$ 上对上下文与目标后缀做 teacher-forcing，抽取每层残差流激活与下一目标词的配对样本。管线依次执行四个核心环节：先在受限词表上做分层交叉拟合得到 DUG 三项逐层信息分数，再通过双重差分隔离出纯粹的成员特异性变化，随后在一般化 RLVR 污染与激活引导测试中检验信号的适用边界，最后借助双向激活修补将成员特异性效应因果定位到具体的中间层区间。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["基座模型与训练后模型<br/>在成员/非成员后缀上 Teacher-Forcing"] --> B["DUG 逐层信息分解<br/>线性探针 D / Logit Lens U / 读出差距 G"]
    B --> C["双重差分成员效应隔离<br/>成员变化减去非成员变化 DiD"]
    C -->|对比监督依赖度| D["RLVR 污染与激活引导检验<br/>行为-似然解耦与线性方向稳定性"]
    C -->|因果层位定位| E["双向激活修补<br/>前向/反向替换后缀残差流"]
    D --> F["机制结论：表示写入 vs 读出放大"]
    E --> F
```

### 关键设计

**1. DUG 逐层信息分解：将目标词预测信息拆分为表示编码与模型读出**

为了解决二分类探针既混杂表示与读出、又在轻度污染下灵敏度不足的问题，作者把每个问题的目标序列按 token 拆成「前一位残差流向量 → 当前真实目标词」的样本对，并以问题为分组做 $K$ 折（$K=5$）GroupKFold 交叉拟合。在每个折上先拟合一个仅含偏置项的空基线（null baseline），其交叉熵 $\mathcal{L}_{\mathrm{null}}$ 仅反映目标词的边缘频率分布。随后在每层 $\ell$ 上训练线性探针 $q_\phi(y \mid h)$ 衡量残差流中**可解码信息分数** $D(\ell)$，同时保持模型自身的最终层归一化 $\mathrm{LN}_f$ 与词表反嵌入矩阵 $W_U$ 冻结，用 logit lens 计算模型自身**已用信息分数** $U(\ell)$，二者之差即为**读出可达性差距** $G(\ell)$：

$$D(\ell) = \frac{1}{|\mathcal{S}_{\mathrm{ev}}|}\sum_{i\in\mathcal{S}_{\mathrm{ev}}}\!\big[\mathcal{L}_{\mathrm{null}}(y_i^\star)-\mathcal{L}_\phi^{(\ell)}(y_i^\star)\big], \quad U(\ell) = \frac{1}{|\mathcal{S}_{\mathrm{ev}}|}\sum_{i\in\mathcal{S}_{\mathrm{ev}}}\!\big[\mathcal{L}_{\mathrm{null}}(y_i^\star)-\mathcal{L}_{\mathrm{lens}}^{(\ell)}(y_i^\star)\big], \quad G(\ell) = D(\ell) - U(\ell)$$

这里刻意采用冻结参数的 logit lens 而非 tuned lens，原因有二：一是 tuned lens 的仿射变换器会拟合末层分布，从而吸收后续层的计算，导致全层出现 $U_{\mathrm{tuned}} > D$（$G$ 恒负）；二是其可训练偏置项会捕获成员与非成员在末层置信度上的折级差异，甚至在几乎不含成员信息的第 0 层就人为制造出 0.196 nats 的虚假成员差距（末层才降至 0.005 nats）。此外，由于在全词表（如 Qwen2-7B 的 152,064 维）上拟合探针会严重过参数化，三者统一在「当前数据集后缀词池 + 1 个 UNK 类」的受限输出空间上计算，确保 $D$、$U$、$G$ 严格可比。

**2. 双重差分成员效应隔离：从整体训练漂移中剥离成员特异性变化**

继续微调或强化学习会整体改变模型的表示与输出分布（例如 RL 训练往往会普遍压低参考后缀的 logit lens 得分），如果直接看训练后模型在成员上的绝对分数，极易把通用分布偏移误判为记忆增强。作者先对每道题 $p$ 计算训练前后的分数变化 $\Delta X_p(\ell) = X(\ell,p;\theta_a) - X(\ell,p;\theta_0)$，再取成员集与非成员集平均变化之差作为双重差分（Difference-in-Differences, DiD）：

$$\mathrm{DiD}[X](\ell) = \frac{1}{|\mathcal{M}|}\sum_{p\in\mathcal{M}}\Delta X_p(\ell) - \frac{1}{|\mathcal{N}|}\sum_{p\in\mathcal{N}}\Delta X_p(\ell)$$

由于 DiD 对指标具有线性性，$\mathrm{DiD}[G] = \mathrm{DiD}[D] - \mathrm{DiD}[U]$ 天然成立，且当 RL 攻击从 SFT（1 epoch）权重出发时，将曲线与 SFT（1 epoch）相减即可直接分离出纯 RL 阶段的净效应。这一设计让作者发现了两类训练范式的本质分化：SFT 会同步推高 $\mathrm{DiD}[D]$ 与 $\mathrm{DiD}[U]$，而 ADRA/ADRA+ 虽然在整体上大幅抑制读出（$\Delta U$ 低至 $-0.83$ nats），但对成员样本的抑制明显弱于非成员，从而产生显著为正的 $\mathrm{DiD}[U]$ 而 $\mathrm{DiD}[D]$ 几乎不变。

**3. RLVR 污染与激活引导检验：划定似然信号与线性引导的边界**

为检验上述读出放大机制是否只适用于「奖励直接依赖参考答案文本 $y^\star$」的主动攻击，作者构建了暴露量与 SFT 1–2 epoch 严格对齐的 RLVR 污染实验：将 64 道 MATH-500 成员题混入 640 条 GRPO 训练提示（占比 10%），奖励仅检验生成结果的最终答案符号等价性与 `\boxed{}` 格式，完全不接触参考解题文本 $y^\star$。结果显示成员与非成员在答题准确率上拉开显著行为差距，但参考解交叉熵同步上升且组间差不足 0.01 nats，令基于似然的 MIA 失效。另一方面，作者还测试了能否在推理期用单线性方向激活引导替代 RL 权重修改：对 SFT 在第 24 层提取的成员-非成员均值差方向具备 0.96 的自助法一致性，但单层注入在后续层衰减至仅剩 5%（随机方向为 75%），必须跨第 24–27 层持续注入才能把 AUROC 温和推到 0.60；而对 RL-based MIA 无论在全残差流、LoRA 子空间还是 $\Delta h$ 主成分上提取，方向一致性均仅 0.44–0.54，因为占方差 78–95% 的主导移位方向为成员与非成员共享，表明 RL 的读出选择性豁免并非单一线性方向所能刻画。

**4. 双向激活修补：将 RL 读出效应因果定位至中间层**

DUG 与 DiD 属于观测性关联分析，无法确认成员特异性读出效应究竟在哪些层真正形成。作者因此设计了双向后缀激活修补：在相同输入下并行前向运行 $\theta_0$ 与 $\theta_a$，仅在第 $\ell$ 层的目标后缀位置双向互换残差流，得到前向修补模型 $\theta_{\mathrm{fwd},\ell}$（基座模型换入训练后激活）与反向修补模型 $\theta_{\mathrm{rev},\ell}$（训练后模型换回基座激活），并用全词表负交叉熵 $-L_{\mathrm{out}}$ 的双重差分定义前向与反向修补比例：

$$R_{\mathrm{fwd}}(\ell) = \frac{\mathrm{DiD}[-L_{\mathrm{out}}](\theta_{\mathrm{fwd},\ell})}{\mathrm{DiD}[-L_{\mathrm{out}}]}, \qquad R_{\mathrm{rev}}(\ell) = \frac{\mathrm{DiD}[-L_{\mathrm{out}}](\theta_{\mathrm{rev},\ell})}{\mathrm{DiD}[-L_{\mathrm{out}}]}$$

若 $R_{\mathrm{fwd}}(\ell) - R_{\mathrm{rev}}(\ell) < 0$，说明到第 $\ell$ 层为止成员特异性效应尚未形成（仍需后续层产生）；若显著大于 0，说明该效应在第 $\ell$ 层前已基本建立。借此可将 RL-based MIA 的因果形成窗口精确锁定在中间层。

### 损失函数 / 训练策略
探针拟合采用 5 折按题分组交叉验证，在 AIME（1,328 类）和 Olympia Math（2,630 类）上使用满秩线性探针，在 WikiMIA-2024-Hard（6,005 类）上将秩上限设为 $r=256$ 以防过拟合；每层权重衰减系数从 $\{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$ 中挑选能使打乱标签对照满足 $|D_{\mathrm{shuffle}}| \le 0.05 H_{\mathrm{pool}}$（对应三数据集阈值 0.270 / 0.295 / 0.338 nats）的最小值，置信区间由 1,000 次问题级独立自助采样估计。在 RLVR 案例中，每个提示采样 $G=32$ 条轨迹，奖励为 $r^{(i)} = \mathbf{1}[\mathrm{verify}(\hat{y}^{(i)}, a^\star)] + 0.05\,\mathbf{1}[\hat{y}^{(i)}\text{ contains }\texttt{\textbackslash boxed\{\}}]$，使用 GRPO 组归一化优势优化，每步 64 条提示、10 步为一个数据池 epoch（第 10 / 20 步与 SFT 1 / 2 epoch 暴露次数严格对齐），训练至策略熵降至第 1 步一半以下。

## 实验关键数据

### 主实验
主实验覆盖受控后训练污染（Tulu2-7B 于 AIME、Olympia Math）、预训练时间切分（Qwen2-7B 于 WikiMIA-2024-Hard）以及一般化 RLVR 污染（Qwen2-7B 于 MATH-500）。下表汇总了 MATH-500 上等暴露量 SFT 与 RLVR 的似然 MIA 性能（原文 Table 1）以及跨设定 DUG 双重差分核心指标：

| 设定 / 模型 | Loss AUROC ($\Delta$) | Min-k% AUROC ($\Delta$) | 深层 $\mathrm{DiD}[D]$ | 深层 $\mathrm{DiD}[U]$ | 核心现象 |
|-------------|----------------------|------------------------|------------------------|------------------------|----------|
| MATH-500 Base ($\theta_0$) | 0.491 (–) | 0.492 (–) | 0.000 | 0.000 | 成员与非成员不可区分 |
| MATH-500 SFT 1ep | 0.661 (+0.170) | 0.683 (+0.191) | – | – | 单轮直接拟合显著提升 MIA |
| MATH-500 SFT 2ep | 0.908 (+0.417) | 0.916 (+0.424) | +0.042 | +0.182 | 表示与读出均产生明显成员偏移 |
| MATH-500 RLVR (mid, step 10) | 0.493 (+0.002) | 0.490 (-0.002) | – | – | 似然 MIA 接近随机 |
| MATH-500 RLVR (later, step 20) | 0.494 (+0.003) | 0.500 (+0.008) | +0.002 | +0.028 | 行为准确率差扩大至 +0.082，但似然无成员特异信号 |
| AIME ADRA+ (Tulu2-7B) | – | – | ≈0 | +0.18 (+0.185) | 整体读出被抑制，但成员获选择性豁免 |
| Olympia Math ADRA+ (Tulu2-7B) | – | – | ≈0 | +0.20 | 相对 SFT 1ep 计算仍保持 +0.20 nats |

### 消融实验
下表汇总了本文围绕机制定位与对照设计的三组关键诊断实验（RLVR 分层漂移 Table 2、激活修补窗口及窗口下层 $\mathrm{DiD}[D]$ Table 3、激活引导与 Tuned Lens 对照）：

| 诊断维度 / 配置 | 关键指标数值 | 机制解读 |
|----------------|-------------|----------|
| RLVR 分层漂移（L8 → L16 → L28） | $\Delta D$: $-0.010 \to -0.014 \to -0.083$；$\Delta U$: $+0.079 \to +0.217 \to -0.525$ | RLVR 剧烈重塑表征读出（末层 $-0.53$ vs SFT $-0.13$），但对成员/非成员一视同仁 |
| 激活修补 $R_{\mathrm{fwd}}-R_{\mathrm{rev}}$（L8） | AIME $[-1.410, -0.481]$；Olympia Math $[-1.201, -0.627]$ | 第 8 层显著为负，成员特异性读出效应尚未形成 |
| 激活修补 $R_{\mathrm{fwd}}-R_{\mathrm{rev}}$（L20） | Olympia Math $[+0.307, +0.931]$；AIME $[-3.036, +0.594]$（分母近零） | 效应在 Olympia Math 上于第 8–20 层之间形成，AIME 于第 8 层之后形成 |
| 修补窗口下层 $\mathrm{DiD}[D]$（L4 / L8） | AIME L4 $-0.0013$（过零）、L8 $+0.0218$；Olympia L4 $+0.0005$、L8 $-0.0045$（均过零） | 4 个单元中 3 个不显著，说明中间层主要放大已有信号的读出（AIME L8 含少量存储贡献） |
| 激活引导（SFT vs RL-based MIA） | SFT 一致性 0.96（L24–27 持续注入 AUROC 0.60）；RL 一致性 0.44–0.54 | RL 的成员读出效应不构成稳定单线性方向，$\Delta h$ 主方向（78–95% 方差）由两类样本共享 |
| Tuned Lens vs Logit Lens 对照 | Tuned Lens 第 0 层虚假成员差 0.196 nats（末层 0.005 vs Logit Lens 0.004） | 可训练读出头会引入非表征来源的成员偏差，验证了冻结 Logit Lens 的必要性 |

### 关键发现
- **SFT 与 RL-based MIA 的机制分野**：整体上训练对可解码信息影响有限（$\Delta D \in [-0.10, +0.05]$ nats），主要改变读出（$\Delta U \in [-0.75, +0.25]$ nats，RL 后期甚至低至 $-0.83$ nats）。按成员拆分后，SFT 随 epoch 增加同步拉大 $\mathrm{DiD}[D]$ 与 $\mathrm{DiD}[U]$；而 ADRA/ADRA+ 的核心机制是「整体抑制读出 + 对成员样本选择性豁免」，表现为显著正的 $\mathrm{DiD}[U]$ 与接近零的 $\mathrm{DiD}[D]$。
- **RLVR 污染中的行为-似然解耦**：RLVR 并非训练无效（数据池准确率由 54.9% 升至 71.8%，59/64 成员获得非零优势更新），且在行为层面已显现明显成员差异——采样 32 次准确率上，成员由 0.141 升至 0.170、非成员由 0.132 降至 0.088，差距从 0.009 扩至 0.082（95% CI $[+0.008, +0.159]$）。但由于奖励仅看最终答案而不依赖参考解题文本 $y^\star$，成员与非成员在 $y^\star$ 上的损失同步上升（第 10 步 $+0.24$、第 20 步 $+0.56$ nats），组间差不足 0.01 nats（对比 SFT 的 $-0.16$ nats），导致 Loss 与 Min-k% MIA 全面失灵。
- **预训练场景下 RL 放大效应更弱**：在 WikiMIA-2024-Hard 上，SFT 复现了主实验结论，而 ADRA+ 的读出放大明显偏弱。作者归因于两点：预训练期建立的信号本身更难被后续 RL 放大，且 ADRA+ 依赖的 Min-K%++ 先验在该数据集上 AUROC 仅 50.6（远低于 AIME 的 78.3 与 Olympia Math 的 60.2），门控退化为随机。

## 亮点与洞察
- **用逐词 DUG + 双重差分把「记忆」拆成可观测的表示写入与读出暴露**：相比传统二分类探针只回答「能不能分出来」，DUG 在统一受限词表和同一空基线下直接对比线性探针与冻结 logit lens，再用 DiD 消除通用训练漂移，清晰揭示了 ADRA+ 并非「新写了成员知识」，而是通过「成员选择性免受读出抑制」来放大信号。
- **对 Tuned Lens 偏差的敏锐方法论纠偏**：附录 B 实证指出 tuned lens 不仅因吸收后续层计算让 $G$ 恒负，更会借由偏置项把末层置信度差异倒灌进第 0 层（制造 0.196 nats 虚假成员差）。这一发现对所有使用可训练解码器做白盒隐私或污染审计的工作都具有直接警示意义。
- **揭示似然 MIA 的监督依赖边界，可迁移至非似然污染审计设计**：RLVR 案例说明似然类 MIA 的灵敏度并不取决于「是不是 RL」，而取决于「训练信号是否直接作用于 MIA 所测量的参考文本 $y^\star$」。这一洞见直接指明了 RLVR/推理模型时代的审计方向——应转向基于行为一致性、推理轨迹结构收敛或回答分布偏移的非似然检测器。

## 局限与展望
- **实验规模与模型代际较保守**：为了保证受控污染下基座模型此前未见过评测题，作者选用了较早期的 7B 基座模型（Tulu2-7B、Qwen2-7B）和较小样本量（AIME 每种子 32 题、Olympia Math 与 MATH-500 成员/非成员各 64 题），在大参数量前沿模型与重度污染场景下的扩展性尚未验证。
- **因果定位的粒度与分母稳定性仍有限**：激活修补仅测试了层级别（重点报告 L8 与 L20）的整体残差流替换，未进一步细化到具体注意力头或 MLP 子模块；且 AIME 上由于 $\mathrm{DiD}[-L_{\mathrm{out}}]$ 分母接近零，L20 修补比例置信区间极宽（$[-3.036, +0.594]$），未能给出与 Olympia Math 同等清晰的上限边界。
- **仅覆盖似然类 MIA，未纳入行为/结构类检测器**：RLVR 案例只评估了 Loss 与 Min-k% 两类似然攻击，对于近期针对 RLVR 提出的策略坍缩或推理结构收敛类非似然检测方法，其对应的内部表示与读出机制仍留待后续探索。

## 相关工作与启发
- **vs ADRA / ADRA+ (Yin et al., 2026)**：ADRA 系列提出用主动 RL 重构来诱发潜藏成员信号，本文则在其基础上打开黑盒，证明 ADRA/ADRA+ 并不显著改变可解码信息 $D$，而是靠中间层（L8–L20）对成员样本的读出抑制豁免产生信号，且该效应受 Min-K%++ 先验质量制约。
- **vs Tuned Lens (Belrose et al., 2025)**：Tuned Lens 通常被视为比 Logit Lens 更平滑的逐层解码工具，但本文证明在成员推理这类对比两组样本差异的机制分析中，可训练仿射层会把末层置信度差异泄露到浅层，冻结的 Logit Lens 反而是更干净的读出探针。
- **vs RLVR 污染检测研究 (Tao et al., 2025; Zhang et al., 2026; Liu et al., 2026)**：已有工作指出 RLVR 可通过策略坍缩或推理结构收敛暴露成员身份，本文从另一侧补齐了机制解释——当奖励只看最终答案时，行为层面确实出现显著成员准确率差，但参考解似然与深层 $\mathrm{DiD}[D/U]$ 几乎无成员特异偏移，解释了为何传统似然 MIA 在 RLVR 下失效。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次将「表示可解码性 vs 读出可达性」的逐词信息分解与双重差分系统引入成员推理机制分析，视角清晰且抓住了关键盲区。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 SFT、主动 RL 攻击、预训练切分与一般化 RLVR 污染，并辅以激活引导、激活修补和 Tuned Lens 对照，唯一遗憾是模型尺寸仅限 7B 且样本量偏小。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑递进极为顺畅，从二分类探针的局限自然引出 DUG，再层层推进到 RLVR 解耦、引导失败与因果定位，统计检验规范严谨。
- 价值: ⭐⭐⭐⭐☆ 对 LLM 隐私审计、基准污染检测与机制可解释性交叉领域都提供了可复用的诊断工具与清晰的方法论警示。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Mechanistic Interpretability of Emotion Inference in Large Language Models](../../ACL2025/interpretability/mechanistic_interpretability_of_emotion_inference_in_large_language_models.md)
- [\[ICLR 2026\] On the Predictive Power of Representation Dispersion in Language Models](../../ICLR2026/interpretability/on_the_predictive_power_of_representation_dispersion_in_language_models.md)
- [\[ICLR 2027\] A Theory of Platonic Representations in Language Models](a_theory_of_platonic_representations_in_language_models.md)
- [\[ACL 2026\] Preference Heads in Large Language Models: A Mechanistic Framework for Interpretable Personalization](../../ACL2026/interpretability/preference_heads_in_large_language_models_a_mechanistic_framework_for_interpreta.md)
- [\[ACL 2026\] Fine-Grained Analysis of Shared Syntactic Mechanisms in Language Models](../../ACL2026/interpretability/fine-grained_analysis_of_shared_syntactic_mechanisms_in_language_models.md)

</div>

<!-- RELATED:END -->
