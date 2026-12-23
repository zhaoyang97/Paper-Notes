---
title: >-
  [论文解读] TSFMAudit: Data Contamination Auditing in Forecasting Time Series Foundation Models
description: >-
  [ICLR 2027][时间序列][时间序列基础模型] 针对时间序列基础模型（TSFM）预训练数据污染难以检测的问题，本文提出 TSFMAudit，通过短程微调探针提取“损失下降快而主干参数位移小”的适应效率信号，并借助无时序预训练暴露的参照模型组消除数据集固有难度偏差，在 6 个 TSFM 和 187 个数据集上显著优于 10 个迁移自 LLM 的审计基线。
tags:
  - "ICLR 2027"
  - "时间序列"
  - "时间序列基础模型"
  - "数据污染审计"
  - "微调探针动态"
  - "参照模型去偏"
  - "零误报校准"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/time_series/tsfmaudit_data_contamination_auditing_in_forecasting_time_series_foundation_mode/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/time_series/tsfmaudit_data_contamination_auditing_in_forecasting_time_series_foundation_mode/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# TSFMAudit: Data Contamination Auditing in Forecasting Time Series Foundation Models

**会议**: ICLR 2027  
**arXiv**: [2605.26161](https://arxiv.org/abs/2605.26161)  
**代码**: [https://github.com/kkevin117/TSFMAudit](https://github.com/kkevin117/TSFMAudit)  
**领域**: 时间序列  
**关键词**: 时间序列基础模型, 数据污染审计, 微调探针动态, 参照模型去偏, 零误报校准  
**网页版**: [https://papernotes.org/ICLR2027/time_series/tsfmaudit_data_contamination_auditing_in_forecasting_time_series_foundation_mode/](https://papernotes.org/ICLR2027/time_series/tsfmaudit_data_contamination_auditing_in_forecasting_time_series_foundation_mode/)  

## 一句话总结
针对时间序列基础模型（TSFM）预训练数据污染难以检测的问题，本文提出 TSFMAudit，通过短程微调探针提取“损失下降快而主干参数位移小”的适应效率信号，并借助无时序预训练暴露的参照模型组消除数据集固有难度偏差，在 6 个 TSFM 和 187 个数据集上显著优于 10 个迁移自 LLM 的审计基线。

## 研究背景与动机
时间序列基础模型（Time Series Foundation Models，TSFMs）近年来在金融、交通、医疗等跨领域预测任务中表现突出，但其预训练语料与主流评测基准（如 GIFT-Eval、Monash、TSFM-Bench 等）高度共享公共数据源。更棘手的是，时间序列的污染常常是非故意且隐蔽的：同一底层信号经过缩放、重命名、重切窗口等预处理后仍保留几乎一致的动态结构（例如 Monash 中的 `Elecdemand` 只是 Australian Electricity Demand 按 $1/1000$ 缩放的子集），从而在无形中虚高零样本预测性能。

尽管大语言模型（LLM）领域已有 n-gram 重叠检测、记忆抽取、困惑度阈值以及基于影子模型的成员推理攻击（MIA，如 LiRA）等成熟审计方案，但这些方法都无法直接迁移到 TSFM。时间序列是连续且异质的数值信号，既无法做离散 token 的精确字面匹配，又常缺乏完整的预训练语料文档；静态低损失或困惑度同样不可靠，因为强季节性或平滑趋势的简单序列即便从未见过也能取得极低误差；而为 TSFM 复现大规模预训练以构造影子模型在算力上几乎不可行。

本文跳出静态损失与语料比对的局限，从模型在目标数据集上的微调学习动态切入：如果候选模型在预训练中已编码过该数据集的特定预测结构，那么微调时往往表现为“异常高效”的适应——损失下降得更快，而主干参数却只需极小幅度的移动。为了剥离“数据集本身太容易”带来的混淆，**核心 idea：以短程微调探针提取候选模型的损失下降与参数位移比值（适应效率），并与一组未接触过时序预训练的参照模型做逐轮差值/比值去偏，再经保守零误报（FP-0）校准输出数据集级污染风险判定。**

## 方法详解

### 整体框架
TSFMAudit 将数据集级污染审计建模为“探针微调 → 参照去偏 → 保守校准”的三阶段流程。给定候选 TSFM 与待审计数据集，先在统一的短程微调协议下分别对候选模型和 4 个无时序预训练暴露的参照模型运行 $T_{\mathrm{probe}}$ 轮梯度更新，记录每轮的预测损失与参数位移轨迹；随后将候选与参照轨迹汇总为适应动态特征，通过逐元素差值与比值构造去偏表示并输入轻量逻辑回归打分器；最后基于验证集 MCC 选定最佳探针轮次，并按“宁可漏报、绝不冤枉干净数据集”的 FP-0 阈值输出二元污染判定。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["候选 TSFM + 待审计数据集<br/>+ 4 个无时序预训练参照模型"] --> B["探针适应轨迹与适应效率<br/>统一微调 10 轮记录损失与参数位移"]
    B --> C["参照模型去偏与特征融合<br/>逐轮计算候选-参照差值与比值"]
    C --> D["轮次选择与保守 FP-0 校准<br/>验证集 MCC 选轮次 + 干净集最大分定阈值"]
    D --> E["数据集级污染风险分数<br/>与二元审计判定"]
```

### 关键设计

**1. 探针适应轨迹与适应效率：捕捉污染带来的“低代价快速适应”**

静态预探针损失 $\ell_0$ 容易把本来就平滑易预测的干净序列误判为污染，因为它在单一时刻上无法区分“本来就简单”和“模型曾经记住过”。TSFMAudit 改为在待审计数据集上对候选模型执行 $T_{\mathrm{probe}}=10$ 轮 AdamW 微调探针（每次审计新数据集前都将模型重置回同一初始权重，且所有历史-预测窗口均按上下文自身均值和标准差做 z-score 标准化以消除量纲差异），并在每轮记录预测均方损失 $\ell_t$ 以及主干参数相对于初始权重的累积 $\ell_2$ 位移 $w_t = \|\bm{\theta}^{\mathrm{bb}}_t - \bm{\theta}^{\mathrm{bb}}_0\|_2$。

为了量化“掉损失快、动参数少”这一异常适应效率，论文在每个探针轮次 $t$ 定义相对损失降幅 $d_t$ 和适应效率 $a_t$：

$$d_t = \frac{\ell_0 - \ell_t}{\ell_0 + \varepsilon_{\ell}}, \qquad a_t = \frac{d_t}{w_t + \varepsilon_{\mathrm{ae}}}$$

其中 $\varepsilon_{\ell}, \varepsilon_{\mathrm{ae}} > 0$ 为数值稳定项（默认 $10^{-6}$）。将三者拼接得到每个轮次的轨迹摘要 $\mathbf{x}_t(\mathcal{D}) = [w_t, d_t, a_t]$。若模型在预训练阶段已内化该数据的局部模式，微调时只需微调极少参数即可大幅压低误差，因而 $a_t$ 会显著偏高；特征消融也证实 $a_t$ 是单特征中最强的污染指示器。

**2. 参照模型去偏与特征融合：剥离数据集固有难度偏差**

即便引入适应效率，单一候选模型的动态仍会受到数据集本身难易度的牵制——极其规则的序列会让任何模型都适应得很快。受 ConStat 等参照检验思路启发，TSFMAudit 构建了一个包含 4 个无时序预训练暴露模型的参照组 $\mathcal{R}$：随机初始化从零训练的轻量卷积模型 `ScratchCNN`、随机初始化自注意力模型 `ScratchTransformer`、非参数统计聚合基线 `Stat`（如 ETS），以及基于自然图像掩码自编码器迁移、未接触过时序预训练语料的 `VisionTS`。

在完全相同的微调探针协议下，每个参照模型 $r$ 都会产出对应的轨迹摘要 $\mathbf{x}_t^{(r)}(\mathcal{D})$。TSFMAudit 逐轮计算候选模型与每个参照模型的逐元素差值与比值：

$$\bm{\Delta}_t^{(r)}(\mathcal{D}) = \mathbf{x}_t(\mathcal{D}) - \mathbf{x}_t^{(r)}(\mathcal{D}), \qquad \bm{\rho}_t^{(r)}(\mathcal{D}) = \mathbf{x}_t(\mathcal{D}) \oslash \left(\mathbf{x}_t^{(r)}(\mathcal{D}) + \varepsilon_{\mathrm{ref}}\mathbf{1}\right)$$

随后将所有参照模型的差值与比值拼接为 $6|\mathcal{R}|$ 维去偏表示（即主配置 `All Ref`；若额外拼入候选原始动态特征则为 `All Ref+Det`），输入带标准化前端的轻量逻辑回归打分器 $g_t$（采用 `liblinear` 求解器与类别平衡权重），利用公开文档整理的代理污染标签 $\widetilde{C}(f_{\bm{\theta}}, \mathcal{D}) \in \{0,1\}$ 拟合该轮次的污染概率。由于四个参照模型覆盖了卷积、注意力、统计外推和视觉预训练四种不同归纳偏置，拼接它们的相对特征能够稳定抵消不同数据分布带来的难度波动。

**3. 轮次选择与保守 FP-0 校准：在类不平衡下严控误报**

不同模型在微调初期与中后期的记忆释放节奏不同，直接固定最后一个轮次并非最优。TSFMAudit 在验证集上逐一评估各轮次打分器 $\{g_t\}_{t=1}^{T_{\mathrm{probe}}}$，选择马修斯相关系数（MCC）最高的轮次作为最终打分器 $g^{\ast}$。

将连续分数转为二元“是否污染”结论时，论文遵循保守的“不冤枉无辜（do-not-accuse-the-innocent）”原则：仅基于验证集中已知干净的数据集集合 $\mathcal{V}_{\mathrm{clean}}$，取它们在 $g^{\ast}$ 上的最大得分作为决策阈值 $\tau$（即 FP-0 协议；更一般地，FP-$k$ 取第 $k+1$ 大干净分）：

$$\tau = \max_{\mathcal{D} \in \mathcal{V}_{\mathrm{clean}}} g^{\ast}\!\left(\{\bm{\Delta}_t^{(r)}(\mathcal{D}), \bm{\rho}_t^{(r)}(\mathcal{D})\}_{r=1}^{|\mathcal{R}|}\right)$$

只有当待审计数据集的得分严格高于 $\tau$ 时才判定为污染。这种校准虽会牺牲部分召回率，但在实际基准审计中能强力压制假阳性，避免对清白模型作出错误指控。

### 损失函数 / 训练策略
探针阶段统一采用预测均方误差（MSE）损失、AdamW 优化器（权重衰减 $0.01$、梯度裁剪上限 $1.0$）、批大小 $4$、上下文与预测长度 $(L, H) = (128, 24)$，共探测 $T_{\mathrm{probe}} = 10$ 轮；除 `TimesFM2.0` 为稳定训练采用学习率 $10^{-4}$ 外，其余模型默认使用 $10^{-3}$。审计打分器采用 30 次重复划分评估，默认启用 `group_split=family` 按数据集家族分组划分，防止同一数据家族的变体跨划分泄漏；校准集优先采样约 80% 的干净样本并按 1:1 比例搭配污染样本。

## 实验关键数据

### 主实验
在 6 个候选 TSFM（`Chronos`、`TiRex`、`TimesFM2.0`、`Kairos`、`Moirai1`、`Moirai2`）与来自 GIFT-Eval 及 GIFT-Eval Pretrain 过滤后的 137 个数据集上，采用 FP-0 校准与家族级划分（30 次重复，Model-MACRO 平均）的结果如下：

| 方法类别 | 方法 | MCC $\uparrow$ | Macro-F1 $\uparrow$ | Bal.Acc $\uparrow$ |
|----------|------|----------------|---------------------|--------------------|
| 静态基线 | Raw Loss ($\ell_0$) | $0.044 \pm 0.123$ | $0.342 \pm 0.255$ | $0.528 \pm 0.054$ |
| 静态基线 | Loss Drop Rate ($d_{T_{\mathrm{probe}}}$) | $0.055 \pm 0.070$ | $0.346 \pm 0.217$ | $0.522 \pm 0.061$ |
| LiRA 迁移 | LiRA Ratio (VisionTS, 最优) | $0.012 \pm 0.030$ | $0.334 \pm 0.184$ | $0.501 \pm 0.037$ |
| 频域基线 | TS MinK FFT ($K=30\%$, 最优) | $0.015 \pm 0.113$ | $0.339 \pm 0.244$ | $0.512 \pm 0.030$ |
| 动态基线 | Candidate-only dynamics (No Ref) | $0.032 \pm 0.061$ | $0.411 \pm 0.113$ | $0.539 \pm 0.056$ |
| 本文方法 | TSFMAudit (+ ScratchCNN) | $0.087 \pm 0.125$ | $0.453 \pm 0.140$ | $0.560 \pm 0.078$ |
| 本文方法 | TSFMAudit (+ VisionTS) | $0.056 \pm 0.070$ | $0.458 \pm 0.086$ | $0.548 \pm 0.054$ |
| 本文方法 | TSFMAudit (All Ref+Det) | $0.102 \pm 0.116$ | $0.510 \pm 0.078$ | $0.589 \pm 0.085$ |
| 本文方法 | **TSFMAudit (All Ref)** | **$0.125 \pm 0.090$** | **$0.521 \pm 0.077$** | **$0.603 \pm 0.063$** |

### 消融实验
下表汇总去偏表示形式（Table 3）与单类探针特征（Table 4）的消融对比（均为 FP-0 协议下的 Model-MACRO 结果）：

| 消融维度 | 配置 | MCC $\uparrow$ | Macro-F1 $\uparrow$ | 说明 |
|----------|------|----------------|---------------------|------|
| 去偏方式 | $X_c$ only (无去偏) | $0.032 \pm 0.061$ | $0.411 \pm 0.113$ | 仅用候选特征，受数据难度干扰最大 |
| 去偏方式 | $X_{\mathrm{diff}}$ ($X_c - X_r$) | $0.038 \pm 0.058$ | $0.425 \pm 0.095$ | 差值特征带来稳定提升 |
| 去偏方式 | $X_{\mathrm{ratio}}$ ($X_c / X_r$) | $0.048 \pm 0.065$ | $0.442 \pm 0.088$ | 单一去偏中最强，尺度归一化更有效 |
| 去偏方式 | $X_{\mathrm{inter}}$ ($X_c \odot X_r$) | $0.025 \pm 0.048$ | $0.398 \pm 0.102$ | 乘积交互反而弱于无去偏 |
| 去偏方式 | Full concat (all) | $0.056 \pm 0.070$ | $0.458 \pm 0.086$ | 拼接互补视角效果最佳 |
| 探针特征 | Loss | $0.021 \pm 0.045$ | $0.385 \pm 0.098$ | 静态/绝对损失区分力有限 |
| 探针特征 | Loss drop rate | $0.028 \pm 0.052$ | $0.392 \pm 0.105$ | 仅看掉损率易受简单数据集误导 |
| 探针特征 | Parameter displacement | $0.018 \pm 0.041$ | $0.378 \pm 0.095$ | 单独使用最弱，但提供互补信号 |
| 探针特征 | Adaptation efficiency | $0.045 \pm 0.068$ | $0.418 \pm 0.112$ | 单特征最强，验证核心直觉 |
| 探针特征 | Full dynamics (all) | $0.056 \pm 0.070$ | $0.458 \pm 0.086$ | 融合全部动态特征表现最好 |

此外，在不含任何标签的全新外部基准 TIME（每模型 50 个数据集，共 300 组审计对，直接复用主实验校准好的 `All Ref` 打分器与 FP-0 阈值）上，6 个模型的平均非泄漏率达 **97.33%**（单侧 95% 置信下界 95.24%，其中 Kairos、Moirai2、TimesFM2.0 均达 100.0%），验证了框架在真实无标签部署场景下的低误报稳定性。

### 关键发现
- **静态损失与 LLM 迁移基线近乎失效**：Raw Loss、LiRA Ratio 和频域 Min-K% FFT 的 MCC 均接近 0 甚至为负（最高仅 0.055），说明直接照搬文本域的静态似然或频域残差启发式难以应对连续时序的异质性与固有可预测性差异。
- **适应效率与比值去偏是核心贡献源**：单特征中 `Adaptation efficiency` 表现最好（MCC 0.045），去掉参数位移和适应效率退化为纯损失动态后，Pair-MICRO MCC 在 `All Ref` 上从 0.498 跌至 0.372；去偏方式中尺度无关的比值特征 $X_{\mathrm{ratio}}$ 优于差值与乘积，综合所有参照模型的 `All Ref` 将 Model-MACRO MCC 推高至 0.125、Pair-MICRO MCC 推高至 0.498。
- **对预处理变体与探针长度具有稳健性**：即便对重复数据集先做数值归一化，去偏后的 `All Ref` 仍保持 Pair-MICRO MCC 0.415 / Macro-F1 0.642，说明方法检测的是底层信号结构而非字面数值恒等；探针轮次敏感性分析表明，主要收益在 $T_{\mathrm{probe}} \in [6, 8]$ 即趋于平台，10 轮是无需精调的稳健默认值。
- **参照模型收益存在候选模型异质性**：不同架构从不同参照获益最多（例如 `TiRex` 配合 `ScratchCNN` 的 MCC 从约 -0.02 升至约 0.27，而 `Moirai2` 更受益于 `VisionTS`），这也是拼接多类归纳偏置参照组 `All Ref` 显著胜过单一参照的原因。

## 亮点与洞察
- **首篇面向 TSFM 的系统性数据污染审计工作**：精准抓住了连续时间序列“可重缩放/重切窗、无离散词元、固有难度悬殊”导致 LLM 审计方法失灵的根本症结，并给出清晰的数据集级审计形式化定义与可复用基准（6 模型 × 187 数据集）。
- **用“损失降幅 / 参数位移”刻画记忆的优化几何**：相比只看绝对损失或梯度范数，将相对损失下降除以主干 $\ell_2$ 位移直观度量了“改变多小权重就能拟合该分布”，巧妙地把预训练记忆转化为可测量的局部优化效率。
- **零时序预训练参照组的低成本去偏**：引入 `VisionTS`（图像 MAE 预训练）、从零训练的 CNN/Transformer 以及统计模型 `Stat` 作为无污染对照，完全避开了重训大型影子 TSFM 的天价算力开销，这一“跨模态/轻量从零参照”思路可直接迁移到语音、视频或科学计算基础模型的污染审计中。

## 局限与展望
- **监督信号依赖公开文档代理标签且存在严重类别不平衡**：论文坦承真实预训练语料不可见，代理标签 $\widetilde{C}=0$ 仅代表“官方文档未提及”而非严格未见过；且如 `Moirai1` 仅 5 个干净数据集（污染率 96.4%），在严苛的 FP-0 规则下导致验证阈值方差偏大，绝对 Model-MACRO MCC（0.125）仍处于较温和水平。
- **白盒微调前提与计算开销**：TSFMAudit 需要访问候选模型权重并执行 10 轮反向传播微调，无法直接审计纯黑盒 API 形式的闭源 TSFM，且对超大规模参数模型执行全量数据集探针仍具一定算力成本。
- **未来改进方向**：可探索仅微调轻量适配器（如 LoRA）或前几层特征探针以降低审计成本；同时可引入可控合成污染注入实验（受控地将已知干净数据混入微调/续训阶段），在拥有精确真值污染比例 $C \in [0,1]$ 的条件下进一步标定检测下限。

## 相关工作与启发
- **vs ConStat (Dekoninck et al., 2024)**: ConStat 在 LLM 基准上通过对比候选模型与参照模型的性能差异来剥离任务难度；本文继承了“参照去偏”的核心思想，但将静态性能替换为短程微调探针的适应效率动态，并专门针对连续时序设计了无时序预训练暴露的多样化参照组。
- **vs LiRA (Carlini et al., 2022) & Min-K% (Shi et al., 2024)**: LiRA 依赖重训大量影子模型做样本级成员推理，Min-K% 依赖离散 token 似然尾部；两者在连续时序上要么算力不可行、要么信号退化（实验中 MCC 均接近 0），而本文通过轻量参照模型 + 数据集级微调轨迹回避了这两大障碍。
- **vs 时序基准泄漏分析 (Meyer et al., 2026) & TIME (Qiao et al., 2026)**: 前者侧重揭示 GIFT-Eval/Monash 等基准的跨源重打包泄漏风险，后者侧重构建新日期采集的防泄漏基准；TSFMAudit 则补齐了“事后自动化审计工具”这一环，并实证支持了 TIME 基准的无泄漏声明。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次将“探针适应效率 + 无污染参照组去偏”系统引入 TSFM 数据污染审计，切入点直击连续时序痛点。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 6 个主流 TSFM、187 个数据集与 10 个基线，包含消融、归一化变体、轮次敏感性及 TIME 无标签部署验证，唯缺受控真值污染注入实验。
- 写作质量: ⭐⭐⭐⭐☆ 问题形式化清晰、实验设计克制诚实（明确区分代理标签与真值泄漏），正文与附录细节完备。
- 价值: ⭐⭐⭐⭐☆ 为时序基础模型排行榜公信力与新基准验真提供了首个可落地的白盒审计框架，并开源代码。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] SEMPO: Lightweight Foundation Models for Time Series Forecasting](../../NeurIPS2025/time_series/sempo_lightweight_foundation_models_for_time_series_forecasting.md)
- [\[NeurIPS 2025\] How Foundational are Foundation Models for Time Series Forecasting?](../../NeurIPS2025/time_series/how_foundational_are_foundation_models_for_time_series_forecasting.md)
- [\[NeurIPS 2025\] Synthetic Series-Symbol Data Generation for Time Series Foundation Models](../../NeurIPS2025/time_series/synthetic_series-symbol_data_generation_for_time_series_foundation_models.md)
- [\[ICLR 2026\] Adapt Data to Model: Adaptive Transformation Optimization for Domain-shared Time Series Foundation Models](../../ICLR2026/time_series/adapt_data_to_model_adaptive_transformation_optimization_for_domain-shared_time_.md)
- [\[ICLR 2026\] CauKer: Classification Time Series Foundation Models Can Be Pretrained on Synthetic Data](../../ICLR2026/time_series/cauker_classification_time_series_foundation_models_can_be_pretrained_on_synthet.md)

</div>

<!-- RELATED:END -->
