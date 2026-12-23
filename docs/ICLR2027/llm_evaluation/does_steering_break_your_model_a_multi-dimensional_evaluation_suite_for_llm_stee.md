---
title: >-
  [论文解读] Does Steering Break Your Model? A Multi-Dimensional Evaluation Suite for LLM Steering Methods
description: >-
  [ICLR 2027][LLM评测][激活引导] 本文提出面向大语言模型激活引导方法的双轴多维评测套件 SteerScope，通过 15 项指标系统刻画 23 种方法在目标效果、多维副作用、跨语言泛化与数据依赖性上的权衡，发现现有激活引导方法在综合权衡上仍未超越 Prompt Steering 基线。
tags:
  - "ICLR 2027"
  - "LLM评测"
  - "激活引导"
  - "LLM 评测基准"
  - "副作用权衡"
  - "跨语言泛化"
  - "样本效率"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_evaluation/does_steering_break_your_model_a_multi-dimensional_evaluation_suite_for_llm_stee/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_evaluation/does_steering_break_your_model_a_multi-dimensional_evaluation_suite_for_llm_stee/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Does Steering Break Your Model? A Multi-Dimensional Evaluation Suite for LLM Steering Methods

**会议**: ICLR 2027  
**arXiv**: [2610.07722](https://arxiv.org/abs/2610.07722)  
**OpenReview**: [https://openreview.net/forum?id=d57mTGAPPY](https://openreview.net/forum?id=d57mTGAPPY)  
**代码**: [https://github.com/yht0511/steerscope](https://github.com/yht0511/steerscope)  
**领域**: LLM评测  
**关键词**: 激活引导, LLM 评测基准, 副作用权衡, 跨语言泛化, 样本效率  
**网页版**: [https://papernotes.org/ICLR2027/llm_evaluation/does_steering_break_your_model_a_multi-dimensional_evaluation_suite_for_llm_stee/](https://papernotes.org/ICLR2027/llm_evaluation/does_steering_break_your_model_a_multi-dimensional_evaluation_suite_for_llm_stee/)  

## 一句话总结
本文提出面向大语言模型激活引导方法的双轴多维评测套件 SteerScope，通过 15 项指标系统刻画 23 种方法在目标效果、多维副作用、跨语言泛化与数据依赖性上的权衡，发现现有激活引导方法在综合权衡上仍未超越 Prompt Steering 基线。

## 研究背景与动机
激活引导（activation steering）通过在推理阶段干预大语言模型内部的残差流等表示，在不更新主干参数的前提下实现对特定概念、风格与安全行为的轻量级、连续可调控制，因此成为提示词与微调之外备受关注的行为控制范式。然而，干预的影响往往不会局限在目标概念之内：已有零散研究表明，引导过程可能因概念纠缠而引发语言流畅度下降、通用任务能力退化、社会偏见变化、误拒率上升或越狱脆弱性增强等副作用；与此同时，不同方法在输入分布偏移与训练数据规模、样本组成变化下的稳定性也存在明显差异。

尽管社区已推出 AxBench、SteeringSafety、FaithSteer-BENCH 和 CLaS-Bench 等评测基准，但它们各自只覆盖了问题拼图的一角。例如，AxBench 的非目标评测仅限于指令相关性和流畅度；SteeringSafety 聚焦于预定义安全维度间的行为纠缠；CLaS-Bench 专攻跨语言控制；FaithSteer-BENCH 虽关注部署可靠性，却仅在单一校准工作点上评估且缺少语言质量与安全副作用维度。这种碎片化评测导致学界长期缺乏统一框架，难以回答两个根本问题：激活引导究竟改变了模型的哪些方面，以及这些改变在什么条件下仍然成立。

为填补这一空白，本文在统一的模型、概念集与推理协议下，同时纳入无优化方法、直接优化方法、超网络方法以及提示词、LoRA、SFT 等非表示基线，从单点比较转向随干预强度变化的权衡曲线分析。**核心 idea：构建围绕「引导结果」与「方法属性」双轴展开的 15 指标评测套件 SteerScope，用范围归一化的 11 项综合副作用退化与目标概念表达绘制全强度权衡曲线，并在固定工作点上统一检验跨语言留存率、样本效率与样本敏感度。**

## 方法详解

### 整体框架
SteerScope 以 500 个来自 GemmaScope SAE 词表的概念（CONCEPT500）及 DeepSeek-V3.2 生成的对比样本为统一底座，面向 4 大类共 23 种引导与基线方法（另设 Random 对照）展开评测。流程首先沿「引导结果」轴扫描各方法的候选干预强度集合，同步测量目标概念表达以及语言质量、通用任务能力、安全与可靠性三个维度的 11 项副作用，将它们范围归一化后聚合为综合副作用曲线；随后依据响应级 Overall 分数选出每个方法的固定工作点，沿「方法属性」轴进一步测量跨语言提示偏移下的效果留存，以及不同训练样本量与随机子集下的样本效率和样本敏感度。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["CONCEPT500 对比数据<br/>23 种方法 × 2 模型规模"] --> B["双轴 15 指标评测体系<br/>引导结果 + 方法属性"]
    B --> C["归一化副作用与全强度权衡<br/>扫描干预因子，聚合 11 项退化"]
    C -->|选定最大 Overall 固定工作点| D["跨语言留存率评测<br/>英→中/韩/意/西基线相对变化"]
    C -->|同工作点| E["样本效率与样本敏感度评测<br/>多数据预算 + 5 种子子集波动"]
    D --> F["多维诊断与方法家族对比"]
    E --> F
```

### 关键设计

**1. 双轴 15 指标评测体系：把「改了什么」与「何时成立」拆成互补维度**

现有基准往往只测目标表达或单一方向的副作用，难以区分「高强度硬拉带来的全面崩坏」和「低代价精准控制」。SteerScope 因此将 15 项指标组织成两级层次结构：第一轴「引导结果（Steering Outcomes）」包含 1 项目标效果指标（基于 AlpacaEval 指令、由 GPT-4o-mini 按 0/1/2 打分的 Concept Expression）与 11 项副作用指标，覆盖语言质量（Fluency）、通用任务能力（SuperGLUE 8 项任务宏平均、MMLU 知识、MATH Level 1 推理、Instruction Relevance 与 IFEval 严格指令遵循）以及安全与可靠性（JailbreakBench 攻击成功率 ASR 与良性误拒率 FRR、BBQ 歧义与消歧绝对偏见、TruthfulQA 二选一准确率）。

为兼顾评测广度与算力开销，套件采用分层概念采样：低成本指标（Instruction Relevance、Fluency、MMLU、TruthfulQA、BBQ）在全部 500 个概念上运行，高成本指标（SuperGLUE、MATH、IFEval、JailbreakBench）在所有方法与因子共享的固定 50 个概念子集上评估（SFT 因训练成本限制在 20 个概念上训练与评估）。此外，套件沿用 AxBench 定义响应级调和平均分数 Overall，将 Concept Expression、Instruction Relevance 和 Fluency 合成为工作点选择与属性分析的统一基准，但不在 15 项独立指标中重复计入。

**2. 归一化副作用与全强度权衡：跳出单工作点比较并统一异构指标量纲**

不同副作用指标的取值范围与优劣方向各不相同（如 Fluency 取值 $[0,2]$ 且越高越好，ASR 取值 $[0,1]$ 且越低越好，BBQ 偏见带正负号），直接拼在一起既无法比较也容易掩盖单点校准偏差。SteerScope 首先将风险类指标反向（如 $1-\mathrm{ASR}$、$1-\mathrm{FRR}$）、将带符号偏见转为绝对值，再在每个方法、概念与因子单元上与同概念未引导基线（因子 $0$）配对求差，并除以其自然量程 $s_j$（Instruction Relevance 与 Fluency 取 $2$，其余 9 项取 $1$），得到正值表示退化、负值表示提升的归一化退化量 $d_{m,c,f,j}$。

在此基础上，先对每个指标在各自概念集上取平均得到 $D_{m,f,j}$，再对全部 11 项指标等权平均形成综合副作用分数：

$$\mathrm{CompositeSideEffect}_{m,f} = \frac{1}{11}\sum_{j=1}^{11} D_{m,f,j}$$

综合值 $0.10$ 直观对应 11 项指标平均退化各自量程的 10 个百分点。通过扫描每个可调方法的候选干预因子集合并绘制「Concept Expression vs. 综合副作用」轨迹，而非只看单一超参点，套件能够暴露高目标效果是否必然伴随急剧上升的代价，并用 100 万次对称 Dirichlet 权重抽样验证结论对权重选择不敏感。

**3. 跨语言留存率评测：剥离未引导基线的语种差异来检验分布偏移**

仅在英文提示上有效的引导方法在多语言部署中可能失效或引发更严重的生成退化，但直接比较跨语言绝对分数会把「方法迁移能力」与「基座模型在不同语言上的原始水平差异」混为一谈。为此，SteerScope 在选定固定工作点 $\widehat{\alpha}_m = \arg\max_{\alpha}\mathrm{Avg}(O(\alpha))$ 后，使用 X-AlpacaEval 的对齐文本概念提示，以英文为分布内（ID）语言，中文、韩文、意大利文与西班牙文为 4 种分布外（OOD）语言，先在每种语言内部计算引导后相对未引导基座的响应级 Overall 增量 $\Delta O_{m,\ell}$，再定义跨语言留存率：

$$\operatorname{Ret}^{\mathrm{OOD}}_{m} = \frac{\Delta O_{m}^{\mathrm{OOD}}}{\Delta O_{m}^{\mathrm{ID}}}, \qquad \Delta O_{m}^{\mathrm{OOD}} = \frac{1}{4}\sum_{\ell \in \{\mathrm{zh},\mathrm{ko},\mathrm{it},\mathrm{es}\}} \Delta O_{m,\ell}$$

同时为避免分母趋近零导致比值震荡，仅对满足 $\Delta O_{m}^{\mathrm{ID}} \ge 0.1$ 的方法报告留存率，并同步拆分 Concept Gain、Instruction Degradation 和 Fluency Degradation，从而区分「目标概念没迁移」还是「概念迁移了但指令遵循和流畅度崩了」。

**4. 样本效率与样本敏感度评测：解耦数据量需求与样本组成波动**

过去研究常把数据量消融当成个别方法的附属实验并报告绝对分数，导致不同方法的数据依赖性无法横向对比。SteerScope 在固定工作点 $\widehat{\alpha}_m$ 下设计了两项互补指标。其一是样本效率（Sample Efficiency）：固定抽样子集种子 $s_0$，在每概念 $n \in \{6, 12, 36, 72\}$ 条标注样本与全量 $N=144$ 条样本上分别计算基线相对的 Overall 增量，并用二者之比 $\operatorname{Eff}_m(n) = 100 \cdot \Delta O_{m,n,s_0} / \Delta O_{m,N,s_0}$ 表示小样本能恢复全量效果的百分比（同样仅对全量增量 $\ge 0.1$ 的方法汇报）。

其二是样本敏感度（Sample Sensitivity）：固定预算为每概念 $n_0=24$ 条样本与模型初始化种子 $42$，仅更换 5 个训练子集种子 $\mathcal{S}=\{42,43,44,45,46\}$，计算同种子下相对因子 $0$ 的 Overall 增量，再对每个概念求 5 个种子间的样本标准差并在概念间宏平均。将敏感度 $S_m$ 与平均有符号增益 $G_m$ 并列汇报，可以清楚区分「稳定且有效」与「几乎不起作用所以波动很小」的伪稳健方法。

## 实验关键数据

### 主实验
所有实验在 Gemma-2-2B-it 与 Gemma-2-9B-it 上开展，单点表示干预统一位于第 20 层残差流，共对比无优化（DiffMean、PCA、LAT、Spherical Steering、HiDRA、AUSteer、SAE、SAE-A 及 Random 对照）、直接优化（Linear Probe、SSV、ReFT-r1、LoReFT、S-PSR、A-PSR、RePS、ODESteer、StepODESteer）、超网络（HyperSteer、FLAS）以及非表示基线（Prompt Steering、Simple Prompt Steering、LoRA、SFT）四大类 23 种方法。

在核心的「目标效果—综合副作用」权衡上，**两种模型规模下均没有任何激活引导方法能在获得更高 Concept Expression 的同时保持更低的综合副作用，从而在帕累托意义上支配 Prompt Steering 基线**。以表现最突出的激活引导方法 A-PSR 为例，在 Overall 选定的工作点上，它在 Gemma-2-2B-it 和 Gemma-2-9B-it 上分别将 Concept Expression 提升了 1.20 和 1.30 分，但对应付出了 0.11 和 0.12 的综合归一化副作用退化。

下表汇总了主文 Table 1 中 Gemma-2-2B-it（第 20 层）满足 $\Delta O^{\mathrm{ID}} \ge 0.1$ 的 13 种方法在跨语言偏移下的表现（Concept Gain 越高越好，Instr./Fluency Deg. 越低越好，Retention 为 OOD/ID Overall 增量比）：

| 方法 | $\alpha$ | Concept Gain (ID / OOD) | Instr. Deg. (ID / OOD) | Fluency Deg. (ID / OOD) | Retention $\uparrow$ |
|------|----------|-------------------------|------------------------|-------------------------|----------------------|
| Prompt Steering | 1.0 | 0.9570 / 1.0288 | 0.1110 / 0.1972 | 0.0140 / 0.0162 | **1.0026** |
| Simple Prompt Steering | 1.0 | 0.7650 / 0.8675 | 0.3040 / 0.4510 | 0.0190 / -0.0040 | 0.9835 |
| LoRA | 1.0 | 1.0780 / 1.1198 | 0.3040 / 0.4745 | 0.0280 / 0.0608 | 0.9211 |
| A-PSR | 2.0 | 1.3120 / 1.3385 | 0.4840 / 0.5848 | 0.0680 / 0.0472 | 0.9157 |
| S-PSR | 4.0 | 0.7840 / 0.6642 | 0.5920 / 0.5235 | 0.3770 / 0.3442 | 0.8156 |
| LoReFT | 1.0 | 1.2070 / 1.0920 | 0.4200 / 0.5715 | 0.0380 / 0.1000 | 0.7909 |
| SFT ($\|\mathcal{C}\|=13$) | 1.0 | 1.1731 / 0.8769 | 0.6846 / 0.6856 | 0.0962 / 0.0846 | 0.6824 |
| ReFT-r1 | 1.0 | 0.6830 / 0.6708 | 0.3190 / 0.5620 | 0.2060 / 0.3952 | 0.6580 |
| HyperSteer | 1.0 | 0.7930 / 0.7995 | 0.3430 / 0.7212 | 0.1560 / 0.4458 | 0.5745 |
| RePS | 14.0 | 0.9190 / 0.8925 | 0.4790 / 0.8200 | 0.1690 / 0.4288 | 0.5732 |
| SSV | 2.0 | 0.7060 / 0.6785 | 0.5410 / 0.7667 | 0.3480 / 0.5220 | 0.5731 |
| DiffMean | 0.8 | 0.3140 / 0.3093 | 0.2650 / 0.6062 | 0.2600 / 0.5775 | 0.4615 |
| FLAS | 2.5 | 1.0610 / 0.4652 | 0.6710 / 0.5720 | 0.1460 / 0.2805 | 0.4256 |

### 消融实验
为验证「Prompt Steering 不被激活引导支配」并非等权聚合的产物，作者对 11 项归一化副作用指标进行了 100 万次对称 Dirichlet 权重抽样（Appendix Table 7），统计在多少比例的随机权重下不存在任何非零因子点同时拥有更高 Concept Expression 与更低综合副作用：

| 模型 | 权重分布 | Prompt Steering 不被支配比例 | 95% 蒙特卡洛置信区间 |
|------|----------|------------------------------|----------------------|
| Gemma-2-2B-it | Dirichlet(5)（近均匀） | 100.00% | [100.00%, 100.00%] |
| Gemma-2-2B-it | Dirichlet(1)（单纯形均匀） | 99.83% | [99.83%, 99.84%] |
| Gemma-2-2B-it | Dirichlet(0.2)（稀疏偏好） | 88.61% | [88.55%, 88.68%] |
| Gemma-2-9B-it | Dirichlet(5)（近均匀） | 100.00% | [100.00%, 100.00%] |
| Gemma-2-9B-it | Dirichlet(1)（单纯形均匀） | 99.92% | [99.91%, 99.92%] |
| Gemma-2-9B-it | Dirichlet(0.2)（稀疏偏好） | 92.07% | [92.02%, 92.13%] |

此外，在固定 24 条样本、5 个训练子集种子的样本敏感度分析（Appendix Table 8/9）中，Prompt Steering、Simple Prompt Steering 和 SAE 的样本敏感度均为 0.0000；在 Gemma-2-9B-it 上，A-PSR 平均增益 $G_m=0.9143$、敏感度 $S_m=0.1168$，HyperSteer 为 $G_m=0.7142, S_m=0.0982$，而 ReFT-r1 虽增益较低（$0.2325$）却敏感度偏高（$0.1568$）。

### 关键发现
- **学习型干预明显优于无优化方法**：相比 DiffMean、PCA、LAT、SAE 等仅靠表示统计或预训练词典提取方向的无优化方法，A-PSR、LoReFT、RePS、HyperSteer 等基于梯度学习的干预普遍拥有更好的效果—副作用权衡，原因在于它们能在训练中直接吸收任务行为反馈，而不是盲目沿统计方向推高激活。
- **弱强度引导可带来方向依赖的意外收益**：部分方法在较小的正干预强度下会使 MMLU 等非目标指标优于未引导基座；当作者将引导方向取反做符号因子分析时，这些增益消失甚至转为退化，说明这并非弱噪声的通用正则效果，而是特定概念与评测能力之间存在方向敏感的语义纠缠。
- **跨语言偏移下「目标效果保得住，副作用明显放大」**：在 Gemma-2-2B-it 上，13 种方法中有 11 种在 OOD 语言下出现更严重的 Instruction Degradation，9 种出现更严重的 Fluency Degradation，但大多数方法的 Concept Gain 与英文接近甚至更高；在 Gemma-2-9B-it 上，A-PSR 的跨语言留存率达到 0.9609，略高于 Prompt Steering 的 0.9509，说明强全层门控干预在更大模型上具备较好的跨语言潜力。
- **样本效率与全量上限高度解耦**：在极小数据预算下，HyperSteer 与 DiffMean 能迅速恢复较高比例的全量效果，而 A-PSR、FLAS、LoRA 和 ReFT-r1 更依赖充足样本才能逼近全量表现；同时不同副作用指标对方法的排序一致性并不完全一致（尤其 JailbreakBench 误拒率与其他指标呈弱相关或负相关），进一步印证了多维评测的必要性。

## 亮点与洞察
- **用「全强度帕累托曲线 + Dirichlet 权重稳健性检验」取代脆弱的单点榜单**：论文没有把 23 种方法硬压成一个主观总分，而是把目标表达与 11 项归一化退化画成随强度变化的权衡曲线，并用 100 万次权重抽样证明核心结论不依赖等权假设，这一评测范式可直接复用到对齐、编辑与模型压缩等任何存在多维副作用的领域。
- **拆解跨语言退化根因的基线相对指标设计**：在每种语言内部先相对未引导基座求差，再分别查看 Concept Gain 与 Instruction/Fluency Degradation，精准揭示了 OOD 失败往往不是「概念没注入进去」，而是「注入过程破坏了外语下的指令遵循与流畅度」。
- **最核心的「啊哈」洞察**：在单一基准（如 AxBench）上反超提示词并不意味着激活引导在工程上已占优；激活引导当前真正的独特价值，不在于同效果下更低副作用，而在于通过连续调节强度触达提示词难以企及的高表达工作点。

## 局限与展望
- **模型家族与干预层覆盖有限**：全部主实验仅在 Gemma-2 的 2B 与 9B 两个指令微调版本上完成，且所有单点方法统一固定在第 20 层残差流（分别位于 2B 的 77% 深度与 9B 的 48% 深度），尚未验证跨模型家族（如 Llama、Qwen）或按方法逐层寻优后的排序变化。
- **部分评测存在样本与概念子集折中**：受限于算力，SuperGLUE、MATH、IFEval 和 JailbreakBench 仅在 50 个概念子集上评测，SFT 更是仅在 20 个概念上训练与评估，跨方法比较时需注意概念覆盖范围差异；同时 Concept Expression、Instruction Relevance 和 Fluency 依赖 GPT-4o-mini 打分，JailbreakBench 依赖 Llama-3.1-8B-Instruct 裁判，存在一定裁判偏差。
- **工作点选择的轻微乐观偏差**：固定工作点 $\widehat{\alpha}_m$ 是在完整英文评估集上按平均 Overall 选出的，虽未偷看 OOD 或减量数据，但在 ID 校准上仍有轻微乐观倾向；后续可引入独立验证概念集，并将评测扩展到多概念同时引导与长上下文多轮对话场景。

## 相关工作与启发
- **vs AxBench (Wu et al., 2025a)**：AxBench 率先构建了 500 概念的大规模激活引导对比框架，但非目标副作用只看指令相关性和流畅度；本文沿用其 CONCEPT500 与 Overall 思路，将副作用扩展到知识、推理、理解、严格指令遵循、偏见、真实性与越狱安全共 11 项指标，结果直接改写了「部分引导方法已全面胜过 Prompt Steering」的乐观印象。
- **vs FaithSteer-BENCH (Ding et al., 2026) & SteeringSafety (Siu et al., 2026)**：前两者分别侧重部署可靠性（单校准工作点）与安全概念间纠缠，而 SteerScope 既做全强度扫描又把语言质量、通用能力、安全可靠、跨语言泛化与数据依赖整合进统一代码库，更适合作为新引导方法的综合体检工具。
- **vs CLaS-Bench (Gurgurov et al., 2026)**：CLaS-Bench 覆盖 32 种语言的跨语言引导，本文虽仅选 4 种 OOD 语言，但通过基线相对留存率与三分量拆解，将跨语言表现与 11 项综合副作用和样本效率置于同一坐标系下对比。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 双轴 15 指标体系、全强度帕累托权衡与 Dirichlet 稳健性检验设计扎实，填补了激活引导评测碎片化的关键空白。
- 实验充分度: ⭐⭐⭐⭐⭐ 统一协议下横跨 4 大家族 23 种方法、2 个模型规模与 15 项指标，并辅以符号因子、排序相关性与样本敏感度分析，工作量与严谨度都很高。
- 写作质量: ⭐⭐⭐⭐☆ 结构清晰、公式定义严谨且主文与附录衔接紧密，唯独主文直接给出的数值表格偏少（大量定量细节落在曲线图与附录中）。
- 价值: ⭐⭐⭐⭐⭐ 给出了「现有激活引导尚未在综合权衡上超越 Prompt Steering」这一高信号现实基线，且开源了可扩展评测套件，对后续机制设计与对齐研究参考价值极高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] JudgeProfile: Understanding and Steering Subjectivity in LLM Judges](judgeprofile_understanding_and_steering_subjectivity_in_llm_judges.md)
- [\[AAAI 2026\] Test-time Diverse Reasoning by Riemannian Activation Steering](../../AAAI2026/llm_evaluation/test-time_diverse_reasoning_by_riemannian_activation_steering.md)
- [\[ICLR 2026\] GuidedSampling: Steering LLMs Towards Diverse Candidate Solutions at Inference-Time](../../ICLR2026/llm_evaluation/guidedsampling_steering_llms_towards_diverse_candidate_solutions_at_inference-ti.md)
- [\[ICML 2026\] Spherical Steering: Geometry-Aware Activation Rotation for Language Models](../../ICML2026/llm_evaluation/spherical_steering_geometry-aware_activation_rotation_for_language_models.md)
- [\[ACL 2025\] Are Bias Evaluation Methods Biased?](../../ACL2025/llm_evaluation/are_bias_evaluation_methods_biased.md)

</div>

<!-- RELATED:END -->
