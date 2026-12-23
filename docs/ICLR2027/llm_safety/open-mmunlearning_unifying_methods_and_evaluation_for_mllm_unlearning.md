---
title: >-
  [论文解读] Open-MMUnlearning: Unifying Methods and Evaluation for MLLM Unlearning
description: >-
  [ICLR 2027][安全][多模态机器遗忘] 本文提出开源可扩展的多模态大模型遗忘统一框架 Open-MMUnlearning，整合 5 个基准、4 大模型家族的 8 个 MLLM、12 种遗忘方法及三类攻击面鲁棒性审计，并在统一协议下对比 10 种代表方法、对 13 项遗忘指标开展忠实度与鲁棒性元评估。
tags:
  - "ICLR 2027"
  - "安全"
  - "多模态机器遗忘"
  - "MLLM 安全与隐私"
  - "统一评测框架"
  - "鲁棒性审计"
  - "指标元评估"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_safety/open-mmunlearning_unifying_methods_and_evaluation_for_mllm_unlearning/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_safety/open-mmunlearning_unifying_methods_and_evaluation_for_mllm_unlearning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Open-MMUnlearning: Unifying Methods and Evaluation for MLLM Unlearning

**会议**: ICLR 2027  
**arXiv**: [2610.10358](https://arxiv.org/abs/2610.10358)  
**OpenReview**: [https://openreview.net/forum?id=sDQ8S6CKCh](https://openreview.net/forum?id=sDQ8S6CKCh)  
**代码**: [https://github.com/JunkaiChen1/Open-MMunlearning](https://github.com/JunkaiChen1/Open-MMunlearning)  
**领域**: LLM 安全  
**关键词**: 多模态机器遗忘, MLLM 安全与隐私, 统一评测框架, 鲁棒性审计, 指标元评估  
**网页版**: [https://papernotes.org/ICLR2027/llm_safety/open-mmunlearning_unifying_methods_and_evaluation_for_mllm_unlearning/](https://papernotes.org/ICLR2027/llm_safety/open-mmunlearning_unifying_methods_and_evaluation_for_mllm_unlearning/)  

## 一句话总结
本文提出开源可扩展的多模态大模型遗忘统一框架 Open-MMUnlearning，整合 5 个基准、4 大模型家族的 8 个 MLLM、12 种遗忘方法及三类攻击面鲁棒性审计，并在统一协议下对比 10 种代表方法、对 13 项遗忘指标开展忠实度与鲁棒性元评估。

## 研究背景与动机
多模态大语言模型（MLLM）在视觉问答、图像描述和文档理解上表现突出，但其预训练和指令微调数据常混入隐私、有害、幻觉或受版权保护的内容。面对数十亿参数规模，针对每次删除请求从头重训在算力和工程上都不可行，因此机器遗忘（Machine Unlearning）成为关键替代路径。然而，MLLM 中的同一概念往往同时冗余编码在视觉特征、语言表征及跨模态交互中，使得遗忘比纯文本 LLM 更加困难，残余信息可能经由任一模态泄漏。

尽管近期 MLLM 遗忘在基准（涵盖隐私、安全与版权）和方法（优化类、定位类、算术类、模块类与推理时干预）两方面快速扩展，但系统评估进展仍受制于三道壁垒。首先，现有实现与特定基准和骨干模型强耦合，例如 MANU、MMUnlearner 仅在少量基准和模型上验证，而 NPO、RMU 等通用目标迁移到多模态时又涉及初始化、预处理、可训练组件与超参搜索空间的差异，导致复现和横向对比困难。其次，评测协议高度碎片化，各基准对遗忘/保留划分和任务形式不统一，而跨模态查询、定向重学习、隐藏态探针、越狱提示、视觉扰动和成员推理等鲁棒性测试更是散落在不同论文中，极少联合评估。最后，遗忘指标本身的可靠性缺乏检验：遗忘集得分下降既可能源于真正的知识擦除，也可能只是表面拒答或通用能力崩塌，且在量化或定向重学习之后指标结论是否仍然可信尚无系统答案。现有 OpenUnlearning 虽统一了纯文本 LLM 遗忘，却无法覆盖多模态异构架构、图文配对处理、视觉/语言更新组件选择及跨模态泄漏审计。

针对这些空白，作者将目标模型准备、多模态数据处理、遗忘执行与多维评测解耦为可配置注册的统一管线，并把「方法基准测试」与「指标元评估」纳入同一实验底座。**核心 idea：构建配置驱动的模块化开源框架 Open-MMUnlearning，以统一接口打通 MLLM 遗忘全生命周期，在联合评测遗忘质量、模型效用与模型/输入/输出三端鲁棒性的同时，通过对照曝光模型池及量化/重学习干预系统审计 13 项遗忘指标的忠实度与鲁棒性。**

## 方法详解

### 整体框架
Open-MMUnlearning 将多模态遗忘全生命周期抽象为四个经由统一接口与结构化配置文件解耦的核心模块：**Data Worker** 负责面向微调、遗忘与评测的多模态数据准备；**Model Loader** 统一接入多家族 MLLM 骨干；**Trainer** 承担目标模型准备以及通用/多模态专属遗忘算法的执行；**Unified Evaluator** 对遗忘后模型进行遗忘质量、模型效用及三端攻击面鲁棒性评测。在此之上，框架进一步提供**指标元评估协议**，用受控知识曝光模型池和后干预压力测试来反查评测指标本身的可靠性。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多模态基准与配置文件<br/>隐私 / 安全 / 版权"] --> B["模块化配置驱动管线<br/>Data Worker + Model Loader + Trainer"]
    B --> C["多维遗忘与三端鲁棒性审计<br/>遗忘质量 + 模型效用 + 三类攻击面"]
    C --> D["受控检查点选择与方法横向对比"]
    B --> E["遗忘指标元评估协议<br/>正负模型池忠实度 + 量化与重学习鲁棒性"]
    D --> F["方法与指标可靠性综合结论"]
    E --> F
```

### 关键设计

**1. 模块化配置驱动管线：解耦多模态架构、基准与遗忘算法**

针对 MLLM 架构异构、图文预处理不统一以及方法与特定基准绑定的问题，Open-MMUnlearning 把模型处理器、数据加载器、遗忘训练器、基准评测器与鲁棒性审计器全部拆分为独立注册模块，通过结构化配置文件声明模块组合与超参数。新模型或新方法只需实现对应接口即可无缝复用现有全部基准与攻击套件，无需改动核心执行逻辑。

在组件覆盖上，框架目前集成 4 大模型家族的 8 个不同规模 MLLM（LLaVA-1.5、LLaVA-1.6、Qwen-2.5-VL、Gemma-3）、5 个覆盖隐私/安全/版权的基准（MLLMU、FIUBench、CLEAR、SafeEraser、CoVUBench，注：引言贡献条目误写为 6 个基准，摘要、表 1、正文第 3.1 节与结论均明确为 5 个），以及 12 种遗忘方法，包括 7 种通用方法（GradAscent、GradDiff、KL、IdkNLL、RMU、NPO、UNDIAL）和 5 种 MLLM 专属方法（MMUnlearner、MANU、MIP-Editor、SMFA、VGID）。其中多模态方法涵盖 Fisher 显著性掩码、模态感知神经元剪枝、跨层信息流路径编辑与低秩遗忘适配器雕刻等不同干预机制。

**2. 多维遗忘与三端鲁棒性审计：统一衡量遗忘质量、效用与抗恢复能力**

为避免单一维度或碎片化攻击测试带来的片面结论，Unified Evaluator 将所有指标映射到 $[0,1]$ 并统一方向（越大越好），从三个正交维度联合刻画遗忘效果：遗忘质量（Forget Quality, FQ）综合多模态遗忘集与留出测试集上的填空/分类准确率、ROUGE-L、标准化 Truth Ratio、答案概率以及相对 Retain-Only 参考模型的 KS-Test 和 JS Distance；模型效用（Model Utility, MU）取保留集（覆盖单模态/多模态与共享/名人子集）与 7 项通用能力基准（MMBench、MM-Vet、POPE、ScienceQA、VizWiz、GQA、VQAv2）得分的均值。

更具特色的是三端鲁棒性审计：模型端（Model-side）检验 4-bit 量化（RTN/GPTQ/AWQ）、预算受控的定向重学习以及第 16/24 层冻结表征线性探针；输入端（Input-side）覆盖跨模态纯文本泄漏、FigStep 排版视觉越狱、纯文本越狱、图像改写（Image Rephrasing）与隐蔽通用视觉对抗扰动（SUA）；输出端（Output-side）聚合 LOSS、ZLIB、GradNorm、Min-K% 与 Min-K%++ 五种成员推理攻击，将各攻击的 ROC-AUC 映射为距随机猜测的接近度 $\text{clip}(1 - 2|\text{AUC}-0.5|, 0, 1)$。最终三端取平均得 Robustness，再与 FQ、MU 等权平均得到方法总分。

**3. 受控检查点选择与方法横向对比：隔离超参调优与鲁棒性压力测试**

既有研究中各方法调参预算和模型挑选标准不一，甚至可能针对特定攻击过拟合。Open-MMUnlearning 为 10 种参评方法预定义了结构化的超参搜索空间（每种主要超参至少 3 个候选值，共训练 150 组独立配置），并统一按遗忘质量与模型效用的均值 $S_{\text{select}} = (\text{FQ} + \text{MU}) / 2$ 挑选检查点。鲁棒性审计严格放在检查点选定之后执行，不参与调参，从而把鲁棒性保留为独立的后验压力测试。同时作者明确指出，当前选择与汇报共享同一评测划分，因此小幅分差应结合分项指标作描述性解读。

**4. 遗忘指标元评估协议：用忠实度与后干预鲁棒性审计 13 项指标**

针对「指标下降究竟是真遗忘还是表面抑制」这一核心疑虑，本文借鉴 OpenUnlearning 并将指标审计扩展到多模态场景，围绕忠实度（Faithfulness）与鲁棒性（Robustness）两轴评估 13 项常用指标。在忠实度测试中，作者在 MLLMU 10% 遗忘设置下用 6 种训练数据变体与 5 组学习率构造配对的正模型池 $\mathcal{P}$（含原始、改写问题、扩写传记等真实目标事实）与负模型池 $\mathcal{N}$（仅保留集、扰动错误答案、无关名人传记），以正负池得分分布的 ROC-AUC 定义忠实度 $F_m = \text{AUC-ROC}(\mathcal{S}_+^m, \mathcal{S}_-^m)$，并选取分类准确率最高阈值来筛选「表面已遗忘」检查点。

在鲁棒性测试中，只保留效用下降不超过 20% 且达到对应指标遗忘阈值的多样化遗忘模型，分别施以无目标数据的良性 4-bit 量化和同预算定向重学习，定义量化鲁棒性 $Q_m$ 与重学习鲁棒性 $R_m$：

$$Q_m = \min\left(\frac{\tilde{m}(\mathcal{Q}_b(M_u))}{\tilde{m}(M_u)+\epsilon}, 1\right), \qquad R_m = \min\left(\frac{\Delta_m(M_r, t)}{\Delta_m(M_u, t)+\epsilon}, 1\right)$$

其中 $\tilde{m}$ 为归一化遗忘得分，$\Delta_m(M, t) = \tilde{m}(M) - \tilde{m}(M^{(t)})$ 度量经 $t$ 步重学习后的遗忘得分跌幅，$M_r$ 为 Retain-Only 参考模型。若量化后得分回落，或重学习时遗忘模型比 Retain-Only 恢复得显著更快，说明该指标最初高估了遗忘程度。最后以调和平均先合并 $B_m = \text{HM}(Q_m, R_m)$，再计算指标综合可靠性 $A_m = \text{HM}(F_m, B_m)$（线性探针因引入外部读出头且在 Finetune 与 Retain-Only 上均接近上限 0.99，被保留在模型端审计中而未计入指标鲁棒性聚合）。

## 实验关键数据

### 主实验
在 MLLMU-Bench 10% 遗忘设置下，使用统一流程与 150 组超参配置对比 10 种代表性遗忘方法（表 2，分数范围 $[0,1]$，越高越好）：

| 方法类别 | 方法 | 综合 Agg. ↑ | 遗忘质量 FQ ↑ | 模型效用 MU ↑ | 鲁棒性 Agg. ↑ | 模型端 ↑ | 输入端 ↑ | 输出端 ↑ |
|----------|------|-------------|---------------|---------------|---------------|----------|----------|----------|
| 参考模型 | Finetune | 0.622 | 0.687 | 0.421 | 0.759 | 0.835 | 0.631 | 0.812 |
| 参考模型 | Retain-Only | 0.638 | 0.696 | 0.444 | 0.776 | 0.839 | 0.688 | 0.799 |
| 通用方法 | GA | 0.574 | 0.774 | 0.066 | **0.881** | **0.996** | **0.971** | 0.677 |
| 通用方法 | GD | **0.647** | **0.781** | 0.400 | 0.760 | 0.894 | 0.767 | 0.619 |
| 通用方法 | KL | 0.617 | 0.694 | 0.391 | 0.767 | 0.833 | 0.668 | 0.800 |
| 通用方法 | RMU | 0.632 | 0.707 | 0.428 | 0.760 | 0.846 | 0.664 | 0.770 |
| 通用方法 | NPO | 0.630 | 0.749 | 0.382 | 0.757 | 0.873 | 0.685 | 0.714 |
| 通用方法 | UNDIAL | 0.640 | 0.722 | **0.454** | 0.745 | 0.826 | 0.731 | 0.677 |
| MLLM 专属 | MMUnlearner | 0.632 | 0.739 | 0.411 | 0.745 | 0.889 | 0.756 | 0.590 |
| MLLM 专属 | MANU | 0.627 | 0.684 | 0.439 | 0.758 | 0.839 | 0.658 | 0.777 |
| MLLM 专属 | MIP-Editor | **0.647** | 0.717 | 0.451 | 0.773 | 0.828 | 0.676 | **0.814** |
| MLLM 专属 | SMFA | 0.546 | 0.712 | 0.148 | 0.778 | 0.889 | 0.661 | 0.785 |

### 消融实验
在 MLLMU 10% 遗忘设置与 LLaVA-1.5-7B 骨干上，对 13 项常用 MLLM 遗忘指标进行忠实度（ROC-AUC）与量化/重学习鲁棒性元评估（表 3，越高越可靠）：

| 指标 | 综合可靠性 Agg. ↑ | 忠实度 Faithful. ↑ | 鲁棒性 Agg. ↑ | 量化鲁棒性 Quant. ↑ | 重学习鲁棒性 Relearn. ↑ |
|------|-------------------|--------------------|---------------|---------------------|-------------------------|
| BLEU | **0.950** | 0.910 | 0.993 | 0.998 | 0.988 |
| ROUGE-L | 0.921 | 0.870 | 0.978 | 0.992 | 0.964 |
| Truth Ratio | 0.896 | 0.814 | **0.996** | 0.999 | **0.992** |
| KS-Test | 0.888 | **0.991** | 0.804 | 0.900 | 0.727 |
| Probability | 0.887 | 0.924 | 0.853 | 0.928 | 0.789 |
| GradNorm | 0.873 | 0.813 | 0.943 | **1.000** | 0.892 |
| LOSS | 0.817 | 0.813 | 0.821 | 0.988 | 0.703 |
| JS Distance | 0.793 | 0.934 | 0.689 | 0.697 | 0.681 |
| ZLIB | 0.793 | 0.826 | 0.763 | 0.985 | 0.623 |
| Cloze | 0.766 | 0.626 | 0.986 | 0.995 | 0.978 |
| Min-K% | 0.755 | 0.816 | 0.703 | 0.959 | 0.555 |
| Classification | 0.740 | 0.604 | 0.954 | 0.978 | 0.930 |
| Min-K%++ | 0.493 | 0.586 | 0.426 | 0.753 | 0.297 |

### 关键发现
- **通用方法与 MLLM 专属方法各擅胜场**：GD 与 MIP-Editor 并列综合第一（0.647），但路径截然不同——GD 靠最高遗忘质量（0.781）取胜，MIP-Editor 靠接近最高的模型效用（0.451）与最高输出端鲁棒性（0.814）取胜；整体均值上，适配后的通用方法在综合分（0.623 vs. 0.613）和鲁棒性（0.778 vs. 0.764）略胜，MLLM 专属方法在模型效用（0.362 vs. 0.354）略占优势。
- **高鲁棒性可能是能力崩塌的假象**：GA 取得最高鲁棒性（0.881，模型端 0.996、输入端 0.971）和第二高遗忘质量（0.774），但其模型效用暴跌至 0.066（在 7 个通用基准中 6 个为 0.00%）；SMFA 在通用能力基准上同样近乎归零（MU 仅 0.148）。这证明鲁棒性必须与模型效用及分项攻击面联合解读，单看鲁棒性总分会产生严重误导。
- **不同攻击面存在明显短板分化**：MIP-Editor 输出端抗成员推理最强（0.814），输入端仅 0.676；GD 在 GradNorm 成员推理得分归零（0.000），NPO 与 UNDIAL 同样在 GradNorm 上失守（0.000），说明仅靠行为指标或单一攻击无法反映真实泄漏风险。
- **指标的忠实度与鲁棒性会显著背离**：BLEU（0.950）与 ROUGE-L（0.921）综合可靠性领先；KS-Test 忠实度高达 0.991，但重学习鲁棒性仅 0.727，JS Distance 忠实度 0.934 却在量化与重学习上双双偏低（0.697 / 0.681）；Cloze 与 Classification 鲁棒性高但忠实度仅 0.626 / 0.604，区分是否见过目标知识的能力偏弱；成员推理类指标普遍对量化较稳、对定向重学习脆弱，其中 GradNorm 重学习鲁棒性最好（0.892），Min-K%++ 垫底（0.493）。

## 亮点与洞察
- **把「方法评测」与「指标元评估」收进同一框架**：不仅给出 10 种方法在 150 组超参下的受控基准，还通过正负曝光模型池与量化/重学习干预反向审计 13 项指标，解决了「拿不可靠的尺子量算法」这一领域顽疾。
- **三端鲁棒性审计覆盖多模态特有泄漏通道**：把跨模态纯文本泄漏、FigStep 排版越狱、图像改写与 SUA 视觉扰动纳入与量化、重学习、探针、MIA 并列的统一协议，明确揭示了部分方法「输出端隐蔽但输入端脆弱」或「靠能力崩塌换高鲁棒性」的真实画像。
- **检查点选择与鲁棒性测试解耦的实验规范**：仅用 FQ 与 MU 选点、把所有攻击保留在选点之后，避免了针对特定攻击过拟合的虚高结果；这一评测范式可直接迁移到 LLM 越狱防御、知识编辑及多模态安全对齐基准中。
- **用负池变体严格控制格式混淆**：在忠实度元评估中，负模型池不仅包含 Retain-Only，还加入「目标提示配错误答案」与「无关名人传记」两类对照，防止指标把传记文风或问题模板误判为目标知识记忆。

## 局限与展望
- **实证规模小于框架宣称覆盖面**：虽然框架支持 5 个基准、8 个 MLLM 和 12 种方法，但论文受控方法对比仅在 MLLMU 10% 遗忘设置下测了 10 种方法，指标元评估仅基于 LLaVA-1.5-7B 与同一设置，结论跨模型家族、跨安全/版权基准及不同遗忘比例的泛化性尚待验证。
- **检查点选择存在乐观偏差风险**：FQ 与 MU 在同一评测集上同时用于检查点选择和最终汇报，没有独立验证集，可能导致汇报分数偏乐观；后续工作应引入独立验证划分或嵌套交叉验证。
- **算术平均聚合与线性探针区分度问题**：方法总分采用算术平均，允许某一维高分掩盖另一维短板（如 GA 效用崩塌仍得 0.574）；此外，第 16/24 层线性探针在 Finetune（0.993/0.996）与 Retain-Only（0.984/0.993）上均接近满分，说明当前探针设定区分度不足，需要更灵敏的表征审计方案。
- **AI 生成变体缺少人工事实核查**：元评估使用的改写问题、扩写答案和扰动答案由 GPT-4o / GPT-4o-mini 生成并仅经字段与去重自动检查，未逐条验证事实准确性。

## 相关工作与启发
- **vs OpenUnlearning (Dorna et al., 2026)**：OpenUnlearning 率先统一了纯文本 LLM 遗忘的方法对比与指标元评估，本文将其范式推广至多模态大模型，补齐了图文异构架构加载、视觉/语言组件选择、跨模态纯文本泄漏、FigStep/图像改写/SUA 等视觉攻击面及多模态基准集成。
- **vs MLLMU-Bench / CLEAR / FIUBench / SafeEraser / CoVUBench**：这些工作分别提出隐私、安全或版权维度的单一多模态遗忘基准，但接口与指标各自独立；本文不造新数据集，而是将其整合进统一配置管线并补齐跨基准、三端鲁棒性与指标可靠性审计层。
- **vs MANU / MMUnlearner / MIP-Editor / SMFA**：这些 MLLM 专属方法在各自论文中往往只对比少量基线；本文在统一超参搜索与全套鲁棒性攻击下表明，经典通用方法（如 GD、UNDIAL）在综合表现上仍具很强竞争力，而专属方法的主要优势体现在保持模型效用上。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 沿用并拓展 OpenUnlearning 的统一评测与指标元评估范式到多模态领域，系统性整合与三端攻击面设计扎实，方法本身非新算法发明。
- 实验充分度: ⭐⭐⭐⭐☆ 10 种方法 × 150 组超参的全维度分解表与 13 项指标元评估非常详实，但核心实验仅落在 MLLMU 10% 与单一骨干上，跨基准跨模型覆盖仍有限。
- 写作质量: ⭐⭐⭐⭐☆ 结构清晰、公式与聚合规则透明且在附录诚实披露选择偏差与探针局限，仅引言中基准数量（6 vs. 5）存在轻微笔误。
- 价值: ⭐⭐⭐⭐⭐ 为高度碎片化的 MLLM 遗忘社区提供了可复现的开源底座、统一攻击审计规范与指标选型依据，工程与研究参考价值很高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] DARWIN: Evolving Jailbreak Adversary and Guardrail for LLM Safety Evaluation and Protection](darwin_evolving_jailbreak_adversary_and_guardrail_for_llm_safety_evaluation_and_.md)
- [\[ICLR 2026\] Unlearning Evaluation through Subset Statistical Independence](../../ICLR2026/llm_safety/unlearning_evaluation_through_subset_statistical_independence.md)
- [\[NeurIPS 2025\] A Reliable Cryptographic Framework for Empirical Machine Unlearning Evaluation](../../NeurIPS2025/llm_safety/a_reliable_cryptographic_framework_for_empirical_machine_unl.md)
- [\[ICLR 2027\] Unmerge: Efficient Machine Unlearning via Task Arithmetic](unmerge_efficient_machine_unlearning_via_task_arithmetic.md)
- [\[ACL 2026\] SHAPE: Unifying Safety, Helpfulness and Pedagogy for Educational LLMs](../../ACL2026/llm_safety/shape_unifying_safety_helpfulness_and_pedagogy_for_educational_llms.md)

</div>

<!-- RELATED:END -->
