---
title: >-
  [论文解读] One Loss to Rule Them All: Marked Time-to-Event for Structured EHR Foundation Models
description: >-
  [NeurIPS 2026][自监督学习][电子健康档案] 针对结构化电子健康档案中事件不规则采样与连续生理数值紧密耦合的特性，本文提出一种标记时间事件预训练目标 ORA，通过离散化复合代码特定似然联合建模未来事件发生时间与关联数值，显著提升分类、生存预测与回归任务的泛化能力。 大规模基础模型正在深刻改变医疗健康领域的数据挖…
tags:
  - "NeurIPS 2026"
  - "自监督学习"
  - "电子健康档案"
  - "基础模型"
  - "标记时间事件"
  - "自监督预训练"
  - "离散化联合似然"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/self_supervised/one_loss_to_rule_them_all_marked_time-to-event_for_structured_ehr_foundation_mod/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/self_supervised/one_loss_to_rule_them_all_marked_time-to-event_for_structured_ehr_foundation_mod/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# One Loss to Rule Them All: Marked Time-to-Event for Structured EHR Foundation Models

**会议**: NeurIPS 2026  
**arXiv**: [2602.00541](https://arxiv.org/abs/2602.00541)  
**OpenReview**: [https://openreview.net/forum?id=lNy0GEHZYE](https://openreview.net/forum?id=lNy0GEHZYE)  
**领域**: 自监督/表示学习  
**关键词**: 电子健康档案, 基础模型, 标记时间事件, 自监督预训练, 离散化联合似然  
**网页版**: [https://papernotes.org/NeurIPS2026/self_supervised/one_loss_to_rule_them_all_marked_time-to-event_for_structured_ehr_foundation_mod/](https://papernotes.org/NeurIPS2026/self_supervised/one_loss_to_rule_them_all_marked_time-to-event_for_structured_ehr_foundation_mod/)  

## 一句话总结
针对结构化电子健康档案中事件不规则采样与连续生理数值紧密耦合的特性，本文提出一种标记时间事件预训练目标 ORA，通过离散化复合代码特定似然联合建模未来事件发生时间与关联数值，显著提升分类、生存预测与回归任务的泛化能力。

## 研究背景与动机
大规模基础模型正在深刻改变医疗健康领域的数据挖掘范式，通过从海量结构化电子健康档案（EHR）中抽取通用表征，实现跨任务、跨队列与跨机构的知识迁移。受大语言模型成功的启发，现有主流 EHR 基础模型（如 BEHRT、CEHR-GPT、Context Clue）普遍将临床就诊记录类比为自回归离散标记序列，采用类似自然语言处理的“下一个标记预测”（Next-Token Prediction, NTP）目标进行自监督预训练，并在各类下游临床分类任务中刷新了基准表现。

然而，临床电子健康档案与线性排列的自然语言存在本质差异。真实的 EHR 数据并非规整的 token 流，而是由不规则采样的异构医疗事件构成，且大量关键事件（如检验指标、生命体征、药物剂量）自带连续数值测量。传统方案通常在输入端采用人工修补策略，例如插入离散时间 token、学习时间与数值嵌入、或对测量值划分固定区间桶。这些改进仅局限在“数据如何输入编码”，却完全忽略了预训练损失函数本身与数据生成机制的错配：NTP 损失既无法显式监督事件发生的时间间隔，又割裂了“何时发生事件”与“指标测量值高低”之间的相互依赖关系，更忽略了由于随访截断导致的右删失（right censoring）结构性缺失问题。

近期探索时间事件（Time-to-Event, TTE）或时间点过程（TPP/MTPP）的方案（如 MOTOR、SurvivEHR、ICareFM）虽引入了时间轴建模，但往往假设时间与数值条件独立，或仅针对极端异常值建立替代损失，且难以稳健应对并发医疗事件与全量混合类型数据。**核心 idea：将结构化 EHR 建模为代码特异的标记时间点过程，通过分位点离散化联合估计每个临床代码未来首次发生的到期间隔与连续测量值概率分布，并在单一复合似然框架下优雅容纳无值事件、并发事件与右向删失。**

## 方法详解

### 整体框架
ORA 的核心思想是彻底摆脱将临床就诊记录视为平铺离散 token 序列的局限，从标记点过程（Marked Temporal Point Process）的生成机制出发设计预训练目标。给定患者按时间排序的临床事件历史，模型不单预测下一个代码是什么，而是针对医疗词表中的所有潜在代码，预测该代码未来首次出现的等待时间间隔 $\Delta t$ 以及伴随的数值测量 $v$。

该预训练目标对底层时序编码架构完全解耦，既适用于基于局部注意力与旋转位置编码（RoPE with age）的因果 Transformer 解码器，也适用于具备线性复杂度与长序列选择性状态空间建模能力的 Mamba 架构。输入序列经过分层事件编码（将医疗代码、量化分位嵌入与时间差嵌入求和）后，经骨干网络提取出各时刻的隐藏表征。随后，模型通过轻量级共享投影头与双路映射，输出离散化的时间-数值联合概率分布矩阵，依据统一的标记时间事件似然函数端到端训练。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["输入临床序列<br/>(时间 t, 代码 m, 数值 v)"] --> B["分层事件编码与骨干抽取<br/>Transformer / Mamba 隐藏表征"]
    B --> C["代码特异标记点过程建模"]
    subgraph C ["代码特异标记点过程建模"]
        direction TB
        C1["双向分位点离散化<br/>T×V 联合网格与参数共享预测头"]
        C2["复合标记时间事件似然<br/>全事件联合建模 + 删失生存边际化"]
        C1 --> C2
    end
    C --> D["端到端表征评估<br/>分类 (AUROC) / 生存 (C-index) / 回归 (R²)"]
```

### 关键设计

**1. 代码特异标记点过程建模：解耦事件并发并引入无偏生存目标**

传统多元时间点过程（TPP）通常对下一次事件发生的时间间隔 $\Delta t$ 与代码类型 $m$ 建模瞬时风险强度函数 $\lambda(t)$。但在真实临床环境中，多项诊断、医嘱和检验常在同一次就诊中瞬时记录，导致 $\Delta t \approx 0$，极易引发强度函数积分数值崩溃与训练不稳定。

为克服这一难题，ORA 改变建模视角，考察对于任意时间点 $j$ 之后，每种医疗代码 $m$ 的**首次发生事件** $f_{i,j}^m = (\Delta t_j^m, v, \delta, m)$。若代码 $m$ 在未来被观察到，则事件指示符 $\delta=1$，$\Delta t_j^m$ 为当前时刻到该代码发生的时间差，$v$ 为对应数值；若该代码在随访结束前从未发生，则记为右向删失（$\delta=0$），时间差记为至最后一次观测的时间 $\Delta t_j^m = t_{i,N_i} - t_{i,j}$。假设各代码首次发生在给定患者上下文历史 $\mathcal{H}_{i,<j}$ 下条件独立，模型构建全集复合似然：
$$
\tilde{\mathcal{L}}_{\textsc{ORA}}(\theta) = \prod_{i=1}^N \prod_{j \in [1..N_i]} \prod_{(\Delta t, m, v, \delta) \in \mathcal{F}_{i,j}} p_{\theta_m}(\Delta t, v, \delta \mid \mathcal{H}_{i,<j})
$$
这种重构不仅消除了对严格时序先后的依赖、稳健吸收并发事件，还赋予了模型在每个时刻密集监督多种未来潜在疾病与检查轨迹的能力，显著提高了自监督预训练的数据利用效率。

**2. 双向分位点离散化：高维连续联合密度的非参数近似**

直接对包含任意连续数值 $v$ 与等待时间 $t$ 的联合连续似然求积分需要对危险度函数施加严格的参数化假设（如高斯分布或威布尔分布），这在高度异质、多峰且偏态的医疗指标分布中极易失准。受离散时间生存模型（DeepHit）的启发，ORA 采用自适应非参数分位点网格将连续空间离散化。

具体而言，模型对每个代码预先依据经验边缘分布构建 $T$ 个时间分位区间与 $V$ 个数值分位区间，使最终输出为一个维度为 $T \times V$ 的概率矩阵 $P^m(x) \in [0, 1]^{T \times V}$。矩阵中的元素 $P^m[k, l]$ 代表事件在第 $k$ 个时间分位与第 $l$ 个数值分位联合发生的概率。设映射函数 $q_m(t, v)$ 返回观测对所归属的网格索引，当 $v$ 为空或缺失时（如纯诊断/手术代码），$q_m(t, \cdot)$ 返回对应的时间分位。

**3. 复合标记时间事件似然：全事件联合建模与删失生存边际化**

通过上述网格离散化，ORA 的对数似然函数可分解为两大部分：
$$
\log \tilde{\mathcal{L}}_{\textsc{ORA}}(\theta) = \sum_{i=1}^N \sum_{j=1}^{N_i} \sum_{(t, m, v, \delta) \in \mathcal{F}_{i,j}} \left[ \delta \log P_{\theta}^m[q_m(t,v)](\mathcal{H}_{i,<j}) + (1-\delta) \log \left( 1 - \sum_{k=1}^{q_m(t,\cdot)} \sum_{l=1}^V P_{\theta}^m[k,l](\mathcal{H}_{i,<j}) \right) \right]
$$
对于实际发生的观测事件（$\delta=1$），损失退化为标准的交叉熵目标，促使网络将概率质量精确聚焦在正确的时空分位桶中；对于随访期内未发生的删失事件（$\delta=0$），损失促使模型压低在观测窗口结束前发生该事件的累积边际发生概率，即将所有可能的数值维度 $l \in [1..V]$ 彻底边际化。对于非数值型代码（如 ICD 诊断代码），模型直接对 $V$ 维度边际化求和，从而无缝统一了混合类型事件。

### 损失函数 / 训练策略
在网络预测头实现上，为避免词表规模扩大造成参数爆炸，模型引入了两阶段参数共享预测头：骨干网络输出维度 $D$ 首先经共享投影层降维至 $D_2$，随后分流至非数值代码预测头与数值代码预测头分别生成概率矩阵。预训练词表采用基于经验信息熵的过滤机制，筛选全数据集信息量最大的事件代码。模型主干分别验证了 11 层 Transformer（隐藏维 768，上下文 8192，约 119M 参数）与 28 层 Mamba（状态空间维 768，中介维 1536，约 120M 参数）。训练阶段超参数设定时间区间 $T=8$、数值区间 $V=5$，在千万级事件上采用 AdamW 与余弦退火学习率调度进行端到端优化。

## 实验关键数据

### 主实验
评估涵盖两大医疗体系数据集：公开重症监护数据集 MIMIC-IV（36.4 万患者）与哥伦比亚大学欧文医学中心私有数据集 CUMC（670 万患者全院轨迹）。实验覆盖 7 项二分类任务（院内死亡率、住院超7天 LOS、30天再入院、心肌梗死 AMI、代谢相关脂肪肝 MASLD、缺血性中风 Stroke、乳糜泻 Celiac）、4 项时间事件生存预测任务（C-index）与 4 项重要实验室检验指标数值回归任务（肌酐 Creatinine、血小板 Platelets、氧分压/血氧 PaO2/SpO2、血糖 Glucose）。所有基础模型均固定表征进行线性探测（Linear Probing）评估。

下表汇总了 MIMIC-IV 数据集上各模型在三大任务族群上的代表性评估表现（以 Transformer 骨干为主）：

| 模型 | 分类: 死亡率 (AUROC) | 分类: AMI (AUROC) | 生存: AMI (C-index) | 生存: Stroke (C-index) | 回归: 肌酐 ($R^2$) | 回归: 血小板 ($R^2$) |
|------|---------------------|------------------|-------------------|----------------------|-------------------|---------------------|
| XGBoost / 最近值基线 | 0.882 | 0.807 | 0.651 (DeepHit) | 0.574 (DeepHit) | 0.877 (最近值) | 0.910 (最近值) |
| CC-Llama (NTP) | 0.901 | 0.796 | 0.810 | 0.843 | 0.319 | 0.290 |
| MOTOR (TTE) | 0.954 | 0.825 | 0.811 | 0.832 | 0.556 | 0.298 |
| SurvivEHR (MTPP) | 0.898 | 0.803 | 0.756 | 0.832 | 0.607 | 0.437 |
| ICareFM (异常数值TTE) | 0.935 | 0.802 | 0.757 | 0.809 | **0.784** | **0.844** |
| **ORA (Transformer)** | **0.965** | **0.827** | **0.833** | **0.890** | 0.603 | 0.605 |
| **ORA (Mamba)** | 0.939 | 0.832 | 0.856 | 0.849 | 0.645 | 0.659 |

在外部验证集 CUMC 上，ORA 同样展现出全面优势，平均二分类 AUROC 达到 0.834，时间事件预测平均 C-index 达到 0.755，均位列同架构基线榜首。

### 消融实验
为了彻底排除网络架构（Transformer vs. Mamba）或分词器（Tokenizer）引入的混淆变量，研究在严格固定分词器与骨干容量（119M 参数）的条件下，直接对比不同预训练损失函数对下游表征迁移质量的影响：

| 配置 / 预训练损失 | 分类任务平均表现 | 时间事件预测平均表现 | 检验指标回归平均表现 ($R^2$) | 说明 |
|------------------|----------------|-------------------|----------------------------|------|
| **ORA (完整联合目标)** | **最强 (AUROC 0.800)** | **最强 (C-index 0.815)** | **全面领先 NTP/TPP (0.415)** | 联合建模时间与连续数值分布 |
| **TPP (仅建模时间间隔)** | 良好 (AUROC 0.794) | 接近顶峰 (C-index 0.817) | 低迷 (平均 $R^2$ 约 0.325) | 边际化测量值，数值感知缺失 |
| **NTP (下一个标记预测)** | 较弱 (AUROC 0.776) | 显著落后 (C-index 0.735) | 最低 (平均 $R^2$ 约 0.310) | 忽略不规则时间差与连续测量 |

在离散区间超参数消融中，对比了时间桶 $T \in \{8, 16\}$ 与数值桶 $V \in \{5, 10\}$。实验证明 $T=8, V=5$ 的综合平均排名最佳（1.33），相比过密分桶（如 $T=8, V=10$ 平均排名 3.33）具有更优的收敛稳定性与下游泛化性能。

### 关键发现
- **预训练目标是表征能力的第一驱动力**：在严格控制网络结构和输入编码的前提下，仅将预训练目标从 NTP 替换为 ORA，就能在多项临床预测任务上带来跨数量级的表征提升，证实了损失函数与数据物理结构对齐的极端重要性。
- **时间与数值联合建模无损生存预测**：相比仅预测时间的 TPP 目标，ORA 在大幅提升连续生理指标回归准确率（$R^2$ 提升近一倍）的同时，完全保留了时间事件生存分析的高辨别力（C-index 保持在 0.815-0.890 高位）。
- **专业化 MTPP 的极端权衡代价**：诸如 ICareFM 等仅关注极端异常指标的基线模型虽然在回归指标（$R^2$）上得分很高，但在广义二分类（AUROC 仅 0.719）和全因生存预测上遭遇严重性能滑坡；而 ORA 实现了三大任务族群间最均衡的最佳综合表征。

## 亮点与洞察
- **将临床右删失严谨内化于自监督学习**：创新性地将生存分析中处理未观测事件的生存函数转化为非参数累积边际化损失，不仅解决了传统自监督模型对右删失数据的偏倚估计，更赋予模型天然的零样本/无监督生存建模能力。
- **兼具并发稳健性与混合类型通用性**：突破了传统点过程无法处理并发事件的缺陷，通过“未来各代码首次发生独立”的合理假设，将任意复杂的多变量点过程解耦为高度可并行、密集监督的代码级分位分类。
- **超越分类范式的临床全任务评测体系**：首次系统性地将结构化 EHR 基础模型评估拓展到二分类之外，将时间事件预测与连续生理指标回归作为一等公民任务纳入标准化评估流程，对未来临床基础模型评测具有风向标意义。

## 局限与展望
- **分位点离散化表达能力的固有上限**：当前采用基于经验分布的分位区间桶划分，尽管训练极度稳定，但在面对极其陡峭或高度多峰的临床指标时可能损失细粒度分辨率，未来可探索连续似然参数化或自适应分箱方案。
- **代码间首次发生条件独立的强假设**：复合似然建立在给定历史后各代码首次发生相互独立的简化假设上，虽然换取了高扩展性与并发容忍度，但在强相关并发病症（如并发性心衰与肾衰）中仍略显简化，未来可引入轻量级代码依赖图或因子分解机制。
- **生理动力学连续建模仍有提升空间**：对于剧烈波动的高频 ICU 指标（如氧分压 PaO2），单纯依靠离散联合似然提取的静态表征仍略逊于显式建模生理动力学微分方程或极端阈值门控的专用模型。

## 相关工作与启发
- **vs. NTP 范式 (Context Clue / BEHRT)**：NTP 将医疗事件强制平铺为离散符号序列，依赖人工设计的时序和数值离散 token。ORA 直接通过复合时间点过程联合建模事件时间与连续量，在各类任务上展现出显著更高的特征泛化上限。
- **vs. 纯时间事件模型 (MOTOR)**：MOTOR 引入了无偏时间事件预测，但完全忽略了生理指标的连续取值。ORA 在保留 MOTOR 优良时序建模特性的同时补齐了数值维度，大幅强化了对生理状态细微变化的捕捉能力。
- **vs. 专用标记点过程模型 (SurvivEHR / ICareFM)**：SurvivEHR 假设时间与数值条件独立且对并发事件脆弱；ICareFM 仅对异常数值事件做替代优化而抛弃了非数值代码。ORA 在单一闭环似然中统一了混合数据类型与并发观测，消除了特定子任务过拟合的弊端。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 理论严谨地将标记点过程与非参数生存分析引入 EHR 预训练损失，优雅统一了不规则时间、连续数值与右删失。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖两大跨千万级事件医疗机构、15 项多族群临床任务、控制变量消融与双骨干对比，实验极其详实扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密，数学推导清晰规范，从问题切入到方法构建层层递进。
- 价值: ⭐⭐⭐⭐⭐ 为结构化医疗健康基础模型摆脱单纯模仿自然语言 NTP 提供了标杆性路径，预训练目标设计具有极强的通用参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Calibrating Scientific Foundation Models with Inference-Time Stochastic Attention](https://papernotes.org/NeurIPS2026/self_supervised/calibrating_scientific_foundation_models_with_inference_time_stochastic_attentio/)
- [\[ICML 2026\] Towards One-for-All Anomaly Detection for Tabular Data](../../ICML2026/self_supervised/towards_one-for-all_anomaly_detection_for_tabular_data.md)
- [\[NeurIPS 2026\] SpatialBench: Is Your Spatial Foundation Model an All-Round Player](spatialbench_is_your_spatial_foundation_model_an_all-round_player.md)
- [\[NeurIPS 2026\] CanViT: Toward Active-Vision Foundation Models](https://papernotes.org/NeurIPS2026/self_supervised/canvit_toward_active_vision_foundation_models/)
- [\[CVPR 2026\] Scaling Dense Event-Stream Pretraining from Visual Foundation Models](../../CVPR2026/self_supervised/scaling_dense_event-stream_pretraining_from_visual_foundation_models.md)

</div>

<!-- RELATED:END -->
