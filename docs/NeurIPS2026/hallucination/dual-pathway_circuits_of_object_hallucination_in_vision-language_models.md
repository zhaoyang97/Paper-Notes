---
title: >-
  [论文解读] Dual-Pathway Circuits of Object Hallucination in Vision-Language Models
description: >-
  [NeurIPS 2026][幻觉检测][视觉语言模型] 通过跨5种主流VLM架构的激活修补与条件通路分析，揭示了物体幻觉背后的视觉扎根与幻觉双通路环路机制，证实扎根通路在错误样本上发生极性反转，并通过微调抑制幻觉通路实现高达76%的幻觉率相对降幅。 多模态大语言模型（VLM）在图文跨模态对齐与推理任务上取得了突破性进展…
tags:
  - "NeurIPS 2026"
  - "幻觉检测"
  - "视觉语言模型"
  - "物体幻觉"
  - "机制可解释性"
  - "激活修补"
  - "环路干预"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/hallucination/dual-pathway_circuits_of_object_hallucination_in_vision-language_models/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/hallucination/dual-pathway_circuits_of_object_hallucination_in_vision-language_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Dual-Pathway Circuits of Object Hallucination in Vision-Language Models

**会议**: NeurIPS 2026  
**arXiv**: [2605.13156](https://arxiv.org/abs/2605.13156)  
**代码**: [https://github.com/jiaxin26/DualPath-VLM](https://github.com/jiaxin26/DualPath-VLM)  
**领域**: 幻觉  
**关键词**: 视觉语言模型, 物体幻觉, 机制可解释性, 激活修补, 环路干预  
**网页版**: [https://papernotes.org/NeurIPS2026/hallucination/dual-pathway_circuits_of_object_hallucination_in_vision-language_models/](https://papernotes.org/NeurIPS2026/hallucination/dual-pathway_circuits_of_object_hallucination_in_vision-language_models/)  

## 一句话总结
通过跨5种主流VLM架构的激活修补与条件通路分析，揭示了物体幻觉背后的视觉扎根与幻觉双通路环路机制，证实扎根通路在错误样本上发生极性反转，并通过微调抑制幻觉通路实现高达76%的幻觉率相对降幅。

## 研究背景与动机
多模态大语言模型（VLM）在图文跨模态对齐与推理任务上取得了突破性进展，然而模型在生成过程中频繁出现物体幻觉（Object Hallucination），即描述画面中未曾出现的目标、属性或关系。这种现象严重削弱了模型在医疗诊断、具身控制和安全决策等严肃场景下的可信度。现有的幻觉缓解策略主要集中在对齐阶段强化学习（RLHF）、解码阶段对比采样（如 VCD、OPERA）或生成后的外部工具后验修正，大多将模型视为黑盒，缺乏对其内部表征传递与决策形成的机理解析。

然而，从机制可解释性（Mechanistic Interpretability）角度剖析VLM面临独特挑战：视觉信息进入语言模型的方式在不同模型架构间差异巨大（如直接嵌入拼接、MLP投影器映射或专有交叉注意力机制），相关计算在跨模态表示与LLM自注意力之间复杂交织。这引发了一个核心疑问：引发物体幻觉的神经环路（Circuits）究竟是由具体模型架构决定的偶然特化，还是多模态预训练过程中普遍涌现的通用机制？同时，单一组件级别的激活修补无法厘清内部组件间的协作与冗余关系，难以解释模型在正确回答与幻觉之间发生切换的内在逻辑。

针对上述瓶颈，本文在五种代表性VLM架构上系统开展了基于因果激活修补的跨模型环路发现，提出了条件通路分析（Conditional Pathway Analysis, CPA）以解耦通路内部交互，并结合无重训的靶向输出缩放干预进行因果验证。**核心 idea：VLM 内部普遍存在「视觉扎根」与「诱发幻觉」的功能解耦双通路环路，幻觉的发生并非视觉信息缺失，而是扎根通路在强语言先验干扰下发生了系统性的因果极性反转；通过靶向缩放抑制幻觉通路组件即可在极低精度损失下大幅削减物体与关系幻觉。**

## 方法详解

### 整体框架
本文提出的双通路环路分析与干预流水线包含三个紧密衔接的阶段：
1. **多架构激活修补与环路抽取**：对干净输入与视觉Token加噪腐蚀输入进行单组件恢复，度量间接效应（Indirect Effect, IE），通过统计显著性检验（Benjamini-Hochberg FDR校正）和效应量（Cohen's $d$）将神经组件划分为正向促进真实预测的「视觉扎根通路」与助长错误生成的「幻觉通路」；
2. **条件通路分析（CPA）与极性诊断**：联合激活通路内全部组件，度量联合效应与单组件效应和的差值（Interaction）及无极性幅值差（MagDiff），解耦组件间的冗余性/协同性，并检验通路在正确与幻觉子集间的因果贡献漂移；
3. **靶向输出缩放干预与迁移验证**：针对幻觉通路组件在推理阶段实施输出线性缩放（$h_{\text{out}}' = s \cdot h_{\text{out}}$），并结合Top-$k$敏感筛选与跨基准测试验证因果有效性。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["图文输入 (Clean / Corrupt 3σ 视觉噪声)"] --> B["跨架构适配激活修补<br/>计算各注意力与MLP层的间接效应 IE"]
    B --> C["双通路环路抽取<br/>FDR校正与Cohen's d符号划定"]
    C --> D["条件通路分析 (CPA)<br/>联合恢复度量 MagDiff 与极性翻转检验"]
    D --> E["Logit Lens 逐层投影验证<br/>各层边际 Logit 贡献验证"]
    E --> F["靶向组件输出缩放干预<br/>h' = s · h (或Top-k筛选抑制)"]
    F --> G["多基准因果迁移评估<br/>POPE各分段 / AMBER存在与关系幻觉"]
```

### 关键设计

**1. 跨架构适配激活修补与因果环路抽取：精确解耦视觉扎根与幻觉通路**
现有激活修补主要面向纯文本模型，在跨模态场景下因输入注入方式各异（Qwen3-VL 的嵌入直接拼接、LLaVA/InternVL3 的 MLP 投影、Llama-3.2-Vision 的交错交叉注意力）而难以统一。本文构建了统一的层级修补适配器，并在第0层对所有视觉Token施加 $3\sigma_{\text{visual}}$ 的高斯噪声将模型准确率拉低至随机猜测水平。对于特定层与组件 $(L, C)$，通过将其干净表征重新植入腐蚀前向传播，计算最终预测Token位置（Yes/No）的对数几率差恢复程度作为间接效应：
$$\mathrm{IE}(L, C) = \Delta_{\text{patched}}(L, C) - \Delta_{\text{corrupt}}$$
其中 $\Delta = \mathrm{logit}(\text{correct}) - \mathrm{logit}(\text{incorrect})$。在 POPE-adversarial 上将样本根据模型是否幻觉划分为正确组与幻觉组，利用 Welch's $t$ 检验并经 Benjamini-Hochberg 校正（FDR $\alpha=0.05$）。设定阈值筛选效应量 $|d| > 0.3$：当 $d > 0$ 时归入视觉扎根通路（正确样本上正向贡献更大），当 $d < 0$ 时归入幻觉通路（错误样本上优先激活）。

**2. 条件通路分析（CPA）：突破单组件局限以揭示信息冗余与极性反转**
单组件修补无法区分多个组件是提供重叠信息（冗余）还是协同激发（协同），且全环路求和会相互抵消符号。CPA针对单一通路 $\mathcal{P}=\{C_1, \dots, C_k\}$ 分别度量全部组件同时恢复的联合效应 $\mathrm{IE}(\mathcal{P}) = \Delta_{\text{patched}}(\mathcal{P}) - \Delta_{\text{corrupt}}$ 与加和效应的差值。为避免符号极性混淆，定义无极性幅值差：
$$\mathrm{MagDiff}(\mathcal{P}) = |\mathrm{IE}(\mathcal{P})| - \sum_{i=1}^k |\mathrm{IE}(C_i)|$$
若 $\mathrm{MagDiff} < 0$，说明联合效应小于个体幅值和，表现为高度冗余。CPA诊断发现，所有模型的双通路在各子集下的幅值比 $|\mathrm{IE}(\mathcal{P})| / \sum |\mathrm{IE}(C_i)|$ 均稳定处于 $[0.07, 0.69]$（均值 0.32），展现强信息冗余。关键突破在于极性检测：扎根通路在正确样本上均值 IE 为正（+0.13 至 +1.59），而在幻觉样本上 $67\% \sim 79\%$ 的组件翻转为负（均值 IE 骤降至 -1.08 至 -0.07，跨子集 $d \in [-2.45, -1.60]$，$p < 0.001$）。这表明在幻觉样本中，视觉扎根通路携带的拷贝并未消失，而是被强文本先验同化牵引，反而强化了幻觉答案。

**3. 靶向输出缩放干预与 Top-$k$ 敏感核过滤：超越静态线性转向的因果抑制**
为了在不依赖重新微调或外置探针的情况下因果验证幻觉通路的作用，本文对属于幻觉通路（$d < 0$）的组件输出直接施加缩放抑制：
$$h_{\text{out}}' = s \cdot h_{\text{out}}, \quad s \in \{0.0, 0.25, 0.5, 0.75\}$$
对于如 LLaVA 等幻觉通路跨越30个组件的高发散模型，全量抑制会导致准确率大幅下跌（$9.0\,\text{pp}$）。为此设计了 Top-$k$ 显著度衰减策略，按效应量绝对值 $|d|$ 排序仅对前 $k$ 个组件实施缩放。与传统表征工程中沿单一均值差向量或探针方向调整的静态线性转向（ITI、Mean-Difference Projection）相比，奇异谱几何分析证实幻觉信号的主方向仅占方差的 $45\% \sim 69\%$（参与比 $\mathrm{PR} \in [2.4, 6.8]$），静态单方向必然受限；而组件级输出缩放有效约束了多维扰动空间，实现了显著更高的净收益。

## 实验关键数据

### 主实验
在 POPE-adversarial 400样本独立测试集上的主评估结果如下（超参数在100样本验证集上选取，准确率容差 $\le 2\,\text{pp}$）：

| 模型架构 | Backbone / 层数 | 干预配置 | 基线幻觉率 | 干预后幻觉率 | 幻觉相对降幅 | 基线准确率 | 干预后准确率 | 准确率变化 |
|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-8B | Qwen3 (36L) | $s=0.25$, 全12组件 | 8.4% | 4.0% | **52%** | 88.2% | 87.2% | -1.0 pp |
| LLaVA-v1.6-7B | Mistral (32L) | $s=0.5$, Top-10组件 | 5.0% | 3.0% | **40%** | 88.5% | 88.5% | 0.0 pp |
| Llama-3.2-V-11B | Llama-3 (40L) | $s=0.5$, 全20组件 | 18.4% | 4.4% | **76%** | 84.6% | 84.4% | -0.2 pp |
| InternVL3-8B | Qwen2.5 (28L) | $s=0.5$, 全6组件 | 15.6% | 5.6% | **64%** | 88.4% | 86.4% | -2.0 pp |
| InternVL3-14B | Qwen2.5 (48L) | $s=0.5$, 全16组件 | 15.5% | 9.0% | **42%** | 88.0% | 87.8% | -0.3 pp |

### 消融与对照实验
表征转向基线对比、LLaVA Top-$k$ 稀疏化消融及扎根通路反向抑制对照：

| 对照组与消融配置 | 评测模型 | 幻觉率变化 ($\Delta \mathrm{H}$) | 准确率变化 ($\Delta \mathrm{Acc}$) | 机制说明 |
|---|---|---|---|---|
| 随机组件抑制 (Random Control, 5 seeds) | Llama-3.2-V-11B | +7.2 pp | -1.5 pp | 随机缩放无针对性，反向加剧幻觉 |
| 均值差投影 (Mean-Difference Projection) | Llama-3.2-V-11B | +1.0 pp | -0.5 pp | 静态向量饱和，无法捕获多维分散信号 |
| 探针推理干预 (Probe-based ITI, $\alpha=-20$) | Llama-3.2-V-11B | -7.0 pp | -1.8 pp | 仅捕获部分主成分，效果不及组件缩放的一半 |
| 统一输出缩放 (本文, $s=0.5$) | Llama-3.2-V-11B | **-14.0 pp** | -0.2 pp | 组件级协同抑制，捕获完整多维偏差 |
| LLaVA Top-$k$ 消融: $k=3$ ($s=0.5$) | LLaVA-v1.6-7B | +1.5 pp | +0.8 pp | 组件数过少，未能覆盖关键诱发回路 |
| LLaVA Top-$k$ 消融: $k=10$ ($s=0.5$, 优选) | LLaVA-v1.6-7B | **-2.0 pp** | 0.0 pp | 最佳平衡点，相对降幅40%且零精度损失 |
| LLaVA Top-$k$ 消融: $k=30$ (全抑制, $s=0.5$) | LLaVA-v1.6-7B | -3.5 pp | **-9.0 pp** | 环路过发散导致任务常规特征表达崩溃 |
| 扎根通路反向对照 ($s=0.0$, 扎根全置零) | 全体5个模型 | 幻觉率归零/盲猜 | 暴跌至 ~50% (随机) | 双重分离证实：扎根通路为任务性能命脉 |

### 关键发现
- **双通路的宏观空间共性与微观布线差异**：宏观层面上，幻觉通路组件高度聚集在网络浅层与首尾边界，扎根通路集中在中后层（Fisher检验全数 $p > 0.05$ 支持宏观同构）；但微观层面上各模型层间效应量相关系数极低（$|r| \le 0.33$），甚至同家族的 InternVL3-8B 与 14B 亦不具备微观相似性，说明双通路结构是多模态自监督训练的通用产物而非架构直接决定。
- **跨基准与幻觉类型的选择性迁移**：在 AMBER 基准上，POPE 抽取的环路在存在性问题（10%~42% 相对降幅）和关系幻觉（36%~47% 相对降幅）上展现出强迁移性，但对属性幻觉几乎无效（仅微弱改善或无变化）。这表明关系幻觉与存在幻觉高度共用语言先验回路，而属性幻觉更多源于细粒度视觉特征提取瑕疵。

## 亮点与洞察
- **发现扎根通路的因果极性反转现象**：传统认知常将幻觉归咎于「视觉通路未激活」或「特征丢失」，本文通过 CPA 严格证明扎根通路表征拷贝始终存在，但在错误样本中因果贡献直接反转，实质是被语言偏置所劫持同化。
- **几何奇异谱击穿静态单方向转向假设**：通过量化参与比（$\mathrm{PR}$）和主奇异值方差占比（$< 70\%$），严格从几何角度证明了线性探针方法（ITI）在缓解幻觉上的理论上限，确立了组件级缩放干预的优越性。
- **可复用的跨模态激活修补范式**：针对拼接、投影、交叉注意力等异构视觉注入机制，提供了一套归一化噪声扰动与统一接口的因果追踪工具链。

## 局限与展望
- **干预超参数依赖预留集**：缩放比例 $s$ 与组件截止数 $k$ 目前仍需在小规模有标注验证集上进行网格搜索确定，尚未实现全自动自适应缩放。
- **仅针对二值判别式任务抽取**：环路抽取主要基于 POPE 的 Yes/No 判别，对于复杂长文本开放式生成（如自由图像描述）中的幻觉传播路径，因果修补接口定义尚需拓展。
- **属性幻觉环路尚未解耦**：研究所抽取的回路对属性幻觉迁移效果较弱，未来需在细粒度属性基准上独立进行因果图挖掘与多环路联合干预。

## 相关工作与启发
- **vs ITI (Li et al., NeurIPS 2024)**：ITI 假设模型内部存在单维度的「真实/幻觉」线性转向向量并沿该方向偏移激活；本文证明幻觉信号高维分散（PR高达2.4~6.8），组件级缩放比单静态方向能取得高出一倍的幻觉抑制效果。
- **vs OPERA / VCD (Huang et al., CVPR 2024; Leng et al., CVPR 2024)**：两者均属于解码阶段黑盒干预，需要多重前向传播生成对比对数几率；本文深入白盒神经环路，在推理时直接对极少数关键组件进行常数级缩放，无需计算额外的对比前向。
- **vs 单组件激活修补研究 (Rudman et al., 2026; Li et al., 2025)**：以往研究局限在孤立注意力头或单层探测；本文首次引入 CPA 方法量化通路级交互与冗余，捕捉到了单组件分析无法察觉的极性反转规律。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统揭示VLM内部解耦的双通路机制与极性反转规律，视角深刻。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖5大主流VLM架构、4种视觉接入模式、4类对比消融及几何特征理论验证。
- 写作质量: ⭐⭐⭐⭐⭐ 论证环环相扣，因果逻辑严密，术语定义清晰自洽。
- 价值: ⭐⭐⭐⭐⭐ 为大模型白盒理解提供了里程碑式的可解释性工具与低开销因果干预手段。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Mitigating Object Hallucination in Large Vision-Language Models via Contrastive Decoding](https://papernotes.org/NeurIPS2026/hallucination/mitigating_object_hallucination_in_large_vision-language_models_via_contrastive_/)
- [\[NeurIPS 2026\] Mitigating Object Hallucination in Large Vision-Language Models via False Discovery Controlled Visual Data Splitting](https://papernotes.org/NeurIPS2026/hallucination/mitigating_object_hallucination_in_large_vision-language_models_via_false_discov/)
- [\[NeurIPS 2026\] Robustness of Internal Signals for Hallucination Detection in Vision-Language Models](https://papernotes.org/NeurIPS2026/hallucination/robustness_of_internal_signals_for_hallucination_detection_in_vision-language_mo/)
- [\[ICML 2026\] Revis: Sparse Latent Steering to Mitigate Object Hallucination in Large Vision-Language Models](../../ICML2026/hallucination/revis_sparse_latent_steering_to_mitigate_object_hallucination_in_large_vision-la.md)
- [\[ECCV 2026\] Do Not Leave a Gap: Hallucination-Free Object Concealment in Vision-Language Models](https://papernotes.org/ECCV2026/hallucination/do_not_leave_a_gap_hallucination-free_object_concealment_in_vision-language_mode/)

</div>

<!-- RELATED:END -->
