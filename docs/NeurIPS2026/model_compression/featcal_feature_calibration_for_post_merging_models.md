---
title: >-
  [论文解读] FeatCal: Feature Calibration for Post-Merging Models
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][模型压缩][模型合并] 针对模型合并后多任务表现相比独立微调专家存在明显性能缺口的问题，本文提出基于前向逐层特征漂移分解的无迭代特征校准方法 FeatCal，通过少量校准样本和线性模块的闭式岭回归更新，在无需梯度下降和不引入任何推理外挂模块的前提下显著恢复多任务准确率。
tags:
  - "NeurIPS 2026"
  - "模型压缩"
  - "模型合并"
  - "特征漂移"
  - "特征校准"
  - "闭式解"
  - "线性模块更新"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/model_compression/featcal_feature_calibration_for_post_merging_models/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/model_compression/featcal_feature_calibration_for_post_merging_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# FeatCal: Feature Calibration for Post-Merging Models

**会议**: NeurIPS 2026  
**arXiv**: [2605.13030](https://arxiv.org/abs/2605.13030)  
**代码**: [https://github.com/egangu/featcal](https://github.com/egangu/featcal)  
**领域**: 模型压缩  
**关键词**: 模型合并, 特征漂移, 特征校准, 闭式解, 线性模块更新  
**网页版**: [https://papernotes.org/NeurIPS2026/model_compression/featcal_feature_calibration_for_post_merging_models/](https://papernotes.org/NeurIPS2026/model_compression/featcal_feature_calibration_for_post_merging_models/)  

## 一句话总结
针对模型合并后多任务表现相比独立微调专家存在明显性能缺口的问题，本文提出基于前向逐层特征漂移分解的无迭代特征校准方法 FeatCal，通过少量校准样本和线性模块的闭式岭回归更新，在无需梯度下降和不引入任何推理外挂模块的前提下显著恢复多任务准确率。

## 研究背景与动机
模型合并（Model Merging）旨在将多个针对不同下游任务精调的专家模型直接融合到单一基座模型中，从而避免高成本的联合多任务重训练，并省去多套专家模型的部署开销。然而，当前主流合并方法（如 Task Arithmetic、AdaMerging、WUDI-Merging 等）所生成的合并模型，在实际各任务上的准确率往往大幅低于对应的单任务专家。这种性能缺口限制了模型合并在真实高要求多任务系统中的实用价值。

深入剖析该性能缺口会发现，合并模型与单任务专家在接收相同输入时，网络各层所产生的隐层表示存在不可忽视的差异，即特征漂移（Feature Drift）。现有针对合并后性能退化的校准工作（例如 Representation Surgery 及其概率变体 ProbSurgery）多聚焦于网络最终输出特征的漂移，往往需要引入额外的推理期插件、深层介入适配器或多轮迭代优化。这类方案不仅破坏了原模型的纯净架构，拖慢推理吞吐，而且未能从网络前向传播的动力学机制上厘清误差是如何在层间产生与累积的。

本文的切入角度是深入探究特征漂移在前向网络中的递归传播机制：每一层的总体漂移均可严格分解为该层映射差异引起的“局部不匹配（Local Mismatch）”与前序各层传入的“上游漂移传播（Upstream-drift Propagation）”。由于上游误差会向后传播，并可能影响任务分数，校准沿网络的前向顺序逐层推进。**核心 idea：用少量任务样本做前向逐层闭式岭回归，以目标特征插值和合并—基座锚点引导线性权重更新，从而减轻特征漂移，无需梯度迭代或额外推理模块。**

## 方法详解

### 整体框架

FeatCal 不重新合并模型，而是用少量任务样本修正已有合并模型的线性权重。通过**前向逐层校准**，它在处理每一层前，用已更新的前缀和对应任务专家分别提取同一批样本的模块输入；然后用**目标特征插值与锚点正则化**构建拟合目标，再通过**任务归一化与闭式求解**算出该层各模块的新权重，整层写回后才继续向下。专家和校准样本只在离线校准时使用；推理时只运行写入新权重的原模型。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["离线：校准样本<br/>合并模型与任务专家"] --> B["前向逐层校准<br/>缓存当前层模块输入"]
    B --> C["目标特征插值<br/>与锚点正则化"]
    R["基座与合并权重"] --> C
    C --> D["任务归一化<br/>与闭式求解"]
    D --> E["整层写回权重"]
    E -->|还有下一层| B
    E -->|校准完成| F["校准后的模型"]
    F --> G["推理：常规前向"]
```

### 关键设计

**1. 前向逐层校准：用更新后的前缀取特征**

同一样本在第 $\ell$ 层的特征漂移 $e_{i,\ell}(x)$，是合并模型输出减去任务专家输出。固定专家输入、只更换层映射，得到局部不匹配 $m_{i,\ell}(x)$；固定合并模型的层映射、把输入从专家特征换成合并模型特征，得到上游漂移传播项。两个差值相加恰好得到总漂移。若层映射在两种输入之间的线段邻域内连续可微，上游项就是路径平均雅可比 $A_{i,\ell}(x)$ 作用于待传播的漂移，因此 $e_{i,\ell}(x)=A_{i,\ell}(x)e_{i,\ell-1}(x)+m_{i,\ell}(x)$。最终特征漂移是各层局部不匹配经后续层传播后的和；残差跳连会直接传递上游偏差，但总漂移不一定放大。最终特征漂移还可能改变任务分数；若专家与合并模型的评分映射不同，即使最终特征相同，分数也可能不同（§3.2–3.3）。

如果在更新浅层之前就缓存深层输入，深层拟合的便不是最终部署时会收到的特征。因此，FeatCal 每到一层，先用更新后的前缀和对应专家在相同样本上缓存各待校准模块的输入。同一层内，注意力投影、MLP 等配置为校准的线性模块共用更新前的层级快照，各自用本模块的缓存求解；不会每求完一个模块就重采同层特征。待该层的更新全部算好后再写回，下一层才重新采集（§4.1、§4.4）。

**2. 目标特征插值与锚点正则化：保留专家指导，不强迫单层修复上游误差**

对任务 $i$ 的某个模块，记已校准前缀和专家产生的输入分别为 $X_i^{\mathrm{cal}}$ 和 $X_i^{\mathrm{exp}}$，专家权重为 $W_i$。若让新权重在 $X_i^{\mathrm{cal}}$ 上直接拟合专家输出 $W_i X_i^{\mathrm{exp}}$，该模块就得为两种输入之间尚存的上游偏差代偿。FeatCal 先插值输入，再用专家权重生成回归目标 $W_i X_i^{\mathrm{tgt}}$：

$$
X_i^{\mathrm{tgt}}=\alpha X_i^{\mathrm{exp}}+(1-\alpha)X_i^{\mathrm{cal}},\qquad \alpha\in[0,1].
$$

当 $\alpha=0$ 时，新权重与专家权重在相同的当前输入上比较，专家映射仍然提供监督；当 $\alpha=1$ 时，目标恢复为未经插值的专家输出。小样本拟合还可能让权重偏离合并结果，因此论文把岭惩罚从原合并权重移到由合并与基座权重构成的单一锚点 $W^{\mathrm{anc}}=\rho W^{\mathrm{mer}}+(1-\rho)W^{\mathrm{base}}$。$\lambda>0$ 控制惩罚强度；$\rho$ 不限于 $[0,1]$，例如主 CLIP 实验用 $\rho=2.0$，即从基座沿合并方向外推，而非取两者之间的平均（§4.2–4.3、§5.1）。

**3. 任务归一化与闭式求解：用固定特征求出可直接写回的权重**

直接相加各任务的平方误差容易让高激活尺度的任务主导拟合。FeatCal 先按模块计算输入二阶矩 $G_i=X_i^{\mathrm{cal}}(X_i^{\mathrm{cal}})^\top/n$ 和目标输入与当前输入的交叉矩 $C_i=X_i^{\mathrm{tgt}}(X_i^{\mathrm{cal}})^\top/n$，其中 $n$ 是该模块每个任务的校准样本数。再以 $\omega_i=1/\max\{\|G_i\|_F,\epsilon\}$ 对各任务的平均平方误差加权。由这些固定统计量构成的矩阵岭回归，拟合的是 $WX_i^{\mathrm{cal}}$ 与 $W_i X_i^{\mathrm{tgt}}$ 的差，并惩罚权重偏离锚点；它不是对端到端任务损失的直接优化。令该局部目标的导数为零，得到：

$$
W^\star=\left(\sum_{i=1}^N\omega_i W_i C_i+\lambda W^{\mathrm{anc}}\right)\left(\sum_{i=1}^N\omega_i G_i+\lambda I_d\right)^{-1}.
$$

$G_i$ 半正定，正的 $\lambda$ 使 $d\times d$ 系数矩阵正定；实现中还会加 $\epsilon I_d$ 作数值稳定项。求解不需要反向传播或梯度迭代，整层写回后也不会给推理增加模块。默认每任务用 256 个校准样本；主 CLIP 实验还更新偏置和 LayerNorm 仿射参数，FLAN-T5 则额外更新线性模块偏置、不更新 LayerNorm 仿射参数。论文指出，CLIP 上这类额外更新带来的平均准确率增益不足 0.5 个百分点，主要收益来自线性权重（§4.1、§4.4、§5.1）。

## 实验关键数据

### 主实验
论文在视觉多任务识别（FusionBench CLIP-ViT-B/32，8个任务）、文本生成（FusionBench FLAN-T5-base GLUE，8个任务）以及大语言模型专家合并（MergeBench Llama-3.2-3B-Instruct，6个任务）上与前沿后校准方法 Surgery 和 ProbSurgery 进行了严格对比。

| 模型与基线合并方法 | 评测基准 | 指标 | 未校准合并 | w/ Surgery | w/ ProbSurgery | w/ FeatCal (本文) |
|---|---|---|---|---|---|---|
| CLIP-ViT-B/32 (Simple Averaging) | 8-Task Vision | Top-1 Avg (%) | 66.3 | 77.3 | 79.7 | **83.2** (+16.9) |
| CLIP-ViT-B/32 (Task Arithmetic) | 8-Task Vision | Top-1 Avg (%) | 67.5 | 77.0 | 78.8 | **85.5** (+18.0) |
| CLIP-ViT-B/32 (AdaMerging) | 8-Task Vision | Top-1 Avg (%) | 82.7 | 85.5 | 85.9 | **88.1** (+5.4) |
| CLIP-ViT-B/32 (WUDI-Merging) | 8-Task Vision | Top-1 Avg (%) | 84.5 | 86.4 | 86.9 | **88.8** (+4.3) |
| FLAN-T5-base (Task Arithmetic) | 8-Task GLUE | Avg Score (%) | 78.9 | 83.7 | 82.2 | **85.2** (+6.3) |
| FLAN-T5-large (Task Arithmetic) | 8-Task GLUE | Avg Score (%) | 87.3 | 88.0 | 87.6 | **88.9** (+1.6) |
| Llama-3.2-3B (Task Arithmetic) | MergeBench 6-Task | Avg Score (%) | 60.1 | 60.8 | 61.1 | **62.1** (+2.0) |
| Llama-3.1-8B (Task Arithmetic) | MergeBench 6-Task | Avg Score (%) | 63.5 | 64.0 | 64.4 | **65.8** (+2.3) |

在 CLIP-ViT-B/32 的 8 任务评测中，WUDI-Merging 配合 FeatCal 达到 88.8% 的平均准确率，略高于多任务联合训练参考值（88.6%），但仍低于单任务专家平均值（90.3%）。

### 消融实验与稳健性分析
下表给出了在 CLIP-ViT-B/32 Task Arithmetic 设置下，不同校准数据损坏条件（高斯噪声、运动模糊、雾化）下的测试集准确率，以及与基线方法的校准运行效率对比（每任务校准样本量 $n=256$）：

| 实验项 / 配置 | 评估场景或指标 | Surgery | ProbSurgery | FeatCal (本文) | 说明 |
|---|---|---|---|---|---|
| 校准数据鲁棒性 | 纯净样本 (Clean) | 76.8% | 79.1% | **85.5%** | 原始基准表现 |
| 校准数据鲁棒性 | 高斯噪声 (Gaussian) | 72.4% | 73.2% | **76.6%** | 输入图像加噪 |
| 校准数据鲁棒性 | 运动模糊 (Motion Blur) | 67.5% | 65.8% | **74.2%** | 特征高频失真 |
| 校准数据鲁棒性 | 雾化模拟 (Fog) | 69.4% | 68.2% | **75.6%** | 特征低对比度失真 |
| 校准数据鲁棒性 | 四种条件平均 (Avg.) | 71.5% | 71.6% | **78.0%** | 含干净校准；测试集始终干净 |
| 计算开销对比 | 耗时 (Time) | 217s (1.0×) | 224s (1.0×) | **53s (4.1× 加速)** | 相对 Surgery；不含最终评估 |
| 计算开销对比 | GPU 能耗 (GPU Energy) | 18.1 Wh | 18.3 Wh | **1.9 Wh (约为基线的十分之一)** | 校准阶段 |
| 计算开销对比 | 内存峰值 (CPU RSS) | 69.3 GiB | 87.0 GiB | **22.8 GiB** | 主机内存，不是显存 |

### 关键发现
- **样本效率极高**：在 CLIP-ViT-B/32 任务中，每个任务仅使用 8 个无标注或少样本图像，FeatCal 即可使平均准确率飙升至 82.9%，大幅领先于同样本量下缓慢爬升的梯度型微调与外挂适配器基线。
- **特征余弦相似度是诊断指标，不是因果证据**：在 CLIP Task Arithmetic 设置下，最终特征与专家的宏平均余弦相似度从 Surgery 校准后的 0.785 提高到 FeatCal 校准后的 0.850（图 2）。相对未校准 Task Arithmetic，Stanford Cars 从 0.60 升至 0.84（图 1）；但在图 2 与 Surgery 的对比中，GTSRB 的余弦相似度略降，准确率仍上升。
- **特征更接近专家，不代表任务向量也更接近**：在图 2 的 Task Arithmetic 对照中，校准后主干的同任务专家向量余弦相似度低于未校准版本，而末层特征与专家的平均余弦相似度更高。两项诊断都不能单独解释任务准确率。

## 亮点与洞察
- **闭式解替代迭代梯度**：将复杂的网络特征匹配问题在固定前向层输入的前提下转化为局部岭回归，利用正定矩阵逆求得全局解析解，彻底免除了繁杂超参调优（如学习率、动量、warmup）和反向传播的算力开销。
- **目标插值破解误差累积悖论**：敏锐地指出了前向逐层更新中“历史遗留漂移会导致当前层过度纠偏”的内在矛盾，通过 $\alpha$-插值将专家特异性与前序模型输入平滑结合，体现了极高的方法论精巧度。
- **保持推理零开销的纯净融合**：与以往工作堆叠辅助网络、分类头或适配层不同，FeatCal 最终直接就地更新原生权重张量，部署时保持原本的延迟、内存占用与网络拓扑。

## 局限与展望
- **依赖少部分任务校准数据**：尽管所需样本极少（如单任务 8~256 条），但在高度保密或流式不可存储的数据场景下，获取各任务的输入缓存仍具有一定的落地阻碍。
- **超参数目前依赖经验或验证集选取**：正则化系数 $\lambda$、锚点权重 $\rho$ 和插值比例 $\alpha$ 目前仍需通过验证集进行轻量网格搜索，缺乏数据驱动的自适应解析确定规则。
- **模型规模与多模态模态边界**：实验主要覆盖了 CLIP、FLAN-T5 与 8B 级大语言模型，对于万亿参数混合专家（MoE）架构或视频、具身控制等多模态大系统的扩展性有待进一步验证。

## 相关工作与启发
- **vs Representation Surgery / ProbSurgery**: 二者均尝试缓解合并后的表示偏移，但依赖于在网络末层或关键分支训练外挂适配模块，带来了推理延迟与复杂的端到端优化流程；FeatCal 通过前向逐层闭式更新原生线性权重，推理零代价且耗时仅为其 $1/4$。
- **vs RegMean / RegMean++ / LOT Merging**: 此类方法聚焦于“如何制定合并规则”本身（融合阶段），需要从零重定义合并公式；FeatCal 定位于“合并后（Post-Merging）的通用校准增强”，可即插即用地叠加在任何前沿权重合并方案之上，形成两阶段性能跃升。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 建立了严密的逐层特征漂移分解数学理论，并精巧推导出无梯度闭式校准方程。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖视觉、自然语言处理和 LLM 等 20 余个子任务，包含详尽的鲁棒性、能耗和隐层流形分析。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导清晰完备，实验图表信息量极其丰富，逻辑脉络流畅自洽。
- 价值: ⭐⭐⭐⭐⭐ 为轻量化、免微调的多专家模型合并落地提供了兼具坚实理论支撑与极致计算效率的实用工具。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Gradient-Aligned Calibration for Post-Training Quantization of Diffusion Models](../../ICLR2026/model_compression/gradient-aligned_calibration_for_post-training_quantization_of_diffusion_models.md)
- [\[NeurIPS 2026\] Mixture-Trained Merging for Unified Multi-Objective Models](https://papernotes.org/NeurIPS2026/model_compression/mixture_trained_merging_for_unified_multi_objective_models/)
- [\[NeurIPS 2026\] Differentially Private Model Merging](https://papernotes.org/NeurIPS2026/model_compression/differentially_private_model_merging/)
- [\[ICML 2026\] Post-Hoc Merging is Not Enough: Many-Shot Model Merging with Loss-Gap Balancing](../../ICML2026/model_compression/post-hoc_merging_is_not_enough_many-shot_model_merging_with_loss-gap_balancing.md)
- [\[NeurIPS 2026\] UtoMe: Observation-Uncertainty-Guided Token Merging for Weather Foundation Models](https://papernotes.org/NeurIPS2026/model_compression/utome_observation-uncertainty-guided_token_merging_for_vision-language_models/)

</div>

<!-- RELATED:END -->
