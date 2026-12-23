---
title: >-
  [论文解读] A Scalable Measure of Loss Landscape Curvature for Analyzing the Training Dynamics of LLMs
description: >-
  [NeurIPS 2026][预训练][损失曲面曲率] 本文提出仅需数次前向传播的临界锐度与相对临界锐度指标，首次在 7B 参数规模下实证大语言模型的渐进锐化与稳定性边缘现象，并为退火与微调中的数据混合比提供免网格搜索的曲率判定依据。 理解神经网络损失曲面曲率的动态演化是剖析深度学习优化机制的核心途径。经典优化理论通常以 H…
tags:
  - "NeurIPS 2026"
  - "预训练"
  - "损失曲面曲率"
  - "临界锐度"
  - "训练动力学"
  - "稳定性边缘"
  - "灾难性遗忘"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_pretraining/a_scalable_measure_of_loss_landscape_curvature_for_analyzing_the_training_dynami/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_pretraining/a_scalable_measure_of_loss_landscape_curvature_for_analyzing_the_training_dynami/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Scalable Measure of Loss Landscape Curvature for Analyzing the Training Dynamics of LLMs

**会议**: NeurIPS 2026  
**arXiv**: [2601.16979](https://arxiv.org/abs/2601.16979)  
**OpenReview**: [https://openreview.net/forum?id=5l3JqAoTnr](https://openreview.net/forum?id=5l3JqAoTnr)  
**代码**: [https://github.com/facebookresearch/scalable-curvature](https://github.com/facebookresearch/scalable-curvature)  
**领域**: 预训练  
**关键词**: 损失曲面曲率, 临界锐度, 训练动力学, 稳定性边缘, 灾难性遗忘  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_pretraining/a_scalable_measure_of_loss_landscape_curvature_for_analyzing_the_training_dynami/](https://papernotes.org/NeurIPS2026/llm_pretraining/a_scalable_measure_of_loss_landscape_curvature_for_analyzing_the_training_dynami/)  

## 一句话总结
本文提出仅需数次前向传播的临界锐度与相对临界锐度指标，首次在 7B 参数规模下实证大语言模型的渐进锐化与稳定性边缘现象，并为退火与微调中的数据混合比提供免网格搜索的曲率判定依据。

## 研究背景与动机
理解神经网络损失曲面曲率的动态演化是剖析深度学习优化机制的核心途径。经典优化理论通常以 Hessian 矩阵的最大特征值（即 Hessian 锐度 $\lambda_{\max}^H$）作为刻画损失曲面最陡峭方向的核心物理量。在学习率固定的前提下，模型训练往往会经历早期曲率下降，随后持续上升的“渐进锐化”（Progressive Sharpening），直至达到稳定性阈值（Edge of Stability, EoS）并开始围绕其振荡；在引入学习率升温和衰减退火的实际调度策略中，曲率则与学习率紧密耦合并直接决定局部优化稳定性。

然而，将 Hessian 锐度分析推广至现代大语言模型（LLM）面临严峻的算力与工程壁垒。传统的迭代特征值求解器（如 Power 迭代法或 Lanczos 算法）依赖于频繁的高阶 Hessian-向量积（HVP）。在工业级分布式预训练框架中，以 FlashAttention 为代表的高性能融合算子普遍缺乏双重反向传播所需的二阶导数实现，且迭代收敛需要上百次额外反向传播，极易出现数值不稳定或发散。受限于此，学术界以往对曲率动力学的定量测量几乎全部停留在 10M 参数量级的小模型或简化 toy 任务上，无法解答大模型全生命周期中真实曲率究竟如何演化，更无法指导实际的大规模训练工程。

针对二阶求导与大规模分布式系统不兼容的核心症结，本文转换了度量视角的切入点：与其执着于求解与更新方向无关的最差方向二次导数，不如直接测量沿实际优化器更新方向所能承受的最大步长边界。**核心 idea：基于当前优化器更新方向构造仅需 5-6 次前向评估的双阶段线搜索，以临界锐度作为免反向传播的高效曲率代理，并进一步提出相对临界锐度量化跨任务曲率迁移，指导大模型数据混合配比。**

## 方法详解

### 整体框架
本文构建了一套面向现代分布式大模型的高效曲率测量框架。该框架以当前优化步骤给出的实际参数更新方向 $\Delta\bm{\theta}$ 为基准探针，通过纯前向评估探测损失曲面在该方向上的非单调拐点，从而推导临界学习率 $\eta_c$ 与临界锐度 $\lambda_c$。在跨任务适配与退火微调阶段，该框架进一步将探针推广为跨任务相对曲率测量，通过测量优化微调目标损失时预训练目标损失的恶化阈值，量化不同数据分布的曲面几何重叠程度。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["训练当前步参数与更新方向<br/>θ 与 Δθ（SGD/AdamW 优化器输出）"] --> B["指数搜索粗定位区间<br/>沿更新方向倍增/倍减步长确定上升边界"]
    B --> C["二分搜索精确精炼<br/>收敛至指定相对容差 ϵ=1/2^k 获得 η_c"]
    C --> D["单任务临界锐度估计<br/>λ_c = 2/η_c，对齐预条件 Hessian 稳定性边缘"]
    D --> E["跨任务相对临界锐度测量<br/>以混合损失方向探测预训练损失上升边界 λ_c^{1→2}"]
    E --> F["数据混合配比判定<br/>寻找各任务相对曲率交叉平衡点指导微调配比"]
```

### 关键设计

**1. 临界锐度与纯前向线搜索：以训练更新方向为探针的轻量级曲率估计**
计算 Hessian 锐度通常需要消耗庞大算力进行多次二阶导数反向传播，而工程实践中最关心的实际问题是：沿当前选定的参数更新方向 $\Delta\bm{\theta}$，学习率最大能取多大而不导致损失单调恶化。本文将临界学习率（Critical Learning Rate）定义为导致下一步训练损失开始上升的最小正步长：
$$
\eta_{c} = \inf\{\eta > 0 \mid L(\bm{\theta} - \eta\Delta\bm{\theta}) > L(\bm{\theta})\}
$$
对应的临界锐度（Critical Sharpness）则自然定义为倒数的缩放：$\lambda_c = 2/\eta_c$。在具体计算中，算法采用双阶段线搜索方案：首先以上一步的估计值作为初始猜测 $\eta_0$，通过倍增或倍减步长执行指数搜索（Exponential Search），仅需 1-2 次前向传播即可锁定包含 $\eta_c$ 的区间 $[\eta_{\text{lower}}, \eta_{\text{upper}}]$；随后在区间内执行二分搜索（Binary Search），取相对误差判据 $|1 - \eta_{\text{lower}}/\eta_{\text{upper}}| < \epsilon$。当设置 $\epsilon = 1/16$（即 $k=4$）时，全流程仅需 5-6 次纯前向评估（Forward Passes）即可获得高精度曲率估计，彻底摆脱了自动微分二阶反向传播以及对 FlashAttention 等高效底座算子的侵入。

**2. 临界锐度与预条件 Hessian 动力学映射：局部二次逼近下的理论收敛**
为了确立该实用经验测度的数理基础，本文在局部二次逼近下严格推导了临界锐度、方向锐度（Directional Sharpness）与全曲面 Hessian 之间的数学关联。定义沿更新方向 $\Delta\bm{\theta}$ 的方向锐度为：
$$
\lambda_{\text{dir}} = \frac{\Delta\bm{\theta}^T H(\bm{\theta}) \Delta\bm{\theta}}{\Delta\bm{\theta}^T \bm{g}(\bm{\theta})}
$$
对于带预条件矩阵 $P(\bm{\theta})$ 的自适应优化器（如 AdamW/RMSProp），更新方向为 $P^{-1}\bm{g}$。将预条件梯度投影至预条件 Hessian $P^{-1/2} H P^{-1/2}$ 的特征基底 $\{v_i\}$ 上，令投影系数为 $c_i = P^{-1/2}\bm{g}^T v_i$，可以严格证明方向锐度是所有预条件特征值 $\lambda_i^{PH}$ 的加权平均：
$$
\lambda_{\text{dir}} = \frac{\sum_{i=1}^n c_i^2 \lambda_i^{PH}}{\sum_{i=1}^n c_i^2} \le \lambda_{\max}^{PH}
$$
当梯度方向与最大特征向量对齐时，方向锐度与预条件 Hessian 锐度精确相等。进一步地，本文通过差分方程稳定性分析证明了在存在权重衰减（Weight Decay, $\gamma$）时，AdamW 优化器的渐进稳定性边界为：
$$
\lambda_{\max}^{PH} = \left(\frac{2}{\eta} - \gamma\right) \left(\frac{1 + \beta_1}{1 - \beta_1}\right)
$$
由于临界锐度综合反映了梯度在各特征子空间上的投影分量，它在定性上与理论预条件 Hessian 具有一致的演化轨迹，但在数值上自然平滑了局部最差极端特征值带来的极端尖峰，为实际追踪提供了更稳健的物理量。

**3. 相对临界锐度与跨任务盆地保持：量化灾难性遗忘的几何准则**
在模型从通用预训练过渡到下游退火（Mid-training）或微调（Fine-tuning）时，核心矛盾在于如何强化专业领域能力的同时抑制灾难性遗忘。本文引入相对临界锐度（Relative Critical Sharpness）指标 $\lambda_c^{1\to 2} = 2/\eta_c^{1\to 2}$，其相对临界学习率定义为沿微调损失 $L_2$ 的更新方向进行参数位移时，导致预训练基底损失 $L_1$ 开始恶化的最小步长：
$$
\eta_{c}^{1\to 2} = \inf\{\eta > 0 \mid L_1(\bm{\theta} - \eta\Delta\bm{\theta}_2) > L_1(\bm{\theta})\}
$$
该指标在几何上精确测度了模型沿特定任务优化方向逃逸出预训练低损失“盆地”（Pre-trained Basin）的敏感程度。若实际微调学习率 $\eta > 2/\lambda_c^{1\to 2}$，单步更新即会破坏预训练表征盆地；通过系统调节微调混合数据中预训练回放数据的占比，可以精准观察各下游任务相对曲率的交叉演化，进而定位能够兼顾专门化能力与通用保留的最佳配比甜点（Sweet Spot）。

### 损失函数 / 训练策略
论文采用自回归语言模型标准的交叉熵损失（Next-token Prediction Loss）。在大规模评测中，针对预训练与中间退火阶段，基准模型采用标准的 AdamW 优化器（$\beta_1=0.9, \beta_2=0.95$ 或 $\beta_2=0.99$），结合包含 Warmup、Stable 与 Decay 三阶段的 WSD 调度或 Cosine 衰减调度。在进行临界锐度与相对临界锐度的线搜索评估时，模型实际权重参数保持冻结，仅基于缓存的历史动量计算虚拟试探更新并评估前向损失。

## 实验关键数据

### 主实验
论文首先基于 FineWebEdu 数据集训练约 100M 参数的 GPT 架构验证临界锐度与理论预条件 Hessian 锐度的对齐度，随后基于 OLMo-2 7B 架构的官方检查点跨越 4T Token 预训练和 50B Token 退火阶段进行全周期曲率测量，并在 1B Token 微调实验中对比不同预训练回放比例下的性能表现。

| 实验场景 / 阶段 | 评估尺度与架构 | 核心评估指标 | 关键动力学现象 / 实测数值表现 | 理论对齐验证 |
|---|---|---|---|---|
| CIFAR-10 / SGD | 4层 MLP (W=512) | $\lambda_{\max}^H, \lambda_{\text{dir}}, \lambda_c$ | 全 Batch 下 $\lambda_c$ 在初期稳定，随后陡升并在 EoS 阈值 $2/\eta$ 附近振荡；小 Batch 下平稳爬升 | 证实 $\lambda_c$ 严格逼近方向锐度并遵循 EoS 阈值 |
| FineWebEdu / AdamW | GPT-100M (WSD调度) | 预条件曲率 $\lambda_{\max}^{PH}$ 与 $\lambda_c$ | Warmup 阶段曲率被快速压低，Stable 阶段恒定追踪稳定阈值，Decay 阶段曲率再度大幅提升 | 严格贴合带动量与权重衰减的理论边界式 (5) |
| OLMo-2 全量阶段 | OLMo-2 7B (Pre/Mid-train) | 临界锐度 $\lambda_c$ 演化趋势 | 预训练（4T tokens）前期骤降后全程渐进锐化；Mid-training 线性衰减期锐度由 $\sim 10^3$ 持续飙升至 $>10^5$ | 首次在 7B 规模实证在线预训练中 EoS 与渐进锐化的存在 |
| 跨任务微调权衡 | OLMo-2 7B + DCLM/Math (1B) | GSM8K 与 MMLU 准确率 | 纯数学微调时 GSM8K 达峰值但 MMLU 严重崩溃；DCLM 占比 0.6 时实现双任务兼顾 | 相对临界锐度曲面相交预测的甜点（0.7）与实测极值（0.6）吻合 |

### 消融实验与分析
在 OLMo-2 7B 模型的下游微调阶段，作者系统消融了预训练数据（DCLM）在混合训练集中的比例（从 0.0 到 1.0）以及学习率大小对不同任务下游准确率的影响：

| 训练混合配置 (DCLM 占比) | 学习率 ($\eta$) | GSM8K 相对基线增益 | MMLU 相对基线保留 | 相对临界学习率 $\eta_c^{1\to 2}$ 状态与几何解释 |
|---|---|---|---|---|
| 0.0 (纯 Dolmino Math) | $1.0\times 10^{-4}$ (高) | 大幅提升（蓝色峰值） | 严重负迁移 / 崩溃（深红色） | $\eta > \eta_c^{\text{DCLM}}$，更新方向剧烈破坏通用预训练盆地 |
| 0.2 (少量预训练回放) | $3.0\times 10^{-5}$ (中) | 显著提升 | 依然存在可观掉点 | 预训练曲率依然偏高，处于盆地边界外部不稳定区 |
| **0.6 (推荐平衡配置)** | $3.0\times 10^{-5}$ (中) | **显著提升** | **无损保留 / 略有改善 (White/Blue)** | **处于跨任务相对曲率相交区，兼顾数学优化与基底保留** |
| 0.7 (理论曲率预测交叉点) | $3.0\times 10^{-5}$ (中) | 保持中等提升 | 完全保持基线性能 | 各评估任务的相对临界锐度处于相交最平衡区间 |
| 1.0 (纯 DCLM 无数学特化) | $1.0\times 10^{-5}$ (低) | 无提升（白色） | 完美保持基线 | 缺乏特定任务梯度引导，完全停留在原预训练盆地 |

### 关键发现
- **大模型渐进锐化的真实存在**：过去关于渐进锐化和稳定性边缘的争议主要在于是否是大批量全量小模型的特有产物。本研究通过 7B 模型的实测证实，在经历 Warmup 之后，自回归 LLM 在余弦或线性衰减学习率调度下始终处于渐进锐化状态，曲率与学习率反比例缩放严格对应。
- **灾难性遗忘的几何临界点**：微调中任务提升与基底遗忘的对抗实质上是“逃离原盆地”与“留在原盆地”的权衡。对于需要大幅改变思维逻辑的推理任务（如 GSM8K），跳出原预训练盆地是取得极致分数的必要条件；但如果要保住通用语义能力（MMLU），学习率必须被约束在 $\eta < 2/\lambda_c^{1\to 2}$ 之内。
- **免搜索指导配比**：在 Dolmino 全量退火混合（包含 FLAN, StackExchange, peS2o, Wikipedia, Math）中，相对临界锐度预测的 DCLM 最佳平衡占比约为 0.6，与 OLMo-2 官方凭经验经验网格搜索确定的 0.47（47.2%）高度贴近，证明该指标可大幅压缩大模型退火阶段超参试错成本。

## 亮点与洞察
- 巧妙避开二阶导数反向传播计算，将曲率度量降维为沿优化器实际更新方向的一维线搜索问题，仅需 5-6 次纯前向传播即可精准评估，与分布式基础设施和 FlashAttention 算子天然兼容。
- 提出了“相对临界锐度”这一极具实用价值的跨任务几何工具，将抽象的“灾难性遗忘”具象化为多任务损失曲面之间的曲率冲突与盆地逃逸问题，为微调阶段的数据混合比设定提供了扎实的理论物理量支撑。
- 打破了“稳定性边缘理论仅适用于小模型/toy任务”的固有认知，首次给出 7B 级别完整预训练周期的实测曲率动力学图谱。

## 局限与展望
- **计算梯度的批大小与原训练存在差异**：由于缺乏 OLMo 原始 4M token 全局超大 Batch 的实时优化器状态，作者在离线探测时采用了 65k token 的微批次结合 100 步动量预热进行逼近，虽然保留了曲率演化的定性趋势，但绝对曲率阈值与原训练状态存在一定偏移。
- **依赖优化器历史动量累积**：在纯静态检查点上评估临界锐度时，若没有保存第一和第二动量缓存，需要先通过数十至上百步预热迭代让 Adam 状态趋于稳态，增加了即时检测的准备开销。
- **未来方向**：可进一步将相对临界锐度拓展至多模态混合配比、长短上下文渐进训练阶段以及强化学习（RLHF/PPO）策略与基底模型的曲率冲突监控中。

## 相关工作与启发
- **vs Hessian 锐度方法 (Cohen et al., 2021; Gilmer et al., 2022)**：传统方法依赖 Lanczos/Power Iteration 计算 $\lambda_{\max}^H$，依赖高阶 HVP 且计算成本高昂，在现代 FlashAttention 算子下无法执行；本文提出的临界锐度完全基于纯前向计算，且计算复杂度与参数量完全解耦，可直接扩展至百亿参数规模。
- **vs 方向锐度调优 (Roulet et al., 2024; Bu & Xu, 2025)**：以往方向锐度研究主要聚焦于将其作为自适应学习率调节器（如让 $\eta_t = 2/\lambda_{\text{dir}}$），在包含 Warmup-Decay 的成熟复杂调度中难以全面胜出；本文则退一步将其作为诊断与分析工具，不仅成功解析了 7B 模型的全生命周期曲率，还独创性地提出了相对临界锐度用于指导数据混合工程。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 独创性地提出纯前向评估的临界锐度与相对临界锐度，架起了优化几何理论与百亿大模型训练实践的桥梁。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 100M Toy 验证、7B OLMo-2 全量预训练与退火检查点分析，并包含多组下游微调与消融实验。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导扎实严密，从局部二次逼近到自适应优化器稳定性证明层层递进，实验图表洞见极深。
- 价值: ⭐⭐⭐⭐⭐ 为 LLM 预训练稳定性监控、退火策略制定与数据混合比优化提供了高度实用且低成本的工具。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] A Theory of Training Profit-Optimal LLMs](https://papernotes.org/NeurIPS2026/llm_pretraining/a_theory_of_training_profit-optimal_llms/)
- [\[ACL 2025\] Training Dynamics Underlying Language Model Scaling Laws: Loss Deceleration and Zero-Sum Learning](../../ACL2025/llm_pretraining/training_dynamics_underlying_language_model_scaling_laws_loss_deceleration_and_z.md)
- [\[NeurIPS 2026\] Accelerating LLM Pre-Training through Flat-Direction Dynamics Enhancement](accelerating_llm_pre-training_through_flat-direction_dynamics_enhancement.md)
- [\[NeurIPS 2026\] Towards Scalable Data Diversification for Language Model Pretraining via Leverage Score Sampling](https://papernotes.org/NeurIPS2026/llm_pretraining/towards_scalable_data_diversification_for_language_model_pretraining_via_leverag/)
- [\[NeurIPS 2026\] Lumos: Tracing Parametric Knowledge from Training Data to Behavioral Outputs in LLMs](https://papernotes.org/NeurIPS2026/llm_pretraining/lumos_tracing_parametric_knowledge_from_training_data_to_behavioral_outputs/)

</div>

<!-- RELATED:END -->
