---
title: >-
  [论文解读] FAST: Foreground-aware Diffusion with Accelerated Sampling Trajectory for Segmentation-oriented Anomaly Synthesis
description: >-
  [NeurIPS 2025][语义分割][工业异常合成] FAST 把“异常区域要被持续保留下来”这件事做成了显式机制，一边用 AIAS 把离散扩散的多步反演压缩成少量粗到细更新，一边用 FARM 在每一步都重建并回灌异常前景，因此既快又更适合给下游异常分割模型喂训练数据。 工业异常分割和普通异常检测不一样…
tags:
  - "NeurIPS 2025"
  - "语义分割"
  - "工业异常合成"
  - "前景感知扩散"
  - "加速采样"
  - "异常分割"
  - "掩码引导"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/segmentation/fast_foreground-aware_diffusion_with_accelerated_sampling_trajectory_for_segment/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/segmentation/fast_foreground-aware_diffusion_with_accelerated_sampling_trajectory_for_segment/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# FAST: Foreground-aware Diffusion with Accelerated Sampling Trajectory for Segmentation-oriented Anomaly Synthesis

**会议**: NeurIPS 2025  
**arXiv**: [2509.20295](https://arxiv.org/abs/2509.20295)  
**代码**: [https://github.com/Chhro123/fast-foreground-aware-anomaly-synthesis](https://github.com/Chhro123/fast-foreground-aware-anomaly-synthesis)  
**领域**: 图像分割 / 工业异常检测  
**关键词**: 工业异常合成, 前景感知扩散, 加速采样, 异常分割, 掩码引导  
**网页版**: [https://papernotes.org/NeurIPS2025/segmentation/fast_foreground-aware_diffusion_with_accelerated_sampling_trajectory_for_segment/](https://papernotes.org/NeurIPS2025/segmentation/fast_foreground-aware_diffusion_with_accelerated_sampling_trajectory_for_segment/)  

## 一句话总结

FAST 把“异常区域要被持续保留下来”这件事做成了显式机制，一边用 AIAS 把离散扩散的多步反演压缩成少量粗到细更新，一边用 FARM 在每一步都重建并回灌异常前景，因此既快又更适合给下游异常分割模型喂训练数据。

## 研究背景与动机

工业异常分割和普通异常检测不一样，它不是只判断一张图有没有缺陷，而是要把缺陷的像素边界精确找出来。

这类任务最贵的部分不是分类器，而是像素级标注。

真实产线上异常很稀有、形态又多，很多异常甚至不可重复，因此光靠人工采集和标注，很难覆盖足够丰富的异常空间。

因此，近几年工业视觉社区普遍转向“先合成异常，再训练分割器”的路线。

但已有方法存在三个核心短板。

第一类是手工或弱学习式方法，例如 patch 替换、纹理腐蚀、外部纹理融合。

它们能快速造出“看起来有脏东西”的图，但异常通常缺乏真实工业缺陷的结构一致性，特别不利于分割模型学习边界。

第二类是 GAN 式方法。

它们的视觉真实性通常比手工方法更好，但对异常出现的位置、形状和范围控制有限，往往是一次性生成，缺少分割任务真正需要的局部可控性。

第三类是扩散式异常合成。

扩散模型在图像真实性和语义一致性上更强，也更容易配合文本提示，但大多数方法把前景异常区和背景正常区一视同仁。

这种“统一加噪、统一去噪”的做法，对通用图像生成问题也许足够，对分割导向的异常合成却不够。

因为异常区域恰恰是最需要被保护的局部结构，如果在长去噪轨迹里不断被背景统计特性稀释，最后生成的异常会变得边界糊、定位弱、结构不稳定。

另一个现实问题是效率。

标准 DDPM 常常需要数百到上千步反向采样，这在工业换型、快速合成数据增强、在线迭代试错中都太慢。

已有训练后加速或训练外加速方法虽然能缩短采样，但大多没有把“异常区域的重要性”融进采样轨迹本身。

所以本文的切入点很明确。

不是简单追求视觉上更真，也不是只追求更快，而是要让合成结果更贴近“能提升下游分割”的目标函数。

作者据此提出两个判断。

一个判断是，异常区域必须在整个扩散轨迹中被显式维护，而不是交给隐式噪声建模“顺便学到”。

另一个判断是，离散扩散的多步更新可以在短时间窗里被解析地合并，只要这种合并仍然保留异常区域相关的信息。

FAST 就是在这两个判断上搭起来的系统。

## 方法详解

### 整体框架

FAST 建立在 latent diffusion model 之上。

输入端包含正常图像的潜变量、异常掩码以及文本提示。

训练时，模型先把潜变量扩散到某个时间步，再利用 FARM 从带噪潜变量中重建“只含异常区域”的伪干净表示，然后重新把噪声注回异常区域，形成异常感知潜变量。

这个异常感知潜变量再送入原始扩散去噪器做噪声预测。

推理时，完整的反向扩散不再按 1000 步逐格回退，而是被 AIAS 切成若干粗到细的区段。

在每个区段内，作者用闭式公式把多步 DDPM 反向转移直接合成为一次更新。

区段更新后，再由 FARM 对异常区域进行重建和增强，避免异常信息在加速采样里被冲淡。

最终输出的不是单纯好看的异常图，而是更适合作为分割训练样本的异常图和掩码对。

### 关键设计

1. **AIAS：Anomaly-Informed Accelerated Sampling**

    - 功能：把标准 DDPM 的长链式反向过程压缩成少量粗到细的解析更新。
    - 核心思路：作者从 DDPM 单步后验的线性高斯形式出发，证明当 $\hat{x}_0$ 在短时间窗内近似不变时，多步反向转移可以合成为一个仿射高斯核 $x_{t_e}=\Pi_{t_e}^{t_s}x_{t_s}+\Sigma_{t_e}^{t_s}\hat{x}_0+\varepsilon_{t_e}$。
    - 设计动机：如果每一步都重新迭代，时间全耗在重复的细粒度数值推进上；如果能把多个时间步合并，就能在不重训模型的前提下显著加速。
    - 和 DDIM 的区别：DDIM 依赖单步确定性更新，重点是快速采样；AIAS 强调在离散 DDPM 设定下做多步闭式合并，并把异常相关的掩码信息继续保留在后续重建里。
    - 和 PLMS 的区别：PLMS 用固定多步求解器逼近轨迹，而 AIAS 是基于原始方差调度的解析聚合，更贴近本文的离散时间建模假设。

2. **FARM：Foreground-Aware Reconstruction Module**

    - 功能：在每个时间步显式重建异常前景，再把异常感知噪声重新注入掩码区域。
    - 核心思路：FARM 是一个带时间嵌入的编码器-解码器。编码器从带噪潜变量提取特征，背景自适应软掩码抑制背景响应，解码器在多分辨率下融合二值掩码，重建异常专属的伪干净潜变量 $\hat{x}_0^{an}$。
    - 随后作者把这个重建结果重新前向加噪到当前时刻，得到异常感知噪声表示 $\hat{x}_{t_s}^{an}$，再用掩码把它写回原潜变量。
    - 设计动机：标准扩散会把异常和背景绑在同一个噪声空间里处理，异常容易被背景平均掉；FARM 相当于给异常区域额外开了一条“持续提醒模型这里很重要”的支路。

3. **前景背景显式解耦**

    - 功能：让背景保持全局一致，让异常保持局部显著。
    - 核心思路：作者把干净样本视作异常前景和正常背景的和。背景走独立前向扩散，异常前景由 FARM 重建，最后通过掩码融合。
    - 设计动机：分割任务最怕的不是异常不够华丽，而是异常边界和背景噪声级别不一致。显式解耦后，局部异常的噪声强度和全局背景能同步在同一时间步对齐。

4. **最后 1 到 2 步的细化策略**

    - 功能：补偿加速采样可能造成的高频细节损失。
    - 核心思路：作者在 very low noise 阶段回退到标准 DDPM 后验采样，恢复纹理保真度。
    - 设计动机：早期区段主要决定结构，末端少量步骤主要负责纹理，二者分工不同，因此没必要整条轨迹都用细步长。

### 损失函数 / 训练策略

FAST 的训练目标由两部分组成。

第一部分是标准扩散噪声预测损失，即让去噪器输出尽量逼近真实噪声。

第二部分是 FARM 的重建损失，即让 FARM 在掩码区域内尽量恢复出 anomaly-only 的伪干净内容。

这两项合起来的含义是：主扩散模型负责保持整体生成轨迹稳定，FARM 负责把分割真正关心的异常结构固定住。

实现上，作者在 MVTec-AD 和 BTAD 上使用正常图像、异常掩码和文本提示来合成训练对。

每种异常类型生成 500 个图像-掩码样本，其中大约三分之一用于训练，下游评估用剩余部分。

掩码来源包括真实异常掩码的几何增强，以及在真实异常掩码上训练的 LDM 合成新掩码，再经过人工筛选。

这说明 FAST 不是完全无人工先验，而是把人工成本集中在“掩码质量控制”这一件最值得投入的事情上。

## 实验关键数据

### 主实验

作者把不同异常合成方法生成的数据交给实时分割网络训练，并在 extended MVTec-AD 上比较像素级分割结果。

最核心的结论是，FAST 在平均 mIoU 和平均 Acc 上都明显领先。

| 方法 | 平均 mIoU ↑ | 平均 Acc ↑ | 说明 |
|------|------------|-----------|------|
| CutPaste | 55.87 | 63.81 | 手工式局部替换，边界真实性有限 |
| DRAEM | 66.86 | 74.75 | 强基线，但异常结构一致性仍不足 |
| GLASS | 56.23 | 61.44 | 原框架更偏检测，转分割后优势不明显 |
| DFMGAN | 67.71 | 74.07 | GAN 合成更真实，但控制性不足 |
| RealNet | 62.89 | 71.70 | 更关注真实异常建模 |
| AnomalyDiffusion | 62.88 | 72.06 | 文本驱动扩散，但区域统一处理 |
| **FAST** | **76.72** | **83.97** | 前景感知 + 加速采样，整体最佳 |

从类别细看，FAST 对难类提升尤其明显。

例如 capsule 的 mIoU 从 DRAEM 的 51.39 提升到 63.22。

grid 从 47.75 提升到 52.45。

transistor 从 84.22 提升到 91.80。

这类类别共同特点是结构复杂、边界细、异常形态不规则，恰好说明 FAST 的优势不只是在“生成得快”，而是在“异常局部保持得住”。

BTAD 上论文也报告了同样趋势，说明 FAST 对不同工业子域不是只靠单一数据集调出来的技巧。

### 消融实验

作者重点验证了两个点：FARM 是否必要，AIAS 的步数压缩是否真的划算。

| 配置 | 平均 mIoU ↑ | 平均 Acc ↑ | 结论 |
|------|------------|-----------|------|
| w/o FARM | 65.33 | 71.24 | 只有加速采样，没有显式前景重建 |
| w/ FARM | 76.42 | 83.97 | 异常显著性与边界定位显著增强 |
| 提升 | +11.09 | +12.73 | 说明 FARM 是决定性组件 |

论文还给出更细的类别级观察。

加入 FARM 后，capsule 的 mIoU 提升约 14.1。

grid 提升约 14.7。

transistor 提升约 29.5。

这些数字说明，FARM 的作用并不是对所有类平均加一点点，而是对最难的结构型异常帮助最大。

| 采样策略 / 步数 | 论文结论 | 对分割任务的意义 |
|----------------|---------|------------------|
| DDPM 1000 步 | 视觉保真度高，但代价大 | 适合追求纯图像质量，不适合大规模工业合成 |
| DDIM 50 步 | 更快，但在 capsule、grid、transistor 上不稳定 | 边界与背景更容易失配 |
| PLMS 50 步 | 多步求解器更强，但仍不够任务特化 | 对异常局部结构保留不足 |
| AIAS 10 步 | 已接近全步 DDPM | 证明粗到细聚合非常有效 |
| AIAS 50 步 | 接近最优性能 | 是速度与效果折中的最佳区间 |

### 关键发现

- 本文最重要的实验发现不是“更快采样也行”，而是“分割导向的异常合成和纯视觉保真度并不完全同目标”。
- 过多采样步数会继续修细节，但未必继续提高异常定位一致性，反而可能让异常区域在长轨迹中被平均化。
- FARM 让异常区域在每一步都被重复强调，因此对细粒度边界最敏感的分割模型收益最大。
- AIAS 的价值不是单独追求加速，而是为工业场景提供一种真正可用的 synthesis throughput。

## 亮点与洞察

- **把下游分割目标前置到生成设计里**。很多异常合成工作默认“图像更真就会更有用”，本文明确指出分割任务真正需要的是结构对齐、边界稳定和局部异常显著性。
- **AIAS 的解析聚合很干净**。它不是再训练一个快模型，而是在原离散扩散框架中推导出多步闭式更新，因此迁移成本低，工程上也更容易复用。
- **FARM 把掩码从静态条件变成动态记忆**。多数方法把掩码当输入提示，本文把掩码做成贯穿整条轨迹的前景维护机制，这个设计对任何局部编辑式扩散任务都值得借鉴。
- **“局部结构优先”比“全局视觉更真”更适合工业任务**。这个判断很有行业针对性，也解释了为什么 AIAS 在很少步数下仍然能提升分割表现。
- **前景背景解耦是一种普遍方法论**。不只是工业异常，医学病灶生成、缺陷修复、可控编辑都能从中受益。

## 局限与展望

作者虽然做了速度和分割效果的双优化，但仍有几个明显限制。

第一，掩码生成并非完全自动化。

无论是真实掩码增强还是用掩码生成模型再人工筛选，都说明体系仍然依赖外部先验。

第二，评测主要集中在 MVTec-AD 和 BTAD 这样的标准工业 benchmark。

真实生产线的材质、照明、采集噪声和缺陷定义可能复杂得多，跨域泛化还需要更多证据。

第三，AIAS 的闭式聚合依赖“短时间窗内 $\hat{x}_0$ 变化较慢”的近似。

当步数极低，例如 1 到 2 步时，论文也承认会出现残余伪影，这说明近似不是无限成立的。

第四，本文聚焦的是异常分割导向合成，不直接优化检测、定位之外的指标，例如 calibration、开放集识别或跨类别泛化。

往前看，有几个自然方向。

一个方向是让掩码生成与异常合成协同学习，而不是依赖外部分步准备。

一个方向是把 FARM 扩展成更一般的 region memory module，用在病灶合成、局部缺失修补、文本可控编辑等任务。

还有一个方向是把 AIAS 的解析聚合思路和更强的 consistency 或 rectified flow 框架结合，进一步压缩步数。

## 相关工作与启发

- **vs CutPaste / DRAEM**：这类方法更像是“异常外观扰动器”，能造缺陷，但未必能保住结构边界；FAST 则是“带轨迹记忆的局部结构生成器”。
- **vs AnomalyDiffusion**：两者都用文本驱动扩散，但 AnomalyDiffusion 更偏通用扩散生成，FAST 额外把前景感知和下游分割目标引进了采样过程。
- **vs BDG 一类前景背景解耦工作**：FAST 不是在去噪器内部做 attention gate，而是在去噪器外面加一个显式重建支路，这使它更像“外挂式结构增强器”。
- **对我自己的启发**：如果任务评估是像素级，生成模型不应只优化感知质量，而要让结构信息在整个推理链里持续显式存在。
- **可迁移思路**：在医学图像病灶合成里，也可以把病灶区域视为 anomaly-only foreground，用类似 FARM 的机制维护病灶边界与纹理一致性。

## 评分

- 新颖性: ⭐⭐⭐⭐☆ AIAS 的解析式加速与 FARM 的前景持续重建结合得很自然，既有理论推导也有任务针对性创新。
- 实验充分度: ⭐⭐⭐⭐☆ 主结果、类别细分、FARM 消融和采样步数分析都比较完整，但真实工业部署场景还可继续扩展。
- 写作质量: ⭐⭐⭐⭐☆ 方法逻辑清楚，尤其能解释“为什么更快反而更适合分割”，但部分公式段落阅读门槛较高。
- 价值: ⭐⭐⭐⭐⭐ 对工业异常分割非常实用，真正把“合成数据要服务下游任务”这件事落到方法设计上。
---
title: >-
  [论文解读] FAST: Foreground-aware Diffusion with Accelerated Sampling Trajectory for Segmentation-oriented Anomaly Synthesis
description: >-
  [NeurIPS 2025][图像分割][工业异常合成] 提出FAST前景感知扩散框架，包含无训练的异常信息加速采样（AIAS）和前景感知重建模块（FARM），将扩散步骤从1000减少到10步同时实现SOTA异常分割性能（MVTec-AD上mIoU 76.72%）。
tags:
  - NeurIPS 2025
  - 图像分割
  - 工业异常合成
  - 扩散模型
  - 前景感知
  - 加速采样
  - 异常分割
---

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Task-Oriented Data Synthesis and Control-Rectify Sampling for Remote Sensing Semantic Segmentation](../../CVPR2026/segmentation/task-oriented_data_synthesis_and_control-rectify_sampling_for_remote_sensing_sem.md)
- [\[NeurIPS 2025\] HAODiff: Human-Aware One-Step Diffusion via Dual-Prompt Guidance](haodiff_human-aware_one-step_diffusion_via_dual-prompt_guidance.md)
- [\[NeurIPS 2025\] Fast and Fluent Diffusion Language Models via Convolutional Decoding and Rejective Fine-tuning](fast_and_fluent_diffusion_language_models_via_convolutional_decoding_and_rejecti.md)
- [\[NeurIPS 2025\] HopaDIFF: Holistic-Partial Aware Fourier Conditioned Diffusion for Referring Human Action Segmentation in Multi-Person Scenarios](hopadiff_holistic-partial_aware_fourier_conditioned_diffusion_for_referring_huma.md)
- [\[ICCV 2025\] UniGlyph: Unified Segmentation-Conditioned Diffusion for Precise Visual Text Synthesis](../../ICCV2025/segmentation/uniglyph_unified_segmentation-conditioned_diffusion_for_precise_visual_text_synt.md)

</div>

<!-- RELATED:END -->
