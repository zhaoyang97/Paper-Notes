---
title: >-
  [论文解读] Retrieval Heads Meet Vision: Uncovering How VLMs Locate and Extract Visual Information
description: >-
  [NeurIPS 2026][可解释性][视觉检索头] 针对视觉语言模型内部如何定位并提取视觉证据的核心机制谜题，本文首次从机制可解释性视角发现并因果验证了视觉检索头（VRH），统一了注意力头评分设计空间，证明仅占1.7%~2.6%的注意力头承载了跨模型、跨任务的通用视觉指代解析能力。
tags:
  - "NeurIPS 2026"
  - "可解释性"
  - "视觉语言模型"
  - "视觉检索头"
  - "机制可解释性"
  - "视觉指代定位"
date: 2026-10-30
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/interpretability/retrieval_heads_meet_vision_uncovering_how_vlms_locate_and_extract_visual_inform/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/interpretability/retrieval_heads_meet_vision_uncovering_how_vlms_locate_and_extract_visual_inform/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Retrieval Heads Meet Vision: Uncovering How VLMs Locate and Extract Visual Information

**会议**: NeurIPS 2026  
**arXiv**: [2608.27417](https://arxiv.org/abs/2608.27417)  
**领域**: 可解释性  
**关键词**: 视觉语言模型, 视觉检索头, 机制可解释性, 视觉定位, 因果分析  
**网页版**: [https://papernotes.org/NeurIPS2026/interpretability/retrieval_heads_meet_vision_uncovering_how_vlms_locate_and_extract_visual_inform/](https://papernotes.org/NeurIPS2026/interpretability/retrieval_heads_meet_vision_uncovering_how_vlms_locate_and_extract_visual_inform/)  

## 一句话总结
本文系统揭示了视觉语言模型（VLM）中负责提取视觉信息的机制回路，证明仅占约 1.7%~2.6% 的“视觉检索头（VRH）”是模型将文本指代绑定到图像对应区域并路由至输出的因果核心，且该机制具有跨模型架构共享与跨视觉推理任务泛化的本质特性。

## 研究背景与动机
在大语言模型（LLM）的长上下文推理研究中，“大海捞针”问题得到了突破性的机制解释：模型内部存在极少数被称为“检索头（Retrieval Heads）”的注意力头，它们以高度稀疏（通常不足全部注意力的 5%）、因果必要且跨模型家族普遍存在的方式，专门负责将输入端的目标 token 检索并传递到输出预测中。与此相对，现代视觉语言模型（VLM）虽然展现出了令人惊叹的指代理解、细粒度视觉定位（Visual Grounding）和跨模态推理能力，但模型在庞大的图像 patch 序列中如何定位文本所指代的特定物体，并将视觉证据精准提取并传递给自回归语言解码器的内部神经机制，此前仍是一个完全未解的“黑盒”。

现有的探索尝试暴露出显著的技术局限与认知盲区。一方面，OCR Heads 与 VERA 等工作虽然将注意力头分析拓展到了视觉文档领域，但其处理的图像本质上仍是渲染后的文本字符，检索的目标在形式上依旧是离散的文本符号，未能触及真正连续、空间连续且非结构化的自然视觉概念；另一方面，近期出现的 Localization Heads 虽然开始探索自然图像中的注意力头分布，但其评价指标完全依赖注意力图的空间集中度（如空间熵），未对识别出的注意力头开展因果必要性验证，因而无法区分这些注意力模式究竟是真正驱动视觉定位的关键计算单元，还是仅仅与预测结果弱相关的注意力伪影。

针对“自然图像中是否存在因果、稀疏且通用的视觉检索头，以及该如何严密定位它们”这一核心问题，本文的切入角度是：借助视觉指代定位任务中真实边界框对视觉 token 证据区域的明确空间划分，构建统一的注意力头评分设计空间，并通过严格的推理期因果掩蔽（Causal Masking）进行闭环验证。**核心 idea：视觉语言模型内部存在极少数因果必需的“视觉检索头（VRHs）”，通过统一注意力查询-键值聚合框架在输出预测期精准定位它们，证明仅遮蔽约 2% 的 VRH 即可导致定位精度崩塌，且这一回路跨越共享语言底座的 VLM 架构与多种视觉推理任务。**

## 方法详解

### 整体框架
本文的方法流程旨在从海量注意力头中系统化发现、因果验证并深入剖析视觉检索头（VRH）。整个流水线首先以具备空间金标准标注的指代性表达视觉定位（Visual Grounding）为探测任务，将标注边界框内的视觉 token 显式定义为检索目标证据；接着，将已有注意力头评分方法抽象并重构为一个涵盖“查询 token 选取、键值空间聚合、跨样本统计汇聚”三维正交维度的统一数学设计空间；随后，通过在推理阶段实施定向注意力头因果掩蔽，排查并确立最佳检测范式；最后，进一步在属性、空间、计数和数学等多种 VQA 任务中评测其任务泛化性，并检验在共享 LLM 底座不同 VLM 之间的跨架构可迁移性。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多模态输入与指代探测任务<br/>图像 I_s + 指代文本 q_s + 真值框 B_s"] --> B["统一注意力头评分空间<br/>聚合输出预测Token到目标视觉Token注意力"]
    B --> C["因果掩蔽与稀疏性检验<br/>消融Top-k VRH验证定位断崖式下跌"]
    C --> D["跨任务视觉指代与特异性评估<br/>验证属性/空间/计数VQA泛化与格式保留"]
    D --> E["语言底座共享回路迁移<br/>相同LLM主干不同VLM间直接跨模态遮蔽"]
    E --> F["下游干预与优化<br/>DPO偏好对齐与机制可解释性指导"]
```

### 关键设计

**1. 统一注意力头评分设计空间：确立输出期区域求和的最佳检测范式**

为了系统探索识别专用检索头的数学机制，本文将现有 LLM 文本检索头、OCR 头及定位头等方法归纳为统一的形式化框架。设 $\mathcal{S}$ 为评分数据集，对于样本 $s = (I_s, q_s, B_s)$，真实目标框 $B_s$ 覆盖的视觉 patch 集合记为关键证据键集合 $\mathcal{K}_s$。第 $l$ 层第 $h$ 个注意力头的综合重要性得分 $\bar{\Theta}_{l,h}$ 由样本级得分 $\Theta_{l,h}(s)$ 聚合而成：

$$\bar{\Theta}_{l,h} = \Omega_{s\in\mathcal{S}} \left[\Theta_{l,h}(s)\right], \quad \Theta_{l,h}(s) = \frac{1}{|\mathcal{Q}_s|} \sum_{t\in\mathcal{Q}_s} \Phi_{j\in\mathcal{K}_s} \left[\alpha_{l,h}(t,j)\right]$$

该框架包含三个关键设计维度：(1) **查询 token 集合 $\mathcal{Q}_s$**：选择输入提示词 token 集合 $\mathcal{Q}_s^{\text{in}}$ 还是自回归输出预测 token 集合 $\mathcal{Q}_s^{\text{out}}$；(2) **键聚合函数 $\Phi$**：采用最大注意力是否落在目标区的二值指示函数 $\Phi^{\text{argmax}}$，还是目标区域注意力权重总和 $\Phi^{\text{sum}}$；(3) **跨样本聚合函数 $\Omega$**：采用跨样本均值 $\Omega^{\text{avg}}$ 还是高频入选投票率 $\Omega^{\text{freq}}$。通过网格搜索与因果验证，实验发现键聚合与样本聚合的影响极小，而查询 token 的选择起决定性作用：在输出预测阶段计算对目标区域注意力总和的配置 $(\mathcal{Q}_s^{\text{out}}, \Phi^{\text{sum}}, \Omega^{\text{avg}})$ 能够最稳定、最准确地检出具备强因果效应的头部。这表明只有当模型正在生成答案时，模型才真正调用底层机制从视觉特征区拉取证据。

**2. 推理期因果掩蔽协议：验证极度稀疏的定位崩溃效应**

仅凭借注意力权重的空间重合度无法判定该头是否真正参与了功能计算。为此，本文建立了严格的因果验证协议：依据得分 $\bar{\Theta}_{l,h}$ 降序排列所有注意力头，在推理前向传播中将排名前 $k$ 个候选头的注意力输出显式置零（Masking），并监测下游视觉定位准确率（以 $\text{IoU} \ge 0.5$ 为判定准则）的恶化幅度。通过对 11 款主流开源 VLM 进行大范围评测，本文发现 VRH 呈现出极端的高稀疏性：以 Qwen2.5-VL-7B 为例，全部 784 个注意力头中得分高于 $10^{-3}$ 的不足 15%，仅有排名前 20 个头（占比约 2.6%）具有实质影响。在测试集中仅遮蔽这 20 个头，模型的视觉定位准确率直接从 86.2% 坠落至 7.5%（绝对下跌 78.7 个百分点）；作为对比，遮蔽 20 个随机选取的注意力头时准确率依然维持在 86.1%，几乎毫发无损。这确凿地证实了 VRH 是驱动视觉定位计算的最小因果单元。

**3. 功能特异性与跨任务通用性：证明其承载通用视觉指代解析**

为探究 VRH 究竟是仅机械绑定于“边界框坐标生成”这一特定输出格式，还是承载了深层的视觉指代解析能力，本文从两个维度进行了深度剖析。首先是**功能特异性（Functional Specificity）**：作者对视觉定位失败样本进行了严格的错误类型分解，区分为“语法解析失败（Parse Failure，无法提取合法坐标格式）”与“空间误定位（Mislocation，输出合法语法国界框但空间位置偏离）”。实验显示，遮蔽 VRH 后，语法解析失败率依然接近 0%，而空间误定位率发生剧烈飙升。这与 LLM 文本检索头的“流畅但不忠实（fluent-but-not-factual）”现象完全镜像，说明 VRH 专职负责证据寻址，而不干预语言解码的语法组织。其次是**跨任务泛化性（Cross-Task Generalization）**：将仅在 RefCOCO 边界框定位任务上挖掘出的 Top-20 VRH 直接迁移并遮蔽在 7 项完全不同的视觉问答评测中（包括属性识别 VAW、空间推理 Spatial457/SpatialRGPT、细粒度计数 CountBenchQA、综合感知 CV-Bench/MMStar 以及视觉数学 MathVista），所有基准上均观察到了显著的性能坍塌（如在 Spatial457 上准确率骤降 30~40 个百分点）。这表明 VRH 承载的是通用的跨模态实体与空间解析回路。

**4. 共享语言底座的跨架构可迁移性：揭示固化于 LLM 的视觉信息抽取回路**

现代主流开源 VLM 多采用模态解耦设计，即使用不同的视觉编码器（如 CLIP-ViT、SigLIP）、不同的多模态投影器（Projector，如 MLP、Perceiver）以及各异的跨模态指令微调配方，但共享成熟的开源 LLM 底座（如 Qwen2.5-7B、Qwen3-8B、Llama-3-8B）。本文做出了突破性的机制发现：VRH 在层与头索引分布上，高度跨模型同构。例如，比较 Qwen2.5-VL-7B 与 InternVL3-8B（均基于 Qwen2.5-7B），它们的高分检索头在层-头热力图中的空间分布几乎完全重合；直接将在 Qwen2.5-VL-7B 上挖掘出的 Top-20 VRH 索引迁移到 InternVL3-8B 上进行跨模型遮蔽，InternVL3-8B 的定位准确率瞬间从 93.6% 骤降至 8.8%；在基于 Llama-3-8B 的 Magma-8B 与 LLaVA-NeXT 之间，跨模型遮蔽甚至将 Magma-8B 的准确率从 68.8% 清零至 0.0%。这一现象证实：多模态视觉检索机制并没有在视觉编码器或投影层中被分散处理，而是收敛沉淀在通用预训练语言模型的固定注意力头回路中，具备高度的模块可复用性。

### 损失函数 / 训练策略
虽然本文的核心研究在于机制发现与因果解释，但作者在附录中进一步展示了 VRH 的可操作性与下游干预价值——利用 VRH 构造正负样本策略进行直接偏好优化（Direct Preference Optimization, DPO）。
具体而言，定义无遮蔽的原生 VLM 为正向策略 $\pi^{+}$，而将遮蔽了 Top-20 VRH 的模型定义为负向策略 $\pi^{-}$。对于训练样本 $(I_s, q_s)$，正向策略生成的精准定位框作为优选回答 $y_w \sim \pi^{+}(\cdot \mid I_s, q_s)$，负向策略生成的误定位框作为劣选回答 $y_l \sim \pi^{-}(\cdot \mid I_s, q_s)$。模型在此成对数据上采用标准 DPO 目标微调：

$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(I_s, q_s, y_w, y_l)} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid I_s, q_s)}{\pi_{\text{ref}}(y_w \mid I_s, q_s)} - \beta \log \frac{\pi_\theta(y_l \mid I_s, q_s)}{\pi_{\text{ref}}(y_l \mid I_s, q_s)} \right) \right]$$

在 RefCOCO/+/g 训练集采样的 6,000 对偏好数据上全参数微调 4 个 epoch（学习率 $2\times 10^{-7}$）。由于负向样本精确诱发了由 VRH 缺失导致的定位偏差，DPO 优化迫使模型强化对这些关键注意力头的因果依赖，在三大基准上带来了平均 0.78 个百分点的定位精度净提升。

## 实验关键数据

### 主实验
主实验在 5 大经典视觉指代与定位基准（RefCOCO、RefCOCO+、RefCOCOg、Toloka 与 RefSpatialBench）上对 4 款主流开源 VLM 进行了严格的因果掩蔽评测。评估指标为定位准确率（$\text{IoU} \ge 0.5$ 的样本百分比）。如下表所示，遮蔽随机头对各模型性能几乎无损，而遮蔽排名前 20 的 VRH 均导致灾难性的精度跳水。

| 模型 | 评测基准 | 原始无遮蔽 ($k=0$) | 随机遮蔽20头 ($k=20$) | 遮蔽Top-20 VRH ($k=20$) | 性能骤降幅度 ($\Delta$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Qwen2.5-VL-7B | RefCOCO | 86.2% | 86.1% | 7.5% | -78.7% |
| Qwen2.5-VL-7B | RefCOCO+ | 78.5% | 78.3% | 7.5% | -71.0% |
| Qwen2.5-VL-7B | RefCOCOg | 82.8% | 82.5% | 9.2% | -73.6% |
| Qwen2.5-VL-7B | Toloka | 67.4% | 67.2% | 1.1% | -66.3% |
| Qwen2.5-VL-7B | RefSpatialBench | 43.0% | 36.0% | 0.0% | -43.0% |
| Qwen3-VL-8B | RefCOCO | 91.3% | 91.1% | 20.4% | -70.9% |
| Qwen3-VL-8B | RefCOCO+ | 84.2% | 83.8% | 17.0% | -67.2% |
| Qwen3-VL-8B | RefCOCOg | 87.7% | 87.3% | 23.5% | -64.2% |
| Qwen3-VL-8B | Toloka | 77.7% | 76.5% | 5.0% | -72.7% |
| Qwen3-VL-8B | RefSpatialBench | 47.0% | 46.0% | 6.0% | -41.0% |
| InternVL3-8B | RefCOCO | 93.6% | 92.5% | 8.8% | -84.8% |
| InternVL3-8B | RefCOCO+ | 86.8% | 86.0% | 8.0% | -78.8% |
| InternVL3-8B | RefCOCOg | 90.0% | 88.9% | 12.1% | -77.9% |
| InternVL3-8B | Toloka | 81.2% | 80.2% | 1.6% | -79.6% |
| InternVL3-8B | RefSpatialBench | 39.0% | 40.0% | 6.0% | -33.0% |
| InternVL3.5-8B | RefCOCO | 90.5% | 88.9% | 32.1% | -58.4% |
| InternVL3.5-8B | RefCOCO+ | 83.4% | 82.2% | 25.4% | -58.0% |
| InternVL3.5-8B | RefCOCOg | 86.8% | 85.7% | 32.1% | -54.7% |
| InternVL3.5-8B | Toloka | 67.0% | 61.3% | 10.3% | -56.7% |
| InternVL3.5-8B | RefSpatialBench | 44.0% | 34.0% | 5.0% | -39.0% |

此外，在涵盖 Llama-3、Gemma-2、DeepSeekMoE、InternLM2.5、GLM、Phi 等 8 种语言底座的另外 7 款 VLM（Magma-8B, LLaVA-NeXT-8B, PaliGemma2-10B, DeepSeek-VL2-Small, InternVL2.5-8B, GLM-4.6V-Flash, Phi-4-Reasoning-Vision）上，遮蔽 Top-20 VRH 同样使 RefCOCO 定位精度全面跌至 5.0%~21.4%（原始基线在 68.8%~93.0%），充分印证了该机制的普适性。

### 消融实验
消融实验聚焦于三大核心维度：(1) 在 RefCOCO 上将挖掘出的 Top-20 VRH 跨任务迁移至 7 项综合视觉理解基准时的泛化性能损耗；(2) 共享 Llama-3 语言底座的不同 VLM 架构间的跨模型迁移表现；(3) 评分设计空间中不同查询与聚合维度的消融。下表展示了 Qwen2.5-VL-7B 与 Qwen3-VL-8B 在 7 项跨任务基准上的消融评测数据：

| 模型与配置 | VAW (属性) | Spatial457 (空间) | SpatialRGPT (指代) | CV-Bench (感知) | MMStar (综合) | CountBench (计数) | MathVista (数学) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-VL-7B** | | | | | | | |
| 原始基线 ($k=0$) | 63.8% | 68.2% | 36.1% | 75.1% | 58.3% | 83.9% | 71.5% |
| 随机遮蔽 ($k=20$) | 63.7% | 67.2% | 39.5% | 71.9% | 56.8% | 84.1% | 72.0% |
| 遮蔽 VRH ($k=20$) | **40.5%** | **36.0%** | **21.8%** | **53.3%** | **47.9%** | **61.5%** | **61.7%** |
| 相对降幅 ($\Delta$) | -23.3% | -32.2% | -14.3% | -21.8% | -10.4% | -22.4% | -9.8% |
| **Qwen3-VL-8B** | | | | | | | |
| 原始基线 ($k=0$) | 74.8% | 78.2% | 50.8% | 87.6% | 63.0% | 88.4% | 66.5% |
| 随机遮蔽 ($k=20$) | 74.3% | 76.4% | 46.2% | 87.1% | 63.3% | 89.6% | 69.4% |
| 遮蔽 VRH ($k=20$) | **51.0%** | **36.9%** | **22.9%** | **68.7%** | **47.7%** | **74.5%** | **43.0%** |
| 相对降幅 ($\Delta$) | -23.8% | -41.3% | -27.9% | -18.9% | -15.3% | -13.9% | -23.5% |

在底座跨模型迁移消融（Magma-8B 与 LLaVA-NeXT-Llama3-8B）中，Magma-8B 遮蔽自身 VRH 准确率从 68.8% 降至 7.8%，而遮蔽来自 LLaVA-NeXT 识别出的 VRH 则更是直接降至 0.0%；LLaVA-NeXT 遮蔽自身 VRH 从 85.8% 降至 5.0%，遮蔽 Magma-8B 迁移过来的 VRH 降至 5.8%，而随机遮蔽仅为 77.8%，充分证明了语言主干内检索回路的高度一致性。

### 关键发现
- **输出期注意力是识别因果头的金钥匙**：消融显示基于 $\mathcal{Q}_s^{\text{in}}$ 的输入端分析检测出的头，遮蔽后性能仅产生轻微扰动；唯有针对自回归解码 $\mathcal{Q}_s^{\text{out}}$ 的注意力分析能命中具有断崖式因果效应的头部。
- **高样本效率与超低数据依赖**：VRH 的检测极其稳健，仅需 5~10 个标注边界框的样本，就能稳定找全 200 个样本所识别出的全部 Top-20 核心头。
- **定位机制不依赖视觉编码器细节**：无论是采用 ViT 还是混合分辨率切片处理，只要底座 LLM 相同，VLM 处理多模态指代绑定的关键层-头结构就高度重叠，表明注意力头分工主要是由语言模型预训练阶段的内部计算结构决定的。

## 亮点与洞察
- **将“大海捞针”机制理论成功拓展至多模态空间**：首次在连续视觉表征与自然图像领域严密论证了检索头的因果性、稀疏性与普适性，补齐了 VLM 内部机理解析的关键拼图。
- **发现解耦的“事实提取”与“语言组织”双轨结构**：明确了 VRH 仅控制视觉证据的路由而不破坏解码格式，为多模态幻觉的本质成因（视觉检索回路断开但语言生成机制强行补全）提供了强有力的机制可解释性证据。
- **为大模型轻量化与定向对齐提供了全新操纵抓手**：VRH 的极度稀疏性与强因果性，意味着未来在多模态 KV Cache 压缩、注意力稀疏化推理加速以及基于 DPO 的定向防幻觉微调中，VRH 均可充当高价值的关键干预锚点。

## 局限与展望
- **注意力权重难以刻画特征读写与转换细节**：当前方法主要依赖注意力权重定位“从哪里抽取信息”，但对于注意力头在值向量（Value Vector）以及随后的 MLP 前馈网络中对视觉特征进行了何种非线性语义加工，尚无法精确刻画，未来需结合 Activation Patching 等因果干预手段进一步深化。
- **尚未覆盖长时序与多图复杂上下文**：本文的严密验证主要集中在单图视觉定位与 QA 上，针对视频时空管线追踪、交错多图检索以及包含海量 visual token 的极端长视频场景，VRH 的分布动态与竞争机制仍有待进一步拓展。

## 相关工作与启发
- **vs. Retrieval Heads (Wu et al., 2025)**：后者首次在纯文本长文本中定义了基于输出 Token 的检索头；本文将其成功泛化至具有高维连续空间特征的图像多模态输入，并揭示了跨任务泛化与跨模型转移的独有属性。
- **vs. OCR Heads (Baek et al., 2025) & VERA (Pei et al., 2026)**：后者仅限于图中文档、OCR 等本质为离散符号识别的狭窄领域；本文直面真实世界自然图像中的通用视觉指代与几何关系解析。
- **vs. Localization Heads (Kang et al., 2025)**：后者仅从注意力权重的空间熵分布角度做静态关联分析，未进行因果消融验证；本文通过统一设计空间与全覆盖的因果掩蔽评测，彻底确立了视觉检索头的因果地位。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在通用图像与多模态大模型中确立了因果视觉检索头的存在，开创性显著。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 11 款主流 VLM、8 种 LLM 底座、5 大定位基准与 7 大泛化任务，实验设计极为扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 叙述逻辑严丝合缝，公式符号高度抽象统一，图表数据支撑强劲。
- 价值: ⭐⭐⭐⭐⭐ 为多模态大模型的可解释性研究、防幻觉偏好微调以及推理期轻量化加速提供了重要的理论基石。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] PCFBench: How Far Can Large Vision-Language Models Go in Physics-aware Photonic Inverse Design?](https://papernotes.org/NeurIPS2026/physics/pcfbench_how_far_can_large_vision_language_models_go_in_physics_aware_ph/)
- [\[NeurIPS 2026\] Neural-Visual Decoding via Cognitive-guided Adaptive Blurring and Information-Constrained Alignment](https://papernotes.org/NeurIPS2026/others/neuralvisual_decoding_via_cognitiveguided_adaptive_blurring_and_informationconst/)
- [\[NeurIPS 2026\] How Much Physics Can Vision Learn from Audio? Probing and Distilling Damping Structure](https://papernotes.org/NeurIPS2026/multimodal_vlm/how_much_physics_can_vision_learn_from_audio_probing_and_distilling_damp/)
- [\[NeurIPS 2026\] Task-Induced Riemannian Metrics for Vision Transformer Feature Spaces](https://papernotes.org/NeurIPS2026/model_compression/task-induced_riemannian_metrics_for_vision_transformer_feature_spaces/)
- [\[NeurIPS 2026\] Vesta: Visual Exploration with Statistical Tool Agents](https://papernotes.org/NeurIPS2026/llm_agent/vesta_visual_exploration_with_statistical_tool_agents/)

</div>

<!-- RELATED:END -->
