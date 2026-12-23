---
title: >-
  [论文解读] Which Way Did It Move? Diagnosing and Overcoming Directional Motion Blindness in Video-LLMs
description: >-
  [NeurIPS 2026][LLM 其他][Video-LLM] 论文揭示了当前主流 Video-LLM 普遍存在无法辨别单物体平移运动方向的“方向性运动盲区”，通过表征探测证明该缺陷源于语言读取位置未能将已保留的运动信号与文字选项绑定的“方向绑定鸿沟”，并据此提出了在训练期监督投影器相邻帧特征差分预测归一化 2D 运动矢量的轻量目标 DeltaDirect。
tags:
  - "NeurIPS 2026"
  - "LLM 其他"
  - "Video-LLM"
  - "运动方向盲区"
  - "概念向量分析"
  - "投影器监督"
  - "差分特征"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_nlp/which_way_did_it_move_diagnosing_and_overcoming_directional_motion_blindness_in_/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_nlp/which_way_did_it_move_diagnosing_and_overcoming_directional_motion_blindness_in_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Which Way Did It Move? Diagnosing and Overcoming Directional Motion Blindness in Video-LLMs

**会议**: NeurIPS 2026  
**arXiv**: [2605.22823](https://arxiv.org/abs/2605.22823)  
**论文**: [https://arxiv.org/abs/2605.22823](https://arxiv.org/abs/2605.22823)  
**代码**: [https://github.com/KHU-VLL/DeltaDirect](https://github.com/KHU-VLL/DeltaDirect)  
**领域**: 视频理解  
**关键词**: Video-LLM, 运动方向盲区, 概念向量分析, 投影器监督, 差分特征  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_nlp/which_way_did_it_move_diagnosing_and_overcoming_directional_motion_blindness_in_/](https://papernotes.org/NeurIPS2026/llm_nlp/which_way_did_it_move_diagnosing_and_overcoming_directional_motion_blindness_in_/)  

## 一句话总结
论文揭示了当前主流 Video-LLM 普遍存在无法辨别单物体平移运动方向的“方向性运动盲区”，通过表征探测证明该缺陷源于语言读取位置未能将已保留的运动信号与文字选项绑定的“方向绑定鸿沟”，并据此提出了在训练期监督投影器相邻帧特征差分预测归一化 2D 运动矢量的轻量目标 DeltaDirect。

## 研究背景与动机
近年来视频大语言模型（Video-LLM）在长视频问答、动作分类以及复杂事件时序记忆等基准上取得了引人注目的进展，涌现出许多能够处理数千帧画面的先进架构。然而，当面对一个极为简单的基础视觉感知图元——判断单个几何物体在平面内是向左、向右、向上还是向下移动时，绝大多数主流 Video-LLM（包括开源的 LLaVA-Video、Video-LLaVA、InternVL 以及闭源的 GPT-4o 与 Gemini 2.5 Flash）的准确率竟徘徊在 25% 的随机猜测水平附近。人类对于有符号运动方向（signed motion direction）的感知是自发且无需费力的基础物理与导航本能，而最先进的多模态模型却在这一基础问题上遭遇系统性瘫痪，作者将该现象定义为“方向性运动盲区”（Directional Motion Blindness）。

这一盲区产生的原因并非单纯是输入侧缺少提示或视觉编码器丢失了时序信息。一方面，在主流视频指令微调数据集（如 LLaVA-Video-178K 和 VideoChat2-IT）中，经过严格语义过滤后真正依赖运动方向判断的样本不足 1%，且测试网格坐标系或步骤式思维链（CoT）等外部提示技巧均无法解决问题；另一方面，线性探测实验表明视觉编码器与投影器输出层均保留了超过 96% 的方向线性可分性。更深入的层级探测显示，模型内部的视觉 token 和用于自回归预测选项的最终读取 token 都能高精度解码出运动方向，但模型却无法将这一表征可靠地映射到随机打乱的文本选项字母上，暴露出严重的“方向绑定鸿沟”（Direction Binding Gap）。即便引入合成数据的方向指令微调，微调虽然能在源域闭合绑定鸿沟，但在自然背景或真实物体剪影等复杂域（Out-of-Domain）上泛化效果急剧衰退；概念向量分析进一步表明，跨域表征的基底方向虽已对齐，但在复杂视觉背景干扰下概念向量的模长发生坍缩，导致最终读取时信号微弱。

为了在不改变测试时推理管线的前提下彻底激活并强化该信号，本文的切入角度是：必须从视觉-语言接口（即投影器阶段）入手，在视觉特征输入大语言模型之前，显式强化对运动变化而非静态外观的表征强度。**核心 idea：提出训练期专用的投影器级辅助目标 DeltaDirect，通过对投影器输出的相邻帧差分特征进行空间均值池化，监督轻量线性头回归预测真实归一化 2D 位移方向向量，以零推理开销在跨域场景下补足运动信号的模长亏损并闭合绑定鸿沟。**

## 方法详解

### 整体框架
DeltaDirect 的核心管线围绕 Video-LLM 的视觉输入处理与语言解码交互展开。给定输入视频的 $T$ 帧图像，冻结的视觉编码器首先提取视觉特征并送入多模态投影器，得到映射到大语言模型嵌入维度的视觉 token 序列 $\mathbf{F} \in \mathbb{R}^{T \times N \times D}$。在这一阶段，模型分化出两条路径：主干路径将视觉 token 与文本 prompt 拼接输入大语言模型，采用自回归交叉熵损失优化生成答案；而 DeltaDirect 则仅在训练阶段挂载于投影器输出端，计算相邻帧之间的时序特征差分并空间池化为运动描述子，经由轻量线性预测头拟合基于真实轨迹计算得到的归一化 2D 位移方向向量。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入视频帧序列<br/>T=8 帧图像采样"] --> B["视觉编码器与投影器<br/>提取投影层特征 F"]
    B --> C["运动诱导差分提取<br/>相邻帧特征相减与空间均值池化"]
    C --> D["归一化位移向量预测<br/>轻量线性头拟合 2D 目标向量"]
    D --> E["联合多任务训练<br/>LLM 文本生成损失 + MVP 辅助损失"]
    B --> F["语言模型自回归解码<br/>读取 token 输出选项答案"]
    E -.->|推理时移除辅助分支| F
```

### 关键设计

**1. 运动诱导差分特征提取：剔除静态外观并聚焦位移变化**

现有的视觉投影器通常直接传递包含丰富背景和纹理的静态外观表征，背景的高频信息极易掩盖微弱的时序位移信号。为了迫使投影器专门捕捉动态变化，DeltaDirect 在投影器输出特征 $\mathbf{F} \in \mathbb{R}^{T \times N \times D}$ 上直接对相邻帧执行差分操作。差分运算天然具备背景相消特性，能够有效抑制相邻帧之间保持恒定的静态场景内容，精准保留由物体运动引起的变化。随后，通过对所有空间位置 $N$ 进行均值池化，聚合得到每一对连续帧的全局运动变化描述子 $\boldsymbol{\delta}_t$：
$$
\boldsymbol{\delta}_t = \frac{1}{N} \sum_{n=1}^N \left(\mathbf{F}_{t+1}[n] - \mathbf{F}_t[n]\right) \in \mathbb{R}^D, \quad t=1, \dots, T-1
$$
这一设计不改变视觉编码器，也无需引入额外的光流计算或复杂时序网络，纯粹利用投影层特征的原生表示空间，强化进入语言模型前的运动信息密度。

**2. 归一化 2D 位移向量监督：几何保真的连续空间回归**

以往处理方向任务往往将其简化为离散分类（如 4 分类或 8 分类交叉熵），但这割裂了连续欧氏空间中的几何邻近与正负相反关系。在合成数据集 MoDirect-Inst 中，物体的几何中心坐标 $\mathbf{c}_t \in \mathbb{R}^2$ 精确可知。DeltaDirect 计算相邻帧间的位移增量，并通过 $L_2$ 范数归一化构建连续二维单位目标向量 $\mathbf{m}_t$：
$$
\mathbf{m}_t = \frac{\mathbf{c}_{t+1} - \mathbf{c}_t}{\|\mathbf{c}_{t+1} - \mathbf{c}_t\|_2 + \epsilon} \in \mathbb{R}^2
$$
该设计剔除了速度绝对大小带来的尺度干扰，使反向运动（如向左与向右）天然具备相反的代数符号，且正交运动保持内积为零。接着，仅使用一个仅含 $2D + 2$ 个参数的轻量线性头 $\mathbf{W} \in \mathbb{R}^{2 \times D}, \mathbf{b} \in \mathbb{R}^2$ 从差分描述子预测该向量：$\hat{\mathbf{m}}_t = \mathbf{W}\boldsymbol{\delta}_t + \mathbf{b}$。

**3. 概念向量模长补偿机制：跨域泛化瓶颈的针对性突破**

作者基于 difference-in-means 提取各层读取 token 的运动方向概念向量 $\mathbf{v}_{d,A}^\ell$，揭示出指令微调后模型在不同视觉域中虽然能够学到方向一致的单位方向向量 $\hat{\mathbf{v}}_{d,A}^\ell$（余弦相似度 $>0.9$），但在引入真实背景或复杂剪影等 OOD 域时，概念向量的模长 $\|\mathbf{v}_{d,A}^\ell\|$ 会显著衰减，造成语言头无法触发正确的选项绑定。DeltaDirect 通过在底层强制施加连续几何向量约束，促使投影器输出的特征差异在进入深层注意力前具备更显著的幅值，从而直接对抗复杂自然背景引入的噪声干扰，将跨域概念向量的模长恢复至有效激活区间。

### 损失函数 / 训练策略
模型的总训练损失由标准自回归下一个词元预测（Next-Token Prediction）交叉熵损失 $\mathcal{L}_{\mathrm{LM}}$ 与运动向量预测（Motion Vector Prediction, MVP）损失 $\mathcal{L}_{\mathrm{MVP}}$ 加权组合构成：
$$
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{LM}} + \lambda \mathcal{L}_{\mathrm{MVP}}
$$
其中，$\mathcal{L}_{\mathrm{MVP}}$ 采用预测向量与真实单位目标向量之间的均方误差（MSE）：
$$
\mathcal{L}_{\mathrm{MVP}} = \frac{1}{T-1} \sum_{t=1}^{T-1} \|\hat{\mathbf{m}}_t - \mathbf{m}_t\|_2^2
$$
在训练策略上，辅助损失仅回传更新投影器以及轻量线性预测头，语言模型参数则仅由 $\mathcal{L}_{\mathrm{LM}}$ 通过 LoRA 更新，视觉编码器保持冻结。这种解耦避免了底层几何回归任务对语言模型复杂语义生成能力的表征干扰。权重系数设为 $\lambda = 1.0$。在测试推理阶段，该线性预测头被完全丢弃，不改变模型的输入序列长度、计算图结构和自回归解码逻辑。

## 实验关键数据

### 主实验
评估涵盖受控合成基准 MoDirect-SynBench（包含单纯形几何 P-Syn、真实剪影 C-Syn、实景背景 P-Real 以及双重复杂的 C-Real 四大域，随机猜测基准为 25.0%）与真实世界评测集 MoDirect-RealBench（包含 SSv2、KTH 和 TOMATO 三大真实数据集）。主实验结果对比见下表：

| 方法 | 模型规模 | P-Syn (%) | C-Real (%) | SynBench 平均 (%) | RealBench 平均 (%) | 总体平均 (%) |
|---|---|---|---|---|---|---|
| Random Chance | - | 25.0 | 25.0 | 25.0 | 39.7 | 31.3 |
| GPT-4o | 闭源商业 | 46.6 | 40.7 | 43.3 | 45.9 | 44.4 |
| Gemini 2.5 Flash | 闭源商业 | 58.1 | 50.6 | 53.5 | 53.6 | 53.5 |
| Video-LLaVA-7B | 7B | 28.1 | 27.2 | 27.2 | 37.8 | 31.7 |
| LLaVA-Video-7B | 7B | 27.6 | 25.8 | 25.9 | 43.1 | 33.3 |
| Qwen2.5-VL-7B | 7B | 45.1 | 30.2 | 34.7 | 40.7 | 37.2 |
| Qwen2.5-VL-72B | 72B | 69.5 | 51.1 | 57.3 | 54.3 | 56.0 |
| LLaVA-Video-7B w/ MoDirect-Inst | 7B | **99.7** | 61.0 | 79.3 | 58.6 | 70.4 |
| **LLaVA-Video-7B w/ DeltaDirect (本文)** | 7B | 99.6 | **72.5** | **85.9** | **64.5** | **76.7** |
| Qwen2-0.5B Full-FT w/ MoDirect-Inst | 0.5B | 99.5 | 51.5 | 77.7 | 44.9 | 63.7 |
| **Qwen2-0.5B Full-FT w/ DeltaDirect (本文)** | 0.5B | **99.7** | **80.1** | **92.4** | **56.3** | **76.9** |

### 消融实验
在 LLaVA-Video-7B 基干上对 DeltaDirect 的监督接入位置（Table 2/Table 13）及运动信号监督形式（Table 3/Table 15）进行了系统消融。

| 配置 / 阶段 | 监督变量与机制 | SynBench 平均 (%) | RealBench 平均 (%) | MVBench 通用视频 (%) |
|---|---|---|---|---|
| 仅 MoDirect-Inst 微调 | 无辅助监督基线 | 79.3 | 58.6 | 60.8 |
| 视觉编码器中间层 | 监督 SigLIP 中间层特征 | 80.4 | 59.3 | 60.9 |
| 投影器前（Pre-projector） | 监督编码器顶层 $\mathbf{V}^{L_v}$ | 86.1 | 62.2 | 60.2 |
| **投影器后（Post-projector，本文默认）** | 监督投影层输出 $\mathbf{F}$ 差分 | **85.9** | **64.5** | **60.8** |
| LLM 视觉 token 层 | 监督 LLM 中间层 $\mathbf{z}^{\ell=14}$ | 70.0 | 58.3 | 57.4 |
| 最终读取 token（Readout） | 监督 LLM 输出 $\mathbf{h}^L$ | 27.7 | 42.5 | 59.9 |
| 替换为时序帧排序目标 | 分类各帧时序位置 | 24.7 | 40.3 | 54.5 |
| 替换为特征差分拼接（无显式 loss） | 显式拼接 $\Delta_t$ token | 80.1 | 58.0 | 60.7 |
| 替换为差分等变性损失 | 余弦相似度矩阵对齐 | 78.4 | 58.0 | 60.6 |

### 关键发现
- **投影器后监督是黄金交界点**：在投影器输出端施加监督效果最佳（RealBench 达 64.5%）；若直接在 LLM 内部或最终读取 token 处施加连续向量回归，反而会灾难性地破坏自回归语言头的离散 token 解码机制，导致 SynBench 准确率断崖式跌落至 27.7%。
- **减法先验优于全连接拼接**：在帧间运算中，显式的差分运算相较于通过可学习线性层拼接相邻帧特征带来了 5.9 个百分点的综合提升（76.7% vs 70.8%），说明即使在受限微调数据下，确定性的差分操作能高效为模型提供背景相消先验。
- **通用多模态能力无损且有增益**：在 MVBench（60.8% vs 60.8%）、Perception Test（65.8% vs 64.6%）和 TempCompass（73.4% vs 70.5%）等细粒度时序基准上，DeltaDirect 在未接触任何真实微调视频的前提下，全面持平或小幅超越基线，验证了底层运动增强具备跨任务正向迁移属性。

## 亮点与洞察
- **表征探测与机制解释极其扎实**：论文没有停留在“模型不会做于是加数据微调”的工程惯性，而是通过严密的逐层线性探测、Logit Lens 分析以及基于 difference-in-means 的概念向量解构，清晰定位出“方向信号在内部完整存在但无法绑定至答案选项”的绑定鸿沟，以及 OOD 泛化失败源于“方向对齐但模长亏损”的物理机制。
- **训练开销极小且推理完全零负担**：DeltaDirect 巧妙地将显式物理量（2D 位移矢量）作为仅在训练期启用的投影器辅助诱导信号，引入的参数量仅为 $2D+2$（数千参数），推理时彻底卸载，既不增加上下文长度，也不引入额外的特征分支或光流模块。

## 局限与展望
- **假设局限于刚体平移与摄像机静止状态**：当前 MoDirect 数据集和 DeltaDirect 均建立在观察者视角下平移物体的 2D 位移假设上，未显式解耦摄像机自主运动（Ego-motion）、镜头变焦与三维景深旋转引发的复杂视差运动。
- **对多目标相对运动的泛化尚待验证**：在单场景出现多个反向移动目标或复杂交互遮挡时，全局空间均值池化可能会将相反方向的位移向量抵消，未来可探索基于局部检测框或时空注意力加权的局部差分监督。

## 相关工作与启发
- **vs Video-LaVIT / MotionLLM**：以往关注运动的 Video-LLM 通常依赖复杂的离散运动词表（Motion Tokenizer）、光流追踪网络或显式人体姿态作为额外输入通道，增加了推理时延与计算负担；DeltaDirect 仅在投影器差分处使用辅助损失约束，保持了标准 VLM 的纯视觉输入与解码一致性。
- **vs 提示工程与 CoT 机制**：坐标网格化提示和逐步时空 CoT 往往需要模型显式输出大量文本，极易在早期产生级联幻觉；DeltaDirect 证明在多模态接口处建立坚实的表征基础，比上层 prompt 引导更加可靠。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统性揭示并诊断了 Video-LLM 的方向性运动盲区与绑定鸿沟，提出了训练期差分投影监督的优雅范式。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖线性探测、Logit Lens、跨域概念向量分析、合成四域与真实三域评测以及多项通用时序大模型基准，消融完备。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑极为严密流畅，从现象发现、表征剖析到针对性算法设计的过渡自然清晰。
- 价值: ⭐⭐⭐⭐⭐ 为解决多模态大模型的时空物理常识感知缺陷提供了关键洞察，兼具学术启发性与工程落地价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Which Demographics Do LLMs Default to During Annotation?](../../ACL2025/llm_nlp/which_demographics_do_llms_default_to_during_annotation.md)
- [\[ACL 2025\] Which of These Best Describes Multiple Choice Evaluation with LLMs?](../../ACL2025/llm_nlp/multiple_choice_eval.md)
- [\[AAAI 2026\] TEMPLE: Incentivizing Temporal Understanding of Video LLMs via Progressive Pre-SFT Alignment](../../AAAI2026/llm_nlp/temple_incentivizing_temporal_understanding_of_video_large_language_models_via_p.md)
- [\[ACL 2025\] Is It JUST Semantics? A Case Study of Discourse Particle Understanding in LLMs](../../ACL2025/llm_nlp/is_it_just_semantics_a_case_study_of_discourse_particle_understanding_in_llms.md)
- [\[ECCV 2026\] SAM2Matting: Generalized Image and Video Matting](../../ECCV2026/llm_nlp/sam2matting_generalized_image_and_video_matting.md)

</div>

<!-- RELATED:END -->
