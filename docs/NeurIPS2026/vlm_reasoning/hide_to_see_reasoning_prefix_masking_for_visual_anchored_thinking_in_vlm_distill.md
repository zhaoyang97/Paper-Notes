---
title: >-
  [论文解读] Hide to See: Reasoning-Prefix Masking for Visual-Anchored Thinking in VLM Distillation
description: >-
  [NeurIPS 2026][VLM Reasoning][VLM知识蒸馏] 针对长思维链多模态模型蒸馏过程中学生模型过度依赖前缀文本线索而导致视觉遗忘的问题，本文提出 Masking-KD 框架，通过在单次前向中自适应掩盖高影响力的推理前缀 token 并动态调度掩码预算，强迫学生模型利用视觉证据补偿丢失的文本线索，显著提升紧凑型 VLM 的视觉锚定推理能力。
tags:
  - "NeurIPS 2026"
  - "VLM Reasoning"
  - "VLM知识蒸馏"
  - "视觉锚定思考"
  - "推理前缀掩码"
  - "视觉遗忘"
  - "自适应蒸馏调度"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/vlm_reasoning/hide_to_see_reasoning_prefix_masking_for_visual_anchored_thinking_in_vlm_distill/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/vlm_reasoning/hide_to_see_reasoning_prefix_masking_for_visual_anchored_thinking_in_vlm_distill/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Hide to See: Reasoning-Prefix Masking for Visual-Anchored Thinking in VLM Distillation

**会议**: NeurIPS 2026  
**arXiv**: [2605.11651](https://arxiv.org/abs/2605.11651)  
**代码**: [https://seonghoon-yu.github.io/Masking-KD-Page](https://seonghoon-yu.github.io/Masking-KD-Page)  
**领域**: VLM Reasoning  
**关键词**: VLM知识蒸馏, 视觉锚定思考, 推理前缀掩码, 视觉遗忘, 自适应蒸馏调度  
**网页版**: [https://papernotes.org/NeurIPS2026/vlm_reasoning/hide_to_see_reasoning_prefix_masking_for_visual_anchored_thinking_in_vlm_distill/](https://papernotes.org/NeurIPS2026/vlm_reasoning/hide_to_see_reasoning_prefix_masking_for_visual_anchored_thinking_in_vlm_distill/)  

## 一句话总结
针对长思维链多模态模型蒸馏过程中学生模型过度依赖前缀文本线索而导致视觉遗忘的问题，本文提出 Masking-KD 框架，通过在单次前向中自适应掩盖高影响力的推理前缀 token 并动态调度掩码预算，强迫学生模型利用视觉证据补偿丢失的文本线索，显著提升紧凑型 VLM 的视觉锚定推理能力。

## 研究背景与动机
近年来，以 Qwen3-VL-Thinking、DeepSeek-R1 为代表的“边思考边回答”（think-answer）视觉语言模型（VLM），通过在输出最终答案前显式展开长链条的逐步推理过程，在数学几何、科学图表及多学科复杂推理任务上取得了突破性进展。然而，这种深度推理能力通常高度依赖数十亿乃至数百亿参数的庞大模型规模，伴随的极高计算与显存开销极大限制了其在移动端与端侧受限环境中的实际落地。将大尺寸思考型 VLM 的推理轨迹与能力蒸馏到紧凑学生模型中，成为实现高效多模态推理的核心途径。

然而，现有的 VLM 知识蒸馏方法大多聚焦于普通指令跟随任务，通常通过对齐中间层的视觉注意力图、视觉 token 关系矩阵或投影器特征来传递教师模型的视觉表征模式。这类范式在“思考-回答”长轨迹蒸馏中遭遇了严重的失效：当模型展开多步思维链时，逐步累积的推理前缀本身包含了高度稠密且具有决定性的上下文推导线索。注意力分析表明，学生模型在自回归生成当前 token 时，会将绝大部分注意力集中在极少数关键的前缀文本 token 上，而对图像区域的注意力权重随着思维链的拉长呈现断崖式下跌，产生严重的“视觉遗忘”（visual forgetting）现象。这种捷径学习（shortcut learning）机制使得学生模型看似在忠实模仿教师的文本展开，本质上却逐渐脱离了输入画面的视觉证据支撑，丧失了在复杂图文情境下自主建立视觉锚定推理的能力。

本文敏锐地捕捉到了这一核心矛盾：如果丰富的显著性前缀文本线索是阻碍学生模型关注图像的“遮眼浮云”，那么主动剥夺这些文本捷径，能否倒逼模型回归视觉输入以寻求信息补偿？**本文的核心 idea 是：在 VLM 推理蒸馏阶段引入“以藏促见”（Hide to See）机制，通过选择性屏蔽学生模型中注意力最高的高显著性推理前缀，并在蒸馏损失中自适应调度掩码预算，强迫学生模型借助图像视觉证据弥补缺失的文本线索，从而实现真正意义上的视觉锚定思考。**

## 方法详解

### 整体框架
Masking-KD 旨在通过反向 KL 散度（Reverse KL Divergence）将教师模型 $\theta_t$ 的思维链预测分布迁移到紧凑学生模型 $\theta_s$。与常规自回归语言建模直接使用下三角因果注意力掩码（Causal Mask）不同，Masking-KD 在蒸馏过程中为学生模型设计了专门的“显著推理前缀掩码” $\tilde{\mathbf{M}}$，而教师模型保持标准因果掩码 $\mathbf{M}$ 不变。

整个蒸馏管线在每一个训练步中运行两趟计算：首先执行一次轻量的学生模型辅助前向传播（Auxiliary Student Forward），提取当前学生在标准因果掩码下的响应间自注意力图（Response-to-Response Attention Map）以及各位置的反向 KL 散度；随后，利用这两个统计量在 token 粒度上自适应确定“掩盖哪些前缀”（显著前缀识别）与“掩盖多少前缀”（自适应预算调度），动态构建出显著前缀掩码 $\tilde{\mathbf{M}}$；最后，将掩码应用于学生模型的主蒸馏前向传播中，基于被屏蔽的上下文计算分布对齐损失。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多模态输入<br/>图像 xv + 问题 xq + 轨迹 y"] --> B["辅助前向传递<br/>共享权重学生模型提取注意力与散度"]
    B --> C["Token级显著前缀掩码构建<br/>Top-ρ 贪心截断高注意力文本线索"]
    B --> D["自适应掩码预算调度<br/>基于逆KL难度动态调节各位置 ρn"]
    C & D --> E["显著推理前缀掩码 M~<br/>在标准因果掩码上叠加密集前缀屏蔽"]
    E --> F["主蒸馏优化目标<br/>逆KL散度对齐教师无遮掩分布"]
    F --> G["视觉锚定推理能力<br/>强制向图像特征寻求信息补偿"]
```

### 关键设计

**1. Token级显著前缀掩码构建：定位并遮蔽关键文本捷径**
常规的文本丢弃或丢词策略通常是全局随机进行的，无法针对推理过程中动态变化的语义依赖。作者发现，在预测下一个 token $y_n$ 时，对决策起决定性支配作用的往往只是历史前缀 $\{y_1, \dots, y_{n-1}\}$ 中的极少数 token，且不同解码步所依赖的关键前缀截然不同。为了精准切断文本捷径，作者提出了 token 级别的 Top-$\rho$ 显著前缀提取机制。在辅助前向中，模型提取全部 $H$ 个 Transformer 层的自注意力矩阵并取平均，截取出响应 token 块内部的注意力子矩阵 $\mathbf{A}^{\text{resp}} \in \mathbb{R}^{N \times N}$。对于第 $n$ 个待预测 token，将其对所有历史前缀位置 $j < n$ 的注意力权重进行归一化：
$$\bar{\mathbf{A}}^{\text{resp}}_{n,j} = \frac{\mathbf{A}^{\text{resp}}_{n,j}}{\sum_{k=1}^{n-1}\mathbf{A}^{\text{resp}}_{n,k}}$$
按照降序排列后，贪心收集注意力权重最高的若干前缀，直到其累积贡献比例首次达到动态阈值 $\rho_n$，构成显著集合 $\mathcal{S}_n$。随后在标准因果掩码矩阵基础上，将所有属于 $\mathcal{S}_n$ 的注意力位置置为 $-\infty$：
$$\tilde{\mathbf{M}}_{n,j} = \begin{cases} -\infty, & \text{if } j > n \text{ (因果屏蔽)} \\ -\infty, & \text{if } j \in \mathcal{S}_n \text{ (显著前缀屏蔽)} \\ 0, & \text{otherwise} \end{cases}$$
为了防止训练初期局部语法结构崩溃和损失爆炸，算法显式保留紧邻当前 token 的前一个 token 不被掩盖。这一设计保证了自回归局部流畅度的同时，彻底阻断了跨步推理的长程捷径。

**2. 自适应掩码预算调度：基于学习难度的动态博弈**
在长链条推导中，随着上下文的不断累积，很多后续 token（如句式惯用转折词、简单运算中间项）对于学生模型来说极其容易拟合，反向 KL 散度极低，提供的有效蒸馏信号十分微弱；相反，关键推理转折点（如突破性结论判定）本身难度很大。如果全局施加固定的掩码比例，容易导致难 token 彻底丧失上下文导致崩溃，而易 token 依然在文本模式中划水。为此，本文设计了自适应预算调度策略（Self-Paced Masking Budget Scheduling），利用各 token 处的反向 KL 散度 $r_n$ 作为难度指示器。为了压缩动态范围并实现反向映射，首先对 $r_n$ 进行对数取负与中心化变换：
$$\tilde{r}_n = -\log(r_n + \epsilon), \quad \mu_{\tilde{r}} = \frac{1}{N}\sum_{i=1}^N \tilde{r}_i$$
进而利用 Sigmoid 函数将各位置映射到预设阈值区间 $[\rho_{\min}, \rho_{\max}]$：
$$\rho_n = \rho_{\min} + (\rho_{\max} - \rho_{\min}) \cdot \sigma(\tilde{r}_n - \mu_{\tilde{r}})$$
这样一来，反向 KL 较小的“容易 token”会被赋予更高的掩盖比例 $\rho_n \to \rho_{\max}$，加剧信息缺失以强迫其从视觉特征中寻找额外佐证；而反向 KL 较大的“困难 token”则保留较低掩盖比例 $\rho_n \to \rho_{\min}$，允许其访问更多前缀以维持推理的连贯与稳定性。

**3. 共享权重的辅助前向与无额外教师开销的自蒸馏**
在工程实现与计算图设计上，为了避免额外引入一份辅助模型带来的显存翻倍问题，辅助前向完全基于当前学生模型的权重（Weight-Sharing）进行评估，在推导出掩码 $\tilde{\mathbf{M}}$ 后直接参与主反向传播。更重要的是，该设计展现了极佳的自蒸馏（Self-Distillation）兼容性：当缺乏更庞大的外部教师时，学生模型可以使用自身在标准因果掩码下的无截断输出作为监督目标，通过 Stop-Gradient 截断梯度后，引导自身在掩码状态下的输出分布与之对齐：
$$\mathcal{L}_{\text{Self-Distill}} = \frac{1}{N}\sum_{n=1}^N \sum_{y \in \mathcal{V}} p_s(y \mid \mathbf{x}_v, \mathbf{x}_q, \mathbf{y}_{<n}, \tilde{\mathbf{M}}) \log \frac{p_s(y \mid \mathbf{x}_v, \mathbf{x}_q, \mathbf{y}_{<n}, \tilde{\mathbf{M}})}{\text{StopGrad}\big(p_s(y \mid \mathbf{x}_v, \mathbf{x}_q, \mathbf{y}_{<n}, \mathbf{M})\big)}$$
这使得单模型无需任何外部高质量数据即可实现自我纠偏与视觉注意力回流。

### 损失函数 / 训练策略
蒸馏优化采用基于词表 $\mathcal{V}$ 的带温度缩放的反向 KL 散度损失函数：
$$\mathcal{L}_{\text{Distill}} = \frac{1}{N} \sum_{n=1}^N \sum_{y \in \mathcal{V}} p_s(y \mid \mathbf{x}_v, \mathbf{x}_q, \mathbf{y}_{<n}, \tilde{\mathbf{M}}) \log \frac{p_s(y \mid \mathbf{x}_v, \mathbf{x}_q, \mathbf{y}_{<n}, \tilde{\mathbf{M}})}{p_t(y \mid \mathbf{x}_v, \mathbf{x}_q, \mathbf{y}_{<n}, \mathbf{M})}$$
在实际训练中，蒸馏温度设为 $\tau = 2$。预算上下界超参数设为 $\rho_{\min} = 0.3, \rho_{\max} = 0.5$。模型基于 Qwen3-VL-Thinking 架构训练 2 个 epoch，学习率设为 $1 \times 10^{-6}$，梯度累积步数为 512。训练数据从 ViRL39K 数据集中由教师模型使用贪心搜索采样（最大长度 4096 tokens），并仅保留答对样本进行蒸馏。

## 实验关键数据

### 主实验
在涵盖几何推理（Geometry-3K）、综合数学（MathVista、We-Math、MMK12、MathVerse）、逻辑推理（LogicVista）及多学科复合推理（MMMU-Pro）等 7 项权威多模态基准上，比较了不同量级开源模型与蒸馏模型的性能（均采用最大生成长度 4096 的贪心解码 Pass@1）：

| 模型 / 方法 | Geo3k | MathVista | We-Math | MMK12 | MathVerse | LogicVista | MMMU-Pro | 平均 (Avg.) |
|-------------|-------|-----------|---------|-------|-----------|------------|----------|-------------|
| **~8B 模型** | | | | | | | | |
| Qwen3-VL-8B-Thinking (基座教师) | 54.58 | 65.20 | 66.15 | 42.55 | 63.81 | 43.40 | 39.83 | 53.65 |
| Ovis2-8B | 42.43 | 68.20 | 64.66 | 48.15 | 61.19 | 43.62 | 16.18 | 49.20 |
| InternVL3.5-8B | 44.59 | 68.50 | 56.61 | 44.95 | 53.26 | 37.81 | 38.50 | 49.17 |
| **Masking-KD-8B (自蒸馏)** | **58.24** | **67.10** | **71.72** | **49.95** | **67.84** | **48.10** | **43.47** | **58.06** |
| **~4B 模型** | | | | | | | | |
| Qwen3-VL-4B-Thinking (原始学生) | 43.93 | 62.60 | 49.37 | 31.55 | 49.86 | 39.37 | 32.08 | 44.11 |
| Naïve 响应蒸馏 (8B $\to$ 4B) | 47.42 | 62.80 | 60.00 | 37.85 | 56.97 | 42.95 | 34.22 | 48.89 |
| LLaVA-KD (ICCV 2025) | 49.75 | 63.80 | 62.59 | 39.45 | 59.27 | 43.40 | 34.28 | 50.36 |
| CompoDistill (ICLR 2026) | 50.92 | 63.40 | 64.54 | 39.30 | 60.18 | 45.19 | 35.49 | 51.29 |
| Align-TI (2026) | 50.58 | 62.80 | 62.75 | 39.15 | 58.30 | 42.95 | 35.38 | 50.27 |
| **Masking-KD-4B (8B $\to$ 4B)** | **52.58** | **66.50** | **71.03** | **51.00** | **62.66** | **52.35** | **40.52** | **56.66** |
| **~2B 模型** | | | | | | | | |
| Qwen3-VL-2B-Thinking (原始学生) | 26.29 | 43.10 | 25.17 | 13.00 | 28.21 | 18.57 | 14.51 | 24.12 |
| Naïve 响应蒸馏 (8B $\to$ 2B) | 35.94 | 54.50 | 51.38 | 26.10 | 48.67 | 28.64 | 22.60 | 38.26 |
| CompoDistill (8B $\to$ 2B) | 38.94 | 57.50 | 57.07 | 28.30 | 49.50 | 34.80 | 24.51 | 41.52 |
| **Masking-KD-2B (8B $\to$ 2B)** | **40.93** | **59.20** | **63.79** | **37.20** | **57.89** | **41.61** | **30.75** | **47.34** |

### 消融实验
在 8B 教师向 2B 学生的知识蒸馏设置下，针对各核心机制进行系统消融：

| 配置 / 变体 | Geo3k | MathVista | We-Math | MMK12 | MathVerse | LogicVista | MMMU-Pro | 平均 (Avg.) | 说明 |
|-------------|-------|-----------|---------|-------|-----------|------------|----------|-------------|------|
| Naïve 响应蒸馏 | 35.94 | 54.50 | 51.38 | 26.10 | 48.67 | 28.64 | 22.60 | 38.26 | 基线因果掩码蒸馏 |
| + Token级显著前缀掩码 (固定 $\rho$) | 40.03 | 57.50 | 62.46 | 35.70 | 57.75 | 38.70 | 29.23 | 45.91 | 显著前缀屏蔽带来 +7.65 跃升 |
| + 自适应预算调度 (完整 Masking-KD) | **40.93** | **59.20** | **63.79** | **37.20** | **57.89** | **41.61** | **30.75** | **47.34** | 动态平衡难度进一步提升 +1.43 |
| 掩码区域消融：掩盖视觉 tokens | 31.80 | 53.20 | 49.10 | 24.50 | 47.10 | 28.00 | 21.05 | 37.39 | 削弱视觉反而不如基线 |
| 掩码区域消融：掩盖问题 tokens | 25.10 | 45.80 | 41.50 | 18.20 | 39.50 | 26.40 | 18.80 | 31.31 | 破坏问题语义导致性能崩塌 |
| 前缀选择：随机前缀掩码 | 38.20 | 55.40 | 56.10 | 30.20 | 52.40 | 34.10 | 26.80 | 42.71 | 随机破坏无法切断核心捷径 |
| 前缀选择：低注意力前缀掩码 | 35.10 | 53.60 | 50.20 | 25.30 | 47.80 | 27.50 | 22.10 | 37.29 | 掩盖非核心词导致注意力更集中捷径 |
| 包含紧邻上一 token 掩码 | 41.43 | 57.70 | 54.89 | 26.35 | 51.06 | 30.43 | 24.51 | 40.91 | 丧失局部语境导致损失爆炸与性能退化 |

### 关键发现
- **显著超越更大尺寸未经蒸馏的基座模型**：经过 Masking-KD 蒸馏后的 4B 模型平均准确率达到 56.66%，直接超越了其未蒸馏的 8B 教师基座模型（53.65%）；更惊人的是，紧凑的 2B 模型经过蒸馏后达到 47.34%，显著优于未经蒸馏的 4B 基座（44.11%），实现了显著的模型压缩与效能跨越。
- **视觉遗忘现象得到实质性逆转**：注意力跟踪分析显示，未经蒸馏的基座模型在思维链长度达到 1000+ tokens 时，图像注意力占比由初始的 ~15% 迅速跌落至 2% 以下；采用 CompoDistill 等直接对齐视觉注意力图的方法只能延缓至 4% 左右；而 Masking-KD 强迫学生模型在全程始终维持 8%~10% 的高图像注意力密度，视觉注意力图更精确地聚焦于题目核心几何图形与数据表格单元格上。
- **自蒸馏表现亮眼**：在没有更强外部教师的情况下，Masking-KD 对 8B、4B、2B 模型进行自蒸馏分别获得了 +4.41%、+11.90% 和 +8.83% 的全基准平均增益，显著超越了当前 SOTA 的 LLM 自蒸馏方法 OPSD，证实了通过“掩盖文本逼出视觉潜能”作为自监督机制的普适有效性。

## 亮点与洞察
- **反其道而行之的“以藏促见”直觉**：不同于以往方法绞尽脑汁将教师的注意力权重强行“喂”给学生，本文认识到学生不是学不会看图，而是被眼前触手可及的文本捷径“宠坏”了；通过故意屏蔽最关键的文字线索，自然激发了模型转向视觉源寻求救赎的主观能动性。
- **巧妙的自适应预算与稳定性设计**：将反向 KL 散度巧妙复用为难度探针，实现容易 token 强掩盖、困难 token 弱掩盖；同时严格保护紧邻上一 token 免受屏蔽，既打破了长程推理捷径，又守护了自回归语言模型的局部连续性底线。
- **极强的任务迁移潜力**：该机制不仅适用于 VLM 的思维链蒸馏，完全可以推广至长文档问答（通过掩盖前文段落倒逼模型关注附录表格/跨页证据）以及具身智能体轨迹规划（掩盖动作历史强迫智能体关注当前多视角传感器输入）。

## 局限与展望
- **训练端显存与耗时开销偏高**：虽然模型参数未增加，但辅助前向以及在长文本轨迹上提取并维护 $N \times N$ 的响应间注意力矩阵增加了额外的显存占用与计算开销，每步训练耗时约为常规朴素蒸馏的 2 倍（157.9s vs 75.8s/512样本）。
- **多轮交互与工具调用泛化待验**：当前研究主要针对单轮包含长思维链的图文推理样本展开，若推广至包含代码解释器执行结果等多模态 Agent 环境，执行反馈文本是否应当被掩码仍需重新界定。
- **未来的优化路径**：探索轻量化的前缀显著性近似算法（例如利用注意力头剪枝或稀疏采样代替全层全局注意力求和），并研究该机制与在线强化学习（如 PPO/GRPO）中探索阶段动作掩码的结合可能性。

## 相关工作与启发
- **vs CompoDistill / LLaVA-KD**: 既有 VLM 蒸馏方法通过显式对齐视觉注意力图或 visual projector 来传递图像特征，但这只是被动让学生“模仿教师的视觉表征”，在长链条推导中仍会发生严重的文本捷径依赖；Masking-KD 则是机制诱导型，通过剥夺文本前缀主动倒逼学生自己学会看图，在不额外蒸馏中间视觉特征的前提下取得了全面领先。
- **vs OPSD / SDRT (自蒸馏方法)**: OPSD 与 SDRT 通常需要额外的复杂 prompt 工程或多条采样轨迹来构建具有差异度的自我反馈信号；Masking-KD 仅需单次前向配合掩码修改即可完成自教师信号构建，流程极简且兼顾多模态特性。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 颠覆了常规特征强行对齐的蒸馏思维，从注意力捷径切断与信息补偿机制切入，立意深刻且切中思考型 VLM 的要害。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 7 大代表性推理基准，完成了 8B/4B/2B 完整配置的跨尺寸蒸馏与自蒸馏验证，并提供了细致的统计显著性与注意力动态分析。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑层层推进，问题陈述、机制推导与实验论证严谨闭环。
- 价值: ⭐⭐⭐⭐⭐ 为轻量化多模态长思维链模型的工业级落地开辟了高效低成本的蒸馏新路径。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] See Further, Think Deeper: Advancing VLM's Reasoning Ability with Low-level Visual Cues and Reflection](../../CVPR2026/vlm_reasoning/see_further_think_deeper_advancing_vlms_reasoning_ability_with_low-level_visual_.md)
- [\[NeurIPS 2026\] UniVR: Thinking in Visual Space for Unified Visual Reasoning](https://papernotes.org/NeurIPS2026/vlm_reasoning/univr_thinking_in_visual_space_for_unified_visual_reaso/)
- [\[NeurIPS 2026\] On the Faithfulness of Visual Thinking: Measurement and Enhancement](on_the_faithfulness_of_visual_thinking_measurement_and_enhancement.md)
- [\[NeurIPS 2026\] Does Seeing More Mean Knowing More? Mono-Anchored Advantage Normalization for Multi-Source Visual Reasoning](https://papernotes.org/NeurIPS2026/vlm_reasoning/does_seeing_more_mean_knowing_more_mono_anchored_advantage_normalization_for_mul/)
- [\[NeurIPS 2026\] VISD: Enhancing Video Reasoning via Structured Self-Distillation](visd_enhancing_video_reasoning_via_structured_self-distillation.md)

</div>

<!-- RELATED:END -->
