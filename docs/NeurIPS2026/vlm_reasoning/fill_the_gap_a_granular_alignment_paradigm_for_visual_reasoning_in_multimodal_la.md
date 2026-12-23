---
title: >-
  [论文解读] Fill the GAP: A Granular Alignment Paradigm for Visual Reasoning in Multimodal Large Language Models
description: >-
  [NeurIPS 2026][VLM Reasoning][多模态大模型] 针对预归一化多模态大模型输出隐状态与输入视觉嵌入之间数倍至数百倍的模长失配及子空间漂移问题，提出粒度对齐范式 GAP，通过主成分投影头、辅助视觉信号上下文监督与难度感知选择性分配，实现了端内自回归连续视觉隐式推理性能的稳健增益。
tags:
  - "NeurIPS 2026"
  - "VLM Reasoning"
  - "多模态大模型"
  - "视觉隐式推理"
  - "特征空间对齐"
  - "PCA投影"
  - "难例感知监督"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/vlm_reasoning/fill_the_gap_a_granular_alignment_paradigm_for_visual_reasoning_in_multimodal_la/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/vlm_reasoning/fill_the_gap_a_granular_alignment_paradigm_for_visual_reasoning_in_multimodal_la/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Fill the GAP: A Granular Alignment Paradigm for Visual Reasoning in Multimodal Large Language Models

**会议**: NeurIPS 2026  
**arXiv**: [2605.12374](https://arxiv.org/abs/2605.12374)  
**OpenReview**: [https://openreview.net/forum?id=sITfxatJtF](https://openreview.net/forum?id=sITfxatJtF)  
**领域**: VLM Reasoning  
**关键词**: 多模态大模型, 视觉隐式推理, 特征空间对齐, PCA投影, 难例感知监督  
**网页版**: [https://papernotes.org/NeurIPS2026/vlm_reasoning/fill_the_gap_a_granular_alignment_paradigm_for_visual_reasoning_in_multimodal_la/](https://papernotes.org/NeurIPS2026/vlm_reasoning/fill_the_gap_a_granular_alignment_paradigm_for_visual_reasoning_in_multimodal_la/)  

## 一句话总结
针对预归一化多模态大模型输出隐状态与输入视觉嵌入之间数倍至数百倍的模长失配及子空间漂移问题，提出粒度对齐范式 GAP，通过主成分投影头、辅助视觉信号上下文监督与难度感知选择性分配，实现了端内自回归连续视觉隐式推理性能的稳健增益。

## 研究背景与动机
多模态大语言模型（MLLMs）在图表分析、高分辨率细粒度感知和几何视觉推理等复杂任务中，经常因为中间视觉证据的缺失或错误定位而导致最终推理崩溃。常规补全视觉证据的方式多依赖外部工具，如图像裁剪模块、网络搜索或外部文生图扩散模型生成辅助视角。然而，工具增强流水线不可避免地引入了额外的接口延迟、系统复杂性以及不可微的分离式调用开销，不同任务间工具策略的泛化性也极其脆弱；若直接构建端到端的生成与理解统一大模型，又面临训练成本高昂且额外视觉 token 数量爆炸的负担。

在此背景下，连续视觉隐式推理（Visual Latent Reasoning）被视为极具吸引力的轻量化方案：模型无需调用外部图像生成器，直接在自回归推理序列中吐出连续 latent tokens 来隐式承载中间辅助视觉证据。然而，现有工作普遍采用“输出隐状态直接作为后续输入”（output-as-input）的反馈闭环，导致实验增益非常脆弱不稳定，甚至在后训练阶段出现隐式通道完全失效或破坏多步推理能力的现象。

深入探究这一退化的根源，问题出在主流现代预归一化（pre-norm）架构的特征空间内在失配上：随着网络层数加深，未归一化的残差流方差与范数呈累加增长趋势。在基于 Qwen2.5-VL-7B 的先进隐式推理模型 Monet-7B 中，尽管骨干最后带有原生 RMSNorm，其最终层文本隐藏状态的模长仍比输入文本嵌入大 546 倍，视觉隐藏状态模长也比输入视觉嵌入大约 8.7 倍。当直接把这些位于高模长、输出侧分布的向量强行塞入经过校准的输入嵌入端时，模型被输入了未曾适应过的分布扰动，直接摧毁了循环反馈的稳定性。**核心 idea：构建跨特征、数据与模型三级的粒度对齐范式（GAP），在特征层通过轻量 PCA 对齐头将归一化输出映射回归视觉输入的经验主子空间与模长范围，在数据层引入可追踪的辅助图像上下文监督，在模型层依托基础模型能力评估选择性施加隐式监督。**

## 方法详解

### 整体框架
GAP 的设计目标是将连续视觉隐式证据生成无缝嵌入在单个 MLLM 的自回归序列计算中，并彻底消除 output-as-input 机制带来的分布失调。模型在自回归生成时，普通文本 token 依然走标准语言模型预测头（LM Head），而一旦遇到用于显式承载辅助视觉思维的 `<latent>` 片段，模型最后一层的隐藏状态将经过专门的对齐通道：先经过骨干原生的末层 RMSNorm 稳定输出尺度，再由轻量对齐头预测低维主成分系数，最后经由离线在真实辅助图像视觉特征上估计得到的 PCA 基底与经验均值重建出输入兼容的连续视觉嵌入，作为下一个 token 的输入自回归送回骨干网络。

整个计算在时间步和空间粒度上完全解耦，既无需引入外部工具，也无需占用高昂的完整图像生成开销。下图展示了 GAP 在多模态推理序列中的两级路径流动与三大关键对齐机制的协同关系：

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入查询：查询图像 + 文本问题"] --> B["难度感知隐式监督<br/>评估基模型通过率并筛选难例"]
    B -->|基模型易解| C["常规文本自回归链<br/>仅标准语言模型损失"]
    B -->|基模型难解| D["上下文辅助视觉监督<br/>思维链规划辅助图像与描述标注"]
    D --> E["前向传播计算隐状态<br/>末层 RMSNorm 输出"]
    E --> F["PCA 对齐隐式头<br/>映射至低维经验系数并仿射重建"]
    F -->|兼容视觉嵌入| G["自回归连续反馈<br/>送入后续步作为输入嵌入"]
    G --> H["最终答案生成"]
```

### 关键设计

**1. PCA 对齐隐式头：解决预归一化残差流与输入视觉嵌入的特征空间与模长失配**

针对前向残差积累导致的输出隐藏状态模长膨胀（视觉隐状态比输入视觉嵌入大 8.7 倍，模长量级达 441.4 对比 50.5）以及输出表征与输入空间子空间不重合的痛点，GAP 坚决摒弃直接把最后一层隐状态 $\mathbf{h}_t^{(L)}$ 赋给下一时刻输入 $\hat{\mathbf{v}}_t$ 的粗暴做法。直接训练全维度 $\mathbb{R}^d \to \mathbb{R}^d$ 的 MLP 隐式头不仅参数量高达约 $25.6\text{M}$（以 $d=3584$ 计），极易过拟合有限的监督样本，而且难以保证生成的向量恰好落入视觉编码器所确立的紧致流形内。

GAP 选用冻结视觉编码器在辅助图像上抽取的真实视觉嵌入集合 $\{\mathbf{v}_i\}$，离线计算其经验均值向量 $\boldsymbol{\mu} \in \mathbb{R}^d$ 与协方差矩阵 $\boldsymbol{\Sigma}$，取解释方差达 95% 的前 $k=629$ 个特征向量构成正交基矩阵 $\mathbf{P}_k \in \mathbb{R}^{d \times k}$。在推理生成第 $t$ 个 latent token 时，先将末层状态经过模型原生最终归一化得到 $\bar{\mathbf{h}}_t = \text{RMSNorm}(\mathbf{h}_t^{(L)})$，隐式头 $\mathcal{F}_\theta$（以 $\mathbf{P}_k^\top$ 权重初值结合轻量 SwiGLU 适配层构成）仅需预测 $k$ 维的主成分系数 $\mathbf{c}_t \in \mathbb{R}^k$。随后通过确定的仿射反变换重构出与输入视觉分布完全同构的输入嵌入向量：

$$\hat{\mathbf{v}}_t = \mathbf{P}_k \mathbf{c}_t + \boldsymbol{\mu}$$

该重构嵌入在保留 95% 视觉几何方差的前提下，将隐式生成的自由度严格约束在真实视觉输入的经验子空间中，从几何与模长两方面把重构向量的范数无缝拉回至约 50.5 的正常输入范围，彻底消除了反馈循环中的分布冲击。

**2. 上下文辅助视觉监督：构建具备可观测语义落地的自洽隐式数据**

隐式表征学习最致命的隐患是“不可解释与漂移”——纯粹端到端优化连续向量往往使 latent token 退化为没有物理意义的填空槽位或无序扰动。为使模型发射的连续向量真正承载所欠缺的关键视觉线索，GAP 设计了可审阅的数据级上下文对齐规范，通过离线视觉生成器（Nano Banana 2.0）针对输入问题生成补全几何结构、局部细节或遮挡补充的中间辅助图像，并由强教师模型（Qwen3-VL-235B-Thinking）生成包含 `<think>`、`<latent>`、`<parser>` 及 `<answer>` 的结构化推理轨迹。

在训练时，辅助图像的真实输入绝不喂给学生模型的视觉骨干，而是提取其冻结 ViT 特征序列作为隐式输出的回归目标 $\mathbf{v}_t$；同时，教师生成的 `<parser>` 文本块用自然语言详尽描述该辅助图像所揭示的几何关系或物体数（例如在砌墙漏砖问题中精确记录 6 处空缺砖块编号）。这使得模型在优化阶段受到多任务约束，联合语言建模与隐式对齐损失：

$$\mathcal{L}_{\text{latent}} = \frac{1}{|\mathcal{T}|} \sum_{t \in \mathcal{T}} \left\| \mathbf{P}_k \mathcal{F}_\theta(\bar{\mathbf{h}}_t) + \boldsymbol{\mu} - \mathbf{v}_t \right\|_2^2$$

通过将冻结 ViT 目标在子空间内的重构误差和描述文本紧密绑定，迫使模型学会通过生成 latent 向量来重构具体、明确的视觉线索。

**3. 难度感知隐式分配：防止简单样本在隐式推理中遭受分布污染与退化**

对于基础模型本身即可轻松解决的感知与常识问题，强行插入连续 latent token 和辅助视觉推理往往会打乱原有高效的文本推理链路，引入多余的噪声，导致基础能力出现灾难性遗忘。GAP 提出在模型层实施难例感知分配策略，在构建监督数据阶段，首先使用基座模型 Qwen2.5-VL-7B 对每个训练样本重复进行 $N=8$ 次独立采样推理，统计其实证准确率 $\hat{a}$。

依据设定的过滤门限 $\tau=0$，建立条件分配函数：

$$\text{DA}(q) = \begin{cases} \text{text-only}, & \text{if } \hat{a} > \tau \\ \text{latent}, & \text{if } \hat{a} \le \tau \end{cases}$$

当 $\hat{a} > 0$ 时，表明该问题在基座模型的固有能力范围之内，数据加载器自动剥离所有 `<latent>` 片段与辅助图像目标，仅保留常规文本问答以强化基础语言与感知先验；只有当基座模型在 8 次采样中全部答错（$\hat{a} = 0$）的极难案例，才保留完整的连续隐式监督轨迹。该策略使有限的隐式通道容量完全倾注于弥补纯文本推理的视觉认知盲区，有效保护了基座通用能力。

### 一个完整示例
以 MathVista 中一道典型的平行四边形几何推理题为例：题目给出平行四边形 $ABCD$，射线 $CE$ 平分 $\angle BCD$ 且交 $AD$ 边于点 $E$，已知 $DE = 3.0$，求解边 $AB$ 的长度。
1. **基座失败轨迹**：基座模型仅依据文字符号检索到了角平分线分线段成比例定理，但在脑海中错误匹配了图形拓扑，写下 $DE/AE = CD/AB$ 并代入 $AE = AD - DE = x - 3$，最终算出荒谬的 $AB = 6$，落入选项陷阱。
2. **GAP 推理流向**：模型在经过 `<think>` 前半段剖析后，触发 `<latent>` 生成序列，PCA 对齐头自回归生成连续向量。该向量经基底 $\mathbf{P}_k$ 映射出的视觉嵌入对应于辅助图中“对 $\triangle DEC$ 的内角关系与等腰三角形高亮”的视觉信号；随后的 `<parser>` 捕捉到了这一视觉线索，立刻意识到 $\angle DEC = \angle ECB$（内错角相等），结合角平分线条件得出 $\angle DEC = \angle DCE$，从而推导出 $\triangle DEC$ 为等腰三角形且 $DC = DE = 3.0$。由于平行四边形对边相等 $AB = CD$，模型顺畅推导出 $AB = 3.0$，精准选出正确答案。

### 损失函数 / 训练策略
GAP 的整体优化目标包含自回归语言建模损失与隐式重构损失两大部分：

$$\mathcal{L} = \mathcal{L}_{\text{LM}} + \lambda_{\text{latent}} \mathcal{L}_{\text{latent}}$$

其中 $\lambda_{\text{latent}} = 1.0$。采用 AdamW 优化器，基础骨干学习率与隐式头学习率均设为 $1 \times 10^{-5}$，权重衰减 0.01，配合余弦退火和 0.03 的 warmup 比例。全模型在 49K 精选多模态数据集（包含 49,309 条样本）上训练 2 个 epoch，全局批次大小为 128，采用 bf16 精度、FlashAttention-2 与梯度检查点。主要实验默认使用 36 个连续 latent tokens（排列为 $6 \times 6$ 的空间网格）。

## 实验关键数据

### 主实验
在细粒度感知基准（HRBench4K、MMStar、MME-RealWorld-Lite）和多模态推理基准（MathVista、WeMath）上，将 GAP 与基座模型、密集描述控制组（Dense Cap）及当前 SOTA 隐式推理模型（Monet-7B、LVR）进行系统对比。各模型在 7B 参数规模下的表现如下表所示：

| 方法 | HRBench4K (Ovr.) | MMStar (Ovr.) | MME-RW-Lite (Ovr.) | Avg-P (感知均值) | MathVista | WeMath (S) | WeMath (L) | Avg-R (推理均值) |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL 7B (基座) | 68.12 | 60.46 | 44.39 | 57.66 | 68.50 | 36.29 | 53.06 | 52.62 |
| Dense Cap SFT | 69.88 | 60.50 | 47.73 | 59.40 | 67.70 | 28.60 | 45.43 | 47.24 |
| Monet-7B | 70.75 | 60.80 | 47.20 | 59.58 | 61.30 | 32.67 | 50.00 | 47.99 |
| LVR | 70.75 | 62.07 | 49.45 | 60.75 | 67.00 | 26.95 | 49.05 | 47.66 |
| Ours-LH (基础隐式头) | 70.63 | 61.20 | 45.25 | 59.03 | 68.60 | 30.00 | 48.86 | 49.15 |
| Ours-LH+DA (无 PCA) | 71.50 | 61.80 | 45.75 | 59.68 | 68.90 | 31.26 | 50.00 | 50.05 |
| Ours-LH+PCA (无 DA) | 72.25 | 62.10 | 46.85 | 60.40 | 70.20 | 35.24 | 52.00 | 52.48 |
| **Ours-GAP (LH+PCA+DA)** | **73.25** | **63.40** | **47.31** | **61.32** | **71.00** | **36.33** | **54.57** | **53.97** |

### 消融实验

**1. PCA 保留方差与分量数目消融（在难例感知监督下评测）**

| 配置 | 保留方差 | 分量数 ($k$) | 相对重构误差 ($\text{RelMSE}$) | HRBench4K | MMStar | MathVista | Avg-3 | 相对基座提升 ($\Delta$) |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL 7B | – | – | – | 68.12 | 60.46 | 68.50 | 65.69 | 0.00 |
| LH+DA (无压缩全维度) | 1.00 | 3584 | – | 71.50 | 61.80 | 68.90 | 67.40 | +1.71 |
| PCA-0.85+DA | 0.85 | 265 | 0.1494 | 71.00 | 62.60 | 69.30 | 67.63 | +1.94 |
| PCA-0.90+DA | 0.90 | 381 | 0.0999 | 71.38 | 61.60 | 70.10 | 67.69 | +2.00 |
| **GAP (PCA-0.95+DA)** | **0.95** | **629** | **0.0500** | **73.25** | **63.40** | **71.00** | **69.22** | **+3.53** |

**2. 推理阶段隐式内容干预实验（验证 continuous latent 是否承载有效视觉信息）**

| 干预配置 | 检查点来源 | Latents 数量 | 载荷内容 | HRBench4K | MathVista | Avg-2 | 相对基座提升 ($\Delta$) |
|---|---|---|---|---|---|---|---|
| Qwen2.5-VL 7B | Base | 0 | 无 | 68.12 | 68.50 | 68.31 | 0.00 |
| Dense Cap | Dense SFT | 0 | 无 | 69.88 | 67.70 | 68.79 | +0.48 |
| 零 Latent 评估 | GAP | 0 | 抑制生成 | 71.25 | 69.40 | 70.33 | +2.02 |
| 高斯噪声替换 | GAP | 36 | 高斯随机噪声 | 70.38 | 69.00 | 69.69 | +1.38 |
| **纯净预测 Latents** | **GAP** | **36** | **模型自回归预测** | **73.25** | **71.00** | **72.13** | **+3.82** |

### 关键发现
- 传统输出直连型隐式基线（如 Monet-7B、LVR）在感知任务上虽有提升，但在数学推理任务中出现大幅倒退（Monet-7B 在 MathVista 上从基座的 68.50 暴跌至 61.30，Avg-R 下滑近 5 个点），这坐实了未经模长校准与子空间约束的特征注入对复杂多步推理具有破坏性。
- 密集图像描述（Dense Cap SFT）虽能略微提升感知（Avg-P 升至 59.40），但在 WeMath 等长程链条推理上造成幻觉加剧（Avg-R 跌至 47.24），表明堆砌冗长的文本表面描述不能代替对中间几何/视觉结构的深层推理。
- 推理干预实验证实，生成的连续 latent 绝非仅作为占用上下文长度的“思考空槽位”（thinking tokens）：若强制用高斯噪声替换预测系数，Avg-2 迅速从 72.13 跌落至 69.69，甚至明显低于完全禁用隐式生成的零-latent 模式（70.33）。这证明了对齐后的隐式向量切实传递了关键的具象视觉特征。
- 连续 token 预算并非越多越好：测试从 4 到 144 个 tokens 的网格表现显示，36 个 tokens（$6 \times 6$）在多项任务均值上达到饱和峰值（69.22），更大的 64 或 144 tokens 在低分辨率几何和通用多模态任务上反而引发轻微过拟合与退化。

## 亮点与洞察
- 抓住了预归一化架构“残差累积与模长失配”这一隐蔽却致命的结构短板：仅需一个免训练的 EMA 模长缩放介入，即可使 Monet-7B 在 MathVista 上恢复 2.0 分；进而以数据驱动的 PCA 子空间约束代替粗暴的直连，以极小参数增量解决了特征空间漂移。
- 优雅地平衡了端内连续计算与可解释性：将离线生成辅助图的冻结特征作为伪标签，并配对 `<parser>` 文本记录设计意图，在保留端内无外挂工具低延时推理特性的同时，使隐藏状态的训练具备了严谨的可追踪性。
- “难例感知监督”机制展示了模型能力边界意识：避免对模型本就会做的题滥加隐式干预，既防范了简单任务能力的灾难性遗忘，又将隐式学习预算精确倾注在核心认知瓶颈上。

## 局限与展望
- 实验主要在 Qwen2.5-VL-7B 这一款先进的 pre-norm 骨干上完成验证，对于 post-norm 或其他具有不同残差流连接机制的多模态骨干，该特征失配的具体表现形式与泛化规律仍需进一步考察。
- 难例划分门限 $\tau=0$ 相对启发式，未能实现根据不同任务难度的动态软加权分流。
- 训练数据依赖离线工具（Nano Banana 2.0 与 Qwen3-VL-235B）合成中间辅助图，限制了其在难以生成可靠中间视角的开放复杂场景中的自动化扩展。

## 相关工作与启发
- **vs Monet-7B / LVR**: 同样探索在 MLLM 端内生成连续 visual latent 辅助思考，但 Monet 与 LVR 均直接将末层隐状态作为下一时刻输入，引发预归一化模型严重的模长与子空间失配，在数学推理上严重掉点；GAP 引入 PCA 经验子空间投影和难例选择性分配，实现了感知与推理的双向增益。
- **vs ZoomEye / Render-of-Thought**: 外部工具或显式图像渲染方法需要调用额外图像裁剪 API 或扩散生成器，系统链路长且延时极高；GAP 将视觉证据内化为连续自回归 token 流，推理完全发生在单个模型内部，计算开销显著更轻。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 敏锐切入 pre-norm MLLM 在 latent reasoning 中的模长与特征失配症结，提出的 PCA 对齐与难例感知分配体系逻辑完备。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 5 大基准评测、分量方差消融、难例分配对比、token 预算扫描与白盒噪声干预实验，说服力极强。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑层层推进，从诊断性分析直接引申至方法机制设计，数据自洽，表述紧凑规范。
- 价值: ⭐⭐⭐⭐☆ 为端内自回归连续视觉推理开辟了兼顾可解释性与特征相容性的规范范式，对推动原生统一多模态思考模型落地具有很高实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2026\] VisWordBench: Bridging the Gap in Cross-modal Reasoning for Multimodal Large Language Models](https://papernotes.org/ECCV2026/vlm_reasoning/viswordbench_bridging_the_gap_in_cross-modal_reasoning_for_multimodal_large_lang/)
- [\[NeurIPS 2026\] Seeing Together: Multi-Robot Cooperative Egocentric Spatial Reasoning with Multimodal Large Language Models](seeing_together_multi-robot_cooperative_egocentric_spatial_reasoning_with_multim.md)
- [\[CVPR 2026\] Grounded Chain-of-Thought for Multimodal Large Language Models](../../CVPR2026/vlm_reasoning/grounded_chain-of-thought_for_multimodal_large_language_models.md)
- [\[NeurIPS 2026\] AgroOmni: A Large-Scale Multi-View Agricultural Dataset for Cross-Scale Multimodal Reasoning](https://papernotes.org/NeurIPS2026/vlm_reasoning/agroomni_a_large-scale_multi-view_agricultural_dataset_for_cross-scale_multimoda/)
- [\[ICLR 2026\] LENS: Multi-level Evaluation of Multimodal Reasoning with Large Language Models](../../ICLR2026/vlm_reasoning/lens_multi-level_evaluation_of_multimodal_reasoning_with_large_language_models.md)

</div>

<!-- RELATED:END -->
