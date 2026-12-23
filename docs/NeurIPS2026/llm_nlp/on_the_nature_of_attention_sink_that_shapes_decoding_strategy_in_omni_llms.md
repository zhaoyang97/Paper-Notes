---
title: >-
  [论文解读] On the Nature of Attention Sink that Shapes Decoding Strategy in Omni-LLMs
description: >-
  [NeurIPS 2026][LLM 其他][全模态大模型] 本文首次系统性分析了全模态大语言模型（Omni-LLM）中注意力汇聚（Attention Sink）的表征本质，揭示了 Sink 值向量充当全局共享偏置的核心机制，并提出了免训练、无需额外前向推理且兼容 FlashAttention 的即插即用解码调制方法 OutRo。
tags:
  - "NeurIPS 2026"
  - "LLM 其他"
  - "全模态大模型"
  - "注意力汇聚"
  - "解码策略"
  - "门控旋转"
  - "掩码松弛"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_nlp/on_the_nature_of_attention_sink_that_shapes_decoding_strategy_in_omni_llms/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_nlp/on_the_nature_of_attention_sink_that_shapes_decoding_strategy_in_omni_llms/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# On the Nature of Attention Sink that Shapes Decoding Strategy in Omni-LLMs

**会议**: NeurIPS 2026  
**arXiv**: [2603.14337](https://arxiv.org/abs/2603.14337)  
**代码**: [https://github.com/kaistmm/Outro](https://github.com/kaistmm/Outro)  
**领域**: LLM 其他  
**关键词**: 全模态大模型, 注意力汇聚, 解码策略, 门控旋转, 掩码松弛  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_nlp/on_the_nature_of_attention_sink_that_shapes_decoding_strategy_in_omni_llms/](https://papernotes.org/NeurIPS2026/llm_nlp/on_the_nature_of_attention_sink_that_shapes_decoding_strategy_in_omni_llms/)  

## 一句话总结
本文首次系统性分析了全模态大语言模型（Omni-LLM）中注意力汇聚（Attention Sink）的表征本质，揭示了 Sink 值向量充当全局共享偏置的核心机制，并提出了免训练、无需额外前向推理且兼容 FlashAttention 的即插即用解码调制方法 OutRo。

## 研究背景与动机
全模态大语言模型（Omni-LLMs，如 Qwen2.5-Omni、SALMONN2+）能够端到端联合处理视频、音频与文本输入。然而在多模态理解与复杂推理场景中，视频帧与音频片段产生的海量多模态 token 往往占据序列长度的绝大部分，注意力如何在庞大的跨模态上下文间流动直接决定了模型的推理行为与跨模态对齐质量。在注意力机制的研究中，注意力汇聚（Attention Sink）现象备受关注——即模型会自发将极高比例的注意力质量分配给语义上近乎空白的特定 token（如序列起始符 `<BOS>` 或标点）。

对于 Attention Sink 的存在机制与作用，现有研究长期存在两派截然对立的观点：一种观点认为 Sink token 仅是 Softmax 归一化特性下的结构性产物，其值向量范数极小，重度关注 Sink 的注意力头被判定为“沉睡/冗余头（dormant/redundant heads）”，学术界由此开发了一系列头剪枝或注意力重分配策略；另一种观点则认为 Sink 汇聚了全局结构化表征。在输入包含复杂多模态交叉的 Omni-LLM 场景中，究竟哪种判断成立？现有视觉语言模型（VLM）和纯文本模型（LLM）的 Sink 判定准则能否直接迁移？

深入探究表明，直接将 VLM 的异常维度准则 $\Phi_{\text{VLM}}$ 应用于 Omni-LLM 时会发生严重退化，深层大量语义关键 token 被误判为 Sink；而逐头剪枝实验更表明，剪除高 Sink 注意力头既可能提升也可能剧烈劣化多模态性能。解构多模态注意力输出可知，几乎所有 token 都强烈关注 Sink，使得 Sink 值向量本质上成为注入到所有 token 输出中的“共享偏置项（shared bias）”。**本文的核心 idea 是：Omni-LLM 中的 Attention Sink 并非无用的冗余头，而是提供全局表征对齐的共享偏置向量；通过自适应门控旋转非 Sink token 的头输出以对齐该偏置方向，并在浅层单次松弛 Sink token 的因果掩码以强化上下文聚合，可以在免训练且仅产生 1.1× 解码延迟的极轻量开销下显著提升多模态推理能力。**

## 方法详解

### 整体框架
OutRo 是一种专为 Omni-LLM 设计的无需参数微调、无需额外前向传播、且无需显式读取或修改全局注意力矩阵的推理期解码调制框架。模型在逐层自回归解码过程中，首先依据 LLM 极大激活准则 $\Phi_{\text{LLM}}$ 精准定位结构性 Sink token 索引集合 $\mathcal{S}^{(\ell)}$，并提取其在各注意力头上的平均值向量 $\bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)}$ 作为全局偏置方向。

整个流程由两个协同机制构成：对于所有非 Sink 序列位置，OutRo 计算注意力头输出与 Sink 值向量的方向对齐程度，通过轻量级 ReLU-tanh 门控机制自适应地将头输出朝全局偏置方向旋转并保持输出范数不变；对于 Sink 位置，OutRo 仅在网络的特征结构化转折浅层（约总层数的 1/7 深度）单次解除因果注意力掩码（causal mask relaxation），使 Sink 查询能够双向聚合完整多模态上下文，从而锐化该全局共享偏置。由于所有操作均直接在注意力头输出张量级别执行，OutRo 完全兼容 FlashAttention 等现代底层加速核。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多模态输入序列<br/>视频/音频/文本 Tokens"] --> B["逐层多头自注意力计算<br/>MHA 产生各头输出 O_h"]
    B --> C["注意力汇聚判别与偏置提取<br/>基于 Φ_LLM 识别 Sink 索引并计算均值向量 v_bar"]
    C --> D{"当前处理位置判别"}
    D -->|非 Sink 位置 ns| E["ReLU-tanh 门控头输出旋转<br/>计算余弦对齐度并自适应旋转投影"]
    D -->|Sink 位置且层深 ℓ_enh| F["单次因果掩码松弛增强<br/>Sink Query 双向聚合全局上下文"]
    E --> G["模态注意力自适应再平衡<br/>释放 Sink 冗余注意力补足被忽视模态"]
    F --> G
    G --> H["跨头拼接与线性投影 W_O<br/>生成最终隐层状态送入 FFN"]
```

### 关键设计

**1. 基于极大激活准则的 Sink 稳健识别与偏置向量提取**

在全模态输入场景下，必须在特征维度上正确剥离伪 Sink 现象。直接使用视觉语言模型常见的固定异常维度准则 $\Phi_{\text{VLM}}$（基于固定离群特征维 $D_{\text{sink}}$ 与相对均方根阈值 $\tau$）会在深层引发判定崩溃：随着网络深度增加，超过 20%~30% 甚至绝大部分 token（包括直升机、运动球体等强语义目标）都会被误判为 Sink。消融实验显示，对 $\Phi_{\text{VLM}}$ 判定的 token 进行清零几乎不影响模型输出，证明其并未抓住真正的注意力汇聚本质。

OutRo 采用基于 LLM 极大激活特性的判别准则 $\Phi_{\text{LLM}}$。在隐藏层状态 $\mathbf{X}=\{\mathbf{x}_1,\dots,\mathbf{x}_N\}$ 中，仅当某 token 激活标量满足下式时才被归入 Sink 集合 $\mathcal{S}^{(\ell)}$：

$$\Phi_{\text{LLM}}(\mathbf{x}_i) = \max_{d\in\{1,\dots,D\}} |\mathbf{x}_i[d]| > \max\Big(100,\; 1000 \times \text{median}_{\mathbf{z}\in\mathbf{X}}(|\mathbf{z}|)\Big)$$

该准则在各层始终稳定且稀疏地锁定极少数（通常仅 1 个）结构性 token（如起始 token）。在确定 Sink 集合 $\mathcal{S}^{(\ell)}$ 后，各注意力头 $h$ 提取其对应的值向量集合并计算算术平均 $\bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)} = \frac{1}{|\mathcal{S}^{(\ell)}|}\sum_{s\in\mathcal{S}^{(\ell)}}\mathbf{v}_{h,s}^{(\ell)}$，作为该层该头的全局共享偏置基准。

**2. ReLU-tanh 门控机制引导的自适应头输出几何旋转**

在标准因果注意力中，由于非 Sink 位置对 Sink 赋予了极高的注意力权重，输出可分解为 Sink 累加项 $\sum_{j\in\mathcal{S}} A_{h,i,j}\mathbf{v}_{h,j}$ 与非 Sink 上下文累加项 $\sum_{j\notin\mathcal{S}} A_{h,i,j}\mathbf{v}_{h,j}$。这表明 Sink 值向量本就在隐式引导表征方向。与其让模型牺牲宝贵的注意力容量去重复关注无语义的 Sink token，不如直接在几何特征空间将注意力头输出朝该方向旋转。

为了避免显式读取注意力图（破坏 FlashAttention 算子融合），OutRo 利用头输出 $\mathbf{O}_{h,ns}$ 与均值值向量 $\bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)}$ 的余弦相似度作为 Sink 关注度的代用指标（Pearson 相关系数达 0.7）。随后设计了双重非线性门控函数 $g_{h,ns}$，通过 ReLU 过滤负相关投影，再通过平滑饱和的 Tanh 映射缩放对齐增益：

$$c_{h,ns} = \cos\Big(\mathbf{O}_{h,ns},\;\bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)}\Big),\qquad g_{h,ns} = \tanh\left(\frac{\operatorname{ReLU}(c_{h,ns})}{t}\right)$$

其中温度参数设为 $t=0.1$。利用该门控因子，将头输出沿着 Sink 值向量方向进行正交增益并重归一化，强制保留原始头输出范数：

$$\hat{\mathbf{O}}_{h,ns} = \mathbf{O}_{h,ns} + \gamma g_{h,ns} \frac{\mathbf{O}_{h,ns}\cdot\bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)}}{\|\bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)}\|^2} \bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)},\qquad \mathbf{O}^{\mathrm{rotated}}_{h,ns} = \frac{\|\mathbf{O}_{h,ns}\|}{\|\hat{\mathbf{O}}_{h,ns}\|} \hat{\mathbf{O}}_{h,ns}$$

这一操作直接赋予非 Sink token 充足的偏置导向，使得自注意力层不再需要为获取偏置而过度关注 Sink，从而把释放出来的注意力质量自适应重分配给之前关注不足的跨模态输入（如视频或音频信号）。

**3. 浅层结构化转折点的因果掩码松弛增强**

研究表明，虽然 Sink 值向量的方向在整个推理过程中高度稳定，但在自回归因果掩码限制下，位于序列首部的 Sink token 无法直接看见后续的多模态上下文，限制了其全局偏置矢量的表征锐度。然而若在所有层全部松弛因果掩码，不仅带来计算冗余，还会干扰深层高度抽象的任务推理。

多模态 Transformer 通常在模型总深度的前 1/7 区域完成初步跨模态对齐与模态结构化。OutRo 仅在转折层 $\ell_{\text{enh}}$（如 28 层的 Qwen2.5-Omni-7B 中选择第 4 层，36 层的 3B 模型与 SALMONN2+ 中选择第 5 层）单次打破因果约束：

$$\mathbf{A}^{\mathrm{relaxed}}_{h,s,:} = \operatorname{Softmax}\left(\frac{\mathbf{Q}_{h,s}\mathbf{K}_h^\top}{\sqrt{D_h}}\right),\qquad \mathbf{O}^{\mathrm{relaxed}}_{h,s} = \mathbf{A}^{\mathrm{relaxed}}_{h,s,:}\mathbf{V}_h$$

此时 Sink token 作为查询能够纵览全序列的音视频与指令信息，将其值向量更新为一个融合全局视听语境的高质量偏置向量。一旦在 $\ell_{\text{enh}}$ 完成这一单次强化，后续深层网络即可沿用这一更加精准的共享基准进行表征演化。

### 损失函数 / 训练策略
OutRo 纯粹属于推理期（inference-time）解码算法，整个流程不修改模型任何权重，无需梯度反向传播或训练损失函数，零训练代价。在推理阶段，仅引入超参数旋转强度 $\gamma \in [0.5, 4.0]$（在 Qwen2.5-Omni 上固定为 3.0，在 SALMONN2+ 与 Qwen3-VL 上为 0.5，在 VideoLLaMA3 上为 1.5），以及固定门控温度 $t=0.1$。掩码松弛层固定为网络深度的约 1/7，即插即用。

## 实验关键数据

### 主实验
论文在七大权威视频问答基准上全面评测了 OutRo，涵盖视听跨模态问答（OmniBench、AVUT、AVHBench、DailyOmni）与纯视觉长程推理（VideoHolmes、VideoMME Medium、ActivityNet-QA），基准模型涵盖主流 Omni-LLM 与纯视觉多模态大模型。

| 模型架构 | OmniBench (AV) | AVUT (AV) | AVHBench (AV幻觉) | DailyOmni (AV) | VideoHolmes (V) | VideoMME (V) | ActivityNet (V) |
|---|---|---|---|---|---|---|---|
| Qwen2.5-Omni-3B | 41.33 | 61.79 | 70.91 | 55.38 | 43.54 | 58.00 | 41.82 |
| + OutRo (本文) | **42.03** (+0.70) | **62.87** (+1.08) | **71.67** (+0.76) | **55.56** (+0.18) | 43.54 (+0.00) | **58.11** (+0.11) | **41.86** (+0.04) |
| Qwen2.5-Omni-7B | 47.37 | 65.79 | 71.60 | 54.14 | 47.46 | 62.44 | 43.59 |
| + OutRo (本文) | **48.25** (+0.88) | **66.57** (+0.78) | **73.78** (+2.18) | **54.64** (+0.50) | **47.63** (+0.17) | **62.96** (+0.52) | **44.01** (+0.42) |
| video-SALMONN2+-3B | 36.69 | 56.73 | 62.07 | 51.71 | 42.68 | 73.67 | 44.31 |
| + OutRo (本文) | **36.95** (+0.26) | **57.31** (+0.58) | **62.33** (+0.26) | **52.05** (+0.34) | **42.90** (+0.22) | **73.89** (+0.22) | **44.41** (+0.10) |

### 消融实验与机制分析

针对 Sink 关键维度消除（Zero-K）、掩码增强层选择、门控类型以及解码效率进行了深入分析：

| 实验配置 / 机制变体 | 评测数据集 (指标) | 结果表现 | 机制结论与说明 |
|---|---|---|---|
| Qwen2.5-Omni Baseline | AVHBench 准确率 | 70.91% | 基准贪婪解码性能 |
| 消除 Sink Key 最大维 Top-1 (Zero-K) | AVUT / DailyOmni 准确率 | 61.31% / 48.62% | 相比基准(65.79/54.14)剧烈劣化，证明 Sink Key 携带不可或缺的结构信息 |
| 旋转方向消融：随机 Token 向量 | AVHBench (3B) | 60.57%~61.75% | 相比基准(64.39)严重失真，证实仅 Sink 向量具备全局有效偏置属性 |
| 旋转方向消融：注意力头均值向量 | AVHBench (3B) | 55.22% | 相比基准大幅下跌近 9 个点，证明粗暴均值无法替代 Sink 偏置 |
| 门控消融：无门控 Uniform 旋转 | AVHBench | 71.33% | 优于基准但弱于自适应非线性门控 |
| 门控消融：多项式门控 (Cubic) | AVHBench | 70.67% | 产生负向扰动，表现不及基准 |
| 门控消融：Tanh 自适应门控 (OutRo) | AVHBench | **71.44%** | Tanh 平滑饱和特性提供了最佳调控灵敏度 |
| 掩码松弛层消融：过早干预 (L3) | AVHBench | 70.67% | 浅层特征尚未形成结构化，松弛破坏局部语义 |
| 掩码松弛层消融：全层重复增强 | AVHBench | 71.08% | 重复松弛引入表征冗余，收益反而收缩 |
| 掩码松弛层消融：第 5 层单次增强 (L5 Once) | AVHBench | **71.25%** | 位于模态初级对齐过渡区，单次增强效果达到峰值 |

在解码开销方面，对比需要多次前向采样的对比解码（如 AVCD、VCD）以及需要重算/修改显式注意力图的方法（如 VAR）：

| 解码方法 | 额外前向传播轮次 | 显存占用 (GiB) | 解码延迟 (sec/token) | 相对基准耗时 |
|---|---|---|---|---|
| Flash-Attention (基线) | 0 | 11.48 | 0.98 | 1.00× |
| OutRo (本文) | 0 | 11.48 | 1.09 | **1.11×** |
| VCD (视觉对比解码) | 1 (双路前向) | 13.54 | 1.98 | 2.02× |
| Eager Attention | 0 | 17.87 | 2.00 | 2.04× |
| VAR (视觉 Sink 重分配) | 0 (依赖显式图修改) | 19.02 | 2.71 | 2.77× |
| AVCD (视听对比解码) | 3 (最多四路前向) | 27.65 | 7.88 | 8.04× |

### 关键发现
- **Sink 注意力高并不等于头冗余**：逐头剪枝表明，注意力高度集中在 Sink 的各个头上，剪除后有的性能提升（如 L15H3 提升 +1.36%），有的则大幅崩溃（如 L24H10 下降 -3.91%），彻底推翻了“高 Sink 关注度意味着注意力头非激活可剪枝”的传统假设。
- **旋转自发纠偏模态偏置**：在旋转非 Sink 输出后，模型对 Sink 的注意力自然下降，释放出的注意力容量自发转移至先前关注较少的模态（如 Qwen2.5-Omni 音频原本强于视频，旋转后视频注意力显著补充；VideoLLaMA2 视频强于音频，旋转后音频注意力显著回升）。
- **Sink Query 携带丰富线索**：在第 5 层基于 Sink Query 对模态 token 进行注意力剪枝时，保留前 20% 的 token 不仅将推理延迟降低 25%，任务准确率反而从 70.91% 提升至 71.38%，证明 Sink Query 已经具备分辨高价值跨模态信息的能力。

## 亮点与洞察
- **重新定义多模态 Sink 的数学角色**：跳脱出“结构垃圾吸收桶”与“特征冗余”的局限视角，将 Sink 值向量严谨形式化为注意力输出中的全局共享偏置，为理解大模型内部表征几何提供了全新的理论视角。
- **突破注意力图修改的工程瓶颈**：巧妙运用余弦相似度作为 Sink 关注度的代理变量，将干预操作完全移至注意力计算之后的头输出向量（$\mathbf{O}_h$）空间，完全不破坏底层算子优化，无缝兼容 FlashAttention-2/3。
- **跨模态与纯文本通用性**：OutRo 的全局偏置对齐哲学不仅适用于全模态视频模型，拓展实验显示其在图像文本任务（POPE）以及纯文本数学推理（GSM8K + Qwen2.5-7B / Llama-3.1-8B）上均能取得稳健增益。

## 局限与展望
- **旋转强度依赖经验调优**：参数 $\gamma$ 在不同模型家族间最优取值存在差异（Qwen2.5 偏好 3.0，SALMONN2+ 偏好 0.5），尚未实现完全动态的数据自适应确定。
- **绝对提升幅度相对温和**：在部分复杂长视频任务中提升幅度在 0.5%~2.0% 之间，未来若结合动态层级门控或渐进式学习策略，有望进一步放大表征对齐的红利。

## 相关工作与启发
- **vs VAR (Kang et al., ICLR 2025)**：VAR 采用视觉离群维度准则识别视觉 Sink 并强制重分配注意力，需要显式访问修改注意力图从而导致近 2.8× 耗时；本文证明该准则在全模态下会严重过检，改用 LLM 准则并转而在头输出空间进行几何旋转，兼顾精度与极致吞吐。
- **vs AVCD / VCD (Jung et al., NeurIPS 2025; Leng et al., CVPR 2024)**：对比解码需要构造扰动分支并进行多倍前向推理；OutRo 在单次前向中完成轻量干预，仅增加 1.11× 延迟，且可与对比解码正交叠加取得累积提升。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次揭示全模态下 Attention Sink 的全局偏置本质，推翻冗余头假说。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 7 项视频基准、消融机理分析、几何可视化、效率测试及纯文本泛化。
- 写作质量: ⭐⭐⭐⭐⭐ 问题驱动，由 Q1-Q3 三大核心疑问环环相扣层层推进，逻辑极为扎实。
- 价值: ⭐⭐⭐⭐⭐ 极具工程实用价值，免训练且保持 FlashAttention 兼容，为实时交互 Omni-LLM 解码优化提供范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Theory on Attention Dynamics for Out-of-Distribution In-Context Learning](https://papernotes.org/NeurIPS2026/llm_nlp/theory_on_attention_dynamics_for_out-of-distribution_in-context_learning/)
- [\[NeurIPS 2026\] Depth Exploration for LLM Decoding](https://papernotes.org/NeurIPS2026/llm_nlp/depth_exploration_for_llm_decoding/)
- [\[NeurIPS 2026\] DMax: Aggressive Parallel Decoding for dLLMs](dmax_aggressive_parallel_decoding_for_dllms.md)
- [\[NeurIPS 2026\] When Attention Closes: How LLMs Lose the Thread in Multi-Turn Interaction](when_attention_closes_how_llms_lose_the_thread_in_multi-turn_interaction.md)
- [\[NeurIPS 2026\] Confidence-Based Decoding is Provably Efficient for Diffusion Language Models](confidence_based_decoding_is_provably_efficient_for_diffusion_language_models.md)

</div>

<!-- RELATED:END -->
