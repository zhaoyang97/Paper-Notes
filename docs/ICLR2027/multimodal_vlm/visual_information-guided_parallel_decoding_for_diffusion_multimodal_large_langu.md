---
title: >-
  [论文解读] Visual Information-Guided Parallel Decoding for Diffusion Multimodal Large Language Models
description: >-
  [ICLR 2027][多模态VLM][扩散多模态大语言模型] 本文提出免训练的扩散多模态大语言模型并行解码采样器 VIG-Sampler，利用最后一层自注意力中的图像注意力质量对候选 token 置信度重加权，并通过去中心化的图像注意力相似度惩罚抑制并行提交集合内的信息冗余，在 7 个图文描述与 VQA 基准及 3 个开源 dMLLM 上持续超越现有采样器，在大步长并行解码下优势尤为显著。
tags:
  - "ICLR 2027"
  - "多模态VLM"
  - "扩散多模态大语言模型"
  - "并行解码"
  - "图像注意力"
  - "视觉锚定"
  - "信息增益"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/multimodal_vlm/visual_information-guided_parallel_decoding_for_diffusion_multimodal_large_langu/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/multimodal_vlm/visual_information-guided_parallel_decoding_for_diffusion_multimodal_large_langu/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Visual Information-Guided Parallel Decoding for Diffusion Multimodal Large Language Models

**会议**: ICLR 2027  
**arXiv**: [2608.26580](https://arxiv.org/abs/2608.26580)  
**OpenReview**: [https://openreview.net/forum?id=xWeKOH2FKS](https://openreview.net/forum?id=xWeKOH2FKS)  
**领域**: 多模态 VLM  
**关键词**: 扩散多模态大语言模型, 并行解码, 图像注意力, 视觉锚定, 信息增益  
**网页版**: [https://papernotes.org/ICLR2027/multimodal_vlm/visual_information-guided_parallel_decoding_for_diffusion_multimodal_large_langu/](https://papernotes.org/ICLR2027/multimodal_vlm/visual_information-guided_parallel_decoding_for_diffusion_multimodal_large_langu/)  

## 一句话总结
本文提出免训练的扩散多模态大语言模型并行解码采样器 VIG-Sampler，利用最后一层自注意力中的图像注意力质量对候选 token 置信度重加权，并通过去中心化的图像注意力相似度惩罚抑制并行提交集合内的信息冗余，在 7 个图文描述与 VQA 基准及 3 个开源 dMLLM 上持续超越现有采样器，在大步长并行解码下优势尤为显著。

## 研究背景与动机
扩散多模态大语言模型（dMLLM，如 LaViDa、MMaDA、LLaDA-V）将掩码扩散文本生成扩展到多模态理解任务：推理时从全 `[MASK]` 序列出发，每步并行预测所有剩余掩码位置并选择 $k$ 个位置解掩码，作为后续步骤的条件上下文。相比自回归多模态大语言模型，这种非固定顺序的迭代解码高度依赖「每步先解码哪些 token」。目前最常用的确定性启发式策略（如 Confidence、Entropy、Margin）倾向于优先提交训练语料中高频出现但语义贫乏的功能词、系动词、标点甚至结束符，过早锁死句法框架与回答结尾，导致后续真正承载视觉内容的词元被迫顺从错误结构。

为缓解高频词偏差，近期纯文本扩散语言模型采样器开始从「对后续预测的信息增益」出发挑选 token，例如利用参考语料词频校准的 PC-Sampler，或显式估计解掩码后剩余位置平均熵降的 Info-Gain Sampler。然而，这类方法直接迁移到多模态场景存在两重核心矛盾：一是仅依赖文本上下文或语言先验计算信息增益，缺乏对输入图像的显式约束，容易先提交在语言上很有信息量但视觉上无依据的幻觉词（例如对着「草地上坐着的狗」先解码出 `"frisbee"`，进而诱发 `"playing"` 等连锁幻觉）；二是显式搜索高信息增益的候选子集需要为每个候选子集额外执行前向传播，在包含大量视觉 token 的长序列上代价极高，且并行提交多个指向同一视觉区域的 token 会造成严重的信息重叠。

本文发现，每次前向传播中本就免费产出的「掩码 token 到图像 token 的自注意力」同时编码了视觉锚定程度与信息冗余结构：图像注意力总质量越高的 token 往往越依赖视觉证据且单步信息增益越大，而注意力分布越相似的 token 并行提交时共享信息比率（SIR）越高。**核心 idea：提出无需额外训练或前向传播的 VIG-Sampler，先用归一化的图像注意力质量对置信度重加权以优先解锁视觉锚定的高信息词，再在贪心集合选择中对图像注意力分布相似的候选施加余弦相似度惩罚，从而在单次前向传播内兼顾视觉一致性和并行信息增益。**

## 方法详解

### 整体框架
VIG-Sampler 是一个即插即用的 dMLLM 并行解码策略。给定输入图像 $\mathbf{I}$、文本提示 $\mathbf{x}$、生成长度 $N$ 和每步提交预算 $k$，解码从全掩码序列 $\mathbf{y}_0 = [\mathrm{MASK}]^N$ 开始，共执行 $T = N/k$ 步。每步仅需执行一次常规模型前向传播，同时获得各掩码位置的预测词元与置信度，以及最后一层跨头平均的自注意力矩阵 $A$；随后先用图像注意力质量调整每个候选位置的得分，再基于去中心化后的图像注意力相似度矩阵贪心选出 $k$ 个互补位置完成解掩码。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入图像 I + 提示 x + 当前序列 y_t"] --> B["单次 dMLLM 前向传播<br/>获取置信度与最后一层注意力 A"]
    B --> C["图像注意力质量重加权<br/>按中位数归一化后调制置信度"]
    B --> D["去中心化注意力相似度构建<br/>减均值后计算非负余弦相似度"]
    C --> E["相似度正则化贪心集合选择<br/>迭代选出 k 个低冗余高分位置"]
    D --> E
    E --> F["更新选中位置的掩码为预测词元<br/>进入下一解码步直至完成"]
```

### 关键设计

**1. 图像注意力质量重加权：用免费视觉证据信号校准置信度排序**

作者在 COCO Captions 验证集 100 张图像上开展动机分析：通过将图像嵌入置零后观察掩码位置预测是否改变来判定 token 是否「视觉锚定」，同时用剩余掩码位置平均熵的下降量度量单 token 信息增益 $\Delta U_t(\{i\})$。统计表明，掩码位置投向所有图像 token 的注意力总和（即图像注意力质量）越高，该 token 为视觉锚定词的比例和平均信息增益就同步越高。这意味着无需像 Info-Gain 那样额外做多次前向试探，直接从当前步最后一层跨头平均的自注意力矩阵 $A$ 中提取每个掩码位置 $i$ 对图像 token 集合 $\mathcal{I}$ 的注意力向量 $\mathbf{a}_t^i = A_{i,\mathcal{I}}$，并求和得到图像注意力质量 $m_t^i = \|\mathbf{a}_t^i\|_1 = \sum_{j \in \mathcal{I}} A_{i,j}$，即可同时代理视觉锚定性与信息量。

为了消除不同解码步和不同样本间注意力绝对尺度的波动，VIG-Sampler 用当前步所有掩码位置图像注意力质量的中位数 $m_t^{\mathrm{med}}$ 对 $m_t^i$ 做相对归一化，并以超参数 $\gamma \ge 0$ 控制视觉引导强度，将其乘到原始最大预测概率（置信度）$c_t^i$ 上得到重加权得分：

$$
r_t^i = c_t^i \left(\frac{m_t^i}{m_t^{\mathrm{med}}}\right)^{\gamma}
$$

当 $\gamma = 0$ 时该式退化为标准置信度采样；当 $\gamma > 0$ 时，强关注图像的实词位置获得放大，而仅靠语言惯性获得高置信度的标点、冠词或无视觉依据的词被自然压低，同时仍保留模型自身的概率偏好，避免盲目选出低概率噪声词。

**2. 去中心化注意力相似度构建与相似度正则化贪心集合选择：抑制并行解码的视觉信息冗余**

当每步并行提交 $k > 1$ 个 token 时，即使每个单 token 都很重要，把它们一起提交所带来的联合信息增益也常常远低于各自信息增益之和。作者定义共享信息比率（Shared Information Ratio, SIR）来衡量集合 $\mathcal{S}$ 的信息重叠程度：

$$
\mathrm{SIR}_t(\mathcal{S}) = 1 - \frac{\Delta U_t(\mathcal{S})}{\sum_{i \in \mathcal{S}} \Delta U_t(\{i\})}
$$

实证结果显示，在 $k \in \{2, 4, 8\}$ 下，选中集合的平均成对图像注意力相似度越高，SIR 就越大——例如同时提交 `"penny"` 和 `"coin"` 时，二者聚焦在同一图像区域，提供的视觉约束高度重复，不仅浪费并行预算，还会在早期错误累积时放大语义重复。为此，VIG-Sampler 先对每个掩码位置的图像注意力向量减去所有掩码位置的均值得到去中心化向量 $\tilde{\mathbf{a}}_t^i = \mathbf{a}_t^i - \frac{1}{|\mathcal{M}_t|}\sum_{j \in \mathcal{M}_t}\mathbf{a}_t^j$，以突出各位置相对全局背景的差异化视觉焦点，再用截断到非负的余弦相似度 $G_t^{i,j} = \max\{\langle \tilde{\mathbf{a}}_t^i, \tilde{\mathbf{a}}_t^j \rangle_{\mathrm{cos}}, 0\}$ 度量成对冗余（仅惩罚相似，不额外奖励反向向量）。

集合选择的理想目标是在大小为 $k$ 的候选子集中最大化重加权得分之和并减去归一化后的成对相似度惩罚：

$$
\mathcal{S}_t^{\star} = \arg\max_{\mathcal{S} \subseteq \mathcal{M}_t,\ |\mathcal{S}| = k} \left[\sum_{i \in \mathcal{S}} r_t^i - \frac{\lambda}{|\mathcal{S}| - 1}\sum_{i,j \in \mathcal{S},\ i < j} G_t^{i,j}\right]
$$

由于组合搜索开销过大，作者推导了该目标的边际增益（附录证明，当前集合内部的已有成对相似度项与新候选 $i$ 无关，可从 $\arg\max$ 中消去），得到高效的贪心迭代规则：先按最高 $r_t^i$ 选出第 1 个位置，随后每步从剩余掩码集合 $\mathcal{M}_t^{(\mathcal{S})}$ 中按如下规则选出下一个位置直至 $|\mathcal{S}| = k$：

$$
i^{\star} = \arg\max_{i \in \mathcal{M}_t^{(\mathcal{S})}} \left[r_t^i - \frac{\lambda}{|\mathcal{S}|}\sum_{j \in \mathcal{S}} G_t^{i,j}\right]
$$

其中 $\lambda \ge 0$ 控制去冗余强度。整个重加权与贪心选择只涉及轻量的向量与矩阵运算，无需任何额外前向传播，即可促使同一步并行解码的 token 覆盖图像中的不同视觉区域。

### 一个完整示例
以论文图 1 的「草地上坐着的狗」问答（`"What is the dog in the picture doing?"`）为例，在第 3 解码步，模型在位置 2 预测出与图像一致的 `"sits"`，在位置 8 预测出脱离图像的 `"frisbee"`。常规信息增益采样器仅从文本熵减角度认为 `"frisbee"` 能更强地约束后续句子而将其提交，进而诱发 `"playing"`、`"with"` 等连锁幻觉，最终输出 `"The dog on the green grass enjoys playing frisbee with people."`。相比之下，VIG-Sampler 在该步读取最后一层图像注意力，发现 `"sits"` 的图像注意力质量显著高于无视觉依据的 `"frisbee"`，经重加权后优先提交 `"sits"`；而在多词并行提交（如 COCO 硬币描述案例）中，即便 `"penny"` 与 `"coin"` 都紧盯同一枚硬币，相似度惩罚会阻止二者在同一解码步重复提交，转而挑选关注其他视觉区域的互补实词，避免生成 `"silver coin"` 与 `"silver penny"` 并存的冗余错误描述。

### 损失函数 / 训练策略
VIG-Sampler 为完全免训练（training-free）的推理期采样算法，不修改模型参数，也不引入辅助网络。论文在全部 3 个 dMLLM（LaViDa-LLaDA-v1.0-Instruct、MMaDA-8B-MixCoT、LLaDA-V）和 7 个基准上统一固定超参数 $\gamma = 1$、$\lambda = 3$，采样温度设为 0。生成长度方面，LaViDa 与 MMaDA 在 DetailCaps 上采用总长度 $N=128$、块长 16 的块解码，其余基准 $N=32$；LLaDA-V 在 COCO Caption、Flickr30K、NoCaps 上设 $N=16$，DetailCaps 设 $N=128$，VQA 基准设 $N=32$。

## 实验关键数据

### 主实验
实验基于 `lmms-eval` 在 4 个图像描述基准（COCO Caption、Flickr30K、NoCaps 报 CIDEr，DetailCaps 报 CAPTURE）与 3 个 VQA 基准（TextVQA 报 Acc.、DocVQA 报 ANLS、ChartQA 报 Relaxed Acc.）上对比 6 种采样基线，覆盖并行预算 $k \in \{2, 4, 8\}$。下表汇总 LaViDa（表 1）与 MMaDA（表 2）的关键平均指标及代表基线（完整 3 模型结果含附录 LLaDA-V 表 5）：

| 模型 | $k$ | 采样器 | COCO Cap. (CIDEr) | 平均 CIDEr | DetailCaps (CAPTURE) | TextVQA (Acc.) | VQA 宏平均 |
|------|-----|--------|-------------------|------------|----------------------|----------------|------------|
| LaViDa | 2 | Confidence | 100.1 | 86.1 | 56.2 | 55.2 | 57.1 |
| LaViDa | 2 | Info-Gain | 106.0 | 88.9 | 55.6 | 57.4 | 58.6 |
| LaViDa | 2 | **VIG-Sampler** | **106.2** | **90.5** | **57.7** | **58.7** | **59.0** |
| LaViDa | 4 | Confidence | 93.2 | 78.4 | 49.5 | 47.4 | 53.3 |
| LaViDa | 4 | PC-Sampler | 95.8 | 81.7 | 49.6 | 52.2 | 54.4 |
| LaViDa | 4 | Info-Gain | 94.8 | 80.9 | 49.2 | 50.2 | 54.8 |
| LaViDa | 4 | **VIG-Sampler** | **105.1** | **87.9** | **55.9** | **56.8** | **58.3** |
| LaViDa | 8 | Confidence | 74.5 | 60.8 | 29.2 | 41.7 | 48.6 |
| LaViDa | 8 | PC-Sampler | 83.9 | 69.3 | 30.2 | 50.8 | 53.9 |
| LaViDa | 8 | Info-Gain | 76.7 | 62.7 | 29.5 | 42.7 | 49.0 |
| LaViDa | 8 | **VIG-Sampler** | **100.1** | **82.0** | **42.4** | **53.1** | **56.3** |
| MMaDA | 4 | Info-Gain | 83.8 | 74.4 | 45.8 | 11.4 | 10.8 |
| MMaDA | 4 | **VIG-Sampler** | **87.6** | **77.7** | **49.1** | **12.7** | **11.9** |
| MMaDA | 8 | Margin | 66.4 | 58.4 | 35.7 | 11.0 | 10.6 |
| MMaDA | 8 | Info-Gain | 65.4 | 58.1 | 33.1 | 11.0 | 10.4 |
| MMaDA | 8 | **VIG-Sampler** | **81.9** | **72.9** | **43.3** | **12.3** | **11.4** |
| LLaDA-V | 8 | Info-Gain | 74.2 | 68.4 | 49.0 | 51.1 | 65.5 |
| LLaDA-V | 8 | **VIG-Sampler** | **74.3** | **70.0** | **59.5** | **56.1** | **68.2** |

### 消融实验
下表汇总超参数 $(\gamma, \lambda)$ 消融（LaViDa、COCO Caption、$k=2$，表 3）与推理开销对比（表 7，NVIDIA RTX A5000）：

| 配置 ($\gamma$, $\lambda$) | COCO Cap. (CIDEr) | 说明 |
|---------------------------|-------------------|------|
| $\gamma=0.0,\ \lambda=0.0$ | 100.2 | 退化为纯置信度基线 |
| $\gamma=1.0,\ \lambda=0.0$ | 101.5 | 仅图像注意力质量重加权（+1.3） |
| $\gamma=0.0,\ \lambda=3.0$ | 102.9 | 仅图像注意力相似度正则化（+2.7） |
| $\gamma=1.0,\ \lambda=3.0$（默认） | 106.2 | 两项联合带来近似可加增益（+6.0） |
| $\gamma=1.5,\ \lambda=4.0$ | 107.8 | 更优超参组合，验证宽区间鲁棒性 |

| 采样器 | 峰值显存 (GB) | 推理耗时 $k=2$ (s) | 推理耗时 $k=4$ (s) | 说明 |
|--------|---------------|--------------------|--------------------|------|
| Confidence | 17.9 | 1.71 | 1.39 | 轻量基线 |
| Info-Gain | 17.9 | 3.25 | 2.21 | 需额外候选评估，耗时接近翻倍 |
| **VIG-Sampler** | **17.9** | **1.85** | **1.44** | 无额外显存，耗时接近 Confidence |

### 关键发现
- **并行预算越大优势越显著**：在 LaViDa 上 $k=8$ 时，VIG-Sampler 的平均 CIDEr 比 Info-Gain 高 19.3 分（82.0 vs 62.7）、比次优基线 PC-Sampler 高 12.7 分，VQA 宏平均比 Info-Gain 高 7.3 分（56.3 vs 49.0）；在 COCO Caption 上，VIG-Sampler 以 $k=8$（仅一半解码步数）仍以 100.1 超越 Info-Gain 在 $k=4$ 时的 94.8（+5.3 CIDEr），并追平 Confidence 在 $k=2$（4 倍步数）时的 100.1。
- **两项机制互补且可加**：在 $(\gamma, \lambda)$ 网格中，单独开启质量重加权（$\gamma=1, \lambda=0$，101.5）或相似度惩罚（$\gamma=0, \lambda=3$，102.9）均优于基线（100.2），二者结合则跃升至 106.2，说明「选视觉关键点」与「防视觉区域重复」解决的是正交问题。
- **对生成长度与模型家族具有良好鲁棒性**：在 $N \in \{16, 32, 48, 64\}$（$k=4$）的生成长度测试中，VIG-Sampler 在 COCO Caption 和 TextVQA 上全面超越 Info-Gain（例如 $N=32$ 时 COCO 105.1 vs 94.8、TextVQA 56.8 vs 50.2）；且在不重新调参的前提下，从 LaViDa 迁移到统一多模态模型 MMaDA 与 LLaDA-V 仍保持显著增益（尤其在 LLaDA-V $k=8$ 的 DetailCaps 上达到 59.5 vs 49.0）。
- **未显式算熵却获得最高累积信息增益**：在剔除标点、冠词等功能词后，VIG-Sampler 在 $k \in \{2, 4, 8\}$ 下全解码过程的累积内容信息增益均高于所有基线（包括显式优化信息增益的 Info-Gain），且墙钟时间从 Info-Gain 的 3.25s（$k=2$）降至 1.85s。

## 亮点与洞察
- **把免费自注意力变成「视觉锚定 + 集合去冗余」的双重代理**：论文没有引入昂贵的额外前向传播或外部视觉检测器，而是通过两项简洁的实证观测（图像注意力质量 ↔ 视觉锚定与单点信息增益；注意力相似度 ↔ 共享信息比率 SIR），直接复用每步最后一层注意力完成了单点打分与子集去重。
- **去中心化余弦相似度与非负截断的细节设计**：所有掩码 token 往往共享相似的全局背景注意力基线，直接算余弦相似度会虚高；先减去所有掩码位置的平均注意力向量再做非负截断，既能精准捕捉两个 token 是否盯住同一局部物体，又避免算法为了追求「负相关」而刻意挑选无关位置。
- **思路易于迁移到其他多模态非自回归/扩散生成任务**：凡是涉及条件跨模态并行解码的场景（如音频-文本扩散模型、视频 dMLLM、视觉 token 预测），都可以用「目标模态注意力质量重加权 + 去中心化注意力相似度贪心去重」替代纯置信度排序。

## 局限与展望
- **依赖显式可读的最后一层自注意力矩阵**：在采用 FlashAttention 等不直接暴露完整注意力矩阵的推理内核，或视觉 token 被高度压缩/融合的架构下，提取全量 $A_{i,\mathcal{I}}$ 可能引入工程适配开销或信号退化。
- **小步长 $k=2$ 下在部分模型/任务上增益有限**：例如在 LLaDA-V $k=2$ 的图像描述基准上，VIG-Sampler 平均 CIDEr（89.2）略低于 Info-Gain（91.4），说明当解码步数充足且单步并发度低时，纯语言信息增益的作用相对更突出，而固定超参数 $(\gamma, \lambda)$ 未针对步数或任务类型动态调整。
- **评测范围与多模态推理深度有待拓展**：当前评测集中在短中长度的描述与 OCR/文档/图表 VQA（多为 lite 子集，且温度固定为 0），尚未系统检验在长思维链数学/科学视觉推理、多图输入以及与动态阈值步数调度（如 Fast-dLLM / 自适应 $k$）结合时的表现。
- **改进方向**：探索按解码阶段动态退火 $\gamma$ 与 $\lambda$（早期强视觉锚定，后期偏语言流畅度）、筛选高视觉敏感度注意力头而非全头平均，以及与动态每步提交数或视觉 token 剪枝协同优化。

## 相关工作与启发
- **vs Info-Gain Sampler (Yang et al., 2026a)**：Info-Gain 通过估计解掩码后的未来熵减挑选信息量大的 token，但忽略图像证据且需额外前向评估候选；VIG-Sampler 用图像注意力质量与相似度代理视觉信息增益，无需额外前向传播，在保持接近 Confidence 耗时的同时大幅领先大 $k$ 多模态生成质量。
- **vs PC-Sampler (Huang et al., 2025)**：PC-Sampler 借助参考语料词频与位置衰减校准高频词偏置，本质仍是纯文本先验；VIG-Sampler 直接以当前图像的实时跨模态注意力为依据，更能防止视觉幻觉。
- **vs MPD-PAC (Hong et al., 2026)**：MPD-PAC 同样面向 dMLLM 视觉锚定，但侧重通过 RoPE 调整与先验漂移修正改善 token 级预测分布；VIG-Sampler 则作用于「选择哪些掩码位置并行提交」的解码顺序层，两者在机制上互补，理论上可叠加使用。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 从两项清晰的注意力观测出发，将视觉锚定与并行集合去冗余统一到免训练采样器中，洞察扎实、设计克制优雅。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 3 个主流 dMLLM、7 个多模态基准、3 种并行预算及长度/超参/耗时分析，若能补充长思维链推理基准与 FlashAttention 兼容开销会更完整。
- 写作质量: ⭐⭐⭐⭐⭐ 动机叙述、实证分析、公式推导（含贪心边际增益证明）与定性案例组织流畅清晰，易于复现。
- 价值: ⭐⭐⭐⭐☆ 即插即用且几乎零额外开销，直接缓解 dMLLM 在高并发解码时的掉点与幻觉问题，实用参考价值高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Diffusion Guided Chain-of-Vision for Large Autoregressive Vision Models](../../CVPR2026/multimodal_vlm/diffusion_guided_chain-of-vision_for_large_autoregressive_vision_models.md)
- [\[CVPR 2026\] LLaDA-V: Large Language Diffusion Models with Visual Instruction Tuning](../../CVPR2026/multimodal_vlm/llada-v_large_language_diffusion_models_with_visual_instruction_tuning.md)
- [\[ICCV 2025\] Controlling Multimodal LLMs via Reward-guided Decoding](../../ICCV2025/multimodal_vlm/controlling_multimodal_llms_via_rewardguided_decoding.md)
- [\[CVPR 2025\] Cross-modal Information Flow in Multimodal Large Language Models](../../CVPR2025/multimodal_vlm/cross-modal_information_flow_in_multimodal_large_language_models.md)
- [\[NeurIPS 2026\] Exploring MLLM-Diffusion Information Transfer with MetaCanvas](../../NeurIPS2026/multimodal_vlm/exploring_mllm-diffusion_information_transfer_with_metacanvas.md)

</div>

<!-- RELATED:END -->
