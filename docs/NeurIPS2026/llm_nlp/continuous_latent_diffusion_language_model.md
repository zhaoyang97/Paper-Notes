---
title: >-
  [论文解读] Continuous Latent Diffusion Language Model
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][LLM 其他][连续潜空间扩散语言模型] 提出 Cola DLM，通过 Text VAE 与块因果 DiT 将文本生成严格解耦为连续潜空间全局语义先验输运与局部条件解码两阶段，摆脱严格自回归固化时序偏差并在 2B 规模下展现出超越 AR 与离散扩散的良好扩展潜力。 大语言模型在自回归（AR）范式…
tags:
  - "NeurIPS 2026"
  - "LLM 其他"
  - "连续潜空间扩散语言模型"
  - "分层信息解耦"
  - "块因果 DiT"
  - "流匹配先验"
  - "非自回归生成"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_nlp/continuous_latent_diffusion_language_model/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_nlp/continuous_latent_diffusion_language_model/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Continuous Latent Diffusion Language Model

**会议**: NeurIPS 2026  
**arXiv**: [2605.06548](https://arxiv.org/abs/2605.06548)  
**论文**: [https://arxiv.org/abs/2605.06548](https://arxiv.org/abs/2605.06548)  
**代码**: [https://hongcanguo.github.io/Cola-DLM/](https://hongcanguo.github.io/Cola-DLM/)  
**领域**: LLM 其他  
**关键词**: 连续潜空间扩散语言模型, 分层信息解耦, 块因果 DiT, 流匹配先验, 非自回归生成  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_nlp/continuous_latent_diffusion_language_model/](https://papernotes.org/NeurIPS2026/llm_nlp/continuous_latent_diffusion_language_model/)  

## 一句话总结
Cola DLM 用块因果 DiT 生成连续潜变量，再由因果 Text VAE 的解码器生成文本，在约 2B 参数规模的训练算力对比中取得最高的终点八任务平均分。

## 研究背景与动机
自回归（AR）模型在生成每个 token 时依赖此前的文本前缀，因此生成顺序与文本顺序绑定。LLaDA 一类离散扩散模型可以在一轮更新中处理多个位置，但其中间状态仍是带掩码的 token 序列。另一类方法，例如 Plaid，把迭代搬到连续表征上，但仍以恢复和 token 对齐的观测为目标。

Cola DLM 问的是，扩散是否可以只负责生成可供解码的潜变量，而不必直接预测最终 token。这样，学习潜变量分布与决定具体用词就成了两道不同的任务。**核心 idea：用块因果 DiT 拟合连续潜先验，再由因果 Text VAE 的解码器把采样得到的潜变量转成文本。**

## 方法详解

### 整体框架
Cola DLM 不用扩散逐步还原 token，而是先生成一组连续潜变量，再由因果解码器把它们变成文本。训练先用**因果 Text VAE** 建立文本与潜变量的对应，再联合训练 **块因果 DiT**，学习如何从高斯噪声生成后续潜块；推理时编码器只编码已知提示，若提示结束在块内，就用**干净条件重绘**保留已知位置，再解码生成的续写。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    subgraph T["训练"]
        A["训练文本"] --> B["因果 Text VAE<br/>重构、掩码预测与 KL"]
        B -->|编码所得潜变量| C["块因果 DiT<br/>条件流匹配"]
    end
    subgraph I["条件推理"]
        P["提示文本"] --> Q["因果 Text VAE<br/>编码干净前缀"]
        Q --> R["块因果 DiT<br/>从高斯噪声生成当前块"]
        R <-->|首块出现混合边界| S["干净条件重绘<br/>每步固定已知位置"]
        R --> H["完成当前潜块"]
        H -->|还有后续块：作为干净历史| R
        H -->|生成的潜变量| V["因果条件解码<br/>使用前缀和生成潜变量"]
        Q --> V
        V --> O["文本续写"]
    end
```

### 关键设计

**1. 因果 Text VAE：学习可重构但无需逐字复制的潜表示**

编码器为文本产生一个对角高斯后验 $q_\phi(z_0\mid x)$，解码器从采样得到的潜变量重构文本。这不是双射；主实验保留每个 token 一个潜位置，压缩的是每个位置的表示，而非序列长度。编码器和解码器都采用因果结构，避免训练时看到未来位置，也让推理可以先独立编码提示。BERT 式掩码预测作为辅助监督，鼓励潜变量保留可用于恢复被掩码 token 的信息，而不是让解码器只依赖表层文本规律。

生成模型本身由潜先验 $p_\psi(z_0)$ 和条件解码器 $p_\theta(x\mid z_0)$ 定义：$p(x)=\int p_\theta(x\mid z_0)p_\psi(z_0)\,dz_0$。编码器用于训练时的变分推断和条件推理时的提示编码，但不负责生成未知续写。式 (3.5) 把平均证据下界（ELBO）分成重构收益、潜变量保留信息的代价，以及先验和聚合后验的失配；聚合后验就是对训练文本的编码器后验取平均得到的分布。

**2. 块因果 DiT：跨块读取干净历史，块内并行输运**

训练时，DiT 对当前块读取两种输入：停止梯度的干净历史潜块，以及当前含噪块。每个位置都可以查看同一含噪块内的其他位置，但看不到未来块。条件流匹配用干净潜块与高斯噪声之间插值轨迹的目标速度来监督 DiT；它是拟合潜先验的方法，不是直接优化 token 似然。采样时从标准高斯出发，把学到的速度场从 $t=1$ 积分到 $t=0$。块内位置一起更新，块间仍按顺序生成；已经完成的块进入后续块的干净历史。

**3. 干净条件重绘：首个混合块只更新未知部分**

若提示在块内结束，首个生成块就同时含有已知提示位置和未知续写位置。干净条件重绘（Clean Condition Repaint）在每次去噪迭代中保留已知位置的干净潜变量，只让未知位置从高斯噪声开始随速度场演化。尽管 DiT 可对整个块预测速度，采样不让已知位置随速度场漂移。这与部分重绘不同：后者给已知位置注入随时间变化的带噪替代条件，而左、右填充只改变布局。生成的潜变量最终与前缀一起交给因果条件解码器；重绘发生在潜块采样中，不是在解码后改写 token。

### 一个完整示例

以主设置中的 16 位置潜块为例：若提示在某块占了前 6 个位置，就固定这 6 个提示潜变量，只对剩下 10 个位置从噪声开始积分。该块完成后，下一块把这 16 个位置视为干净历史，并从 16 个全新的噪声位置开始生成。因果条件解码器利用前缀和已生成的潜变量输出续写；这里的 6 和 10 只是演示块边界，不是测试样本统计。

### 损失函数 / 训练策略

第一阶段按式 (3.16) 训练 Text VAE：用条件重构损失保留可解码信息，用加权 KL 将编码器后验约束到固定基分布，并加入 BERT 式掩码损失。VAE logSNR 是后验均值平方的平均值与后验方差平均值之比的对数（式 (16.2)）；它衡量编码器后验的不确定性，不等同于 DiT 的时间采样偏移。

第二阶段从预训练 VAE 初始化，按式 (3.18) 保留重构与掩码监督，加入负后验熵正则和条件流匹配，并用相对于参考编码器后验的 KL 抑制潜空间漂移。主对比采用 VAE 与 DiT 学习率之比 1、潜维度 16、块大小 16，以及位置参数 $\mathrm{loc}=1$ 的 logit-normal 训练时间采样；推理采用 16 步去噪和无分类器引导（CFG）系数 7（§4.5）。AdamW 的学习率从 $10^{-6}$ 线性预热 5,000 步至 $1.5\times10^{-4}$，再按余弦衰减（§4.1）。

## 实验关键数据

### 主实验
论文图 10 在约 2,000 EFLOPs 以内比较三种模型。训练数据、词元化器、核心骨干规模和评测协议对齐，但总参数并不完全相同：附录表 9 给出 AR 与 LLaDA 各约 2.2B，Cola DLM 约 2.3B（1.8B DiT 加约 500M Text VAE）。Cola DLM 另有一阶段 VAE 预训练来建立潜空间（§16.5）。八项任务用统一的生成式协议：多选题生成选项文本并在归一化后匹配候选项；LAMBADA 为零样本续写，SQuAD 为单样本短答案生成（§16.3）。这些分数不宜与基于选项似然的分类结果直接比较。

| 指标 | 图 10 和 §4.5 报告的对比趋势 |
|---|---|
| 八任务平均 | Cola DLM 在曲线终点得分最高；AR 在低算力区间仍有竞争力，LLaDA 在早期也明显提升 |
| MMLU、RACE、Story Cloze、OBQA | Cola DLM 在较宽算力范围内取得最好或接近最好的表现 |
| LAMBADA | 较高算力下 Cola DLM 接近 AR |
| SQuAD | Cola DLM 随算力增长超过 AR，并接近 LLaDA 的表现区间 |

缓存给出图 10 的文字结论，但没有逐点数值表；下方表 5 的三任务首块消融并非图 10 的八任务主结果。

### 消融实验

**VAE logSNR（表 3）**：数值为 LAMBADA、MMLU 和 SIQA 的任务平均分。

| VAE logSNR | 77.86 EFLOPs | 116.78 EFLOPs |
|---|---:|---:|
| 固定 1.0 | 14.70 | 18.83 |
| 固定 1.5 | 18.27 | 21.80 |
| 固定 2.0 | 16.77 | 20.63 |
| 可学习（测得约 4.5） | **18.90** | **22.10** |

**首块条件策略（表 5）**：部分重绘中，$t$ 是重绘次数，$m$ 是施加引导的去噪轨迹比例。

| 首块条件策略 | LAMBADA | MMLU | SIQA | 三任务平均分 |
|---|---:|---:|---:|---:|
| 干净条件重绘 | **37.1** | **11.9** | **24.8** | **24.6** |
| 右填充 | 24.7 | 11.5 | 13.8 | 16.7 |
| 左填充 | 24.6 | 8.4 | 14.9 | 16.0 |
| 部分重绘（$t=3, m=1.0$） | 7.0 | 7.6 | 13.3 | 9.3 |
| 部分重绘（$t=1, m=1.0$） | 8.5 | 7.9 | 8.8 | 8.4 |

### 关键发现
- **潜空间的初始化和更新都重要。** 图 3–5 显示：从预训练 VAE 出发，同学习率联合训练的后期趋势优于冻结、弱更新、间歇更新和从零联合训练；掩码损失在 VAE 积极更新时更有帮助。表 3 中可学习 logSNR 的平均分略胜固定 1.5，但后者的 SIQA 分数在两个检查点均更高。
- **似然估计不能替代生成评测。** 表 4 中，目标 token `her` 在可学习 logSNR 的设置下被正确生成，尽管似然导出的困惑度为 $6.93\times10^8$；固定 logSNR 为 1.0 时，该值降到 48.98，却生成了 `the`。这是局部案例，不是整体模型困惑度。
- **去噪轮数不等于实测延迟。** 图 6 在固定 $\mathrm{loc}=1$ 的设置下给出块大小 16 的最佳平均分；图 9(a) 显示 8–10 步已取得大部分收益，约 16–32 步趋于平坦。块大小 16 时，$1.6$–$2.0\times$ 仅是 16 个自回归步与 8–10 轮潜变量去噪的理想化步数比，未计入每步的不同成本和最终解码。图 10 的主对比实际使用 16 轮去噪。

## 亮点与洞察
- **扩散可以拟合潜先验，而不必还原观测。** 先验负责为可解码的潜变量分配概率质量，解码器负责生成词序与表层表达。论文的率失真分析（§3.3.2）也给出适用边界：如果高保真重构需要很高的信息率，过强的潜瓶颈反而会增加重构难度。
- **潜维度改变后，噪声调度也要重新校准。** 图 2 中，任务平均分对应的最佳 $\mathrm{loc}$ 随 $d$ 从 16、64 到 128 由约 1.0 移到 1.7、2.3。这与论文提出的跨维共享语义结构解释相符，但不是通用调参定律。
- **连续潜变量提供了共享先验的接口。** §5.5 用不同模态的 VAE 和共享块因果 MMDiT 展示文本续写、以图生文及文生图样例；这些是初步的定性可行性证据，不是成熟多模态系统的性能验证。

## 局限与展望
- **序列压缩对提示边界敏感**：表 6 中，两词元压成一个潜变量后，奇数长度提示的三任务平均分从 14.41 降至 0.26，偶数长度则从 17.31 升至 18.12。作者将差异归因于拼块边界错位；这不是序列压缩普遍无效的证据。
- **高维隐空间推断存在变分差距**：由于流匹配先验评估高度依赖 Hutchinson 迹估计器，条件边缘似然的计算仍极为昂贵且方差较大，限制了传统基于困惑度的轻量化在线评测。
- **多模态与更强潜变量架构的统一潜力待释放**：目前基于 VAE 的文本隐空间仍存在局部信息损失，未来有望替换为表征自编码器（RAE）或漂移模型（Drifting Model），进一步推高大参数量下的扩展上限。

## 相关工作与启发
- **vs LLaDA / 离散掩码扩散**：LLaDA 直接在离散 Token 空间进行掩码擦除与逐步还原，状态空间缺乏连续梯度流形；Cola DLM 将去噪搬到连续潜空间，通过高斯流匹配实现了更紧凑平滑的全局语义规划。
- **vs Plaid / 词向量对齐连续扩散**：Plaid 等模型在无损词向量或单纯形上做连续扩散，本质是连续空间里的观测还原；Cola DLM 引入了分层隐变量概率模型，明确解耦了全局语义组织与局部词级解码。
- **vs 经典自回归 (Llama / Qwen)**：自回归单向绑定从左到右的时序马尔可夫链；Cola DLM 在块内引入非自回归双向并行，但块间仍按顺序生成；主实验比较的是固定模型规模下随训练算力变化的生成成绩。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从分层隐变量解耦与流匹配先验输运的理论高度构建并跑通了 2B 规模的连续潜扩散语言模型。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 4 大科学设问、8 个基准测试、多达 2000 EFLOPs 的扩展曲线消融及多模态拓展实验。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导完备自洽，从马尔可夫路径与率失真理论切入，逻辑链条严丝合缝。
- 价值: ⭐⭐⭐⭐⭐ 为破除大模型自回归依赖提供了最具可行性与理论美感的连续扩散语言建模路线。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Continuous Diffusion Scales Competitively with Discrete Diffusion for Language](continuous_diffusion_scales_competitively_with_discrete_diffusion_for_language.md)
- [\[NeurIPS 2026\] Token Time Continuous Diffusion for Language Modeling](https://papernotes.org/NeurIPS2026/llm_nlp/token_time_continuous_diffusion_for_language_modeling/)
- [\[NeurIPS 2026\] LangFlow: Continuous Diffusion Rivals Discrete in Language Modeling](langflow_continuous_diffusion_rivals_discrete_in_language_modeling.md)
- [\[NeurIPS 2026\] Dynamic Latent Routing](https://papernotes.org/NeurIPS2026/llm_nlp/dynamic_latent_routing/)
- [\[NeurIPS 2026\] Reconsidering Positional Supervision in Masked Diffusion Language Model Training](https://papernotes.org/NeurIPS2026/llm_nlp/reconsidering_positional_supervision_in_masked_diffusion_language_model_training/)

</div>

<!-- RELATED:END -->
