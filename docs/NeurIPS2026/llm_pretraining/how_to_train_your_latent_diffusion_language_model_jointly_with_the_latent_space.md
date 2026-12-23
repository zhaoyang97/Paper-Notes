---
title: '[论文解读] How to Train Your Latent Diffusion Language Model Jointly with the
  Latent Space'
description: '[NeurIPS 2026][预训练][连续扩散模型] 针对现有连续文本扩散模型潜在空间固定或与去噪解耦的问题，本文提出 LDLM 框架，通过两阶段编解码与四重训练配方（隐藏状态
  MSE 重构、扩散到编码器渐进预热、自适应时间步采样和解码器输入噪声注入），实现了潜在编码器与连续扩散模型的端到端联合训练，在生成质量优于主流离散与连续扩散模型的同时实现了
  2 至 13 倍的采样加速。'
tags:
- NeurIPS 2026
- 预训练
- 连续扩散模型
- 潜在扩散语言模型
- 联合训练
- 自适应时间步采样

---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_pretraining/how_to_train_your_latent_diffusion_language_model_jointly_with_the_latent_space/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_pretraining/how_to_train_your_latent_diffusion_language_model_jointly_with_the_latent_space/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# How to Train Your Latent Diffusion Language Model Jointly with the Latent Space

**会议**: NeurIPS 2026  
**arXiv**: [2605.07933](https://arxiv.org/abs/2605.07933)  
**领域**: 预训练  
**关键词**: 连续扩散模型、潜在扩散语言模型、联合训练、文本生成、自适应时间步采样  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_pretraining/how_to_train_your_latent_diffusion_language_model_jointly_with_the_latent_space/](https://papernotes.org/NeurIPS2026/llm_pretraining/how_to_train_your_latent_diffusion_language_model_jointly_with_the_latent_space/)  

## 一句话总结
针对现有连续文本扩散模型潜在空间固定或与去噪解耦的问题，本文提出 LDLM 框架，通过两阶段编解码与四重训练配方（隐藏状态 MSE 重构、扩散到编码器渐进预热、自适应时间步采样和解码器输入噪声注入），实现了潜在编码器与连续扩散模型的端到端联合训练，在生成质量优于主流离散与连续扩散模型的同时实现了 2 至 13 倍的采样加速。

## 研究背景与动机
自回归语言模型虽为当前文本生成的主流范式，但其固有的从左向右生成模式阻碍了全局并行生成与错误即时修正。扩散语言模型通过全序列位置并行去噪提供了一种兼具生成控制力与非自回归特性的替代方案。然而，主流的离散文本扩散模型受限于各位置独立预测的因式分解假设，缺乏多 token 协同演进能力，导致少步去噪生成质量急剧恶化。连续扩散模型通过在连续潜在空间中进行高斯扰动与去噪，保留了各位置渐进细化的自由度，但其性能完全取决于潜在空间的几何质量与可解构性。

早期连续扩散模型直接在浅层词嵌入或单纯形上建模，缺乏上下文语义结构，易发生潜在空间崩溃；后续工作如 PLANNER 与 COSMOS 引入预训练 Transformer 编码器的上下文隐藏状态构建潜在空间，显著提升了生成质量，但这些方法均固定了编码器，导致潜在空间仅针对自重构或代理任务优化，并非面向扩散去噪任务定制。如果直接对 Transformer 编码器与扩散先验进行朴素的端到端联合训练，早期强烈的去噪梯度会与重构目标严重冲突：扩散目标倾向于压缩潜在向量模长以简化去噪，而重构目标则要求拉大向量间距以保障解码准确率，最终导致潜在坍缩与生成多样性急剧退化。

面对上述矛盾，本文提出潜在扩散语言模型（LDLM），通过微调映射重塑预训练语言模型的表征空间，让潜在空间与扩散模型协同演化。**核心 idea：采用两阶段上下文隐藏状态编解码架构，并配合「隐藏状态 MSE 重构损失 + 扩散梯度渐进预热 + 动态自适应时间步采样 + 解码器输入高斯噪声注入」的四重训练配方，直接让去噪目标引导可解构、易去噪的连续潜在空间构建。**

## 方法详解

### 整体框架
LDLM 将离散文本 token 映射到具有良好连续几何性质的潜在空间，在潜在空间内训练连续扩散去噪网络，并在去噪完成后统一解码为离散 token。整体流程包括两阶段编码、连续高斯扩散去噪与两阶段解码三个核心环节。

在编码端，输入的固定长度 token 序列 $\mathbf{w}$ 首先通过冻结的预训练语言模型（如 GPT-2 倒数第三层）提取上下文隐藏状态 $\mathbf{h} = \mathcal{E}_{\mathbf{h}}(\mathbf{w})$，随后由可训练的潜在编码器将其映射为扩散潜在向量 $\mathbf{z}_{0} = \mathcal{E}_{\mathbf{z}}^{\theta}(\mathbf{h})$。在潜在空间中，标准扩散前向过程对 $\mathbf{z}_0$ 施加高斯扰动，DiT 去噪网络 $\hat{\mathbf{z}}_{\theta}(\mathbf{z}_t, t)$ 学习预测恢复纯净向量 $\mathbf{z}_0$。在解码端，带有噪声扰动的潜在向量首先经过潜在解码器重构出上下文隐藏状态 $\hat{\mathbf{h}} = \mathcal{D}_{\mathbf{h}}^{\theta}(\tilde{\mathbf{z}}_0)$，最后由 token 解码器将其反投影为离散文本 token 分布。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入离散文本序列 w"] --> B["冻结预训练编码器 Eh<br/>提取上下文隐藏状态 h"]
    B --> C["1. 两阶段上下文隐藏状态编解码<br/>可训练编码器 Ez 重塑潜在空间 z0"]
    C --> D["2. 扩散到编码器渐进预热<br/>Sigmoid系数缩放去噪反传梯度"]
    D --> E["3. 动态自适应时间步采样<br/>EMA跟踪损失导数平滑去噪难度"]
    E --> F["4. 解码器输入高斯噪声注入<br/>潜在添加噪声 σdec 强化流形平滑度"]
    F --> G["两阶段解码器 Dh 与 Dw<br/>重构隐藏状态并单步映射至 token"]
```

### 关键设计

**1. 两阶段上下文隐藏状态编解码：避免浅层词嵌入语义缺失与过度离散分离**

朴素端到端训练直接从离散 token 出发计算交叉熵重构损失，交叉熵为确保分类正确性，会强行将潜在空间拉伸以区分互斥类别，破坏了扩散所需的平滑局部流形。本文采用两阶段解耦设计：以冻结的 GPT-2 提取富含整序列全局关联的上下文表征 $\mathbf{h}$，可训练的潜在编码器 $\mathcal{E}_{\mathbf{z}}^{\theta}$ 与潜在解码器 $\mathcal{D}_{\mathbf{h}}^{\theta}$（均基于 6 层 Perceiver Resampler）仅负责在此基础上进行潜在维度映射与流形整形。

潜在解码器训练采用均方误差（MSE）损失 $\mathcal{L}_{\mathbf{h}}(\theta)$ 逼近源隐藏状态 $\mathbf{h}$。与严格的交叉熵分类不同，MSE 允许相近语义样本在潜在空间中保持邻近，即便在扰动下重构出的仅为局部平均隐藏状态也不会遭受过大的惩罚，从而在防止潜在坍缩的同时维持了扩散去噪所需的平滑性：

$$\mathcal{L}_{\mathbf{h}}(\theta) = \mathbb{E}_{\mathbf{h},\, \epsilon \sim \mathcal{N}(\mathbf{0},\mathbf{I})} \left[ \left\| \mathbf{h} - \mathcal{D}_{\mathbf{h}}^{\theta}\left( \mathcal{E}_{\mathbf{z}}^{\theta}(\mathbf{h}) + \sigma_{\mathrm{dec}}\epsilon \right) \right\|_{2}^{2} \right]$$

离散 token 解码器 $\mathcal{D}_{\mathbf{w}}^{\theta}$ 仅以重构的隐状态 $\hat{\mathbf{h}}$ 为输入进行交叉熵优化，并通过 stop-gradient 算子截断对潜在编码器与解码器的梯度回传，避免分类目标干扰潜在空间分布。

**2. 扩散到编码器渐进预热：解决初期重构与去噪梯度的多模态冲突**

在训练初期，潜在编码器尚未形成具有清晰聚类与拓扑结构的表征，若此时全量反传扩散去噪损失 $\mathcal{L}_{\mathrm{diff}}$，扩散模型为了最小化 MSE 误差，会向编码器传递压缩向量范数至接近零的破坏性梯度；而重构损失为了可解构性则试图拉大表征模长。二者在早期剧烈冲突，极易导致表征崩溃与生成退化。

本文引入渐进梯度缩放调度机制：前向传播中扩散分支正常接收实时潜在向量 $\mathbf{z}_0$，但在反向传播中通过 stop-gradient 插值控制回传到编码器的去噪梯度幅度：

$$\mathbf{z}_{0}^{\mathrm{diff}}(s) = \gamma(s)\mathbf{z}_0 + (1 - \gamma(s))\operatorname{sg}(\mathbf{z}_0)$$

权重因子 $\gamma(s)$ 采用归一化 Sigmoid 曲线，在预热步数 $S_{\mathrm{wu}}$（如 10k 至 50k 步）内从近乎 0 平滑上升至 1。在初期让编码器专注于建立高精度的重构空间，待潜在结构初步稳定后再平滑引入去噪目标对其进行几何微调。

**3. 动态自适应时间步采样：对齐动态演化潜在空间的去噪难度曲线**

在固定潜在空间中，噪声衰减计划（noise schedule）可通过预先网格搜索确定；但在联合训练中，潜在空间的统计特性和流形间距随训练步数持续演变，固定的均匀时间步采样容易导致某些困难区间过拟合或欠训练。

为了保证每个去噪时间步对模型不确定性的削减贡献均衡，本文引入基于损失导数的动态自适应采样算法。将时间区间 $[0,1]$ 划分为 $N=100$ 个等宽区间，通过指数移动平均（EMA）在线统计每个区间的期望扩散损失 $\mathcal{L}(u_i)$，使得在区间内采样的概率正比于损失随时间步的增量率：

$$p_i = \Pr[u \in (u_i, u_{i+1}]] = \frac{\mathcal{L}(u_{i+1}) - \mathcal{L}(u_i)}{\mathcal{L}(u_N) - \mathcal{L}(u_0)}$$

训练采样时先依分布 $\{p_i\}$ 抽取区间再在该区间内均匀取样，每 5,000 步更新一次概率分布。该机制动态拉平了去噪难度曲线，确保去噪网络在动态变化的潜在空间中始终获得稳定的监督信号。

**4. 解码器输入高斯噪声注入：压制未利用潜在维度的过拟合与方差坍缩**

高维潜在空间的内在流形维度通常显著低于环境维度，未被语义利用的正交自由度容易充斥随机噪声并损耗去噪容量。此外，缺乏正则化约束时潜在坐标的方差会逐渐向零坍塌，破坏扩散前向过程对方差一致性的假设。

本文在潜在解码器输入端主动注入固定标准差的高斯白噪声 $\tilde{\mathbf{z}}_0 = \mathbf{z}_0 + \sigma_{\mathrm{dec}}\epsilon$（实验中取 $\sigma_{\mathrm{dec}}=3.0$）。该设计发挥三重协同作用：首先，增大解码难度，迫使编码器将信息紧凑地编码于有效语义维度，压制冗余自由度；其次，模拟推理阶段由扩散求解器带来的近似截断误差，提升解码器对生成潜在偏差的鲁棒性；最后，抵消方差衰减趋势，使潜在表示保持稳定的坐标方差。在推理采样时完全撤去该噪声，直接对纯净潜在向量 $\hat{\mathbf{z}}_0$ 进行高保真映射。

### 损失函数 / 训练策略
训练阶段的完整优化目标由去噪项、隐状态 MSE 重构项与 token 交叉熵项共同构成：

$$\mathcal{L}(\theta) = \mathcal{L}_{\mathrm{diff}}(\theta) + \mathcal{L}_{\mathbf{h}}(\theta) + \mathcal{L}_{\mathbf{w}}(\theta)$$

其中扩散去噪损失为基于 $x_0$ 预测目标的均方误差 $\mathcal{L}_{\mathrm{diff}}(\theta) = \mathbb{E}_{t, \epsilon}[\|\mathbf{z}_0 - \hat{\mathbf{z}}_\theta(\mathbf{z}_t, t)\|_2^2]$，采用带有自调节步长比例的切线噪声调度，并以 0.5 的概率启用 self-conditioning。优化器采用 AdamW，基础学习率为 $3 \times 10^{-4}$，在前 5,000 步线性预热后保持恒定。值得注意的是，token 解码器 $\mathcal{D}_{\mathbf{w}}^\theta$ 在主干训练期间可安全冻结或剔除，待潜在编码器与 DiT 扩散模型收敛后，仅用 2 层 Transformer 后续微调即可实现等价的 token 恢复质量，从而大幅降低端到端训练开销。

在推理阶段，从标准高斯先验 $\mathbf{z}_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 出发，利用 Euler-Maruyama 求解器迭代去噪得到纯净潜在向量 $\hat{\mathbf{z}}_0$。由于整个迭代去噪过程完全在低维连续潜在空间（维度 768）内进行，无需在每个去噪步都投影至庞大的词表向量空间，仅在采样终止时调用一次解码器 $\mathcal{D}_{\mathbf{h}}^\theta$ 与 $\mathcal{D}_{\mathbf{w}}^\theta$，因此单步延迟显著低于传统离散扩散模型。

## 实验关键数据

### 主实验
在 OpenWebText（序列长度 1024）与 LM1B（序列长度 128）基准上，LDLM 与主流离散掩码扩散（MDLM、ReMDM）、均匀扩散（Duo、Duo++ with $\Psi$-sampler）、离散连续混合模型（CANDI）以及连续流匹配模型（FLM）进行无条件生成对比。

下表摘录 OpenWebText-1024 上使用 1024 步去噪（NFE=1024）的代表性生成质量与生成时间对比：

| 模型 | Gen. PPL (↓) | Mauve (%) (↑) | Diversity (%) (↑) | Entropy (↑) | 单序列采样时间 (s) |
|---|---|---|---|---|---|
| 真实文本 (Real texts) | 14.6 | 100.0 | 33.1 | 5.436 | - |
| MDLM (Sahoo et al., 2024) | 104 ± 1.1 | 3.2 ± 1.2 | 40.9 ± 0.2 | 5.63 ± 0.00 | 529 |
| ReMDM (Wang et al., 2025) | 30.1 ± 0.3 | 36.7 ± 13.4 | 23.3 ± 0.2 | 5.29 ± 0.00 | 529 |
| Duo (Sahoo et al., 2025) | 76.5 ± 0.3 | 7.0 ± 1.0 | 36.6 ± 0.1 | 5.54 ± 0.01 | 537 |
| Duo++ + $\Psi$-sampler (Deschenaux et al., 2026) | 27.08 ± 0.3 | 61.1 ± 7.7 | 24.2 ± 0.3 | 5.31 ± 0.01 | 663 |
| CANDI (Pynadath et al., 2025) | 39.2 ± 0.2 | 13.8 ± 1.0 | 23.9 ± 0.0 | 5.17 ± 0.01 | 142 |
| FLM (Lee et al., 2026) | 63.0 ± 0.5 | 0.9 ± 0.1 | 19.4 ± 0.2 | 5.35 ± 0.00 | 97 |
| **LDLM (本文)** | **27.8 ± 0.2** | 24.6 ± 2.7 | 25.1 ± 0.3 | 5.37 ± 0.01 | **40** |

在 LM1B（长度 128，NFE=1024）基准中，LDLM 同样展现了极具竞争力的表现：其 Gen. PPL 达到 57.4 ± 0.8（真实文本为 40.2），Mauve 达 89.2 ± 1.2，性能与配置了强力启发式重掩码采样的 Duo++ + $\Psi$-sampler（PPL 56.2，Mauve 92.6）相当，但采样速度领先数倍。

### 消融实验
在 OpenWebText-128 上对 LDLM 的核心配方组件进行细粒度消融，基线设置包括 10k 步预热、自适应采样及 $\sigma_{\mathrm{dec}}=1.0$：

| 消融配置 | Gen. PPL (↓) | Mauve (%) (↑) | Entropy (↑) | 说明 |
|---|---|---|---|---|
| **重构损失类型** | | | | |
| Token 交叉熵 (CE) | 156.3 ± 2.6 | 15.1 ± 1.4 | 4.21 ± 0.01 | 严格分类约束破坏平滑流形 |
| 隐藏状态 MSE | 98.5 ± 1.9 | 81.7 ± 3.5 | 4.23 ± 0.01 | 保留相近语义连续性，流形最平滑 |
| CE + MSE 联合 | 124.8 ± 2.4 | 64.9 ± 5.6 | 4.25 ± 0.01 | 引入 CE 干扰导致质量明显下滑 |
| **预热步数 $S_{\mathrm{wu}}$ (无 ATS)** | | | | |
| 0 (无预热) | 403.1 ± 10.8 | 0.4 ± 0.1 | 3.11 ± 0.01 | 初期去噪梯度致表征崩溃，多样性骤降 |
| 10,000 步 | 171.9 ± 2.2 | 11.8 ± 1.9 | 4.24 ± 0.00 | 显著缓解崩溃，重建能力恢复 |
| 50,000 步 | 116.7 ± 3.3 | 67.0 ± 3.2 | 4.24 ± 0.01 | 预热充分，重建与去噪达成最佳权衡 |
| **时间步采样策略** | | | | |
| 均匀采样 (Uniform) | 171.9 ± 2.2 | 11.8 ± 1.9 | 4.24 ± 0.01 | 无法适配动态潜在空间演化 |
| 自适应采样 (Adaptive) | 98.5 ± 1.9 | 81.7 ± 3.5 | 4.23 ± 0.01 | 线性化损失增长，Mauve 提升超 70 点 |
| **解码器输入噪声 $\sigma_{\mathrm{dec}}$** | | | | |
| 0.1 | 702.2 ± 31.5 | 0.6 ± 0.1 | 3.58 ± 0.03 | 未被利用维度冗余导致流形粗糙 |
| 1.0 | 98.5 ± 1.9 | 81.7 ± 3.5 | 4.23 ± 0.01 | 流形规整化，鲁棒性提升 |
| 3.0 (最终选型) | 66.3 ± 0.8 | 89.1 ± 3.1 | 4.25 ± 0.01 | PPL 达到最优，生成分布高度拟合 |
| 4.0 | 38.1 ± 0.6 | 0.4 ± 0.1 | 2.19 ± 0.01 | 噪声过大致重构崩溃，出现病态重复模式 |

此外，潜在空间横向对比实验显示：直接从 Scratch 训练 embedding 的扩散模型 Gen. PPL 高达 570.1，冻结 GPT-2 embedding 为 299.2，固定 GPT-2 隐藏状态的 TEncDM 为 149.7，自编码平滑的 COSMOS 为 98.5，而联合训练的 LDLM 达到 66.3，证明联合优化对潜在空间的针对性重塑不可替代。

### 关键发现
- **重构损失的几何本质**：CE 损失对潜在空间施加了过强的局部正交分离约束，破坏了生成模型赖以插值与渐进演化的平滑流形结构；而特征维度的 MSE 允许邻近表征的平均化，造就了高度连续可微的潜在空间。
- **预热期的临界阈值**：未经预热的端到端训练会导致潜在范数急剧萎缩（去噪模型“逃逸”到微小尺度的平庸解），使解码器丧失语义重构能力；给予编码器 25k-50k 步建立稳定的重构基础，是联合优化成功的先决条件。
- **推理加速的架构优势**：离散扩散模型或 one-hot 连续流匹配模型在每一步去噪时均必须对 $|V| \approx 50,257$ 维的全词表进行反向投影与 Softmax 运算，产生极其庞大的显存与计算开销；而 LDLM 的 1024 步扩散迭代完全封装在 768 维潜在向量中，仅需在最后一步调用一次词表投影，因此在 OWT-1024 上单次生成仅耗时 40 秒，相比 MDLM（529 秒）加速 13 倍，相比 FLM（97 秒）加速 2.4 倍。

## 亮点与洞察
- **训练目标与潜在流形的端到端共振**：打破了过去预训练文本自编码器与扩散先验分两阶段孤立训练的惯例，证明了文本扩散模型可以直接介入并塑造适合高斯平滑假设的连续潜在空间。
- **巧妙的轻量化后训练解耦**：论文发现重构损失主要用于在训练阶段约束潜在空间的良好拓扑；一旦潜在编码器与 DiT 收敛，昂贵的潜在隐藏解码器可直接被一个仅含 2 层的小型 Transformer token 解码器替代，显著降低了端到端推理部署的参数量与显存压力。
- **可复用的动态噪声适应范式**：针对生成表征在训练期持续漂移的问题，提出的损失导数自适应时间步采样不仅适用于文本扩散，对于视频潜在扩散（如动态调整 VAE 空间）及跨模态联合生成系统的噪声调度亦有通用借鉴价值。

## 局限与展望
- **极端少步采样（Extreme Few-step）表现仍有瓶颈**：当前 LDLM 仍依赖 128 至 1024 步的 Euler-Maruyama 连续求解器；在 32 步及以下时，Gen. PPL 仍会退化至 132-154 区间，尚未结合步数蒸馏（Consistency Distillation）或流匹配高阶求解器进行极限加速。
- **依赖预训练模型作为语义先验**：现阶段方法依赖冻结的 GPT-2/BERT 隐藏状态作为基底，若脱离高质量的预训练单向或双向语义先验，从零构建可解构的文本潜在流形依然难度极大。
- **可控生成与长文本拓展待检验**：本文主要评估无条件序列生成；未来可进一步探索该潜在空间在条件填充（Infilling）、受控引导编辑以及结合跨模态视觉嵌入场景下的延展性。

## 相关工作与启发
- **vs COSMOS (Meshchaninov et al., 2025a)**：COSMOS 采用预训练并冻结的自编码器，通过掩码与噪声扰动间接构建平滑潜在空间；LDLM 则将潜在编码器与扩散模型联合端到端优化，潜在空间的几何拓扑直接由扩散损失驱动，在 OWT-128 上将 Gen. PPL 从 98.5 进一步压制至 66.3。
- **vs MDLM / ReMDM (Sahoo et al., 2024; Wang et al., 2025)**：MDLM 等离散掩码模型在每个位置独立做出因式分解预测，缺乏协同容错机制，需借助推理期繁复的启发式再掩码策略；LDLM 基于连续高斯扩散在潜在表征中全局演进，天然支持全局修改，且采样耗时降低 92% 以上。
- **vs FLM (Lee et al., 2026)**：FLM 在离散 token 的 one-hot 单纯形上应用连续流匹配，但在每一步都必须保留巨大的词表投影开销；LDLM 在紧凑的 768 维连续语义空间完成所有迭代，兼顾了生成质量与计算效率。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次成功跑通了基于 Transformer 上下文表征的连续文本扩散模型端到端潜在联合训练框架。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖了架构层级、损失函数、噪声尺度、采样策略及各类潜在空间的完备消融，证据链坚实。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑结构严谨，对朴素联合训练崩溃机理的分析透彻直观，配方细节交代详实。
- 价值: ⭐⭐⭐⭐⭐ 为突破离散自回归与离散掩码扩散的固有局限提供了关键的工程范式，大幅推动了连续文本潜在扩散的实用化进程。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] How to Train Data-Efficient LLMs](../../ICLR2026/llm_pretraining/how_to_train_data-efficient_llms.md)
- [\[ACL 2026\] Toward Consistent World Models with Multi-Token Prediction and Latent Semantic Enhancement](../../ACL2026/llm_pretraining/toward_consistent_world_models_with_multi-token_prediction_and_latent_semantic_e.md)
- [\[NeurIPS 2026\] Looped Diffusion Language Models](looped_diffusion_language_models.md)
- [\[ACL 2025\] Byte Latent Transformer: Patches Scale Better Than Tokens](../../ACL2025/llm_pretraining/byte_latent_transformer.md)
- [\[NeurIPS 2026\] Extracting Training Data from Diffusion Language Models via Infilling](https://papernotes.org/NeurIPS2026/llm_pretraining/extracting_training_data_from_diffusion_language_models_via_infilling/)

</div>

<!-- RELATED:END -->
