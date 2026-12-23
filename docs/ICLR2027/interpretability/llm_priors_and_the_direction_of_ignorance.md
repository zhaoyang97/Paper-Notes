---
title: >-
  [论文解读] LLM Priors and the Direction of Ignorance
description: >-
  [ICLR 2027][可解释性][反嵌入几何] 本文发现大语言模型在反嵌入矩阵中用单一方向（“无知方向”）线性编码了训练语料的 Unigram 先验，将最终隐状态投影到该方向可得到具有回火贝叶斯先验指数含义的跨模型可比标量 $\lambda$，在推理时削弱 $\lambda$ 即可在 GSM8K 上将 Llama-3.2-3B-Instruct 和 Gemma-3-12B-Instruct 的剩余错误率分别降低 14.3% 和 17.8%。
tags:
  - "ICLR 2027"
  - "可解释性"
  - "反嵌入几何"
  - "词频先验"
  - "回火贝叶斯推理"
  - "机械可解释性"
  - "推理时干预"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/interpretability/llm_priors_and_the_direction_of_ignorance/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/interpretability/llm_priors_and_the_direction_of_ignorance/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LLM Priors and the Direction of Ignorance

**会议**: ICLR 2027  
**arXiv**: [2609.02959](https://arxiv.org/abs/2609.02959)  
**OpenReview**: [https://openreview.net/forum?id=2wtiLzDgGs](https://openreview.net/forum?id=2wtiLzDgGs)  
**代码**: [https://github.com/AntonioLiu97/direction-of-ignorance](https://github.com/AntonioLiu97/direction-of-ignorance)  
**领域**: 可解释性  
**关键词**: 反嵌入几何, 词频先验, 回火贝叶斯推理, 机械可解释性, 推理时干预  
**网页版**: [https://papernotes.org/ICLR2027/interpretability/llm_priors_and_the_direction_of_ignorance/](https://papernotes.org/ICLR2027/interpretability/llm_priors_and_the_direction_of_ignorance/)  

## 一句话总结
本文发现大语言模型在反嵌入矩阵中用单一方向（“无知方向”）线性编码了训练语料的 Unigram 先验，将最终隐状态投影到该方向可得到具有回火贝叶斯先验指数含义的跨模型可比标量 $\lambda$，在推理时削弱 $\lambda$ 即可在 GSM8K 上将 Llama-3.2-3B-Instruct 和 Gemma-3-12B-Instruct 的剩余错误率分别降低 14.3% 和 17.8%。

## 研究背景与动机
自回归语言模型在任何时刻都必须输出词表上的下一词元分布，无论上下文提供了严密的逻辑线索，还是只给出模糊甚至混乱的提示。当上下文信息匮乏时，一个自然的统计策略是退回到贝叶斯先验——即按训练语料中的原始词元频率（unigram 分布）进行预测。过去的行为学研究已经证实，LLM 在训练早期和上下文不足时确实表现出明显的词频偏好，而嵌入空间几何研究（如表示退化文献）也早已注意到词嵌入的主成分与词频梯度高度重合，但后者普遍将其视为需要消除的几何缺陷。

在机制层面，模型究竟把这套词频先验存在哪里、又如何按上下文动态开关它，一直缺乏统一解释。近期有研究在 MLP 中定位出负责把输出拉向或推离词频分布的“词频神经元”，但逐个搜索和消融数万个神经元不仅开销高昂，也难以解释跨模型家族的共性；与此同时，现代不共享权重的模型往往没有或几乎不更新输出层偏置项，说明先验必然编码在权重几何本身之中。另一方面，现有通过前向传播统计或解码期反语言模型来抑制高频词的方法，缺少与模型内部表征的严格概率对应。

本文换了一个更底层的视角：既然所有残差流更新最终都要通过反嵌入矩阵映射到 logits，那么先验与其说住在某些孤立神经元里，不如直接编码在反嵌入空间的几何结构中。**核心 idea：仅通过一次无需前向传播的线性最小二乘拟合，即可从反嵌入矩阵中唯一还原出编码语料 Unigram 分布的单一“无知方向” $\bm{d}_{\mathrm{prior}}$，并据此将最终预测隐状态正交分解为“先验指数 $\lambda$ 调制的回火贝叶斯先验”与“上下文似然”两项，从而实现跨模型度量与推理时因果调控。**

## 方法详解

### 整体框架
本文方法围绕解码器架构的最终预测隐状态 $\bm{y}$（即最后一层经 LayerNorm / RMSNorm 归一化后、乘以反嵌入矩阵 $\bm{W} \in \mathbb{R}^{|\mathcal{V}| \times d_{\mathrm{model}}}$ 之前的残差流向量）展开，整体分为离线提取、在线分解与推理干预三个阶段。离线阶段只需语料词频统计与反嵌入矩阵即可闭式求解先验方向 $\bm{d}_{\mathrm{prior}}$；在线推理时将每一步的 $\bm{y}$ 沿 $\bm{d}_{\mathrm{prior}}$ 做正交分解，得到无量纲的先验负载因子 $\lambda$ 和上下文分支 $\bm{y}_{\mathrm{context}}$，并在数学上等价于回火贝叶斯更新；在干预阶段，通过乘性系数 $\alpha$ 缩放 $\lambda$ 即可直接调控模型在训练先验与上下文推理之间的权重。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["反嵌入矩阵 W + Pile 语料词频"] --> B["离线线性回归提取先验方向<br/>中心化 OLS 闭式求解 d_prior"]
    B --> C["正交分解与回火贝叶斯解读<br/>y = λ d_prior + y_context"]
    X["推理时最终预测隐状态 y"] --> C
    C -->|只读分析| D["先验负载因子 λ 追踪<br/>上下文动态 / 规模律 / 后训练对比"]
    C -->|推理干预| E["推理时先验负载重校准<br/>y(α) = αλ d_prior + y_context"]
    E --> F["重校准后的下一词元分布"]
```

### 关键设计

**1. 离线线性回归提取先验方向：零前向传播还原反嵌入中的 Unigram 几何**

为了摆脱依赖大规模前向传播或逐神经元消融的定位方式，作者直接从反嵌入矩阵 $\bm{W}$ 与语料统计中提取先验方向。具体而言，作者流式读取未受版权限制的 Pile 语料（`monology/pile-uncopyrighted`），用各模型自带分词器统计词元频次；考虑到 BPE 词表尾部存在大量低频未充分训练的词元，分析被限定在覆盖最常见 $c=0.7$ 比例词表的子集 $\mathcal{V}_c$ 上，并在此支撑集上归一化得到经验分布 $\bm{p}_{\mathrm{unigram}}$。由于 softmax 对 logits 平移常数不变，作者先在 $\mathcal{V}_c$ 上分别对反嵌入子矩阵与对数词频向量做去均值中心化（记为 $\widetilde{\bm{W}}$ 与 $\widetilde{\bm{\ell}}$），再求解无约束普通最小二乘问题：

$$\bm{d}_{\mathrm{prior}} := \arg\min_{\bm{d}'} \left\|\widetilde{\bm{\ell}} - \widetilde{\bm{W}}\bm{d}'\right\|_2^2$$

求解后将其写为 $\bm{d}_{\mathrm{prior}} = \beta \hat{\bm{d}}_{\mathrm{prior}}$（其中 $\beta = \|\bm{d}_{\mathrm{prior}}\|_2$ 为尺度，$\hat{\bm{d}}_{\mathrm{prior}}$ 为单位方向）。由于所测模型的 $\widetilde{\bm{W}}$ 在数值上均为列满秩，正规方程保证了该解不仅唯一，而且残差与 $\widetilde{\bm{W}}$ 的列空间严格正交——也就是说，不存在任何其他方向能通过反嵌入线性提取出额外的 Unigram 信息。为了在概率空间而非仅在对数空间检验还原质量，作者定义归一化 KL 散度 $\mathrm{nKL} := D_{\mathrm{KL}}(\bm{p}_{\mathrm{unigram}} \| \bm{p}_{\mathrm{prior}}) / D_{\mathrm{KL}}(\bm{p}_{\mathrm{unigram}} \| \bm{p}_{\mathrm{uniform}})$，其中 $\bm{p}_{\mathrm{prior}} = \operatorname{softmax}(\bm{W}\bm{d}_{\mathrm{prior}})$；$\mathrm{nKL}=0$ 表示精确还原，$=1$ 表示退化为均匀分布。

**2. 正交分解与回火贝叶斯解读：赋予先验负载因子 $\lambda$ 跨模型可比的概率含义**

仅找到一个几何方向还不够，因为不同模型的残差流范数和反嵌入尺度各异，原始内积无法直接跨模型比较。作者将最终预测隐状态 $\bm{y}$ 沿 $\bm{d}_{\mathrm{prior}}$ 做正交分解为 $\bm{y} = \lambda \bm{d}_{\mathrm{prior}} + \bm{y}_{\mathrm{context}}$（满足 $\bm{y}_{\mathrm{context}} \perp \bm{d}_{\mathrm{prior}}$），其中先验负载因子定义为 $\lambda := \hat{\bm{d}}_{\mathrm{prior}}^{\top}\bm{y} / \beta$。除以拟合范数 $\beta$ 恰好消去了残差流与权重尺度的影响，使 $\lambda$ 成为无量纲标量。

将分解式左乘 $\bm{W}$ 并取 softmax，利用反嵌入的线性性质与归一化常数消去，即可得到精确的回火贝叶斯（tempered Bayesian）因式分解：

$$p_\theta(w \mid \mathrm{context}) \propto p_{\mathrm{prior}}(w)^{\lambda} L_{\mathrm{context}}(w) \approx p_{\mathrm{unigram}}(w)^{\lambda} L_{\mathrm{context}}(w)$$

其中 $L_{\mathrm{context}}(w) := \exp[(\bm{W}\bm{y}_{\mathrm{context}})_w]$ 是可独立于先验调节的上下文似然。这一几何到概率的严格映射让 $\lambda$ 直接对应先验的幂指数：$0 < \lambda < 1$ 软化先验，$\lambda = 1$ 对应标准贝叶斯更新，$\lambda > 1$ 锐化先验，$\lambda = 0$ 彻底关闭先验，而 $\lambda < 0$ 则反转先验排序——主动压制高频词并抬升低频词（相当于模型内部自发实现了类似对比解码或反语言模型的先验扣除）。此外，将 $\hat{\bm{d}}_{\mathrm{prior}}$ 展开到标准神经元基下表明它是一个分布式的群体编码而非单个神经元，从而把前人的“词频神经元”统一解释为向 $\bm{d}_{\mathrm{prior}}$ 写入投影的执行器。

**3. 推理时先验负载重校准：不改上下文表征的因果调控旋钮**

为了验证 $\lambda$ 不仅是伴随现象、而是真正驱动生成行为的因果变量，作者设计了极简的推理时干预：在每个生成步，保持与先验正交的上下文分量 $\bm{y}_{\mathrm{context}}$ 完全不变，仅对先验负载做乘性缩放：

$$\bm{y}(\alpha) := \alpha \lambda \bm{d}_{\mathrm{prior}} + \bm{y}_{\mathrm{context}}$$

当 $\alpha < 1$ 时削弱模型对 Unigram 先验的依赖，推动模型更依赖上下文似然；当 $\alpha > 1$ 时则放大先验。作为严格的特异性对照，实验同时沿一条随机单位方向施加同等幅度的投影缩放；在 WikiText 位置 299 上，作者还通过直接把 $\lambda_0$ 覆写为目标值 $\lambda^*$ 来验证输出分布到 $\bm{p}_{\mathrm{unigram}}$ 的 KL 散度是否随 $\lambda^*$ 单调变化。

### 一个完整示例
以 GSM8K 中一道生日派对分饼干的应用题为例（Llama-3.2-3B-Instruct，8-shot 贪婪 CoT 解码）：在共享前缀“There are 4 friends”之后，未干预模型（$\alpha=1$）在下一步预测中给出了高频标点逗号作为最高概率词元，紧随其后的是高频连词“and”，而与题意紧密相关的词元“invited”虽然已经拥有 16% 的概率却排在其后。贪婪解码选了逗号，导致后续推理只把饼干分给 4 个朋友而遗漏了派对主人 Aku，算出错误答案 18。将先验缩放至 $\alpha=0.65$ 后，高频标点和虚词的先验加权被压低，“invited”跃升为概率第一的词元，模型随即在分叉路径中将主人计入总人数，正确得出答案 15。这说明降低 $\lambda$ 并非凭空注入推理能力，而是把模型原本已经算出来、却被高频词先验压制住的上下文推导释放了出来。

## 实验关键数据

### 主实验
首先，在 4 大模型家族（Llama、Gemma、Qwen、Pythia）、参数量跨越 410M 至 405B 的 14 个开源基座模型上，单方向 $\bm{d}_{\mathrm{prior}}$ 均能以极低误差还原 70% 词表覆盖下的 Pile Unigram 分布（全部模型 $\mathrm{nKL} \le 0.083$，对数空间 $R^2$ 达 0.749–0.915）：

| 模型 | 对数空间 $R^2$ | 归一化 KL ($\mathrm{nKL}$) | 备注 |
|------|----------------|-----------------------------|------|
| Llama 3.2-1B | 0.859 | 0.0649 | 1B 基座 |
| Llama 3.2-3B | 0.872 | 0.0561 | 3B 基座 |
| Llama 3.1-8B | 0.856 | 0.0646 | 8B 基座 |
| Llama 3.1-70B | 0.883 | 0.0698 | 70B 基座 |
| Llama 3.1-405B | 0.915 | 0.0370 | 最高 $R^2$ / 最低 $\mathrm{nKL}$ |
| Gemma 3-1B | 0.774 | 0.0823 | 最高 $\mathrm{nKL}$ |
| Gemma 3-4B | 0.833 | 0.0642 | 4B 基座 |
| Qwen 2.5-1.5B | 0.806 | 0.0733 | 1.5B 基座 |
| Qwen 2.5-3B | 0.814 | 0.0689 | 3B 基座 |
| Pythia 410M | 0.749 | 0.0745 | 最小规模模型 |
| Pythia 6.9B | 0.809 | 0.0558 | Pythia 最大规模 |

其次，在 GSM8K 前 1,536 道题（8-shot 贪婪 CoT）上对 3 个家族、9 个指令微调模型（1B–12B）进行推理时 $\alpha$ 扫描，以“剩余错误降低率”（净修正题数 / 基线错题数）衡量效果，所有模型在峰值 $\alpha$ 处均呈现正向改进，其中 Llama-3.2-3B-Instruct 与 Gemma-3-12B-Instruct 达到统计显著（双侧精确 McNemar 检验 $p<0.05$，未做 post-hoc 多重比较校正）：

| 模型 | 峰值 $\alpha$ | 基线准确率 | 峰值准确率 | 修正 / 破坏题数 | 剩余错误降低率 (%) | $p$ 值 |
|------|---------------|------------|------------|------------------|---------------------|--------|
| Llama 3.2 1B Instruct | 0.75 | 55.1% | 56.7% | 127 / 103 | $+3.5 \pm 2.2$ | 0.13 |
| Llama 3.2 3B Instruct | 0.65 | 87.7% | 89.4% | 66 / 39 | $+14.3 \pm 5.4$ | 0.011 |
| Llama 3.1 8B Instruct | 0.40 | 91.9% | 92.6% | 47 / 36 | $+8.9 \pm 7.3$ | 0.27 |
| Qwen 2.5 1.5B Instruct | 1.15 | 75.4% | 76.6% | 118 / 100 | $+4.8 \pm 3.9$ | 0.25 |
| Qwen 2.5 3B Instruct | 0.95 | 92.1% | 92.1% | 27 / 26 | $+0.8 \pm 6.0$ | 1.00 |
| Qwen3 8B (non-thinking) | 0.65 | 94.0% | 94.7% | 23 / 13 | $+10.9 \pm 6.5$ | 0.13 |
| Gemma 3 1B Instruct | 1.15 | 42.9% | 43.0% | 49 / 48 | $+0.1 \pm 1.1$ | 1.00 |
| Gemma 3 4B Instruct | 1.15 | 85.6% | 85.9% | 22 / 17 | $+2.3 \pm 2.8$ | 0.52 |
| Gemma 3 12B Instruct | 0.50 | 93.0% | 94.3% | 29 / 10 | $+17.8 \pm 5.8$ | 0.0034 |

### 消融实验
在 200 篇 WikiText 段落的晚期上下文（位置 250–299）上，作者成对比较了 13 个推理/数学后训练变体与其同架构基座模型的先验依赖度 $|\mathrm{mean}(\lambda)|$，下表汇总了覆盖四类后训练配方（R1 蒸馏、可验证奖励 RL、长 CoT SFT、数学继续预训练）的代表性结果：

| 基座模型 | 后训练变体 | 配方类型 | 基座 $|\mathrm{mean}(\lambda)|$ | 变体 $|\mathrm{mean}(\lambda)|$ | 降幅 (%) | 校正后 $p$ 值 |
|----------|------------|----------|-----------------------------------|-----------------------------------|----------|----------------|
| Llama 3.1 8B | R1-Distill Llama 8B | R1 蒸馏 | 0.17 | 0.036 | 79.1 | $7.4 \times 10^{-96}$ |
| Llama 3.1 70B | R1-Distill Llama 70B | R1 蒸馏 | 0.059 | 0.014 | 76.1 | $6.3 \times 10^{-12}$ |
| Qwen 2.5 1.5B | R1-Distill Qwen 1.5B | R1 蒸馏 | 0.98 | 0.49 | 50.1 | $4.0 \times 10^{-146}$ |
| Gemma 3 1B | Gemma 1B GRPO | GRPO RL | 0.82 | 0.44 | 46.7 | $9.5 \times 10^{-142}$ |
| Qwen 2.5 1.5B | Qwen 2.5 Math 1.5B | 数学继续预训练 | 0.98 | 0.59 | 39.9 | $1.3 \times 10^{-129}$ |
| Llama 3.2 3B | ThinkSFT 3B | 长 CoT SFT | 0.44 | 0.31 | 28.6 | $5.8 \times 10^{-169}$ |
| Llama 3.1 8B | SimpleRL Llama 8B | 可验证奖励 RL | 0.17 | 0.13 | 23.4 | $3.8 \times 10^{-98}$ |
| Llama 3.2 3B | FineMath 3B | 数学文本继续预训练 | 0.44 | 0.49 | -11.8 | $6.3 \times 10^{-12}$ |

### 关键发现
- **先验方向由训练涌现，且是分布式群体编码**：Pythia（410M–6.9B）在初始化步 0 的 $\mathrm{nKL}$ 接近 1（均匀空假设），训练几百到几千步内迅速下降一个数量级且不同规模曲线几乎重合；展开到标准神经元基后，Llama 与 Pythia 前 10 个坐标仅占 $\|\hat{\bm{d}}_{\mathrm{prior}}\|_2^2$ 的 15–34%，Gemma 与 Qwen 占 52–86% 且符号混杂，证实没有任何单一神经元垄断先验方向。
- **$\lambda$ 追踪的是上下文信息量，而非序列位置**：在连贯 WikiText 上 $\lambda$ 随上下文累积迅速下降并趋于模型相关平台期（Llama-3.1-70B 甚至穿过 0 变为负值）；若把词元打乱以破坏语义结构，$\lambda$ 在全部位置都保持高位；若在位置 100 或 200 拼接另一篇不相关文章，$\lambda$ 会在拼接点瞬间跳升，随后随新文章信息积累再度回落。
- **规模律显著超越高维随机正交效应**：基座模型的晚期 $|\lambda|$ 随隐层维度近似呈幂律下降，拟合指数为 $-2.01 \pm 0.22$（正文记作 $-2.0 \pm 0.2$），远陡于固定隐状态与 $\beta$、替换 200 条随机单位方向得到的空模型指数 $-0.79 \pm 0.04$；直到 405B 规模时观测值才接近随机空基线。
- **推理能力与低先验依赖呈双向关联**：13 个后训练变体中有 12 个显著降低了 $|\lambda|$（降幅 2.5%–79.1%，R1 蒸馏降幅最大），唯一上升的是无推理格式监督的 FineMath-3B（$-11.8\%$）；反过来，推理时削弱 $\lambda$ 能在 Llama-3.2-3B-Instruct 与 Gemma-3-12B-Instruct 上显著降低 GSM8K 错误率，而放大 $\lambda$ 或沿随机方向扰动都会导致性能停滞或恶化。
- **大模型呈现词元类别分叉现象**：在 Llama-3.1 8B/70B/405B 的反嵌入 PCA 中，带前导空格的整词（full-word）与子词（sub-word）分裂成两条清晰的词频分支，分别拟合可得到 $\bm{d}_{\mathrm{fullword}}$ 与 $\bm{d}_{\mathrm{subword}}$，提示模型内部可能存在多粒度的“先验层级”。

## 亮点与洞察
- **把“表示退化缺陷”重新诠释为贝叶斯先验机制**：以往工作把嵌入空间中的词频主成分当成各向异性噪声去消除，本文通过精确的回火贝叶斯因式分解证明它是模型在不确定时退回 Unigram 先验的几何基底，视角转换极具启发性。
- **零前向传播的闭式提取与跨模型可比标尺**：仅靠反嵌入矩阵和语料词频解一次普通最小二乘就能唯一提取 $\bm{d}_{\mathrm{prior}}$，并用范数 $\beta$ 校准出无量纲指数 $\lambda$，既省去了搜索数万个神经元的成本，又让不同家族和参数量模型的先验依赖可以直接横向对比。
- **统一了词频神经元与解码期先验抑制两类现象**：任何 MLP 神经元、注意力头或外部 steering 向量只要向 $\bm{d}_{\mathrm{prior}}$ 写入分量就能调控先验；而 Llama-3.1-70B 在富上下文下自发进入 $\lambda<0$ 区间，恰好对应分类器无引导（CFG）和对比解码中手动扣除先验的做法。
- **潜在的训练诊断与幻觉监测工具**：$\mathrm{nKL}$ 无需前向传播即可监控预训练早期反嵌入对统计先验的吸收进程；而逐词元的 $\lambda$ 提供了模型回退到训练统计的实时内部信号，可自然迁移到幻觉检测与自适应推理控制。

## 局限与展望
- **架构与语料假设受限**：实验仅覆盖以英文为主的稠密解码器 LLM，尚未验证混合专家（MoE）等架构；且所有模型统一用 `monology/pile-uncopyrighted` 近似各自的真实预训练 Unigram 分布，对闭源或高度定制语料的模型可能引入偏差。
- **仅在最终隐状态定义与干预 $\lambda$**：当前的分解和缩放均作用在最后一层反嵌入之前，未刻画中间各层残差流如何逐步写入或擦除 $\bm{d}_{\mathrm{prior}}$，因此推理干预无法利用多层协同动力学。
- **下游干预的跨模型一致性与检验严格性不足**：GSM8K 的 9 模型扫描中虽全部峰值偏正，但仅 2 个模型达到未校正的 $p<0.05$ 显著性，且 Qwen2.5 系列在强衰减 $\alpha$ 下准确率反而明显下降，峰值 $\alpha$ 也是事后选取的；未来需要在更多推理基准上建立自适应或交叉验证的 $\alpha$ 选取机制，并深入探索多粒度先验层级与幻觉检测应用。

## 相关工作与启发
- **vs Token Frequency Neurons (Stolfo et al., 2024)**：前者通过大规模搜索和消融定位调控输出向词频偏移的单个 MLP 神经元；本文指出先验本身编码在反嵌入矩阵的单一分布式方向 $\bm{d}_{\mathrm{prior}}$ 中，词频神经元只是向该方向写入投影的执行器，且本文的闭式 OLS 提取无需任何前向传播。
- **vs Representation Degeneration (Gao et al., 2019; Mu & Viswanath, 2018)**：前者将嵌入空间的狭锥几何与词频主成分视为需要后处理消除的退化问题；本文证明这一词频梯度正是实现可调 Unigram 贝叶斯先验的功能性几何结构。
- **vs Contrastive Decoding / Surface Form Competition (Li et al., 2023; Holtzman et al., 2021)**：这类方法在解码期通过额外弱模型或启发式除法抑制高频词先验；本文将其统一对应为 $\lambda < 0$ 的回火先验区间，既揭示了大模型在富上下文中已自发学会该行为，也给出了无需额外模型的单向量干预手段。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将反嵌入词频几何与回火贝叶斯推理严格打通，用极简的一维正交分解统一了多个分散现象。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 4 大模型家族、410M–405B 规模、训练动态、13 个后训练变体与随机方向对照，仅下游任务限于 GSM8K 且部分显著性偏弱。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导干净克制，从几何直觉到概率解释再到因果验证层层递进，可读性极高。
- 价值: ⭐⭐⭐⭐⭐ 提供了零前向传播的先验诊断工具和跨模型可比的内部标量 $\lambda$，对可解释性、推理调控与幻觉研究均有直接启发。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Towards interpreting any residual stream direction by scaling activation inversion](towards_interpreting_any_residual_stream_direction_by_scaling_activation_inversi.md)
- [\[AAAI 2027\] The Direction-Radius Law](../../AAAI2027/interpretability/the_direction-radius_law.md)
- [\[ICLR 2027\] dattri-LLM: A Unified and Efficient Library for Training Data Attribution at LLM Scale](dattri-llm_a_unified_and_efficient_library_for_training_data_attribution_at_llm_.md)
- [\[ICLR 2026\] Learning to See Before Seeing: Demystifying LLM Visual Priors from Language Pre-training](../../ICLR2026/interpretability/learning_to_see_before_seeing_demystifying_llm_visual_priors_from_language_pre-t.md)
- [\[ICLR 2027\] Causal and Interpretable Structures in LLM Compositional Tasks](causal_and_interpretable_structures_in_llm_compositional_tasks.md)

</div>

<!-- RELATED:END -->
