---
title: >-
  [论文解读] Clock Diffusion: Efficient Semi-Autoregressive Continuous Diffusion Language Models
description: >-
  [ICLR 2027][LLM 其他][连续扩散语言模型] 本文提出 Clock Diffusion 框架，通过位置相关的局部时钟噪声调度构建半自回归连续扩散语言模型（ClockDLMs），为连续扩散文本生成解锁了任意长度解码、KV 缓存复用与 Cache Grab 加速采样，在 OpenWebText 上取得 19.5 的变分困惑度（超越块级离散扩散 BD3LM），并在 GSM8K 上结合自推测解码以 35.5 NFEs 达到 67.6% pass@1，超过自回归基线。
tags:
  - "ICLR 2027"
  - "LLM 其他"
  - "连续扩散语言模型"
  - "半自回归生成"
  - "位置相关噪声调度"
  - "KV 缓存"
  - "自推测解码"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_nlp/clock_diffusion_efficient_semi-autoregressive_continuous_diffusion_language_mode/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_nlp/clock_diffusion_efficient_semi-autoregressive_continuous_diffusion_language_mode/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Clock Diffusion: Efficient Semi-Autoregressive Continuous Diffusion Language Models

**会议**: ICLR 2027  
**arXiv**: [2610.00894](https://arxiv.org/abs/2610.00894)  
**OpenReview**: [https://openreview.net/forum?id=6mobCb4hQ7](https://openreview.net/forum?id=6mobCb4hQ7)  
**领域**: LLM 其他  
**关键词**: 连续扩散语言模型, 半自回归生成, 位置相关噪声调度, KV 缓存, 自推测解码  
**网页版**: [https://papernotes.org/ICLR2027/llm_nlp/clock_diffusion_efficient_semi-autoregressive_continuous_diffusion_language_mode/](https://papernotes.org/ICLR2027/llm_nlp/clock_diffusion_efficient_semi-autoregressive_continuous_diffusion_language_mode/)  

## 一句话总结
本文提出 Clock Diffusion 框架，通过位置相关的局部时钟噪声调度构建半自回归连续扩散语言模型（ClockDLMs），为连续扩散文本生成解锁了任意长度解码、KV 缓存复用与 Cache Grab 加速采样，在 OpenWebText 上取得 19.5 的变分困惑度（超越块级离散扩散 BD3LM），并在 GSM8K 上结合自推测解码以 35.5 NFEs 达到 67.6% pass@1，超过自回归基线。

## 研究背景与动机
将扩散模型引入文本等离散数据一直存在两条技术路线：一条直接在离散状态空间定义掩码或均匀加噪（如 SEDD、MDLM、BD3LM），另一条把词元映射到连续嵌入空间再施加高斯扩散（如 Diffusion-LM、Plaid、RePlaid）。近期 RePlaid、LangFlow、FLM 等工作让全序列连续扩散语言模型（DLM）在困惑度上重新追平了全序列离散扩散，但它们在工程落地与生成质量上仍然存在明显短板：全序列模型必须预先固定生成长度，无法支持任意长度生成，也无法在 Transformer 推理中复用 KV 缓存，且在似然界和下游推理任务上依然落后于自回归（AR）模型和半自回归（SAR）离散扩散模型。

这一困境背后的核心矛盾在于：全序列同步去噪让序列中所有位置共享同一个全局噪声时间，导致靠前词元在整条序列完全去噪前始终处于变化状态，无法冻结为只读的 KV 缓存；即便借鉴 BD3LM 的块级半自回归思路，也必须等整个块的所有位置同步完成去噪后才能一次性提交缓存，难以兼顾灵活的左到右增量生成与高吞吐并行采样。另一方面，视频生成领域虽然已有 Rolling Diffusion、Diffusion Forcing 等位置相关噪声调度，但这些方法面向连续信号，既未给出面向离散语言建模的完整变分下界，也缺乏高效向量化训练和适配 KV 缓存的推理算法。

本文的切入点是用“局部时钟”解耦全局扩散时间与各词元位置的噪声进度：每个位置拥有按相位偏移的局部时钟，从而自然将序列划分为已完成、正在去噪（awake）与尚未开始（snoozed）三部分。**核心 idea：通过位置相关的局部时钟构建滑动窗口半自回归连续扩散框架 Clock Diffusion，使干净前缀严格遵循因果注意力并支持逐步写入 KV 缓存，再叠加基于置信度早提交与自推测解码的 Cache Grab 采样器，同时突破连续扩散语言模型的似然界上限与推理效率瓶颈。**

## 方法详解

### 整体框架
Clock Diffusion 从连续嵌入空间的高斯扩散出发，为每个词元位置分配一个带相位偏移的局部时钟，使模型在训练和推理时都只需聚焦于当前活跃的去噪窗口，并将已完成位置冻结为干净前缀。具体而言，框架包含四个紧密衔接的环节：先由位置相关局部时钟定义滑动窗口（或块级）半自回归前向与反向过程，再在长度为 $2L$ 的拼接序列上利用因果前缀掩码完成单次前向的向量化训练，推理时通过融合缓存与去噪的自定义注意力掩码在每步动态推进窗口并更新 KV 缓存，最后借助 Cache Grab 采样器提前提交高置信度或通过自回归校验的前缀词元，在保留未提交词元去噪进度的前提下大幅压缩函数评估次数（NFE）。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入序列 / Prompt"] --> B["位置相关局部时钟与滑动窗口<br/>相位偏移划分已完成 / 活跃 / 休眠集合"]
    B --> C["2L 向量化训练与无偏变分评估<br/>干净前缀因果掩码 + 窗口内随机升序时间"]
    C --> D["融合 KV 缓存与去噪的半自回归采样<br/>单次前向同步写入新提交词元与去噪活跃窗"]
    D --> E["Cache Grab 加速采样器<br/>置信度早提交 / 自推测校验并保留未提交进度"]
    E -->|仍有未完成词元| D
    E -->|遇到 EOS 或达上限| F["输出变长文本"]
```

### 关键设计

**1. 位置相关局部时钟与滑动窗口参数化：用相位偏移解耦各词元的去噪进度**

为了打破全序列连续扩散同步加噪的限制，作者为每个位置 $\ell \in \{1,\dots,L\}$ 定义局部时钟 $u^\ell(t) := \operatorname{clip}_{[0,1]}(rt - \varphi(\ell))$，其中 $\varphi(\ell) \ge 0$ 是该位置的“抢跑相位”，全局时间缩放因子 $r := \max_{\ell'} \varphi(\ell') + 1$。局部时钟随全局时间 $t$ 从 $1$ 降到 $0$ 时，序列在任意一步 $t \to s$ 被划分为两类互不相交的位置：局部时间发生变化的活跃集（awake）$\mathcal{A}_{s|t} = \{\ell \mid u^\ell(s) < u^\ell(t)\}$，以及局部时间静止的休眠集（snoozed）$\mathcal{Z}_{s|t}$。当某位置局部时间未推进时，前向转移核退化为狄拉克测度 $\delta(\mathbf{z}_t^\ell - \mathbf{z}_s^\ell)$，因此其真实后验同样保持不变并在变分下界的 KL 散度中精确抵消——模型无需为已完成词元或尚未启动的未来词元计算去噪损失。

通过选择不同的相位函数 $\varphi(\ell)$，同一套框架可统一涵盖全序列（$\varphi(\ell)=0$）、块级（B-ClockDLM）与滑动窗口（ClockDLM）三种范式。块级版本虽然能复现连续空间版的 BD3LM，但仍需等待整块 $S$ 个词元同时归零才能刷新缓存；滑动窗口版本将相位设为 $\varphi_{\text{SW}}(\ell) = (L-\ell)/S$，从而得到如下局部时钟：

$$u_{\text{SW}}^\ell(t) := \operatorname{clip}_{[0,1]}\!\left(\frac{(L+S-1)t + \ell - L}{S}\right)$$

此时任意时刻活跃窗口宽度不超过 $S$，相邻位置进度交错，且任意两位置的相位差 $G_\varphi(\ell,\ell') = (\ell-\ell')/S$ 在严格意义上呈左到右偏序。这一偏序带来了最关键的结构收益：干净词元之间的注意力从块因果退化为纯词元级因果注意力，使推理阶段随时可以提交并缓存活跃窗口最左侧的任意长度前缀，不必等待窗口右侧词元去噪完成。

**2. 2L 向量化训练与无偏变分评估：在单次前向中同时支持不规则步幅训练与精确似然估计**

由于不同位置所依赖的已完成干净前缀各不相同，朴素实现无法在一次前向中并行计算整条序列的去噪损失。作者借鉴 BD3LM 的向量化思路，把长度为 $L$ 的干净嵌入与长度为 $L$ 的加噪嵌入拼接为 $2L$ 序列，并将加噪半区切分为若干互不重叠的 $S$ 宽窗口组。对应的 $2L \times 2L$ 注意力掩码分为四个象限：干净对干净为纯词元因果掩码（块级版本为块因果），干净不看加噪，加噪对干净只关注严格位于当前窗口之前的干净前缀，加噪对加噪仅在同组 $S$ 个位置内部做双向注意力。

滑动窗口训练面临两个独有细节。第一，若严格按理论时钟以固定间隔 $1/S$ 分配窗口内时间，模型在推理启用 Cache Grab 提前提交不同数量词元时会遇到训练未见的时间间隔；因此作者在训练时为每个位置独立采样 $t^\ell \sim \mathcal{U}[0,1]$，再在每个宽度为 $S$ 的组内按升序排列，既保持左净右噪的单调性，又让模型适应任意变长步幅。第二，滑动窗口精确重构损失要求每个位置在局部时间归零时看到其后 $S-1$ 个按 $j/S$ 交错加噪的词元，逐位计算需要 $L$ 次前向；训练时改用全序列干净端点（$u^\ell=0$）的廉价代理交叉熵，验证时则通过均匀随机采样窗口偏移 $\rho \in \{0,\dots,S-1\}$、按 $u^\ell = j(\ell)/S$ 构造真实交错窗口并仅对组首词元的交叉熵乘以 $S$，得到精确重构损失的无偏蒙特卡洛估计。

**3. 融合 KV 缓存与去噪的半自回归采样：消除每步写入缓存的额外前向开销**

在滑动窗口采样中，令每个词元获得 $N$ 步去噪预算，则标准模式总共需要 $T = (L+S-1)N/S$ 次去噪调用（当 $N=S$ 时平均每步提交 1 个左侧词元；当 $N < S$ 时将每 $S/N$ 个相邻位置编为同钟队列同步推进）。由于已完成词元集合 $\mathcal{C}_t$ 此后不再改变，其键和值只需计算一次便可永久留在 KV 缓存中。

但如果按朴素算法在每次去噪后再单独跑一次干净词元前向来写入 KV 缓存，滑动窗口每步提交 1 个词元就会让模型调用次数翻倍。作者将缓存写入与下一步去噪融合进同一次前向：把刚刚解码提交的干净词元 $\mathbf{x}^{\mathcal{C}_{s|t}}$ 与下一轮活跃的加噪词元 $\mathbf{z}_s^{\mathcal{A}_{s|t}}$ 拼接后共同输入 Transformer，并配合定制注意力掩码——新提交的干净词元只关注已有 KV 缓存以及自身因果前缀，绝不关注右侧加噪词元，从而保证写入缓存的键值与独立前向完全一致，同时活跃加噪词元能立刻看到刚提交的干净词元。

**4. Cache Grab 加速采样器（置信度早提交与自推测解码）：打破固定时钟束缚并保留连续去噪进度**

标准时钟采样要求每个位置耗尽全部 $N$ 步才提交，但许多词元在远未走完预算前分布就已经高度收敛。借助滑动窗口干净前缀的因果注意力特性，作者提出两类直接从活跃窗口左侧“抓取”额外词元入缓存的 Cache Grab 采样器：

第一种是免训练的 **Cache Grab-Confidence**：每步去噪后，检查活跃窗口内各位置最高概率词元的 softmax 概率；只要某位置预算耗尽（$k^\ell = N$）或置信度达到阈值 $\eta$ 即视为合格，采样器一次性提交从窗口最左端起最长的连续合格前缀并写入 KV 缓存。剩余未提交位置保留各自的连续隐状态和已累积步数整体左移，右侧空位由高斯先验新采样补齐。相比离散扩散的任意位置解掩码，这种左前缀提交与因果 KV 缓存天然兼容。

第二种是 **Cache Grab-SSD（自推测解码）**：作者注意到滑动窗口的 $2L$ 掩码与混合 AR + 扩散训练掩码完全同构，只需在训练时于干净半区额外叠加权重为 1.0、与扩散输出头共享参数的自回归语言模型损失，即可让同一模型兼具扩散起草与自回归验证两种模式。推理时每轮执行两次前向：先以扩散模式对活跃窗口生成草稿，再以因果 AR 模式验证草稿，提交草稿与 AR 预测一致的最长前缀外加首个分歧处的 AR 修正词元（每轮保证提交 $1$ 到 $|\mathcal{A}|$ 个词元，输出分布与纯 AR 贪心解码一致）。与离散自推测解码（如 Nemotron-Labs-Diffusion）直接丢弃被拒草稿并重置为 `[MASK]` 不同，Cache Grab-SSD **完整保留未提交位置的连续隐状态与去噪进度**，并将新补入先验词元的局部时钟均匀错开分布在最新保留位置时间 $u_b$ 与 $1 - 1/N$ 之间，维持窗口左净右噪的结构。

### 一个完整示例
假设窗口宽度 $S=4$、单位置预算 $N=4$，模型已生成并缓存了 4 个干净词元，当前活跃窗口包含位置 5、6、7、8，其局部时钟分别为 $(0.25, 0.50, 0.75, 1.00)$。在标准 ClockDLM 采样下，一次前向去噪后位置 5 时钟归零并提交，位置 6、7、8 时钟推进为 $(0.25, 0.50, 0.75)$，位置 9 以 $1.00$ 从高斯先验进入右端；下一次前向把干净词元 5 与活跃窗 $[6,7,8,9]$ 拼接计算，一次性完成词元 5 的 KV 写入和 4 个活跃词元的去噪。

若开启 Cache Grab-Confidence（设 $\eta=0.8$），假设本步去噪后位置 5 归零、位置 6 的最高词元概率为 0.92、位置 7 为 0.65、位置 8 为 0.91，则连续合格的左前缀为 $\{5, 6\}$（位置 8 虽超阈值但被位置 7 阻断）。系统立刻将 $\{5, 6\}$ 写入 KV 缓存，保留位置 7、8 当前的连续隐状态与已去噪步数并左移至窗头，同时在右侧补入位置 9、10。若改用 Cache Grab-SSD，扩散前向先为 $[5,6,7,8]$ 产出 4 个草稿词元，紧接着 AR 前向校验发现前 2 个一致、第 3 个分歧，于是直接提交前 2 个草稿加第 3 个 AR 修正词元共 3 个词元，仅保留位置 8 的去噪进度，再把新补入的 3 个位置均匀交错排布在位置 8 与 $1-1/N$ 之间进入下一轮。

### 损失函数 / 训练策略
ClockDLM 采用连续时间极限（$T \to \infty$）下的变分上界作为优化目标，由先验项 $\mathcal{L}_{\text{prior}}$、滑动窗口重构项 $\mathcal{L}_{\text{recons}}^{\infty,\text{SW}}$ 和连续时间扩散项三部分组成，其中核心扩散损失在局部时钟下的形式为：

$$\mathcal{L}_{\text{diffusion}}^{\infty,\text{SW}} = \frac{L+S-1}{S}\int_{0}^{1}\mathbb{E}_{q(\mathbf{z}_t^{1:L}\mid\mathbf{x}^{1:L})}\!\left[\sum_{\ell\in\mathcal{A}_{t^+}}-\frac{1}{2}\mathrm{SNR}'(u^\ell(t))\,\|\mathbf{e}^\ell - \mathbf{e}_\theta^\ell(\mathbf{z}_t^{\mathcal{A}_{t^+}}, \mathbf{x}^{\mathcal{C}_t})\|_2^2\right]dt$$

在具体实现上，ClockDLM 继承了 RePlaid 的关键训练配方并加入了重要稳定化改动：词元嵌入采用维度 $d=16$ 且行向量 $L^2$ 归一化的可学习瓶颈矩阵 $E \in \mathbb{R}^{V\times d}$；噪声调度采用方差保持的负对数信噪比参数化 $\gamma_t = -\log\mathrm{SNR}(t)$ 并联合学习（OpenWebText 用单调 MLP 且端点可学，TinyGSM 与 CNN/DailyMail 用 32 节点单调对数斜率样条且固定端点以提升条件生成稳定性）；去噪网络预测词表 logits 后叠加解析高斯对数似然先验 $\pi_t^\ell = \frac{\alpha_t^\ell}{(\sigma_t^\ell)^2} E \mathbf{z}_t^\ell$，并引入 **soft-capping**（$\kappa=30$）得到 $\mathbf{x}_\theta^\ell = \mathrm{softmax}(\kappa\tanh(h_\theta^\ell/\kappa) + \pi_t^\ell)$。此外，训练中对每批 25% 样本施加自条件（self-conditioning），并按重构项与扩散项损失标准差的滑动估计动态切分全局 batch，使单步只需一次主干前向即可无偏估计两项损失。

## 实验关键数据

### 主实验
作者在无条件语言建模（OpenWebText，12 层 DiT，1M 步，$L=1024$）、数学代码推理（TinyGSM 训练、GSM8K 零样本 pass@1 评测，12 层 DiT，250k 步，$L=512$）和文本摘要（CNN/DailyMail，从零训练的 28 层 Qwen3 架构小模型，$L=768$）三个基准上对比了自回归、离散扩散与连续扩散基线。

| 任务 / 基准 | 模型类别 | 代表模型与配置 | 核心指标 | 平均 NFEs/seq ($\downarrow$) |
|---|---|---|---|---|
| OpenWebText (PPL $\downarrow$) | 自回归 | Autoregressive Baseline | 17.5 | — |
| OpenWebText (PPL $\downarrow$) | 离散扩散 | MDLM / BD3LM ($S=16$) / BD3LM ($S=4$) | 23.1 / 22.3 / 20.7 | — |
| OpenWebText (PPL $\downarrow$) | 连续扩散 | Plaid / CADD / RePlaid | 24.4 / 23.1 / 21.3 | — |
| OpenWebText (PPL $\downarrow$) | 本文 | B-ClockDLM ($S=16$ / $S=4$) | 20.8 / 20.2 | — |
| OpenWebText (PPL $\downarrow$) | 本文 | **ClockDLM ($S=16$ / $S=4$)** | **20.6 / 19.5** | — |
| GSM8K (0-shot pass@1 $\uparrow$) | 自回归 | Autoregressive Baseline | 64.3% | 158.4 ± 48.7 |
| GSM8K (0-shot pass@1 $\uparrow$) | 离散扩散 | MDLM+SAR ($S=32$) / BD3LM ($S=32$) / SW-SetDLM | 53.1% / 61.8% / 52.0% | 184.1 / 177.7 / 174.1 |
| GSM8K (0-shot pass@1 $\uparrow$) | 连续扩散 | $\mathbb{S}$-FLM / FMLM+ (MDLM Init) / RePlaid | 18.0% / 34.7% / 44.5% | 1024.0 / 39.2 / 1025.0 |
| GSM8K (0-shot pass@1 $\uparrow$) | 本文 | B-ClockDLM ($S=32$) / ClockDLM ($S=32$) | 54.3% / 59.6% | 190.1 / 188.1 |
| GSM8K (0-shot pass@1 $\uparrow$) | 本文 | ClockDLM + Cache Grab-Conf. ($\eta=0.7$) | 60.0% | 59.5 ± 27.6 |
| GSM8K (0-shot pass@1 $\uparrow$) | 本文 | **ClockDLM + Cache Grab-SSD** | **67.6%** | **35.5 ± 21.6** |
| CNN/DailyMail (ROUGE-1/2/L $\uparrow$) | 自回归 | Autoregressive | 35.9 / 14.8 / 25.0 | 73.1 ± 13.4 |
| CNN/DailyMail (ROUGE-1/2/L $\uparrow$) | 离散扩散 | MDLM ($S=64$) / BD3LM ($S=32$) / SW-SetDLM ($S\le 64$) | 40.1 / 18.1 / 27.2；39.4 / 17.5 / 27.0；39.7 / 17.9 / 27.8 | 128.0 / 110.7 / 72.2 |
| CNN/DailyMail (ROUGE-1/2/L $\uparrow$) | 连续扩散 | RePlaid ($T=1024$ / $T=128$) | 32.2 / 12.7 / 22.1；30.4 / 11.1 / 20.7 | 1025.0 / 129.0 |
| CNN/DailyMail (ROUGE-1/2/L $\uparrow$) | 本文 | B-ClockDLM ($S=64$) / **ClockDLM ($S=32$)** | 34.3 / 12.7 / 22.9；**36.0 / 14.1 / 23.8** | 120.2 / **120.3** |

### 消融实验
下表汇总了 GSM8K 上关于滑动窗口 vs 块级结构、窗口大小 $S$、Cache Grab-Confidence 阈值 $\eta$ 以及联合 AR+扩散训练（均采用标准扩散采样评测以隔离训练目标贡献）的消融结果（来自正文与附录表 7、表 8）：

| 消融维度与配置 | NFEs/seq ($\downarrow$) | GSM8K pass@1 ($\uparrow$) | 说明 |
|---|---|---|---|
| B-ClockDLM ($S=32$, 标准采样) | 190.1 ± 47.3 | 54.3% | 块级同步去噪，精度比滑动窗口低 5.3 个百分点 |
| B-ClockDLM ($S=32$, Cache Grab-Conf. $\eta=0.7$) | 71.1 ± 33.7 | 53.4% | 需整块达标才提交，加速比 2.7×，掉点 0.9 |
| ClockDLM ($S=32$, 标准采样) | 188.1 ± 44.8 | 59.6% | 滑动窗口基线 |
| ClockDLM ($S=32$, Cache Grab-Conf. $\eta=0.85$) | 82.3 ± 32.0 | 58.8% | 2.3× 加速，精度接近无损 |
| ClockDLM ($S=32$, Cache Grab-Conf. $\eta=0.7$) | 59.5 ± 27.6 | 60.0% | 3.2× 加速且精度反超 0.4 个百分点 |
| ClockDLM ($S=64$, 标准 / $\eta=0.7$) | 219.1 / 78.4 | 55.6% / 53.6% | 更大窗口精度略降，2.8× 加速代价为 -2.0 |
| 仅扩散损失 vs 联合 AR+扩散 ($S=4$, 标准扩散采样) | 161.5 / 160.4 | 65.7% / 66.6% | 联合训练 +0.9，且标准扩散解码已超 AR 基线 (64.3%) |
| 仅扩散损失 vs 联合 AR+扩散 ($S=8$, 标准扩散采样) | 165.0 / 164.5 | 63.8% / 67.2% | 联合训练 +3.4 |
| 仅扩散损失 vs 联合 AR+扩散 ($S=32$, 标准扩散采样) | 188.1 / 187.4 | 59.6% / 63.5% | 联合训练 +3.9，NFE 基本不变 |
| 仅扩散损失 vs 联合 AR+扩散 ($S=64$, 标准扩散采样) | 219.1 / 219.5 | 55.6% / 61.3% | 联合训练在大窗口收益最大（+5.7） |

### 关键发现
- **首次在似然界上超越块级离散扩散**：在 OpenWebText 上，ClockDLM（$S=4$）将变分 PPL 压到 19.5，不仅大幅优于全序列连续扩散 RePlaid（21.3），还击败了同窗口的块级离散扩散 BD3LM（20.7），把与自回归基线（17.5）之间的差距缩小了约 38%。
- **滑动窗口全面优于块级连续扩散**：在相同窗口宽度下，ClockDLM 在 OWT 困惑度（$S=4$ 时 19.5 vs 20.2）、GSM8K 准确率（$S=32$ 时 59.6% vs 54.3%；$S=64$ 时 55.6% vs 49.1%）以及 Cache Grab-Conf. 的加速比（3.2× vs 2.7×）上均稳定胜过 B-ClockDLM，说明窗口内渐进左到右的去噪节奏比整块齐步去噪更契合语言建模。
- **联合 AR + 扩散训练存在显著正向互补**：即便推理时关闭 SSD、只用普通扩散采样，加入 AR 辅助损失也会在所有窗口宽度（$S\in\{4,8,16,32,64\}$）上稳定带来 +0.9 至 +5.7 个百分点的 GSM8K 精度提升，且在 $S=4,8$ 时仅凭标准扩散解码就超过纯 AR 基线。
- **连续扩散在摘要与低 NFE 开放生成上仍有短板**：在 CNN/DailyMail 上，ClockDLM（$S=32$）虽以约 8.5× 更少的 NFE 显著击败 RePlaid（ROUGE-1 36.0 vs 32.2）并追平 AR（35.9），但仍明显落后于 MDLM/BD3LM/SW-SetDLM 等离散掩码扩散模型（ROUGE-1 39.4–40.1）；而在 OpenWebText 的 MAUVE 评测中（附录 G.1），ClockDLM 在高 NFE（$\sim 512+$）优于 RePlaid，但在极低 NFE（如 256 步）下因均摊到每词元的去噪步数骤减（仅 $\sim 16$ 步）而落后于全序列 RePlaid。

## 亮点与洞察
- **用纯词元因果干净前缀打通“滑动窗口 + KV 缓存 + 变长早提交”**：通过局部时钟把干净半区掩码从块因果收紧为词元因果，不仅消除了块边界等待，还自然兼容了置信度前缀早提交与自推测校验，架构上与现有 Transformer KV 缓存设施无缝对接。
- **训练期窗口内随机升序时间采样**：作者没有机械照搬理论推导中的均匀 $1/S$ 间隔，而是预见到 Cache Grab 会产生不规则的提交步幅，改用随机采样再组内排序，使同一模型无需重训就能稳健支持免训练的置信度早提交加速。
- **Cache Grab-SSD 保留被拒位置的连续去噪进度**：离散自推测解码一旦验证失败只能把后续草稿重新打回 `[MASK]` 状态，白白浪费先前的起草计算；本文利用连续隐变量的渐进特性，直接保留未提交位置的潜变量和步数并重排新词元时钟，在保持与 AR 一致生成分布的同时拿到约 5× 吞吐提升。
- **面向滑动窗口的零额外开销无偏验证估计器**：面对精确滑动窗口重构损失需要 $L$ 次前向的计算障碍，利用均匀随机窗口偏移 $\rho$ 配合组首放大 $S$ 倍的蒙特卡洛估计，既保证了与变分下界理论严格对齐，又把评估开销控制在常数次前向内。

## 局限与展望
- **牺牲了任意顺序解码灵活性**：为了换取 KV 缓存与更高的语言建模质量，Clock Diffusion 强加了左到右的半自回归偏置，在需要全局填空、双向编辑或非左到右结构化生成的任务中会失去全序列扩散的自由度。
- **模型规模与预训练基础尚小**：所有实验均在较小规模模型上从零训练（12 层 DiT 约百兆级参数、28 层窄宽度 Qwen3 结构），尚未验证十亿级以上规模的扩展规律，也未探索从现有预训练 AR 或离散扩散权重继续微调迁移的可行性。
- **部分下游任务与极低步数区间的性能差距**：在 CNN/DailyMail 摘要任务上，ClockDLM 仍落后于同规模离散掩码扩散约 3–4 个 ROUGE-1 点；在极低总 NFE 预算下，滑动窗口分配到单词元的去噪步数偏少，如何结合少步流匹配（flow maps）或蒸馏进一步压缩单词元去噪步数值得深入研究。
- **未来方向**：作者提出向任意顺序滑动窗口（any-order sliding window）、更大参数规模、复用预训练 AR/离散扩散权重以及离散-连续混合参数化方向拓展。

## 相关工作与启发
- **vs RePlaid (Yang et al., 2026) / Plaid (Gulrajani et al., 2023)**：两者同属词元嵌入空间的高斯连续扩散语言模型，ClockDLM 直接继承了 RePlaid 的 $d=16$ 嵌入瓶颈、可学噪声调度、输出对数先验与 batch splitting；区别在于 RePlaid 为全序列固定长度模型、不支持 KV 缓存，而 ClockDLM 通过局部时钟滑动窗口与融合缓存采样实现了变长生成，并在 OWT（19.5 vs 21.3）和 GSM8K（59.6% vs 44.5%，叠加 SSD 后 67.6%）上全面领先。
- **vs BD3LM (Arriola et al., 2025a) / SW-SetDLM (Arriola et al., 2026)**：BD3LM 和 SW-SetDLM 在离散掩码扩散上引入了块级/集合级半自回归和 $2L$ 向量化训练；Clock Diffusion 将半自回归推广至连续高斯空间，用滑动窗口替代块级等待并把干净前缀变为纯因果掩码，在 OWT 困惑度上反超 BD3LM，在 GSM8K 叠加 Cache Grab-SSD 后超越 BD3LM 与 SW-SetDLM，但在 CNN/DailyMail 摘要上离散掩码扩散仍占优。
- **vs Rolling Diffusion (Ruhe et al., 2024) / Diffusion Forcing (Chen et al., 2024)**：这两项工作率先在视频等连续模态提出了位置相关/滚动噪声调度；本文将其适配到离散语言建模，补齐了包含重构项的完整变分下界推导，并针对 Transformer 语言模型设计了 $2L$ 向量化训练、融合 KV 缓存采样与 Cache Grab 加速算法。
- **vs Nemotron-Labs-Diffusion (Fu et al., 2026) / Fast-dLLM (Wu et al., 2025)**：两者在离散扩散中提出了置信度阈值解掩码与自推测解码（SSD）；本文将其改造为适配连续扩散滑动窗口的 Cache Grab-Confidence 与 Cache Grab-SSD，尤其在 SSD 中实现了对未提交词元连续去噪进度的保留而非重置。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将局部时钟滚动调度、向量化因果前缀训练与保留进度的自推测解码有机整合到连续扩散语言模型中，设计完整且有实质突破。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖似然、数学推理与摘要三类任务，消融维度扎实且报告了完整的 NFE 与标准差，但尚未验证大参数规模与预训练微调设定。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导严谨清晰，主体框架与附录实现细节（含无偏验证估计与融合缓存掩码）交代透彻，易于复现。
- 价值: ⭐⭐⭐⭐⭐ 首次让连续扩散语言模型具备任意长度生成、KV 缓存与超越块级离散扩散的似然界，为连续扩散走向实用化奠定了重要基线。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] On Trajectory-Aware Training for Masked Diffusion Language Models](on_trajectory-aware_training_for_masked_diffusion_language_models.md)
- [\[ICLR 2027\] Fine-Tuning Diffusion Language Models with Context Selection and Target Weighting](fine-tuning_diffusion_language_models_with_context_selection_and_target_weightin.md)
- [\[ICLR 2027\] Learned Relay Representations for Forward-Thinking Discrete Diffusion Models](learned_relay_representations_for_forward-thinking_discrete_diffusion_models.md)
- [\[ICLR 2027\] Online Class Posteriors for Interpretable and Controllable Discrete Diffusion](online_class_posteriors_for_interpretable_and_controllable_discrete_diffusion.md)
- [\[ICLR 2026\] Planner Aware Path Learning in Diffusion Language Models Training](../../ICLR2026/llm_nlp/planner_aware_path_learning_in_diffusion_language_models_training.md)

</div>

<!-- RELATED:END -->
