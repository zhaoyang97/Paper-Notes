---
title: >-
  [论文解读] WIRE: Weight Space Implicit Representation Encoding of Frozen Video LLMs
description: >-
  [ICLR 2027][VLM Efficiency][视频大语言模型] WIRE 在冻结的视频大语言模型前物理收缩视觉 token 序列，并利用超网络将丢弃的高分辨率视觉证据编码为临时低秩权重更新（LoRA）在 prefill 后合并回主干，以 $3.5\times$ 视觉压缩实现最高 $4.14\times$ prefill 加速，并在 9 个 256 帧视频问答评测设置上取得高效视频模型最高均分。
tags:
  - "ICLR 2027"
  - "VLM Efficiency"
  - "视频大语言模型"
  - "视觉 Token 压缩"
  - "超网络"
  - "动态 LoRA"
  - "推理加速"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/vlm_efficiency/wire_weight_space_implicit_representation_encoding_of_frozen_video_llms/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/vlm_efficiency/wire_weight_space_implicit_representation_encoding_of_frozen_video_llms/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# WIRE: Weight Space Implicit Representation Encoding of Frozen Video LLMs

**会议**: ICLR 2027  
**arXiv**: [2610.17355](https://arxiv.org/abs/2610.17355)  
**OpenReview**: [https://openreview.net/forum?id=rf7VAHwOvJ](https://openreview.net/forum?id=rf7VAHwOvJ)  
**领域**: VLM Efficiency  
**关键词**: 视频大语言模型, 视觉 Token 压缩, 超网络, 动态 LoRA, 推理加速  
**网页版**: [https://papernotes.org/ICLR2027/vlm_efficiency/wire_weight_space_implicit_representation_encoding_of_frozen_video_llms/](https://papernotes.org/ICLR2027/vlm_efficiency/wire_weight_space_implicit_representation_encoding_of_frozen_video_llms/)  

## 一句话总结
WIRE 在冻结的视频大语言模型前物理收缩视觉 token 序列，并利用超网络将丢弃的高分辨率视觉证据编码为临时低秩权重更新（LoRA）在 prefill 后合并回主干，以 $3.5\times$ 视觉压缩实现最高 $4.14\times$ prefill 加速，并在 9 个 256 帧视频问答评测设置上取得高效视频模型最高均分。

## 研究背景与动机
当前主流视频大语言模型（Video LLM）把采样后的视频帧编码成一大串视觉 embedding，与时间戳和问题文本拼接后直接喂给 decoder-only 语言模型。这种接口简单有效，但存在结构性开销：每一个视觉 token 在 prefill 阶段都要经过所有解码器层，推理时要常驻 KV cache，生成每一个输出 token 时还要被重新做一次注意力计算。因此视频一长，prefill 计算量、KV cache 显存和逐 token 解码延迟会同时膨胀。

现有高效视频语言模型主要沿着两条路压缩开销：要么在进入或穿过解码器时对视觉 token 做剪枝、合并、重采样或选帧（如 VisionZip、LongVU、DyCoke、BIMBA），要么保留序列但稀疏化视觉注意力或压缩 KV cache（如 VideoNSA、Video-XL-2、VL-Cache）。但无论哪种做法，所有保留下来的视觉证据都仍然停留在激活流（activation stream）里，每层解码器都要反复处理它们。一旦压缩率拉高，短短的视觉前缀就装不下细粒度计数、动作频次、时序推理或字幕对齐所需的细节，精度就会明显下滑。

WIRE 跳出了"所有信息必须留在激活序列里"的定式，尝试把视频条件化的部分计算从输入激活转移到权重空间。与成本随序列长度和输出步数增长的激活不同，临时权重更新在 prefill 阶段生成一次、合并进冻结主干之后，自回归解码阶段完全零额外算力开销。**核心 idea：将长视频输入拆分为"物理收缩后的少量载体 token（carrier tokens）+ 超网络基于被丢弃全分辨率特征生成的临时 LoRA 修正"，通过上下文蒸馏让冻结 Video LLM 在极短前缀下逼近全分辨率模型的输出分布。**

## 方法详解

### 整体框架
WIRE 面对一个完全冻结的视频语言模型（视觉编码器、多模态投影器和解码器参数 $\theta$ 均不更新），目标是构造更短的多模态前缀 $\widetilde{\mathbf{X}}$ 和按样本动态生成的权重修正 $\Delta\theta(V, q)$，使得 $f_{\theta+\Delta\theta(V,q)}(y \mid \widetilde{\mathbf{X}}) \approx f_{\theta}(y \mid \mathbf{X})$。整个流程分为三步：先用问题条件化的双向 Mamba2 扫描把每帧 $n_t$ 个全分辨率视觉 token 压缩成 $k_t$ 个载体 token；随后直接把未选中的视觉位置从解码器输入、注意力掩码与多模态旋转位置编码（MRoPE）中物理删除；最后在选定的解码器层上，超网络结合收缩后的隐状态与被删除的全分辨率视觉特征生成低秩 LoRA 更新，prefill 结束即合并入主干权重，解码阶段只跑普通冻结主干。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["冻结视觉编码器<br/>每帧 n_t 个全分辨率 token + 问题 Q"] --> B["问题条件化视觉压缩<br/>双线性初始化 + 双向 Mamba2 扫描"]
    B -->|载体 token C_t| C["物理序列收缩<br/>删除冗余位置并继承原 MRoPE"]
    B -->|全分辨率特征 F_t| D["视频条件化 LoRA 生成<br/>跨帧 Cross-Attn 读出 + 超网络产 A/B"]
    C -->|极短前缀进入冻结解码器| D
    D -->|prefill 后合并 ΔW 进主干| E["冻结主干自回归解码<br/>极短 KV Cache，零额外解码开销"]
```

### 关键设计

**1. 问题条件化视觉压缩：用双线性初始化与双向选择性扫描提炼载体 token**

单纯按局部空间池化或无问题感知地压缩帧特征，很容易把回答特定问题所需的关键细节扔掉。WIRE 先按各帧实际 token 数 $n_t$ 与参考帧长 $n_{\mathrm{ref}}$ 的比例分配载体预算 $k_t = \min\{n_t, \max\{1, \operatorname{round}(\frac{n_t}{n_{\mathrm{ref}}} k)\}\}$，并把 $h_t \times w_t$ 空间网格用无参数的二维双线性插值重采样到长宽比最接近的 $a_t \times b_t$ 网格，得到保留空间拓扑的初始载体 token。

接着，模型把每帧的初始载体均匀交错插入对应帧的全分辨率 token 中，并在整条序列的**首尾两端**都拼上问题和时间戳嵌入 $\mathbf{Q}$，输入一对参数独立的前向/反向 Mamba2 选择性状态空间块做残差更新。两端都放问题嵌入，保证无论正向还是反向扫描，每个载体 token 在至少一个方向上都紧邻问题信号；线性时间的状态空间扫描则让载体能以 $O(S)$ 复杂度融合跨帧上下文。扫描输出拆成两路：载体位置 $\mathbf{C}_t$ 进入解码器前缀，全分辨率位置 $\mathbf{F}_t$ 留在解码器外部供后续超网络查询。输出投影以极小标准差（$3\times 10^{-4}$）初始化，确保训练初期平稳延续双线性池化的合理起点。

**2. 物理序列收缩：从第一层解码器起彻底抹除冗余视觉位置**

如果只是把压缩特征拼在后面或在浅层之后才剪枝，前面几层的 prefill 计算和显存仍然吃满。WIRE 直接在进入解码器第 1 层之前做物理删减：把每帧原有的 $n_t$ 个视觉位置均分为 $k_t$ 个连续片段，只保留每个片段最后一个原始位置 $s_{t,j}$ 与所有文本位置，把这些代表位置的嵌入替换成对应载体 token $\mathbf{C}_t[j]$，序列总长从 $S$ 直接缩短到 $\widetilde{S} = S - n_{\mathrm{vis}} + \sum_{t=1}^T k_t$。

更重要的是，注意力掩码、时间戳、Qwen3-VL 的多模态旋转位置编码（MRoPE）以及早期层注入的 DeepStack 视觉特征都严格沿用同一套分段映射——载体 token 继承原始片段末尾的 MRoPE 坐标，DeepStack 特征按相同分段池化对齐。这让冻结解码器无需重新适应一套新位置分布，同时也使训练于 128 帧的模型能免微调外推到 256 乃至 1024 帧。

**3. 视频条件化 LoRA 生成：用超网络从被删全分辨率特征中做权重空间补救**

压缩掉大部分视觉位置后，激活流必然损失细粒度信息。WIRE 在选定的解码器层 $\ell \in \mathcal{A}$ 上引入超网络，从三个来源拼接出 $3d$ 维的条件向量 $\mathbf{g}^{(\ell)} = [\mathbf{v}^{(\ell)}; \mathbf{c}^{(\ell)}; \mathbf{q}^{(\ell)}]$：第一路是当前层所有载体 token 隐状态的均值 $\mathbf{v}^{(\ell)}$；第二路用共享的多头交叉注意力让每帧载体隐状态去查询**同一帧**留在解码器外的全分辨率特征 $\mathbf{F}_t$，再对所有载体取均值得到全分辨率读出 $\mathbf{c}^{(\ell)}$（按帧独立做交叉注意力既控制计算量，又通过 $1/N_C$ 归一化让尺度与帧数无关）；第三路直接取因果掩码下已看过前文视频与问题的最后一个问题 token 隐状态 $\mathbf{q}^{(\ell)}$。

超网络的双层主干将 $\mathbf{g}^{(\ell)}$ 映到低维隐向量 $\mathbf{z}^{(\ell)} \in \mathbb{R}^{d_z}$，再为该层每个受适配投影（Q/K/V/O 及 MLP 的 gate/up/down）通过独立映射头生成行归一化的低秩矩阵并投影出 LoRA 因子：

$$
\mathbf{Z}_m^{(\ell)} = \operatorname{RowNorm}\!\left(\operatorname{reshape}_{r \times d_z}\!\left(\mathbf{P}_m^{(\ell)}\mathbf{z}^{(\ell)}\right)\right),\quad \mathbf{A}_m^{(\ell)} = \mathbf{Z}_m^{(\ell)}\mathbf{U}_m^{(\ell)},\quad \mathbf{B}_m^{(\ell)} = \mathbf{Z}_m^{(\ell)}\mathbf{V}_m^{(\ell)}
$$

$$
\Delta\mathbf{W}_m^{(\ell)} = \frac{\alpha}{r}\left(\mathbf{B}_m^{(\ell)}\right)^{\top}\mathbf{A}_m^{(\ell)}
$$

通过将 $\mathbf{V}_m^{(\ell)}$ 零初始化，训练起步时所有 $\Delta\mathbf{W}_m^{(\ell)}$ 严格为零，模型无缝从冻结主干起步。在 prefill 阶段，低秩分支直接以 $(\mathbf{X}_{\mathrm{in}}\mathbf{A}^\top)\mathbf{B}$ 计算而不显式构造稠密大矩阵；prefill 一结束，因为更新仅依赖视频与问题前缀而与生成答案无关，系统直接把 $\Delta\mathbf{W}_m^{(\ell)}$ 加进冻结主干权重，自回归解码全程不调用超网络也不做低秩乘法，单条样本结束后再减去恢复原权重。

### 损失函数 / 训练策略
WIRE 采用自蒸馏形式的上下文蒸馏（context distillation），以同一冻结主干在未压缩全分辨率前缀 $\mathbf{X}$ 上的输出作为教师（无梯度），指导带收缩前缀 $\widetilde{\mathbf{X}}$ 和动态 LoRA 更新的学生网络。仅在回答 token 位置 $\mathcal{R}$ 上计算结合温度缩放 KL 散度与标准交叉熵的目标函数：

$$
\mathcal{L} = \frac{1}{|\mathcal{R}|}\sum_{r \in \mathcal{R}}\left[\tau^2 \operatorname{KL}\!\left(\mathbf{p}_r^{\mathrm{T}} \,\|\, \mathbf{p}_r^{\mathrm{S}}\right) + \lambda \operatorname{CE}\!\left(\mathbf{u}_r^{\mathrm{S}}, y_r\right)\right]
$$

其中教师/学生概率分布 $\mathbf{p}_r^{\mathrm{T}}, \mathbf{p}_r^{\mathrm{S}}$ 使用温度 $\tau=1$，交叉熵锚定权重 $\lambda=0.1$。由于词表高达 151,936，训练时不物化全序列 logits，而是由冻结输出头仅在回答位置分块计算，且视觉编码器前向特征只算一次并 detach 复用。

实际配置以冻结的 Qwen3-VL-8B-Instruct（36 层、隐宽 4096、每帧基准 $n_{\mathrm{ref}}=56$ token）为主干，每 4 层适配一次（$\mathcal{A}=\{3,7,\dots,35\}$，共 9 层），LoRA 秩 $r=64$、缩放 $\alpha=128$、超网络隐宽 $d_z=256$。总可训练参数为 0.98B（超网络 763M、压缩器 203M、共享交叉注意力 16.8M）。在 LLaVA-Video-178K 的 165 万条视频问答样本上以 128 帧训练，AdamW 峰值学习率 $3\times 10^{-5}$、3% warmup、余弦衰减、有效 batch size 120、bfloat16 精度。

## 实验关键数据

### 主实验
在统一的 256 帧均匀采样、贪心解码协议下，WIRE 与重新评测的高效视频语言模型（BIMBA、Vamba、VideoNSA）及全分辨率参考主干 Qwen3-VL-8B 在 9 个短/长视频问答基准上的对比结果如下（单位：%）：

| 模型 | NextQA | PerceptionTest | MVBench | TOMATO | 短视频均分 | Video-MME | Video-MME-Sub | LongVideoBench | MLVU (test) | LVBench | 长视频均分 | 总均分 |
|------|--------|----------------|---------|--------|------------|-----------|---------------|----------------|-------------|---------|------------|--------|
| Qwen3-VL-8B (全上下文参考) | 83.4 | 72.7 | 68.7 | 35.7 | 65.1 | 71.4 | 75.2 | 62.4 | 57.6 | 58.0 | 64.9 | 65.0 |
| BIMBA | 80.9 | 65.8 | 59.6 | 24.0 | 57.6 | 63.3 | 66.4 | 57.7 | **53.9** | 43.3 | 56.9 | 57.2 |
| Vamba | 77.5 | **69.4** | 59.6 | 26.2 | 58.2 | 58.1 | 61.2 | 52.8 | 45.7 | 41.2 | 51.8 | 54.6 |
| VideoNSA | 77.1 | 56.7 | 57.0 | 22.7 | 53.4 | 59.4 | 61.9 | 52.2 | 41.3 | 41.8 | 51.3 | 52.2 |
| **WIRE ($k=16$)** | **81.8** | 66.7 | **62.8** | **30.9** | **60.6** | **66.2** | **67.5** | **60.4** | 52.0 | **44.0** | **58.0** | **59.1** |
| WIRE ($k=12$) | 79.6 | 66.2 | 60.9 | 29.3 | 59.0 | 64.1 | 66.5 | 59.6 | 52.5 | 42.0 | 56.9 | 57.9 |
| WIRE ($k=8$) | 80.0 | 65.4 | 60.6 | 28.7 | 58.7 | 63.8 | 66.3 | 58.8 | 51.9 | 40.0 | 56.2 | 57.3 |
| WIRE ($k=6$) | 79.9 | 63.4 | 60.0 | 28.4 | 57.9 | 62.0 | 65.5 | 58.6 | 50.1 | 41.3 | 55.5 | 56.6 |

在单张 B200 GPU（bfloat16、batch size=1）上的推理延迟实测表明，WIRE 的加速优势随帧数增加而持续拉大（prefill 不含视觉编码器，TTFT 含视觉编码器及压缩器/超网络/合并开销）：

| 帧数 | Base Prefill (ms) | WIRE $k=16$ Prefill (ms) | WIRE $k=6$ Prefill (ms) | Base TTFT (ms) | WIRE $k=16$ TTFT (ms) | Base Decode (ms/tok) | WIRE $k=16$ Decode (ms/tok) |
|------|-------------------|--------------------------|-------------------------|----------------|-----------------------|----------------------|-----------------------------|
| 128 | 180 | 54 ($3.33\times$) | 30 ($6.10\times$) | 274 | 162 | 18.8 | 19.7 |
| 256 | 369 | 110 ($3.35\times$) | 57 ($6.30\times$) | 550 | 323 | 18.9 | 18.8 |
| 512 | 851 | 228 ($3.73\times$) | 111 ($7.42\times$) | 1216 | 659 | 21.1 | 18.9 |
| 1024 | 2086 | 504 ($4.14\times$) | 238 ($9.04\times$) | 2819 | 1367 | 21.1 | 18.2 |

### 消融实验
论文通过两组精细消融分别验证了动态 LoRA 更新与双向压缩器的独立贡献。首先是**配对更新分析**（固定完全相同的收缩载体前缀、问题与解码规则，仅切换是否应用生成的 LoRA 更新）：

| 基准 / 敏感子集 | 丢弃更新 (Disc.) | 应用更新 (Appl.) | 差值 ($\Delta$) |
|-----------------|------------------|------------------|-----------------|
| Video-MME (整库) | — | — | **+3.96** |
| Video-MME — Counting | 40.67 | 44.03 | +3.36 |
| Video-MME — Law | 61.19 | 67.62 | +6.43 |
| MVBench (整库) | — | — | **+3.22** |
| MVBench — Action count | 46.33 | 51.83 | +5.50 |
| MVBench — Counterfactual | 51.67 | 56.33 | +4.66 |
| LongVideoBench (整库) | — | — | **+4.39** |
| LongVideoBench — Sub. $\to$ next | 45.21 | 57.53 | **+12.32** |
| MLVU — Count | 28.33 | 33.33 | +5.00 |

其次是压缩器组件消融（固定 $k=16$，在无字幕 Video-MME 上评测）：

| 配置 | Video-MME (no sub.) | 相对完整版 $\Delta$ | 说明 |
|------|---------------------|---------------------|------|
| WIRE (完整压缩器) | **66.2** | — | 双线性初始化 + 问题条件化双向 Mamba2 |
| w/o 问题条件化（测试时移除） | 64.3 | -1.9 | 掉点最大，说明压缩器依赖问题挑选保留证据 |
| w/o 双向扫描（仅前向，重训） | 65.1 | -1.1 | 早期载体看不到后文与尾部问题 |
| w/o 选择性扫描（仅双线性池化，重训） | 64.7 | -1.5 | 纯局部固定池化缺少跨帧全局交互 |

### 关键发现
- **动态权重更新在压缩最易受损的能力上收益最大**：固定同一套载体 token 后，开启 LoRA 更新在 Video-MME、MVBench 和 LongVideoBench 整库分别带来 +3.96、+3.22、+4.39 点提升，且在字幕对齐（+12.32）、动作计数（+5.50）、反事实推理（+4.66）等对细节敏感的子集上拉分最猛，证明超网络确实在补救被收缩丢弃的视觉证据。
- **载体 token 与权重更新呈现清晰的"分工边界"**：附录的视频大海捞针（NIAH）探针揭示了一个非常诚实的现象——只要解码器前缀保留 $k \in \{8, 12, 16\}$ 个载体 token，模型在 256 到 2048 帧上都能以近乎无损的精度找回植入的随机词卡；而当 $k=0$（完全移除视觉 token、只靠 LoRA 传信息）时，更新在 256 帧能把精度从 18.3% 拉到 41.7%（+23.3 点，且比错配视频更新高 +15.8 点），但在 1024/2048 帧稀释下失效。这说明**精确的局部实体检索仍由显式载体 token 承担，权重更新扮演的是全局与任务相关的辅助修正，而非替代视觉输入**。
- **长度外推与优雅退化**：仅在 128 帧上训练的 WIRE 无需重训即可在 256 帧评测中击败 BIMBA/Vamba/VideoNSA，甚至在压缩到每帧 $k=6$（$9.3\times$ 视觉压缩）时总均分仍有 56.6%，仅落后 BIMBA 0.6 分但 prefill 速度提升 $6.3\times$ 至 $9.04\times$。

## 亮点与洞察
- **"激活流 + 权重空间"双轨互补的架构范式**：以往长视频压缩全押在 token 筛选或 KV 稀疏上，WIRE 证明把压缩丢弃的高分辨率特征旁路给超网络生成一次性 LoRA，可以在保持物理极短序列的同时挽回 3-4 个点的精度，且 prefill 后合并权重让解码阶段完全零额外延迟。
- **全分辨率特征"留在门外、按帧按需查询"的设计非常克制**：被物理删减的 $\mathbf{F}_t$ 不进解码器注意力，只在选定层与同帧少量载体做独立交叉注意力读出，既避免了全序列二次复杂度，又把原始高分细节以恒定维度 $d$ 注入超网络。
- **配对开关分析与 NIAH 探针把机制边界测得很透**：作者没有把超网络吹成"把整段视频塞进权重"，而是通过固定载体切换更新与 $k=0$ 大海捞针实验，诚实界定了"载体保细粒度检索、权重做高阶修正"的真实分工，这种探针思路可直接迁移到所有上下文内化（Doc-to-LoRA、Cartridges 等）研究中。

## 局限与展望
- **无法跨样本批处理（Batching）**：由于每条视频-问题样本都会生成并合并专属的 LoRA 更新 $\Delta\theta(V,q)$，论文所有延迟测试都局限在 batch size = 1；在高并发服务场景下如何用分组低秩算子（如 SGMV/Punica）替代权重合并，是工程落地必须解决的问题。
- **超网络带来的额外参数与短输出开销**：可训练组件总计 0.98B 参数（约占 8B 主干的 12%），且每次 prefill 都要执行压缩器和超网络前向；当视频较短或生成极短（如单字母多选题）时，超网络本身的计算占比会削弱端到端 TTFT 收益。
- **基座单一且视频特异性仍有待进一步隔离**：全部实验仅在 Qwen3-VL-8B 上完成，且与 BIMBA/Vamba/VideoNSA 的主表对比属于"同帧数预算对比"而非同基座、同训练数据的严格架构对照；此外，作者也坦承配对分析虽证明了更新做了任务相关工作，但其在真实问答基准上相对于"错配视频更新"的视频特异性还需补全对照实验。
- **与未压缩主干仍有精度缺口**：在 256 帧下 WIRE ($k=16$) 总均分 59.1% 距离全上下文 Qwen3-VL-8B（65.0%）仍有 5.9 分差距，尤其在极长视频 LVBench（44.0 vs. 58.0）上掉点明显，未来可探索自适应按帧分配 $k_t$（动态帧重要性）或结合多尺度时空记忆来缩小极长视频的差距。

## 相关工作与启发
- **vs BIMBA**：两者都采用交错载体 token + 双向选择性状态空间扫描来压缩视频序列，但 BIMBA 把所有保留信息留在激活流里；WIRE 在压缩器两端加入问题嵌入、保留原 MRoPE，并把被删除的全分辨率特征交给超网络生成每层 LoRA 更新，在同 256 帧预算下总均分高出 1.9 点（59.1 vs. 57.2）。
- **vs Vamba / VideoNSA**：Vamba 用 Mamba2 替换视频自注意力、VideoNSA 用原生稀疏注意力加速视觉块交互，两者都保留全部视觉 token 位置；WIRE 则在进入第 1 层解码器前就物理收缩序列，同时缩减 prefill、KV cache 和长距离显存占用，在 1024 帧下也能避免 OOM。
- **vs Text-to-LoRA / Doc-to-LoRA / SHINE**：这批上下文内化方法通过超网络把文本指令或文档一次性映射为 LoRA 权重；WIRE 首次把超网络 LoRA 生成与视频多模态的物理序列收缩深度耦合，并用残余载体 token 避免纯权重内化在长序列细节检索上的容量瓶颈。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将视频多模态的物理序列收缩与超网络生成的临时 LoRA 修正耦合，跳出了纯激活流压缩的范式局限。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 9 个短/长视频基准、多档压缩率、实测延迟、配对开关分析和 NIAH 探针，但受限于单基座（Qwen3-VL-8B）及非同基座的外部基线对比。
- 写作质量: ⭐⭐⭐⭐⭐ 符号清晰、动机与机制衔接紧密，对局限性和 $k=0$ 探针负结果的诚实披露极具学术水准。
- 价值: ⭐⭐⭐⭐☆ 为长视频 VLM 推理加速开辟了"短显式上下文 + 临时权重修正"的新路径，若后续解决多样本 batching 与极长视频掉点问题，实用潜力很大。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] MeToM: Metadata-Guided Token Merging for Efficient Video LLMs](../../CVPR2026/vlm_efficiency/metom_metadata-guided_token_merging_for_efficient_video_llms.md)
- [\[AAAI 2027\] StreamViT-Prune: Causal Token Reduction Inside Vision Transformers for Efficient Streaming Video-LLMs](../../AAAI2027/vlm_efficiency/streamvit-prune_causal_token_reduction_inside_vision_transformers_for_efficient_.md)
- [\[ICLR 2027\] Bifocal: Training-Free Mixed Granularity Visual Token Pruning for Multimodal LLMs](bifocal_training-free_mixed_granularity_visual_token_pruning_for_multimodal_llms.md)
- [\[AAAI 2027\] Register Tokens as Content-Independent References for Visual Token Compression in Multimodal LLMs](../../AAAI2027/vlm_efficiency/register_tokens_as_content-independent_references_for_visual_token_compression_i.md)
- [\[CVPR 2026\] VQRAE: Representation Quantization Autoencoders for Multimodal Understanding, Generation and Reconstruction](../../CVPR2026/vlm_efficiency/vqrae_representation_quantization_autoencoders_for_multimodal_understanding_gene.md)

</div>

<!-- RELATED:END -->
