---
title: >-
  [论文解读] Pretraining Latent Information Feedback Transformers with Teacher Supervision
description: >-
  [ICLR 2027][预训练][潜信息反馈] 本文提出 LIFT（Latent Information Feedback Transformer），通过将循环状态学习转化为由现成预训练语言模型提供 Top-$k$ 输出分布的教师强制预测问题，在保持预训练完全并行的同时为 Transformer 引入深层到浅层的信息反馈通道，在 135M–1B 规模的语言建模、下游推理与过程性任务上持续超越同词元及同算力基线。
tags:
  - "ICLR 2027"
  - "预训练"
  - "潜信息反馈"
  - "教师强制预训练"
  - "Transformer"
  - "状态追踪"
  - "分布状态传递"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_pretraining/pretraining_latent_information_feedback_transformers_with_teacher_supervision/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_pretraining/pretraining_latent_information_feedback_transformers_with_teacher_supervision/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Pretraining Latent Information Feedback Transformers with Teacher Supervision

**会议**: ICLR 2027  
**arXiv**: [2609.38149](https://arxiv.org/abs/2609.38149)  
**OpenReview**: [https://openreview.net/forum?id=gv7mtzOYrY](https://openreview.net/forum?id=gv7mtzOYrY)  
**代码**: [https://github.com/dortirosh1/LIFT/](https://github.com/dortirosh1/LIFT/)  
**领域**: 预训练  
**关键词**: 潜信息反馈、教师强制预训练、Transformer 架构、状态追踪、分布状态传递  
**网页版**: [https://papernotes.org/ICLR2027/llm_pretraining/pretraining_latent_information_feedback_transformers_with_teacher_supervision/](https://papernotes.org/ICLR2027/llm_pretraining/pretraining_latent_information_feedback_transformers_with_teacher_supervision/)  

## 一句话总结
本文提出 LIFT（Latent Information Feedback Transformer），通过将循环状态学习转化为由现成预训练语言模型提供 Top-$k$ 输出分布的教师强制预测问题，在保持预训练完全并行的同时为 Transformer 引入深层到浅层的信息反馈通道，在 135M–1B 规模的语言建模、下游推理与过程性任务上持续超越同词元及同算力基线。

## 研究背景与动机
标准自回归 Transformer 本质上是纯前馈架构：跨位置的信息向上传递依赖自注意力，但深层表征从未直接回流到浅层，唯一能让信息「向下」流向后续生成步的通道是被解码出的单个离散词元。以 10 万词表计，这一通道每步最多携带约 $\log_2|\mathcal{V}|\approx 17$ 比特的信息，极为狭窄。受此瓶颈制约，模型不仅容易在浅层重复计算深层已经得出的中间结果，还会在采样后丢弃其余候选续写分支，并且固定深度决定了其无法像循环网络那样随序列增长动态扩展串行计算深度。

为缓解这一信息流瓶颈，近期后训练方法（如 Coconut、CODI 等）尝试在推理期传递连续隐状态来压缩思维链，但训练阶段依赖昂贵的串行潜状态展开，难以在预训练规模下扩展，也较难重塑模型对连续输入分布的适应能力。另一路预训练反馈工作（如 T2MLR、Full-bandwidth Transformer 等）转而用 Jacobi 迭代在并行多轮前向中近似循环不动点，却陷入天然的质量—效率权衡：迭代轮数越多，状态近似越准但单词元训练开销与显存占用越高，算力对齐后甚至反落后于标准 Transformer。

本文换了一个切入点：与其在训练时费力用模型自身去串行展开或迭代逼近循环状态，不如直接复用开源生态中大量现成的预训练语言模型，让冻结的教师模型一次性并行产出高信息密度的状态，把循环状态学习改写为标准的教师强制（teacher-forced）预测任务。**核心 idea：用教师模型的 Top-$k$ 下一词元输出分布作为跨步潜状态，在预训练前 90% 阶段以完全并行的方式与输入词元融合并对齐监督，在后 10% 阶段脱离教师过渡到模型自生状态，从而在极低额外开销下赋予 Transformer 深层到浅层的状态传播能力。**

## 方法详解

### 整体框架
LIFT 在标准因果 Transformer 的输入端加入一个轻量融合层，使模型在每个位置同时接收当前词元 $x_i$ 与上一步传回的潜状态 $\mathbf{s}_i$，并从同一组输出 logits 中同时预测下一词元 $x_{i+1}$ 与下一状态 $\mathbf{s}_{i+1}$。预训练前 90%（主干期）由冻结的外部教师模型并行计算参考状态并施加对齐损失，保持全序列并行训练；后 10%（适应期）移除教师，改为多轮无梯度自生状态精炼以消除训练—推理分布偏移；推理期模型自回归回传自身预测的状态，或对提示词做 1 轮并行预填充精炼即可恢复几乎全部增益。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入词元序列"] --> B["Top-k 分布状态表示<br/>logits 截断取前 k 项并经温度 τ 归一化"]
    B --> C["SwiGLU 词元-状态融合层<br/>软词元映射 + 残差融合 + 前缀状态丢弃"]
    C --> D["标准 Transformer 主干<br/>输出下一词元分布与新状态"]
    D -->|前 90% 主干训练| E["教师强制并行预训练与状态对齐<br/>冻结教师提供状态 + Top-k 尾部 KL 监督"]
    D -->|后 10% 适应与推理| F["无教师自状态适应与推理反馈<br/>自生状态精炼适配 + 推理期回传自身状态"]
    F -.->|自回归回传 / 1 轮预填充精炼| B
```

### 关键设计

**1. Top-k 分布状态表示：在共享词表空间传递多路径上下文信息**

传统潜推理方法多直接回传顶层隐状态，但在引入外部教师做教师强制时，不同模型的隐藏空间没有对齐坐标系，学生很难回归另一个模型的内部向量。LIFT 改用输出 logits 构造状态：在每个位置保留最大的 $k$ 个 logits（其余置为 $-\infty$），再以温度 $\tau$ 做 softmax 归一化得到稀疏分布 $\mathbf{s}_{i+1}\in\mathbb{R}^{|\mathcal{V}|}$：

$$\mathbf{s}_{i+1}=\operatorname{softmax}\big(\operatorname{top}_{k}(\mathbf{o}_{i})/\tau\big)$$

只要师生共享分词器，该状态就天然落在同一个词表概率空间中，每个维度对应明确词元概率。相比单一采样词元，Top-$k$ 分布（默认 $k=1024,\ \tau=1.5$）同时保留了备选续写的排序与大量上文语境信息，且学生推理时用自身输出替换教师状态无需任何跨空间适配。

**2. SwiGLU 词元-状态融合层：低开销接入反馈并兼容并行预填充**

拿到稀疏状态 $\mathbf{s}_i$ 后，LIFT 先通过词元嵌入矩阵 $E$ 将其映射为概率加权的软词元向量 $E^\top \mathbf{s}_i$，经线性投影 $W_s$ 和 RMSNorm 后，与同样经 RMSNorm 的当前词元嵌入 $\mathbf{h}_i^0$ 拼接为 $\mathbf{u}_i$，再经带残差连接的 SwiGLU 块得到融合输入：

$$\hat{\mathbf{h}}^{0}_{i}=\mathbf{h}_{i}^{0}+W_{d}\big(\operatorname{SiLU}(W_{g}\mathbf{u}_{i})\odot W_{u}\mathbf{u}_{i}\big)$$

序列首位置因无前序输出，用可学习初始向量替代。该融合层是 LIFT 新增的全部参数，仅含 $11d^2$ 个权重与初始向量，在 1B 模型中仅占 3% 参数量，且随网络层数 $L$ 增加占比以 $11/(16L)$ 持续下降（32B 规模仅约 0.85%）。同时，为支持推理时提示词的一次性并行预填充，训练中以概率 $p=0.5$ 对每条序列施加**前缀状态丢弃（prefix state dropout）**：随机采样前缀长度 $m$，将该前缀位置的状态统一替换为可学习偏置向量 $\mathbf{b}$，使模型同时具备「有状态」和「无状态」两种工作模式。

**3. 教师强制并行预训练与状态对齐：消除串行依赖并约束状态漂移**

自回归解码本身是串行的，回传状态几乎不增推理复杂度；但在预训练期若使用模型自身状态，逐位依赖会彻底破坏 Transformer 的并行训练优势。LIFT 利用冻结的外部预训练语言模型作为教师，在每个训练步一次性并行前向输入序列，产出各位置的教师状态 $\mathbf{s}^\star_{i+1}$（8-bit 量化存储），与对应词元配对后并行送入学生融合层，梯度不回传至教师。

由于训练吃的是教师状态、推理吃的是自身状态，为防止多步解码下的曝光偏差累积，LIFT 在标准交叉熵语言建模损失之外增加权重为 $\lambda=1.5$ 的状态对齐项 $\mathcal{D}_k(\mathbf{o}_i^\star\|\mathbf{o}_i)$：在温度 $\tau$ 下对教师 Top-$k$ 集合 $S$ 逐项计算前向 KL 散度，并将集合外剩余概率质量 $1-P$ 与 $1-Q$ 聚合成单一尾部项：

$$\mathcal{D}_{k}(\mathbf{o}^{\star}_{i}\,\|\,\mathbf{o}_{i})=\tau^{2}\Big[\sum_{v\in S}P\,s^{\star}_{i+1}(v)\log\frac{P\,s^{\star}_{i+1}(v)}{p_{\tau}(v)}+(1-P)\log\frac{1-P}{1-Q}\Big]$$

加入尾部项后，只有当学生在 $S$ 内匹配教师且在 $S$ 外分配相同总质量时损失才取最小，避免了截断 KL 持续过度锐化分布的副作用，也成为把教师通道迁移到推理期的关键桥梁。

**4. 无教师自状态适应与推理反馈：闭合训练—推理分布缺口**

在训练最后 10%（与学习率退火阶段重合），LIFT 彻底移除教师与对齐损失（$\lambda=0$），转入自状态适应阶段。每个微批次以等概率抽取总轮数 $R\in\{2,3\}$：第 1 轮无梯度前向给所有位置输入无信息偏置 $\mathbf{b}$，产生初步自生状态；若 $R=3$ 则再用第 1 轮状态做第 2 轮无梯度前向进一步精炼；最后 1 轮带梯度前向读取前一轮脱离计算图（detached）的状态并结合前缀状态丢弃计算纯语言建模损失，平均每步仅增加 1.5 次无梯度前向且不额外保存激活显存。

推理阶段，生成每个新词元时均将上一步的 Top-$k$ 分布回传至融合层；而对输入提示词构建 KV 缓存时，除逐位串行模式外，还可直接复用上述机制做 1 轮并行精炼（先无状态并行前向，再将预测状态喂入第 2 次并行前向），即可在仅 2 次并行前向的代价下恢复串行预填充 93%–104% 的性能增益。

### 损失函数 / 训练策略
主干期（前 90% 预算）总损失为标准下一词元交叉熵与 Top-$k$ 尾部前向 KL 对齐项之和：$\mathcal{L}=\sum_i \big(-\log\mathbf{p}_i(x_{i+1})+\lambda\mathcal{D}_k(\mathbf{o}_i^\star\|\mathbf{o}_i)\big)$，默认超参 $k=1024$、$\tau=1.5$、$\lambda=1.5$、前缀状态丢弃概率 $p=0.5$。所有主实验基于 OLMo 2 架构与预训练语料，在 135M（13.4B 词元）、350M（34.9B 词元）、1B（107.4B 词元）三档均按 $5\times$ Chinchilla 预算训练，采用 WSD 学习率调度（前 90% 恒定峰值，后 10% 逆比例退火至 $0.1\times$ 峰值并同步执行无教师自状态适应），教师默认选用同规模训练至 $10\times$ Chinchilla 预算的预训练模型。1B 规模下，除教师前向外 LIFT 全程额外 FLOPs 不足标准 Transformer 的 9.6%，单步推理额外开销仅 4.5%。

## 实验关键数据

### 主实验
下表汇总 OLMo 2 架构下三档规模（$5\times$ Chinchilla 预算）的主对比结果。同算力 Transformer 计入了教师前向、融合层及适应期额外前向的全部 FLOPs，因此多训练了 42%–44% 的词元（19.3B / 49.9B / 152.4B）。指标包括 C4 验证集困惑度（PPL）、多操作数算术任务 BPB、OLMES 12 项非触底基准分组均值（多选 MC 准确率、生成 Gen. F1/EM、参考补全 RC BPB）。

| 规模 | 模型 | 训练词元 | C4 PPL ↓ | 算术 BPB ↓ | MC Acc (%) ↑ | Gen. F1/EM (%) ↑ | RC BPB ↓ |
|------|------|----------|----------|------------|--------------|------------------|----------|
| 135M | **LIFT** | 13.4B | **30.65** | **2.29** | 39.4 | **15.5** | **1.078** |
| 135M | LIFT w/o states | 13.4B | 32.44 | 2.42 | 38.7 | 12.0 | 1.105 |
| 135M | Transformer (token-match) | 13.4B | 32.43 | 2.46 | 38.1 | 13.6 | 1.110 |
| 135M | Transformer (compute-match) | 19.3B | 31.04 | 2.50 | **39.5** | 14.1 | 1.080 |
| 135M | Distillation | 13.4B | 31.77 | 2.36 | 39.1 | 12.6 | 1.089 |
| 350M | **LIFT** | 34.9B | **23.82** | **2.12** | **45.0** | **23.2** | **0.921** |
| 350M | LIFT w/o states | 34.9B | 24.96 | 2.21 | 44.2 | 21.0 | 0.945 |
| 350M | Transformer (token-match) | 34.9B | 25.15 | 2.46 | 43.2 | 21.0 | 0.956 |
| 350M | Transformer (compute-match) | 49.9B | 24.32 | 2.33 | 44.1 | 22.0 | 0.942 |
| 350M | Distillation | 34.9B | 24.52 | 2.23 | 44.5 | 22.1 | 0.932 |
| 1B | **LIFT** | 107.4B | **18.81** | 1.99 | **52.5** | **35.0** | **0.772** |
| 1B | LIFT w/o states | 107.4B | 19.62 | 2.05 | 51.2 | 32.9 | 0.791 |
| 1B | Transformer (token-match) | 107.4B | 19.79 | 2.03 | 50.5 | 32.9 | 0.808 |
| 1B | Transformer (compute-match) | 152.4B | 19.17 | 2.07 | 51.6 | 34.8 | 0.792 |
| 1B | Distillation | 107.4B | 19.40 | **1.95** | 52.0 | 34.8 | 0.781 |

在基于 SmolLM2-135M 与 FineWeb-Edu（10B 词元 / $2.3\times 10^{19}$ FLOPs，3 种子均值）的反馈架构横向对比中，LIFT（本组为隔离蒸馏信号关闭了 KL 项）与 Jacobi 迭代反馈基线 T2MLR、Multi-pass Transformer 的结果如下：

| 预算设定 | 模型 | FLOPs / 词元 | PPL ↓ | 算术 BPB ↓ | MC Acc (%) ↑ | Gen. (%) ↑ | RC BPB ↓ | 峰值显存 (BS=8) |
|----------|------|--------------|-------|------------|--------------|------------|----------|-----------------|
| 同词元 (10B) | **LIFT** | $1.44\times 10^{19}$ | **19.42** | **2.18** | **36.7** | **7.8** | **1.705** | **35.4 GB** |
| 同词元 (10B) | Transformer | $1.02\times 10^{19}$ | 20.30 | 2.35 | 36.2 | 6.7 | 1.761 | — |
| 同词元 (10B) | T2MLR (自复现) | $2.32\times 10^{19}$ | 19.92 | 2.27 | 36.5 | **7.8** | 1.737 | 44.7 GB |
| 同词元 (10B) | T2MLR (官方 HF) | $2.35\times 10^{19}$ | 21.55 | 2.38 | 35.3 | 6.5 | 1.816 | — |
| 同词元 (10B) | Multi-pass Transformer | $1.31\times 10^{19}$ | 20.40 | 2.25 | 36.3 | 6.5 | 1.773 | 62.9 GB |
| 同算力 ($2.3\times 10^{19}$) | **LIFT** | 16.2B tokens | 18.04 | **2.18** | 38.0 | **9.5** | 1.629 | **35.4 GB** |
| 同算力 ($2.3\times 10^{19}$) | Transformer | 23.0B tokens | **18.02** | 2.30 | **38.1** | 8.5 | **1.622** | — |
| 同算力 ($2.3\times 10^{19}$) | T2MLR (自复现) | 10.0B tokens | 19.92 | 2.27 | 36.5 | 7.8 | 1.737 | 44.7 GB |
| 同算力 ($2.3\times 10^{19}$) | Multi-pass Transformer | 17.8B tokens | 18.58 | 2.25 | 37.6 | 7.7 | 1.675 | 62.9 GB |

此外，在受控的 $S_5$ 置换群状态追踪任务（2 层 22M 模型，训练长度 $N\in[1,16]$）上，即便多训练 $8\times$（甚至 $40\times$），标准 Transformer 在 $N\ge 12$ 仍停留在接近随机水平（$N=12$ 时 3%）；而用该失败的 Transformer$\times 8$ 当教师并行训练的 LIFT 却在 $N=12$ 达到 100% 准确率并在 $N=16$ 解出一半样本；若换用 LIFT-RNN 作教师，并行训练的 LIFT 甚至能外推到训练范围之外（$N=32$ 达 96%，$N=64$ 达 65%）。

### 消融实验
下表汇总 135M 与 1B 规模上的核心消融结果（教师作用、通道宽度 $k$、主干 vs 适应阶段、并行预填充精炼）：

| 消融维度 | 配置 | 关键指标 (C4 PPL ↓) | 补充指标 / 说明 |
|----------|------|---------------------|-----------------|
| 教师作用 (135M, 3 种子) | 完整 LIFT（输入 + 对齐目标） | **30.57 ± 0.08** | 领先同算力 Transformer (31.04) 达 0.47 ± 0.08 |
| 教师作用 (135M, 3 种子) | 无教师（1 轮 Jacobi 自生状态） | 31.03 ± 0.05 | 与同算力 Transformer 持平，教师贡献 98% 净增益 |
| 教师作用 (135M, 3 种子) | 仅作输入（$\lambda=0$，无对齐项） | 31.23 ± 0.03 | 落后同算力基线 0.19，推理状态漂移达 0.51 PPL |
| 教师作用 (135M, 3 种子) | 仅作目标（Distillation） | 31.81 ± 0.04 | 落后同算力基线 0.77，额外算力不如直接多看数据 |
| 通道宽度 $k$ (135M) | $k=1$ / $16$ / $128$ / $1024$ / $2048$ | 32.20 / 31.43 / 30.90 / 30.65 / **30.52** | $k\ge 128$ 才超越同算力基线；$k=1024$ 后状态增量饱和 |
| 训练阶段 (1B) | 完整 LIFT / 无适应期 / 仅最后 10% 适应 | **18.81** / 19.07 / 19.68 | 无适应保留 73% 增益；仅适应只拿到 12% 增益（对比 19.79） |
| 并行预填充 (1B) | 无精炼 / 1 轮精炼 / 串行预填充 | MC 51.6% / **52.5%** / 52.5% | 1 轮精炼（2 次并行前向）即恢复 93%–104% 串行预填充收益 |

### 关键发现
- **增益源于「反馈通道 + 对齐监督」的协同，而非单纯知识蒸馏**：关闭状态通道（LIFT w/o states）后困惑度几乎回落到同词元 Transformer 水平；只做前向 KL 蒸馏（Distillation）则明显落后于同算力 Transformer。只有把教师状态同时作为输入与对齐目标，LIFT 才能把额外前向算力转化为超越单纯增加训练词元的净收益。
- **通道宽度是核心驱动力，且过程性任务受益最大**：将状态压缩到 $k=1$ 时仅保留 13% 的困惑度收益，算术任务退回基线水平；扩大到 $k=1024$ 后，算术与模式续写（pattern continuation，1B 上准确率 72.1% vs 66.1%）均取得全场最大幅提升，甚至在每档规模都追平或超越训练词元翻倍（$2\times$）的标准 Transformer。
- **词元效率优势随训练拉大，且对教师强弱高度鲁棒**：训练越久，标准 Transformer 追平 LIFT 所需的额外词元倍数越大；同时在 1B 规模上，用 1B@222B、1B@4001B 还是 7B@701B 作教师，LIFT 的 C4 PPL 几乎不变（18.81 / 18.77 / 18.85），说明同规模常规预训练模型已足以提供高质量状态。
- **Jacobi 迭代方法在同算力下易被反超，LIFT 兼顾质量与显存**：T2MLR（16 轮前向精炼）在同词元下有效，但同算力下因单步开销高只能看 10B 词元，反而全面落后于看 23B 词元的标准 Transformer；LIFT 既省去多轮反向传播激活缓存（峰值显存 35.4 GB 显著低于 T2MLR 的 44.7 GB 和 Multi-pass 的 62.9 GB），又在同算力下保持领先。

## 亮点与洞察
- **用输出分布替代隐状态作为跨步潜通道**：传统跨模型隐状态对齐存在坐标系失配难题，LIFT 借用 Top-$k$ 词表分布统一师生表征空间，使教师强制并行训练与推理期自生状态替换无缝衔接，且软词元加权求和 $E^\top\mathbf{s}_i$ 的计算开销在 1B 规模仅占单步的 0.13%。
- **「弱教师教出强学生」的表达力跃迁**：在 $S_5$ 任务中，两层 LIFT 借助在 $N=12$ 完全失败的同深度 Transformer 教师，依然在 $N=12$ 学会 100% 精准状态追踪。其本质在于教师在较短前缀上已能输出包含部分状态信息的分布，LIFT 借反馈通道将其串行组合，突破了固定深度 $\mathsf{TC}^0$ 表达上限。
- **前缀状态丢弃 + 单轮并行预填充精炼的工程闭环**：序列自回归反馈的经典痛点是提示词阶段丧失并行预填充能力。LIFT 在训练期通过随机前缀丢弃让模型兼容无状态入口，推理期仅追加 1 次并行前向即可几乎完全复现串行 KV 缓存质量，长回复场景（如 BBH CoT 209 词元）的额外步数开销低至 0.5%。
- **可迁移范式**：这种「冻结现成模型提供并行教师状态 + 尾部对齐 KL + 末期脱离教师自适应」的两阶段配方，可直接迁移到循环记忆网络、多模态流式状态传播或推理期潜思维链预训练中，避免端到端串行 BPTT 的显存与吞吐瓶颈。

## 局限与展望
- **依赖同分词器、同架构教师与单轮教师前向开销**：目前实验默认师生共享分词器且采用同架构教师；若要在训练预算远超现有开源教师（例如前沿超大模型从零预训练）的场景下应用，教师本身可能成为瓶颈，且当前实现仍需为前 90% 训练支付一次教师前向 FLOPs（作者也指出代码中适应期误跑了教师前向，剔除后同算力优势会再增约 2.5%）。
- **模型规模与复杂推理能力尚未在更大尺度验证**：预训练实验最大仅到 1B 参数与 107B 词元，在此规模下 GSM8K、MATH、HumanEval 等复杂生成推理任务所有模型均不足 3%，LIFT 在 7B/70B 级别及长链推理上的缩放律仍有待检验。
- **未获得来自非循环教师的无界外推深度**：$S_5$ 实验表明，用固定深度 Transformer 作教师虽然能显著超越教师本身（$N=12$ 满分），但仍无法像用 RNN 教师那样无限外推到 $N=64$；未来可探索迭代自举（用训练好的 LIFT 作为下一代教师）来逐步拓展有效计算深度。

## 相关工作与启发
- **vs T2MLR / Full-bandwidth Transformer / PonderLM-2**：三者均在预训练期引入深层到浅层反馈，但采用多轮并行 Jacobi 迭代近似模型自身循环状态，面临精度与算力/显存的硬权衡，在同算力下往往落后于标准 Transformer；LIFT 用现成教师模型一次性并行提供状态，省去多轮反向传播缓存并在同算力下保持优势，代价是需要一个预训练教师。
- **vs Coconut / CODI / Soft Thinking**：这些工作集中在后训练或纯推理阶段引入连续潜思维或软词元，通常依赖昂贵的串行展开或仅在推理期无训练拼接，较难从底层重塑模型对连续反馈的利用；LIFT 将反馈通道前移至预训练起点，并与离散词元并行保留而非替换，通用语言建模与过程性推理同步受益。
- **vs 常规知识蒸馏（Knowledge Distillation）**：知识蒸馏仅把教师输出分布当作训练目标，推理结构不变；LIFT 同时将教师分布作为学生输入状态并在末期脱离教师改为自反馈，消融实验证明单靠蒸馏在同算力下不如直接多训词元，而输入通道才是带来实质增益的关键。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将循环潜反馈巧妙改写为基于 Top-$k$ 词表分布的教师强制并行预训练问题，绕开了串行 BPTT 与 Jacobi 迭代的两难困境。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖受控 $S_5$ 理论表达力验证、135M–1B 三档规模 $5\times$ Chinchilla 预训练、与 T2MLR/Multi-pass 的同词元同算力显存对比，以及详尽的通道宽度、教师强弱与并行预填充消融。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、公式与工程细节（如尾部 KL、FLOPs 拆解、显存对比与种子方差）交代透明严谨，连实现中的小失误也如实披露。
- 价值: ⭐⭐⭐⭐☆ 为在主流 Transformer 预训练中低成本引入跨步深层反馈提供了高度可落地的路线，若后续能在 7B+ 规模与自举迭代上验证将更具里程碑意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers](smelt_scaling_laws_for_compute-matched_moe_looped_transformers.md)
- [\[ICLR 2027\] Latent Taxonomies: How Property Induction Develops in Language Model Pre-training](latent_taxonomies_how_property_induction_develops_in_language_model_pre-training.md)
- [\[NeurIPS 2026\] How to Train Your Latent Diffusion Language Model Jointly with the Latent Space](../../NeurIPS2026/llm_pretraining/how_to_train_your_latent_diffusion_language_model_jointly_with_the_latent_space.md)
- [\[ICLR 2026\] Energy-Based Transformers are Scalable Learners and Thinkers](../../ICLR2026/llm_pretraining/energy-based_transformers_are_scalable_learners_and_thinkers.md)
- [\[ICLR 2026\] Beyond Length: Quantifying Long-Range Information for Long-Context LLM Pretraining Data](../../ICLR2026/llm_pretraining/beyond_length_quantifying_long-range_information_for_long-context_llm_pretrainin.md)

</div>

<!-- RELATED:END -->
