---
title: >-
  [论文解读] LiLiCorr: Lightweight Likelihood Correlation of Parallel Drafts for Speculative Decoding
description: >-
  [ICLR 2027][LLM效率][推测解码] 针对扩散式并行草稿器（如 DFlash）只拟合逐位置边际分布而导致生成块内部不连贯的问题，本文提出轻量级单次前向重排序模型 LiLiCorr，通过为各槽位 Top-$K$ 候选学习上下文感知的 `out`/`in` 向量并用并行矩阵乘法计算相邻余弦兼容性，在不引入逐槽位自回归网络开销的前提下，将接受长度提升 7%–19%，并在 72 项基准与高并发吞吐评测中的 63 项取得最高吞吐。
tags:
  - "ICLR 2027"
  - "LLM效率"
  - "推测解码"
  - "并行草稿生成"
  - "扩散式草稿器"
  - "候选重排序"
  - "推理加速"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_efficiency/lilicorr_lightweight_likelihood_correlation_of_parallel_drafts_for_speculative_d/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_efficiency/lilicorr_lightweight_likelihood_correlation_of_parallel_drafts_for_speculative_d/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LiLiCorr: Lightweight Likelihood Correlation of Parallel Drafts for Speculative Decoding

**会议**: ICLR 2027  
**arXiv**: [2608.20530](https://arxiv.org/abs/2608.20530)  
**OpenReview**: [https://openreview.net/forum?id=Ahc6GUSVu3](https://openreview.net/forum?id=Ahc6GUSVu3)  
**领域**: LLM效率  
**关键词**: 推测解码, 并行草稿生成, 扩散式草稿器, 候选重排序, 推理加速  
**网页版**: [https://papernotes.org/ICLR2027/llm_efficiency/lilicorr_lightweight_likelihood_correlation_of_parallel_drafts_for_speculative_d/](https://papernotes.org/ICLR2027/llm_efficiency/lilicorr_lightweight_likelihood_correlation_of_parallel_drafts_for_speculative_d/)  

## 一句话总结
针对扩散式并行草稿器（如 DFlash）只拟合逐位置边际分布而导致生成块内部不连贯的问题，本文提出轻量级单次前向重排序模型 LiLiCorr，通过为各槽位 Top-$K$ 候选学习上下文感知的 `out`/`in` 向量并用并行矩阵乘法计算相邻余弦兼容性，在不引入逐槽位自回归网络开销的前提下，将接受长度提升 7%–19%，并在 72 项基准与高并发吞吐评测中的 63 项取得最高吞吐。

## 研究背景与动机
推测解码（speculative decoding）通过小草稿模型预先生成多个未来 token、再由目标大模型单次前向并行验证来突破自回归解码的内存带宽瓶颈。近期以 DFlash 为代表的扩散式并行草稿器能够在单次前向中直接预测一整块未来 token，以极低延迟提供较长的推测窗口。然而，尽管 DFlash 内部使用双向注意力，其训练目标仍是逐位置的交叉熵损失，仅监督每个槽位（slot）的边际分布而非整块的联合分布。受限于词表规模 $V$ 与块长 $B$ 带来的 $V^B$ 组合爆炸，直接建模整块联合分布不可行，这就导致 DFlash 选出的每个 token 单独看都合情合理，拼接在一起却经常语义或语法不连贯，从而过早触发目标模型拒绝、缩短接受前缀。

现有恢复块内连贯性的路线在推测解码场景下各有明显短板。离散扩散语言模型（如 LLaDA、MDLM、Dream）依赖多轮重掩码与迭代去噪，但在推测解码中每多一轮就意味着多跑一次完整草稿器，直接抵消并行草稿的延迟优势；以 DDTree 为代表的树状扩展方法将多条候选路径交给目标模型筛选，把计算压力转移到本该节省调用次数的目标模型上，在高并发计算受限场景下尤其不划算；同期在草稿端恢复依赖的 Domino 和 DSpark 虽然避免增加目标模型开销，却需要在每个草稿槽位上串行执行一次修正网络前向；而另一同期工作 DFlash2 虽做到单次前向，但仅靠静态词表级前驱/后继嵌入内积为相邻 token 打分，同一对 token 在任何草稿语境下得分完全相同，缺乏上下文感知能力。

本文的切入点在于：无需在全词表或整条路径上做昂贵的联合建模，只需在草稿器各槽位原本概率最高的 Top-$K$ 候选构成的紧凑格点上，通过一次极轻量的全局自注意力前向为每个候选编码上下文感知的衔接向量，就能把跨槽位相关性转化为高度可并行的批量矩阵乘法。**核心 idea：用单次轻量级 Transformer 前向在全块 Top-$K$ 候选格点上为每个候选生成单位范数的 `out` 与 `in` 向量，以批量余弦相似度矩阵并行评估相邻候选兼容性，并辅以与前缀接受机制对齐的局部交叉熵和目标加权干扰项惩罚，与 DFlash 联合微调后仅靠无权重的左到右贪心走查即可低开销恢复连贯草稿。**

## 方法详解

### 整体框架
给定冻结的目标语言模型和并行块草稿器 DFlash，每次推测步骤预测长度为 $B$ 的块：槽位 $0$ 是目标模型刚确认的最后一个 token（锚点），槽位 $1,\dots,B-1$ 是待推测的未来位置（实验中 $B=16$，即 15 个推测槽位）。LiLiCorr 并不直接对每个槽位取 argmax，而是截取各槽位的 Top-$K$ 候选组成 $(B-1)\times K$ 的候选格点，经由单次轻量级网络计算所有候选的 `out`/`in` 向量，随后用批量矩阵乘并行得到全部相邻槽位的成对兼容性得分。在推理阶段，系统只做一次不触碰网络权重的左到右贪心 argmax 走查即可确定最终草稿；在训练阶段，系统在 Oracle 前缀上计算局部条件分布的交叉熵与目标加权干扰项惩罚，并将梯度回传至 DFlash 主干实现联合优化。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["DFlash 单次前向输出<br/>B-1 个槽位边际分布"] --> B["候选格点与全局上下文表示<br/>Top-K 格点 + 2 层双向 Transformer + 目标态融合"]
    B --> C["双向量余弦耦合与并行矩阵打分<br/>单位 out/in 向量 + 批量矩阵乘算相邻余弦分"]
    C -->|训练阶段| D["前缀对齐的局部训练与干扰项惩罚<br/>Oracle 前缀局部 CE + 目标加权干扰项惩罚"]
    D -.->|梯度经对数概率与隐状态回传| A
    C -->|推理阶段| E["无权重贪心单次解码<br/>左到右贪心 argmax 确定草稿序列"]
    E --> F["目标模型单次并行验证<br/>接受最长正确前缀"]
```

### 关键设计

**1. 候选格点与全局上下文表示：让相邻打分看见整块草稿与验证者视角**

静态词表嵌入（如 DFlash2）只能刻画两个 token 的固定共现偏好，无法根据当前草稿块的局部语境与竞争候选动态判断兼容性。为此，LiLiCorr 在每个推测槽位保留 DFlash 边际概率最高的 $K=8$ 个候选，构成 $(B-1)\times K$ 的候选格点。每个候选节点的初始表示由四项等宽（1024 维）向量相加而成：投影后的冻结目标模型 token 输入嵌入、该槽位共享的 DFlash 隐状态投影、经两层 MLP 编码的 5 维草稿置信度标量特征（全词表对数概率、概率、与槽位 Top-1 的对数概率差、归一化排名以及是否 Top-1 指示器），以及可学习的槽位编码与排名编码。

整个候选格点随后送入一个 2 层双向 Transformer（隐藏维度 1024、8 头、FFN 维度 2048，采用 RMSNorm 与 SiLU），并在注意力 logits 中加入按头学习的有符号槽位距离偏置与同槽位指示偏置。这样每个候选都能同时与同槽位竞争者以及其他槽位的候选交互。为了引入验证者视角，网络还将目标模型生成最后一个已确认 token 时的多层隐状态（汇总 5 个捕获层后归一化投影）与每个注意力输出节点进行融合：将候选状态、目标状态及二者逐元素乘积拼接后经单层线性投影与 SiLU 映回节点维度。这使得每个候选表征既融合了全块草稿的全局上下文，又对齐了目标模型的内部表征。

**2. 双向量余弦耦合与并行矩阵打分：在局部形式中保留全局信息并确保联合训练稳定**

融合后的每个候选节点经两个线性头分别输出单位范数的 `out` 向量 $\mathbf{o}_{s,k}$ 和 `in` 向量 $\mathbf{i}_{s,k}$（维度 $d_e=1024$），而锚点槽位 $0$ 则由目标锚点投影经独立线性头映射为单个单位范数 `out` 向量 $\mathbf{o}_0$。相邻槽位 $s$ 与 $s+1$ 上任意一对候选的兼容性定义为缩放余弦相似度：

$$\phi^{\mathrm{p}}(s,k,k^{\prime})=\sigma\,\cos(\mathbf{o}_{s,k},\,\mathbf{i}_{s+1,k^{\prime}}), \quad s=0,\dots,B-2$$

其中固定缩放常数 $\sigma=8.0$。这种因式分解形式虽然只显式耦合相邻槽位，但参与内积的向量已经通过双向 Transformer 看过整个候选格点，因此远距离槽位的上下文证据被编码进了向量本身；同时，成对形式让整块 $(B-2)K^2+K$ 个兼容性得分（$B=16,K=8$ 时共 904 个）退化为形状固定的批量矩阵乘法，极易进行算子融合与 CUDA Graph 捕获。采用单位余弦而非无约束内积是关键稳定措施：作者观察到若不限制向量范数，联合训练中得分量级会失控并摧毁共享的 DFlash 主干，而固定缩放的余弦将得分严格限制在 $[-\sigma,\sigma]$ 内且无梯度饱和问题。

**3. 前缀对齐的局部训练与干扰项惩罚：聚焦会被验证器计分的前缀并压低高危混淆项**

推测解码按前缀接受：一旦某个槽位被拒绝，后续所有槽位无论多合理都会被丢弃。因此，优化整条路径的总分（如全局 Viterbi 目标）会把模型容量浪费在“牺牲前部换取尾部高分”的无收益区域。LiLiCorr 改为在每个槽位上基于前一槽位已选候选定义局部条件分布 $P_\theta(c_s \mid c_{s-1}) = \operatorname{softmax}_k(\phi^{\mathrm{p}}(s-1, c_{s-1}, k))$，并仅在 **Oracle 前缀** $\mathcal{S}$ 上施加监督——即从槽位 1 开始，连续满足真实目标 token $g_s$ 落在草稿器 Top-$K$ 候选池内的最长前缀。这种覆盖掩码天然将训练信号集中在最关键的早期槽位上，且完全匹配推理时的前缀截断行为。

仅靠标准交叉熵 $\mathcal{L}_{\mathrm{CE}}$ 虽然能拉高真实 token 的概率，但对剩余概率质量如何分配给其余 $K-1$ 个候选漠不关心，导致模型常把次高分给目标模型极不认可的混淆项而引发提前拒绝。利用训练时教师强制前向已经免费得到的目标模型概率 $q_k$，本文引入目标加权干扰项惩罚：

$$\mathcal{L}_{\mathrm{dist}}=\frac{1}{|\mathcal{S}|}\sum_{s\in\mathcal{S}}\sum_{k}P_{\theta}\!\left(c_{s}=k\mid c_{s-1}=g_{s-1}\right)\operatorname{ReLU}\!\left(\log q_{g_{s}}-\log q_{k}\right)$$

目标模型排序越低于真实 token 的候选受到的惩罚越重，而极少数目标评分高于 $g_s$ 的候选经 ReLU 截断不产生负惩罚。二者梯度高度互补：当 $P_\theta(g_s)$ 很小时，干扰项惩罚的梯度会趋近于零，此时由 $\mathcal{L}_{\mathrm{CE}}$ 提供强拉力将真实 token 顶上第一；当真实 token 已经靠前时，$\mathcal{L}_{\mathrm{dist}}$ 精准压低最容易触发验证失败的高危干扰项。此外，LiLiCorr 并非固定草稿器外挂，而是与 DFlash 联合训练：尽管 Top-$K$ 索引选取不可微，作者保持候选索引固定，让重排序损失的梯度通过候选对数概率和槽位隐状态回传至 DFlash 主干（候选 token 嵌入保持冻结），迫使 DFlash 主动提出更利于串联成最长接受前缀的候选集合。

**4. 无权重贪心单次解码：一次并行前向配轻量顺序 argmax**

推理时解码清晰分为并行与顺序两步。并行阶段仅执行一次 LiLiCorr 前向得到全部 `out`/`in` 向量，并通过批量矩阵乘一次性算出全块相邻兼容性矩阵；顺序阶段则从锚点出发自左向右贪心选取每个槽位的最佳衔接候选 $\hat{c}_s = \arg\max_k \phi^{\mathrm{p}}(s-1, \hat{c}_{s-1}, k)$。该贪心走查完全不访问神经网络权重，与局部训练目标严格一致。与 Domino、DSpark 等每槽位调用一次修正网络的串行方法相比，LiLiCorr 将全部计算集中在单次并行前向中，配合 SGLang 下的 Top-$K$ 融合算子与 CUDA Graph 捕获，整个重排序头在 Qwen3-8B 上每块仅耗时 0.299 ms（占单块总延迟 3.3%）。

### 损失函数 / 训练策略
联合训练总目标将 DFlash 原有的指数衰减逐槽位交叉熵与 LiLiCorr 的两项重排序损失相加：

$$\mathcal{L} = \mathcal{L}_{\text{DFlash}} + \gamma \left[\mathcal{L}_{\mathrm{CE}} + \lambda \mathcal{L}_{\mathrm{dist}}\right], \quad \mathcal{L}_{\text{DFlash}} = -\sum_{s=1}^{B-1}\exp\!\left(-\frac{s-1}{\beta}\right)\log p_s(g_s)$$

关键超参与训练配置如下：块长 $B=16$（15 个推测槽位）、候选数 $K=8$、向量维度 $d_e=1024$、余弦缩放 $\sigma=8.0$、损失权重 $\beta=7.0$、$\gamma=0.25$、$\lambda=1.0$。LiLiCorr 头参数量在 Qwen3-8B 上为 36.76M，在 Qwen3-4B 上为 32.04M。所有对比系统均在相同数据与预算下训练：从 Nemotron Post-Training Dataset V2 的代码、数学、STEM 与通用对话子集（排除多语言子集）抽取约 140 万条对话，由冻结目标模型贪心重新生成全部助手回复；使用 AdamW 优化器、学习率 $6\times 10^{-4}$、线性调度（4% warmup）、全局批大小 64、序列长度 3120、每序列采样 512 个锚点，在 8×8 H100 上以 bf16（fp32 主权重）训练 6 个 epoch。

## 实验关键数据

### 主实验
实验在单张 H100、SGLang 统一优化后端（块长 16）下进行，覆盖冻结的 Qwen3-8B 与 Qwen3-4B 两个目标规模、9 个基准数据集（GSM8K、MATH-500、AIME 2025、HumanEval、MBPP、LiveCodeBench、AlpacaEval、MT-Bench 及 SPEED）以及贪心（$T=0$）与采样（$T=1$，精确拒绝采样，3 随机种子平均）两种解码机制，并以 1% 作为单卡吞吐测量噪声带。表 1 汇总了 9 个基准的平均加速比、块加权平均接受长度 $\tau$ 及绝对吞吐（TPS），以及单块重排序头延迟开销。

| 目标模型与解码模式 | 指标 | LiLiCorr (本文) | DFlash2 | Domino | DSpark | DFlash |
|------|------|------|------|------|------|------|
| Qwen3-8B, Greedy ($T=0$) | 平均加速比 / $\tau$ / TPS | **4.53×** / **6.44** / **675** | 4.44× / 6.27 / 662 | 4.30× / 6.30 / 641 | 4.29× / 6.40 / 640 | 4.09× / 5.59 / 610 |
| Qwen3-4B, Greedy ($T=0$) | 平均加速比 / $\tau$ / TPS | **4.36×** / **6.47** / **1007** | 4.32× / 6.37 / 999 | 4.08× / 6.32 / 942 | 3.98× / 6.36 / 919 | 3.97× / 5.63 / 918 |
| Qwen3-8B, Sampling ($T=1$) | 平均加速比 / $\tau$ / TPS | **3.80×** / 5.46 / **558** | 3.10× / 5.30 / 454 | 3.39× / 5.01 / 497 | 3.65× / **5.63** / 537 | 3.31× / 4.57 / 486 |
| Qwen3-4B, Sampling ($T=1$) | 平均加速比 / $\tau$ / TPS | **3.60×** / 5.51 / **821** | 2.74× / 5.34 / 624 | 3.24× / 5.10 / 738 | 3.31× / **5.58** / 754 | 3.21× / 4.63 / 732 |
| 单块头开销 (Qwen3-8B / 4B) | 延迟 ms (占总块耗时比) | 0.299 (3.3%) / 0.276 (4.5%) | **0.256 (2.8%) / 0.227 (3.7%)** | 0.611 (6.5%) / 0.586 (9.1%) | 0.779 (8.1%) / 0.765 (11.5%) | 0 / 0 |

在高并发生产服务场景下，作者在 SPEED 吞吐子集（1K 与 2K 输入长度 × 低/中/高三种输出熵分层 × 并发度 $c \in \{1,2,4,8,16,32\}$，共 36 个工作点，Qwen3-8B 贪心解码）上测试批处理扩展性。LiLiCorr 在全部 36 个工作点上同时取得最高吞吐（领先最强基线 1.9%–8.2%）和最长接受前缀（领先 1.1%–5.7%），无一落入 1% 平局带。下表节选 2K 输入下 $c=1$ 与 $c=32$ 的代表性结果（加速比 / $\tau$）：

| 并发与熵分层 (2K 输入) | LiLiCorr (本文) | DFlash2 | Domino | DSpark | DFlash |
|------|------|------|------|------|------|
| $c=1$，低熵 (Low) | **3.83× / 5.45** | 3.54× / 4.98 | 3.39× / 4.94 | 3.48× / 5.17 | 3.37× / 4.61 |
| $c=1$，高熵 (High) | **2.31× / 3.12** | 2.17× / 2.92 | 2.17× / 3.04 | 2.13× / 3.03 | 2.13× / 2.80 |
| $c=32$，低熵 (Low) | **1.83× / 5.41** | 1.75× / 4.96 | 1.73× / 4.92 | 1.75× / 5.14 | 1.70× / 4.58 |
| $c=32$，高熵 (High) | **1.39× / 3.14** | 1.33× / 2.94 | 1.36× / 3.05 | 1.34× / 3.04 | 1.30× / 2.81 |

### 消融实验
以下汇总了论文在 Qwen3-8B 贪心解码（$c=1$）下的三项核心消融实验：干扰项惩罚（固定总重排序权重）、解码规则对比（贪心 vs 精确 Viterbi 动态规划）以及与 DFlash2 草稿端分组因果卷积的组合效果（`LiLiCorr + conv`）。

| 消融配置 | GSM8K $\tau$ | MATH-500 $\tau$ | AIME 2025 $\tau$ | HumanEval $\tau$ | SPEED $\tau$ | 9 基准均值变化说明 |
|------|------|------|------|------|------|------|
| LiLiCorr (完整模型，贪心解码) | 7.557 | 9.064 | 8.156 | 7.077 | 4.925 | 基准（9 基准均 $\tau=6.44$，TPS 675） |
| w/o $\mathcal{L}_{\mathrm{dist}}$（仅 $\mathcal{L}_{\mathrm{CE}}+\mathcal{L}_{\text{DFlash}}$） | 7.407 | 9.031 | 8.019 | 6.819 | 4.866 | 9 个基准全线下降，均掉 1.5%（HumanEval 掉 3.8%） |
| 精确 Viterbi DP 解码（替换贪心） | 7.408 | 8.846 | 7.792 | 7.018 | 4.756 | 9 个基准全线下降，均掉 2.64%（AIME 掉 4.46%） |
| LiLiCorr + conv（叠加 DFlash2 卷积） | **7.72** | **9.24** | **8.28** | **7.39** | **4.99** | 9 基准均 $\tau$ 升 2.3%（6.59），8B 吞吐 +0.6%，头开销增 0.136 ms |

### 关键发现
- **干扰项惩罚与局部贪心解码均精准命中前缀接受特性**：去掉 $\mathcal{L}_{\mathrm{dist}}$ 后所有 9 个基准的接受长度全部下降（平均 -1.5%）；而用理论上更强的精确 Viterbi 动态规划去最大化整块得分之和，反而使 9 个基准的接受长度平均下降 2.64%，实证了在前缀接受机制下“保早期槽位优先于整块总分最优”的判断。
- **吞吐优势来自“高接受长度 + 极低头开销”的双重平衡**：在 $T=1$ 采样模式下，DSpark 在 Qwen3-8B 上的平均接受长度虽比 LiLiCorr 高 3.1%（5.63 vs 5.46），但因其每槽位串行运行修正网络导致头耗时达 0.779 ms（LiLiCorr 的 2.6 倍），最终 LiLiCorr 每秒完成验证块数多 7.2%，反而在吞吐上全面领先。
- **分布外泛化能力突出且高并发稳定**：在 SPEED 的 11 个细分类别（双规模双温度共 44 项）中 LiLiCorr 全部最快，其中领先幅度最大的正是训练集中唯一被排除的多语言（Multilingual）类别（Qwen3-4B 贪心下接受长度 +7.4%、吞吐 +6.3%）。同时，从并发 1 增至 32 时，LiLiCorr 的接受长度几乎不变（波动在 -1.4% 至 +0.5%）。
- **候选池规模 $K$ 存在明确拐点**：作者测试了 $K=4$ 与 $K=16$，前者真实 token 覆盖率不足限制重排序上限，后者引入的尾部低概率候选收益甚微却增大了格点计算开销，两者实测吞吐均不及 $K=8$。

## 亮点与洞察
- **“局部成对形式 + 全局上下文向量”的解耦设计**：仅对相邻槽位做双向量余弦内积，使打分退化为极易硬件优化的批量矩阵乘法，同时让 2 层双向 Transformer 预先看遍全块候选与目标隐状态，把全局依赖无损折叠进低维向量里，避免了显式高阶耦合的计算爆炸。
- **单位余弦缩放稳定联合训练**：直接做无约束内积会在与 DFlash 联合微调时引发得分量级发散并破坏草稿器主干，将 `out`/`in` 向量归一化到单位球面并乘固定缩放 $\sigma=8.0$，既封死了量级漂移又避开了 sigmoid/tanh 饱和区，是个简洁且可复用的工程 trick。
- **非可微 Top-$K$ 池上的梯度穿透联合微调**：在不做 Gumbel-Softmax 等复杂松弛的前提下，直接固定选出的 Top-$K$ 索引，让重排序损失通过草稿对数概率和隐状态回传至 DFlash，既保持推理零改动，又让草稿器学会输出“更易被重排成连续长前缀”的候选分布。
- **可迁移的设计范式**：这种“轻量全格点上下文编码 + 双向量矩阵打分 + 前缀对齐局部损失”的思路可直接迁移到离散扩散文本生成的一步精修、非自回归机器翻译的束搜索替代，以及任何需要从并行边际分布中低延迟恢复顺序连贯性的结构化预测任务。

## 局限与展望
- **受限于草稿器 Top-$K$ 覆盖上限（作者承认）**：LiLiCorr 只在草稿器提议的 Top-$K$ 候选中重排，一旦真实 token 未进入前 $K$ 名便永远无法挽回，可达到的接受长度严格受限于 DFlash 的 Top-$K$ 覆盖率。
- **仅显式耦合相邻槽位（作者承认）**：尽管每个向量编码了全块上下文，但远距离槽位（如槽位 $s$ 与 $s+2$ 或跨短语括号匹配）之间的证据最终仍被压缩到相邻两槽位的一个标量余弦分中；显式建模跨距耦合能否抵消其额外开销尚待探索。
- **实验规模与长上下文覆盖有限**：本文仅在 4B 与 8B 两个中小尺寸 Qwen3 模型（且关闭思考模式）以及 1K/2K 输入长度内验证，尚未考察 70B+ 超大模型、开启长链推理（reasoning mode）以及 32K+ 长上下文场景下重排序头延迟占比与接受长度收益的变化。
- **未公开官方代码与更大块长探索**：论文固定块长 $B=16$，在更高接受率的代码或数学场景下（如 MATH-500 已达 $\tau=9.06$），扩大块长至 24 或 32 时格点长度 $(B-1)\times K$ 线性增长带来的注意力开销与收益权衡值得进一步测试。

## 相关工作与启发
- **vs DFlash**：DFlash 是本文构建其上的扩散式并行块草稿器，单次前向出块但仅用逐槽位边际交叉熵训练；LiLiCorr 在其上叠加 3.3% 延迟开销的单次前向相关性头并联合微调，在全部 72 项测试中接受长度提高 7%–19%、全面加速。
- **vs DFlash2**：同期工作 DFlash2 同样单次前向重排，但用静态词表级前驱/后继嵌入内积打分，对任意语境中的同一对 token 给出相同分数；LiLiCorr 的向量融合了全块候选与目标隐状态，上下文感知更强，在多语言等分布外任务和采样模式下优势显著，且与 DFlash2 的草稿端分组因果卷积正交可叠加。
- **vs Domino / DSpark**：两项同期工作也在草稿端恢复连贯性，但采用逐槽位自回归修正网络，延迟开销是 LiLiCorr 的 2.0–2.6 倍（0.611 / 0.779 ms vs 0.299 ms）；尽管 DSpark 在 $T=1$ 下偶尔获得略长接受前缀，LiLiCorr 凭借高得多的块吞吐率在实际端到端服务速度上胜出。
- **vs DDTree**：DDTree 将并行草稿边际展开为候选树交由目标模型单次验证，免训练但把相关性开销转移给了目标模型且依赖效率较低的树注意力，在高并发计算受限场景下扩展性远不如草稿端单次重排的 LiLiCorr。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将并行草稿边际相关性建模为全格点上下文双向量余弦打分，并与前缀接受对齐的局部目标和干扰项惩罚结合，思路清晰巧妙。
- 实验充分度: ⭐⭐⭐⭐⭐ 在统一优化的 SGLang 生产级后端上公平对比三项强同期基线，覆盖双规模、双温度、9 基准、6 并发度共 72 项配置及多项关键消融。
- 写作质量: ⭐⭐⭐⭐⭐ 动机直击痛点，数学推导与工程细节交代极其透明严谨，实验分析客观克制。
- 价值: ⭐⭐⭐⭐⭐ 为扩散式并行推测解码提供了延迟仅 ~3% 且高并发友好的通用连贯性恢复方案，工程落地价值极高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Draft in Parallel, Condition Through Depth: Adjacent Causal Injection for Speculative Decoding](draft_in_parallel_condition_through_depth_adjacent_causal_injection_for_speculat.md)
- [\[ICLR 2027\] DEdit: Iterative Draft Editing for Speculative Decoding](dedit_iterative_draft_editing_for_speculative_decoding.md)
- [\[ICLR 2027\] LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers](loopspec_pipelined_self-speculative_decoding_for_looped_transformers.md)
- [\[ICLR 2027\] Early-Bird Decoding: Accelerating Diffusion LLMs with Learnable Block Sizes and Parallel Sampling](early-bird_decoding_accelerating_diffusion_llms_with_learnable_block_sizes_and_p.md)
- [\[ICLR 2027\] D-cut: Adaptive Verification Depth Pruning for Batched Speculative Decoding](d-cut_adaptive_verification_depth_pruning_for_batched_speculative_decoding.md)

</div>

<!-- RELATED:END -->
