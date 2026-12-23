---
title: >-
  [论文解读] Multi-Token Prediction and Alternative Tokenization Improve Learning Latent Multi-Hop Graph Search at Scale
description: >-
  [ICLR 2027][Reasoning][多 Token 预测] 本文系统剖析了语言模型在未见图上学习潜在多跳最短路搜索时遭遇约 50 节点扩展瓶颈的两大独立根因——下一 Token 预测（NTP）的监督退化与序列化词元化缺陷，并联合提出基于 Plackett-Luce 排序损失的多 Token 预测（PL-RITF）、节点列表后缀（+N）与结构化标注（STAN），在无需扩大模型规模或引入显式草稿本的前提下，将可稳定学习的图规模扩展至 125 节点（2.5 倍）且训练步数缩减至约 1/3。
tags:
  - "ICLR 2027"
  - "Reasoning"
  - "多 Token 预测"
  - "潜在多跳推理"
  - "图搜索"
  - "结构化标注"
  - "词元化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_reasoning/multi-token_prediction_and_alternative_tokenization_improve_learning_latent_mult/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_reasoning/multi-token_prediction_and_alternative_tokenization_improve_learning_latent_mult/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Multi-Token Prediction and Alternative Tokenization Improve Learning Latent Multi-Hop Graph Search at Scale

**会议**: ICLR 2027  
**arXiv**: [2610.31439](https://arxiv.org/abs/2610.31439)  
**OpenReview**: [https://openreview.net/forum?id=Ty1kT3NAss](https://openreview.net/forum?id=Ty1kT3NAss)  
**领域**: Reasoning  
**关键词**: 多 Token 预测, 潜在多跳推理, 图搜索, 结构化标注, 词元化  
**网页版**: [https://papernotes.org/ICLR2027/llm_reasoning/multi-token_prediction_and_alternative_tokenization_improve_learning_latent_mult/](https://papernotes.org/ICLR2027/llm_reasoning/multi-token_prediction_and_alternative_tokenization_improve_learning_latent_mult/)  

## 一句话总结
本文系统剖析了语言模型在未见图上学习潜在多跳最短路搜索时遭遇约 50 节点扩展瓶颈的两大独立根因——下一 Token 预测（NTP）的监督退化与序列化词元化缺陷，并联合提出基于 Plackett-Luce 排序损失的多 Token 预测（PL-RITF）、节点列表后缀（+N）与结构化标注（STAN），在无需扩大模型规模或引入显式草稿本的前提下，将可稳定学习的图规模扩展至 125 节点（2.5 倍）且训练步数缩减至约 1/3。

## 研究背景与动机
在多跳推理中，给定世界模型与查询，答案往往无法一步直出，而必须在隐含的推理图上组合多步关系才能抵达。在自然语言大模型上直接研究这一能力容易受到预训练语料共现和语义捷径的干扰，难以分辨模型是在真正做结构遍历还是在背诵语义关联。因此，先前工作（Bachmann & Nagarajan, 2024；Saparov et al., 2025）将「给定未见符号图和起止节点、不借助思维链或草稿本直接生成最短路径」作为受控理论模型来隔离潜在多跳推理能力。然而，尽管理论表明仅需 $O(\log k)$ 层的小型 Transformer 就足以表达 $k$ 跳最短路搜索，实践中的语言模型却在图规模扩展到约 50 个节点时撞上「扩展墙」，训练变得极度不稳定、不同随机种子方差巨大甚至完全无法收敛。

更棘手的是，先前研究已经排除了两条看似直观的出路：增大模型参数量无助于突破扩展墙，而引入 BFS 草稿本或显式思维链不仅导致序列长度急剧膨胀、难以扩展，更会通过预排好的遍历顺序把未知拓扑的图搜索强行坍缩成一条线性回溯链，破坏了研究一般多跳推理的理论前提。与此同时，虽然路径星型图（path-star graph）暴露了 NTP 在教师强制（teacher forcing）下容易被「聪明汉斯捷径（Clever Hans Cheat, CHC）」吞噬监督信号的问题，但这一分析此前只局限于特定对抗拓扑，且单纯把 NTP 换成多 Token 预测（MTP）在一般随机图上仍无法独自推倒 50 节点的扩展墙，说明除了监督目标之外还有被忽视的表示层瓶颈。

本文从「监督信号」和「输入词元化」两条正交主线切入：先用「选择节点（choice node）」把 CHC 推广到任意图拓扑，证明 MTP 能在几乎不依赖图拓扑的前提下提供最优二次监督密度与隐式混合多跳训练（MMHT）；再针对稀疏乱序边列表上的因果注意力碎片化路由与位置编码破坏置换不变性两个痛点，设计不引入查询先验的轻量输入改造。**核心 idea：用基于 Plackett-Luce 列表排序的动态窗口多 Token 预测（PL-RITF）修复多跳监督退化，并与追加节点列表（+N）和无位置泄露的结构化边标注（STAN）正交结合，让小型 Transformer 稳定学会大规模潜在多跳图搜索。**

## 方法详解

### 整体框架
给定无权图 $\mathcal{G}=(\mathcal{N},\mathcal{E})$ 和起止节点查询 $Q=(s,t)$，模型需要在无显式草稿本的上下文内（in-context）设定下直接自回归生成最短路径 $\pi = u_0 u_1 \dots u_k$（其中 $u_0=s, u_k=t$）。输入侧先将乱序边列表 $E$ 通过结构化标注（STAN）把每条边压缩为三列超 Token 并剥离边级位置编码，再在后面拼接按出现顺序排列的节点列表 $N$ 构成完整前缀 $[Q, E, N]$；模型主体保持标准小型 Transformer（支持 Prefix LM 与 Causal LM 两种注意力掩码），仅在训练期于倒数第二层挂接一个基于 Plackett-Luce 损失的动态窗口多 Token 预测头（PL-RITF），推理期仍完全沿用标准单步 NTP 解码，不增加任何推理开销。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：查询 Q=(s,t) + 乱序边列表 E"] --> B["结构化标注 (STAN)<br/>边压缩为三列超 Token，移除边位置编码"]
    B --> C["追加节点列表 (+N)<br/>拼接去重节点序列提供统一聚合支架"]
    C --> D["Transformer 编码与路径解码<br/>Prefix LM 或 Causal LM（11 层）"]
    D --> E["训练期双头监督：PL-RITF 多 Token 预测<br/>末层 NTP 头（语义标签平滑）+ 倒数二层 Plackett-Luce 头"]
    E -->|推理期仅保留末层 NTP 头| F["输出：自回归生成最短路径 π"]
```

### 关键设计

**1. 结构化标注 (STAN)：剥离边级位置泄露并将边序列缩短为 1/3**

图边集合 $\mathcal{E}$ 在数学上天然具备置换不变性，但标准序列化标注（SEAN）把一条边拆成三个连续 Token（`u v |`），导致同一个节点 ID 在不同边里重复出现时只能依赖位置编码 $\phi$ 来区分归属，从而在无意中向模型泄露了边列表的随机排列顺序，放大了训练方差与伪相关。

STAN 将每条边改写为一个三列结构化超 Token $\hat{z}_{\hat{i}} = [x_i, x_{i+1}, \texttt{|}] \in \mathbb{Z}_+^{3}$，直接用边分隔符列替代原来的位置 ID 列，把原本串行的三个 Token 合并为单个唯一输入位置。对于节点列表中的单个节点 $u$，则通过复制内容列并配以节点标记符构造 $[u, u, \texttt{/}]$，同样保持置换不变；仅在查询 $Q$ 和目标路径 $\pi$ 上保留顺序位置编码以支持自回归输出。这一改动无需改变 Transformer 主干结构（基线原本就对内容与位置嵌入做拼接投影），同时把边列表 $E$ 的序列长度直接压至原来的 $1/3$。

**2. 追加节点列表 (+N)：缓解稀疏乱序边流下的碎片化信息路由**

为了防止模型利用 BFS 顺序等结构捷径，边列表 $E$ 必须随机打乱；而为了支持较长的最短路径 $k$，图又必须是稀疏的。在因果注意力下，稀疏乱序的边流在前缀大部分区间内都呈大量互不连通的孤立片段，模型无法提前跨边聚合信息，被迫把路由计算推迟到前缀末尾，耗尽顺序计算深度。

受重复输入绕过因果限制的启发，作者没有重复杂乱的边列表 $[Q, E, E]$，而是在边列表之后追加一份去重的节点列表 $N$，形成 $[Q, E, N]$（节点按其在打乱后边列表中的首次出现顺序排列）。每个节点在 $N$ 中拥有一个固定且不依赖查询的汇聚槽位，能够集中吸收前缀中分散在各处的关联边信息。值得注意的是，由于 $N$ 完全由 $E$ 确定而不依赖查询 $(s,t)$，该设计不会破坏一般多跳图搜索的理论前提；且消融实验意外发现 $+N$ 对双向编码的 Prefix LM 同样带来巨大增益，说明其作用不止于绕过因果掩码。

**3. 选择节点理论与 PL-RITF 多 Token 预测：以二次拓扑无关监督破解 CHC 与锁定现象**

为解释为何 NTP 在大规模图搜索上表现乏力，作者将路径星型图上的「聪明汉斯捷径（CHC）」推广到任意图拓扑：给定已生成的路径前缀 $\pi_{\le u_{i-1}}$，若节点 $u_{i-1}$ 的未访问邻居数（即选择度 $|c(u_{i-1}, \pi_{\le u_{i-1}})|$）大于 1，则称其为选择节点（choice node）；反之若选择度为 1，模型只需查表那条唯一出边即可预测下一个节点，完全不需要多跳搜索。因此，在 NTP 下只有选择节点能提供有效多跳监督，单条路径的顺序样本效率（SSE）退化为选择节点数 $c(\pi)$，高度依赖图拓扑，且在路径星型图等对抗拓扑上还会触发「锁定（lockout）」——一旦较短跳数 $k'$ 的样本学会、损失趋近于 0，模型就失去低跳课程信号，后续更难的 $k'$ 彻底学不动。

MTP 通过从每个位置 $i-1$ 同时预测未来多步节点 $u_j$（$j \ge i$）打破了这一局限：只要跨度 $j-i > 0$，即使 $u_{i-1}$ 本身是非选择节点，模型也必须跳过未观测的中间节点完成 $j-i+1$ 跳潜在搜索才能命中 $u_j$。由此，MTP 在单条长度 $k+1$ 的路径上覆盖全部 $k(k+1)/2 - 1$ 个非平凡子路径，扣除 CHC 吸收的线性项后，有效 SSE 达到 $k(k+1)/2 - (k - c(\pi))$：随着 $k$ 增大，二次项压倒线性拓扑项，使高密度监督和隐式混合多跳训练（MMHT）几乎与图拓扑无关，并且避免了锁定现象。

在具体实现上，作者提出概率化的 Plackett-Luce 未来排序损失（PL-RITF），支持动态扩展至整条剩余路径 $n=k$，无需像 Medusa 等固定窗口方法那样受限于 $n \approx 4$。在位置 $i$，将未来路径节点按时间先后排成偏序 $u_i \succ u_{i+1} \succ \dots \succ u_k$，视作词表上的无放回 softmax 抽样过程：每预测完一个排序位置 $j$，就将已排节点从归一化候选集 $\mathcal{Z}_j = \mathcal{V} \setminus \{u_i, \dots, u_{j-1}\}$ 中剔除：

$$L_{\mathrm{RITF}}(i) = -\sum_{j=i}^{k} \log \frac{\exp(u_j^i)}{\sum_{v \in \mathcal{Z}_j} \exp(v^i)}$$

借助 GPU 上的排序 gather 与对数空间累积 log-sum-exp，该损失可完全并行计算。更重要的是，作者发现末层隐状态表征的是「语义下一词分布」，而 PL-RITF 需要的是「时序前后分布」，直接共享末层会产生分布冲突；因此 MTP 头专门挂接在倒数第二层 $L-1$，仅新增一个输出投影矩阵（推理期丢弃），并在末层 NTP 头上针对「多条等价最短路」引入多标签语义标签平滑，避免单路径 one-hot 目标造成低损失期的梯度尖峰。

### 损失函数 / 训练策略
主实验统一采用从零训练的小型 Transformer（$L=11$ 层、隐藏维 256、4 注意力头，路径星型图用 $L=8$ 层），使用可学习的 one-hot 初始化节点嵌入与可学习位置嵌入；优化器选用 Sophia（学习率 $5\times 10^{-4}$、500 步 warmup、无权重衰减且关闭所有 dropout，作者指出关闭正则化对离散算法任务至关重要）。批量大小为 1000 个在线 C++ 生成的唯一图实例，最大训练步数 75k（路径星型图 50k），连续两次评测在最大跳数窗口 $k' \in \{k-5, \dots, k\}$ 上任务准确率（TACC，验证生成路径是否为图上合法最短路）超过 95% 即早停。在一般随机图（ERG）和欧氏图（EG）上采用按训练 SACC 倒数加权的真实课程学习（并用 $1/2k$ 平滑以防遗忘），在路径星型图（PSG）上关闭课程以直接观测学习动态与锁定现象。

## 实验关键数据

### 主实验
论文在三大图拓扑（Erdős-Rényi 随机图 ERG、欧氏图 EG、路径星型图 PSG）以及三项辅助多跳任务（Khops、Khops-Gen、BFS-SP）上共运行约 2,900 次从零训练实验（每组 5 个随机种子，在 10k 未见图上评测），主要以达到 $>95\%$ TACC 所需训练步数与收敛稳定性衡量扩展性：

| 任务 / 图拓扑 | 模型与配置 | 可稳定学习的最大规模 | 训练效率 / 关键表现 |
|---|---|---|---|
| ERG 最短路（Prefix LM） | 基线（SEAN，无 +N，NTP） | $|\mathcal{N}| \approx 50$（高方差） | 50 节点处多组种子不收敛或逼近 75k 步上限，且步数不随 $k$ 单调变化 |
| ERG 最短路（Prefix LM） | **STAN + N + MTP（本文）** | **$|\mathcal{N}| = 125$（2.5 倍）** | 50 节点步数骤降并消除种子方差；125 节点在约 25k 步内（约 1/3 上限）稳定收敛 |
| ERG 最短路（Causal LM） | **STAN + N + MTP（本文）** | **$|\mathcal{N}| = 125$** | 整体慢于 Prefix LM，但 MTP 相比 NTP 将学习步数直接减半，且随 $k$ 与 $|\mathcal{N}|$ 扩大差距拉大 |
| PSG 路径星型图（Prefix LM） | STAN + N + NTP（仅样本间 MMHT） | $|\mathcal{N}| = 65$（$k=8, d=8$） | 首次仅用 NTP + 样本间 MMHT 稳定突破 $k=4$；$k=9, d=8$ 起出现部分种子锁定失败 |
| PSG 路径星型图（Prefix LM） | **STAN + N + MTP（本文）** | **$|\mathcal{N}| = 151$（$k=15, d=10$）** | 在所有测试 $(k, d)$ 规模下几乎瞬时收敛，完全消除锁定现象 |
| EG 欧氏图（Prefix LM） | STAN + N + NTP vs. MTP | $|\mathcal{N}| = 125$ | 小规模下两者接近，扩展到 125 节点后 MTP 开始显现清晰步数优势 |

### 消融实验
在 $|\mathcal{N}|=50$ 的 ERG 最短路任务及限制混合多跳分布的 PSG 诊断实验上，各组件及训练信号的独立贡献如下：

| 配置 | 架构 | 关键现象与结论 |
|---|---|---|
| Baseline（SEAN） | Prefix LM / Causal LM | 种子间方差极大，Prefix LM 甚至出现步数不随跳数 $k$ 增长的异常行为 |
| + N（仅追加节点列表） | Prefix LM & Causal LM | 单项提效最显著，大幅拉低步数，但种子间仍有明显噪声；对无因果掩码的 Prefix LM 同样大幅有效 |
| + STAN（仅结构化标注） | Prefix LM & Causal LM | 显著消除跨种子方差，恢复步数随 $k$ 增长的预期扩展规律，但单独使用时未必稳定优于基线；对无法置换不变的 Causal LM 同样有效 |
| STAN + N（双词元化组合） | Prefix LM & Causal LM | 强协同效应：以极低方差和极少步数稳定收敛，贡献了突破扩展墙的主要实证增益 |
| STAN + N + MTP（完整方案） | Prefix LM & Causal LM | 与词元化增益正交叠加；随 $k$ 和 $|\mathcal{N}|$ 增大优势持续扩大，Causal LM 步数减半，PSG 上差距悬殊 |
| PSG 限制 MMHT（仅采样 $k' \in [6,9]$） | Prefix LM + NTP（$k=9, d \in \{6,8\}$） | 全部种子完全失败（对比全范围 $k' \in [3,9]$ 时 $d=6$ 全成功、$d=8$ 有 3/5 成功），直接因果验证了「低跳样本损失归零导致锁定」机制 |
| 辅助任务（Khops / Khops-Gen / BFS-SP） | Causal LM（$L=7$） | MTP/排序代理全面加速收敛；Khops-Gen 缺少混合多长度训练（MMLT）时扩展极差；完整 BFS-SP 因序列过长在 $|\mathcal{N}|=50, 75$ 上训练不可行，仅在 $|\mathcal{N}|=40$ 跑通 |

### 关键发现
- **词元化与监督目标高度正交**：STAN 与 $+N$ 贡献了突破 50 节点扩展墙的最大实证幅度并彻底平抑了跨种子方差（将未来实验所需重复种子数从 11–14 次降至 3–5 次），而 MTP 在此基础上进一步随图规模与跳数放大步数优势，说明两者解决的是不同层面的扩展障碍。
- **动机假设的「反证」同样极具价值**：作者专门设计了可证伪的交叉消融——结果发现 $+N$ 对不受因果掩码限制的 Prefix LM 依然有效，而 STAN 对不可能具备真置换不变性的 Causal LM 依然有效。这证明两种词元化确实是扩展墙的真实解法，但其起效机制超出了最初的「碎片化路由」与「置换不变性」解释。
- **NTP 并非不能规划，但受制于「锁定现象」**：在 STAN + N 条件下，纯 NTP 仅凭样本间 MMHT 就把路径星型图推到了 $k=8, d=8$（65 节点），直接反驳了「NTP 原则上无法学会规划」的观点；但继续扩大时，模型在逐级攻克低 $(k', d')$ 子问题后，低跳样本损失归零不再贡献梯度，导致模型把自己「锁死」在无低跳课程的状态中。MTP 的隐式二次子路径目标始终保持足够难度，从根源上防止了「丢失损失」。
- **草稿本会偷偷改变问题本身**：BFS-SP 虽然在 40 节点上可学，但不仅序列长度爆炸且在生成草稿本阶段 MTP 毫无优势，更本质的是它把未知拓扑的图搜索降格成了固定树上的线性链回溯（计算上等价于 Khops-Gen），不再是真正的潜在规划任务。

## 亮点与洞察
- **从「选择节点」推导出的拓扑无关 MTP 定理**：将路径星型图特例抽象为任意图上的选择度 $|c(u_{i-1}, \pi_{\le u_{i-1}})|$，清晰揭示 NTP 监督效率 $c(\pi)$ 强依赖拓扑、而 MTP 凭借二次项 $k(k+1)/2$ 实现近乎拓扑无关的最优 SSE 与隐式 MMHT。最令人拍案叫绝的是，作者还由此顺推证明了掩码离散扩散（MDM）在该任务上只监督了 MTP 子路径集合的严格子集。
- **倒数第二层挂接 PL-RITF 头的解耦思路**：通过把 Plackett-Luce 无放回排序损失挂到第 $L-1$ 层而非末层，干净地区分了「时序前后分布」与「语义下一词分布」，既实现了动态全窗口 $n=k$ 的多 Token 监督，又保持了推理零改动与 GPU 向量化高效训练。
- **诚实汇报「实验成功但假设被证伪」的科研范式**：论文没有事后粉饰 $+N$ 和 STAN 的归因，而是直接展示 Prefix LM 与 Causal LM 交叉消融如何证伪了单一归因，并明确指出 STAN 同时耦合了去除位置编码、置换不变和长度缩减为 1/3 三个因素。
- **多跳训练中 MMHT 与 MMLT 的双轴视角**：在辅助任务 Khops-Gen 中提炼出与混合多跳（MMHT）并列的混合多长度训练（MMLT）概念，提示在结构化推理数据配方设计中，实例规模分布与推理步数分布同等重要，这一思路可直接迁移到代码推理、定理证明等合成数据课程设计。

## 局限与展望
- **词元化增益的深层机理尚未完全阐明**：STAN（同时改变通道、置换性与长度）和 $+N$ 在双架构上都有效，说明其收益超出了碎片化路由与置换不变性假设，具体是哪种内部注意力计算模式受益仍需后续机理分析。
- **仅聚焦域内（in-domain）扩展，未测试域外（OOD）长度与拓扑泛化**：固定深度的 11 层 Transformer 理论上受限于 $O(\log k)$ 表达上界，无法无限外推到更长路径；作者使用可学习位置嵌入以排除归纳偏置混淆，后续若结合循环 Transformer（looped transformer）与可外推位置编码，有望同时测试域外泛化并检验参数绑定是否能根治锁定现象。
- **向自然语言多跳推理迁移存在「Token ≠ 跳」的鸿沟**：本文 MTP 的最优性依赖「每个目标 Token 恰好对应推理图上的一跳」，而自然语言中一个推理步骤往往跨越数十个 Token；如何结合非连续未来窗口或语义步级目标（如 concept/step-level MTP）将该理论落地到真实 LLM 预训练，仍是开放难题。
- **实验结果主要以收敛步数曲线呈现，缺少统一数值汇总表与大模型迁移验证**：主文与附录多为折线/散点图展示 2,900 次运行的步数趋势，且 STAN 修改了输入通道格式，如何无痛适配已预训练的通用 LLM 仍待工程验证。

## 相关工作与启发
- **vs Bachmann & Nagarajan (2024, Path-Star & Teacherless)**：前者在路径星型图上发现了 CHC 并提出完全去掉教师强制的 teacherless 训练，认为 NTP 无法学会规划；本文将其推广到任意图拓扑并指出 teacherless 仅保留了 Eq. 3 中最难的 $i=1$ 那 $k$ 项，而完整 MTP 借助部分教师强制提供全部二次项，同时证明 NTP 在合适词元化与 MMHT 下也能解到 65 节点。
- **vs Saparov et al. (2025, Transformers Struggle to Learn to Search)**：后者系统评测了随机图搜索、模型扩容与 DFS/选择-推理草稿本，仍卡在约 50 节点扩展墙；本文沿用其受控设定与在线图生成思路，通过 MTP + STAN + N 组合将可学习规模推至 125 节点并揭示草稿本会坍缩推理图拓扑。
- **vs Gloeckle et al. (2024) / Medusa 等固定窗口 MTP**：后者采用固定小窗口（通常 $n \approx 4$）的多预测头，难以覆盖长程多跳依赖；本文的 PL-RITF 用单个概率列表排序头支持动态全窗口 $n=k$，在长路径规划上具有理论最优的样本效率。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将 CHC 推广为任意图选择节点理论并提出概率化 PL-RITF 与 STAN/+N 组合，理论洞察与方法简洁度俱佳，仅词元化深层机理尚留悬念。
- 实验充分度: ⭐⭐⭐⭐⭐ 横跨三大图拓扑、两种 LM 掩码及三项辅助任务共计约 2,900 次从零训练实验，且专门做了可证伪消融与限制 MMHT 干预验证。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑链极其严密，对假设被证伪、作用域边界和草稿本的理论缺陷都坦诚直面，附录自洽详尽。
- 价值: ⭐⭐⭐⭐☆ 为理解语言模型潜在多跳推理的可学习性、MTP 的本质收益以及结构化输入词元化提供了扎实基准与重要启示。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Train for Many, Update with One: Improving Multi-Sample Reasoning via Fenchel-Bregman Posterior Learning](train_for_many_update_with_one_improving_multi-sample_reasoning_via_fenchel-breg.md)
- [\[ACL 2025\] Beyond the Answer: Advancing Multi-Hop QA with Fine-Grained Graph Reasoning and Evaluation](../../ACL2025/llm_reasoning/beyond_the_answer_advancing_multi-hop_qa_with_fine-grained_graph_reasoning_and_e.md)
- [\[ICLR 2027\] Aligning Faithfulness for Theory-Scale Autoformalization](aligning_faithfulness_for_theory-scale_autoformalization.md)
- [\[EMNLP 2026\] ToolForge: A Data Synthesis Pipeline for Multi-Hop, Multi-Turn, and Self-Reflective Tool-Use Data](../../EMNLP2026/llm_reasoning/toolforge_a_data_synthesis_pipeline_for_multi-hop_multi-turn_and_self-reflective.md)
- [\[EMNLP 2026\] PRISM: Agentic Retrieval with LLMs for Multi-Hop Question Answering](../../EMNLP2026/llm_reasoning/prism_agentic_retrieval_with_llms_for_multi_hop_question_answering_1764.md)

</div>

<!-- RELATED:END -->
