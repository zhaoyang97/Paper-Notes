---
title: >-
  [论文解读] HARP: Efficient Data Selection for Finetuning Large Language Models
description: >-
  [ICLR 2027][LLM效率][大语言模型微调] 本文提出层次化主动区域剪枝框架 HARP，通过将微调语料组织为节点—叶子两级层次结构、仅评测少量代表性叶子并用经验贝叶斯后验推断未测叶子效用，再结合保守与扩展两种领域包络动态截断最佳前缀，在 36 组 LLM 微调设置上以少约 9 倍（相较 10k 预算基线）和 75 倍（相较全量微调）的样本量取得 64.2% 的最高平均准确率。
tags:
  - "ICLR 2027"
  - "LLM效率"
  - "大语言模型微调"
  - "数据选择"
  - "层次化聚类"
  - "经验贝叶斯"
  - "子集优化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_efficiency/harp_efficient_data_selection_for_finetuning_large_language_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_efficiency/harp_efficient_data_selection_for_finetuning_large_language_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# HARP: Efficient Data Selection for Finetuning Large Language Models

**会议**: ICLR 2027  
**arXiv**: [2606.07690](https://arxiv.org/abs/2606.07690)  
**OpenReview**: [https://openreview.net/forum?id=ntDX6zio1N](https://openreview.net/forum?id=ntDX6zio1N)  
**领域**: LLM效率  
**关键词**: 大语言模型微调, 数据选择, 层次化聚类, 经验贝叶斯, 子集优化  
**网页版**: [https://papernotes.org/ICLR2027/llm_efficiency/harp_efficient_data_selection_for_finetuning_large_language_models/](https://papernotes.org/ICLR2027/llm_efficiency/harp_efficient_data_selection_for_finetuning_large_language_models/)  

## 一句话总结
本文提出层次化主动区域剪枝框架 HARP，通过将微调语料组织为节点—叶子两级层次结构、仅评测少量代表性叶子并用经验贝叶斯后验推断未测叶子效用，再结合保守与扩展两种领域包络动态截断最佳前缀，在 36 组 LLM 微调设置上以少约 9 倍（相较 10k 预算基线）和 75 倍（相较全量微调）的样本量取得 64.2% 的最高平均准确率。

## 研究背景与动机
监督微调（SFT）是让预训练大语言模型遵循指令并适配下游任务的核心手段，但现实中的指令语料往往充斥着冗余、近重复、低信息量乃至与目标评测分布错位的样本；已有研究（如 LIMA）表明，少量高质量子集甚至能超越全量微调。当前的数据选择方法主要分化为两派：一派是免训练（train-free）方法，如基于 n-gram 重要性采样的 DSIR、基于子模分桶的数据集量化 DQ 或各类嵌入聚类与启发式质量过滤，它们开销极低却只能依赖代理信号，例如与验证集的高嵌入相似度并不能保证真正提升下游准确率；另一派是训练驱动（train-based）方法，如基于梯度影响函数的 LESS、面向不可微指标的策略梯度估计 NICE 以及基于 Shapley 值的 SHED，这类方法能直接对齐下游目标，却需要针对海量候选样本或簇执行昂贵的「微调—评测」循环或逐样本梯度存储，计算成本难以承受。

这一现状的核心矛盾在于**下游目标对齐度**与**选择计算成本**之间的两难：若完全不经过真实微调动态，代理指标容易与最终准确率脱节甚至在含噪语料上选出有害样本；若在样本级或细粒度簇级穷举训练评测，组合爆炸和重复验证开销又会让数据选择本身比全量微调更昂贵。此外，固定预算（如硬选 10,000 条）的做法在噪声池上极易引入负面样本，反而拉低模型原有能力。

本文从数据局部几何结构与一阶效用建模切入：既然语义相近的数据区域在微调动态上具有局部平滑性，就不必逐条或逐簇评测，而可以只测少量代表性局部区域，再用统计收缩把实测信号稳健地外推到整个语料池，并在组合阶段显式区分「冗余收益」与「叠加伤害」。**核心 idea：提出 HARP 框架，将微调候选池划分为节点—叶子两级层次结构，仅对少量代表性叶子做 1-epoch 微调评测并通过核插值与经验贝叶斯收缩推断其余叶子的领域主效应，最后利用保守覆盖包络（HARP-C）和扩展加性包络（HARP-E）按边际增益贪心排序并动态选取最优前缀子集。**

## 方法详解

### 整体框架
HARP 的目标是在给定样本预算上限 $B$ 下，从候选训练集 $\mathcal{D}$ 中选出使下游多领域平均效用 $U(A)$ 最大化的子集。整个流程分为三个紧密衔接的阶段：首先在嵌入空间中用覆盖导向的锚点划分构建「父节点—叶子」两级层次，把原子选择单元从单条样本聚合为大小受控的叶子；接着在每个父节点内抽取少量代表性叶子执行轻量微调并在固定验证集各领域上实测主效应，通过余弦核插值与经验贝叶斯收缩得到所有叶子的领域主效应矩阵；最后在活跃领域上分别构造保守覆盖包络（HARP-C）与扩展加性包络（HARP-E），以贪心边际增益生成叶子前缀序列，并取包络估计效用最高的最佳前缀作为最终微调子集。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["候选训练集与固定验证集<br/>(多领域划分 + 基础模型基线)"] --> B["层次化节点—叶子构建<br/>最远点锚点划分 + 叶子尺寸约束"]
    B --> C["代表性叶子主效应估计与经验贝叶斯收缩<br/>每节点测 R 个代表 → 核插值 → EB 后验收缩"]
    C --> D["双互补领域包络与最佳前缀贪心选择<br/>HARP-C 保守覆盖 / HARP-E 扩展加性"]
    D --> E["最优前缀子集<br/>(动态早停 ≤ B，用于 3-epoch 最终微调)"]
```

### 关键设计

**1. 层次化节点—叶子构建：用几何局部单元替代单样本以压缩搜索空间**

直接在样本级评估微调效用不仅面临 $N$ 次查询的规模灾难，单条样本微调也会产生极高方差。HARP 先对所有训练样本提取归一化嵌入，利用覆盖导向的锚点划分（coverage-oriented anchor partitioning）自顶向下构建两级层次：先选最靠近质心的样本作为首个锚点，再按最远点规则依次选出后续锚点（最大化到已有锚点的最小余弦距离），并将每个样本分配给余弦相似度最近的锚点。该过程先将全量语料划为粗粒度的父节点（作为共享效用信息的局部区域），再在每个父节点内部划分叶子。

为了兼顾局部纯度与微调统计稳定性，HARP 对叶子施加尺寸约束：超过最大容量 $C_{\max}$ 的组继续递归切分，低于最小目标 $C_{\min}$ 的叶子则合并到质心最接近的有效兄弟叶子中。这样做有两个直接收益：一方面确保每个原子选择单元都包含足够样本以获得稳定的微调信号，另一方面将穷举查询次数从 $N$ 严格压到叶子总数 $G \le N / C_{\min}$，为后续局部插值奠定几何同质性基础。

**2. 代表性叶子主效应估计与经验贝叶斯收缩：仅测少量代表并稳健外推全局效用**

即便压缩到叶子级，对全部 $G$ 个叶子逐一微调评测仍较昂贵。HARP 定义叶子 $g$ 在验证领域 $d$ 上的中心化主效应为微调后领域效用减去基础模型基线效用，即 $\phi_g(d) = u_d(\mathcal{L}_g) - v_0(d)$。在每个非空父节点内，HARP 按尺寸分层结合最远点采样选出不超过 $R$ 个代表性叶子（默认 $R=3$），对每个代表叶子仅做 1-epoch LoRA 微调并在完整验证集上实测 $y_r(d)$，把训练—评测轮数进一步从 $G$ 降至 $Q = \sum_p |\mathcal{R}_p| \le PR$。

对于未实测叶子，HARP 先在同一父节点的实测代表之间做余弦核加权插值，得到局部估计 $\widetilde{y}_g(d) = \sum_{r \in \mathcal{R}_{p(g)}} \alpha_{g,r} y_r(d)$，其中权重 $\alpha_{g,r}$ 由归一化叶子均值嵌入的指数余弦核 $\exp(\nu(\bar{z}_g)^\top \nu(\bar{z}_r)/\lambda)$ 归一化得到。由于单个父节点内代表数较少，单纯局部插值在有效样本数 $n_{\mathrm{eff}}(g) = 1 / \sum_r \alpha_{g,r}^2$ 偏低时容易受噪声干扰，因此 HARP 进一步施加经验贝叶斯（Empirical-Bayes）收缩，将局部估计拉向全局实测均值 $\mu_0(d)$：

$$\widehat{\phi}_g(d) = \rho_g(d)\widetilde{y}_g(d) + (1 - \rho_g(d))\mu_0(d), \qquad \rho_g(d) = \frac{\tau^2(d)}{\tau^2(d) + \sigma_{p(g)}^2(d)/n_{\mathrm{eff}}(g)}$$

其中 $\tau^2(d)$ 和 $\sigma_{p(g)}^2(d)$ 分别为跨节点与节点内方差；实测叶子则直接保留观测值 $\widehat{\phi}_g(d) = y_g(d)$。理论上，在局部 Lipschitz 平滑假设下，核插值偏差与方差均受控，而正态—正态共轭收缩保证后验均值的积分均方误差不超过未收缩估计。得到主效应矩阵后，HARP 过滤出最大绝对效应超过阈值 $\epsilon_{\mathrm{dom}}$ 的活跃领域集合 $\mathcal{A}_{\mathrm{dom}}$（同时保留正向增益和负向伤害显著的领域，避免忽略负面影响），并归一化领域权重 $w_d$。

**3. 双互补领域包络与最佳前缀贪心选择：显式权衡冗余控制与互补叠加**

把单叶子主效应聚合成子集效用时，简单线性相加在同领域存在多个相似叶子时会高估收益，而完全只看单叶子又会埋没互补信息。为此，HARP 将估计主效应拆分为正部 $\widehat{\phi}_g^+(d)=\max(\widehat{\phi}_g(d),0)$ 与负部 $\widehat{\phi}_g^-(d)=\max(-\widehat{\phi}_g(d),0)$，设计了两种互补的领域级一阶包络（均截断到 $[0,1]$ 并按 $w_d$ 加权求和）：

$$\widehat{y}_d^{\mathrm{C}}(S) = \mathrm{clip}_{[0,1]}\!\left(b_d + \max_{g \in S}\widehat{\phi}_g^+(d) - \sum_{g \in S}\widehat{\phi}_g^-(d)\right), \qquad \widehat{y}_d^{\mathrm{E}}(S) = \mathrm{clip}_{[0,1]}\!\left(b_d + \sum_{g \in S}\widehat{\phi}_g(d)\right)$$

其中 $b_d = v_0(d)$。**HARP-C（保守覆盖包络）**在每个领域只给正效应最强的那一个叶子记功，却把所有选中叶子的负效应全额累加，天然抑制冗余并极力规避跨领域伤害；**HARP-E（扩展加性包络）**则对带符号主效应直接求和，允许同一领域内多个互补叶子共同贡献正向收益。两种变体采用相同的贪心构建规则：从空集出发，每步在满足预算上限 $B$ 的可行候选中选择使 $\widehat{U}_X(S_k \cup \{g\}) - \widehat{U}_X(S_k)$ 最大的叶子，形成前缀序列 $\{S_k\}$，最后并非用满预算 $B$，而是取估计效用最高的**最佳前缀** $\widehat{S}_X = S_{k^\star}$。这种动态早停机制使 HARP 在冗余或噪声较高的数据池中自动截断，避免被迫纳入有害叶子。作者还在定理 1 和定理 2 中证明了一阶稳定性：若任意可行集至多含 $K$ 个叶子且主效应估计误差受 $\eta$ 约束，则 HARP-C 与 HARP-E 的包络估计误差分别不超过 $(K+1)\eta$ 与 $K\eta$，从而将最终选集次优差距控制在 $2\epsilon_X + 2\delta_X + \epsilon_{\mathrm{opt}}$ 以内。

### 损失函数 / 训练策略
所有实验在 3 个基础模型（Llama-3.1-8B-Base、Qwen3-4B-Base、Qwen3-8B-Base）上统一采用 LoRA 微调（rank $r=16$，$\alpha=32$，dropout 0.05，作用于全部线性投影层），优化器为 AdamW，学习率 $2\times 10^{-4}$，有效 batch size 为 16。主效应估计阶段每个代表性叶子仅微调 **1 个 epoch**；最终选中子集后统一微调 **3 个 epoch**，并在 3 个随机种子 $\{42, 1, 2\}$ 上取平均。HARP 默认超参为最大叶子数上限 $C_{\max}=L=1024$、最小目标 $C_{\min}=\lfloor L/4 \rfloor=256$、每节点代表数上限 $R=3$、经验贝叶斯先验方差 $\tau^2(d)=0.01$、标准误下限 $10^{-3}$、预算上限 $B=10{,}000$。按训练池设置序列长度预过滤上限：Self-Instruct 512、WizardLM 1,024、Tulu-3 2,048。评测时 MMLU 与 ARC-Challenge 按选项首 token 对数概率计分，GSM8K 与 MATH-500 使用 vLLM 贪心解码（temperature 0，最大生成 512 tokens）做答案字符串匹配。

## 实验关键数据

### 主实验
实验覆盖 3 个基础模型 × 3 个微调语料（含噪的 Self-Instruct ~82k、干净的 WizardLM-70k、多领域混合的 Tulu-3 100k 子集）× 4 个推理基准（MMLU、ARC-Challenge、GSM8K、MATH-500），共 36 组设置。所有预算基线均用满 10,000 条样本，HARP 则将 10,000 作为上限并由最佳前缀规则动态决定样本数。

| 方法 | 36 组平均准确率 (%) | 排名方法最优格数 (/36) | 选中样本数（中位数 / 均值） | 相对 Full FT 样本压缩 |
|------|--------------------:|----------------------:|---------------------------:|---------------------:|
| Base（未微调） | 50.0 | — | 0 | — |
| Random | 56.7 | — | 10,000 | 8.2× |
| Full FT（全量微调） | 54.7 | — | 81,674（均值） | 1.0× |
| DQ | 45.7 | 0 | 10,000 | 8.2× |
| LESS | 51.6 | 0 | 10,000 | 8.2× |
| SHED-O | 52.5 | 2 | 10,000 | 8.2× |
| DSIR | 56.0 | 1 | 10,000 | 8.2× |
| SHED | 56.4 | 0 | 10,000 | 8.2× |
| NICE（最强基线） | 59.3 | 10 | 10,000 | 8.2× |
| **HARP-E（本文）** | 63.5 | 11 | 2,752.5 / 4,106 | 19.9× |
| **HARP-C（本文）** | **64.2** | **13** | **735.5 / 1,087** | **75.1×** |

注：在排除了 Base、Random 与 Full FT 的数据选择器排名中，HARP-C（13 格）与 HARP-E（11 格，含 Llama-8B/SI/MMLU 一格并列第一）合计在 **23/36（64%）** 个设置中夺得最佳。按训练语料拆分时，在含噪的 Self-Instruct 上 HARP-C 均分达 **59.7%**（HARP-E 为 56.4%），例如 Qwen3-8B/SI/GSM8K 上 HARP-C 达 **76.2%**，而 NICE 仅 16.8%、Full FT 跌至 8.8%（Base 为 75.2%）；在干净的 WizardLM 上两者均达 **67.1%**（高于 NICE 的 66.4%）；在多领域混合的 Tulu-3 上 HARP-E 达 **67.1%**（超过 HARP-C 的 65.7%，接近 NICE 的 67.3%）。

### 消融实验
作者在 Qwen3-4B-Base + WizardLM 上对每节点代表数 $R$、叶子尺寸上限 $L$ 及几何层次划分进行了 3 种子消融（表内汇总论文明确报告的关键量化结果）：

| 消融维度 | 对比配置 | 关键指标变化（Qwen3-4B + WizardLM） | 说明 |
|---------|----------|------------------------------------|------|
| 层次划分方式 | 几何分组 vs 随机划分 | MATH: HARP-C **49.1 vs 44.9** (+4.2)；HARP-E **47.4 vs 42.9** (+4.5) | 跨 4 基准与两变体平均提升 **+1.3** 个点；几何分组保持局部同质性，显著改善插值与排序 |
| 叶子尺寸 $L$ | $L=256 \to 1024$（范围 256–4096） | HARP-C: GSM8K **83.0 → 88.3** (+5.3)，MATH **45.9 → 49.1** (+3.2) | MMLU/ARC 全程波动在 0.9 点内；$L=1024$ 在数学任务最优，过小方差大、过大粒度粗 |
| 代表叶子数 $R$ | $R \in \{1, 3, 5, 8, 10\}$ | MMLU/ARC 全程相对 $R=3$ 波动 **≤ 0.5** 点 | 增大 $R$ 对 GSM8K/MATH 无一致增益，验证核插值与 EB 收缩在小 $R$ 下的有效性，默认取 $R=3$ |

### 关键发现
- **动态最佳前缀是高数据效率与防退化的关键**：HARP-C 在 36 组实验中从未触及 10,000 条预算上限（平均仅选 1,087 条，范围 125–5,467），HARP-E 也仅在 6/36 组触及上限（平均 4,106 条）。在含噪语料 Self-Instruct 上，固定选 10k 条或全量微调会导致 Qwen3 的 GSM8K/MATH 出现灾难性退化（如 Qwen3-4B/SI/GSM8K 上 Full FT 从 70.8% 暴跌至 6.8%，NICE 也跌至 14.7%），而 HARP-C 凭借负效应累加与早停保住并提升至 75.1%。
- **两种包络呈现出清晰的场景分工**：数据噪声大、冗余重时（Self-Instruct），HARP-C 的保守覆盖包络优势巨大（59.7% vs 56.4%）；当语料本身高质量且涵盖多样互补子技能时（Tulu-3），HARP-E 的加性包络能保留更多互补叶子，反超 HARP-C（67.1% vs 65.7%）。
- **几何局部性与适中叶子粒度决定外推质量**：随机划分会混入异质样本，使同一父节点内不再满足局部平滑假设，直接削弱代表叶子的插值准确度；叶子尺寸从 256 增至 1,024 能大幅稳定数学推理上的主效应估计，但继续放大至 2,048/4,096 反而失去细粒度筛选优势。

## 亮点与洞察
- **用「两级层次 + 经验贝叶斯收缩」打通训练驱动选择的可扩展性瓶颈**：将代表性叶子的实测信号通过余弦核插值与正态—正态收缩外推至未测叶子，既保留了真实 LoRA 微调与非可微下游指标（如 GSM8K/MATH 精确匹配）的直接对齐，又把查询复杂度从 $O(N)$ 压到仅与节点数和代表数成正比的 $Q \le PR$。
- **把「冗余收益」和「伤害累加」非对称建模为保守/扩展双包络**：HARP-C 对正效应取 $\max$、对负效应取 $\sum$ 的设计非常契合微调实际——重复学同一种简单指令很快饱和，但掺入错误格式或错位数据却会持续破坏模型原有能力；配合最佳前缀早停，自然实现了「宁缺毋滥」的自适应样本量选择。
- **可迁移的设计思路**：这套「语义层次化分桶 → 少量代表实测 → 经验贝叶斯外推 → 非对称收益/伤害包络早停」的框架不仅适用于 SFT，也可直接迁移到强化学习/DPO 偏好数据筛选、多领域预训练数据配比优化，以及 RAG 语料库裁剪等存在昂贵黑盒评测的场景。

## 局限与展望
- **依赖带领域划分的验证集**：HARP 需要在选择阶段对每个实测代表叶子在完整验证集 $\mathcal{E}$ 上跑一遍评测（共 $Q+1$ 次），且方法假定验证集能按领域合理划分；若目标任务缺乏代表性验证集或领域边界模糊，主效应矩阵的信噪比与包络效果可能受限。
- **一阶近似忽略叶子间高阶交互**：无论 HARP-C 还是 HARP-E 都建立在单叶子主效应之上，无法直接刻画「两个单测无效、合在一起才有效」的高阶协同效应，且未在论文中汇报端到端实际挂钟耗时（wall-clock time）与 LESS/NICE 的实测对比。
- **对多任务通用微调与更大规模模型的验证有限**：当前实验均为面向单一目标基准的针对性选择（单次针对 MMLU/ARC/GSM8K/MATH 之一），且模型最大为 8B；未来可探索将固定 1-epoch 评估进一步与代理小模型/早停验证结合以降低 $T_{\mathrm{eval}}(|\mathcal{E}|)$，并扩展到多任务联合选择与 70B 级模型。

## 相关工作与启发
- **vs LESS (Xia et al., 2024)**：LESS 通过为全量训练样本构建低秩梯度存储库并计算与目标验证集的梯度相似度来选数据，需要 $O(N \cdot T_\nabla)$ 的逐样本反向传播开销，且依赖可微损失代理；HARP 直接面向真实非可微下游指标（如生成匹配准确率）做叶子级微调实测，在 36 组平均分上领先 LESS 超过 12 个百分点（64.2% vs 51.6%）。
- **vs NICE (Wang et al., 2025)**：NICE 利用策略梯度式影响函数将训练驱动选择推广到非可微指标，是本文最强的基线（59.3%），但仍需随全量样本数 $N$ 线性扩展的昂贵逐样本估计且固定选满 10k 预算；HARP 通过层次化代表评测解耦了对 $N$ 的逐样本依赖，且依靠动态前缀在噪声语料上避免灾难性遗忘，平均再高出 4.9 个百分点同时样本少用约 9 倍。
- **vs SHED (He et al., 2024)**：SHED 同样先聚类再做基于 Shapley 值的簇级微调评估，但需要覆盖全部 $K_c$ 个簇的多轮评估；HARP 进一步引入两级层次与经验贝叶斯外推，只测少量代表叶子即可覆盖整个语料池，并通过保守/扩展包络替代固定预算截断，平均准确率领先 SHED 7.8 个百分点（64.2% vs 56.4%）。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将层次化代表抽样、经验贝叶斯收缩与非对称正/负效应包络有机结合，思路清晰且有完整的理论稳定性刻画。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 3 模型 × 3 语料 × 4 推理基准共 36 组 3 种子实验与核心超参消融，但缺少端到端实际运行时间对比及多任务联合选择验证。
- 写作质量: ⭐⭐⭐⭐☆ 动机、符号体系、理论证明与实验分析结构严谨、逻辑连贯，附带详尽的通用符号表和超参配置。
- 价值: ⭐⭐⭐⭐⭐ 在大幅压缩微调样本量（约 9×–75×）的同时显著提升下游推理准确率并防止噪声退化，对实际 LLM 后训练数据管线极具实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Neuron-Aware Data Selection in Instruction Tuning for Large Language Models](../../ICLR2026/llm_efficiency/neuron-aware_data_selection_in_instruction_tuning_for_large_language_models.md)
- [\[ICLR 2026\] PLoP: Precise LoRA Placement for Efficient Finetuning of Large Models](../../ICLR2026/llm_efficiency/plop_precise_lora_placement_for_efficient_finetuning_of_large_models.md)
- [\[ICLR 2027\] On the SPOT: Enhancing Speculative Decoding for Diffusion Language Models via Commit-Order Prediction](on_the_spot_enhancing_speculative_decoding_for_diffusion_language_models_via_com.md)
- [\[ICLR 2027\] MELINOE: Fine-Tuning Enables Memory-Efficient Inference for Mixture-of-Experts Models](melinoe_fine-tuning_enables_memory-efficient_inference_for_mixture-of-experts_mo.md)
- [\[AAAI 2027\] TAIL: Efficient Task-Specific Fine-Tuning Data Selection via Token-Level Attention-Guided In-Context Learning](../../AAAI2027/llm_efficiency/tail_efficient_task-specific_fine-tuning_data_selection_via_token-level_attentio.md)

</div>

<!-- RELATED:END -->
