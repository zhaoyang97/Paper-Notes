---
title: >-
  [论文解读] Bilinear autoencoders find interpretable manifolds
description: >-
  [ICLR 2027][可解释性][双线性自编码器] 本文提出双线性自编码器（Bilinear Autoencoder），在提升后的二阶乘积空间中学习低秩二次潜变量，使模型无需事后聚类即可直接从权重谱分解中发现大语言模型激活中的多维可解释概念流形，并系统性降低重构误差。 稀疏自编码器（SAE）已成为机制可解释性中提取神经元激…
tags:
  - "ICLR 2027"
  - "可解释性"
  - "双线性自编码器"
  - "机制可解释性"
  - "概念流形"
  - "二次表示假设"
  - "字典学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/interpretability/bilinear_autoencoders_find_interpretable_manifolds/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/interpretability/bilinear_autoencoders_find_interpretable_manifolds/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Bilinear autoencoders find interpretable manifolds

**会议**: ICLR 2027  
**arXiv**: [2605.08891](https://arxiv.org/abs/2605.08891)  
**OpenReview**: [https://openreview.net/forum?id=8DjmmLUDAy](https://openreview.net/forum?id=8DjmmLUDAy)  
**代码**: [https://github.com/tdooms/bae](https://github.com/tdooms/bae)  
**领域**: 可解释性  
**关键词**: 双线性自编码器, 机制可解释性, 概念流形, 二次表示假设, 字典学习  
**网页版**: [https://papernotes.org/ICLR2027/interpretability/bilinear_autoencoders_find_interpretable_manifolds/](https://papernotes.org/ICLR2027/interpretability/bilinear_autoencoders_find_interpretable_manifolds/)  

## 一句话总结
本文提出双线性自编码器（Bilinear Autoencoder），在提升后的二阶乘积空间中学习低秩二次潜变量，使模型无需事后聚类即可直接从权重谱分解中发现大语言模型激活中的多维可解释概念流形，并系统性降低重构误差。

## 研究背景与动机
稀疏自编码器（SAE）已成为机制可解释性中提取神经元激活基的标准工具，它建立在「线性表示假设」之上，认为神经网络将概念编码为单一线性方向，对应的感受野只是带符号的半空间。然而，近期越来越多研究表明，大语言模型中许多显著概念（如年份序列、语义簇、连续插值关系）并非一维直线，而是占据多维几何流形。由于两个线性原子的加和仍然只是一个重新定向的半空间，SAE 无法紧凑表达多维流形，只能将其切碎为大量零散的特征（引发特征分裂与吸收），进而导致单个潜变量的含义高度依赖上下文，必须借助输入相关的事后共激活分析才能拼凑出真实几何结构。

直接引入强非线性编码器虽然能提升表达能力，却会带来另一个根本矛盾：无约束的非线性映射极易坍缩到平凡解，且会彻底切断学到的几何结构与模型权重参数之间的解析联系，使我们无法在脱离前向传播和数据采样的情况下量化特征复杂度或分析特征组合。换言之，可解释性需要一类既能表达非线性几何、又在代数上封闭且可按权重解析的原语，使特征的最小描述长度（MDL）和组合规则在架构层面就有明确定义。

本文从多项式特征切入：二次型在输入空间是非线性的，但在参数空间和提升后的外积空间 $X = \mathbf{x}\mathbf{x}^\top$ 中却是严格线性的。**核心 idea：将稀疏自编码器推广为基于无门控激活 GLU 的双线性自编码器，通过控制混合矩阵的稀疏结构先验，在权重空间直接学习低秩二次潜变量，从而以可解析的谱几何形式自动捕获语言模型中的多维概念流形。**

## 方法详解

### 整体框架
双线性自编码器接收神经网络某层的激活向量 $\mathbf{x} \in \mathbb{R}^d$，将其隐式提升至 $d \times d$ 维对称乘积空间（Veronese 簇）$X = \mathbf{x}\mathbf{x}^\top$，并通过权重绑定的对称瓶颈 $\hat{X} = \mathcal{W}^\top \mathcal{W} X$ 在该乘积空间中完成线性重构。编码器由去掉门控激活函数 $\sigma$ 的双线性门控单元构成，将输入映射为 $k$ 个二次潜变量激活 $z_i = \mathbf{x}^\top W_i \mathbf{x}$；通过对混合矩阵 $C$ 施加不同强度的结构约束，模型在「原子—复合—完全二次」三层假设之间平滑过渡，同时借助核技巧规避 $O(d^2)$ 张量的显式物化，并配合尺度与平移不变的 Hoyer 稀疏正则保证每个潜变量选择性激活。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入激活向量 x ∈ R^d"] --> B["双线性提升与权重空间组合<br/>L, R 投影后逐元素相乘并经 C 混合"]
    B --> C["混合矩阵 C 的三层嵌套结构先验<br/>Atomic (C=I) / Composite (Top-K) / Quadratic"]
    C --> D["二次潜变量 z_i = x^T W_i x"]
    D -->|重构分支| E["基于核技巧的乘积空间高效训练<br/>Gram 矩阵 K 隐式计算 NMSE"]
    D -->|稀疏分支| F["尺度与平移不变的 Hoyer 激活稀疏正则<br/>沿批样本维约束相对稀疏度"]
    E --> G["总损失优化与权重谱分解<br/>W_i = U_i Λ_i U_i^T 解析流形几何"]
    F --> G
```

### 关键设计

**1. 双线性提升与权重空间组合：让非线性流形在权重空间保持线性可解析**

标准线性 SAE 的编码器计算 $\mathrm{ReLU}(\mathbf{w}_i^\top \mathbf{x})$，多个特征相加只产生新的方向向量，无法生成高阶几何。本文将门控线性单元 $\mathrm{GLU}(\mathbf{x}) = C(\sigma(L\mathbf{x}) \odot R\mathbf{x})$ 中的门控非线性 $\sigma$ 移除（已有研究表明这对精度影响极小），得到纯双线性编码器，其中 $L, R \in \mathbb{R}^{h \times d}$，$C \in \mathbb{R}^{k \times h}$。第 $i$ 个潜变量的激活自然写为输入与对称矩阵 $W_i$ 的二次型，等价于在提升后的乘积空间 $X = \mathbf{x}\mathbf{x}^\top$ 中做线性内积：

$$z_i = \mathbf{x}^\top L^\top \operatorname{diag}(\mathbf{c}_i) R \mathbf{x} = \langle W_i, X \rangle_F, \qquad W_i = \sum_{j \in \operatorname{supp}(\mathbf{c}_i)} C_{ij} \mathbf{l}_j \mathbf{r}_j^\top$$

由于对任意矩阵仅有对称部分对二次型有贡献，每个字典原子 $W_i$ 可无损视为对称矩阵，并直接做特征分解 $W_i = U_i \Lambda_i U_i^\top$，在不跑任何前向传播的情况下读出概念的主轴方向与谱能量。重构 $X = \mathbf{x}\mathbf{x}^\top$ 还带来两个结构特性：一是「二阶充分性」，迫使字典同时解释维度能量 $x_i^2$ 与两两共激活 $x_i x_j$，避免了无稀疏惩罚时退化为恒等映射的问题；二是「对跖对称性」，由于 $(-\mathbf{x})(-\mathbf{x})^\top = \mathbf{x}\mathbf{x}^\top$，模型天然忽略全局符号相位，能用一个原子而非两个方向来编码对跖叠加（$\pm \mathbf{w}$）中的同一概念。

**2. 混合矩阵 $C$ 的三层嵌套结构先验：从对称平板到椭球与双曲面的几何谱系**

论文指出，线性 SAE 之所以被迫用大量碎片原子拼凑流形，根源在于编码器感受野被锁死为半空间。为了系统探索表达能力与可解释性的权衡，作者通过对混合矩阵 $C$ 施加三层递增放宽的约束，形式化了三个嵌套表示假设：

- **原子假设（Atomic，$C = I$）**：每个字典原子是秩 1 矩阵 $W_i = \mathbf{w}_i \mathbf{w}_i^\top$，激活为平方投影 $z_i^{\mathrm{atom}} = (\mathbf{w}_i^\top \mathbf{x})^2$，感受野是关于原点对称的平行超平面平板（能量可分性）。论文在定理 1 中证明，高维球面上二次原子的感受野体积相对线性半空间呈指数级收缩：

$$\frac{\mathbb{P}\bigl((\mathbf{w}^\top \mathbf{x})^2 > \tau\bigr)}{\mathbb{P}\bigl(\mathbf{w}^\top \mathbf{x} > \tau\bigr)} = \Theta\!\left(e^{-d\tau(1-\tau)/2}\right)$$

当 $\tau = 1/2, d = 1024$ 时该比值约为 $10^{-56}$，赋予二次原子极强的内在激活稀疏性。

- **复合假设（Composite，$C$ 上施加全局 Top-$K$，保留 $0.1\%$ 非零项）**：每个潜变量由共享基字典中的稀疏个秩 1 原子线性混合而成。若混合后的 $W_i$ 为半正定矩阵，其感受野为椭球（捕获 $\mathbf{w}_1$ 与 $\mathbf{w}_2$ 的合取关系）；若为不定矩阵，则形成双曲面（捕获 $\mathbf{w}_1$ 且非 $\mathbf{w}_2$ 的对比关系）。全局 Top-$K$ 允许优化器在不同概念间不均匀分配秩容量，在训练期就把圆（秩 2）、球（秩 3）等低维流形直接烘焙进字典原子，无需事后聚类。

- **完全二次假设（Quadratic，$C$ 无稀疏约束）**：允许潜变量达到任意秩（大规模下通过秩 $h$ 多元分解近似），表达力最强但往往坍缩为高秩稠密特征，用于界定重构误差下界。

**3. 基于核技巧的乘积空间高效训练：规避 $O(d^2)$ 显存爆炸**

虽然输入外积 $X = \mathbf{x}\mathbf{x}^\top$ 天然低秩，但重构结果 $\hat{X} = \mathcal{W}^\top \mathcal{W} X$ 一般无法写成单个向量的外积，若直接显式构造 $d \times d$ 矩阵计算重构损失，在现代语言模型维度下显存与算力均不可承受。作者将归一化均方误差（NMSE）展开，利用 $\mathbf{z} = \mathcal{W} X$ 将 $\hat{X}$ 完全消去：

$$\mathrm{NMSE}(\hat{X}, X) = \frac{\|\hat{X} - X\|_F^2}{\|X\|_F^2} = \frac{\mathbf{z}^\top K \mathbf{z} - 2\|\mathbf{z}\|^2 + \|X\|_F^2}{\|X\|_F^2}, \qquad K = \mathcal{W}\mathcal{W}^\top = C^\top (L L^\top \odot R R^\top) C$$

所有项都化为向量与核矩阵 $K \in \mathbb{R}^{k \times k}$ 的内积，整个训练过程无需物化任何 $d \times d$ 或三阶张量。针对 $K$ 本身可能成为显存瓶颈的问题，进一步采用分块收缩 $\mathbf{z}^\top K \mathbf{z} = \sum_{s_a, s_b} \mathbf{z}_{s_a} K_{s_a s_b} \mathbf{z}_{s_b}$ 并利用 $K$ 的对称性只计算上/下三角（加速 $2\times$），使显存开销与普通 SAE 持平，仅在计算量上随潜变量数 $k$ 呈二次增长。

**4. 尺度与平移不变的 Hoyer 激活稀疏正则：防止幅值收缩与死神经元**

传统 SAE 常用的 $L_p$（$0 < p \le 1$）稀疏惩罚会直接压低所有激活值，引发幅值收缩并产生大量死潜变量。双线性自编码器追求的是潜变量在样本维度上的相对突出性而非绝对数值偏小，因此改为沿有效批次维度 $n = \text{batch} \times \text{seq\_len}$ 对每个潜变量施加带可学习偏置 $b_i$ 的 Hoyer 密度惩罚：

$$\mathrm{Hoyer}_{\text{density}}(\mathbf{z}_i - b_i) = \frac{\|\mathbf{z}_i - b_i\|_1 / \|\mathbf{z}_i - b_i\|_2 - 1}{\sqrt{n} - 1}$$

该指标取值在 $[0, 1]$ 之间（one-hot 为 0，完全均匀为 1），天然具备尺度不变性；可学习偏置 $b_i$ 则引入平移不变性，使潜变量能够围绕任意水平集 $z_i = b_i$ 集中激活，在不把激活推向零的前提下迫使其对齐数据中的流形边界。

### 损失函数 / 训练策略
总训练目标为重构误差与平均 Hoyer 密度的加权和：$\mathcal{L} = \mathrm{NMSE}(\hat{X}, X) + \alpha \cdot \frac{1}{k}\sum_{i=1}^k \mathrm{Hoyer}_{\text{density}}(\mathbf{z}_i - b_i)$，默认稀疏权重 $\alpha = 0.3$ 并在前 256 步线性预热以先建立重构能力。优化器采用 Muon（动量 0.95，恒定学习率 0.03），作者发现其收敛速度显著优于 Adam，最高可达 $5\times$ 加速；编码器因子矩阵 $L, R$ 采用正交初始化（比 Xavier 更利于稀疏解）并与解码器权重绑定。对于复合先验，混合矩阵 $C$ 采用 Top-$K$ 退火策略：在训练前半程逐步衰减至目标稀疏度 $0.1\%$，并在最后 $20\%$ 步数冻结稀疏掩码以稳定收敛。默认实验在 Qwen3.5-0.8B-Base（$d=1024$）与 FineWeb 数据上运行，设置 $k=8{,}192$、$h=16{,}384$、批大小 32、序列长度 256，共训练 $2^{11}$ 步（约 $8\mathrm{M}$ tokens，单张 RTX 4080 约 15 分钟）；交互式可视化器所用第 18 层复合模型则延长 $8\times$ 训练至约 $64\mathrm{M}$ tokens。

## 实验关键数据

### 主实验
论文在 Qwen3.5-0.8B 的所有偶数层上系统对比了线性 TopK SAE（$K=32$，经附录 F 精确乘积空间误差校正 $S \approx 2s$ 后同尺度比较）与三种双线性先验的重构表现及谱特性（原论文以折线图与直方图呈现，下表汇总各范式的核心对照结论与论文报告的量化特征）：

| 方法 / 结构先验 | 混合矩阵 $C$ 约束 | 感受野几何 | 乘积空间重构误差排序 | 谱秩与流形捕获特征 |
|---|---|---|---|---|
| TopK SAE ($K=32$) | 线性基（非双线性） | 有向半空间 | 多数层劣于双线性变体 | 仅捕获 1D 方向，需碎片原子拼凑流形 |
| Atomic BAE | $C = I$（秩 1 原子） | 对称平板 | 最差（高于复合与二次） | 严格 1D 能量投影，难以表达高维流形 |
| Composite BAE（默认） | 全局 Top-$K$（$0.1\%$ 非零） | 椭球 / 双曲面 | 显著优于 Atomic 与 TopK SAE | 大多数潜变量由前 5 维主轴充分捕获，同时保留高维长尾 |
| Quadratic BAE | 无约束（秩 $h$ 分解） | 任意二次曲面 | 最低（重构下界） | 绝大多数潜变量坍缩为满秩，缺乏可解释低维结构 |

### 消融实验
论文围绕权重空间稳定性（跨稀疏惩罚 $\alpha \in [0, 1]$ 与跨架构对比）以及模型规模扩展（Gemma-3-1B、Llama-3.2-1B）进行了定量分析，借助核矩阵 $K = \mathcal{W}\mathcal{W}^\top$ 直接从权重计算全局 Frobenius 相似度 $\mathrm{Sim}_F$ 与经匈牙利匹配的逐潜变量相似度 $\mathrm{Sim}_H$：

| 分析维度 / 实验配置 | 关键观测指标 | 说明与量化结论 |
|---|---|---|
| 跨稀疏权重 $\alpha \in [0, 1]$（同架构） | 全局 $\mathrm{Sim}_F$ vs 逐潜变量 $\mathrm{Sim}_H$ | 相近 $\alpha$ 下全局子空间相似度 $>90\%$，但单个潜变量匹配度仅 $15\text{--}50\%$ |
| 跨先验架构对比（$\alpha = 0.3$） | 全局 $\mathrm{Sim}_F$ vs 逐潜变量 $\mathrm{Sim}_H$ | 不同架构的逐潜变量一致性进一步下降，但全局重构子空间仍保持高相似 |
| Gemma-3-1B（$d=1152, k=16\mathrm{k}$） | 跨层重构误差排序 | 与 Qwen3.5-0.8B 趋势一致，验证 `quadratic < composite < atomic` 规律可迁移 |
| Llama-3.2-1B（$d=2048$，固定 $k, h$） | 跨层重构误差 | 基线与 BAE 重构均明显变差，因 $d$ 翻倍导致二阶乘积空间扩大 $4\times$ 而字典容量未同步缩放 |
| 复合模型交互式可视化（层 18，$64\mathrm{M}$ tokens） | 随机样本稠密率与几何类型 | 约 $10\%$ 潜变量为稠密无趣特征；其余呈现圆锥、离散簇、连续插值、正负子集四类清晰几何 |

### 关键发现
- **多维概念几何在语言模型中普遍存在且需显式稀疏先验诱导**：在 Qwen3.5 第 18 层上，复合先验的潜变量谱分布显示大量结构可被前 1–5 维捕获，但存在明显的高维长尾；若取消 $C$ 的稀疏约束（完全二次），潜变量会直接变为满秩，说明低维可解释流形不会自发涌现，必须由结构先验引导。
- **四类典型非线性的定性几何模式**：通过开源交互式浏览器（`https://bae-9xf.pages.dev/`）将激活投影到 $W_i$ 的前 3 个特征向量上，作者识别出四类常见几何：圆锥/直线（如潜变量 6885 在年份上呈非正交叠加）、离散聚类（如 1972 将美国相关 token 按子语义聚簇）、平滑插值（如 2753 将 `drug` 置于咖啡/吸烟/酒精等成瘾概念之间；384 将人名中的 `de` 置于 `of` 与其他 `de` 之间）以及正负符号子集区分（如 190 区分 `for instance/example` 与其他 `for`；3021 区分后接时间还是地点的 `in`）。
- **子空间稳定而原子不唯一挑战「真实潜变量」执念**：即使不同超参或不同先验学到的单个字典原子重合度很低（15–50%），它们张成的全局输入子空间却高度一致（$>90\%$）。这意味着寻找唯一「规范基」或许不如寻找在同等重构质量下最具可解释性的分解方式。

## 亮点与洞察
- **从权重直接读出流形几何（无数据依赖）**：传统流形发现依赖对激活做 UMAP/PCA 或事后共激活聚类，而双线性自编码器将流形直接编码在对称矩阵 $W_i$ 中，仅做特征分解就能得到主轴、有效秩与谱能量。这让流形分析从经验可视化升级为严格的线性代数操作。
- **乘积空间核技巧使二阶字典学习可落地**：通过展开 NMSE 并构造 Gram 矩阵 $K = C^\top (LL^\top \odot RR^\top) C$，作者绕开了 $O(d^2)$ 重构矩阵的显式构造，配合分块对称计算把显存压回普通 SAE 级别，让单卡 15 分钟训练成为可能。
- **对跖对称性与指数级感受野收缩的理论洞察**：定理 1 指出二次平板在高维球面上的激活概率比线性半空间小 $\Theta(e^{-d\tau(1-\tau)/2})$，解释了为何二阶特征天然具备高选择性，且无需像线性 SAE 那样为正负对跖概念分配两个独立特征。
- **跨任务迁移思路**：这种「通过低秩多项式提升 + 核技巧重构 + 全局 Top-$K$ 混合」的范式可直接迁移至视觉骨干（如 ViT/DINO）的非线性概念发现，以及基于权重谱子空间的流形约束激活干预（manifold-constrained steering）。

## 局限与展望
- **尚未验证因果干预与下游探测能力**：作者明确指出本文聚焦于几何结构的无监督提取，尚未开展因果消融（causal ablation）、流形引导（steering）或基于二次潜变量的线性/二次探针评测；虽然理论上可沿特征子空间避免偏离流形，但实际可控性有待验证。
- **计算量随潜变量数 $k$ 二次增长且对隐维 $d$ 敏感**：虽然核技巧解决了 $O(d^2)$ 显存问题，但计算 $\mathbf{z}^\top K \mathbf{z}$ 仍需 $O(k^2)$ 算力；且在 Llama-3.2-1B（$d=2048$）上，乘积空间扩大 $4\times$ 后固定 $k, h$ 导致重构明显退化，如何高效扩展到更大模型与百万级字典仍是挑战。
- **结构先验超参未系统扫描且缺少量化下游基准**：复合先验的 $K=0.1\%$ 与 $\alpha=0.3$ 仅作为概念验证，缺少对不同稀疏度、多阶多项式以及自动化可解释性打分（如 LLM-as-a-judge 对比 TopK/JumpReLU SAE）的系统评测；此外，论文主结果仅以图表展示，未给出各层精确数值表。
- **具体改进思路**：结合特征子空间投影实现保流形因果干预（off-manifold penalty），探索稀疏/低秩近似的核矩阵以突破 $O(k^2)$ 瓶颈，并针对二阶乘积空间设计自适应字典容量缩放律。

## 相关工作与启发
- **vs TopK / JumpReLU SAE（Gao et al., 2024; Rajamanoharan et al., 2024）**：标准 SAE 假设线性表示与半空间感受野，在表达多维流形时容易发生特征分裂与吸收；本文通过二次潜变量与复合先验直接捕获椭球/双曲面等低秩流形，重构更优且支持权重空间线性组合，但代价是失去对全局符号（一阶均值/方向符号）的敏感度且计算量随 $k$ 二次增长。
- **vs 事后流形与层级字典方法（Engels et al., 2025; Bhalla et al., 2026; Luo et al., 2026）**：前两类工作通过事后共激活统计或非线性投影从已训练 SAE 中拼凑概念流形，割裂了几何与参数的关系；层级 SAE 则通常依赖额外层次损失项。本文仅用混合矩阵 $C$ 上的单一全局 Top-$K$ 约束就在训练期端到端发现可变秩流形，同时保留闭式权重谱分析能力。
- **vs 双线性 MLP 权重可解释性（Pearce et al., 2025）**：Pearce 等人将无激活 GLU 引入语言模型 MLP 本身以实现权重级电路分析，本文则将同一双线性代数结构迁移为字典学习自编码器，用来剖析任意预训练标准 Transformer 的内部激活流形。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将无激活 GLU、Veronese 乘积空间提升与核技巧优雅结合，提出形式化的三层二次表示假设，直击线性表示假设的核心局限。
- 实验充分度: ⭐⭐⭐⭐☆ 在三款开源语言模型上验证了重构排序、谱秩分布、权重空间稳定性并提供了完整的 8,192 潜变量交互式浏览器，但缺少因果干预与自动化可解释性定量评测。
- 写作质量: ⭐⭐⭐⭐⭐ 数学框架清晰、符号与直觉对应紧密，三层嵌套假设与几何直觉（平板/椭球/双曲面）阐释极具启发力。
- 价值: ⭐⭐⭐⭐⭐ 为机制可解释性开辟了「非线性但代数可解析」的新范式，开源代码与交互式流形浏览器对社区具有直接研究价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] On The Geometry and Topology of Representations: the Manifolds of Modular Addition](../../ICLR2026/interpretability/on_the_geometry_and_topology_of_representations_the_manifolds_of_modular_additio.md)
- [\[ICLR 2027\] Causal and Interpretable Structures in LLM Compositional Tasks](causal_and_interpretable_structures_in_llm_compositional_tasks.md)
- [\[ACL 2026\] AdaptiveK: Complexity-Driven Sparse Autoencoders for Interpretable Language Model Representations](../../ACL2026/interpretability/adaptivek_complexity-driven_sparse_autoencoders_for_interpretable_language_model.md)
- [\[ICLR 2027\] D-Scope: Decomposing and Steering Diffusion Transformers with Sparse Autoencoders](d-scope_decomposing_and_steering_diffusion_transformers_with_sparse_autoencoders.md)
- [\[NeurIPS 2025\] Transformer Key-Value Memories Are Nearly as Interpretable as Sparse Autoencoders](../../NeurIPS2025/interpretability/transformer_key-value_memories_are_nearly_as_interpretable_as_sparse_autoencoder.md)

</div>

<!-- RELATED:END -->
