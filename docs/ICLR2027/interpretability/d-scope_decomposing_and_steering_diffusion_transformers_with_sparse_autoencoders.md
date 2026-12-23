---
title: >-
  [论文解读] D-Scope: Decomposing and Steering Diffusion Transformers with Sparse Autoencoders
description: >-
  [ICLR 2027][可解释性][稀疏自编码器] D-Scope 将扩散 Transformer（DiT）稀疏自编码器（SAE）特征的高激活图像块聚合为 SigLIP 2 视觉质心，使任意文本查询无需逐特征文本标注或目标图激活即可检索单个解码器方向并执行空间掩码引导，在 1,000 组细粒度编辑基准上仅凭单个特征即可恢复最高 86% 的 Oracle Dense 区域目标对齐增益。
tags:
  - "ICLR 2027"
  - "可解释性"
  - "稀疏自编码器"
  - "Transformer"
  - "视觉证据索引"
  - "对比检索"
  - "单特征激活引导"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/interpretability/d-scope_decomposing_and_steering_diffusion_transformers_with_sparse_autoencoders/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/interpretability/d-scope_decomposing_and_steering_diffusion_transformers_with_sparse_autoencoders/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# D-Scope: Decomposing and Steering Diffusion Transformers with Sparse Autoencoders

**会议**: ICLR 2027  
**arXiv**: [2609.39625](https://arxiv.org/abs/2609.39625)  
**OpenReview**: [https://openreview.net/forum?id=GXJlfZBXPl](https://openreview.net/forum?id=GXJlfZBXPl)  
**领域**: 可解释性  
**关键词**: 稀疏自编码器, 扩散 Transformer, 视觉证据索引, 对比检索, 单特征激活引导  
**网页版**: [https://papernotes.org/ICLR2027/interpretability/d-scope_decomposing_and_steering_diffusion_transformers_with_sparse_autoencoders/](https://papernotes.org/ICLR2027/interpretability/d-scope_decomposing_and_steering_diffusion_transformers_with_sparse_autoencoders/)  

## 一句话总结
D-Scope 将扩散 Transformer（DiT）稀疏自编码器（SAE）特征的高激活图像块聚合为 SigLIP 2 视觉质心，使任意文本查询无需逐特征文本标注或目标图激活即可检索单个解码器方向并执行空间掩码引导，在 1,000 组细粒度编辑基准上仅凭单个特征即可恢复最高 86% 的 Oracle Dense 区域目标对齐增益。

## 研究背景与动机
稀疏自编码器（SAE）能够将扩散 Transformer（DiT）的稠密残差流激活分解为稀疏、语义可解释的特征字典：每个特征一方面可通过其高激活图像块被人类检视，另一方面对应一个可用于干预生成过程的解码器方向。然而，在面对「把裙子改成红色」这类细粒度局部编辑需求时，如何从包含上万个特征的 SAE 字典中精准挑出有效的干预方向仍然困难。现有方案主要依赖两条路径：一是由人工或视觉语言模型为每个特征撰写文本描述再做匹配，带来高昂的逐特征标注成本；二是通过对比源图与目标图生成轨迹的成对 SAE 激活来筛选迁移特征（如 RIEBench），但这要求事先生成目标图并获取其内部激活。

这一现状背后存在双重矛盾：一方面，DiT 残差流中的 SAE 解码器方向与文本嵌入空间并不天然对齐，无法像 CLIP 空间字典那样直接拿文本向量做相似度检索；另一方面，即使在 SAE 训练阶段获得了极高的重构解释方差（EV），字典中仍可能存在大量失活特征，导致可用于语义检索和下游干预的有效特征池严重受限，而单靠激活相关性也不能保证对应的解码器方向在写入残差流时具备良好的目标控制力与背景保持度。

本文选择从「共享视觉证据」切入：每个 SAE 特征在离线生成图上触发的高激活图像块本身就是天然的视觉语义载体，无需额外文本标注或目标图生成，即可借助冻结的 SigLIP 2 图像-文本共享空间搭建特征检索索引。**核心 idea：将每个 SAE 特征在多张图像上高激活的局部图像块经激活加权池化为 SigLIP 2 视觉质心，通过直接或对比文本查询检索特征编号并直接映射到对应的 SAE 解码器方向，从而在固定生成条件下以空间掩码单特征干预完成可检视的细粒度引导。**

## 方法详解

### 整体框架
D-Scope 将离线字典索引与在线文本驱动引导解耦为三个阶段。离线阶段，在冻结 DiT 的指定层上训练 SAE，从大规模生成图像库中为每个特征收集跨图高激活图像块，并用 SigLIP 2 聚合成激活加权视觉质心；在线阶段，给定源提示词、初始噪声、目标文本查询（及可选参考查询），先在 SigLIP 2 空间中检索出单个特征编号并映射回其 SAE 解码器方向，再借助 SAM 3 提取的目标区域掩码，在每个去噪步将归一化后的该方向按标定尺度注入残差流，实现局部可控编辑。项目交互演示见 `https://jiahaozhang-public.github.io/d-scope/`。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["离线生成图库 + 预训练 DiT SAE"] --> B["视觉证据采集与激活加权质心索引<br/>跨图 Top-J 激活块 → SigLIP 2 视觉质心"]
    Q["目标文本查询 q<br/>（及参考查询 q_base）"] --> C["直接与对比式跨模态检索<br/>匹配视觉质心 → 锁定特征编号与解码器方向"]
    B --> C
    S["源图 I(0) + SAM 3 目标掩码 M"] --> D["空间掩码单特征残差引导<br/>方向适配与尺度标定 → 全去噪步残差注入"]
    C --> D
    D --> E["定向编辑图像<br/>评估区域对齐增益与背景保持"]
```

### 关键设计

**1. 视觉证据采集与激活加权质心索引：摆脱逐特征文本标注**

DiT 残差流中的 SAE 解码器向量与文本空间不对齐，而逐特征用 VLM 写描述既昂贵又容易丢失细粒度视觉线索。D-Scope 直接利用冻结 DiT 离线生成的 10,000 张评估划分图像作为图库，在目标层（默认第 14 层）提取全部视觉 token 激活并经 SAE 编码。对字典中每个特征，在每张图内只保留激活值最大的单个视觉 token，且以该 token 为中心裁剪 $4\times 4$ 视觉 token 单元对应的图像块（边界处截断），保证每张图至多贡献一条证据；仅当某特征在至少 $J=64$ 张不同图像上均产生正激活时才进入检索索引 $\mathcal{I}$，以避免偶发噪声特征混入候选池。

随后，利用冻结的 SigLIP 2 So400M/16 图像编码器 $E_V$（输入 $384\times 384$）提取这 $J$ 个高激活图像块的单位归一化嵌入，并以各自的最大激活值 $a_{ij}>0$ 作为权重池化为单位视觉质心：

$$\mathbf{v}_i = \nu\!\left(\sum_{j=1}^{J} a_{ij}\,\nu\!\left(E_V(P_{ij})\right)\right), \qquad \mathbf{v}_i \leftrightarrow i \leftrightarrow \mathbf{d}_i$$

其中 $\nu(\mathbf{a})=\mathbf{a}/\|\mathbf{a}\|_2$。这一设计的巧妙之处在于用特征编号 $i$ 天然桥接两个空间：视觉质心 $\mathbf{v}_i$ 负责在图文共享空间里响应语义查询，解码器方向 $\mathbf{d}_i$ 负责在 DiT 残差流里执行干预，中间完全无需训练跨模态映射器，且保留下来的 $J$ 张高激活块本身即构成可直观审计的特征卡片（feature card）。

**2. 直接与对比式跨模态检索：分离属性变化与主体语义**

一个细粒度编辑查询（如 `"red dress"`）通常同时包含主体对象（`"dress"`）和期望修改的属性（`"red"`）。如果直接拿完整查询的 SigLIP 2 文本嵌入去匹配视觉质心，很容易检索到被主体对象主导的特征（例如只关注裙子轮廓而非红色材质的特征），导致编辑缺乏针对性。

为此，D-Scope 在直接检索之外引入对比式检索：将目标查询 $q$ 的单位文本嵌入 $\mathbf{t}(q)=\nu(E_T(q))$ 减去描述通用主体或源属性冲突的参考查询嵌入 $\mathbf{t}(q_{\mathrm{base}})$ 并重新归一化，再在索引集 $\mathcal{I}$ 上做余弦相似度最大化检索：

$$\mathbf{r}_{\mathrm{dir}} = \mathbf{t}(q), \qquad \mathbf{r}_{\mathrm{con}} = \nu\!\left(\mathbf{t}(q) - \mathbf{t}(q_{\mathrm{base}})\right), \qquad i^\star = \arg\max_{i \in \mathcal{I}} \mathbf{r}^\top \mathbf{v}_i$$

在「欠指定（under-specified）」语境下（源提示词未说明颜色），$q_{\mathrm{base}}$ 取通用主体（如 `"dress"`）；在「显式冲突（explicit-conflict）」语境下（源提示词已写明 `"green dress"` 或 `"closed rose bud"`），$q_{\mathrm{base}}$ 取源状态描述（如 `"rose bud"`）。通过显式扣除共有主体语义，检索向量把注意力集中到期望的属性偏移上，从而在全零目标图信息的前提下稳定挑出更具属性指向性的单个特征。

**3. 空间掩码单特征残差引导：固定生成条件下的受控干预**

拿到检索特征 $i^\star$ 后，直接将其解码器向量加回 DiT 残差流面临两个实际问题：一是不同 SAE 输入预处理（如 LayerNorm）改变了坐标空间，二是不同模型与去噪步的残差范数量级差异巨大，导致引导强度难以跨配置比较。D-Scope 先通过固定算子 $\mathcal{A}_{\mathcal{T}}$ 将解码器方向适配回残差空间——对 None、均值中心化、几何中位数中心化和 RMS 缩放保持原向量不变，对 LayerNorm 则减去通道均值 $\bar{d}_i\mathbf{1}$ 以去除通道均值分量——再做单位归一化得到 $\hat{\mathbf{u}}_{i^\star} = \nu(\mathcal{A}_{\mathcal{T}}(\mathbf{d}_{i^\star}))$。

在生成干预时，先用 SAM 3 从未干预的源图 $I^{(0)}$ 中分割出目标对象的二值掩码 $M$ 并映射到视觉 token 网格（目标区内 $M_p=1$，区外 $M_p=0$）。随后固定源提示词、初始噪声、掩码与采样设置，在每个去噪步 $t$ 对选定层后的残差流执行掩码更新：

$$\mathbf{h}'_{t,p} = \mathbf{h}_{t,p} + M_p\,\rho\,R(t)\,\hat{\mathbf{u}}_{i^\star}$$

其中 $R(t)$ 是在 200 张固定未干预源图上预先标定的该层该步所有空间 token 原始残差 $\ell_2$ 范数的均方根，使相对强度超参 $\rho \in \{0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.75, 1.00, 1.50\}$ 具备跨模型、跨字典的可比物理尺度。

### 一个完整示例
以「把裙子改成红色」（图 2d/f）为例：给定源提示词生成的源图 $I^{(0)}$，用户提出目标查询 $q=\text{"red dress"}$。若采用直接检索，特征 `#14976` 因高激活块高度聚焦于「裙子」这一主体对象而被优先选中；改用参考查询 $q_{\mathrm{base}}=\text{"dress"}$ 做对比检索后，主体分量被扣除，系统转而选中聚焦红色服装视觉证据的特征 `#5824`。接着，SAM 3 在 $I^{(0)}$ 上提取裙子区域掩码 $M$，在固定初始噪声与提示词下将 `#5824` 的单位适配方向注入掩码内视觉 token 并扫描强度 $\rho$。实验可视化显示，将 `#5824` 的强度 $\rho$ 从 $0.15$ 提升至 $0.30$ 时，区域目标对齐增益 $\Delta_{\mathrm{target}}$ 并未继续增加，但掩码外感知变化 LPIPS-out 却几乎翻倍，直观印证了「目标控制力」与「局部保持度」需要分开权衡。

### 损失函数 / 训练策略
作者在两个冻结的一步 DiT 生成器（SANA-Sprint 0.6B 与 Nitro-1-PixArt 0.6B）上系统训练了 150 个 SAE，覆盖 5 个 Transformer 层（第 2、8、14、20、26 层，0 起始索引）、3 类 SAE 家族与 5 种输入预处理/偏置初始化设置（None、均值中心化、几何中位数中心化、LayerNorm、RMS 缩放）。所有字典均为 $16\times$ 扩展（输入维度 $1{,}152$，字典宽度 $18{,}432$），解码器列向量每次更新后保持单位范数。

三类 SAE 共享均方重构损失 $\mathcal{L}_{\mathrm{rec}} = D^{-1}\|\mathbf{x}-\hat{\mathbf{x}}\|_2^2$，稀疏约束各不相同：L1 采用 ReLU 激活并叠加线性预热的 L1 惩罚 $\lambda_u \|\mathbf{z}\|_1$；TopK 固定保留每 token 最大的 $k=64$ 个正激活，并附加 AuxK 辅助损失（$\alpha=1/32$，利用前 $256{,}000$ 个训练 token 内未激活的死特征中最大的 $k_{\mathrm{aux}}=64$ 个分量重构残差）；JumpReLU 为每个特征学习可训练正阈值 $\theta_i=\exp(\tau_i)$，通过矩形核直通伪导数优化 $\ell_0$ 惩罚。训练数据来自 50 万条 ReLAION-COCO 提示词（47.5 万训练 / 1.25 万验证 / 1.25 万评估），使用 AdamW（学习率 $10^{-4}$，权重衰减 $0.01$）、批大小 4,096 token 训练 10 万步；L1 和 JumpReLU 的稀疏超参先经 2 万步短跑筛选，使验证集 $\ell_0 \in [64, 100]$。

## 实验关键数据

### 主实验
在作者构建的细粒度引导基准（100 个目标概念 × 5 类属性 × 10 种上下文，共 1,000 个测试样本，含欠指定与显式冲突各半；3 个随机种子平均）上，对第 14 层全部 15 组 SAE 配置在 3 种生成环境（SANA-Sprint 学生模型、Nitro-1-PixArt 学生模型、复用 SANA-Sprint 字典的多步 SANA 教师模型）中进行了评估。指标为目标区域 SigLIP 2 对齐增量 $\Delta\uparrow$ 与掩码外感知变化 LPIPS-out$\downarrow$（均乘以 $10^3$；每个样本-种子对按最优 $\Delta$ 选取扫描强度 $\rho^\star$）。下表汇总基线及代表性 SAE 配置（来自原文 Table 1）：

| 方法 / SAE 配置 | 输入设置 | SANA Student Direct ($\Delta\uparrow$ / LPIPS$\downarrow$) | SANA Student Contrastive ($\Delta\uparrow$ / LPIPS$\downarrow$) | Nitro Student Direct ($\Delta\uparrow$ / LPIPS$\downarrow$) | Nitro Student Contrastive ($\Delta\uparrow$ / LPIPS$\downarrow$) | SANA Teacher Direct ($\Delta\uparrow$ / LPIPS$\downarrow$) | SANA Teacher Contrastive ($\Delta\uparrow$ / LPIPS$\downarrow$) |
|---|---|---|---|---|---|---|---|
| Oracle Prompt | – | 37.9±1.6 / 392.8±8.6 | 37.9±1.6 / 392.8±8.6 | 36.4±0.8 / 289.6±6.0 | 36.4±0.8 / 289.6±6.0 | 39.3±0.5 / 421.1±10.7 | 39.3±0.5 / 421.1±10.7 |
| Oracle Dense | – | 38.8±0.4 / 147.4±2.5 | 38.8±0.4 / 147.4±2.5 | 29.0±0.4 / 59.5±1.1 | 29.0±0.4 / 59.5±1.1 | 34.8±0.2 / 219.2±7.6 | 34.8±0.2 / 219.2±7.6 |
| L1 | None | 20.9±0.5 / **169.3±2.2** | **31.1±0.5** / 169.9±4.8 | 20.0±0.1 / 58.4±4.4 | **22.6±0.2** / **54.3±2.7** | 18.8±0.5 / **230.8±12.0** | **29.2±0.4** / 248.1±9.1 |
| L1 | Mean center | 26.2±0.7 / **164.3±3.2** | **33.4±0.6** / 165.6±6.1 | 21.5±0.5 / 55.8±3.4 | **21.7±0.1** / **52.0±2.0** | 23.1±0.5 / **224.4±12.7** | **30.0±0.2** / 242.0±6.1 |
| TopK | None | 25.6±0.6 / 167.1±4.0 | **32.1±0.8** / **157.1±3.3** | 16.7±0.1 / 53.6±3.2 | **18.5±0.2** / **47.5±2.6** | 22.4±0.5 / **226.2±8.8** | **28.6±0.4** / 233.9±8.7 |
| TopK | Mean center | 23.0±0.2 / 164.7±4.1 | **31.7±0.1** / **157.3±5.0** | 17.9±0.4 / 55.1±2.5 | **18.5±0.5** / **53.3±1.9** | 20.5±0.4 / **219.9±9.8** | **28.8±0.6** / 234.5±9.3 |
| JumpReLU | None | 17.2±0.6 / 159.8±2.0 | **25.6±0.6** / **157.0±5.8** | 15.4±0.3 / 59.3±2.3 | **17.6±0.2** / **52.3±4.2** | 16.2±0.4 / **221.4±10.6** | **25.0±0.4** / 229.8±9.0 |
| JumpReLU | Mean center | 22.2±0.5 / 155.9±1.8 | **31.1±0.4** / **153.0±4.2** | 16.5±0.2 / 62.4±3.9 | **21.3±0.2** / **56.2±3.5** | 20.9±0.5 / **217.6±10.1** | **29.4±0.4** / 232.2±9.7 |

在对比检索下，表现最佳的单特征字典在 SANA-Sprint、Nitro-1-PixArt 与 SANA 教师模型上分别恢复了 Oracle Dense 区域目标对齐增益的 **86%**（33.4 vs 38.8）、**78%**（22.6 vs 29.0）和 **86%**（30.0 vs 34.8）；跨全部 15 个字典平均仍达 **79%**、**69%** 与 **82%**。

### 消融实验
下表对比第 14 层不同 SAE 家族与偏置中心化设置下的重构解释方差（EV）、字典利用率（Util.）、视觉证据覆盖率（Cov.）以及进入视觉索引的特征数量（总宽度 18,432，来自原文 Tables 4, 5, 7），揭示字典训练选择如何决定可检索特征池规模：

| 模型 | SAE 家族 | 输入设置 | 输入空间 EV | 利用率 (%) | 证据覆盖率 (%) | 视觉索引规模 (占比) |
|---|---|---|---|---|---|---|
| SANA-Sprint (L14) | L1 | None | 0.9393 | 19.9 | 16.8 | 3,661 (19.9%) |
| SANA-Sprint (L14) | L1 | Mean center | 0.9456 | 85.7 | 66.3 | 15,754 (85.5%) |
| SANA-Sprint (L14) | TopK | None | 0.9635 | 78.2 | 45.7 | 14,206 (77.1%) |
| SANA-Sprint (L14) | TopK | Mean center | 0.9649 | 99.8 | 75.0 | 18,298 (99.3%) |
| SANA-Sprint (L14) | JumpReLU | None | 0.9668 | 12.3 | 14.7 | 2,255 (12.2%) |
| SANA-Sprint (L14) | JumpReLU | Mean center | 0.9676 | 24.0 | 22.8 | 4,397 (23.9%) |
| Nitro-1-PixArt (L14) | L1 | None | 0.9346 | 8.7 | 8.7 | 1,583 (8.6%) |
| Nitro-1-PixArt (L14) | L1 | Mean center | 0.9271 | 37.8 | 32.6 | 6,983 (37.9%) |
| Nitro-1-PixArt (L14) | TopK | None | 0.9721 | 65.5 | 39.7 | 12,411 (67.3%) |
| Nitro-1-PixArt (L14) | TopK | Mean center | 0.9731 | 95.5 | 52.2 | 18,189 (98.7%) |
| Nitro-1-PixArt (L14) | JumpReLU | None | 0.9606 | 3.6 | 2.2 | 645 (3.5%) |
| Nitro-1-PixArt (L14) | JumpReLU | Mean center | 0.9677 | 9.4 | 7.1 | 1,726 (9.4%) |

此外，附录 E–G 验证了同一批冻结 SAE 字典在两项拓展任务上的通用性：在 10 种艺术风格的**单特征风格抑制**任务中，在满足非目标风格保持率 IRA $\ge 90\%$ 与普通物体保留率 CRA $\ge 90\%$ 的约束下，SANA-Sprint（TopK None）达到 **53.8%** 的目标风格抑制率 UA（错误匹配特征对照仅 3.5%），Nitro-1-PixArt（Mean center JumpReLU）达到 **44.0%** UA（对照仅 1.2%）；在**单特征语义读出**（裸露内容检测）任务中，从 SANA-Sprint 第 14 层 Mean center L1 字典中选出的单个特征 `#4867`，在无需额外分类器或阈值拟合的条件下，于 118 张独立测试图（含 40 张泳装/运动服等困难负样本）上取得 **0.980** 的 AUROC，且在空间池化规模 $K \in \{4, 16, 64, 256, 1024\}$ 下稳定选中同一特征（AUROC 0.979–0.980）。

### 关键发现
- **高重构保真度不等于可检索特征充分**：在 150 个 SAE 的对比中，重构 EV 与字典利用率、视觉证据覆盖率存在明显脱节。例如 Nitro-1-PixArt 第 2 层无中心化 TopK 的原始空间 EV 高达 0.9997，但字典利用率仅 1.5%、视觉证据覆盖率仅 0.5%；深层（第 26 层）在全部 30 组匹配对比中 EV 低于浅层（第 2 层），利用率却全部更高、覆盖率在 29/30 组中更高。
- **对比检索全线提升目标对齐，但不保证更好的背景保持**：在全部 3 个模型 × 15 个字典（共 45 组）匹配对比中，对比检索的平均 Region SigLIP $\Delta$ 全部高于直接检索，在 SANA-Sprint、Nitro 与 SANA 教师上平均分别提升 **+40%**（21.8→30.6）、**+11%**（17.9→19.9）与 **+44%**（19.8→28.4），在显式冲突场景下增益尤为显著。但 LPIPS-out 仅在 Nitro 的 14/15 组和 SANA-Sprint 的 8/15 组中降低，而在 SANA 教师模型的全部 15 组中均有所上升。
- **字典中心化在特征池受限时收益最大，但「池子更大」不等于「引导更强」**：对 L1 和 JumpReLU，均值或几何中位数中心化将视觉索引扩大 1.8–4.4 倍，并在 22/24 组匹配对比中提升了目标对齐；但对未中心化时索引就已超过 12,000 个特征的 TopK，继续扩大索引并未稳定带来更高的引导增益。在所有环境中，引导最弱的 3 个配置恰恰是视觉索引最小的 JumpReLU（None / LayerNorm / RMS），但跨其余 12 个字典看，索引规模与 $\Delta_{\mathrm{target}}$ 在 Nitro 上甚至呈负相关（Spearman $-0.76$ 至 $-0.48$）。
- **跨属性难度分化与学生→教师迁移**：颜色与纹理/图案较易通过单个 SAE 方向操控，而局部状态或几何变化（如合拢雨伞→打开雨伞、花苞→盛开）对单特征引导最具挑战性。一步蒸馏模型 SANA-Sprint 上训练的 SAE 字典与索引可直接迁移至多步 SANA 教师模型并保持 86% 的相对对齐增益，但掩码外感知漂移（LPIPS-out）明显增大。

## 亮点与洞察
- **用特征编号本身桥接视觉索引与残差干预**：不训练联合图文 SAE，也不给上万个特征写文本摘要，而是直接以高激活图像块的激活加权 SigLIP 2 质心作为检索键，通过 $\mathbf{v}_i \leftrightarrow i \leftrightarrow \mathbf{d}_i$ 零开销回到解码器方向，兼顾了无标注可扩展性与人工可审计性（每条检索结果都自带高激活证据图卡）。
- **将「字典可解释性指标」与「下游因果干预效果」彻底拆解评估**：系统揭示了重构 EV、特征利用率、视觉一致性（DINOv3 coherence）、证据覆盖率、区域目标对齐与掩码外 LPIPS 之间的非单调关系，明确指出激活端相关不等于写入端局部，为后续 DiT 机制可解释性研究提供了非常扎实的实践指南（Table 2）。
- **对比文本查询与跨模型迁移思路易于复用**：用 $\nu(\mathbf{t}(q)-\mathbf{t}(q_{\mathrm{base}}))$ 剥离主体语义的做法完全独立于具体生成器与视觉编码器，可直接迁移至视频扩散模型、多模态大模型视觉编码器甚至音频生成模型的稀疏特征检索与属性解耦引导。

## 局限与展望
- **检索、打分与强度选择共享同一视觉语言模型（SigLIP 2）**：正如作者在附录 D.1 中指出的，主实验采用每样本最优扫描强度（best-of-sweep）且检索、Region SigLIP $\Delta$ 评估与 $\rho^\star$ 选取都依赖 SigLIP 2，因此报告分数反映的是「单特征上界」而非零调参自动强度；如何在推理时自动预测合适强度 $\rho$ 或引入独立感知/人工指标验证，是下一步的关键。
- **单特征预算对复杂几何/状态变化与完全抑制仍有天花板**：对于局部几何/状态类编辑（如花朵盛开）和部分艺术风格抑制（如 Neon Lines、Red Blue Ink），单个 SAE 解码器方向往往出现编辑不足或残余风格未除净，且难以同时优化目标对齐与背景保持；未来可探索多特征组合检索、引入写入端局部性评分（output-effect / locality-aware ranking）或跨层/跨时间步协同干预。
- **视觉证据索引依赖离线图库覆盖与掩码质量**：特征能否进入索引取决于在 10,000 张离线生成图中的激活频次，低频长尾概念可能因未达 $J=64$ 阈值而被过滤；同时空间掩码完全依赖 SAM 3 对源图的分割精度，对无明显边界的全局光照或氛围属性仍需无掩码或软掩码方案。

## 相关工作与启发
- **vs RIEBench / One-Step SAE (Surkov et al., 2024)**：RIEBench 通过对比成对源图与目标图生成轨迹的 SAE 激活差异来筛选迁移特征，需要事先生成目标图并读取其内部激活；D-Scope 仅凭用户文本查询与离线视觉索引即可在零目标图条件下完成特征选择，且单个检索特征就能追上依赖目标图激活的 Oracle Dense 最高 86% 的目标对齐增益。
- **vs Discover-then-Name (Rao et al., 2024) 与 VL-SAE / LUCID-SAE**：前者要求字典直接训练在 CLIP 嵌入空间中以便与文本向量直接点积，后者则需要联合训练图文稀疏编码；D-Scope 面向与文本空间不对齐的 DiT 内部残差流 SAE，通过事后构建 SigLIP 2 视觉质心索引绕开了重新训练联合字典的门槛。
- **vs SemanticLens (Dreyer et al., 2025)**：SemanticLens 同样通过池化高激活图像区域的基础模型嵌入来支持自然语言检索模型组件，但主要停留在解释与检视层面；D-Scope 将这一视觉证据索引推进到扩散模型生成干预闭环，系统检验检索出的解码器方向在受控空间掩码下是否真正产生预期的局部编辑效果。
- **vs SAeUron (Cywiński & Deja, 2025)**：SAeUron 利用激活门控缩放单个 SAE 特征实现概念遗忘；D-Scope 不仅把这一协议复现并系统评估到通用 DiT SAE（SANA-Sprint 与 Nitro-1-PixArt）的 30 个字典上，还进一步展示了统一字典同时支持文本驱动局部引导、风格抑制与安全语义读出三种轻量级接口。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 巧妙利用激活加权 SigLIP 2 视觉质心与对比查询打通 DiT SAE 特征解释与单特征文本引导闭环，无需逐特征文本标注或目标图激活。
- 实验充分度: ⭐⭐⭐⭐⭐ 横跨两类 DiT、5 层、3 种 SAE 家族、5 种输入设置共 150 个字典，配套 1,000 样本细粒度引导基准以及风格抑制和语义读出拓展验证，数据极其扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义清晰、图表与附录协议极其严谨透明（含明确的最佳强度扫描与 SigLIP 2 共享评测说明），实用建议表（Table 2）可直接落地。
- 价值: ⭐⭐⭐⭐⭐ 既提供了可检视的 DiT 稀疏特征引导框架，又系统厘清了重构 EV、字典利用率、证据覆盖率与真实干预效果之间的差异，对扩散模型机制可解释性与可控生成均具高参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Ensembling Sparse Autoencoders](../../ICML2026/interpretability/ensembling_sparse_autoencoders.md)
- [\[ICML 2026\] Sparse Autoencoders are Topic Models](../../ICML2026/interpretability/sparse_autoencoders_are_topic_models.md)
- [\[ICLR 2026\] The Price of Amortized inference in Sparse Autoencoders](../../ICLR2026/interpretability/the_price_of_amortized_inference_in_sparse_autoencoders.md)
- [\[ICLR 2026\] Toward Faithful Retrieval-Augmented Generation with Sparse Autoencoders](../../ICLR2026/interpretability/toward_faithful_retrieval-augmented_generation_with_sparse_autoencoders.md)
- [\[ECCV 2026\] Evaluating the Interpretability of Sparse Autoencoders with Concept Annotations](../../ECCV2026/interpretability/evaluating_the_interpretability_of_sparse_autoencoders_with_concept_annotations.md)

</div>

<!-- RELATED:END -->
