---
title: >-
  [论文解读] SIGMA: Semantic Identifier Grouping for Molecular Autoregression
description: >-
  [ICLR 2027][计算生物][分子自回归生成] SIGMA 通过构造经化学校验的同后缀三元组，在不改动语言模型结构与推理开销的前提下，对等价分子序列化历史在共享后缀的每一个预测位置施加密集隐状态对齐与有限边界负例分离，在 SMILES/SELFIES 生成分布保真度与分子性质预测任务上取得一致提升。
tags:
  - "ICLR 2027"
  - "计算生物"
  - "分子自回归生成"
  - "序列化等价性"
  - "密集后缀对齐"
  - "对比学习"
  - "SMILES/SELFIES"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/computational_biology/sigma_semantic_identifier_grouping_for_molecular_autoregression/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/computational_biology/sigma_semantic_identifier_grouping_for_molecular_autoregression/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SIGMA: Semantic Identifier Grouping for Molecular Autoregression

**会议**: ICLR 2027  
**arXiv**: [2603.25062](https://arxiv.org/abs/2603.25062)  
**OpenReview**: [https://openreview.net/forum?id=LItgrMuRr8](https://openreview.net/forum?id=LItgrMuRr8)  
**领域**: 计算生物  
**关键词**: 分子自回归生成, 序列化等价性, 密集后缀对齐, 对比学习, SMILES/SELFIES  
**网页版**: [https://papernotes.org/ICLR2027/computational_biology/sigma_semantic_identifier_grouping_for_molecular_autoregression/](https://papernotes.org/ICLR2027/computational_biology/sigma_semantic_identifier_grouping_for_molecular_autoregression/)  

## 一句话总结
SIGMA 通过构造经化学校验的同后缀三元组，在不改动语言模型结构与推理开销的前提下，对等价分子序列化历史在共享后缀的每一个预测位置施加密集隐状态对齐与有限边界负例分离，在 SMILES/SELFIES 生成分布保真度与分子性质预测任务上取得一致提升。

## 研究背景与动机
自回归语言模型将分子图序列化为字符串（如 SMILES、SELFIES 或 SAFE），把分子生成拆解为逐 token 的条件概率预测，因而在大规模药物化学空间探索中具备出色的可扩展性。然而，这种便捷性背后潜藏着根本性的结构错配：模型在字符串空间分配概率，而分子的化学身份由底层分子图决定，对图遍历顺序和序列化方式保持不变。例如 `CCO` 与 `C(C)O` 对应同一个乙醇分子，但标准最大似然训练只独立拟合每条字符串，既没有约束等价历史之间的内部表征关系，也无法保证它们在到达相同化学状态并面对相同后续片段时做出一致的下一个 token 决策。

为缓解这一问题，现有方法主要采用两类思路：一是通过随机化分子字符串（如 Randomized SMILES）做数据增强，扩大模型对不同遍历顺序的暴露面；二是对同一分子的不同表示在序列末端（如 EOS 或池化表示）做全局对比对齐。但这两者都触及不到自回归决策的核心瓶颈：随机枚举只告诉模型「哪些完整字符串合法」，却没有指明两条等价前缀在哪些中间位置对应相同的化学状态；末端对齐只约束序列终点，而将整条后续生成路径上的逐 token 条件决策完全放任自由。

本文的切入角度是把分子序列化的多对一歧义直接转化为精确可验证的局部监督信号。**核心 idea：为每个分子构造两条化学等价前缀与一条长度受控的非等价前缀并拼接完全相同的字面后缀，在共享后缀的每一个预测前隐状态上执行位置识别对齐与有限边界负例分离，在不改变模型架构与推理成本的前提下直接对齐自回归决策路径。**

## 方法详解

### 整体框架
SIGMA 作为标准自回归语言模型训练的辅助监督目标，完整保留底层 GPT-2 解码器、词表、LM Head 与推理采样流程，推理阶段零额外参数和零额外开销。训练前，数据管线先以 Standard InChIKey 为化学身份基准，构造并通过严格校验的同后缀三元组 $(A, B, C, S)$；训练时，模型同步前向编码三条拼接同一后缀 $S$ 的完整序列，通过后缀相对索引取出每个预测前隐状态，再施加密集后缀位置匹配与有限边界负例分离两项辅助损失，与标准 token 级交叉熵语言模型损失联合优化。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["分子语料<br/>SMILES / SELFIES / SAFE"] --> T["化学认证同后缀三元组<br/>构造等价前缀 A/B、非等价前缀 C 与共享后缀 S"]
    T --> F["共享 GPT-2 主干前向编码<br/>同时编码 A⊕S、B⊕S、C⊕S"]
    F --> R["后缀相对预测前对齐<br/>按后缀偏移定位预测前隐状态并掩码右填充"]
    R --> P["密集后缀位置匹配<br/>在 B 全有效状态中定位对应位置"]
    R --> N["有限边界负例门控<br/>拉大正负相似度差至边界 m 后停止排斥"]
    P --> O["联合优化总损失<br/>LM 损失 + 辅助对齐损失，推理零开销"]
    N --> O
```

### 关键设计

**1. 化学认证同后缀三元组：将序列化歧义转化为可验证的局部对照事件**

随机字符串增强无法指明两条等价序列在何处处于同一化学状态，而直接拿批内其他分子当负例又容易引入长度偏差或意外的化学等价冲突。SIGMA 通过严格的 fail-closed 构造流程，为每条锚点前缀 $A$ 匹配一条化学等价前缀 $B$ 和一条长度受控的非等价前缀 $C$，并给三者拼接完全相同的非空字面后缀 $S=(s_1,\dots,s_m)$。化学等价性以 RDKit 规范异构 SMILES 往返后的 Standard InChIKey 为操作定义：要求 $A\oplus S$ 与 $B\oplus S$ 及其各检查点在消费后缀过程中始终保持同一化学身份，而 $C\oplus S$ 始终属于不同化学身份且语法有效。

负例前缀 $C$ 并非随机采样，而是在前缀 token 长度桶 $|\,|C|-|A|\,|\le \max(3,\operatorname{round}(0.25|A|))$ 内通过哈希随机起点搜索得到，确保它既具备相近的长度分布、又面对完全相同的字面续写任务。由此，共享后缀中的每一个位置都变成一次受控对照事件：三条历史即将预测同一个字面 token，但只有 $(A,B)$ 共享同一化学状态，任何未通过无损分词、解析性或身份校验的样本都会被直接丢弃。

**2. 后缀相对预测前对齐：消除不等长前缀错位并精确锚定决策时刻**

等价分子序列化往往长度不同（例如 `CCO` 与 `C(C)O` 分别占 3 个和 5 个 token），若按绝对序列下标配对隐状态，不仅会把不同化学事件硬凑在一起，还会混入右填充（padding）位置。SIGMA 改用后缀相对偏移量来定位状态：对任意序列 $X\in\{A,B,C\}$，若共享后缀首 token 在该序列中的下标为 $b_X$，则预测第 $j$ 个后缀 token $s_j$ 的隐状态取自绝对位置 $r_X(j)=b_X+j-2$，即模型刚刚读完 $X\oplus s_{<j}$、尚未看到 $s_j$ 时的最终层表示。

这一设计同时抓住了自回归生成的两个关键约束：一是仅对真实后缀 token 施加监督，排除 EOS 目标并在 softmax 前将所有右填充位置的 logit 置为 $-\infty$，保证损失与梯度严格不受任意右填充影响；二是必须使用「预测前」而非「预测后」隐状态，因为预测后状态已经消化了目标 token，无法直接约束即将做出的下一个 token 概率分布。

**3. 密集后缀位置匹配：沿整条续写路径建立细粒度隐状态对应**

仅在序列末端对齐隐状态会让中间 $m-1$ 步的续写决策完全失控。论文从理论上给出了清晰界定：若共享 LM Head 权重行范数最大值为 $M_W=\max_u\|w_u\|_2$，则两条等价历史对同一后缀 $S$ 的对数似然差满足

$$\left|\log p_\theta(S\mid A)-\log p_\theta(S\mid B)\right|\le 2M_W\sum_{j=1}^{m}\|h_j^A-h_j^B\|_2$$

每个位置上的隐状态差异都对应一条可加的似然误差项，因此必须在后缀的每一个位置施加密集约束。具体做法是把正样本对齐构建成位置识别任务：给定锚点 $A$ 在偏移 $j$ 处的预测前隐状态 $h_j^A$，在等价序列 $B$ 的全部真实状态集合 $\mathcal{V}_B$（从 GO 到 EOS，剔除右填充）上计算温度缩放余弦相似度分布，要求正确对应位置 $r_B(j)$ 获得最高概率：

$$q_\tau(k\mid h_j^A;B)=\frac{\exp(\cos(h_j^A,g_k^B)/\tau)}{\sum_{\ell\in\mathcal{V}_B}\exp(\cos(h_j^A,g_\ell^B)/\tau)},\qquad \ell_j^+=-\log q_\tau(r_B(j)\mid h_j^A;B)$$

将 $B$ 内部其他邻近但因果不同的位置全部纳入分母竞争，迫使模型精确分辨「同一等价序列化中哪一个历史时刻真正对应当前化学决策」，而不只是把整条序列拉向同一个模糊的全局向量。

**4. 有限边界负例门控：在保持化学区分度的同时防止过度排斥与表征坍塌**

如果只拉近等价历史而不约束非等价历史，隐状态空间容易出现方向坍塌；但若使用无界推远损失持续排斥负例 $C$，又会破坏原本共享相同官能团或局部化学特征的分子之间的合理相似性。SIGMA 在每个后缀偏移 $j$ 上计算正对余弦相似度 $s_j^+=\cos(h_j^A,h_j^B)$ 与负对余弦相似度 $s_j^-=\cos(h_j^A,h_j^C)$，引入带有限边界 $m$ 的门控合页损失：

$$\ell_j^{\mathrm{gate}}=\max(0,\,s_j^--s_j^++m)$$

只有当非等价状态与锚点的相似度逼近甚至超过等价状态（未能满足 $s_j^+\ge s_j^-+m$）时，该项才会产生梯度；一旦相对排序达到边界 $m$，损失与梯度立即归零。这种「够用即止」的机制既杜绝了完全坍塌（当 $m>0$ 时坍塌态无法取得零损失），又避免了对合理化学共性的过度破坏。

### 一个完整示例
以论文中的乙醇示例为例：取等价 SMILES 前缀 $A=\texttt{CCO}$（3 token）与 $B=\texttt{C(C)O}$（5 token），以及长度相近的非等价有效前缀 $C=\texttt{CCC}$（3 token），三者统一拼接两 token 后缀 $S=\texttt{CC}$。经 RDKit 校验后，`CCOCC` 与 `C(C)OCC` 具有相同的 Standard InChIKey（`RTZKZFJDLAIYFH-UHFFFAOYSA-N`），而 `CCCCC` 对应不同身份（`OFBQJSOFQDEBGM-UHFFFAOYSA-N`），认证通过。预测第一个后缀 token `C` 时，模型分别抽取 $A$、$B$、$C$ 的第 $(3,5,3)$ 个预测前隐状态，而非相同的绝对位置；随后以 $A$ 的状态为查询，在 $B$ 全部真实位置中最大化第 5 位的匹配概率，同时确保它与 $B$ 第 5 位的余弦相似度比与 $C$ 第 3 位的相似度至少高出 $m=0.10$。对第二个后缀 token 重复同样操作，完成整条后缀路径的密集对齐。

### 损失函数 / 训练策略
将所有保留样本的后缀偏移集合记为 $\mathcal{I}$，对 $\ell_j^+$ 与 $\ell_j^{\mathrm{gate}}$ 取均值得到 $\mathcal{L}_+$ 和 $\mathcal{L}_{\mathrm{gate}}$，与 token 归一化语言模型损失 $\mathcal{L}_{\mathrm{LM}}$ 合并为总目标：

$$\mathcal{L}=\mathcal{L}_{\mathrm{LM}}+\lambda_{\mathrm{aux}}\left(\mathcal{L}_++\rho_{\mathrm{neg}}\mathcal{L}_{\mathrm{gate}}\right)$$

全实验共享一组验证集选定的超参数：$\lambda_{\mathrm{aux}}=0.075$、$\rho_{\mathrm{neg}}=1$（正负项有效权重均为 $0.075$）、余弦边界 $m=0.10$、温度 $\tau=0.07$。所有对比方法使用完全相同的 6 层 8 头 256 维 GPT-2 架构、词表、优化器调度与 3 epoch 训练（3 个随机种子 101/202/303）。在 SELFIES 认证子集设置下，每个优化 batch 由三元组直接定义；在 SMILES 全语料设置下，所有方法共享相同的完整分子 LM 训练流，辅助方法额外循环读取认证三元组流。针对分子性质预测任务（MoleculeNet），作者进一步将同一等价对齐原则迁移到全分子 EOS 表征层，结合标签感知有限边界负例微调模型。

## 实验关键数据

### 主实验
表 1 汇总了 QM9、ZINC、ChEMBL 与 MOSES-300k 四个数据集在 SMILES 与 SELFIES 两种表示下的测试参考集 Fréchet ChemNet Distance（FCD，越低越好；3 个训练种子均值 $\pm$ 标准差，每个种子 5 次配对采样）：

| 数据集 | 表示 | Canonical | Randomized | Last-token | SIGMA | 相对最强基线变化 |
|--------|------|-----------|------------|------------|-------|------------------|
| QM9 | SMILES | 0.6655 ± 0.0610 | 0.8013 ± 0.0286 | 0.6474 ± 0.0568 | **0.5832 ± 0.0441** | -9.9%（95% CI < 0） |
| ZINC | SMILES | 1.9655 ± 0.2463 | 2.3486 ± 0.2065 | 1.9960 ± 0.2080 | **1.8348 ± 0.1975** | -6.7%（95% CI < 0） |
| ChEMBL | SMILES | **1.5914 ± 0.0851** | 1.7327 ± 0.0958 | 1.6034 ± 0.0999 | 1.6090 ± 0.0879 | +1.1%（95% CI 含 0） |
| MOSES-300k | SMILES | 5.7967 ± 0.1501 | 6.1355 ± 0.0387 | 5.8048 ± 0.0690 | **5.7502 ± 0.0851** | -0.8%（95% CI 含 0） |
| QM9 | SELFIES | 0.8557 ± 0.0644 | 1.0510 ± 0.1080 | 0.8491 ± 0.0418 | **0.6846 ± 0.0120** | -19.4%（95% CI < 0） |
| ZINC | SELFIES | 6.8046 ± 0.1125 | 8.1759 ± 0.1164 | 6.9863 ± 0.2009 | **6.2527 ± 0.1241** | -8.1%（95% CI < 0） |
| ChEMBL | SELFIES | 3.1631 ± 0.0683 | 3.7631 ± 0.0756 | 3.2637 ± 0.1064 | **3.1095 ± 0.0644** | -1.7%（95% CI < 0） |
| MOSES-300k | SELFIES | 9.6606 ± 0.2699 | 11.7648 ± 0.1037 | 9.9398 ± 0.0523 | **9.1999 ± 0.1524** | -4.8%（95% CI < 0） |

表 2 展示了将 SIGMA 迁移至 6 个 MoleculeNet 分子性质预测基准的结果（每个分子对两条配对序列化取预测均值；RMSE 越低越好，AUROC 越高越好）：

| 任务 | 指标 | Randomized serialization | SIGMA | 说明 |
|------|------|--------------------------|-------|------|
| ESOL | RMSE ↓ | 1.013 ± 0.081 | **0.970 ± 0.082** | 95% CI 不含 0 |
| FreeSolv | RMSE ↓ | 2.320 ± 0.155 | **2.246 ± 0.108** | 均值优于基线 |
| Lipophilicity | RMSE ↓ | 0.758 ± 0.021 | **0.722 ± 0.005** | 95% CI 不含 0 |
| BACE | AUROC ↑ | 0.823 ± 0.012 | **0.834 ± 0.013** | 均值优于基线 |
| BBBP | AUROC ↑ | 0.920 ± 0.026 | **0.943 ± 0.005** | 均值优于基线 |
| ClinTox | AUROC ↑ | 0.761 ± 0.155 | **0.854 ± 0.061** | 均值优于基线 |

### 消融实验
表 3 在两条全语料 ZINC 验证块（SMILES–ZINC 与 SELFIES–ZINC）上严格对齐语料、初始化、优化调度与辅助计算量，用于区分「真正有效的化学隐状态对应」与「额外算力或输出空间对齐」的贡献（指标为验证集 FCD ↓）：

| 配置 | SMILES–ZINC | SELFIES–ZINC | 说明 |
|------|-------------|--------------|------|
| Full-corpus LM | 1.094 ± 0.044 | 6.330 ± 0.114 | 纯语言模型基线 |
| Output-distribution alignment | 1.137 ± 0.043 | 6.401 ± 0.226 | 预设定对称 KL 输出对齐，两个块均未改善 |
| Shuffled-pair compute control | 1.087 ± 0.023 | 6.333 ± 0.068 | 打乱配对但保留相同辅助计算量，收益消失 |
| SIGMA-Pos（仅正样本匹配） | 1.062 ± 0.069 | **5.725 ± 0.061** | 相对 LM 显著降 FCD（-0.0321 / -0.6049） |
| SIGMA-Margin（完整模型） | **1.043 ± 0.064** | 5.788 ± 0.126 | 在 SMILES–ZINC 上相对 LM 进一步降至 -0.0505 |

### 关键发现
- **有效成分确证为化学正确的隐状态对应**：打乱正样本配对的等算力对照（Shuffled-pair）在 SMILES–ZINC 和 SELFIES–ZINC 上几乎退回纯 LM 水平，证明收益并非来自额外前向/反向计算；同时预设定对称 KL 输出分布对齐反而略微劣于纯 LM，说明在隐状态层面施加位置识别对齐比直接拉近输出概率更有效。
- **门控负例具有表示依赖的补充价值**：仅保留正样本匹配的 SIGMA-Pos 在两个 ZINC 块上均已显著优于 LM，加入有限边界负例门控（SIGMA-Margin）在 SMILES–ZINC 上带来进一步统计显著提升，但在 SELFIES–ZINC 上略逊于 SIGMA-Pos，说明负例边界项是重要但非处处单调增益的补充。
- **全后缀机制验证且无表征坍塌**：在 10 个归一化后缀分桶上，SIGMA 从后缀起点到终点持续提升正确位置识别率并降低排序违例率。以 SMILES–QM9 为例，非等价状态反超等价状态的概率从 0.5405 降至 0.2383，正确位置识别率从 0.8875 升至 0.9912，等价前缀的下一个 token 一致性从 0.7234 升至 0.8014；同时协方差有效秩与描述符探针 $R^2$ 在全部 4 个 SMILES 域上升，分子指纹 macro-AUROC 与规范基线相差在 0.004 以内，且分子有效率在 QM9/ZINC/MOSES-300k 上均高于规范训练（ChEMBL 略降 0.8723 → 0.8671）。
- **局部一致性与全局拓扑闭合存在明确边界**：在 SMILES–ChEMBL 上所有局部后缀指标均向预期方向改善，但全局 FCD 与规范基线统计无差异（归因于重复 token 位置竞争、闭环与停止校准）；在单核 SAFE 实验中，尽管局部检查全部改善，密集对齐仍无法解决片段连通性问题，导致整体 FCD 低于 Last-token 对齐（但在筛出连通输出后，SIGMA 在 4 个域中的 3 个优于基线）。

## 亮点与洞察
- **用「共享后缀」把多对一序列化歧义变成精确的局部对齐探针**：以往对比学习只能对齐整条分子的全局向量，SIGMA 通过拼接完全相同的字面后缀并经 InChIKey 认证，精准制造出「前缀不同、化学身份相同、未来任务相同」的受控事件，使逐 token 隐状态对齐成为可能。
- **在理论误差上界与机制验证之间形成闭环**：论文不仅推导出后缀对数似然差异受各步隐状态欧氏距离之和控制的理论界，说明为何必须做密集而非末端对齐，还专门设计了位置识别准确率、排序违例率、有效秩与等算力洗牌对照，避免把 FCD 下降黑盒化。
- **思路可直接迁移到其他具备等价线性化的结构化自回归任务**：凡是底层对象对序列化方式不变的领域——如程序 AST/代码等价重构、数学公式等价改写、知识图谱路径遍历或 3D 网格/点云序列化——都可以构造等价前缀加共享续写的认证三元组，在不改变解码器与推理延迟的前提下改善自回归一致性。

## 局限与展望
- **依赖可认证同后缀三元组且覆盖率不均**：并非所有分子语料都能高比例构造出通过全部化学校验的同后缀三元组，不同表示与数据集的认证覆盖率存在差异，且 SMILES 与 SELFIES 的绝对 FCD 因语料覆盖不同无法直接横向比较。
- **局部对齐无法自动解决全局闭环与片段装配**：SMILES–ChEMBL 的长程闭环/停止校准问题以及 SAFE 的片段连接边界问题表明，局部条件一致性并不等价于全局结构合法性，后续需要与全局拓扑约束或片段连通性机制结合。
- **化学身份定义与模型规模仍有扩展空间**：当前认证采用 Standard InChIKey，不包含 Fixed-H 层，因此互变异构体或特定质子化/电荷构型可能被归为同一身份；同时实验仅在 6 层 256 维小型 GPT-2 上完成，在更大规模化学基础模型、更广语料及湿实验药物筛选中的实际收益仍有待验证。

## 相关工作与启发
- **vs Randomized SMILES / SMILES 枚举（Bjerrum 2017; Arús-Pous et al. 2019）**：后者通过训练期暴露更多随机遍历顺序来提升覆盖面，属于被动数据增强；本文指出「暴露不等于对应」，通过显式对齐等价前缀在共享后缀上的隐状态，显著超越随机序列化基线，并在性质预测上使同一分子不同表示间的预测波动降低 0.2%–44.9%。
- **vs 全局分子对比学习（MolCLR / SmiCLR / CONSMI）与 Last-token 对齐**：传统分子对比学习在整分子图或末端池化表示上拉近不同视图，无法约束自回归生成过程中的中间决策；本文将其细化至共享后缀的每一个预测前隐状态，并在 8 个表示-数据集块中的 6 个显著优于末端对齐。
- **vs PSV-PPO（Wang et al. 2025a）**：两者都在自回归 token 步粒度提供密集监督，但 PSV-PPO 借助部分 SMILES 合法性表在强化学习中重塑熵与分布匹配损失，而 SIGMA 保持纯监督最大似然框架不变，专注于利用序列化等价性对齐隐状态表征。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将分子序列化多对一歧义转化为化学认证同后缀三元组，以零推理开销实现密集预测前隐状态对齐，问题建模与切入点清晰巧妙。
- 实验充分度: ⭐⭐⭐⭐⭐ 跨 4 个数据集、SMILES/SELFIES/SAFE 三种表示与 6 个 MoleculeNet 基准，配合等算力洗牌对照、全后缀分桶机制探针与表征秩检验，并诚实剖析失败边界。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密、边界界定克制，理论动机、机制验证与分布评测层层递进，统计报告规范（3 种子配对层次自助法 95% CI）。
- 价值: ⭐⭐⭐⭐☆ 对分子自回归模型及更广泛的结构化序列建模提供了简洁、可复用、推理无开销的对齐范式，但目前仅在小型 GPT-2 上验证，大模型扩展性待检验。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] SIGMA: Structure-Invariant Generative Molecular Alignment for Chemical Language Models via Autoregressive Contrastive Learning](../../ICML2026/computational_biology/sigma_structure-invariant_generative_molecular_alignment_for_chemical_language_m.md)
- [\[NeurIPS 2025\] ConfRover: Simultaneous Modeling of Protein Conformation and Dynamics via Autoregression](../../NeurIPS2025/computational_biology/confrover_simultaneous_modeling_of_protein_conformation_and_dynamics_via_autoreg.md)
- [\[CVPR 2025\] Semantic and Expressive Variation in Image Captions Across Languages](../../CVPR2025/computational_biology/semantic_and_expressive_variations_in_image_captions_across_languages.md)
- [\[ICLR 2027\] SupraTITO: Transferable Generative Molecular Dynamics for Supramolecular Systems](supratito_transferable_generative_molecular_dynamics_for_supramolecular_systems.md)
- [\[ICLR 2027\] GEMS: MOLECULAR STRUCTURE ELUCIDATION AS LEARNED SEARCH OVER ISOMER GRAPHS](gems_molecular_structure_elucidation_as_learned_search_over_isomer_graphs.md)

</div>

<!-- RELATED:END -->
