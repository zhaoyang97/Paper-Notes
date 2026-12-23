---
title: >-
  [论文解读] ExpertMuon-Compass: Alignment-Guided Step Sizes for Mixture-of-Experts Training
description: >-
  [ICLR 2027][优化/理论][混合专家模型] 本文提出 ExpertMuon-Compass（简称 Compass），在保持 Muon 正交化更新方向和单一动量缓冲区不变的前提下，利用每个专家正交化更新与当前梯度的矩阵级和行级余弦对齐度计算两个标量步长因子，在常规 MoE 预训练上追平或优于 Muon/NorMuon，并在语言分块等专家数据分布随训练变化的场景下显著降低测试损失。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "混合专家模型"
  - "Muon 优化器"
  - "对齐引导步长"
  - "矩阵正交化"
  - "分布偏移"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/expertmuon-compass_alignment-guided_step_sizes_for_mixture-of-experts_training/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/expertmuon-compass_alignment-guided_step_sizes_for_mixture-of-experts_training/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# ExpertMuon-Compass: Alignment-Guided Step Sizes for Mixture-of-Experts Training

**会议**: ICLR 2027  
**arXiv**: [2610.04140](https://arxiv.org/abs/2610.04140)  
**OpenReview**: [https://openreview.net/forum?id=TZhaKP3ihm](https://openreview.net/forum?id=TZhaKP3ihm)  
**领域**: 优化/理论  
**关键词**: 混合专家模型, Muon 优化器, 对齐引导步长, 矩阵正交化, 分布偏移  
**网页版**: [https://papernotes.org/ICLR2027/optimization/expertmuon-compass_alignment-guided_step_sizes_for_mixture-of-experts_training/](https://papernotes.org/ICLR2027/optimization/expertmuon-compass_alignment-guided_step_sizes_for_mixture-of-experts_training/)  

## 一句话总结
本文提出 ExpertMuon-Compass（简称 Compass），在保持 Muon 正交化更新方向和单一动量缓冲区不变的前提下，利用每个专家正交化更新与当前梯度的矩阵级和行级余弦对齐度计算两个标量步长因子，在常规 MoE 预训练上追平或优于 Muon/NorMuon，并在语言分块等专家数据分布随训练变化的场景下显著降低测试损失。

## 研究背景与动机
混合专家（MoE）语言模型通过路由器为每个 token 仅激活少量专家来扩展参数规模。由于每个专家只从被路由给它的 token 获得梯度，专家实际见到的数据子集不仅彼此不同，而且会在训练过程中随路由漂移或语料切换而持续变化。近年来，Muon 等矩阵优化器被广泛用于大规模 MoE 预训练（如 Moonlight），它通过 Newton-Schulz 迭代对动量矩阵进行近似正交化，使得更新矩阵具有近乎固定的范数。

然而，在共享学习率下，这种固定范数的正交化更新会带来一个隐蔽问题：同层中形状相同的各个专家矩阵在每一步都会迈出几乎一样大的步长，哪怕某个专家的动量仍停留在旧数据分布上、其正交化更新方向与当前梯度几乎不对齐。现有的 MoE 训练改进大多集中在路由器侧（例如辅助损失或无辅助损失的路由器偏置更新来维持负载均衡），或仅根据专家被激活的频率缩放步长（如 Excitation），都没有考虑专家更新与当前梯度的一致性；而直接按坐标或按行掩码/重加权（如 Cautious 优化器、Magma 或逐行缩放）又会破坏 Muon 精心构造的正交化更新方向。

因此，本文从正交化更新本身出发，在不增加额外动量缓冲区、不改变 Muon 更新方向的前提下，让每个专家的步长由其对齐程度决定。**核心 idea：为每个专家矩阵引入两个基于正交化更新与当前梯度余弦相似度的标量缩放因子——跨同层专家比较的「族因子」与汇总矩阵内部行级对齐的「标量半径」——共同调制步长并保持 Muon 原方向不变。**

## 方法详解

### 整体框架
Compass 将同一 Transformer 层中所有专家的对应投影矩阵归为一个「族（family）」（例如该层所有专家的第一层线性投影构成一个族）。在每个训练步，嵌入层、未绑定的输出头、偏置和归一化参数继续使用 AdamW 更新，注意力与路由器矩阵采用常规 Muon 更新（可配重球动量或 Nesterov 动量，分别记为 N/H 与 N/N），而每个专家族先通过 5 步 Newton-Schulz 迭代得到正交化方向，再基于该方向与当前裁剪梯度的对齐度并行计算「族因子」和「标量半径」，最后将两者相乘得到标量步长倍率作用到 Muon 更新上（亦可直接叠加到 NorMuon 更新上）。未收到任何 token 的专家会被排除在族均值之外并保持权重与动量不变。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["同层专家族权重与裁剪梯度<br/>零 token 专家跳过更新"] --> B["Nesterov 动量与<br/>5 步 Newton-Schulz 正交化"]
    B --> C["族因子<br/>跨专家矩阵余弦对齐与截断归一化"]
    B --> D["标量半径<br/>行级余弦对齐与学习率退火聚合"]
    C --> E["保持方向的标量步长缩放<br/>与解耦权重衰减更新"]
    D --> E
```

### 关键设计

**1. 族因子：用同层跨专家相对对齐度重分配步长**

当训练数据分布变化或路由切换时，同一层里不同专家的动量滞后程度差异很大：有的专家更新与当前梯度高度一致，有的则几乎正交甚至反向。如果给所有专家施加相同步长，不对齐的专家会沿过时方向走得太远。为此，Compass 在未乘形状因子的正交化方向 $O_e$ 与当前裁剪梯度 $G_e$ 之间计算整矩阵的 Frobenius 余弦相似度，取正部并加上极小平滑项得到专家对齐分 $a_e = [\cos(O_e, G_e)]_+ + \epsilon_{\text{score}}$。接着将每个专家的得分除以同层族均值 $\bar{a}$ 并在 $1$ 处截断，最后再除以截断后得分的族均值得到族因子：

$$u_e = \frac{a_e}{\bar{a}}, \qquad v_e = \min(1, u_e), \qquad c_e = \frac{v_e}{\bar{v}}$$

两次归一化配一次上界截断是这套设计的精髓。截断把所有高于平均对齐度的专家统一压到相同的初始权重 $1$，防止个别异常高对齐的专家垄断步长预算（附录 F 的消融表明，去掉截断在宽度 2,560 时会导致部分种子严重退化）；而二次归一化保证整族的族因子均值严格为 $1$，既保留了全局学习率尺度，又让低于平均对齐度的专家缩小步长、对齐良好的专家略微放大步长（$c_e$ 可以大于 $1$）。若某专家更新与梯度呈负余弦，其得分退化为 $\epsilon_{\text{score}}$，步长几乎归零。

**2. 标量半径：汇总行级对齐度而不破坏 Muon 更新方向**

即便一个专家矩阵整体对齐度尚可，其内部不同输出通道（矩阵的各行）所受梯度仍可能存在局部冲突。如果像常规逐行缩放那样直接用行权重乘以每一行（$\operatorname{diag}(h_e) O_e$），就会改变矩阵的奇异向量与奇异值比例，破坏 Muon 正交化带来的几何特性。Compass 改为对每一行 $r$ 单独计算正部余弦分 $b_{er} = [\cos(O_{er}, G_{er})]_+ + \epsilon_{\text{score}}$，按行均值 $\bar{b}_e$ 归一化并在 $1$ 处截断得 $q_{er} = \min(1, b_{er}/\bar{b}_e)$，再随当前余弦学习率比例 $\lambda_t = \eta_t / \eta_{\max}$ 向 $1$ 线性插值得到行因子 $h_{er} = 1 + \lambda_t (q_{er} - 1)$。最后，Compass 不直接缩放各行，而是取「行加权后矩阵」与原正交化矩阵的 Frobenius 范数之比作为单一标量半径：

$$\alpha_e = \sqrt{\frac{\sum_r h_{er}^2 \|O_{er}\|_2^2}{\|O_e\|_F^2}}, \qquad V_e = c_e \alpha_e s O_e$$

这样得到的 $\alpha_e \in [0, 1]$ 使得 $\|\alpha_e O_e\|_F = \|\operatorname{diag}(h_e) O_e\|_F$，既吸收了行级对齐变差时应当缩短步长的信号，又严格保持了 $O_e$ 的奇异向量和奇异值比值不变。同时，引入 $\lambda_t$ 退火让行级收缩在训练早期（梯度与路由剧烈变化时）最活跃，并在训练末期平滑回到 $1$。整个 Compass 更新只需要若干内积与行范数计算，无需新增动量状态，实测仅增加 3.8%–6.6% 的端到端训练时间。

**3. 扰动上界保证：对齐分除均值不会引发数值放大**

由于族因子与标量半径都把对齐分除以均值（族均值 $\mu = \bar{a}\bar{v}$ 与行均值 $\nu_e = \bar{b}_e$），一个自然担忧是：当批次梯度变化导致少数专家或少数行得分接近零时，除法会不会剧烈放大更新误差？作者在 Theorem 1 中给出了精确的单步扰动上界：对同一族的 $E$ 个专家，若两套正交化方向、专家得分与行得分的最大偏差分别为 $\delta_O, \delta_a, \delta_b$，且方向最大范数为 $R$，最小族/行分母均值为 $A, B > 0$，则平均更新偏差满足：

$$\frac{1}{E}\sum_{e} \|V_e - \widetilde{V}_e\|_F \le s\left(3\delta_O + \frac{2R\delta_a}{A} + \frac{2\lambda R\delta_b}{B}\right)$$

该界说明，稳定性由均值分母 $A, B$ 而非单个最小得分决定，因此少数得分趋零的专家或行对敏感度影响极小；而且行级扰动项正比于 $\lambda$，在训练末期自然消失。作者在附录 G 还结合 5 步 Newton-Schulz 多项式的 Lipschitz 常数（$4.25^5$），将梯度扰动完整传递到了最终更新误差上。

### 损失函数 / 训练策略
所有从零预训练的 MoE 模型均采用 6 层 pre-norm 解码器 Transformer、GELU 专家与 top-2 路由，并采用无辅助损失的路由器偏置更新（$\xi_e \leftarrow \xi_e + 0.02 \operatorname{sign}(1/E - \ell_e)$）维持负载均衡。全局梯度裁剪范数为 $1$，Muon 动量 $\beta=0.95$，形状缩放因子 $s = 0.2\sqrt{\max(m, n)}$，学习率使用无 warmup 的余弦退火，全流程保持 FP32 以排除混合精度误差干扰。嵌入层、输出头、偏置和归一化层使用 AdamW（峰值学习率 $0.003$，$(\beta_1,\beta_2)=(0.9,0.95)$，权重衰减 $0.01$）。长程训练中发现 NorMuon 默认步级权重衰减（$\eta_t \omega = 1.6\times 10^{-4}\lambda_t$）比默认 Muon 大 6.4–7.1 倍，因此主实验专门对齐了步级权重衰减并测试了 $2\times$ 衰减配置。

## 实验关键数据

### 主实验
在 FineWeb-Edu 预训练中，Compass（N/N）在 8.2M tokens 短程训练的两个宽度上均追平或优于全部基线，在 65.5M tokens 长程训练且对齐步级权重衰减后取得最低验证损失（表 1 与表 2）；将其直接叠加到 NorMuon 更新上，在 65.5M tokens 显著优于 NorMuon（14/16 种子胜出），在 262M 和 1.05B tokens 上保持持平或略优。在更能检验分布偏移的 FineWeb2 八语言 64 专家实验（16.4M tokens）中，随机打乱顺序下各方法差距在 0.005 nats 以内，而在 100 步单语分块顺序下，Compass 与 Compass-on-NorMuon 在全部 8 种语言上均显著击败对应基线。

| 实验设置 | 方法 | 指标（验证/测试损失，nats，越低越好） | 相对核心基线差值 $\Delta$ | 胜出种子数 |
|---|---|---|---|---|
| FineWeb-Edu 8.2M, 宽度 1024 | Compass (N/N) | **5.44908 ± 0.00768** | -0.00303 vs NorMuon (5.45211) | 6/8 ($p=0.016$) |
| FineWeb-Edu 8.2M, 宽度 1024 | Compass (N/H) | 5.45397 ± 0.00710 | -0.01479 vs Heavy-ball Muon (5.46876) | 8/8 |
| FineWeb-Edu 8.2M, 宽度 2048 | Compass (N/N) | 5.32340 ± 0.01162 | -0.00286 vs NorMuon (5.32626) | 5/8 |
| FineWeb-Edu 65.5M, $1\times$ 衰减 | Compass (N/N) | 4.29974（16 种子） | -0.00587 vs NorMuon (4.30562) | 13/16 ($p=0.012$) |
| FineWeb-Edu 65.5M, $1\times$ 衰减 | Compass on NorMuon | 4.30110（16 种子） | -0.00452 vs NorMuon (4.30562) | 14/16 |
| FineWeb-Edu 65.5M, $2\times$ 衰减 | Compass (N/N) | **4.28522 ± 0.00449**（8 种子） | -0.00790 vs NorMuon $2\times$ (4.29312) | 22/32（扩展 32 种子） |
| FineWeb-Edu 262M, $1\times$ 衰减 | Compass on NorMuon | 3.70774（8 种子） | -0.00019 vs NorMuon (3.70793) | 3/8（基本持平） |
| FineWeb-Edu 1.05B, $1\times$ 衰减 | Compass on NorMuon | 3.52745（4 种子） | -0.00882 vs NorMuon (3.53628) | 2/4（基本持平） |
| FineWeb2 八语言分块（16.4M） | Compass (N/H) | 5.46396 ± 0.04741 | -0.02271 vs Nesterov Muon (5.48667) | 14/16（含复现，$p=0.0012$) |
| FineWeb2 八语言分块（16.4M） | Compass on NorMuon | **5.44608 ± 0.04932** | -0.02345 vs NorMuon (5.46953) | 13/16（含复现，$p=0.0005$) |

此外，在 65.5M 模型上的 WikiText-2 零样本测试中，Compass (N/N, $2\times$ 衰减) 达到 5.8031 nats，较 NorMuon（5.8705）降低 0.0674 nats（7/8 种子胜出）；在开源 8B 模型 JetMoE-8B 的 8.2M tokens 继续预训练中，Compass 将 FineWeb-Edu 验证损失从 2.1575 降至 2.1148（学习率减半后进一步降至 2.0753）。

### 消融实验
下表汇总了 FineWeb-Edu 8.2M tokens（宽度 1,024 / 2,048，N/H 配置，8 种子）的组件消融，以及附录 F（宽度 1,024，重球动量，8 种子）对对齐分定义的对照验证。

| 配置 | 宽度 1,024 验证损失（nats） | 宽度 2,048 验证损失（nats） | 说明 |
|---|---|---|---|
| Compass (N/H) 完整版 | **5.45397 ± 0.00710** | 5.32207 ± 0.01184 | 族因子 + 标量半径 |
| 仅专家 Nesterov（$c=\alpha=1$） | 5.46000 ± 0.00322 | 5.32783 ± 0.01330 | 去掉两个对齐因子，1024 上 8/8 种子变差（$p=0.024$） |
| 固定专家倍率（均值 $c\alpha$ 常数） | 5.46146 ± 0.00635 | 5.32505 ± 0.01347 | 证明收益来自动态对齐差异，而非缩小平均步长（1024 上 8/8 种子劣于 Compass） |
| 仅族因子（$\alpha=1$） | 5.45695 ± 0.00797 | 5.32358 ± 0.01078 | 1024 上 8/8 种子劣于完整版，说明行级半径有效 |
| 仅标量半径（$c=1$） | 5.45528 ± 0.00548 | **5.32186 ± 0.01198** | 宽度 2,048 上与完整版接近，1024 上略差 |
| 随机置换族因子（附录 F 对照） | 相对基线仅 -0.00066 | — | 打乱专家间对应关系后增益几乎完全消失（原族因子为 -0.00753） |
| 取倒数得分 $1/a_e$ / $1/b_{er}$（附录 F） | +0.01812 / +0.45838 | — | 反向给不对齐专家放大步长会导致损失大幅恶化 |
| 去掉族因子均值归一（附录 F） | +0.19909 | — | 失去均值 1 约束后步长严重失调，8/8 种子大败 |

### 关键发现
- **数据分布偏移时收益最显著**：在随机打乱的多语言语料上，Compass 与 Nesterov Muon / NorMuon 几乎无差别；一旦切换为 100 步单语分块，Compass 在语言刚切换后的第 25 步显著拉大专家倍率 $c\alpha$ 的离散度（标准差 0.145 vs 块后期 0.136，最小值 0.26 vs 0.30），精准压低动量滞后专家的步长，在全部 8 种语言上一致降损。
- **不破坏负载均衡，且让路由决策更果断**：在 65.5M tokens 的 165 次运行中，所有方法的 MaxVio 均从 ~0.2 降至 ~0.05 且无专家死亡、无 loss spike；同时 Compass 使路由器 softmax 熵显著降低（Muon 侧 0.957 vs 1.020 nats，$p<10^{-15}$；NorMuon 侧 0.786 vs 0.843 nats，$p<10^{-12}$），且这一更低路由熵在 262M 和 1.05B tokens 上依然保持。
- **步级权重衰减与全矩阵 Nesterov 对长程对比至关重要**：长程训练中，如果仅给专家用 Nesterov 而注意力/路由用重球动量（N/H），会落后于全 Nesterov（N/N）；此外 NorMuon 因其更高学习率隐含了 6–7 倍的步级权重衰减，公平对比必须匹配 $\eta_t \omega$。
- **截断与均值归一化缺一不可**：附录 F 表明，未截断的族因子在 2,560 宽度上会出现个别种子暴涨（+0.068 与 +0.109 nats），加上截断即可消除；随机置换因子则几乎抹平全部收益，排除了“隐式噪声正则”的替代解释。

## 亮点与洞察
- **把行级对齐压缩成「标量半径」来保方向**：直接按行缩放会扭曲 Muon 经过 Newton-Schulz 迭代得到的近似正交方向，而用 $\|\operatorname{diag}(h_e) O_e\|_F / \|O_e\|_F$ 把行级对齐汇总为一个标量，既保留了细粒度冲突检测，又严守正交化矩阵的奇异向量与奇异值结构，是全文最巧妙的几何设计。
- **跨专家「族内归一化 + 上界截断」设计干净且免调参**：将同层同位置投影归为一个族，先把高于均值的专家截断在 1 再做均值 1 归一化，天然适配任意专家数量（8 专家到 64 专家），不改变整体学习率量级，且几乎不引入额外超参。
- **极低开销的可插拔增强**：仅依赖正交化更新与当前梯度的内积和行范数，不增加额外显存状态，端到端耗时仅增加 3.8%–6.6%，可以直接即插即用到 Muon 和 NorMuon 上。
- **方法可迁移至持续预训练与动态数据配比场景**：既然 Compass 在专家输入分布发生切换时收益最大，这一“族内对齐比较 + 保方向标量半径”思路可直接迁移到多阶段课程学习、领域持续预训练、多任务 MoE 微调乃至 LoRA-MoE 训练中。

## 局限与展望
- **长程 i.i.d. 预训练下优势收窄**：在 262M 和 1.05B tokens 的随机打乱 FineWeb-Edu 预训练中，Compass 叠加到 NorMuon 上与原 NorMuon 损失非常接近（差距在置信区间内），说明在平稳分布的充分长程训练中对齐失配本就不如非平稳场景剧烈。
- **模型规模与数值精度仍偏受限**：主实验多为 6 层 330M–1.1B 参数、FP32 全精度训练（JetMoE-8B 也仅跑了 8.2M tokens 且未放同预算基线对比），在 BF16/FP8 混合精度与百亿级以上超大 MoE 集群通信下的数值稳定性和收益有待进一步验证。
- **路由熵下降的下游机制尚未完全剖析**：论文发现 Compass 在同等负载均衡下显著降低了路由熵，但未进一步定量分析这种更果断的路由是否对应更强的专家领域专化（如特定语言或学科绑定）及下游评测基准增益。
- **改进方向**：可在 BF16/FP8 分布式专家并行（EP）下验证族内通信开销（仅需 AllReduce 每专家 1 个标量，通信量极小），并探索在多阶段课程预训练（如代码/数学退火阶段）中与动态学习率调度协同。

## 相关工作与启发
- **vs Muon (Jordan et al., 2024) / Moonlight (Liu et al., 2025)**: Muon 通过 Newton-Schulz 正交化动量并给所有专家共享统一学习率；Compass 在其之上完全保留更新方向与单一动量缓冲，仅按每个专家的对齐程度动态调节标量步长，在分布偏移下优势明显。
- **vs NorMuon (Li et al., 2025)**: NorMuon 通过逐行二阶矩归一化改进 Muon；Compass 与之正交互补，可以直接套在 NorMuon 的专家更新上，在 65.5M tokens 和语言分块场景下进一步降损。
- **vs Excitation (Shaier, 2026)**: Excitation 根据专家被激活的频次（utilization）缩放更新，忽视梯度方向一致性；Compass 根据更新与当前梯度的余弦对齐度缩放，在 8.2M tokens 两个宽度上均以 8/8 种子显著胜出。
- **vs Cautious Optimizers (Liang et al., 2026) / Magma (Joo et al., 2026)**: 二者利用更新与梯度的对齐度对坐标或块做掩码，会改变更新方向；Compass 将对齐信息折叠为两个标量因子，严格保持 Muon 的正交化方向，且在 MoE 预训练中远优于基于 AdamW 的 Magma。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 问题切入精准，用「族因子 + 保方向标量半径」在不破坏 Muon 正交几何的前提下解决 MoE 专家对齐失配，设计简洁优雅。
- 实验充分度: ⭐⭐⭐⭐☆ 多预算（8.2M–1.05B）、多宽度、8–46 种子配对检验、步级权重衰减对齐、语言分块对照与详尽消融非常扎实，唯独大规模 BF16 训练与下游任务评测尚缺。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑清晰、统计报告严谨、附录给出了完整的数值操作顺序与扰动上界证明，坦诚呈现了长程 i.i.d. 收益收窄的边界。
- 价值: ⭐⭐⭐⭐☆ 4%–7% 极低开销即可即插即用到 Muon/NorMuon，对持续预训练、多语言分块与动态课程 MoE 训练具有直接工程参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] On Minimax Estimation of Parameters in Softmax-Contaminated Mixture of Experts](../../NeurIPS2025/optimization/on_minimax_estimation_of_parameters_in_softmax-contaminated_mixture_of_experts.md)
- [\[ICLR 2026\] Predictive Differential Training Guided by Training Dynamics](../../ICLR2026/optimization/predictive_differential_training_guided_by_training_dynamics.md)
- [\[ICML 2026\] Flatland: The Adventures of Gradient Descent with Large Step Sizes](../../ICML2026/optimization/flatland_the_adventures_of_gradient_descent_with_large_step_sizes.md)
- [\[NeurIPS 2025\] FlyLoRA: Boosting Task Decoupling and Parameter Efficiency via Implicit Rank-Wise Mixture-of-Experts](../../NeurIPS2025/optimization/flylora_boosting_task_decoupling_and_parameter_efficiency_via_implicit_rank-wise.md)
- [\[ICLR 2027\] Moment-Accurate Gaussian Mixtures for Constant-Step Stochastic Approximation](moment-accurate_gaussian_mixtures_for_constant-step_stochastic_approximation.md)

</div>

<!-- RELATED:END -->
