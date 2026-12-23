---
title: >-
  [论文解读] Kalman Delta Networks: Uncertainty-aware Associative Memory
description: >-
  [ICLR 2027][LLM效率][线性注意力] 本文提出 Kalman Delta Networks（KDN），将线性注意力的关联记忆建模为线性高斯状态空间模型，通过可并行扫描的对角与各向同性卡尔曼滤波显式追踪记忆不确定性以自适应调节写入增益，在 750M 和 1.3B 预训练规模下全面超越 KDA、GDN-2 与 Mamba-3 等循环基线。
tags:
  - "ICLR 2027"
  - "LLM效率"
  - "线性注意力"
  - "状态空间模型"
  - "卡尔曼滤波"
  - "关联记忆"
  - "不确定性估计"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_efficiency/kalman_delta_networks_uncertainty-aware_associative_memory/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_efficiency/kalman_delta_networks_uncertainty-aware_associative_memory/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Kalman Delta Networks: Uncertainty-aware Associative Memory

**会议**: ICLR 2027  
**arXiv**: [2609.07816](https://arxiv.org/abs/2609.07816)  
**代码**: [https://github.com/ngocbh/kalman-delta-networks](https://github.com/ngocbh/kalman-delta-networks)  
**领域**: LLM效率  
**关键词**: 线性注意力, 状态空间模型, 卡尔曼滤波, 关联记忆, 不确定性估计  
**网页版**: [https://papernotes.org/ICLR2027/llm_efficiency/kalman_delta_networks_uncertainty-aware_associative_memory/](https://papernotes.org/ICLR2027/llm_efficiency/kalman_delta_networks_uncertainty-aware_associative_memory/)  

## 一句话总结
本文提出 Kalman Delta Networks（KDN），将线性注意力的关联记忆建模为线性高斯状态空间模型，通过可并行扫描的对角与各向同性卡尔曼滤波显式追踪记忆不确定性以自适应调节写入增益，在 750M 和 1.3B 预训练规模下全面超越 KDA、GDN-2 与 Mamba-3 等循环基线。

## 研究背景与动机
线性注意力通过将前缀历史压缩进固定大小的循环状态矩阵，实现了常数显存解码与线性时间长上下文推理，但也把注意力变成了高风险的在线记忆管理问题。DeltaNet、Gated DeltaNet（GDN）和 KDA 等 Delta 规则混合器（delta-rule mixers）通过在状态转移之后仅写入键值预测残差，使记忆编辑比纯加法线性注意力更具选择性；它们的状态转移常从状态空间动力学视角理解，而残差写入则常被视作快速权重记忆上的一步在线梯度下降。然而，这些模型都直接根据当前 token 表示预测写入强度 $\beta_t$，并未显式追踪已存储关联的不确定性。

这种设计遗漏了一个根本矛盾：同一个较大的预测残差，可能意味着某条尚不确定的旧关联需要被迅速修正，也可能只是噪声观测试图覆盖一条已被反复证实的可靠记忆。如果只看当前 token 而不知道键空间中哪些方向置信度高、哪些方向已因话题漂移而过时，模型就无法在「吸收新证据」与「保护已有关联」之间做出有依据的权衡。另一方面，虽然经典卡尔曼滤波在线性高斯假设下能最优地联合传播均值与协方差，但其精确更新需要为每个注意力头维护稠密的 $d_k \times d_k$ 协方差矩阵并执行串行的 Riccati 递推，与现代硬件上的分块并行线性注意力扫描不兼容。

本文从状态空间滤波的统一视角切入，将循环关联记忆视为对潜在非平稳键值映射的在线估计，并证明现有 Delta 规则模型正是省略协方差递推、改用 token 预测各向同性代理的固定增益特例。**核心 idea：利用在线反向 KL 变分投影将精确卡尔曼后验压缩为对角或各向同性不确定性状态，配合防止过度覆写的信息缩放因子与两阶段分块并行扫描，构建兼具不确定性感知与硬件高效性的 Kalman Delta Networks（Diagonal KDN 与 Isotropic KDN）。**

## 方法详解

### 整体框架
KDN 以 KDA 为基础架构，保留其通道级状态转移与分块记忆结构，但用 token 预测的过程噪声与观测噪声取代原先独立的写入门控 $\beta_t$。在每个注意力头中，模型首先将循环记忆形式化为线性高斯状态空间系统，然后根据变体选择对角（每键通道一个标量，$O(d_k)$ 状态）或各向同性（每头一个标量，$O(1)$ 状态）在线变分滤波来传播不确定性，并借助信息缩放因子校准写入后的精度增量以抑制未来覆写。训练和预填充阶段通过两阶段分块并行扫描完成：第一阶段用 Möbius 结合扫描并行算出所有时间步的卡尔曼增益，第二阶段复用紧致 WY 分块核在张量核心上并行更新记忆状态并输出查询结果。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入序列投影<br/>(q, k, v, 衰减 α, 过程噪声 ω, 观测噪声 r)"] --> B["线性高斯状态空间建模<br/>将记忆与观测统一为预测-残差滤波"]
    B --> C["在线变分投影<br/>反向 KL 投影至对角 O(d_k) 或各向同性 O(1) 协方差"]
    C --> D["信息缩放防覆写<br/>以 μ 缩放精度增量，抑制共享通道后续覆写"]
    D --> E["两阶段分块并行扫描<br/>Möbius 增益扫描 → 紧致 WY 记忆扫描"]
    E --> F["输出读取<br/>o_t = S_t^T q_t"]
```

### 关键设计

**1. 线性高斯状态空间建模：统一状态转移与残差写入并引入不确定性**

现有 Delta 规则模型把遗忘衰减看作状态空间动力学、把残差写入看作在线优化，且缺少衡量记忆置信度的状态变量。本文假设存在一个随时间演化的潜在键值映射 $\widetilde{\boldsymbol{S}}_t \in \mathbb{R}^{d_k \times d_v}$，它在相邻 token 之间按线性转移 $\boldsymbol{D}_t$ 保留或衰减，同时叠加列独立高斯过程噪声（协方差 $\boldsymbol{\Omega}_t$）来刻画确定性衰减无法捕捉的语义漂移；而当前 token 的键 $\boldsymbol{k}_t$ 与值 $\boldsymbol{v}_t$ 则构成对该映射的一次带噪线性观测，观测噪声方差为 $r_t$，反映当前值向量中有多少属于局部语境噪声而非稳定事实。

在这一线性高斯模型下，卡尔曼滤波给出的最优递归估计自然保持「先转移预测、再按残差校正」的形式，但写入方向和强度由预测协方差 $\widehat{\boldsymbol{P}}_t$ 与观测噪声 $r_t$ 共同决定：

$$\widehat{\boldsymbol{P}}_t = \boldsymbol{D}_t \boldsymbol{P}_{t-1} \boldsymbol{D}_t^\intercal + \boldsymbol{\Omega}_t, \qquad \boldsymbol{\kappa}_t = \frac{\widehat{\boldsymbol{P}}_t \boldsymbol{k}_t}{r_t + \boldsymbol{k}_t^\intercal \widehat{\boldsymbol{P}}_t \boldsymbol{k}_t}, \qquad \boldsymbol{S}_t = \widehat{\boldsymbol{S}}_t + \boldsymbol{\kappa}_t \big(\boldsymbol{v}_t - \widehat{\boldsymbol{S}}_t^\intercal \boldsymbol{k}_t\big)^\intercal$$

当某键方向不确定性大且观测可靠（$r_t$ 小）时，卡尔曼增益 $\boldsymbol{\kappa}_t$ 放大以快速吸收新证据；当该方向已被多次确认（协方差小）时，增益自动收缩以保护已有记忆。若放弃协方差递推并用 token 预测的各向同性标量 $\widehat{b}_t \boldsymbol{I}$ 替代 $\widehat{\boldsymbol{P}}_t$，则 $\boldsymbol{\kappa}_t$ 退化为 $\beta_t \boldsymbol{k}_t$，而 $\boldsymbol{D}_t$ 取 $\boldsymbol{I}$、$\alpha_t \boldsymbol{I}$ 或 $\operatorname{diag}(\boldsymbol{\alpha}_t)$ 时恰好分别还原出 DeltaNet、Gated DeltaNet 与 KDA。

**2. 在线变分投影：将稠密 Riccati 协方差压缩为对角或各向同性状态**

精确卡尔曼滤波的后验协方差 $\boldsymbol{P}_t^\star = (\widehat{\boldsymbol{P}}_t^{-1} + \boldsymbol{k}_t \boldsymbol{k}_t^\intercal / r_t)^{-1}$ 在单步更新后即变为稠密 $d_k \times d_k$ 矩阵，导致显存开销大且无法并行扫描。Diagonal KDN 将先验协方差、状态转移和过程噪声都限制为对角矩阵，此时预测步骤天然保持对角性（$\widehat{\boldsymbol{p}}_t = \boldsymbol{\alpha}_t^2 \odot \boldsymbol{p}_{t-1} + \boldsymbol{\omega}_t$），并能直接算出基于该对角先验的精确增益 $\boldsymbol{\kappa}_t$；随后通过最小化反向 KL 散度将稠密后验投影回均场对角高斯族。作者证明该投影具有唯一闭式解：它严格保留精确的一步后验均值 $\boldsymbol{S}_t = \boldsymbol{S}_t^\star$，并将各通道方差更新为坐标独立的调和收缩形式：

$$p_{t,i} = \left(\widehat{p}_{t,i}^{-1} + \frac{k_{t,i}^2}{r_t}\right)^{-1} = \frac{\widehat{p}_{t,i}}{1 + u_{t,i}\widehat{p}_{t,i}}, \qquad u_{t,i} = \frac{k_{t,i}^2}{r_t}$$

为了进一步压缩辅助状态并贴近 KDA 的标量门控开销，Isotropic KDN 将协方差压缩为每头单个标量 $\boldsymbol{P}_t = b_t \boldsymbol{I}$：在预测后通过 Frobenius 迹投影取通道衰减平方均值 $a_t = \frac{1}{d_k}\sum_i \alpha_{t,i}^2$ 得到 $\widehat{b}_t = a_t b_{t-1} + \omega_t$ 和标量写入强度 $\beta_t = \widehat{b}_t / (r_t + \widehat{b}_t \|\boldsymbol{k}_t\|_2^2)$，在观测更新后再用反向 KL 投影把后验特征值的调和均值作为下一时刻的 $b_t$。由此，Diagonal KDN 与 Isotropic KDN 每头分别仅需 $O(d_k)$ 与 $O(1)$ 额外状态。

**3. 信息缩放防覆写：修正对角投影导致的通道稀释与过度写入**

对角变分投影丢弃了键通道之间的非对角相关性，从而会高估已观测键方向上的残余不确定性。具体而言，若归一化键向量均匀分布在 $m$ 个激活通道上（$k_i^2 = 1/m$），精确后验沿该键方向的方差为 $rp/(r+p)$，而对角投影保留的方向方差高达 $mrp/(mr+p)$。这使有效写入强度 $\beta_t^{\mathrm{eff}} = \boldsymbol{k}_t^\intercal \boldsymbol{\kappa}_t$ 在重复或相似键到来时仍接近 1，导致新观测反复覆写旧记忆（实测 $\mu=1$ 时 750M 训练后平均 $\beta^{\mathrm{eff}}$ 高达 0.943）。

为此，本文引入常数信息缩放因子 $\mu > 0$，将后验精度增量调整为 $\boldsymbol{u}_t = (\mu / r_t)\boldsymbol{k}_t \odot \boldsymbol{k}_t$。由于当前增益 $\boldsymbol{\kappa}_t$ 在更新 $\boldsymbol{p}_t$ 之前由 $\widehat{\boldsymbol{p}}_t$ 算得，增大 $\mu$ 对当前步的写入强度和记忆更新零影响（$\partial \boldsymbol{\kappa}_t / \partial \mu_t = \boldsymbol{0}$），但会单调压低未来在共享通道上的有效写入（$\partial \beta_{t+1}^{\mathrm{eff}} / \partial \mu_t \le 0$）。对于满支集稠密归一化键，取 $\mu = d_k$ 恰好抵消 $1/d_k$ 的信息稀释，使训练后的平均 $\beta^{\mathrm{eff}}$ 降至 0.826，同时显著提升检索与语言建模表现。

**4. 两阶段分块并行扫描：Möbius 增益扫描与紧致 WY 记忆扫描**

对角与各向同性方差递推均为分式线性（Möbius）变换，通过齐次坐标 $p_{t,i} = n_{t,i}/d_{t,i}$ 可等价写为 $2\times 2$ 矩阵乘法：

$$\begin{bmatrix} n_{t,i} \\ d_{t,i} \end{bmatrix} = \begin{bmatrix} \alpha_{t,i}^2 & \omega_{t,i} \\ u_{t,i}\alpha_{t,i}^2 & 1 + u_{t,i}\omega_{t,i} \end{bmatrix} \begin{bmatrix} n_{t-1,i} \\ d_{t-1,i} \end{bmatrix}$$

这使不确定性传播天然支持对数并行深度的结合扫描。工程实现将计算拆为两阶段：第一阶段以块长 $C_g=256$ 对 $2\times 2$ 矩阵做块内归约、块间前缀传递与并行重放，并在每次乘法后按最大元素做 fp32 归一化以防 $\omega_{t,i}$ 极小时溢出，从而一次性产出所有 $\boldsymbol{\kappa}_t$；第二阶段在 $\boldsymbol{\kappa}_t$ 已知后，记忆更新退化为以 $\boldsymbol{\kappa}_t$ 为写方向、$\boldsymbol{k}_t$ 为擦除方向的双键非对称 Delta 规则，直接采用与 KDA/GDN-2 同结构的紧致 WY 分块核（$C_m \in \{32, 64\}$）在张量核心上以 bf16 高效执行。

### 损失函数 / 训练策略
所有模型均在 FineWeb-Edu 上从零进行标准自回归交叉熵预训练，并在两个规模下严格对齐非嵌入参数量（差异 $\le 0.03\%$）与循环状态容量：750M 参数训练 50B tokens（16 层，$d_{\mathrm{model}}=2048$，16 头，每头维度 128），1.3B 参数训练 100B tokens（18 层，$d_{\mathrm{model}}=2304$，18 头，每头维度 128）。1.3B 混合架构交替堆叠 9 层循环混合器与 9 层窗口为 2K 的滑动窗口注意力（SWA）。优化器采用 AdamW，峰值学习率 $4\times 10^{-4}$，$\beta=(0.9, 0.95)$，权重衰减 0.1，梯度裁剪 1.0，1% 预热余弦退火，全局 batch 为 0.5M tokens，训练序列长度 4K。KDN 设观测噪声下界 $r_{\min}=0.01$，对角变体将过程噪声投影矩阵初始化为零以保持初始各向同性，为每个头学习标量初始协方差 $c_{0,h}>0$，主实验统一固定 $\mu = d_k$。

## 实验关键数据

### 主实验
下表汇总了 FineWeb-Edu 预训练模型在语言建模困惑度（WikiText、LAMBADA）、六项零样本常识推理均值（LAMBADA、PIQA、HellaSwag、WinoGrande、ARC-e、ARC-c）以及 1.3B 规模六项真实长文本检索任务均值（SWDE、SQuAD、FDA、TriviaQA、NQ、DROP，输入截断 2K）上的对比结果。

| 规模与架构 | 模型 | Wiki. PPL ↓ | LMB. PPL ↓ | 六项零样本均值 (%) ↑ | 真实检索均值 (%) ↑ |
|------------|------|-------------|------------|----------------------|--------------------|
| 750M / 50B 纯循环 | DeltaNet | 19.78 | 20.17 | 51.10 | - |
| 750M / 50B 纯循环 | Gated DeltaNet | 19.50 | 18.08 | 52.71 | - |
| 750M / 50B 纯循环 | GKA | 19.47 | 18.26 | 53.02 | - |
| 750M / 50B 纯循环 | KDA | 18.85 | 15.06 | 53.87 | - |
| 750M / 50B 纯循环 | Preconditioned KDA | 18.77 | 15.07 | 54.85 | - |
| 750M / 50B 纯循环 | Mamba-3 (MIMO) | 18.99 | 15.67 | 54.39 | - |
| 750M / 50B 纯循环 | GDN-2 | 21.20 | 17.88 | 51.45 | - |
| 750M / 50B 纯循环 | **Isotropic KDN** | **18.42** | 14.68 | 54.41 | - |
| 750M / 50B 纯循环 | **Diagonal KDN** | 18.64 | **14.15** | **54.97** | - |
| 1.3B / 100B 纯循环 | KDA | 15.40 | 10.09 | 60.28 | 33.76 |
| 1.3B / 100B 纯循环 | Mamba-3 (MIMO) | 15.63 | 10.49 | 59.85 | 32.23 |
| 1.3B / 100B 纯循环 | GDN-2 | 16.15 | 11.29 | 58.51 | 32.09 |
| 1.3B / 100B 纯循环 | **Isotropic KDN** | 15.30 | 9.98 | 60.35 | 33.40 |
| 1.3B / 100B 纯循环 | **Diagonal KDN** | **15.04** | **9.75** | **60.45** | **34.86** |
| 1.3B / 100B 混合 (2K SWA) | Transformer (2K SWA) | 16.67 | 13.10 | 56.23 | 40.02 |
| 1.3B / 100B 混合 (2K SWA) | KDA ++ SWA | 15.08 | 10.81 | 59.94 | 45.09 |
| 1.3B / 100B 混合 (2K SWA) | Mamba-3 (MIMO) ++ SWA | 15.33 | 10.96 | 59.28 | 44.76 |
| 1.3B / 100B 混合 (2K SWA) | **Isotropic KDN ++ SWA** | **14.98** | 10.90 | 59.38 | **45.94** |
| 1.3B / 100B 混合 (2K SWA) | **Diagonal KDN ++ SWA** | 15.10 | **10.41** | **60.11** | 45.55 |

在 RULER 合成大海捞针（NIAH）评测中，Diagonal KDN 在两个规模的纯循环模型里均取得最高 14 项综合得分（750M 均值 70.3% vs KDA 62.1%）；在 1.3B 纯循环下，Diagonal KDN 在较难的 S-NIAH-3（1K/2K/4K 分别为 96.4% / 88.6% / 48.6%，KDA 为 92.6% / 77.2% / 43.2%）和多键检索 MK-NIAH-1（62.2% / 47.4% / 33.8%，KDA 为 47.4% / 38.8% / 26.6%）上优势尤为明显。

### 消融实验
下表汇总 750M / 50B 规模下的不确定性传播消融（表 4）与信息缩放因子 $\mu$ 消融（表 5）：

| 配置 | Wiki. PPL ↓ | LMB. PPL ↓ | 六项均值 (%) ↑ | RULER NIAH 均值 (%) ↑ | 说明 |
|------|-------------|------------|----------------|-----------------------|------|
| KDA | 18.85 | 15.06 | 53.87 | 62.1 | 无不确定性传播基线 |
| Isotropic KDN ($\mu=d_k$) | **18.42** | 14.68 | 54.41 | 62.4 | 仅每头 1 个标量不确定性，四项指标全超 KDA |
| Diagonal KDN ($\mu=d_k$) | 18.64 | **14.15** | **54.97** | **70.3** | 完整对角不确定性模型，NIAH 大幅领先 |
| Diagonal KDN (no carry) | 18.74 | 14.32 | 54.50 | 66.9 | 去掉历史项 ($\widehat{\boldsymbol{p}}_t=\boldsymbol{\omega}_t$)，四项指标全降 |
| Diagonal KDN (sigmoid gate) | 18.73 | 14.61 | 54.58 | 63.7 | 改为 GDN-2 式通道门控，NIAH 掉 6.6 个点 |
| Diagonal KDN ($\mu=1$) | 18.69 | 15.51 | 54.12 | - | 未校准对角稀释，过度覆写导致 LMB 明显变差 |
| Diagonal KDN ($\mu=\sqrt{d_k}$) | 18.93 | 15.10 | 54.20 | - | 保护力度不足 |
| Diagonal KDN ($\mu=4d_k$) | 18.97 | 13.91 | 54.92 | - | LMB 最优但 Wiki. 变差 |
| Diagonal KDN (Learned $\mu$) | 18.51 | 14.68 | 54.62 | - | Wiki. 略优但 LMB 与均值弱于固定 $\mu=d_k$ |

### 关键发现
- **增益来自「传播的不确定性」而非门控函数形式**：去掉历史传递（no carry）后，Diagonal KDN 的 WikiText 困惑度与六项均值直接回落到与普通 sigmoid 通道门控几乎持平的水平，且 RULER NIAH 从 70.3% 降至 66.9%（sigmoid gate 进一步降至 63.7%），证实跨时间步累积的证据置信度是性能提升的真正来源。
- **信息缩放 $\mu=d_k$ 是防覆写的关键校准**：在不做信息缩放（$\mu=1$）时，Diagonal KDN 的有效写入强度集中在 1 附近，LAMBADA 困惑度恶化至 15.51；设为 $\mu=d_k$ 后在困惑度与零样本均值之间取得最佳平衡。而在 $\mu=1$ 下固定 $r_t=1$ 或同时固定 $r_t, \boldsymbol{\omega}_t=1$ 并不能稳定改善短上下文质量。
- **长度外推稳定且训练吞吐极具竞争力**：在 1.3B 纯循环 4K 训练长度外推至 32K（8 倍长度）的 WikiText 测试中，Diagonal KDN 在所有长度下均保持最低困惑度（从 4K 的 15.04 持续降至 32K 的 14.67），Isotropic KDN 稳居第二。在单卡 H200（750M，32K tokens/step）全模型训练吞吐测试中，Isotropic KDN 达到 65.9K tok/s（4K）与 72 GiB 峰值显存（8K），甚至快于 KDA（64.3K tok/s，74 GiB）；Diagonal KDN 为 52.6K tok/s（4K，约为 GDN-2 的 0.90 倍）与 102 GiB 显存，远快于无法利用张量核心的 KLA（5.8K tok/s，129 GiB）。

## 亮点与洞察
- **用线性高斯状态空间统一 Delta 规则与 SSM 谱系**：作者没有把门控遗忘和残差写入当成拼装模块，而是直接把关联记忆建模为带漂移过程噪声的潜变量估计问题，使 DeltaNet、GDN 和 KDA 自然成为固定增益特例。这种概率视角把「该写多少」从经验启发式门控升级为有明确统计含义的卡尔曼增益。
- **反向 KL 投影兼具均值保真与 Möbius 可扫描性**：最令人眼前一亮的是，在线均场反向 KL 投影不仅严格保持了一步精确卡尔曼后验均值，还让方差更新化为坐标独立的 $2\times 2$ 矩阵乘法（Möbius 变换），从而与现有分块 WY 记忆核无缝拼接，避免了 KLA 那样逐状态元素扫描无法上张量核心的灾难性慢速。
- **对角投影覆写病理的诊断与解耦保护**：作者没有止步于推导变分近似，而是进一步定位了「对角化丢失相关性 $\to$ 方向方差被放大 $\to$ 重复键过度覆写」的隐蔽失效模式，并设计了只抑制未来写入而不干扰当前步增益的 $\mu$ 缩放机制；这一「保护-写入解耦」思路同样可迁移到其他低秩或对角近似的在线二阶优化与快速权重记忆层。

## 局限与展望
- **协方差压缩与表达力折中**：作者明确指出，Diagonal 和 Isotropic KDN 只是精确 Kalman Associative Memory 的可扫描近似；压缩掉键通道间的非对角协方差后，模型仍无法像稠密 Riccati 滤波那样在任意旋转子空间中精确刻画相关性。
- **状态转移形式尚未引入旋转动力学**：当前状态转移限于正实数对角衰减 $\operatorname{diag}(\boldsymbol{\alpha}_t)$，尚未结合 Mamba-3 中的阻尼旋转（复杂/旋转动力学），如何在保持两阶段扫描高效性的前提下引入更丰富的转移算子与块对角/低秩协方差仍是开放问题。
- **实验规模与混合比例探索有限**：目前最大预训练规模为 1.3B / 100B tokens，混合架构也直接沿用了 GDN-2 的 1:1 交替比例而未专门调优循环层与注意力层的配比；此外 Diagonal KDN 在 32K 序列长度下的训练显存（102 GiB）与吞吐（45.1K tok/s）相比 Isotropic KDN（72 GiB，63.4K tok/s）仍有一定额外开销，未来值得进一步融合算子以降低内存占用。

## 相关工作与启发
- **vs KDA / GDN-2**：KDA 与 GDN-2 引入了通道级遗忘门或解耦擦除/写入方向，但写入强度仍由当前 token 直接预测；KDN 在相同骨架下显式维护随时间演化的不确定性状态，以极低额外状态开销（$O(1)$ 或 $O(d_k)$）带来显著的检索与语言建模提升。
- **vs Preconditioned DeltaNet / KDA**：后者通过逆 Gram 预处理将 DeltaNet 视作在线最小二乘求解器，其精确形式对应本文静态、固定噪声极限，实用版仍用有界对角曲率配独立 token 写入门；KDN 则通过学习到的随机状态转移传播预测协方差，并由不确定性与观测噪声联合导出增益。
- **vs Gated KalmaNet (GKA)**：GKA 同样从卡尔曼滤波出发，但假设静态记忆（无过程噪声）并靠指数遗忘门与自适应岭回归防协方差发散，需要每头维护 $d_k\times d_k$ Gram 矩阵并做迭代 Chebyshev 求解；KDN 保留加性过程噪声以显式建模记忆漂移，并用对角/各向同性扫描避免线性方程求解。
- **vs Kalman Linear Attention (KLA)**：KLA 对 Mamba 式状态的每个元素独立做时不变 OU 滤波，逐元素 Möbius 扫描无法使用张量核心，750M 训练速度不到 KDA 的 0.1 倍；KDN 将不确定性共享在键空间（每头 $O(1)$ 或 $O(d_k)$），同时在 220M 匹配实验中全面超越 KLA。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将 Delta 规则线性注意力严格统一进线性高斯状态空间滤波，并给出均值保真的对角变分扫描与防覆写信息缩放，理论与算法闭环非常完整。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 750M/1.3B 纯循环与混合架构、合成与真实检索、8 倍长度外推、关键机制消融以及 H200 实测吞吐显存，控制变量严谨。
- 写作质量: ⭐⭐⭐⭐⭐ 动机直击痛点，公式推导清晰克制，附录对 KLA/GKA 的对比和覆写机理分析极具启发。
- 价值: ⭐⭐⭐⭐⭐ Isotropic KDN 几乎零成本超越 KDA，Diagonal KDN 在长上下文检索上拉开明显优势，对下一代高效线性注意力架构有很高实用参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Q-Delta: Beyond Key–Value Associative State Evolution](../../ICML2026/llm_efficiency/q-delta_beyond_key-value_associative_state_evolution.md)
- [\[ICLR 2027\] Integral DeltaNet: Improved Linear Attention with Adaptive Memory Integration](integral_deltanet_improved_linear_attention_with_adaptive_memory_integration.md)
- [\[ICLR 2027\] MSA: Memory Sparse Attention for Efficient End-to-End Memory Model Scaling to 100M Tokens](msa_memory_sparse_attention_for_efficient_end-to-end_memory_model_scaling_to_100.md)
- [\[NeurIPS 2026\] Sparse Delta Memory: Scaling the State of Linear RNNs through Sparsity](../../NeurIPS2026/llm_efficiency/sparse_delta_memory_scaling_the_state_of_linear_rnns_through_sparsity.md)
- [\[CVPR 2025\] Associative Transformer](../../CVPR2025/llm_efficiency/associative_transformer.md)

</div>

<!-- RELATED:END -->
