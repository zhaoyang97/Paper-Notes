---
title: >-
  [论文解读] Rounding in Preconditioner Space: Redesigning 4-bit AdamW Optimizer-State Quantization
description: >-
  [ICLR 2027][优化/理论][AdamW] 本文从「舍入空间」视角重新设计 4-bit AdamW 优化器状态量化，提出在预条件器空间做随机舍入的 ZIP-SR 与基于非零码本块校准的 ZE-EDEN，并结合 NF4 一阶矩量化与训练末期 LM-head 定向随机舍入，在 130M–2.7B 预训练中将相对 32-bit AdamW 的验证损失差距较 TorchAO 最多缩小 70.1%。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "AdamW"
  - "优化器状态量化"
  - "预条件器空间舍入"
  - "随机舍入"
  - "4-bit 量化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/rounding_in_preconditioner_space_redesigning_4-bit_adamw_optimizer-state_quantiz/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/rounding_in_preconditioner_space_redesigning_4-bit_adamw_optimizer-state_quantiz/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Rounding in Preconditioner Space: Redesigning 4-bit AdamW Optimizer-State Quantization

**会议**: ICLR 2027  
**arXiv**: [2610.12444](https://arxiv.org/abs/2610.12444)  
**OpenReview**: [https://openreview.net/forum?id=Cb794G8ZzP](https://openreview.net/forum?id=Cb794G8ZzP)  
**代码**: [https://github.com/nubank/adamw4bit](https://github.com/nubank/adamw4bit)  
**领域**: 优化/理论  
**关键词**: AdamW, 优化器状态量化, 预条件器空间舍入, 随机舍入, 4-bit 量化  
**网页版**: [https://papernotes.org/ICLR2027/optimization/rounding_in_preconditioner_space_redesigning_4-bit_adamw_optimizer-state_quantiz/](https://papernotes.org/ICLR2027/optimization/rounding_in_preconditioner_space_redesigning_4-bit_adamw_optimizer-state_quantiz/)  

## 一句话总结
本文从「舍入空间」视角重新设计 4-bit AdamW 优化器状态量化，提出在预条件器空间做随机舍入的 ZIP-SR 与基于非零码本块校准的 ZE-EDEN，并结合 NF4 一阶矩量化与训练末期 LM-head 定向随机舍入，在 130M–2.7B 预训练中将相对 32-bit AdamW 的验证损失差距较 TorchAO 最多缩小 70.1%。

## 研究背景与动机
大规模神经网络训练中，AdamW 的 FP32 一阶矩和二阶矩状态为每个参数消耗 8 字节显存，是持久化存储的主要开销之一。为了压缩优化器内存，分块动态量化（block-wise dynamic quantization）先后催生了 bitsandbytes 和 TorchAO 中的 8-bit 与 4-bit 优化器。早期 4-bit 优化器研究（Li et al., 2023）发现了一个关键障碍——零点失效（zero-point failure）：当很小的正二阶矩在量化时被舍入到 0，下一步更新分母仅剩极小的稳定项 $\epsilon$，从而引发剧烈的参数更新爆炸。为了规避这一问题，TorchAO 4-bit AdamW 及后续工作普遍选择将 0 从二阶矩码本中剔除（例如使用严格正值的线性网格 Lin4-NZ），强制设定一个正值下界。

然而，现有方案存在一个深层矛盾：剔除零点虽避免了更新爆炸，却给极小二阶矩强加了正下界，压制了本应较大的自适应预条件器尾部，带来系统性的更新偏差；而如果保留零点，传统量化器在「二阶矩状态空间」中决定舍入（无论是最近邻舍入 State-RTN 还是状态空间无偏的随机舍入 State-SR），都会因为 AdamW 对二阶矩施加非线性变换 $h_t(v) = (\sqrt{v/(1-\beta_2^t)} + \epsilon)^{-1}$，导致状态空间误差很小甚至零均值时，下一步预条件器误差依然以 $\Theta(\epsilon^{-1})$ 发散。与此同时，一阶矩方面常用的带符号动态量化（SDyn4）将过多码字浪费在零附近的低密度区，且在 2.7B 规模预训练的冷却期，LM-head 一阶矩的确定性舍入（RTN）会累积持续的向内径向偏差，触发梯度爆炸与损失发散。

本文的切入角度是跳出「仅在状态空间最小化重构误差」的惯性，直接以存储状态对后续优化更新的影响为准则来重塑量化器。**核心 idea：将二阶矩量化从状态空间切换至预条件器空间（或通过块级缩放校准补偿非零下界带来的预条件器失真），并配合更贴合分布的 NF4 一阶矩码本及训练最后 10% 阶段的 LM-head 定向随机舍入，在不增加任何持久化显存的前提下全面逼近 32-bit AdamW。**

## 方法详解

### 整体框架
在 AdamW 的「先更新、后存储」流程中，每一步先从上一轮解码出的 4-bit 状态与当前梯度计算工作一阶矩 $\tilde{\mathbf{m}}_t$ 和工作二阶矩 $\tilde{\mathbf{v}}_t$ 并完成参数更新，再将二者按块（block size = 128）压缩写回 4-bit 缓冲区。本文针对二阶矩提供两条互补的量化路线——保留零点的 ZIP-SR 与剔除零点的 ZE-EDEN，并对一阶矩统一采用 NF4 码本与训练末期 LM-head 定向随机舍入，所有改动均不引入额外每参数状态，持久化开销与 TorchAO 4-bit 完全一致。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["当前梯度 + 解码状态<br/>计算工作矩并更新参数"] --> B["二阶矩 4-bit 写回"]
    A --> C["一阶矩 4-bit 写回"]
    B -->|零点保留路线| D["预条件器空间随机舍入 (ZIP-SR)<br/>Dyn4 码本 + Update-SR"]
    B -->|零点剔除路线| E["非零码本与 EDEN 块校准 (ZE-EDEN)<br/>Dyn4-NZ + State-RTN + EDEN 缩放"]
    C --> F["一阶矩 NF4 码本重选<br/>默认 NF4-RTN"]
    F -->|最后 10% 训练步<br/>仅 LM-head| G["LM-Head 末期定向随机舍入<br/>切换为 NF4-SR"]
    D --> H["打包 4-bit 状态存储<br/>1.0625 B/param (7.53x 压缩)"]
    E --> H
    F -->|非 LM-head 或前 90% 步| H
    G --> H
```

### 关键设计

**1. 预条件器空间随机舍入 (ZIP-SR)：在不剔除零点的前提下消除零点失效**

传统二阶矩量化器在状态空间 $v$ 中比较候选码字 $0 \le a < b$，即便采用状态无偏的 State-SR，在邻近零的区间 $(0, b)$ 内选到 0 的概率仍为 $1 - \tilde{v}_t / b = \Theta(1)$。论文通过局部单步分析（Proposition 1）证明：当 $\epsilon \downarrow 0$ 且下一步梯度满足 $|g_{t+1}| = \mathcal{O}(\epsilon)$ 时，任意量化器在 $\{0, b\}$ 上的下一步预条件器均值误差 $\Delta_r$ 有界，当且仅当写零概率满足 $\mathbb{P}(Q(\tilde{v}_t)=0) = \mathcal{O}(\epsilon)$；因此 State-RTN 和 State-SR 的预条件器误差都会以 $+\Theta(\epsilon^{-1})$ 发散。

为此，ZIP-SR 保留包含零点的动态指数码本 Dyn4，但将舍入坐标替换为当前步的预条件器映射 $h_t(v) = (\sqrt{v/(1-\beta_2^t)} + \epsilon)^{-1}$。对于落在 $(a, b)$ 内的工作二阶矩 $\tilde{v}_t$，Update-SR 以预条件器空间中的线性插值权重决定向下舍入至 $a$ 的概率：

$$\mathbb{P}\big(Q_{h_t, \mathrm{SR}}(\tilde{v}_t) = a\big) = \frac{h_t(\tilde{v}_t) - h_t(b)}{h_t(a) - h_t(b)}$$

当 $a=0$ 时，写零概率自然收缩为 $\Theta(\epsilon)$，既保持了当前步预条件器的无偏性，又通过凹性（Jensen 不等式）保证下一步预条件器期望严格介于正下界 $r_{t+1}(b)$ 与真实值 $r_{t+1}(\tilde{v}_t)$ 之间——相比相同下界 $b$ 的非零量化器严格减小了偏差绝对值且绝不过冲。论文还在标量二次函数上证明（Proposition 2）：State-RTN 会陷入非零二周期振荡、State-SR 局部发散，而预条件器空间舍入能保持局部收缩并几何收敛至最优点。

**2. 非零码本与 EDEN 块校准 (ZE-EDEN)：用吸收进块缩放因子的校准缓解正下界失真**

作为与 ZIP-SR 互补的第二条路线，ZE-EDEN 沿用排除零点的思路（从 Dyn4 中移除 0 得到 15 级码本 Dyn4-NZ，最小归一化值为 $0.00325$），从构造上杜绝零点失效。但正下界会高估块内较小的二阶矩坐标，进而截断大预条件器的长尾分布（图 2 中 embedding 与 LM-head 层尤为明显）。

ZE-EDEN 引入带防除零保护的 EDEN 块级校准（Vargaftik et al., 2022），对每个二阶矩块 $\mathbf{x}$ 的未校准解码结果 $Q(\mathbf{x})$ 乘以标量校准系数 $c_\tau$，并将其直接吸收到原有的 FP32 块缩放因子 $s$ 中存储（零额外内存开销）：

$$\widetilde{\mathbf{x}} = c_\tau Q(\mathbf{x}), \qquad c_\tau = \frac{\|\mathbf{x}\|_2^2}{\max\{\langle \mathbf{x}, Q(\mathbf{x}) \rangle, \tau s^2\}}$$

其中保护阈值 $\tau = 10^{-12}$。当正下界导致小二阶矩被普遍高估、使得内积 $\langle \mathbf{x}, Q(\mathbf{x}) \rangle > \|\mathbf{x}\|_2^2$ 时，校准系数满足 $c_\tau < 1$，从而整体下调该块的解码尺度与有效下界，部分恢复被压制的大预条件器尾部。在全零块上 $c_\tau = 0$，还能额外保证全零块被精确还原为零。

**3. 一阶矩 NF4 码本重选：将量化码字集中到高密度区间**

在固定预条件器下，一阶矩以线性方式进入 AdamW 更新，因此码本与分布的匹配度直接决定重构误差。TorchAO 默认使用带符号动态码本 SDyn4，但对 834M 模型实测的块归一化一阶矩分布分析表明，SDyn4 和 FP4 都把大量码字浪费在零附近的极窄低概率区间，导致高密度区分辨率不足；且 SDyn4 存在符号不对称（最负端仅为 $-0.8875$）。

改用基于标准正态分布分位数构造、精确包含零点的 NF4（NormalFloat 4-bit）后，码字均匀覆盖高密度主体区域，同块缩放下的均方重构误差从 SDyn4 的 $2.495 \times 10^{-3}$ 和 FP4 的 $1.739 \times 10^{-3}$ 大幅降至 $1.056 \times 10^{-3}$。在 834M 组件归因实验中，仅将一阶矩从 SDyn4 换为 NF4 便带来最大单步收益，将验证损失差距缩减 33.7%。

**4. LM-Head 末期定向随机舍入：消除冷却期向内径向偏差引发的训练崩塌**

虽然全模型使用 NF4-RTN 在 1B 以下规模表现平稳，但在 GPT-style 2.7B 预训练进入学习率冷却（cooldown）阶段后，NF4-RTN 会突然出现损失发散。作者通过从同一中间检查点（step 97,831）分叉的对照干预实验，精准定位该失稳仅由 LM-head 一阶矩的确定性舍入引起：其余层保持 NF4-RTN、仅将 LM-head 保持 FP32 或改为 NF4-SR 均可完全恢复平稳，而仅对 LM-head 施加 NF4-RTN 即会复现崩塌。

进一步诊断发现，传统的逐写 RMS 误差、非零变零比例和累积影子状态误差均无法解释这一现象——NF4-SR 在这三项幅值误差上反而高于 NF4-RTN（如累积影子状态误差 32.18% vs. 20.95%）。真正区分稳定性的是方向性误差——作者定义 LM-head 一阶矩的径向偏差（radial bias）为：

$$b_{\mathrm{rad}}(\tilde{\mathbf{m}}_t) = \frac{\langle Q(\tilde{\mathbf{m}}_t) - \tilde{\mathbf{m}}_t, \tilde{\mathbf{m}}_t \rangle}{\|\tilde{\mathbf{m}}_t\|_2^2}$$

NF4-RTN 在冷却期产生持续为负的向内径向偏差，经由指数移动平均不断累积，最终诱发 LM-head 梯度范数暴涨（裁剪前飙升至 2.044，而 NF4-SR 始终低于 0.388）。由于 NF4 覆盖 $[-1, 1]$ 无截断，坐标级随机舍入条件期望径向偏差为零。因此，最终方案默认全局使用 NF4-RTN，仅在训练最后 10% 阶段将 LM-head 一阶矩切换为 NF4-SR，以极小改动根除大规模末期发散。

### 损失函数 / 训练策略
所有 4-bit 方法均采用与 TorchAO 一致的张量准入规则（元素数 $\ge 4096$ 且能被 128 整除的矩张量参与量化，归一化层等不满足条件的张量保留 FP32），块大小 $B=128$，每块保存 1 个 FP32 缩放因子。对可量化张量，存储双矩共需 $1.0625$ 字节/参数（对比 FP32 的 8 字节/参数，实现 $7.53\times$ 压缩），在 2.7B 预训练中节省约 19.2 GB 持久化矩显存，在 3B–8B 全参 SFT 中节省约 21–56 GB。预训练采用 BF16 混合精度 + FP32 主权重、AdamW $(\beta_1, \beta_2)=(0.9, 0.95)$、$\epsilon=10^{-8}$、全局梯度裁剪 1.0、权重衰减 0.1 及 WSD 学习率调度（10% 线性 warmup、80% 恒定、最后 10% 按 $1-\sqrt{u}$ 冷却），按每参数 20 tokens 在 FineWeb-Edu 上训练；SFT 在 Tulu-3（50k 子集）上以学习率 $10^{-5}$、权重衰减 0 进行单轮全参微调。

## 实验关键数据

### 主实验
表 1 汇总了 GPT-style（162M–2.7B）与 Llama-style（130M–1.1B）在 FineWeb-Edu 上的 3-seed 配对预训练验证损失差距（相对同种子 32-bit AdamW）。ZIP-SR 与 ZE-EDEN 在全部 7 个模型规模上均缩小了 TorchAO 4-bit 的差距，且在 2.7B 上彻底避免了 TorchAO 末期崩塌（95% token 检查点时 TorchAO 差距已达 +0.0754，而 ZE-EDEN 和 ZIP-SR 分别已低 37.6% 和 62.1%）。

| 模型族 | 规模 | 32-bit 验证损失 | TorchAO 4-bit 差距 | ZE-EDEN 差距 | ZIP-SR 差距 | 最优差距缩减 vs. TorchAO |
|--------|------|----------------|--------------------|--------------|-------------|--------------------------|
| GPT-style | 162M | 3.1335 (0.0016) | +0.0290 (0.0028) | +0.0200 (0.0021) | **+0.0195** (0.0020) | 32.8% |
| GPT-style | 405M | 2.8197 (0.0008) | +0.0254 (0.0015) | **+0.0167** (0.0007) | +0.0180 (0.0005) | 34.3% |
| GPT-style | 1.4B | 2.5186 (0.0012) | +0.0521 (0.0048) | +0.0184 (0.0010) | **+0.0156** (0.0026) | 70.1% |
| GPT-style | 2.7B | 2.4044 (0.0019) | +1.5435† (0.1437) | +0.0535 (0.0024) | **+0.0343** (0.0027) | —（TorchAO 末期发散） |
| Llama-style | 130M | 2.6974 (0.0027) | +0.0205 (0.0015) | +0.0177 (0.0009) | **+0.0171** (0.0003) | 16.6% |
| Llama-style | 350M | 2.4054 (0.0014) | +0.0290 (0.0014) | **+0.0135** (0.0013) | **+0.0135** (0.0007) | 53.4% |
| Llama-style | 1.1B | 2.1467 (0.0002) | +0.0486 (0.0029) | +0.0226 (0.0026) | **+0.0198** (0.0003) | 59.3% |

表 2 展示了在 Tulu-3 上对 Qwen3-8B-Base 与 Llama-3.2-3B 进行 5-seed 全参 SFT 的结果（4-bit 行为相对 32-bit 的配对差值）。两种方案的验证损失均优于 TorchAO，其中 ZE-EDEN 在两个模型上实现了接近零甚至略优的验证损失，下游基准得分与 32-bit 基本持平。

| 模型 | 配置 | Tulu 验证损失 ↓ | MMLU ↑ | GSM8K ↑ | HumanEval ↑ | IFEval strict ↑ |
|------|------|-----------------|--------|---------|-------------|-----------------|
| Qwen3-8B-Base | 32-bit AdamW | 0.55135 (0.00010) | 78.5 (0.2) | 82.8 (0.6) | 72.6 (0.4) | 49.5 (2.1) |
| Qwen3-8B-Base | TorchAO 4-bit | +0.00060 (0.00009) | 0.0 (0.1) | +0.2 (1.1) | -0.1 (1.2) | +0.6 (1.8) |
| Qwen3-8B-Base | ZE-EDEN 4-bit | **-0.00003** (0.00014) | +0.1 (0.1) | +0.2 (0.9) | +1.1 (1.3) | -0.1 (2.4) |
| Qwen3-8B-Base | ZIP-SR 4-bit | +0.00042 (0.00016) | +0.1 (0.2) | +0.6 (0.6) | +0.5 (2.0) | -0.1 (1.9) |
| Llama-3.2-3B | 32-bit AdamW | 0.73255 (0.00044) | 52.0 (2.0) | 34.6 (1.2) | 33.4 (1.8) | 37.4 (1.9) |
| Llama-3.2-3B | TorchAO 4-bit | +0.00175 (0.00012) | +1.4 (1.5) | +0.4 (1.6) | +0.6 (1.4) | +0.4 (1.2) |
| Llama-3.2-3B | ZE-EDEN 4-bit | **-0.00035** (0.00016) | -0.4 (1.7) | -0.2 (1.5) | 0.0 (1.5) | +0.4 (2.4) |
| Llama-3.2-3B | ZIP-SR 4-bit | +0.00089 (0.00012) | +0.4 (1.1) | -0.4 (0.8) | 0.0 (1.4) | +0.2 (1.3) |

### 消融实验
表 3 给出 GPT-style 834M 上的逐步组件归因（一阶矩全程 RTN，未启用末期 LM-head SR）：

| 步骤 | 配置 | 一阶矩 | 二阶矩格式 | 舍入规则 | EDEN | 相对 32-bit 差距 | 较上一步收益 |
|------|------|--------|------------|----------|------|------------------|--------------|
| 0 | TorchAO 4-bit | SDyn4 | Lin4-NZ | State-RTN | × | 0.0246 | — |
| 1 | Dyn4-NZ 对照 | SDyn4 | Dyn4-NZ | State-RTN | × | 0.0312 | -26.9%（退化） |
| 2 | 换 NF4 一阶矩 | NF4 | Dyn4-NZ | State-RTN | × | 0.0207 | +33.7% |
| 3a | ZE-EDEN | NF4 | Dyn4-NZ | State-RTN | ✓ | 0.0177 | +14.7%（较 Step 2） |
| 3b | ZIP-SR | NF4 | Dyn4 | Update-SR | × | 0.0140 | +32.5%（较 Step 2） |

表 4 为 GPT-style 2.7B 从 step 97,831 分叉的 LM-head 干预消融（二阶矩固定为 Dyn4 Update-SR）：

| LM-head 一阶矩 | 非 LM-head 一阶矩 | 最终训练损失 | 最终验证损失 | 说明 |
|----------------|-------------------|--------------|--------------|------|
| FP32 | NF4-RTN | 2.392 | 2.440 | 稳定，无发散 |
| NF4-RTN | FP32 | 2.529 | 2.579 | 仅 LM-head 用 RTN 即复现失稳 |
| NF4-SR | FP32 | 2.391 | 2.440 | 换为随机舍入完全恢复稳定 |

### 关键发现
- **二阶矩单换码本反而退化，必须配合一阶矩与预条件器视角修正**：在 834M 归因中，仅把 Lin4-NZ 换成 Dyn4-NZ 会令差距恶化 26.9%；先将一阶矩换为 NF4 贡献了最大单步降幅（33.7%），随后叠加 EDEN（再降 14.7%，总降 28.2%）或换为 Dyn4 + Update-SR（再降 32.5%，总降 43.2%）才实现显著超越。
- **两条路线各有擅长场景**：在预训练中，ZIP-SR 在 7 个规模里有 5 个独居最优、1 个并列最优（尤其在 1.4B 和 2.7B 等大尺度优势明显）；在全参 SFT 中，ZE-EDEN 的验证损失始终低于 ZIP-SR，且几乎无损于 32-bit AdamW。
- **对学习率调度具有鲁棒性**：在 834M 余弦退火（cosine decay）单种子实验中，相对 32-bit（2.6274）的差距仍保持相同排序——TorchAO 为 +0.0280，ZE-EDEN 为 +0.0147，ZIP-SR 为 +0.0111。
- **幅值重构误差无法预测递归失稳**：在 2.7B LM-head 诊断中，NF4-SR 的单步 RMS 误差（14.75% vs. 9.21%）与影子状态误差（32.18% vs. 20.95%）均显著高于 NF4-RTN，却完全避免了梯度爆炸，说明在递归 EMA 系统中消除持续方向性偏差比压低瞬时幅值误差更关键。

## 亮点与洞察
- **「预条件器空间舍入」打破了零点必须剔除的思维定式**：自 Li et al. (2023) 以来，4-bit AdamW 几乎一致排除零点，而本文用简洁的理论与实验证明，真正导致零点失效的是在状态空间而非预条件器空间做舍入决策；仅改变舍入坐标就能把写零概率压至 $\Theta(\epsilon)$，兼顾零点表达力与更新稳定性。
- **面向目标更新而非状态重构的量化哲学**：无论是二阶矩按 $h_t(v)$ 做随机舍入、用 EDEN 恢复大预条件器尾部，还是用径向偏差 $b_{\mathrm{rad}}$ 而非 RMS 误差诊断 LM-head 崩塌，整篇论文一以贯之地强调「优化器量化应直接对齐参数更新动力学」。这一原则可直接迁移到 4-bit Muon、Shampoo 或低比特动量/方差估计器（如 Lion、Adafactor）的设计中。
- **零显存增量的工程克制**：ZIP-SR 的概率计算只涉及标量映射，ZE-EDEN 的校准系数直接乘入既有 FP32 块缩放因子，LM-head 随机舍入仅在最后 10% 步数开启，在不改变 1.0625 B/param 持久化布局的前提下取得了高达 70% 的差距缩减。

## 局限与展望
- **理论分析仍限于局部与简化模型**：Proposition 1–2 只刻画了单步条件预条件器偏差与一维标量二次函数上的动力学分离，尚未给出一般非凸深度学习目标下 4-bit 量化 AdamW 的端到端收敛保证。
- **LM-head 径向偏差的深层机理尚未完全阐明**：虽然实证锁定了冷却期 LM-head 一阶矩的负向径向偏差与梯度爆炸高度伴随，但为何该偏差主要在学习率衰减末期和较大规模模型（2.7B）中爆发，其与学习率调度及词表嵌入几何的精确关系仍有待研究。
- **缺少实际吞吐与系统开销基准**：论文详细分析了持久化显存节省，但未报告 ZIP-SR（需计算平方根与随机数）和 ZE-EDEN（需额外块内积计算）相对 TorchAO 4-bit 或 32-bit AdamW 的端到端步时与 GPU 利用率对比；此外预训练最大规模停留在 2.7B，更长 token 预算（超 Chinchilla 20x）与 2-bit/3-bit 极限压缩也是值得推进的方向。

## 相关工作与启发
- **vs Li et al. (2023) / TorchAO 4-bit AdamW**：TorchAO 采用 SDyn4 一阶矩 + 剔除零点的线性码本 Lin4-NZ 二阶矩（状态空间 RTN）；本文证明零点无需剔除（ZIP-SR），且即便沿用非零码本也可通过 Dyn4-NZ + EDEN 校准恢复预条件器尾部（ZE-EDEN），配合 NF4 与 LM-head 末期 SR 在全尺度上大幅缩小与 FP32 的差距。
- **vs SOLO (Xu et al., 2025) / FlashOptim (Gonzalez Ortiz et al., 2026)**：SOLO 采用对数坐标随机舍入分析 EMA 信号淹没，FlashOptim 在 8-bit 量化前对二阶矩施加平方根压缩变换（companding）；本文则保持固定码本不变，直接以 AdamW 实际的预条件器函数 $h_t(v)$（含 $\epsilon$ 与偏差修正）作为舍入坐标，在 4-bit 零点邻域精确控制写零概率为 $\Theta(\epsilon)$。
- **vs Q-Adam-mini (Han et al., 2025)**：Q-Adam-mini 观察到嵌入层动量对量化敏感并采用随机舍入抑制权重范数爆炸；本文进一步将大规模冷却期崩塌精准定位到 LM-head 一阶矩的持续负向径向偏差，并给出仅在最后 10% 阶段切换 SR 的轻量修复策略。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 从舍入空间视角重新审视 4-bit 优化器量化，打破「二阶矩必须剔除零点」的既定共识，理论洞察清晰锐利。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 GPT/Llama 双架构 130M–2.7B 多随机种子预训练、3B/8B 全参 SFT、细粒度组件归因与检查点干预诊断，若补充实际训练吞吐开销将更完善。
- 写作质量: ⭐⭐⭐⭐⭐ 动机、理论推导、对照诊断与实验叙事环环相扣，图表与附录证明严谨克制。
- 价值: ⭐⭐⭐⭐⭐ 零额外显存开销且已开源 PyTorch 实现，对大规模 LLM 预训练与全参微调的显存优化具有直接实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] On Gradient Descent with Stochastic Rounding on Fixed-Point Grids for Quadratic Objectives](on_gradient_descent_with_stochastic_rounding_on_fixed-point_grids_for_quadratic_.md)
- [\[ICLR 2027\] Traversing the solution space of neural networks with Hessian Null Space Continuation](traversing_the_solution_space_of_neural_networks_with_hessian_null_space_continu.md)
- [\[NeurIPS 2025\] The Implicit Bias of Structured State Space Models Can Be Poisoned With Clean Labels](../../NeurIPS2025/optimization/the_implicit_bias_of_structured_state_space_models_can_be_poisoned_with_clean_la.md)
- [\[ICLR 2027\] A Banach-Space Theory of Markovian Halpern Iteration for Non-Expansive Maps](a_banach-space_theory_of_markovian_halpern_iteration_for_non-expansive_maps.md)
- [\[NeurIPS 2025\] Purifying Shampoo: Investigating Shampoo's Heuristics by Decomposing its Preconditioner](../../NeurIPS2025/optimization/purifying_shampoo_investigating_shampoos_heuristics_by_decomposing_its_precondit.md)

</div>

<!-- RELATED:END -->
