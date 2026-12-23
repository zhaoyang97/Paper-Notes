---
title: >-
  [论文解读] Tight End-to-End Accounting for Differentially Private Synthetic Data
description: >-
  [ICLR 2027][安全][差分隐私] 本文为有界范围（Bounded Range）等异构差分隐私原语推导了紧致的 $f$-DP、GDP 与 PLD 隐私核算理论，并据此提出原生 GDP 合成数据算法 AIM-GDP 与异构组合校准算法 MixCal，在离散表格、端到端混合表格和多模态文本合成管线中均实现了更紧的隐私界与更高的合成效用。
tags:
  - "ICLR 2027"
  - "安全"
  - "差分隐私"
  - "隐私核算"
  - "高斯差分隐私"
  - "隐私损失分布"
  - "合成数据"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_safety/tight_end-to-end_accounting_for_differentially_private_synthetic_data/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_safety/tight_end-to-end_accounting_for_differentially_private_synthetic_data/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Tight End-to-End Accounting for Differentially Private Synthetic Data

**会议**: ICLR 2027  
**arXiv**: [2610.17249](https://arxiv.org/abs/2610.17249)  
**OpenReview**: [https://openreview.net/forum?id=XDED9vSNBq](https://openreview.net/forum?id=XDED9vSNBq)  
**代码**: [https://github.com/google/dpsynth](https://github.com/google/dpsynth)  
**领域**: 安全  
**关键词**: 差分隐私, 隐私核算, 高斯差分隐私, 隐私损失分布, 合成数据  
**网页版**: [https://papernotes.org/ICLR2027/llm_safety/tight_end-to-end_accounting_for_differentially_private_synthetic_data/](https://papernotes.org/ICLR2027/llm_safety/tight_end-to-end_accounting_for_differentially_private_synthetic_data/)  

## 一句话总结
本文为有界范围（Bounded Range）等异构差分隐私原语推导了紧致的 $f$-DP、GDP 与 PLD 隐私核算理论，并据此提出原生 GDP 合成数据算法 AIM-GDP 与异构组合校准算法 MixCal，在离散表格、端到端混合表格和多模态文本合成管线中均实现了更紧的隐私界与更高的合成效用。

## 研究背景与动机
差分隐私（DP）的一大核心优势在于组合性，但现实中的合成数据生成管线往往拼接了高度异构的隐私原语：连续数值列需要借助 DP 分位数做离散化，开放词表类别列需要通过私有分区选择发现值域，表格合成主体（如 AIM）在全自适应循环中交替使用指数机制与高斯机制，而多模态文本合成（如 ACTG）还会把表格合成器与微调大语言模型的 DP-SGD 串联起来。然而，这些原语各自依赖不同的分析工具——私有选择常用有界范围（BR）和零集中差分隐私（zCDP），早期的 DP-SGD 用 Rényi DP（RDP），现代 DP-SGD 则采用更紧的隐私损失分布（PLD）。一旦要把它们放进同一条端到端管线做组合，就只能退化到所有组件都能表达的「最小公分母」（例如统一转为 zCDP 或 RDP），由此产生明显的核算松弛，迫使算法在相同 $(\varepsilon,\delta)$ 目标下注入更多噪声。

这一矛盾在代表性表格合成算法 AIM 身上尤为突出。AIM 内部是一个全自适应组合，其中约 90% 的隐私预算花在高斯机制的边际测量上，仅约 10% 花在指数机制的边际选择上。现有 AIM 采用 zCDP 核算，虽然对指数机制刻画紧凑，却无法紧致刻画高斯机制的权衡曲线，导致 AIM 自身内部以及它与 DP-SGD 组合时都存在隐私损耗。相比之下，高斯差分隐私（GDP）能最优地刻画高斯机制，且天然支持全自适应组合与下游 PLD 核算，但此前学术界缺乏不依赖特殊结构的通用指数机制（BR 类）GDP 与 PLD 刻画；同时，即便拿到了各组件的 PLD，如何在给定总目标 $(\varepsilon^\star,\delta^\star)$ 下按期望权重为异构组件分配噪声参数也缺乏系统解法。

本文从理论核算与参数校准两端同时切入，打通「BR 原语 → 全自适应 GDP 合成 → 非全自适应 PLD 端到端组合」的完整链路。**核心 idea：为有界范围机制、私有分区选择及任意机制的 Poisson 子采样建立紧致的 $f$-DP/GDP/PLD 刻画，据此构造原生满足 GDP 的合成数据算法 AIM-GDP，并借助引入「虚拟可加预算 + 二分搜索」的 MixCal 算法，在异构合成管线中实现按权重分配且端到端紧致的 PLD 校准。**

## 方法详解

### 整体框架
本文构建了一套从底层隐私核算原语到上层端到端合成管线的统一框架。底层先补齐异构组件的理论刻画（BR 机制的 $f$-DP/GDP/PLD、Threshold Gaussian 的主导对、任意 PLD 的 Poisson 子采样与分组隐私）；中层将 AIM 改写为以 $\mu^2$ 为预算单位的原生 GDP 算法 AIM-GDP，并用 MixCal 协调各阶段预算权重与精确 PLD 核算；顶层则直接覆盖离散表格合成、含私有预处理（DP 分位数 + 开放词表分区选择）的端到端混合表格合成，以及结合 DP-SGD 微调 LLM 的多模态文本合成三类任务。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["原始混合数据<br/>数值 / 开放类别 / 文本"] --> B["有界范围与预处理原语的<br/>紧致 f-DP/GDP/PLD 刻画"]
    B --> C["原生 GDP 合成器 AIM-GDP<br/>以 μ² 追踪全自适应预算"]
    B --> D["异构组合校准算法 MixCal<br/>虚拟可加预算 + PLD 二分搜索"]
    C --> D
    D -->|表格 / 混合数据| E["端到端表格合成输出<br/>含攻击感知校准与紧致审计"]
    D -->|衔接 DP-SGD 微调 LLM| F["多模态文本合成输出<br/>支持 Random Allocation"]
```

### 关键设计

**1. 有界范围与预处理原语的紧致 $f$-DP/GDP/PLD 刻画：消除异构组合的最小公分母损耗**

为了摆脱指数机制只能走 zCDP 核算的限制，本文从有界范围（$\nu$-BR）的定义出发，先利用已有假设检验下界推导出 $\nu$-BR 类机制在所有相邻数据集上逐点紧致的权衡函数 $f(\alpha)$、隐私轮廓 $\delta(\varepsilon)$ 以及主导 PLD 密度 $g_\nu(x)$：

$$f(\alpha)=\frac{1-\alpha}{\alpha e^{\nu}+1-\alpha},\qquad g_{\nu}(x)=\frac{e^{x/2}}{2(e^{\nu/2}-e^{-\nu/2})}\,\mathds{1}_{[-\nu,\nu]}(x)$$

在此基础上，作者进一步利用逆 Mills 比的凸性证明了任意 $\nu$-BR 机制都满足 $\mu$-GDP，其中 $\mu = -2\Phi^{-1}\!\left(\frac{1}{e^{\nu/2}+1}\right)$。一个反直觉但关键的理论发现是：主导 $\nu$-BR 类的 PLD 支集为 $[-\nu,\nu]$，对应的是 $2\nu$-BR 而非 $\nu$-BR（因为没有单个 $\nu$-BR 机制能在所有 $\alpha$ 上同时取到包络下界），这意味着在纯同构 BR 多次组合时 PLD 并非绝对最优，但在以高斯机制为主的异构组合（如 AIM 中高斯占 90% 预算）中，GDP 核算严格紧于 zCDP；在非全自适应的预处理组合中，PLD 同样显著紧于 zCDP。

此外，为了支撑真实的端到端与大规模数据管线，本文在附录 B 补齐了三块可直接接入 `dp_accounting` 的拼图：一是基于 hockey-stick 散度的转换定理，将**任意机制**的隐私轮廓转为 Poisson 子采样版本（突破以往仅支持高斯/拉普拉斯等加性机制的限制）；二是利用 Blackwell 信息定理证明 Threshold Gaussian 等私有分区选择机制可精确表示为高斯机制与失败事件 $(\mathsf{Bern}(\tau),\mathsf{Bern}(0))$ 的乘积主导对；三是给出数据划分上运行 $\nu$-BR 机制的分组隐私（$k\nu$-BR）白盒界，直接服务于递归二分 DP 分位数与多记录用户场景。

**2. 原生 GDP 合成器 AIM-GDP：将全自适应预算切换至高斯原生坐标系**

标准 AIM 在每轮迭代中先用指数机制挑出当前误差最大的边际，再用高斯机制测量该边际并更新概率图模型（PGM），期间根据迭代进展动态退火增大预算，属于典型的全自适应组合。由于原版 AIM 用 zCDP 的 $\rho$ 记账，高斯机制与指数机制的组合曲线存在松弛，导致在同样 $(\varepsilon,\delta)$ 隐私目标下每轮注入的噪声偏大。

AIM-GDP 保留了 AIM 的选择-测量-生成流程和退火逻辑，但把全局预算账本改为可加的平方 GDP 单位 $\mu^2$。具体而言，噪声尺度为 $\sigma_t$ 的高斯测量消耗精确的 $1/\sigma_t^2$，参数为 $\nu_t$ 的指数选择则按前述定理消耗 $b(\nu_t)=\big(2\Phi^{-1}(\frac{1}{e^{\nu_t/2}+1})\big)^2$，初始化与末尾预算收尾时通过其解析逆函数 $b^{-1}(\cdot)$ 反解 $\nu_t$。因为 AIM 将 90% 预算分配给高斯测量，切换为 GDP 记账后不仅直接换来更小的每步噪声和更多有效迭代轮数，还天然获得两项 zCDP 难以直接支持的能力：一是可以直接面向成员推断攻击（MIA）的权衡曲线做**攻击感知校准**（直接校准到目标 TPR/FPR 或攻击优势，无需绕道 $(\varepsilon,\delta)$）；二是支持端到端的紧致隐私审计，并且能以单个高斯 PLD 的形式无缝参与下游复杂管线的 PLD 组合。

**3. 异构组合校准算法 MixCal：用虚拟可加预算桥接权重分配与精确 PLD 核算**

将 DP 分位数、Threshold Gaussian 开放词表发现、AIM-GDP 以及 DP-SGD 串联后，虽然可以用 PLD 卷积精确算出最终的 $(\varepsilon,\delta)$，但反过来给定总目标 $(\varepsilon^\star,\delta^\star)$ 时，PLD 缺乏直观的可加分解方式，无法直接回答「给预处理分 10%、给合成器分 90%」各自该设多大的噪声参数。

MixCal 的解法简洁而通用：先引入一个具备可加性的「虚拟预算」标量 $b$（例如 zCDP 的 $\rho$ 或 GDP 的 $\mu^2$），按预设权重 $w_1,\dots,w_k$（$\sum_i w_i=1$）把 $b$ 线性拆成各组件的份额 $b_i=w_i b$，再分别用各机制对应的解析映射（哪怕是近似映射，如忽略 Threshold Gaussian 极小的 $\tau$ 失败项）把 $b_i$ 换算成噪声参数，随后对整个组合管线运行精确的 PLD 核算得到实际隐私消耗 $\varepsilon(b)$。由于最终隐私保证的正确性**完全由精确 PLD 核算兜底**，外层只需对标量 $b$ 做二分搜索，找到满足 $\varepsilon(b)\le \varepsilon^\star$ 的最大 $b$ 即可。这既保留了按比例分配预算的工程便利，又完整吃到了 PLD 核算的紧致红利，甚至在 ACTG 多模态管线中解锁了仅支持 PLD 核算的 Random Allocation DP-SGD。

### 损失函数 / 训练策略
本工作不改变底层模型的训练损失，核心在于隐私预算分配与核算配置：AIM-GDP 沿用 AIM 的默认超参（最大图模型尺寸 `MAX-SIZE=80MB`、参考步数 $T=16d$、高斯预算占比 $\alpha=0.9$）；端到端混合表格管线中，MixCal 采用 zCDP 作为虚拟预算，分配 10% 给私有预处理（连续列用 4 层递归二分 DP 分位数离散为 16 桶，开放类别列用 Threshold Gaussian 发现词表）、90% 给 AIM-GDP；多模态文本合成复现 ACTG 管线，在 bioRxiv 科学摘要数据上采用 Gemma 3 1B + LoRA（rank=8, $\alpha=16$, dropout=0.05），按 71% / 29% 权重分别分配给 AIM-GDP 与 DP-SGD（batch size 448、512 步/8 epoch、裁剪范数 1、学习率 $3\times 10^{-4}$）。

## 实验关键数据

### 主实验
在 Adult、Fire、Page blocks、Gas 四个标准表格数据集和四个隐私预算 $\varepsilon\in\{0.5,1,2,5\}$（$\delta=10^{-5}$、每组 5 次运行）下的平均边际 TV 误差汇总如下（Table 3）：

| 场景 | 算法 | 1-way 误差 | 2-way 误差 | 3-way 误差 | Full 误差 | 测量边际数 | 运行时间 (s) |
|------|------|-----------|-----------|-----------|-----------|-----------|-------------|
| 离散表格 | AIM (zCDP) | 0.0035 | 0.0224 | 0.0556 | 0.0451 | 40.33 | 399.2 |
| 离散表格 | AIM-GDP (本文) | **0.0033** | **0.0216** | **0.0542** | **0.0439** | 40.68 | 404.6 |
| 端到端混合表格 | AIM (RDP) | 0.0038 | 0.0284 | 0.0763 | 0.0613 | 42.20 | 426.3 |
| 端到端混合表格 | AIM-GDP + MixCal (本文) | **0.0036** | **0.0274** | **0.0746** | **0.0599** | 42.38 | 444.8 |

在多模态文本合成（ACTG 管线，bioRxiv 数据集，$T=512, K=8, \delta=10^{-6}$）中，使用 AIM-GDP + MixCal 的端到端 PLD 核算显著降低了 DP-SGD 所需的噪声乘子 $\sigma_{\mathrm{SGD}}$（Table 4），并带动下游生成摘要的 MAUVE 分数稳定提升：

| 隐私预算 $\varepsilon$ | RDP (Poisson) | PLD (Poisson, 本文) | PLD (Random Alloc., 本文) |
|------------------------|--------------|--------------------|--------------------------|
| 1 | 2.34 | **2.18** | 2.25 |
| 2 | 1.40 | 1.32 | **1.30** |
| 4 | 0.97 | 0.92 | **0.89** |
| 8 | 0.74 | 0.71 | **0.69** |

### 消融实验
除主结果外，论文通过专项分析与对照实验验证了各模块的独立贡献与边界条件：

| 实验维度 | 对照配置 | 关键指标 / 数值 | 说明 |
|----------|---------|----------------|------|
| 攻击感知校准 (Adult) | 标准 $(\varepsilon,\delta)$ 换算 vs. 直接 GDP 风险校准 | 相同攻击优势下效用提升 **51%** | 避免经由 $(\varepsilon,\delta)$ 中转造成的风险界松弛 |
| 端到端隐私审计 | 全自适应 AIM-GDP（10,000 次运行，XGBoost MIA） | 经验下界 $\mu_{\mathrm{emp}}=0.50$ vs. 理论 $\mu=0.53$ | 首次对含数据相关边际选择的完整 AIM 实现紧致审计 |
| Poisson 子采样放大 | 64 个指数机制（16 数值列×4 层 DP 分位数），PLD vs. RDP | $q=1$ 降 $\varepsilon$ **5.6%**；$q=2^{-6}$ 降 **66.7%** | 采样率越低，PLD 空间直接子采样相对 RDP 优势越大 |
| 一维边际测量复用 | 复用预处理信息跳过 1-way 测量 vs. 朴素独立测量 | 1D 有效，但接入完整 AIM 后**无显著差异** | 作者诚实报告为负面结果，说明高维合成瓶颈仍在高阶边际 |

### 关键发现
- **更紧核算带来「即插即用」的无痛收益**：在 Adult（$\varepsilon=1$、25 次运行）诊断实验中，AIM-GDP 每步测量噪声更小、迭代轮数略增（40.68 vs. 40.33），但所选边际集合与原版 AIM 高度一致，证明其完全可作为标准 AIM 的直接替代品，离散场景平均降误 3%，端到端场景平均降误超 2%，计算开销基本持平。
- **GDP 相对 zCDP 的优势取决于高斯预算占比**：理论与数值对照（Fig. 4）清晰界定了适用边界——只有当异构全自适应组合中大部分预算用于高斯机制（如 AIM 默认 90%）时，GDP 才严格紧于 zCDP；若预算以指数机制为主，zCDP 反而更紧。
- **端到端管线的瓶颈在数值列预处理**：与已知离散域相比，端到端管线在以类别列为主的数据集（Adult、Fire）上误差甚至更低，但在以数值列为主的数据集（Page blocks、Gas）上误差上升，说明数值列离散化机制本身仍有较大改进空间。
- **PLD 不仅更紧，还解锁了新算法**：在 ACTG 文本合成中，从 RDP 切到 PLD 不仅让 Poisson 子采样噪声乘子全面下降，还首次支持了只能在 PLD 下分析的 Random Allocation DP-SGD，在 $\varepsilon \in \{2,4,8\}$ 时进一步压低了噪声乘子。

## 亮点与洞察
- **用「虚拟可加预算 + 精确 PLD 二分」解耦权重分配与精确核算**：MixCal 不要求各组件在 PLD 空间具备解析可分性，只把可加预算当作参数化坐标，把严格性完全交给 PLD 核算和外层二分搜索。这种思路可以直接迁移到任意包含多阶段 DP 组件（如私有特征选择 + DP-SGD + 私有模型集成）的复杂系统中。
- **揭示拉普拉斯 PLD 与有界范围 PLD 的混合结构**：附录 A.2 证明标准拉普拉斯机制的 PLD 恰好是随机响应（RR）PLD 与本文推导的 $\nu$-BR PLD 的凸组合，既解释了为何直接用拉普拉斯 PLD 支配 BR 机制会严格偏松，也为理解经典 DP 机制之间的支配关系提供了优雅的几何视角。
- **将合成数据接入攻击感知校准与端到端紧致审计**：把 AIM 升级为原生 GDP 后，无需改动算法骨架便首次实现了针对完整全自适应 AIM 的紧致黑盒/白盒审计（$\mu_{\mathrm{emp}}=0.50$ 逼近理论 $\mu=0.53$），并让从业者能够直接按成员推断攻击风险而非抽象的 $\varepsilon$ 来配置合成数据隐私预算。

## 局限与展望
- **并非在所有 BR 组合场景下都优于 zCDP**：当全自适应组合中指数机制占主导（如交互式统计查询）或同构 BR 机制进行中等以上次数非自适应组合时，本文的 GDP 或 PLD 界可能松于 zCDP 或最优同构界，使用时需结合预算构成选择核算器。
- **MixCal 仍依赖人工设定组件权重**：MixCal 解决了「给定权重怎么紧致校准」的问题，但没有给出如何自动寻找最优权重（如预处理与合成之间 10%/90%、表格与 LLM 之间 71%/29%）的理论或自适应方案。
- **内部仍存在异构性松弛且数值预处理待加强**：AIM-GDP 内部仍混合了指数机制与高斯机制，相比纯高斯内部组件（如用带噪 ArgMax / 高斯替代选择步骤）仍有进一步收紧空间；同时端到端实验中数值列误差上升，未来可探索更高效的私有离散化与多模态长程训练（本文 ACTG 仅训练 8 epoch 而非原文 80 epoch）的完整增益。

## 相关工作与启发
- **vs AIM (McKenna et al., 2022)**：原版 AIM 采用 zCDP 核算全自适应的指数+高斯组合，虽然实现简洁但对高斯机制刻画偏松且难以直接做攻击感知校准或与 DP-SGD 的 PLD 衔接；本文的 AIM-GDP 几乎不改算法逻辑与运行耗时，通过原生 $\mu^2$ 记账在离散与端到端任务上稳定降低 2%–3% 边际误差并解锁端到端审计。
- **vs ACTG (Hu et al., 2026)**：ACTG 将 AIM 与 DP-SGD 串联生成属性条件文本，但受限于 AIM 仅提供 zCDP 保证而不得不退回到较松的 RDP 核算；本文用 AIM-GDP + MixCal 将整条多模态管线统一到 PLD 核算下，既降低了各 $\varepsilon$ 下的 $\sigma_{\mathrm{SGD}}$，又解锁了 Random Allocation 采样。
- **vs Dong et al. (2020) / Harrison & Manurangsi (2026a)**：前者给出了同构非自适应 BR 组合的最优轮廓，后者给出了 BR 机制的精确 zCDP 刻画，但两者都不便于与高斯、子采样、分区选择及 DP-SGD 等异构机制灵活组合；本文牺牲少量纯同构最优性，换取了通用 PLD 卷积与全自适应 GDP 组合的工程与理论统一。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 补齐了有界范围机制的 $f$-DP/GDP/PLD 紧致刻画，并提出简洁通用的 MixCal 校准框架，理论与算法衔接自然。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖离散表格、端到端混合表格、大规模子采样模拟、多模态 LLM 文本合成、攻击感知校准与 10,000 次运行的紧致审计，仅 ACTG 训练轮数缩减为原论文的 1/10。
- 写作质量: ⭐⭐⭐⭐⭐ 问题动机清晰，主文与附录定理、算法伪代码及负面结果（边际复用）交代诚实完整，可读性极佳。
- 价值: ⭐⭐⭐⭐⭐ 代码已开源至 `google/dpsynth` 且兼容 `dp_accounting`，AIM-GDP 与 MixCal 可直接作为现有 DP 合成数据管线的即插即用升级。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Differentially Private Synthetic Data from Sliced Chebyshev Moments](differentially_private_synthetic_data_from_sliced_chebyshev_moments.md)
- [\[ICLR 2027\] Differentially Private Mixing of Public Datasets Improves Private Learning](differentially_private_mixing_of_public_datasets_improves_private_learning.md)
- [\[ACL 2026\] Beyond End-to-End: Dynamic Chain Optimization for Private LLM Adaptation on the Edge](../../ACL2026/llm_safety/beyond_end-to-end_dynamic_chain_optimization_for_private_llm_adaptation_on_the_e.md)
- [\[ACL 2026\] Differentially Private Synthetic Text Generation for Retrieval-Augmented Generation (RAG)](../../ACL2026/llm_safety/differentially_private_synthetic_text_generation_for_retrieval-augmented_generat.md)
- [\[ICML 2025\] POPri: Private Federated Learning using Preference-Optimized Synthetic Data](../../ICML2025/llm_safety/popri_private_federated_learning_using_preference-optimized_synthetic_data.md)

</div>

<!-- RELATED:END -->
