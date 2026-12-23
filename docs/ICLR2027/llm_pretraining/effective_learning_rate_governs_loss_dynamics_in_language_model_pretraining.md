---
title: >-
  [论文解读] Effective Learning Rate Governs Loss Dynamics in Language Model Pretraining
description: >-
  [ICLR 2027][预训练][有效学习率] 本文揭示了语言模型预训练中的「有效学习率（ELR）坍缩」宏观规律：只要匹配学习率与参数范数的比值（ELR），不同学习率调度和范数控制策略下的训练损失轨迹就会在 $10^{-3}$ 量级上重合，并借此实现了泛函缩放律跨范数控制方法的零重拟合迁移以及对「延迟加速」现象的定量解释与主动调控。
tags:
  - "ICLR 2027"
  - "预训练"
  - "有效学习率"
  - "范数控制"
  - "泛函缩放律"
  - "损失动力学"
  - "延迟加速"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_pretraining/effective_learning_rate_governs_loss_dynamics_in_language_model_pretraining/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_pretraining/effective_learning_rate_governs_loss_dynamics_in_language_model_pretraining/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Effective Learning Rate Governs Loss Dynamics in Language Model Pretraining

**会议**: ICLR 2027  
**arXiv**: [2608.24814](https://arxiv.org/abs/2608.24814)  
**领域**: 预训练  
**关键词**: 有效学习率, 范数控制, 泛函缩放律, 损失动力学, 延迟加速  
**网页版**: [https://papernotes.org/ICLR2027/llm_pretraining/effective_learning_rate_governs_loss_dynamics_in_language_model_pretraining/](https://papernotes.org/ICLR2027/llm_pretraining/effective_learning_rate_governs_loss_dynamics_in_language_model_pretraining/)  

## 一句话总结
本文揭示了语言模型预训练中的「有效学习率（ELR）坍缩」宏观规律：只要匹配学习率与参数范数的比值（ELR），不同学习率调度和范数控制策略下的训练损失轨迹就会在 $10^{-3}$ 量级上重合，并借此实现了泛函缩放律跨范数控制方法的零重拟合迁移以及对「延迟加速」现象的定量解释与主动调控。

## 研究背景与动机
在大语言模型（LLM）预训练中，除学习率（LR）与批大小外，参数范数控制已成为另一条关键的优化轴，涵盖以权重衰减（Weight Decay）为代表的隐式调控，以及 Hyperball、谱球约束（SSO）等显式球面约束方法。这些机制不仅能改善训练稳定性与跨尺度超参迁移，还常显著重塑损失曲线并在训练后期带来更低的收敛损失。然而，现有实践往往将学习率调度与范数控制视作彼此独立的超参维度分别调优，缺少统一的动力学视角来回答一个基本问题：范数控制究竟是否引入了支配训练损失动力学的独立自由度？

在经典优化理论中，有效学习率（Effective Learning Rate, ELR，即学习率与权重范数之比）通常建立在网络满足严格尺度不变性（$\mathcal{L}(c\mathbf{W}) = \mathcal{L}(\mathbf{W})$）的假设之上。但现代 Transformer 并不具备这种对称性：Pre-Norm 残差块对恒等路径与残差路径的缩放响应不同，Attention 的 $W_V W_O$ 乘积呈二次缩放，SwiGLU 包含非齐次激活与门控乘积，词嵌入与输出头还会改变残差流尺度及 Softmax 温度，更何况还存在可学习的归一化增益参数。因此，ELR 能否在缺乏严格尺度不变性的真实 LLM 预训练中充当精确的动力学坐标，以及它是否足以中介权重衰减与 Hyperball 等实用范数控制方法的全部损失效应，此前并无定量的系统验证。

本文从受控干预实验切入，在固定初始化与数据顺序的前提下，解耦学习率轨迹与参数范数轨迹，并在跨架构、跨优化器与跨范数控制机制的场景下逐层检验 ELR 的解释力与预测力。**核心 idea：在 LLM 预训练的损失动力学层面，学习率调度与范数控制并非独立自由度，而是共同实现同一有效学习率（ELR）轨迹的不同手段；以 ELR 替代名义学习率作为统一坐标，不仅能使不同配置下的损失曲线发生高精度坍缩，还能让泛函缩放律（FSL）跨范数控制方法直接迁移，并定量解释与调控范数控制引发的「延迟加速」现象。**

## 方法详解

### 整体框架
本文并非提出一个新的网络结构或优化器，而是构建了一套从「宏观规律验证 → 边界条件剖析 → 预测律迁移 → 主动调度调控」的定量研究框架。首先，针对直接更新类优化器与球面约束类优化器给出统一的 ELR 定义，并设计「预设 ELR 范数投影」与「参考运行仅调 LR」两套配对受控匹配协议，在相同随机种子下检验 ELR 坍缩及实用范数控制的中介效应；随后通过归一化与调制频率消融界定高精度坍缩的成立条件；接着将泛函缩放律（FSL）的输入坐标由名义 LR 替换为 ELR，测试跨范数控制机制的零重拟合迁移；最后利用 elr-FSL 的信号—噪声分解阐明「延迟加速」的时序机制，并将其转化为可操作的 ELR 导向范数调控策略。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["预训练配置<br/>相同初始化与数据顺序"] --> B["ELR 定义与跨优化器匹配协议<br/>预设范数投影 / 仅调 LR 追踪"]
    B --> C["坍缩边界探测<br/>归一化设计与 LR-范数调制时间尺度"]
    B --> D["基于 ELR 的泛函缩放律<br/>elr-FSL 跨范数控制零重拟合迁移"]
    D --> E["延迟加速的 ELR 解析与调控<br/>信号-噪声分解与后期范数加速增长"]
```

### 关键设计

**1. ELR 定义与跨优化器匹配协议：解耦学习率与参数范数的受控实验设计**

要检验学习率与参数范数是否仅通过其比值支配损失动力学，首要难点在于不同优化器对更新步长的参数化方式不同，不能直接套用单一公式。对于学习率 $\eta_k$ 直接乘以未缩放更新量 $\mathbf{U}_k$ 的常规优化器（如 AdamW、Muon、Signum），矩阵参数 $\mathbf{W}_k$ 在第 $k$ 步的有效学习率定义为 $\eta_k^{\mathrm{eff}} \coloneqq \eta_k / \|\mathbf{W}_k\|_F$。而 Hyperball 每步先将更新量归一化到半径 $R$ 的球面、再将更新后的参数投影回同一球面，即 $\mathbf{W}_{k+1} = \texttt{Norm}_R(\mathbf{W}_k - \eta_k \texttt{Norm}_R(\mathbf{U}_k))$，其中 $\texttt{Norm}_R(\mathbf{Q}) \coloneqq R\mathbf{Q}/\|\mathbf{Q}\|_F$。由于投影前乘在 $\mathbf{U}_k$ 上的等效步长为 $\tilde{\eta}_k = \eta_k R / \|\mathbf{U}_k\|_F$ 且权重范数恒为 $R$，Hyperball 对应的 ELR 化简为：

$$\eta_k^{\mathrm{eff}} = \frac{\tilde{\eta}_k}{\|\mathbf{W}_k\|_F} = \frac{\eta_k}{\|\mathbf{U}_k\|_F}$$

基于上述统一定义，作者在预热结束后的第 $k_0$ 步起设计了两套配对干预协议，且每组对比严格共享初始化与数据顺序种子。第一套是**预设 ELR 匹配协议**：给定参考运行诱导的 ELR 轨迹 $\{\eta_k^{\mathrm{eff}}\}$，对比运行采用截然不同的学习率曲线（如线性上升、线性下降、正弦波动），每步按 $\rho_k \coloneqq \eta_k / \eta_k^{\mathrm{eff}}$ 计算目标范数并在优化器更新后强制球面投影至 $\rho_{k+1}$，从而在 LR 与范数迥异的条件下精确复现同一 ELR 轨迹。第二套是**参考运行仅调 LR 协议**：用于检验权重衰减与 Hyperball 等实用范数控制方法——保留对比运行自身的范数控制机制不加干预，仅在每步按参考运行的 ELR 动态调整对比运行的学习率（常规优化器取 $\eta_k^B = \eta_k^{\mathrm{eff},A}\|\mathbf{W}_k^B\|_F$，Hyperball 取 $\eta_k^B = \eta_k^{\mathrm{eff},A}\|\mathbf{U}_k^B\|_F$）。若仅调 LR 即可复现目标损失曲线，则直接证明实用范数控制对损失的作用主要经由其诱导的 ELR 中介。

为定量评估轨迹重合度，本文对原始训练损失先做衰减系数 $\alpha_{\mathrm{EMA}}=0.99$ 的指数移动平均平滑，定义单步损失残差 $r_k \coloneqq L_k - L_k^{\mathrm{ref}}$ 及预热后窗口 $\mathcal{T}$ 上的平均坍缩误差 $\Delta_{\mathrm{coll}} \coloneqq \frac{1}{|\mathcal{T}|}\sum_{k\in\mathcal{T}} |r_k|$，并以改变初始化或数据顺序种子产生的成对平均轨迹差异 $\Delta_{\mathrm{stoch}}$ 作为内部标尺。

**2. 坍缩边界探测：区分静态尺度不变性与动态坍缩条件**

由于 Transformer 并非严格尺度不变，高精度 ELR 坍缩并非架构对称性的平凡推论。为弄清究竟是哪些因素决定了坍缩精度，作者围绕模型归一化结构与 LR—范数联合变化的时间尺度进行了系统消融。在归一化维度，作者依次从默认配置（注意力后接 QK-Norm + 块前带可学习增益的 RMSNorm）中移除 QK-Norm，再进一步冻结全部 RMSNorm 增益参数。结果呈现出极具启发性的反直觉现象：冻结 RMSNorm 增益在静态参数化意义上反而让网络更接近尺度不变，却使坍缩误差大幅恶化，表明高精度 ELR 坍缩依赖训练过程中的某种动态补偿机制，而非静态尺度对称性。

在时间尺度维度，作者从 WSD 参考学习率出发，引入正弦调制因子 $s_m(k) = 1 + 0.5\sin(2\pi m k / N)$，同步乘在学习率与目标范数上以保持 ELR 轨迹严格不变，通过调节总训练步数 $N$ 内的振荡周期数 $m$ 来改变 LR—范数联合变化的快慢。实验发现误差随频率 $m$ 单调上升，且残差以施加频率 $m$ 发生周期性振荡而非系统性发散，进一步印证了网络内部存在具有有限响应时间尺度的动态补偿过程。

**3. 基于 ELR 的泛函缩放律（elr-FSL）：实现跨范数控制机制的零重拟合迁移**

成对轨迹重合只能说明单条曲线可以对齐，尚不足以证明不同范数控制方法服从同一条可预测的缩放律。原版泛函缩放律（lr-FSL）基于名义学习率序列定义内禀训练时间 $t_k = \sum_{j=0}^k \eta_j$，将训练损失分解为不可约损失、随 $t_k$ 幂律下降的信号学习项以及随历史步长记忆核累积的优化噪声项。当跨越不同范数控制体制（尤其是从无权重衰减/常规权重衰减切换到 Hyperball）时，名义学习率与真实有效步长严重脱节，导致 lr-FSL 产生巨大系统性偏差。

受 ELR 坍缩启发，本文保持函数形式完全不变，仅将速率输入从 $r_k^{\mathrm{lr}} = \eta_k$ 替换为 $r_k^{\mathrm{elr}} = \eta_k / n_k$（常规训练中 $n_k$ 取参数 Frobenius 范数，Hyperball 中取预热后平均更新范数），得到 elr-FSL：

$$\widehat{L}_k = L_\infty + C_1(B_1 + t_k^{\mathrm{eff}})^{-a_1} + C_2 \sum_{j=0}^{k}(B_2 + t_k^{\mathrm{eff}} - t_j^{\mathrm{eff}})^{-a_2}\left(\eta_j^{\mathrm{eff}}\right)^2, \qquad t_k^{\mathrm{eff}} = \sum_{j=0}^{k} \eta_j^{\mathrm{eff}}$$

在拟合时，7 个参数 $(L_\infty, C_1, B_1, a_1, C_2, B_2, a_2)$ 仅在非 Hyperball 轨迹（$\lambda \in \{0, 0.1\}$）上拟合，随后不经任何重拟合直接预测未见过的 Hyperball 轨迹，从而检验 ELR 能否作为跨范数控制体制的通用预测坐标。

**4. 延迟加速的 ELR 解析与调控：早积累、晚显现的信号—噪声机制**

在 LLM 预训练中，带权重衰减或 Hyperball 的运行常在早期损失高于无正则基线，却在训练末期反超并取得更低的最终损失，本文将其命名为「延迟加速（Delayed Acceleration）」。借助 elr-FSL，这一现象获得了清晰解释：无权重衰减时参数范数持续增长，导致 ELR 过早衰减；权重衰减与 Hyperball 抑制了范数增长，从而在前期维持了更高的 ELR。更高的 ELR 一方面加速累积有效训练时间 $t_k^{\mathrm{eff}}$、压低信号项 $S(t_k^{\mathrm{eff}})$，另一方面通过 $(\eta_j^{\mathrm{eff}})^2$ 注入更多优化噪声，暂时掩盖了信号学习优势。直到末期学习率退火、新噪声注入骤减且历史噪声被记忆核逐步遗忘，前期积累的信号优势才在损失曲线上显现出来——即「早积累、晚显现」。

这一机制直接导出了可操作的调控原则：若想进一步压低最终损失，无需全程维持更小的参数范数，只需在前期保持高 ELR、在末期让 ELR 衰减得更充分。作者在共享学习率调度下构造了一个 ELR 导向的显式范数调度——前期贴近 $\lambda=0.3$ 权重衰减运行的范数轨迹，末期反而主动加速增大参数范数以压低后期 ELR——成功在保持延迟加速的同时取得了低于 $\lambda=0.3$ 权重衰减基线的最终损失。

### 损失函数 / 训练策略
所有语言模型实验均采用标准自回归交叉熵损失，默认批大小 $B=128$、序列长度 1024，采用 WSD（Warmup–Stable–Decay）学习率调度。优化器超参统一为 AdamW（$\beta_1=0.9, \beta_2=0.95$）、MoonShot 版 Muon（$\beta=0.95$）与 Signum（$\beta=0.95$），除显式标注权重衰减的实验外默认 $\lambda=0$。elr-FSL 拟合在 42,000 步（含 1,000 步预热）的 Llama-124M 轨迹上进行，剔除前 2,000 步并用 800 步 Adam 加 10 步 L-BFGS 联合优化 7 个参数。视觉泛化验证在 ImageNet-1K（$64\times 64$）上以 FP32、批大小 512 训练 9.8M Pre-Norm ViT 共 50,000 步。

## 实验关键数据

### 主实验

**表 1：预设 ELR 匹配在跨架构、跨规模、跨数据集与跨优化器上的坍缩误差（Table C.1 汇总，共 26 组对比，中位数 $2.5\times 10^{-3}$，全部 $< 5\times 10^{-3}$）**

| 验证场景 | 模型 | 数据集 | 优化器 | 线性上升 $\Delta_{\mathrm{coll}}$ ($\times 10^{-3}$) | 线性下降 $\Delta_{\mathrm{coll}}$ ($\times 10^{-3}$) | 正弦波动 $\Delta_{\mathrm{coll}}$ ($\times 10^{-3}$) |
|---|---|---|---|---|---|---|
| 稠密 Llama | Llama-124M | FineWeb | AdamW | 1.8 | 2.5 | 2.6 |
| 稀疏 MoE | Qwen3-MoE 586M | FineWeb | AdamW | 3.0 | 4.1 | 3.3 |
| 1B 规模压力测试 | Llama-1B | FineWeb | AdamW | 2.0 | 2.0 | — |
| 稠密 Qwen3 | Qwen3-145M | FineWeb | AdamW | 1.2 | 1.9 | 2.7 |
| 线性注意力 | KDA-127M | FineWeb | AdamW | 0.9 | 1.7 | 3.2 |
| 跨数据集 (C4) | Qwen3-145M | C4 | AdamW | 2.1 | 2.1 | 2.5 |
| 跨数据集 (OWT) | Qwen3-145M | OpenWebText | AdamW | 3.5 | 3.4 | 3.5 |
| 跨优化器 (Signum) | Llama-124M | FineWeb | Signum | 4.8 | 1.6 | 4.9 |
| 跨优化器 (Muon) | Llama-124M | FineWeb | Muon | 1.3 | 1.8 | 2.5 |
| 视觉 Transformer | ViT-9.8M | ImageNet-1K | AdamW | 3.16–3.19（三调度均值 3.18） | — | — |

注：作为内部精度标尺，Llama-124M（FineWeb, AdamW）仅改变初始化种子的运行间差异为 $\Delta_{\mathrm{stoch}}(\text{init}) = 1.11\times 10^{-2}$，仅改变数据顺序种子为 $\Delta_{\mathrm{stoch}}(\text{data-order}) = 1.62\times 10^{-2}$；上述 Llama-124M 的 ELR 坍缩误差比随机种子波动小 4.3–9.0 倍。

**表 2：泛函缩放律（FSL）跨范数控制方法的零重拟合迁移误差（Llama-124M, FineWeb, Adam，仅用非 Hyperball 运行拟合）**

| 评测划分 | 轨迹数 | lr-FSL RMSE ↓ | elr-FSL RMSE ↓ | 误差比 $\mathrm{RMSE}_{\mathrm{lr}} / \mathrm{RMSE}_{\mathrm{elr}}$ ↑ |
|---|---|---|---|---|
| Fit（拟合集，wd=0/0.1） | 4 | 0.0183 | **0.0131** | 1.40× |
| ID：未见 LR 调度（wd=0/0.1） | 4 | 0.0239 | **0.0133** | 1.80× |
| OOD：未见 Hyperball（整体均值） | 2 | 0.2508 | **0.0212** | **11.83×** |
| — 其中 Hyperball + cosine | 1 | 0.1353 | **0.0241** | 5.61× |
| — 其中 Hyperball + WSD-10% | 1 | 0.3662 | **0.0183** | 19.96× |

### 消融实验

**表 3：归一化设计、调制时间尺度与实用范数控制仅调 LR 干预结果（除 ViT 外均为 Llama-124M, FineWeb）**

| 实验类别 | 配置 / 干预方向 | 平均坍缩误差 $\Delta_{\mathrm{coll}}$ ($\times 10^{-3}$) | 说明 |
|---|---|---|---|
| 归一化消融（LLM） | 默认（QK-Norm + 可学习 RMSNorm 增益） | 2.3 | 三种非恒定 LR 调度均值 |
| 归一化消融（LLM） | 去掉 QK-Norm（保留可学习增益） | 5.2 | 训练仍稳定，但坍缩误差增至 2.26× |
| 归一化消融（LLM） | 去掉 QK-Norm + 冻结 RMSNorm 增益 | 18.4 | 静态更接近尺度不变，误差反增至 3.5× |
| 归一化消融（ViT） | 默认 → 去 QK-Norm → 冻结增益 | 3.18 → 3.90 → 6.46 | 视觉 Transformer 上呈现相同单调退化顺序 |
| 时间尺度消融 | 正弦调制周期 $m=2 \to 32$ | 2.8 → 7.5 | 误差随频率单调增大，残差按施加频率振荡 |
| 实用范数控制（仅调 LR） | AdamW：$\lambda=0.1$ 目标，$\lambda=0$ 适配 LR | 4.8 | 不干预范数，仅调 LR 即可复现权重衰减轨迹 |
| 实用范数控制（仅调 LR） | Muon：MuonH 目标，MuonW 适配 LR | 1.2 | 统计步数 $\ge 7.5\mathrm{k}$（避开初始瞬态） |
| 实用范数控制（反向） | Muon：MuonW 目标，MuonH 适配 LR | 2.5 | 反向匹配同样精确，且冻结增益会退化至 $10^{-2}$ |

### 关键发现
- **归一化增益的动态补偿效应最令人意外**：移除 QK-Norm 使 Llama-124M 的坍缩误差从 $2.3\times 10^{-3}$ 增至 $5.2\times 10^{-3}$，再冻结 RMSNorm 增益更飙升至 $1.84\times 10^{-2}$（且在仅调 LR 的权重衰减干预实验中同样恶化到 $10^{-2}$ 量级）。这直接排除了「静态尺度不变性」作为完整解释，说明可学习增益在动态中起到了吸收尺度失配的关键作用。
- **快速联合调制诱发短时振荡而非长期发散**：当 LR 与范数同步高频振荡（$m$ 从 2 增至 32）时，坍缩误差从 $2.8\times 10^{-3}$ 升至 $7.5\times 10^{-3}$，且残差紧密跟随外加频率振荡，说明动态补偿机制存在有限的响应时间尺度。
- **WSD 退火窗口长度直接验证了延迟加速的时序机制**：在 Llama-135M（FineWeb）的受控 WSD 实验中，退火比例为 0.1 时 $\lambda=0.1$ 的低噪声期过短，结束时仍未反超 $\lambda=0$；将退火比例拉长至 0.3 后，积累的噪声得以遗忘，$\lambda=0.1$ 顺利在退火期反超并获得更低的最终损失。

## 亮点与洞察
- **将「学习率调度 + 范数控制」降维为统一的 ELR 坐标**：类似热力学中质量与体积通过比值「密度」支配宏观性质，本文证明在损失动力学层面无需把 LR、权重衰减和球面约束拆成孤立旋钮，而应先设计目标 ELR 轨迹，再选择稳定、易实现的 LR 与范数控制组合去实现它。
- **打破「固定增益更尺度不变所以更精确」的直觉误区**：通过嵌套归一化消融与反向 LR 干预，清晰揭示了现代 Transformer 中的 ELR 坍缩是带有有限响应时间尺度的动态涌现现象，而非传统理论里的精确代数对称性。
- **可直接迁移的「ELR 优先」预训练与超参迁移思路**：在做跨尺度超参迁移（如 $\mu$P 与权重衰减联合调参）或构造混合范数调度时，可将两步解耦——第一步用 elr-FSL 预测目标规模下的最优 ELR 轨迹，第二步在满足数值稳定与显存/通信约束的前提下用 LR 调度或末期范数增长加以实现。

## 局限与展望
- **结论目前限定于训练损失动力学**：作者明确指出，ELR 匹配带来的损失轨迹重合并不自动保证参数空间、内部表征或下游评测指标完全一致，未来需要检验 ELR 坍缩是否延伸至下游任务能力与泛化特性。
- **微观动力学机理尚未闭合**：为什么可学习 RMSNorm 增益与 QK-Norm 能显著压缩坍缩误差、其动态补偿的有限时间尺度由哪些超参决定，目前仍停留在现象学界定层面，缺乏解析理论推导。
- **实验规模与超参边界仍有拓展空间**：主体实验集中在 124M–1B 参数量级（FSL 迁移与延迟加速主要在 124M/135M 上完成），且 MuonH 仅调 LR 匹配在起始大步长阶段存在明显瞬态偏差（前 7.5k 步被排除在均值统计外）；在数十亿至百亿参数、更长 token 预算以及混合精度训练下的高精度边界值得进一步验证。

## 相关工作与启发
- **vs 经典尺度不变 ELR 理论（van Laarhoven, 2017; Li et al., 2020）**: 经典工作依托 $\mathcal{L}(c\mathbf{W})=\mathcal{L}(\mathbf{W})$ 的精确对称性推导有效步长；本文证明在严格破缺尺度不变性的现代 Transformer 中，ELR 仍以 $10^{-3}$ 精度支配全轨迹损失，且精度反而依赖打破对称性的可学习归一化增益。
- **vs 权重衰减的 ELR 近似观测（D'Angelo et al., 2024; Li et al., 2025b）**: 前人已观察到无权重衰减时调高 LR 可近似复现权重衰减效果，或匹配稳态代理量 $\eta\lambda$ 可在后期对齐损失；本文将之推进为覆盖全训练轨迹、跨架构/优化器/显式球面约束（Hyperball）的 $10^{-3}$ 量级定量定律，并厘清了成立条件。
- **vs 原版泛函缩放律（Li et al., 2025a）与同期工作（Yang et al., 2026; Xiao et al., 2026）**: 原版 lr-FSL 在跨范数控制机制时失效，本文用 ELR 替换坐标实现零重拟合 OOD 迁移并解释了延迟加速；与同期研究 ELR 标度律（Yang et al.）及 Muon 角 ELR（Xiao et al.）相比，本文更系统地建立了全轨迹坍缩定律、边界消融与预测律迁移。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将 LLM 预训练中分散的 LR 调度、权重衰减与 Hyperball 统一到 ELR 宏观规律之下，并发现归一化增益对坍缩精度的反直觉动态作用。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 Dense/MoE/线性注意力/ViT、100M–1B 规模、多数据集与 AdamW/Muon/Signum 优化器，辅以种子波动标尺、反向干预与零重拟合 OOD 迁移。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑递进极其清晰，从现象确立、边界消融到预测律迁移与延迟加速调控环环相扣，图表与定量指标规范严谨。
- 价值: ⭐⭐⭐⭐⭐ 为「ELR 优先」的预训练调度设计与跨尺度超参迁移提供了简洁而可操作的底层坐标。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Training Dynamics Underlying Language Model Scaling Laws: Loss Deceleration and Zero-Sum Learning](../../ACL2025/llm_pretraining/training_dynamics_underlying_language_model_scaling_laws_loss_deceleration_and_z.md)
- [\[ICLR 2027\] Matryoshka Language Model Suites](matryoshka_language_model_suites.md)
- [\[ICLR 2027\] Nested Sparsity for Scalable Pretraining and Continual Learning](nested_sparsity_for_scalable_pretraining_and_continual_learning.md)
- [\[ICLR 2027\] CORTEX: Learning to Share and Specialize in Dense Language Models](cortex_learning_to_share_and_specialize_in_dense_language_models.md)
- [\[ICLR 2027\] Latent Taxonomies: How Property Induction Develops in Language Model Pre-training](latent_taxonomies_how_property_induction_develops_in_language_model_pre-training.md)

</div>

<!-- RELATED:END -->
