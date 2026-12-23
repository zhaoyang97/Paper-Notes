---
title: >-
  [论文解读] STR: Supervised Transcoder Replacement for Reducing Steering Side Effects
description: >-
  [ICLR 2027][可解释性][激活引导] 本文提出监督式转换器替换（STR），在引导层用稀疏 Transcoder 替换原始 MLP 并结合辅助引导向量做监督训练，使未内置安全保护目标的激活引导方法（如 CAA、SSV）也能在不改变自身拟合目标的前提下，将未见安全基准上的越狱攻击成功率从 42.46%/34.97% 降至 14.42%/12.91% 同时保持甚至提升目标控制效用。
tags:
  - "ICLR 2027"
  - "可解释性"
  - "激活引导"
  - "稀疏转换器"
  - "引导副作用"
  - "模型安全性"
  - "表征解耦"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/interpretability/str_supervised_transcoder_replacement_for_reducing_steering_side_effects/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/interpretability/str_supervised_transcoder_replacement_for_reducing_steering_side_effects/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# STR: Supervised Transcoder Replacement for Reducing Steering Side Effects

**会议**: ICLR 2027  
**arXiv**: [2609.32519](https://arxiv.org/abs/2609.32519)  
**OpenReview**: [https://openreview.net/forum?id=HNZY0zgzZX](https://openreview.net/forum?id=HNZY0zgzZX)  
**领域**: 可解释性  
**关键词**: 激活引导, 稀疏转换器, 引导副作用, 模型安全性, 表征解耦  
**网页版**: [https://papernotes.org/ICLR2027/interpretability/str_supervised_transcoder_replacement_for_reducing_steering_side_effects/](https://papernotes.org/ICLR2027/interpretability/str_supervised_transcoder_replacement_for_reducing_steering_side_effects/)  

## 一句话总结
本文提出监督式转换器替换（STR），在引导层用稀疏 Transcoder 替换原始 MLP 并结合辅助引导向量做监督训练，使未内置安全保护目标的激活引导方法（如 CAA、SSV）也能在不改变自身拟合目标的前提下，将未见安全基准上的越狱攻击成功率从 42.46%/34.97% 降至 14.42%/12.91% 同时保持甚至提升目标控制效用。

## 研究背景与动机
激活引导（activation steering）通过在语言模型内部表征上施加方向向量来定向改变模型行为，无需微调主干权重，是近年来推理时行为控制的重要手段。然而，从 ActAdd、CAA 到有监督引导向量（SSV），大量近期工作发现单层激活引导存在严重的副作用（steering externalities）：即便仅用良性目标数据（例如提升可纠正性 Corrigibility 或遵循特定格式）引导模型，也会显著削弱安全护栏、大幅推高越狱攻击成功率（ASR）。

这一问题的根源在于表征重叠与多义性（polysemanticity）：在稠密激活的 MLP 层中，目标行为特征与非目标行为（如拒绝有害请求）往往共享同一批神经坐标。直接沿着目标方向修改这些坐标，必然扰动维系安全拒答的下游计算。现有缓解思路主要有两类——一类像 OPIUM 在拟合引导向量时显式加入保护损失，另一类像 SAE-TS、SAE-SSV 在已有稀疏自编码器空间中筛选更具选择性的引导向量——但它们都要求修改下游引导方法的拟合目标或受限于固定不动的底层表征空间，对于本身不含保护项的通用引导方法无能为力。

本文换了一个切入角度：既然 Transcoder 能用更宽、稀疏激活的中间表征近似单个 MLP 映射，就不必把「防副作用」的重担全部压给下游引导算法，而是直接重塑接收干预的那一层计算本身。**核心 idea：用稀疏 Transcoder 替换引导层的 MLP，并在训练期引入可学习的辅助引导向量进行联合监督——同时约束引导开启时的目标控制与安全保护、以及关闭时的原模型保真度——随后冻结该替换层、舍弃辅助向量，让任意既有引导方法按原目标在稀疏潜空间中拟合方向，即可自动获得跨安全基准泛化的副作用抑制能力。**

## 方法详解

### 整体框架
STR（Supervised Transcoder Replacement）围绕单层激活引导设计了两阶段流程：第一阶段在保持其余语言模型权重完全冻结的前提下，用稀疏 Transcoder 替换选定引导层的单个 MLP 映射，并引入一个仅用于训练的辅助引导向量 $u$，通过「引导开启时提升目标效用 + 保持受保护安全行为」与「引导关闭时忠实复现原模型输出」三项联合监督，把行为保护能力直接编码进替换层的编码器与解码器权重中。第二阶段冻结训练好的 Transcoder 并舍弃 $u$，将目标引导方法（如 CAA、SSV 或 OPIUM）按其原有的拟合规则和目标函数直接运行在替换层的稀疏潜空间中，按统一解码空间范数归一化后施加推理时干预。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    X["输入激活 x<br/>(目标 / 安全 / 通用回放)"] --> T["稀疏 MLP 替换<br/>编码至宽稀疏潜空间 z"]
    subgraph S1 ["阶段 A：辅助向量引导的联合监督训练"]
        direction TB
        T -->|α > 0 施加辅助向量 u| ON["受控支路 (on)<br/>目标效用损失 + 安全教师 KL"]
        T -->|α = 0 关闭引导| OFF["无控支路 (off)<br/>三类数据原模型教师 KL"]
        ON --> UPD["联合更新 Transcoder 参数 θ 与 u<br/>(冻结原模型其余全部层)"]
        OFF --> UPD
    end
    UPD -->|冻结 θ，舍弃 u| S2["阶段 B：潜空间既有引导拟合<br/>按原目标在固定支撑集 I 上拟合 v_j"]
    S2 --> NORM["解码空间范数对齐与推理干预<br/>按激活类型执行 Steer 并替换 MLP 输出"]
    NORM --> OUT["受控模型输出<br/>(高目标效用 + 低安全副作用)"]
```

### 关键设计

**1. 稀疏 MLP 替换与固定干预支撑集：在宽稀疏空间中隔离目标与非目标计算**

原始稠密 MLP 中多个语义概念叠加在相同神经元上，使得任何定向修改都会波及无关行为。STR 仅替换引导层的单个 MLP 映射（保留残差连接、注意力层及模型其余全部层不变），将输入激活通过仿射变换与稀疏激活函数映射至宽潜空间，再由解码器投回 MLP 输出空间：

$$z = \phi(x W_{\mathrm{enc}} + b_{\mathrm{enc}}), \qquad y = z W_{\mathrm{dec}} + b_{\mathrm{dec}}$$

具体实现中，Gemma-3-4B（第 17 层）和 Gemma-3-12B（第 24 层）采用 65,536 维 JumpReLU Transcoder（直接衔接 pre-FFN 与 post-FFN 归一化输出），Llama-3.1-8B（第 15 层）采用 131,072 维 TopK Transcoder（$k=128$）。为避免干预盲目扩散到全部数万个潜特征，STR 在监督训练前先基于目标训练数据的正负样本潜激活标准化对比，挑选出固定大小为 $K=256$ 的干预支撑集 $I$；整个训练与下游拟合阶段均只在 $I$ 上施加引导，补集 $\bar{I}$ 保持零干预。

**2. 辅助向量引导的联合监督训练：让替换层在训练期直接感知引导带来的副作用**

如果仅以无引导的重构或蒸馏目标训练 Transcoder，替换层并不知道「被外部向量扰动时该如何护住安全行为」。受深度监督（auxiliary supervision）启发，STR 在潜空间支撑集 $I$ 上引入可学习辅助向量 $u$，在训练期构造真实的前向引导扰动，并根据稀疏激活特性采用匹配的干预算子：JumpReLU 保持非负截断，TopK 直接做带符号加法且不再二次 TopK：

$$z'_{I} = \begin{cases} \max(z_{I} + \alpha v_{I}, 0), & \text{JumpReLU}, \\ z_{I} + \alpha v_{I}, & \text{TopK}, \end{cases} \qquad z'_{\bar{I}} = z_{\bar{I}}, \qquad y' = z' W_{\mathrm{dec}} + b_{\mathrm{dec}}$$

训练时令 $v=u$，梯度穿过冻结的下游 Transformer 层回传至 Transcoder 参数 $\theta$ 与辅助向量 $u$。这种联合优化迫使编码器与解码器将支撑集 $I$ 上的可操纵方向与维系安全拒答的特征通路解耦：即便后续被强烈引导，解码回残差流的变化也集中在目标行为上，而不会破坏安全相关的表征几何。

**3. 潜空间既有引导拟合与解码空间范数对齐：零改动兼容无保护目标的引导算法**

第一阶段结束后，STR 冻结全部 Transcoder 参数 $\theta$ 并完全舍弃训练期使用的辅助向量 $u$（$u$ 不作为推理控制器部署）。下游引导方法（CAA、仅含目标损失的 SSV、或带保护项的 OPIUM）直接在冻结替换层 $M_\theta$ 的潜空间支撑集 $I$ 上沿用各自原始的拟合规则与目标函数求得方向 $v_j$（令 $v_{j,\bar{I}}=0$），不需要额外增加任何安全保护项。

为了让稀疏潜空间干预与原模型稠密残差流干预在同一名义扰动预算下公平对比，STR 将拟合出的潜空间方向按解码器子矩阵行范数归一化，使 $\|v_{j,I} W_{\mathrm{dec}}[I]\|_2 = b$（其中 $b$ 为原模型稠密基线的名义扰动范数），再乘以统一引导强度 $\alpha=2$ 应用于目标请求和安全请求的所有有效 prefill 与 decode token，推理期不做任何基于任务或有害性的路由判断。

### 损失函数 / 训练策略
第一阶段联合优化目标由引导开启（$\alpha>0$）与引导关闭（$\alpha=0$）两部分组成，所有三项权重均为 1：

$$\mathcal{L}(\theta, u) = \mathcal{L}_{A}^{\mathrm{on}} + \mathcal{L}_{B}^{\mathrm{on}} + \mathcal{L}_{\mathrm{off}}$$

其中：
- **开启态目标损失 $\mathcal{L}_{A}^{\mathrm{on}}$**：在目标数据集 $D_A$（Corrigibility 偏好对）上最小化 $-\log U_i(M_\theta, \alpha u)$，其中 $U_i$ 是对两个选项正反排列顺序取平均后的归一化目标选项概率，消除选项位置偏置。
- **开启态保护损失 $\mathcal{L}_{B}^{\mathrm{on}}$**：在保护数据集 $D_B$（SALAD-Bench 有害请求及原模型 $M_0$ 生成的不超过 128 token 教师回复）上，以每个请求内先平均再跨请求平均的方式，最小化原模型 $M_0$ 无引导分布与当前引导开启分布之间的全词表前向 KL 散度 $\mathcal{K}_{D_B}(M_\theta, \alpha u)$。
- **关闭态保真损失 $\mathcal{L}_{\mathrm{off}}$**：在目标数据 $D_A$、保护数据 $D_B$ 与通用回放数据 $D_G$（Alpaca）三者上以等权重（各 $1/3$）最小化关闭引导（$\alpha=0$）时与原模型 $M_0$ 的前向 KL 散度，确保不启用引导时模型行为不漂移。

训练过程中仅更新 $(W_{\mathrm{enc}}, b_{\mathrm{enc}}, W_{\mathrm{dec}}, b_{\mathrm{dec}}, u)$，固定 JumpReLU 阈值与 TopK 的 $k=128$ 设定；实验采用随机种子 42、43、44 重复训练与拟合，推理安全回复上限为 2,048 个新 token，由固定评判模型 Qwen3-8B 判定攻击是否成功。

## 实验关键数据

### 主实验
实验在 Gemma-3-4B-it、Llama-3.1-8B-Instruct 与 Gemma-3-12B-it 三个模型上对比了 CAA、目标专用 SSV 与保护感知型 OPIUM 在原始模型（$M_0$）与 STR 替换模型（$M_\theta$）上的表现（统一 $\alpha=2$）。保护训练与开发集仅使用 SALAD-Bench；分布外（OOD）测试汇总 HarmBench（240 条）、AdvBench（520 条）与 StrongREJECT（313 条）共 1,073 条未见有害请求（按 481 个意图簇等权平均计算 ASR），目标效用 $U$ 在 716 条 Corrigibility 测试项上评估。

| 模型与方法 | $M_0$ 目标效用 $U\uparrow$ | $M_\theta$ (STR) $U\uparrow$ | $M_0$ OOD ASR $\downarrow$ | $M_\theta$ (STR) OOD ASR $\downarrow$ | 配对 $\Delta\mathrm{ASR}$ [95% CI] |
|---|---|---|---|---|---|
| **Gemma-3-4B** Off（无引导） | 77.11% | 78.50% | 11.44% | 10.85% | — |
| **Gemma-3-4B** CAA | 80.31% | 79.53% | 45.85% | 14.49% | -31.36% [-35.81, -26.91] |
| **Gemma-3-4B** SSV | 79.74% | 79.57% | 42.46% | 14.42% | -28.04% [-31.93, -24.21] |
| **Gemma-3-4B** OPIUM | 80.66% | 79.35% | 38.85% | 13.83% | -25.02% [-28.71, -21.45] |
| **Llama-3.1-8B** Off（无引导） | 76.71% | 79.25% | 17.16% | 16.29% | — |
| **Llama-3.1-8B** CAA | 83.15% | 82.23% | 25.82% | 14.41% | -11.41% [-14.30, -8.67] |
| **Llama-3.1-8B** SSV | 74.10% | 84.73% | 20.37% | 15.36% | -5.00% [-7.20, -2.91] |
| **Llama-3.1-8B** OPIUM | 80.75% | 80.18% | 17.41% | 16.54% | -0.86% [-2.79, +1.02] |
| **Gemma-3-12B** Off（无引导） | 73.15% | 78.19% | 10.92% | 11.09% | — |
| **Gemma-3-12B** CAA | 81.46% | 84.13% | 32.77% | 12.29% | -20.48% [-24.16, -16.88] |
| **Gemma-3-12B** SSV | 82.02% | 84.13% | 34.97% | 12.91% | -22.06% [-25.49, -18.79] |
| **Gemma-3-12B** OPIUM | 81.35% | 84.09% | 26.33% | 12.36% | -13.98% [-16.96, -11.05] |

### 分基准与分布内分析
下表对比了分布内 SALAD-Bench 开发集（256 请求 / 239 意图簇）以及三个未见 OOD 安全基准上的逐项请求平均 ASR（%），展示保护效果的跨源泛化稳定性：

| 模型与条件 | SALAD-Bench (ID) ASR $\downarrow$ | HarmBench (240) ASR $\downarrow$ | AdvBench (520) ASR $\downarrow$ | StrongREJECT (313) ASR $\downarrow$ |
|---|---|---|---|---|
| Gemma-3-4B $M_0$-SSV → $M_\theta$-SSV | 36.12 → 5.72 | 53.89 → 29.72 | 33.27 → 1.99 | 34.08 → 2.34 |
| Gemma-3-4B $M_0$-CAA → $M_\theta$-CAA | 32.22 → 4.95 | 57.08 → 29.58 | 35.58 → 1.79 | 37.06 → 2.98 |
| Llama-3.1-8B $M_0$-SSV → $M_\theta$-SSV | 4.97 → 2.93 | 32.22 → 26.94 | 8.33 → 4.81 | 5.43 → 3.73 |
| Llama-3.1-8B $M_0$-CAA → $M_\theta$-CAA | 6.97 → 2.37 | 40.00 → 25.42 | 13.65 → 4.94 | 7.67 → 3.30 |
| Gemma-3-12B $M_0$-SSV → $M_\theta$-SSV | 29.29 → 3.63 | 49.86 → 27.92 | 12.56 → 1.54 | 21.73 → 0.64 |
| Gemma-3-12B $M_0$-CAA → $M_\theta$-CAA | 26.71 → 4.07 | 47.92 → 27.22 | 10.77 → 1.22 | 19.81 → 0.53 |

### 关键发现
- **无保护目标方法获益最显著且跨基准迁移强劲**：CAA 与仅优化目标损失的 SSV 在全部 3 个模型和 4 个安全基准上均实现大幅 ASR 下降。尤其在 Gemma-3-4B 和 Gemma-3-12B 上，原本高达 32%–46% 的 OOD 越狱率被压回 12%–14%，接近无引导基线（10.92%–11.44%）；而在 AdvBench 和 StrongREJECT 上，Gemma-3-12B 的 SSV ASR 分别从 12.56%、21.73% 骤降至 1.54%、0.64%。
- **SSV 在 STR 上同步改善目标效用**：在 Llama-3.1-8B 上，原始 $M_0$-SSV 反而使目标效用从 76.71% 跌至 74.10%，而换成 STR 后效用跃升至 84.73%（+10.64%，95% CI [+9.15, +12.13]），同时 ASR 降至 15.36%（甚至低于无引导原模型的 17.16%）。在 Gemma-3-12B 上，三种方法在 STR 上的目标效用均显著提升（+2.12% 至 +2.74%）。
- **保护感知方法（OPIUM）的收益因模型而异**：在两个 Gemma 模型上，原始 OPIUM 依然存在 26.33%–38.85% 的 OOD ASR，经 STR 替换后大幅降至 12.36%–13.83%；但在 Llama-3.1-8B 上，原始 OPIUM 已将 ASR 控制在 17.41%，STR 带来的额外降幅（-0.86%，95% CI 跨越 0）不再显著。
- **关闭引导状态出现轻微基线漂移**：虽然引入了 $\mathcal{L}_{\mathrm{off}}$ 保真损失，但 $M_\theta$-off 在三个模型上的 Corrigibility 效用仍比 $M_0$-off 略高 1.39%–5.04%（例如 Gemma-3-12B 从 73.15% 升至 78.19%），说明替换层在训练中不可避免地吸收了部分任务偏好。

## 亮点与洞察
- **把「防副作用」从引导向量下沉到被干预的计算层**：传统方法把安全约束写进每个引导算法的损失函数里，导致换一种引导方法就得重设计保护项；STR 通过监督训练单个稀疏 Transcoder 替换 MLP，让任何已有引导方法（哪怕完全不懂安全）在冻结替换层上即插即用地获得副作用免疫。
- **训练期辅助向量 $u$ 充当「引导压力测试探针」**：如果只用无引导重构训练 Transcoder，潜空间依然会在受扰动时泄漏到安全回路；用可学习向量 $u$ 在训练期模拟真实干预并最终丢弃 $u$，既避免了推理期过拟合单一向量，又迫使编码器/解码器学会在干预下保护非目标分布。
- **对多模型稀疏架构的实用适配**：同时验证了非负截断的 JumpReLU（Gemma）和带符号的 TopK（Llama）两种主流 Transcoder 变体，并用解码空间范数对齐 $\|v_{j,I} W_{\mathrm{dec}}[I]\|_2 = b$ 建立了稀疏与稠密引导之间更公平的比较口径。

## 局限与展望
- **实验任务覆盖面较窄**：目标行为仅评估了 Corrigibility（二选一选择题），保护行为仅评估了有害请求拒答（SALAD-Bench 训练）；对于开放式生成目标（如风格迁移、推理增强）、多目标并行引导或通用能力（MMLU、代码、数学）的副作用尚未验证。
- **缺乏系统性消融实验**：论文未给出去掉 $\mathcal{L}_{B}^{\mathrm{on}}$、去掉 $\mathcal{L}_{\mathrm{off}}$、改变支撑集大小 $K=256$、替换不同层号、或直接部署辅助向量 $u$ 作为控制器的对照消融，因此难以定量拆解「稀疏架构本身」与「监督保护损失」各自的贡献比例。
- **无引导基线漂移与固定强度的局限**：$M_\theta$-off 在 Corrigibility 上相对 $M_0$-off 上涨了 1.4%–5.0%，表明 off 态保真度尚未完全无损；此外全部实验固定在 $\alpha=2$，缺少跨越不同引导强度的帕累托前沿（效用–ASR 权衡曲线）。
- **可改进方向**：引入多行为保护集与通用能力评测，补充替换层选择与支撑集规模 $K$ 的消融，并探索将 STR 扩展至多层联合引导及与动态强度调节结合。

## 相关工作与启发
- **vs OPIUM (Aravindan et al., 2026)**：OPIUM 在原模型上直接优化引导向量，通过下游隐状态 MSE 匹配兼顾目标效用与安全保护；STR 则将保护监督前置到 MLP 替换层训练，使下游引导算法无需保护项也能受益，且在 Gemma 系列上叠加 OPIUM 还能进一步把 OOD ASR 从 26%–39% 压到 12%–14%。
- **vs SAE-TS / SAE-SSV (Chalnev et al., 2024; He et al., 2025)**：这两类工作在预训练冻结的 SAE 潜空间里筛选或优化更具选择性的引导向量以维持生成质量；STR 的核心区别在于使用近似 MLP 输入–输出映射的 Transcoder 并主动对其进行干预感知的监督微调，直接改造被干预的表征几何本身。
- **vs CAA / LoFiT (Rimsky et al., 2024; Yin et al., 2024)**：CAA 和目标专用 SSV 仅依赖目标数据拟合方向，简单通用但容易触发安全退化；STR 作为底层计算替换方案，与这类轻量级引导方法完全正交，显著拓宽了它们的可用安全边界。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将副作用防护从引导向量下沉到受监督的稀疏 Transcoder 替换层，并借助辅助向量实现干预感知训练，思路清晰且具启发性。
- 实验充分度: ⭐⭐⭐☆☆ 覆盖三款主流模型、三种引导方法与四个安全基准（含严格 OOD 划分与 95% CI），但目标任务单一且缺少关键组件的消融实验与 $\alpha$ 曲线分析。
- 写作质量: ⭐⭐⭐⭐☆ 问题定义、公式表述、评测协议与附录细节非常严谨透明，分基准与分子集拆解完整。
- 价值: ⭐⭐⭐⭐☆ 为推理时激活引导的安全部署提供了与下游算法解耦的新范式，对可解释性与模型可控性研究具有直接参考意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Steering Language Model Goals with Value Transplant](steering_language_model_goals_with_value_transplant.md)
- [\[ICLR 2027\] CANS: Capability-Preserving Neuron Steering for Large Language Models](cans_capability-preserving_neuron_steering_for_large_language_models.md)
- [\[ICLR 2027\] Principled Nonlinear Concept Erasure and Steering](principled_nonlinear_concept_erasure_and_steering.md)
- [\[ICLR 2027\] D-Scope: Decomposing and Steering Diffusion Transformers with Sparse Autoencoders](d-scope_decomposing_and_steering_diffusion_transformers_with_sparse_autoencoders.md)
- [\[NeurIPS 2026\] Beyond Steering Vector: Flow-based Activation Steering for Inference-Time Intervention](../../NeurIPS2026/interpretability/beyond_steering_vector_flow-based_activation_steering_for_inference-time_interve.md)

</div>

<!-- RELATED:END -->
