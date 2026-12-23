---
title: >-
  [论文解读] Revisiting Tabular Deep Regression: Objectives and the Limits of Global Early Stopping
description: >-
  [ICLR 2027][表格深度回归] 本文在 41 个表格回归数据集上系统重评了 18 种回归目标函数，发现分位数损失跨骨干网络最稳定地优于精调 MSE，并揭示异方差数据下不同噪声区域的最佳停止轮次冲突限制了全局早停，进而提出带输入相关平滑的自适应分位数回归目标 AdaQR 以缓解该冲突。 尽管深度学习在表格数据上发展迅速…
tags:
  - "ICLR 2027"
  - "表格深度回归"
  - "分位数损失"
  - "异方差噪声"
  - "全局早停"
  - "自适应平滑"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/others/revisiting_tabular_deep_regression_objectives_and_the_limits_of_global_early_sto/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/others/revisiting_tabular_deep_regression_objectives_and_the_limits_of_global_early_sto/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Revisiting Tabular Deep Regression: Objectives and the Limits of Global Early Stopping

**会议**: ICLR 2027  
**arXiv**: [2610.13909](https://arxiv.org/abs/2610.13909)  
**OpenReview**: [https://openreview.net/forum?id=wfkAb1ORCz](https://openreview.net/forum?id=wfkAb1ORCz)  
**代码**: [https://github.com/yandex-research/tabular-regression](https://github.com/yandex-research/tabular-regression)  
**领域**: 其他  
**关键词**: 表格深度回归, 分位数损失, 异方差噪声, 全局早停, 自适应平滑  
**网页版**: [https://papernotes.org/ICLR2027/others/revisiting_tabular_deep_regression_objectives_and_the_limits_of_global_early_sto/](https://papernotes.org/ICLR2027/others/revisiting_tabular_deep_regression_objectives_and_the_limits_of_global_early_sto/)  

## 一句话总结
本文在 41 个表格回归数据集上系统重评了 18 种回归目标函数，发现分位数损失跨骨干网络最稳定地优于精调 MSE，并揭示异方差数据下不同噪声区域的最佳停止轮次冲突限制了全局早停，进而提出带输入相关平滑的自适应分位数回归目标 AdaQR 以缓解该冲突。

## 研究背景与动机
尽管深度学习在表格数据上发展迅速，但在回归任务中究竟该用什么损失函数仍缺乏统一共识。近年来涌现了大量替代均方误差（MSE）的目标函数，涵盖鲁棒损失、高斯平滑分箱（如 HL-Gaussian、Soft Binning）、条件分布建模（如高斯 NLL、MDN、分位数回归、自回归离散解码）以及表示正则化（如 Ordinal Entropy、ROT-REG），但不同论文各自采用不同的数据集、骨干架构与超参调优协议，使得实践中很难判断哪些方法能真正稳定超越精调后的 MSE 基线。

作者首先在 41 个 BeyondArena 表格数据集上统一采用 100 轮 Optuna 调参与 Muon 优化器重评了 18 种目标函数，确认绝大多数方法无法稳定胜过精调 MSE，唯有高斯平滑分箱和分位数回归在 MLP 上脱颖而出，且分位数回归在 TabPack、RealMLP、TabM 等现代表格骨干上最稳健。然而，即使换用了能够灵活拟合异方差条件分布的分位数损失，标准训练中仍存在一个更深层的优化矛盾：表格数据普遍存在随输入变化的异方差目标噪声，高噪声区域会更早开始过拟合，而低噪声区域此时尚未充分拟合，因此按整体验证集误差选取的单一全局早停检查点，本质上只是在不同不确定性区域之间做妥协。

面对这一无法靠分布表达能力单独解决的训练动态错位，直接按不确定性分组保存并路由多个检查点虽然能验证性能损失，但推理开销与存储成本使其难以落地。本文的切入点是把不确定性感知直接融入训练目标本身。**核心 idea：将分位数损失在能量距离（Energy Distance）视角下的点质量目标替换为方差由输入预测的高斯平滑分布，配合线性尺度惩罚形成自适应分位数回归（AdaQR），在高不确定性区域自动施加更强平滑以延缓过拟合，从而缓解全局早停的轮次冲突。**

## 方法详解

### 整体框架
本文包含三个递进部分：先以统一协议完成多目标、多骨干的表格回归基准评测并筛出分位数损失；再借助合成对照与真实数据分组早停实验量化异方差引起的最佳停止轮次错位；最后在分位数回归头上并行增加一个输入相关的平滑尺度预测标量，构建 AdaQR 训练目标（并在 RealMLP 上补充辅助尺度正则化形成 AdaQR†）。训练时同时优化分位数网格与平滑尺度，推理时丢弃平滑尺度头、直接对预测分位数取均值输出标量预测，不增加任何测试时开销。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["表格输入 x 与标准化目标 y"] --> B["表格 DNN 骨干<br/>MLP / TabPack / RealMLP / TabM"]
    B --> C["统一协议重评与异方差诊断<br/>筛出分位数损失并定位早停错位"]
    B --> D["自适应分位数平滑目标 AdaQR<br/>并行输出 N 个分位数与输入相关尺度"]
    D --> E["能量距离平滑损失 + 尺度惩罚<br/>高噪声样本自动获得更强平滑"]
    E -->|RealMLP 启用| F["辅助尺度正则化 AdaQR†<br/>用高斯 CRPS 校准分位跨度与平滑尺度"]
    E -->|推理阶段| G["仅对预测分位数取均值<br/>零额外测试开销"]
    F -->|推理阶段| G
```

### 关键设计

**1. 统一协议重评与异方差早停诊断：剥离调参偏差并量化不同噪声区域的轮次错位**

为了排除前人对比中优化器与调参预算不统一带来的噪声，作者在 41 个 BeyondArena 数据集上以相同预处理、Muon 优化器、100 次 Optuna TPE 调参和 15 个随机种子重评 18 种回归目标，并将胜出的 HL-Gaussian 与分位数损失迁移至 TabPack、RealMLP 和 TabM。随后针对最稳健的分位数损失，作者设计了两组诊断实验：其一构造同输入、同干净函数但分别注入异方差与同方差训练噪声的合成数据集，绘制不确定性曲线观察各轮次测试误差变化，发现异方差下早轮次更利于高噪声样本、晚轮次更利于低噪声样本，而同方差对照中该现象消失；其二在真实数据集上用训练集拟合的高斯 NLL CatBoost 估计每个样本的不确定性，按验证集分位数划分 $K$ 个等大队列分别选最佳验证检查点，并以同尺寸随机分组作为消除验证集缩水偏差的对照，从而把「停止轮次错位」导致的真实性能损失量化出来。

**2. 自适应分位数平滑目标 AdaQR：用输入相关高斯能量距离在高噪声区延缓过拟合**

标准分位数损失在等距分位网格下近似等价于连续分级概率评分（CRPS），即预测分布与真实标签处的狄拉克点质量 $\delta_y$ 之间平方能量距离的一半。这种点质量监督让高噪声区域的单次随机标签实现产生过强梯度，从而过早过拟合。AdaQR 将点质量替换为以标签为中心、方差随输入自适应预测的高斯分布 $\mathcal{N}(y, \sigma_l(x)^2)$，并加上线性正则项 $\lambda \sigma_l$ 防止平滑尺度无限膨胀：

$$\mathcal{L}(F, y, \sigma_l) = \frac{1}{2}\mathcal{D}^2\bigl(F, \mathcal{N}(y, \sigma_l^2)\bigr) + \lambda \sigma_l$$

按 $N$ 个预测分位数 $q_i$（对应分位点 $\tau_i$）展开后，目标具有闭式表达式，其中 $\Phi$ 为标准正态 CDF：

$$\frac{1}{N}\sum_{i=1}^{N}\left((q_i - y)\left(2\Phi\!\left(\frac{q_i - y}{\sigma_l}\right)-1\right) + \frac{2\sigma_l}{\sqrt{2\pi}}e^{-\frac{(q_i - y)^2}{2\sigma_l^2}}\right) - \frac{1}{N}\sum_{i=1}^{N}(2\tau_i - 1)q_i - \frac{\sigma_l}{\sqrt{\pi}} + \lambda \sigma_l$$

理论上，在高斯噪声与足够密分位网格等假设下，当 $0 < \lambda < 1/\sqrt{\pi}$ 时该目标在 $(\sigma_q, \sigma_l)$ 上严格凸，唯一最优平滑方差满足 $\sigma_l^2 = \frac{(1 - \sqrt{\pi}\lambda)^2}{1 - (1 - \sqrt{\pi}\lambda)^2}\sigma_t^2 \propto \mathrm{Var}[y \mid x]$。也就是说，模型无需外部不确定性估计器，就能端到端学到与真实条件噪声方差成正比的平滑尺度，自动降低高噪声样本对单个异常标签的敏感度，让低噪声区域在更长训练中继续收敛。

**3. 辅助尺度正则化 AdaQR†：修正 RealMLP 上的绝对尺度偏差与集成方差**

尽管 AdaQR 在理论上能学到与真实噪声成正比的平滑尺度，作者在合成异方差数据上检查各骨干学到的绝对不确定性时发现：TabM 能较准确且稳定地恢复真实方差，而 RealMLP 虽然能排对样本的相对不确定性顺序，但在低噪声区域绝对尺度偏差大、不同集成成员间波动明显，限制了原版 AdaQR 在 RealMLP 上的收益。

利用理论最优解中真实噪声标准差与预测分位分布标准差、平滑尺度之间的比例关系，作者从预测分位数的中心化跨度和平滑输出分别换算出两个噪声标准差估计，再对均值施加梯度截断（`stopgrad`）以避免直接干扰点预测均值，用闭式高斯 CRPS 作为辅助项同时监督这两个尺度估计，构成 AdaQR†。该正则项与主目标共享同一理论最优尺度，不改动网络结构，推理阶段依然只取预测分位数均值。

### 损失函数 / 训练策略
- **骨干与优化器**：默认使用 Muon 优化隐藏层权重矩阵、AdamW 优化偏置与输出层权重，无学习率调度器，全局梯度裁剪为 1.0，早停耐心值 `patience=16`。
- **AdaQR 参数化**：除在 $[0.001, 0.999]$ 均匀采样的 $N$ 个分位输出外，额外预测一个标量 logit 并取绝对值加偏移保证初始化均值为 0.5（标准化目标单位）、下界 $\varepsilon = 10^{-5}$；超参搜索中实际调优的是 $1 - \lambda\sqrt{\pi} \in [10^{-3}, 1.0]$（TabPack 上固定分位数 384、该参数固定 0.2）。
- **评估协议**：按数据集预定义划分，以验证集 RMSE 为目标做最多 100 次 Optuna TPE 搜索（限时 24 小时），选中最佳配置后用 15 个随机种子从头训练，汇报测试集 RMSE 均值与基于 $A_\mu + A_\sigma < B_\mu$ 的保守胜/平/负（W/T/L）统计。

## 实验关键数据

### 主实验

表 1 为在 41 个 BeyondArena 数据集上不同骨干使用精调 MSE 基线时，HL-Gaussian 与分位数损失的相对 RMSE 中位提升及 W/T/L（正值表示误差下降）。

| 骨干网络 | HL-Gaussian 中位提升 (%) | HL-Gaussian (W/T/L) | 分位数损失 中位提升 (%) | 分位数损失 (W/T/L) |
|----------|--------------------------|---------------------|-------------------------|--------------------|
| MLP | +0.65 | 19 / 17 / 5 | +0.55 | 21 / 15 / 5 |
| TabPack | +0.06 | 8 / 20 / 13 | +0.46 | 18 / 21 / 2 |
| RealMLP | +0.12 | 13 / 17 / 11 | +0.40 | 20 / 16 / 5 |
| TabM | +0.54 | 17 / 19 / 5 | +0.58 | 20 / 16 / 5 |

表 2 为在 28 个训练样本数 $\ge 1000$ 的数据集（排除 Tiny 子集）上，AdaQR 与分位数损失及异方差基线相对同骨干 MSE 的对比结果（RealMLP 使用带尺度正则化的 AdaQR†）。

| 骨干网络 | 目标函数 | 相对 MSE 中位提升 (%) | W / T / L |
|----------|----------|-----------------------|-----------|
| MLP | Gaussian NLL | +0.02 | 9 / 12 / 7 |
| MLP | $\beta$-NLL | +0.25 | 10 / 11 / 7 |
| MLP | 分位数损失 | +0.47 | 16 / 10 / 2 |
| MLP | AdaQR | +0.66 | 16 / 10 / 2 |
| TabPack | 分位数损失 | +0.22 | 12 / 14 / 2 |
| TabPack | AdaQR | +0.25 | 14 / 14 / 0 |
| RealMLP | 分位数损失 | +0.35 | 15 / 11 / 2 |
| RealMLP | AdaQR† | +0.82 | 19 / 6 / 3 |
| TabM | 分位数损失 | +0.39 | 12 / 12 / 4 |
| TabM | AdaQR | +0.97 | 14 / 11 / 3 |

### 消融实验

表 3 为 RealMLP 上验证「逐样本自适应平滑尺度」必要性的消融（28 个非 Tiny 数据集，对比同骨干 MSE），以及表 4 为在 7 个最大真实数据集上对比分位数损失与 AdaQR 在分组早停（按不确定性分 $K$ 组）相对全局早停的剩余收益。

| 配置（RealMLP 消融） | 相对 MSE 中位提升 (%) | W / T / L | 说明 |
|----------------------|-----------------------|-----------|------|
| AdaQR†（输入相关 $\sigma_l(x)$） | +0.82 | 19 / 6 / 3 | 完整方法，性能最佳 |
| 分位数损失 | +0.35 | 15 / 11 / 2 | 无平滑基线 |
| 全局固定 $\sigma_l$ | +0.14 | 11 / 10 / 7 | 去掉逐样本自适应后明显退化，甚至低于标准分位数损失 |

| 分组早停对比（MLP，7 个大数据集） | $K=5$ 中位提升 (%) | $K=5$ (W/T/L) | $K=10$ 中位提升 (%) | $K=10$ (W/T/L) |
|----------------------------------|--------------------|---------------|---------------------|----------------|
| 分位数损失（不确定性分组 vs 全局） | +0.180 | 3 / 4 / 0 | +0.114 | 3 / 4 / 0 |
| 分位数损失（随机分组 vs 全局） | -0.029 | 0 / 7 / 0 | -0.003 | 0 / 7 / 0 |
| AdaQR（不确定性分组 vs 全局） | +0.092 | 1 / 6 / 0 | +0.085 | 2 / 5 / 0 |

### 关键发现
- **优化器与统一调参改变结论**：在 MLP 上仅将 AdamW 换成 Muon 就为 MSE 带来 +1.50% 的中位 RMSE 提升；在统一精调协议下，18 种目标里绝大多数并未稳定优于 MSE，而分位数损失在全部 4 个骨干上都保持正向中位提升且胜多负少。
- **逐样本自适应平滑是核心**：把 AdaQR 的输入相关 $\sigma_l(x)$ 换成全局可调超参 $\sigma_l$ 后，RealMLP 上的中位收益从 +0.82% 骤降至 +0.14%（低于标准分位数损失的 +0.35%），说明收益来自按局部噪声差异化平滑，而非一般意义上的目标平滑。
- **确实缓解但未完全消除早停冲突**：在 7 个大数据集上，换用 AdaQR 后不确定性分组早停相对全局早停的额外收益在 5 个数据集上下降，中位值在 $K=5$ 时从 +0.180% 降至 +0.092%；同时在包含 Tiny 子集的全部 41 个数据集上，AdaQR 仍在 MLP (+0.74%)、RealMLP (+0.90%) 和 TabM (+0.93%) 上保持明显优势，仅在固定默认正则参数的 TabPack 上与分位数损失基本持平（+0.45% vs +0.46%）。

## 亮点与洞察
- **高质量实证基准打破「新损失必涨点」幻觉**：用 100 轮调参 + 15 种子 + Muon 在 41 个数据集和 4 种主流骨干上系统重评 18 种回归目标，给出了可直接指导工程选型的结论——分位数损失是比 MSE 和分箱损失更稳健的默认选择。
- **从训练动态视角发现异方差早停冲突**：论文最让人眼前一亮的洞察是「能表达异方差分布」不等于「不同噪声区域同步收敛」，并用同方差合成对照与随机分组对照严密排除了空间划分或验证集变小等混淆因素。
- **能量距离视角下的优雅闭式自适应平滑**：通过 CRPS 与能量距离的等价性，将标签平滑自然推广到连续回归并证明了最优平滑方差与真实条件噪声方差成正比，且测试阶段零开销；这一「输入相关平滑缓解异方差过拟合」的思路可迁移到时间序列预测、深度估计等异方差连续预测任务。

## 局限与展望
- **全局早停冲突尚未彻底解决**：实验表明 AdaQR 虽将分组早停相对全局早停的剩余收益削减近半，但仍留有正向空间（如 $K=5$ 时仍有 +0.092% 中位提升），说明仅靠损失函数平滑还不足以完全对齐不同不确定性区域的收敛节奏。
- **骨干敏感性与小样本门槛**：AdaQR 在 TabM 和 RealMLP 上增益显著，但在 TabPack 上相对分位数损失提升微弱；且 RealMLP 需额外引入辅助尺度正则化 AdaQR† 才能发挥潜力，同时主表因联合学习 $\sigma_l$ 和调优 $\lambda$ 在极小样本上较难优化而排除了 Tiny 数据集。
- **未覆盖预训练表格基础模型与非高斯厚尾噪声**：本文限定在传统从头训练的表格 DNN（不含 TabPFN/TabICLv2 等预训练模型），且理论命题依赖高斯噪声假设；后续可探索厚尾/偏态分布下的能量距离平滑，以及结合动态学习率或局部早停的训练机制。

## 相关工作与启发
- **vs HL-Gaussian / Soft Binning**：分箱方法通过把连续目标离散化并用高斯核平滑目标分布，在 MLP 上表现优异，但需要预设支撑区间与箱数，在 TabPack 和 RealMLP 等强骨干上收益不稳定；本文证明分位数损失与 AdaQR 无需离散化支撑即可跨骨干稳定获益。
- **vs Gaussian NLL / $\beta$-NLL**：参数化异方差似然方法直接联合估计均值和方差，常因均值-方差梯度耦合导致点预测精度受损（MLP 上 NLL 仅 +0.02%、$\beta$-NLL 仅 +0.25%）；AdaQR 通过非参数分位数网格与能量距离平滑实现不确定性自适应，在保持强点预测的同时还能产出与 CatBoost 高度相关的不确定性估计。
- **vs TabICLv2 等表格基础模型**：TabICLv2 在上下文学习范式中采用分位数损失替代 MSE 与分箱并观察到收益，本文则在常规监督训练的表格 DNN 体系下给出了系统性对照，并进一步指出了异方差训练动态与全局早停的瓶颈。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将异方差问题从「分布表达」推进到「不同噪声区域的早停轮次冲突」，并基于能量距离导出带理论保证的 AdaQR，视角很新。
- 实验充分度: ⭐⭐⭐⭐⭐ 41 个数据集、18 种目标、4 个现代骨干、100 轮调参 + 15 种子 + 合成与真实双重对照消融，实证非常扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 问题递进清晰（基准重评 → 机制诊断 → 方法提出与验证），局限性讨论坦诚克制。
- 价值: ⭐⭐⭐⭐⭐ 对表格深度学习回归的损失函数选型与训练动态研究都有直接参考价值，工程与研究启发兼具。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] MEXMA: Token-level Objectives Improve Sentence Representations](../../ACL2025/others/mexma_token-level_objectives_improve_sentence_representations.md)
- [\[ICML 2025\] Probably Approximately Global Robustness Certification](../../ICML2025/others/probably_approximately_global_robustness_certification.md)
- [\[CVPR 2026\] Global Information Thresholding for Sufficient and Necessary Circuits](../../CVPR2026/others/global_information_thresholding_for_sufficient_and_necessary_circuits.md)
- [\[CVPR 2026\] Adaptive Bayesian Early-Exit Networks for Efficient Non-Transferable Learning](../../CVPR2026/others/adaptive_bayesian_early-exit_networks_for_efficient_non-transferable_learning.md)
- [\[ICML 2025\] Revisiting the Predictability of Performative, Social Events](../../ICML2025/others/revisiting_the_predictability_of_performative_social_events.md)

</div>

<!-- RELATED:END -->
