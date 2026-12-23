---
title: >-
  [论文解读] Beyond Validation Loss: Coverage and Reliability Dynamics in Robot Policy Pretraining
description: >-
  [ICLR 2027][机器人][机器人策略预训练] 本文通过固定初始状态闭环 `pass@k` 揭示了生成式机器人策略监督预训练中普遍存在的「覆盖-可靠性」演进权衡（后期拟合有限示教数据会牺牲高 $k$ 覆盖度并损害后训练），进而提出了无需闭环评测的动作误差分位数离线选点准则以及联合观测-动作生成式增强方法 JointAug，在仿真与真机上同步提升了直接部署与下游 RL/SFT/世界模型学习效果。
tags:
  - "ICLR 2027"
  - "机器人"
  - "机器人策略预训练"
  - "扩散策略"
  - "覆盖与可靠性权衡"
  - "离线检查点选择"
  - "生成式数据增强"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/robotics/beyond_validation_loss_coverage_and_reliability_dynamics_in_robot_policy_pretrai/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/robotics/beyond_validation_loss_coverage_and_reliability_dynamics_in_robot_policy_pretrai/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Beyond Validation Loss: Coverage and Reliability Dynamics in Robot Policy Pretraining

**会议**: ICLR 2027  
**arXiv**: [2611.01565](https://arxiv.org/abs/2611.01565)  
**OpenReview**: [https://openreview.net/forum?id=XQ4fu2Go1z](https://openreview.net/forum?id=XQ4fu2Go1z)  
**代码**: [https://zhanyisun.github.io/robot-policy-learning-dynamics/](https://zhanyisun.github.io/robot-policy-learning-dynamics/)  
**领域**: 机器人/具身智能  
**关键词**: 机器人策略预训练, 扩散策略, 覆盖与可靠性权衡, 离线检查点选择, 生成式数据增强  
**网页版**: [https://papernotes.org/ICLR2027/robotics/beyond_validation_loss_coverage_and_reliability_dynamics_in_robot_policy_pretrai/](https://papernotes.org/ICLR2027/robotics/beyond_validation_loss_coverage_and_reliability_dynamics_in_robot_policy_pretrai/)  

## 一句话总结
本文通过固定初始状态闭环 `pass@k` 揭示了生成式机器人策略监督预训练中普遍存在的「覆盖-可靠性」演进权衡（后期拟合有限示教数据会牺牲高 $k$ 覆盖度并损害后训练），进而提出了无需闭环评测的动作误差分位数离线选点准则以及联合观测-动作生成式增强方法 JointAug，在仿真与真机上同步提升了直接部署与下游 RL/SFT/世界模型学习效果。

## 研究背景与动机
现代机器人策略普遍采用「监督预训练 + 后训练适配」的两阶段范式：先通过行为克隆（BC，如 Diffusion Policy）或大规模多任务预训练（如 OpenVLA、$\pi_0$、$\pi_{0.5}$）从示教数据学习先验策略，再通过强化学习（RL）、监督微调（SFT）或价值引导推理来进一步提点。但在工程与研究实践中，两个阶段几乎总是割裂评估的——交给后训练的预训练检查点往往只凭验证集损失、平均任务成功率，或者干脆直接取最后一个 epoch 来决定。大语言模型领域已经表明，验证损失相近的模型在后训练后可能表现悬殊，过度预训练甚至会损害可微调性；然而机器人控制面对的是高维稠密观测、连续动作空间以及对闭环稳定性的严苛要求，看似应当一味追求单次执行的确定性与可靠性，使得「预训练动态如何影响后训练」这一问题长期缺乏系统刻画。

这一盲区背后潜藏着一对尖锐的矛盾：监督预训练不断优化经验去噪目标时，模型前期在学习跨条件泛化的总体分布结构，后期却会向有限示教集过拟合，尤其是在去噪过程的低噪声末端与观测支持稀疏的区域。结果是，策略在已掌握的简单初始状态上越来越稳（平均成功率 `pass@1` 持续上升），却在困难初始状态上丢失了原本存在的低概率成功行为（高 $k$ `pass@k` 率先见顶并下滑）。这种「成功概率极化」在仅看 `pass@1` 时几乎不可见，但一旦进入 Filtered BC、Critic 动作排序、残差/全量 RL 微调或目标任务 SFT，失去行为覆盖度的晚期检查点便会明显落后于 `pass@1` 相近、但覆盖度更高的中期检查点。与此同时，在真机上靠反复重置初始状态去测 `pass@k` 几乎不可行，单纯靠早停又只能受限于原训练轨迹的帕累托前沿。

**核心 idea：用固定初始状态闭环 `pass@k` 解耦机器人策略预训练中的「可靠性（`pass@1`）」与「覆盖度（大 $k$ `pass@k`）」，利用验证集动作误差分位数的极小极大准则实现纯离线选点，并通过联合观测-动作生成式数据增强（JointAug）在保持观测-动作一致性的前提下打破有限示教过拟合、整体抬升覆盖-可靠性帕累托前沿。**

## 方法详解

### 整体框架
本文围绕「诊断机制 → 离线选点 → 训练干预」三条主线展开，针对以扩散策略（Diffusion Policy）和视觉-语言-动作模型（$\pi_{0.5}$）为代表的生成式机器人策略，打通预训练动态分析与后训练收益提升。在诊断阶段，作者在可重置仿真环境中定义固定初始状态 `pass@k` 曲线，并结合独立数据划分实验与噪声级去噪损失剖析覆盖度衰减的成因；在工程落地上，一条路径利用验证集动作误差的完整分位数分布，在不做任何闭环 rollout 的情况下选出兼顾覆盖与可靠性的检查点；另一条路径则通过训练联合观测-动作生成器（或在 VLA 上采用无须外部集成的动作扰动变体）扩充训练监督，从源头缓解条件过拟合，使策略后期不再丢失覆盖度，直接为下游 Filtered BC、Critic 引导、RL 微调、SFT 与世界模型训练提供更强初始化。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["示教数据集 D 与<br/>监督预训练检查点序列"] --> B["固定初始状态 pass@k 诊断<br/>解耦可靠性与覆盖度演进"]
    B --> C["动作误差分位数离线选点<br/>下分位测覆盖 + 上分位测可靠性"]
    B --> D["联合观测-动作生成增强 JointAug<br/>五检查点混合生成器扩充监督"]
    B --> E["可扩展动作扰动变体<br/>基于选中点动作协方差继续预训练"]
    C --> F["直接部署或下游后训练<br/>Filtered BC / RL / SFT / 世界模型"]
    D --> F
    E --> F
```

### 关键设计

**1. 固定初始状态 pass@k 诊断：解耦预训练中的可靠性与覆盖度**

为了量化策略「单次执行有多稳」与「对困难状态是否还保有成功路径」之间的分化，作者借用代码与数学大模型评测中的 `pass@k` 思想，在机器人闭环控制中定义了固定初始状态 `pass@k`：对测试分布中的每个初始条件 $c \sim p_{\mathrm{eval}}$，重置环境并独立采样执行 $k$ 次随机策略轨迹，计算至少成功一次的期望概率：

$$P_k(\tau) = \mathbb{E}_{c \sim p_{\mathrm{eval}}}\left[1 - \left(1 - q_{\tau}(c)\right)^k\right]$$

其中 $q_{\tau}(c)$ 为检查点 $\tau$ 在初始条件 $c$ 上的单次成功率。当 $k=1$ 时，$P_1(\tau)$ 退化为标准平均成功率，衡量**可靠性**；当 $k$ 增大时，函数 $1 - (1-q)^k$ 对 $q$ 严格凹，对高成功率状态的增量不敏感，反而高度敏感于低成功率困难条件是否跌落到零，因此大 $k$ `pass@k` 刻画了**覆盖度**。作者通过独立双划分实验与分噪声级评估进一步证明：后期覆盖度下降源于去噪网络（而非视觉编码器）在低噪声末端和稀疏观测区域对有限示教集的记忆与过拟合——仅把晚期检查点 DDIM 推理最后两步（Q5）替换为早期权重，就能恢复绝大部分 `pass@10` 优势。

**2. 动作误差分位数离线选点：免闭环评测的极小极大平衡准则**

直接靠闭环测试选点在真机和大规模多任务场景下代价极高，而常见的离线指标各有缺陷：验证集去噪损失与闭环性能相关性差；如果只看验证集上的 best-of-$k$ 动作 MSE（对每个观测采样 $k$ 个动作块取最小误差），由于它只衡量单步最优尾部而忽略轨迹级稳定性，选出的检查点会系统性地过早。

为此，作者考察每个验证样本上采样 $M$ 个动作块后的完整 MSE 分位数曲线 $\bar{Q}_{\tau}(u)$（先对单样本求 $u$ 分位再跨验证集求平均）。实验显示，低分位数（$u < 0.5$）反映策略是否仍能采出贴近专家的低误差动作，对应**覆盖度**，往往在训练早期见底并随后恶化；高分位数（$u \ge 0.5$）反映典型与较差样本的集中程度，对应**可靠性**，随训练推进持续改善。在训练预算 $H$ 内，作者对每个分位点取对数后做 $[0,1]$ 归一化得到 $r_{\tau \mid H}(u)$（0 最优、1 最差），再以 $u=0.5$ 为界分别对下半与上半取均值作为覆盖误差 $r_{\mathrm{cov}\mid H}(\tau)$ 与可靠性误差 $r_{\mathrm{rel}\mid H}(\tau)$，最终通过极小极大规则选点：

$$\tau_H^{\star} = \arg\min_{\tau \leq H} \max\left\{ r_{\mathrm{cov}\mid H}(\tau),\, r_{\mathrm{rel}\mid H}(\tau) \right\}$$

该准则无需任何闭环 rollout、无需针对下游任务挑选 $k$ 值，也不引入需要手工调节的权衡系数或绝对 MSE 阈值，且在训练周期拉长后仍能稳定贴近基于真实闭环 `pass@k` 构造的 Oracle 检查点。

**3. 联合观测-动作生成增强 JointAug：打破有限示教的条件过拟合**

离线选点只能沿着已有训练轨迹的帕累托前沿折中，无法从根本上阻止晚期覆盖度流失。作者在诊断中发现，条件扩散策略比无条件动作扩散模型在低噪声端的过拟合严重得多——高维观测充当了区分单条示教轨迹的「标识符」，加速了局部记忆。已有方法如 PostBC 通过集成模型估计不确定性并在干净观测上直接给目标动作加噪，但扰动后的动作与原观测未必物理一致，容易拉低 `pass@1`。

JointAug 改为在原始示教集上训练一个联合观测-动作像素空间扩散生成器 $G_{\gamma}(o, a)$（图像支路为卷积 U-Net、状态与动作支路为 DiT，在瓶颈处通过 MM-DiT 联合自注意力耦合，同一噪声步下同步生成双视角图像、本体状态与动作块）。为了拿到「已学到总体分布但尚未严重背诵训练集」的生成窗口，作者用生成动作到训练集与留出验证集的最近邻距离之比 $\rho(\gamma)$ 定位首个 $\rho(\gamma) < 1$ 的检查点 $\gamma_0$，取 $\gamma_0$ 及后续间隔 100 epoch 的共 5 个检查点构成均匀混合生成器 $G_{\mathrm{mix}}$。策略训练时将真实示教与合成 $(\tilde{o}, \tilde{a})$ 对按 1:1 混合优化标准扩散损失：

$$\mathcal{L}_{\mathrm{aug}} = \frac{1}{2}\,\mathbb{E}_{(o,a)\sim\mathcal{D}}\left[\mathcal{L}_{\mathrm{dp}}(o,a)\right] + \frac{1}{2}\,\mathbb{E}_{(\tilde{o},\tilde{a})\sim G_{\mathrm{mix}}}\left[\mathcal{L}_{\mathrm{dp}}(\tilde{o},\tilde{a})\right]$$

由于观测与动作联合生成，两者在结构上天然一致，既扩充了观测条件支持度以缓解条件过拟合，又在动作分布 PCA 分析中同时保持了早期模型的低误差尾部与晚期模型的紧凑均值，从而在不牺牲甚至提升 `pass@1` 的前提下彻底保住了高 $k$ `pass@k`。

**4. 可扩展动作扰动变体：面向大规模 VLA 的轻量级覆盖保持**

在 RoboCasa365 这类多任务视觉-语言-动作模型（$\pi_{0.5}$）预训练中，从头训练高分辨率多视角联合观测-动作生成器的计算开销过大。为此，作者设计了一个轻量级动作扰动变体：先跑完常规预训练并用前述离线分位数准则定位平衡点 $c^{\star}$，直接在每个训练观测上从 $c^{\star}$ 采样多组动作块估计该点自带的动作协方差 $\Sigma_{c^{\star}}(o)$，随后从 $c^{\star}$ 恢复预训练，对训练动作目标施加零均值高斯扰动 $\tilde{a} = a + \epsilon,\; \epsilon \sim \mathcal{N}(0, \Sigma_{c^{\star}}(o))$。与 PostBC 相比，该方法直接复用预训练模型自身的分布展宽，免去了额外训练 20 个引导集成网络以及手调噪声缩放系数 $\alpha$ 的成本，在 $\pi_{0.5}$ 上同样实现了 `pass@1` 持续增长的同时保住大 $k$ `pass@k` 与下游 SFT 性能。

### 损失函数 / 训练策略
单任务仿真采用标准 1D 条件 U-Net Diffusion Policy（双视角 $84\times 84$ RGB 配合独立 ResNet-18 编码器及 9 维本体状态，预测 8 步 10 维动作块），使用 100 步平方余弦噪声表与 $\epsilon$-prediction MSE 损失，AdamW（$\mathrm{lr}=10^{-4}$、余弦退火、500 步 warmup、batch size 512）训练 800 epoch，推理采用 10 步 DDIM（$\eta=0$）与 EMA 权重（最大衰减 0.9999）。JointAug 生成器采用 1000 步 $v$-prediction 与图像:状态:动作 1:1:1 的分模态等权 MSE 损失，DDIM 100 步采样。多任务 RoboCasa365 基于 OpenPI $\pi_{0.5}$ 预训练 100k 步（峰值学习率 $10^{-4}$，语言模型冻结，视觉编码器 $0.1\times$ 学习率，50 步动作块），SFT 50k 步（峰值学习率 $2.5\times 10^{-5}$）。真机 Push-T 使用双腕部相机 CLIP ViT-B/16 编码器与 16 步动作块（20 Hz）训练 200/208 epoch。

## 实验关键数据

### 主实验
作者在 MimicGen 单任务（5 个主力任务各 200 条示教，外加 500 示教与 3-Piece Assembly D2）、RoboCasa365 多任务（65 个原子任务预训练 + 目标任务 SFT）以及真机 6-DoF 非抓握 Push-T（680 训练 + 60 验证示教）上全面验证了离线选点与 JointAug 的有效性。在下游后训练对照中，离线准则选出的中期检查点（Selected）与同次预训练的最终检查点（Final）具有相近的 `pass@1`，但 Selected 拥有显著更高的大 $k$ `pass@k`，并在 Filtered BC、Critic 动作排序、DICE-RL 残差强化学习、OGPO 全量策略 RL、RoboCasa SFT 以及真机部署与世界模型学习中全面胜出。

| 任务 / 评测场景 | 指标 | 离线选中点 (Selected) | 最终检查点 (Final) | 相对提升 |
|---|---|---|---|---|
| MimicGen Filtered BC — Threading (D2) | pass@1 / pass@32 ↑ | **0.371 / 0.886** | 0.321 / 0.812 | +0.050 / +0.074 |
| MimicGen Filtered BC — Mug Cleanup (D1) | pass@1 / pass@32 ↑ | **0.558 / 0.914** | 0.502 / 0.866 | +0.056 / +0.048 |
| MimicGen Critic 动作排序 — Threading (D2) | 态内成对排序准确率 ↑ | **0.534** | 0.521 | +0.013 |
| MimicGen Critic 动作排序 — Mug Cleanup (D1) | 态内成对排序准确率 ↑ | **0.589** | 0.547 | +0.042 |
| 真机 Push-T 闭环部署（20 初始状态 × 5 次） | pass@1 / pass@5 ↑ | **ep46 领先 +10% / +20%** | ep200 基线 | +10% / +20% |
| 真机世界模型 — Chunk 1（2 真实历史帧） | PSNR ↑ / LPIPS ↓ | **27.9 / 0.112** | 26.8 / 0.120 | +1.1 / -0.008 |
| 真机世界模型 — Chunk 2（自回归预测） | PSNR ↑ / LPIPS ↓ | **25.2 / 0.136** | 24.1 / 0.145 | +1.1 / -0.009 |

在生成式增强对比中，JointAug 在全部 5 个 MimicGen 任务上均在 `pass@10` 上超越 Baseline DP 与 PostBC，彻底消除后期覆盖度下滑，同时保持或超越基线的 `pass@1`（而 PostBC 在部分任务上拉低了 `pass@1`）。在更严苛的 3-Piece Assembly (D2)（500 示教）上，JointAug 将 BC `pass@10` 从不足 `0.1` 提升至约 `0.8`，并使后续 DICE-RL 残差强化学习成功率从接近 `0` 跃升至 `>0.8`。在 RoboCasa365 上，面向 $\pi_{0.5}$ 的轻量级动作扰动变体在持续提升 `pass@1` 的同时保住了高 $k$ `pass@k`，下游 SFT 表现追平离线选中的早期检查点。

### 消融实验
除了在仿真隐空间世界模型（冻结 DINOv3 ViT-B/16，200 条示教 + 1,000 条未过滤策略 rollout）中量化更高覆盖度 rollout 带来的动力学预测收益外，作者还系统消融了采样器、优化器、模型容量、EMA 记忆长度、视觉编码器以及生成器选点窗口等因素，定位覆盖度衰减的根因。

| 评测配置 / 消融维度 | 关键量化结果或对比 | 核心结论 |
|---|---|---|
| 仿真世界模型 — Threading (D2) ($h=1,2,3$ Latent MSE ↓) | Selected: **0.0800 / 0.1033 / 0.1186** vs Final: 0.0815 / 0.1059 / 0.1219 | 覆盖度更高的未过滤 rollout 在每个预测步长均降低世界模型误差 |
| 仿真世界模型 — Mug Cleanup (D1) ($h=1,2,3$ Latent MSE ↓) | Selected: **0.0992 / 0.1275 / 0.1458** vs Final: 0.1003 / 0.1291 / 0.1484 | 涵盖更广状态-动作转移的 rollout 利于反事实动力学学习 |
| Mug Cleanup 动作分布 PCA（64 次采样，ep800） | JointAug Mean MSE **0.18–0.64×10⁻³**，Best-of-64 **0.06–0.23×10⁻³** | 同时优于 Final Baseline 的均值与最优尾部（早期 ep50 均值高达 2.32×10⁻³） |
| 3-Piece Assembly 离流形误差（ep400 vs ep800） | ep800 pass@1 更高（0.328 vs 0.2988），pass@10 更低（0.591 vs 0.639） | Best-of-$k$ 离流形误差在 $k=1$ 偏向 ep800，从 $k\ge 2$ 起反转为 ep400 占优 |
| 编码器隔离（冻结 ep150 / 从头训去噪器 / 纯低维状态） | 全部设置下后期 `pass@10` 均先升后降；状态空间 JointAug 仍显著保覆盖 | 覆盖度流失源于去噪网络训练本身，而非视觉编码器过拟合 |
| 模型容量与架构（24M / 78M / 277M / 1.0B U-Net；1.17M MLP Flow Matching） | 各尺寸 U-Net 均在 200–300 epoch 见顶回落；小参数流匹配 + OGPO 同现 | 现象不依赖超大参数量或特定扩散/流匹配范式 |
| 采样器 / 学习率 / EMA / 训练周期（800→1600 ep） | DDIM 10/100 步、DDPM、多组 LR 与 EMA 均保留先升后降；选点紧贴 Oracle | 调参只能平移或平滑衰减时机，无法消除权衡；离线准则对训练时长鲁棒 |
| 上下文平滑基线（TMRL）与生成器单点消融 | TMRL `pass@10`/`pass@1` 后期均易退化；JointAug 单生成器检查点亦有效 | 在未对齐的联合训练视觉表征空间加各向同性噪声易混入冲突动作；5 点混合稳健 |

### 关键发现
- **低噪声末端主导覆盖度流失**：将 ep800 检查点 10 步 DDIM 中的前四段（Q1–Q4）替换为 ep200 权重几乎不影响 `pass@1` 或 `pass@10`，而仅替换最后两步低噪声去噪（Q5）就能恢复绝大部分 ep200 的 `pass@10` 优势并伴随 `pass@1` 下降，印证了条件扩散在低噪声稀疏支持区最易发生有限样本记忆。
- **数据规模放大可缓解但未消除权衡**：在 MimicGen 上将示教数从 200 增至 500 条会推迟并减弱后期覆盖度下滑，但覆盖-可靠性分化依然存在；在多任务 RoboCasa365（65 任务 × 100 示教）与真机 Push-T（680 示教）上同样清晰复现。
- **大 $k$ `pass@k` 并非跨任意预算的全局排序器**：当比较 `pass@1` 明显更低的极早期检查点时，最终 RL 胜负取决于在线交互预算与任务动力学（充足预算下极早期高覆盖点有时可反超）；但在 `pass@1` 相近的候选检查点中，大 $k$ `pass@k` 是极强的后训练指示器。

## 亮点与洞察
- **把 LLM 的「覆盖原则」精确移植并改造到连续闭环控制**：作者没有停留在泛泛的类比，而是通过固定初始状态 `pass@k` 与凹函数敏感度分析揭示了「成功概率极化」机制，再用双划分实验、分噪声级验证损失和局部支持计数模型把机器人策略的覆盖流失锚定在低噪声条件过拟合上，诊断链条严密。
- **零超参的离线分位数极小极大选点准则**：将验证集动作误差从单一均值或 best-of-$k$ 拓展为完整分位数谱，用中位数一分为二分别代理覆盖度与可靠性并做对数归一化极小极大化，既避开了真机反复重置测 `pass@k` 的高昂成本，又无需针对任务调权重，工程接入成本极低。
- **用联合 $(o, a)$ 生成直接对症「条件过拟合」**：相比只在干净观测上扰动动作（PostBC）或在视觉隐空间加各向同性噪声（TMRL），JointAug 在过渡期检查点窗口联合采样观测与动作，天然保证 $a \mid o$ 一致性，在 3-Piece Assembly D2 等高难任务上甚至把残差 RL 从「完全学不会」变成了 `>0.8` 的高成功率。
- **面向不同算力尺度的双轨迁移思路**：单任务小规模数据可直接采用 JointAug 从根源抬升帕累托前沿，而大规模 VLA 预训练可无缝切换到「离线分位数选点 + 自带动作协方差扰动续训」的轻量方案，这一「诊断-选点-保覆盖」思路同样可迁移至离线 RL、视频生成控制以及需要多样 rollout 的世界模型训练。

## 局限与展望
- **联合生成器的计算开销与大尺度扩展性**：JointAug 需要额外训练像素空间多视角观测-动作扩散生成器，难以直接照搬到多任务高分辨率 VLA 预训练，因此在 RoboCasa365 上退回到了动作空间扰动变体；如何在预训练视觉表征或潜在视频空间高效完成联合生成值得继续探索。
- **选点准则仍需留出验证集且依赖训练轨迹范围**：离线分位数准则需要预留独立验证示教（如真机 Push-T 留出 60 条），且归一化依赖当前已训练检查点集合的上下界，虽然对超长训练周期较为稳健，但在尚未进入覆盖度回落阶段前无法预判全局最优点。
- **对极早期低 `pass@1` 检查点与不同 RL 算法的预测边界**：作者坦承 `pass@k` 不能跨任意在线交互预算全局排序所有检查点，极早期高覆盖但低可靠性的模型在大预算 RL 下可能反超；未来需要结合在线探索理论与数据采集策略，从「数据覆盖密度 + 抗记忆优化器」两头同时发力。

## 相关工作与启发
- **vs PostBC（Wagenmaker et al., 2025a）**：PostBC 训练 20 个引导集成网络估计动作后验方差并在干净观测上给动作加噪以保 RL 覆盖度，但扰动动作可能偏离当前观测对应的物理可行域，导致部分任务 `pass@1` 下降；本文的 JointAug 联合生成 $(\tilde{o}, \tilde{a})$ 保持观测-动作一致，而 VLA 轻量变体直接复用模型自身协方差，免去了外部集成与噪声系数调参。
- **vs TMRL（Hong et al., 2026）**：TMRL 通过向前向扩散一样给观测上下文加噪来平滑条件分布、拓宽探索范围，但依赖表征空间的局部欧氏结构，在端到端从头训练的图像编码器上容易混淆需要不同动作的观测；本文不仅诊断了标准监督预训练本身的覆盖衰减，还表明直接扩充联合数据分布比隐空间各向同性加噪更能稳定保持 `pass@10` 与 `pass@1`。
- **vs ABC / 离流形误差等离线评测指标（Allshire et al., 2026; Pan et al., 2026）**：已有工作指出验证集动作 MSE 或单次离流形误差比去噪损失更能反映闭环平均成功率，但它们都把随机策略的采样分布压缩为单点均值；本文证明只有考察完整的误差分位数谱（或 best-of-$k$ 误差随 $k$ 的变化），才能捕捉决定后训练潜力的覆盖-可靠性权衡。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在生成式机器人策略监督预训练中系统刻画了覆盖-可靠性演进动态及其对多种后训练的影响，并给出简洁有效的离线选点与联合生成增强方案。
- 实验充分度: ⭐⭐⭐⭐⭐ 横跨 MimicGen 单任务、RoboCasa365 多任务 $\pi_{0.5}$ 与真机 6-DoF Push-T，覆盖 Filtered BC、Critic、DICE-RL、OGPO、SFT 与世界模型六类下游场景，机制消融极为扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 从现象发现、机理诊断到离线选点与训练干预层层递进，图表信息密度高，理论分析与实证边界交代坦诚清晰。
- 价值: ⭐⭐⭐⭐⭐ 离线分位数选点准则几乎零门槛即可接入现有 Diffusion Policy / VLA 训练管线，对机器人预训练与后训练一体化评测具有很强的实践指导意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Disentangled Robot Learning via Separate Forward and Inverse Dynamics Pretraining](../../ICLR2026/robotics/disentangled_robot_learning_via_separate_forward_and_inverse_dynamics_pretrainin.md)
- [\[ICLR 2027\] Residual Modeling Closes the Regression and Generative Policy Gap in Robot Learning](residual_modeling_closes_the_regression_and_generative_policy_gap_in_robot_learn.md)
- [\[ICLR 2027\] OpenWAM: An Open, Modular Exploration Towards Systematic World–Action Model Pretraining](openwam_an_open_modular_exploration_towards_systematic_worldaction_model_pretrai.md)
- [\[ICLR 2027\] Beyond the Remembered World: Predictive 4D Belief for Persistent Navigation in Evolving Worlds](beyond_the_remembered_world_predictive_4d_belief_for_persistent_navigation_in_ev.md)
- [\[ICLR 2027\] FastOPD: On-Policy Distillation for Lightweight VLA Deployment](fastopd_on-policy_distillation_for_lightweight_vla_deployment.md)

</div>

<!-- RELATED:END -->
