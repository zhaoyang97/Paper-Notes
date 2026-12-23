---
title: >-
  [论文解读] IDRF: Inverse-Distilled Reward Fine-Tuning of Masked Discrete Diffusion Models
description: >-
  [ICLR 2027][强化学习][掩码离散扩散模型] 针对掩码离散扩散模型（MDM）序列似然不可计算、少步采样下奖励微调易发生 reward hacking 的难题，本文提出 IDRF 框架，用逆向蒸馏（inverse distillation）替代不可计算的序列级 KL 散度正则项，并与少步 MDP 轨迹策略梯度联合优化，在 DNA 设计、图像生成和文本情感控制三大任务上用最高 $32\times$ 更少的采样步数获得高奖励并显著抑制生成退化。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "掩码离散扩散模型"
  - "奖励微调"
  - "逆向蒸馏"
  - "少步采样"
  - "策略梯度"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/idrf_inverse-distilled_reward_fine-tuning_of_masked_discrete_diffusion_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/idrf_inverse-distilled_reward_fine-tuning_of_masked_discrete_diffusion_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# IDRF: Inverse-Distilled Reward Fine-Tuning of Masked Discrete Diffusion Models

**会议**: ICLR 2027  
**arXiv**: [2610.03641](https://arxiv.org/abs/2610.03641)  
**OpenReview**: [https://openreview.net/forum?id=SfJkTpXA6p](https://openreview.net/forum?id=SfJkTpXA6p)  
**领域**: 强化学习  
**关键词**: 掩码离散扩散模型, 奖励微调, 逆向蒸馏, 少步采样, 策略梯度  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/idrf_inverse-distilled_reward_fine-tuning_of_masked_discrete_diffusion_models/](https://papernotes.org/ICLR2027/reinforcement_learning/idrf_inverse-distilled_reward_fine-tuning_of_masked_discrete_diffusion_models/)  

## 一句话总结
针对掩码离散扩散模型（MDM）序列似然不可计算、少步采样下奖励微调易发生 reward hacking 的难题，本文提出 IDRF 框架，用逆向蒸馏（inverse distillation）替代不可计算的序列级 KL 散度正则项，并与少步 MDP 轨迹策略梯度联合优化，在 DNA 设计、图像生成和文本情感控制三大任务上用最高 $32\times$ 更少的采样步数获得高奖励并显著抑制生成退化。

## 研究背景与动机
掩码离散扩散模型（Masked Diffusion Models, MDMs）通过并行揭掩码（unmasking）生成离散序列，已在语言建模、生物序列设计和离散图像表示等领域展现出替代自回归生成的潜力。为了使预训练 MDM 对齐特定下游任务目标（如增强子 DNA 活性、图像文本属性或评论情感倾向），通常需要对其进行奖励微调（reward fine-tuning）。然而，仅最大化终端奖励会导致严重的 reward hacking：DNA 序列虽能骗过活性预测器却丧失染色质可及性并坍缩为几乎不含胸腺嘧啶（T）的重复片段，图像变得模糊失真，文本评论则退化为永不输出 `EOS` 的复读机。

防止 reward hacking 的标准手段是加入指向预训练参考分布的反向 KL 散度正则化，但 MDM 的核心矛盾在于：其最终生成序列的边缘似然需要对所有可能的去噪轨迹求和，在计算上完全不可行。现有奖励微调方法要么采用似然近似或证据界替代（如 d1、wd1、SPG），要么逐个时间步惩罚反向转移分布之间的 KL 散度（如 DRAKES）。后者不仅要求在采样轨迹上反复评估参考模型，还把正则化强行绑定到参考模型的多步采样路径上，无法支持学生模型使用独立的少步采样器。此外，部分依赖梯度反传的方法（如 DRAKES、Soft-Di[M]O）要求奖励函数可微，甚至需要访问预训练真实数据。

本文从逆向蒸馏（inverse distillation，源自 IDLM）切入：既然预训练参考去噪器 $f_{\mathrm{ref}}$ 本身就隐式编码了参考分布，那么不需要计算序列似然，也无需对参考模型做 rollout，只需对比冻结的参考去噪器与一个针对学生样本动态拟合的辅助去噪器之间的去噪损失（NELBO）差值，就能在序列层面约束学生分布不偏离参考分布。**核心 idea：将少步掩码离散扩散采样建模为有限步长 MDP，在学生自身的少步在策略（on-policy）轨迹上联合优化带裁剪的留一法策略梯度（RLOO）与逆向蒸馏正则项，从而无需参考 rollout、无需预训练数据、也无需可微奖励，即可在少步机制下实现稳定防 hacking 的奖励微调。**

## 方法详解

### 整体框架
IDRF 从预训练参考去噪器 $f_{\mathrm{ref}}$ 初始化学生模型 $G_\theta$ 和辅助去噪器 $f_\psi$（参考模型全程冻结）。每一轮训练中，学生模型先从全掩码序列 $\mathbf{m}^L$ 出发，使用自身的 $K$ 步采样器（如祖先采样或最大置信度解码）执行一组在策略 rollout，记录轨迹中的中间掩码状态 $x_{t_j}$ 以及最终生成的完整序列 $x_0$。随后同一批轨迹被复用给两条优化分支：奖励分支用外部终端奖励 $R(x_0)$ 计算留一法优势与裁剪策略梯度损失 $\mathcal{L}_{\mathrm{R}}$；逆向蒸馏分支随机抽取轨迹上的中间状态 $x_{t_j}$，取出学生的软概率预测 $\widetilde{x}=G_\theta(x_{t_j})$ 并重新加噪（前向掩码），分别送入冻结参考 $f_{\mathrm{ref}}$ 与可训练辅助模型 $f_\psi$ 计算 NELBO 差值 $\mathcal{L}_{\mathrm{ID}}$。训练在最小化学生联合损失 $\mathcal{L}_{\mathrm{R}} + \lambda \mathcal{L}_{\mathrm{ID}}$ 与更新辅助去噪器 $f_\psi$ 之间交替进行。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["全掩码序列 m^L"] --> B["少步 MDP 在策略 Rollout<br/>记录中间状态 x_tj 与终态 x_0"]
    B --> C["裁剪留一法策略梯度<br/>基于终端奖励 R(x_0) 计算 L_R"]
    B --> D["在策略软目标逆向蒸馏<br/>对 G_theta(x_tj) 重新加噪"]
    D --> E["冻结参考 f_ref 与辅助 f_psi<br/>计算序列级 NELBO 差值 L_ID"]
    C --> F["联合更新学生 G_theta<br/>最小化 L_R + lambda * L_ID"]
    E --> F
    E -->|交替拟合学生分布| G["更新辅助去噪器 f_psi"]
```

### 关键设计

**1. 少步 MDP 在策略 Rollout：将少步离散去噪统一为有限步长决策过程**

常规离散扩散的参考模型需要上百步采样，而学生模型希望直接以极少步数 $K$（如 4 或 8 步）运行。IDRF 将学生去噪器 $G_\theta$ 在固定时间网格 $1=t_K > \dots > t_0=0$ 上的揭掩码过程形式化为有限步长马尔可夫决策过程（MDP）：状态为当前步数与部分掩码序列 $(k, x_{t_k})$，动作为下一步状态 $x_{t_{k-1}}$（已揭示位置保持不变，掩码位置按转移概率 $b_k$ 以 $G_\theta$ 预测分布采样或按最大置信度揭开），状态转移是确定性的，且仅在最后一步 $k=1$ 收到完整序列的终端奖励 $R(x_0)$。由于转移确定且网格系数 $b_k$ 不依赖参数 $\theta$，整条轨迹的对数概率梯度只涉及每一步新揭开的位置集合 $U_k$，从而彻底避开了对离散采样的重参数化或对奖励函数求导的需求。

**2. 裁剪留一法策略梯度：无偏且稳定的黑盒奖励优化**

直接在少步轨迹上做普通 REINFORCE 容易方差过大或在多步复用同一批样本时引发策略崩塌。IDRF 在每轮采样的 $M$ 条轨迹上构建留一法基线（leave-one-out baseline）计算优势 $A_i = R(x_0^{(i)}) - \frac{1}{M-1}\sum_{i' \neq i} R(x_0^{(i')})$，并结合 PPO 风格的比率裁剪（ratio clipping）优化轨迹上所有新揭示 token 的似然比：

$$
\mathcal{L}_{\mathrm{R}}(\theta) = -\frac{1}{M}\sum_{i=1}^{M}\sum_{k=1}^{K}\sum_{\ell \in U_k^{(i)}} \min\bigl\{\rho_{ik\ell} A_i,\ \operatorname{clip}(\rho_{ik\ell}, 1 \pm \varepsilon)\, A_i\bigr\}
$$

其中 $\rho_{ik\ell} = G_\theta^\ell(x_0^{(i),\ell} \mid x_{t_k}^{(i)}) / G_{\theta_{\mathrm{old}}}^\ell(x_0^{(i),\ell} \mid x_{t_k}^{(i)})$。在祖先采样下，当 $\theta = \theta_{\mathrm{old}}$ 时该目标的负梯度是期望回报梯度的无偏估计；对于最大置信度解码，则固定记录的揭掩码位置集合并重算概率。当每个 rollout 批次只做单次更新（如图像与文本任务）时，比率恒为 1，裁剪自然退化为纯在策略 RLOO；当同一批样本复用多次更新（如 DNA 任务做 2 次更新）时，裁剪则有效防止步幅过大。

**3. 在策略软目标逆向蒸馏：可计算的序列级 KL 上界正则器**

这是本文最核心的理论与算法贡献。单独最小化参考去噪器在学生样本上的 NELBO 并不能阻止模式坍缩（例如重复生成同一条容易去噪的序列也能获得极低参考损失）。为此，逆向蒸馏目标计算冻结参考与最优辅助去噪器在学生分布 $p_\theta$ 上的 NELBO 差值：

$$
\mathcal{L}_{\mathrm{ID}}(\theta) = \mathcal{L}_{\mathrm{NELBO}}(f_{\mathrm{ref}}, p_\theta) - \min_{f} \mathcal{L}_{\mathrm{NELBO}}(f, p_\theta)
$$

作者在 Proposition 1 中通过将连续时间 SUBS 掩码去噪等价改写为任意随机揭掩码顺序 $\sigma$ 下的自回归预测，严格证明了对于任意序列长度和任意学生采样器，只要辅助去噪器族足够表达且达到最优，该总体逆向蒸馏损失就是序列级 KL 散度的上界：$\mathcal{L}_{\mathrm{ID}}(\theta) \ge D_{\mathrm{KL}}(p_\theta \,\|\, p_{\mathrm{ref}})$（此前 IDLM 仅证明了单 token 与联合反向过程的情形）。

为了在训练中高效落实且将梯度传回学生，IDRF 直接复用奖励分支采出的在策略中间状态 $x_{t_j}$（$j \sim \mathcal{U}\{1,\dots,K\}$），将学生输出的概率分布 $\widetilde{x} = G_\theta(x_{t_j})$（已揭示位置为 one-hot）作为单纯形上的软目标，从中独立采样可见 token 构造一次新的前向加噪上下文 $z$，分别用 $f_{\mathrm{ref}}$ 和动态拟合的辅助网络 $f_\psi$ 计算软目标交叉熵之差，并采用半梯度（semi-gradient）更新——固定 rollout 状态与采样出的加噪上下文，仅让梯度穿过软目标 $\widetilde{x}$。作者进一步证明（Corollary 1），在最优辅助模型下，这一实用代理目标上界约束了学生在各步 rollout 状态上的一步补全混合分布 $\bar{q}_\theta$ 到参考分布的 KL 散度（且 $j=1$ 时恰好对应最终生成分布 $p_\theta$）。消融表明，直接在在策略状态 $x_{t_j}$ 上评估远优于对完成样本 $x_0$ 重新前向加噪，因为后者与少步采样实际访问的上下文分布存在偏移。

### 损失函数 / 训练策略
整体优化是一个极小极大交替过程：

$$
\min_\theta \max_\psi \; \mathcal{L}_{\mathrm{R}}(\theta) + \lambda_{\mathrm{ID}} \, \mathbb{E}_{j, x_{t_j}} \bigl[ \mathcal{L}_{\mathrm{NELBO}}(f_{\mathrm{ref}}, \widetilde{x}) - \mathcal{L}_{\mathrm{NELBO}}(f_\psi, \widetilde{x}) \bigr]
$$

每次迭代先在学生的在策略状态上对辅助去噪器 $f_\psi$ 做若干步更新以追踪当前学生分布，再用同一批 rollout 联合更新学生 $G_\theta$。关键超参按任务配置：
- **调控 DNA 设计**：$K=8$ 步（对比基线 128 步），$\lambda_{\mathrm{ID}}=0.2$，每轮 256 条 rollout，辅助/学生更新比 $4:2$，AdamW 学习率 $10^{-4}$，裁剪 $\varepsilon=0.2$，共 500 轮（单张 RTX 6000）。
- **CLIP 引导图像生成（MaskGIT）**：$K=4$ 步加 1 步终态清理（对比 128 步参考），$\lambda_{\mathrm{ID}}=0.5$，训练时无分类器引导 $w=0$，每轮 64 条 rollout（16 组 × 4），辅助/学生更新比 $1:1$，AdamW 学习率 $3\times 10^{-5}$，共 80 轮。
- **Amazon 评论情感控制（MDLM）**：$K=16$ 或 $32$ 步（对比 128 步参考），$\lambda_{\mathrm{ID}}=0.01$，每轮全局 64 条 rollout（8 × A100），辅助/学生更新比 $1:1$，Adam 学习率 $10^{-6}$，共 10,000 轮。

## 实验关键数据

### 主实验
论文在生物序列、视觉和自然语言三个模态的掩码离散扩散模型上验证了 IDRF。

**表 1：调控 DNA 序列设计（HepG2 增强子，640 条序列 × 3 种子均值）**

| 方法 | Pred-Activity ↑ | ATAC-Acc (%) ↑ | 3-mer Corr. ↑ | Log-Lik ↑ | Entropy | 采样步数 ↓ |
|------|-----------------|----------------|---------------|-----------|---------|-----------|
| Reference (预训练) | 0.18 | 2.0 | -0.042 | -262 | 1.340 | 128 |
| CFG | 5.02 | 91.7 | 0.743 | -265 | 1.259 | 128 |
| DRAKES | 5.61 | 92.3 | **0.887** | -264 | 1.293 | 128 |
| SEPO + GF | **7.66** | 47.4 | 0.640 | -248 | 1.177 | 128 |
| SDPO (Han et al.) | 6.30 | 94.8 | 0.900 | -246 | -- | 128 |
| **IDRF (ancestral, 本文)** | 7.22 | **95.3** | 0.683 | -257 | 1.255 | **8** |
| **IDRF (max-conf, 本文)** | 7.31 | 92.3 | 0.718 | -253 | 1.243 | **8** |
| RLOO w/o $\mathcal{L}_{\mathrm{ID}}$ | 7.68 | 37.8 | 0.378 | -204 | 1.036 | 8 |

**表 2：CLIP 引导 MaskGIT 图像生成（10 个 ImageNet 类别，共 1,000 张图；CLIP 为优化目标，其余为留出评估指标）**

| 方法 | 采样步数 ↓ | CLIP ↑ | ImageReward ↑ | PickScore ↑ | HPSv2.1 ($\times 100$) ↑ |
|------|-----------|--------|---------------|-------------|--------------------------|
| Reference ($w=0$) | 4 | 14.00 | -2.17 | 18.24 | 14.67 |
| Reference ($w=3$) | 128 | 23.11 | -0.73 | 21.10 | 25.05 |
| ReDGE ($w=3$, +400 推理梯度步) | 20 | **37.77** | 0.30 | 21.38 | 25.98 |
| RLOO w/o $\mathcal{L}_{\mathrm{ID}}$ | 4 | 26.12 | -0.49 | 20.61 | 22.57 |
| **IDRF (本文, $w=0$)** | **4** | 27.74 | **0.88** | **22.11** | **27.72** |

**表 3：Amazon Fashion 评论一星情感控制（$\log P(1\star)$ 为优化目标，其余为留出指标；GM 为与真实一星评论的梯度矩距离）**

| 方法 | 采样步数 ↓ | $\log P(1\star)$ ↑ | GenPPL ↓ | 平均长度 | EOS (%) ↑ | Norm. ent. ↑ | GM ↓ |
|------|-----------|--------------------|----------|----------|-----------|--------------|------|
| Real one-star (真实数据) | -- | -0.950 | 53.3 | 32.2 | 100.0 | 0.948 | 0.03 |
| MDLM Reference | 128 | -5.070 | 91.7 | 27.8 | 100.0 | 0.955 | 2.45 |
| RLOO w/o $\mathcal{L}_{\mathrm{ID}}$ | 32 | **-0.008** | 76.9 | 126.8 | 9.4 | 0.719 | 28.81 |
| **IDRF (本文, 32 步)** | 32 | -0.044 | **65.4** | 44.1 | **100.0** | 0.902 | **10.86** |
| **IDRF (本文, 16 步)** | **16** | -0.031 | 107.3 | 37.4 | **100.0** | **0.922** | 11.44 |

### 消融实验
**表 4：逆向蒸馏评估状态选择消融（DNA 设计，$K=8$）**

| 采样器 | $\mathcal{L}_{\mathrm{ID}}$ 评估状态 | Pred-Activity ↑ | ATAC-Acc (%) ↑ | 3-mer Corr. ↑ | Log-Lik |
|--------|---------------------------------------|-----------------|----------------|---------------|---------|
| Ancestral | on-policy $x_{t_j}$ (IDRF) | **7.22** | **95.3** | **0.683** | -257 |
| Ancestral | forward-masked $x_0$ | 5.89 | 52.5 | 0.273 | -261 |
| Max-conf | on-policy $x_{t_j}$ (IDRF) | **7.31** | **92.3** | **0.718** | -253 |
| Max-conf | forward-masked $x_0$ | 6.23 | 42.8 | 0.408 | -224 |

### 关键发现
- **逆向蒸馏是抑制多模态 reward hacking 的关键**：去掉 $\mathcal{L}_{\mathrm{ID}}$ 后，DNA 任务的 ATAC-Acc 从 95.3% 暴跌至 37.8%（128 步下更是彻底崩塌至 0.1%，且 99.3% 以上序列完全丢失碱基 T）；图像任务中 4 步 RLOO 的 ImageReward 跌至 -0.49 且生成模糊；文本任务中 90.6% 的样本不再输出 `EOS` 并顶满 127 token 长度上限（词重复率中位数高达 66%，而 IDRF 仅为 14%）。
- **在策略状态至关重要**：表 4 显示，如果把 $\mathcal{L}_{\mathrm{ID}}$ 改在终态样本 $x_0$ 重新前向掩码后的状态上评估，ATAC-Acc 在两种采样器下分别骤降 42.8 和 49.5 个百分点，说明直接对齐少步采样器实际经过的中间状态对保持少步质量不可替代。
- **极少步数即可超越多步参考**：在 MaskGIT 上，IDRF 仅用 4 步且无需 CFG（$w=0$）就在全部三个留出人类偏好指标（ImageReward、PickScore、HPSv2.1）上全面超越 128 步 CFG 参考（$32\times$ 步数缩减）以及每图需 400 步推理梯度更新的 ReDGE。
- **传统单指标可能漏检退化**：在 DNA 任务中，坍缩的 reward-only 模型在预训练模型下的估计 Log-Lik（-204 和 -163）反而高于所有正常模型；在文本任务中，无限复读的 RLOO 的 GenPPL（76.9）甚至低于参考模型（91.7）。这说明评估离散扩散奖励微调必须结合生物/格式/分布级留出指标（如 ATAC-Acc、EOS 比例、GM 距离）。

## 亮点与洞察
- **用可计算的去噪损失差替代不可计算的序列级 KL**：作者将 IDLM 的逆向蒸馏从纯蒸馏场景迁移为奖励微调的正则项，并补全了任意序列长度、任意采样器下的序列级 KL 上界证明（Proposition 1），绕过了 MDM 似然不可解与参考模型 rollout 绑定的双重障碍。
- **同一批少步轨迹“一鱼两吃”**：奖励分支利用轨迹的离散动作序列算无偏策略梯度，正则分支利用同一轨迹的中间状态软预测算逆向蒸馏，把“步数蒸馏”和“奖励对齐”自然融进一次微调中，无需预训练数据也不要求奖励可微。
- **对评估基线与指标陷阱的严谨核查**：作者在复现 SEPO 时发现其开源绘图脚本误选了 GM12878（output 0）而非 HepG2（output 1）的 ATAC 通道，并在附录中透明对比了原始与统一协议下的结果，同时指出 Log-Lik 与 GenPPL 在 reward hacking 下的失灵现象。
- **可迁移思路**：这种“冻结参考 + 动态辅助拟合学生分布”的相对去噪差值正则器，原则上可迁移至任意难以计算精确边缘似然的离散或混合生成模型（如多模态统一离散扩散、蛋白质/分子图离散流匹配）的后训练对齐。

## 局限与展望
- **对抗极小极大优化的不稳定性与额外开销**：正如作者承认的，学生与辅助去噪器构成交替极小极大博弈，训练对两者的更新步数比（如 DNA 用 4:2，图像与文本用 1:1）和学习率较敏感，且辅助网络带来了额外的显存和前向/反向计算成本。
- **理论界与实际采样分布之间仍有缝隙**：实际目标的 KL 上界针对的是各步一步补全的混合分布 $\bar{q}_\theta$，而非严格控制最终多步采样的精确边缘分布 $p_\theta$（虽然 $j=1$ 分量等于 $p_\theta$）。
- **模型规模与复杂推理任务尚未验证**：当前实验模型规模相对中等（DRAKES DNA 模型、Halton-MaskGIT-L、OpenWebText MDLM），尚未在十亿参数级扩散大语言模型（如 LLaDA、Dream）或数学/代码长程推理任务上验证其扩展性与辅助网络开销。

## 相关工作与启发
- **vs IDLM (Li et al., 2026)**：IDLM 提出逆向蒸馏用于纯分布匹配蒸馏以复现教师模型，且理论界仅覆盖单 token 和联合反向过程；IDRF 将其改造为奖励微调的 KL 正则器，补全了全序列任意采样器的 KL 上界证明，并结合在策略少步轨迹的 RLOO 策略梯度实现奖励最大化。
- **vs DRAKES (Wang et al., 2025a)**：DRAKES 通过 Gumbel-softmax 可微松弛反传奖励，并逐时间步惩罚与参考模型反向转移的 KL 散度，要求奖励可微且绑定参考模型的 128 步采样路径；IDRF 支持黑盒不可微奖励，无需参考 rollout，仅用 8 步就在 DNA 任务上取得更高的活性（7.22 vs 5.61）和可及性（95.3% vs 92.3%）。
- **vs d1 / SPG / TraceRL**：这类扩散 LLM 的 RL 方法通过掩码似然近似、证据上下界或记录轨迹策略梯度来解决似然难题，但仍运行在较多采样步数下且依赖近似似然；IDRF 直接面向少步采样机制，用序列级逆向蒸馏正则器提供更强的防 hacking 保障。
- **vs Diff-Instruct++ / DMDR / Soft-Di[M]O**：连续扩散已有将分布匹配蒸馏与 RL 结合的工作，离散图像领域 Soft-Di[M]O 则需要真实图像做对抗微调及可微奖励；IDRF 将“联合少步蒸馏与奖励微调”推广到通用掩码离散扩散，且完全免去预训练数据与奖励梯度依赖。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将逆向蒸馏转化为序列级 KL 正则器并给出通用长度与采样器的理论界，与少步 MDP 策略梯度结合十分自然。
- 实验充分度: ⭐⭐⭐⭐☆ 横跨 DNA、图像、文本三模态且留出指标与消融设计扎实，但尚未在更大规模扩散 LLM 上验证。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导、方法动机与实验分析清晰克制，对基线评测差异和局限性的交代也很透明。
- 价值: ⭐⭐⭐⭐⭐ 为离散扩散模型的少步高效对齐提供了一条免似然、免可微奖励、免参考 rollout 的通用新路径。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Fine-Tuning on Self-Generated and Reward-Weighted Data: Learning Dynamics, Convergence Rates, and Benefits of Off-Policyness](fine-tuning_on_self-generated_and_reward-weighted_data_learning_dynamics_converg.md)
- [\[ICLR 2026\] SPG: Sandwiched Policy Gradient for Masked Diffusion Language Models](../../ICLR2026/reinforcement_learning/spg_sandwiched_policy_gradient_for_masked_diffusion_language_models.md)
- [\[ICLR 2027\] Hyperbolic Inverse Reinforcement Learning](hyperbolic_inverse_reinforcement_learning.md)
- [\[ICLR 2026\] Proximal Supervised Fine-Tuning](../../ICLR2026/reinforcement_learning/proximal_supervised_fine-tuning.md)
- [\[CVPR 2026\] PlannerRFT: Reinforcing Diffusion Planners through Closed-Loop and Sample-Efficient Fine-Tuning](../../CVPR2026/reinforcement_learning/plannerrft_reinforcing_diffusion_planners.md)

</div>

<!-- RELATED:END -->
