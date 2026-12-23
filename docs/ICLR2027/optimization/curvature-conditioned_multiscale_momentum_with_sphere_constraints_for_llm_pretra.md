---
title: >-
  [论文解读] Curvature-Conditioned Multiscale Momentum with Sphere Constraints for LLM Pretraining
description: >-
  [ICLR 2027][优化/理论][大语言模型预训练] 本文提出曲率条件化的球面约束多尺度动量方法（以 `MuonM` 为代表），仅在损失地形的平坦子空间注入慢衰减动量以降低梯度噪声，同时以可学习半径的 Frobenius 球面约束配合平行移动消除参数范数膨胀与有效学习率坍缩，在 0.12B–2.3B 稠密与 MoE 模型预训练中稳定将验证损失较 Muon 降低约 0.03、较球面约束 MuonS 降低约 0.02。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "大语言模型预训练"
  - "多尺度动量"
  - "球面约束"
  - "平行移动"
  - "Muon 优化器"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/curvature-conditioned_multiscale_momentum_with_sphere_constraints_for_llm_pretra/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/curvature-conditioned_multiscale_momentum_with_sphere_constraints_for_llm_pretra/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Curvature-Conditioned Multiscale Momentum with Sphere Constraints for LLM Pretraining

**会议**: ICLR 2027  
**arXiv**: [2608.28442](https://arxiv.org/abs/2608.28442)  
**OpenReview**: [https://openreview.net/forum?id=C6FKzgeUB4](https://openreview.net/forum?id=C6FKzgeUB4)  
**领域**: 优化/理论  
**关键词**: 大语言模型预训练, 多尺度动量, 球面约束, 平行移动, Muon 优化器  
**网页版**: [https://papernotes.org/ICLR2027/optimization/curvature-conditioned_multiscale_momentum_with_sphere_constraints_for_llm_pretra/](https://papernotes.org/ICLR2027/optimization/curvature-conditioned_multiscale_momentum_with_sphere_constraints_for_llm_pretra/)  

## 一句话总结
本文提出曲率条件化的球面约束多尺度动量方法（以 `MuonM` 为代表），仅在损失地形的平坦子空间注入慢衰减动量以降低梯度噪声，同时以可学习半径的 Frobenius 球面约束配合平行移动消除参数范数膨胀与有效学习率坍缩，在 0.12B–2.3B 稠密与 MoE 模型预训练中稳定将验证损失较 Muon 降低约 0.03、较球面约束 MuonS 降低约 0.02。

## 研究背景与动机
大语言模型（LLM）预训练占据了绝大部分算力成本，而随机梯度噪声占主导与高度病态的损失地形是优化加速的两大根本障碍。前人研究已经表明，深度网络损失函数的 Hessian 谱呈现出极少数大特征值（尖锐方向）与海量近零或负特征值（平坦方向）并存的结构；训练后期的最终损失下降主要由平坦方向上的缓慢推进决定，但全局学习率却受限于尖锐方向的最大特征值与噪声水平。AdamW 和 Muon 等自适应优化器通过逐坐标或分块矩阵白化部分缓解了病态曲率，但平坦方向上的有效进展依然缓慢；另一些近期工作尝试识别平坦方向并直接放大该子空间的学习率，却同时放大了平坦方向上的随机噪声，导致收益有限甚至引发震荡。

从降噪视角切入，在梯度变化缓慢的平坦方向使用更慢衰减的动量（更小的衰减系数 $\alpha$）可以更有效地平滑随机噪声，而如果把慢动量无差别施加到尖锐方向，过长的历史记忆则会引入严重偏差并破坏稳定性。更棘手的是，即便只在平坦方向叠加慢动量，将其直接嫁接到带权重衰减的 Muon 上依然会遇到隐蔽的动力学退化：慢动量在噪声主导下会显著拉大权重矩阵的 Frobenius 范数，而带 RMSNorm 的现代 Transformer 存在尺度不变性，权重范数膨胀会直接压低有效学习率（角更新速率 $\|\Delta W\|_F / \|W\|_F$），使前期的加速优势在后期被基线逐步追平；单纯调大权重衰减系数虽然能把范数压回去，却会令最终损失更差。

因此，本文从「曲率分离 + 流形几何约束」两个维度同时破局。**核心 idea：仅在平坦子空间内将快速适应曲率变化的快动量与强降噪的慢动量线性融合，并用带可学习标量半径的 Frobenius 球面约束取代权重衰减，同时对双尺度动量执行球面平行移动，从而在不引发范数膨胀与方向畸变的前提下释放多尺度动量在 LLM 预训练中的加速潜力。**

## 方法详解

### 整体框架
`MuonM` 将每个 Transformer 权重矩阵重参数化为「可学习标量半径 × 固定 Frobenius 范数球面方向」，把参数更新转化为球面流形上的角速度演化。在每一步迭代中，方法先将随机梯度投影到当前切空间，并用球面平行移动将上一步的快、慢双尺度动量缓冲迁入新切空间完成更新；随后利用在线幂迭代估计快动量的前 10% 奇异子空间作为尖锐方向，取其正交补并投影回切空间得到平坦子空间投影；最后将经 `msign` 预处理的快动量与经行缩放并投影到平坦方向的慢动量合成，按球面收缩（retraction）完成权重更新。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["当前权重与随机梯度"] --> B["带可学习半径的球面重参数化<br/>解耦径向尺度与球面角更新"]
    B --> C["切空间投影与平行移动<br/>同步迁移快/慢双尺度动量"]
    C --> D["在线奇异子空间平坦方向投影<br/>过滤前 10% 尖锐奇异方向"]
    D --> E["曲率条件化多尺度动量融合<br/>msign 快动量 + 平坦慢动量"]
    E --> F["球面收缩更新权重"]
```

### 关键设计

**1. 带可学习半径的球面重参数化：解耦径向膨胀与有效学习率**

在带权重衰减的普通欧氏更新中，加入慢衰减动量会因噪声的长期累积而持续推高权重 Frobenius 范数（作者在附录 E.2 的随机游走模型中给出了闭式证明），进而导致角更新意义下的有效学习率 $\|\Delta W\|_F / \|W\|_F$ 过快衰减。为彻底消除权重衰减与范数漂移的耦合，本文将每个 Transformer 权重矩阵重参数化为 $W = r \widehat{W}$，其中 $\widehat{W}$ 始终约束在固定 Frobenius 范数球面 $S_R = \{\|\widehat{W}\|_F = R\}$ 上，$r \in \mathbb{R}$ 为可学习标量。相比固定范数的球面优化器（如 MuonH、SSO），可学习半径能自动适应不同层和不同模块间的天然尺度异质性；对于词表异质性强的 Embedding 与 Output 矩阵，则进一步采用逐行重参数化 $W = \operatorname{diag}(\gamma)\widehat{W}$，使每一行在各自球面上更新。同时将更新方向重缩放到半径 $R$，使学习率 $\eta_k$ 直接等价于球面角速度，显著降低了不同训练步长下的最优学习率漂移。

**2. 切空间投影与平行移动：防止慢动量在弯曲流形上累积方向畸变**

在球面流形上执行动量法时，梯度需先投影到当前点的切空间 $P_{T_{W_k} S_R}(G_k) = G_k - \frac{\langle G_k, W_k \rangle}{R^2} W_k$，而上一步保存在旧切空间 $T_{W_{k-1}} S_R$ 中的动量不能直接与当前切空间向量相加，否则随着参数沿球面移动，历史动量会逐渐偏离切空间并引入累积方向误差。本文利用 Frobenius 球面平行移动的闭式表达式，在每步更新前将快、慢两个动量缓冲从 $T_{W_{k-1}} S_R$ 无损迁移到 $T_{W_k} S_R$：

$$T_{w \to w'}(v) = v - \frac{\langle v, w' \rangle}{R^2 + \langle w, w' \rangle}(w + w')$$

这一设计对慢动量尤为关键：快动量衰减率 $\alpha_{\text{fast}}=0.05$（半衰期约 14 步），跨越的球面角度很小，跳过平行移动几乎无损；但慢动量衰减率 $\alpha_{\text{slow}}=0.001$（半衰期约 700 步），记忆横跨数百次参数更新，切空间方向已发生显著旋转，若无平行移动，慢动量累积的几何畸变会彻底破坏收益。

**3. 在线奇异子空间平坦方向投影：以可忽略开销分离尖锐与平坦子空间**

直接估计整层 Hessian 特征空间代价过高。依托已有实证发现——对于矩阵块 $W \in \mathbb{R}^{m \times n}$，梯度 Gram 矩阵 $G^\top G$ 与 $GG^\top$ 的顶部特征空间与逐行、逐列 Hessian 的尖锐子空间高度重合——本文用更平稳的 Nesterov 快动量 $\widetilde{M}_k^{\text{fast}}$ 替代单步随机梯度，维护一个低秩右投影矩阵 $P_k^{\text{right}} \in \mathbb{R}^{n \times d}$（实验中取 $d = 0.1n$，即前 10% 作为尖锐方向），每步仅需一次在线幂迭代并用 `msign` 替代昂贵的 QR 分解来维持正交性：

$$P_k^{\text{right}} = \operatorname{msign}\!\left((\widetilde{M}_k^{\text{fast}})^\top \widetilde{M}_k^{\text{fast}} P_{k-1}^{\text{right}}\right), \qquad P_k^{\text{left}} = \operatorname{msign}\!\left(\widetilde{M}_k^{\text{fast}} P_k^{\text{right}}\right)$$

随后通过左右同时投影到正交补并叠加坡度切空间投影，得到平坦方向算子 $Q_k(U) = P_{T_{W_k} S_R}\!\big((I_m - P_k^{\text{left}}(P_k^{\text{left}})^\top)\, U\, (I_n - P_k^{\text{right}}(P_k^{\text{right}})^\top)\big)$。由于 Newton-Schulz 迭代的 FLOPs 与短边平方成正比，在 $d=0.1n$ 时这两次小型 `msign` 的计算开销仅为全矩阵 `msign` 的约 $(0.1)^2 = 1\%$。对于 Embedding/Output 层，则直接依据 Adam 二阶矩范数剔除前 10% 最尖锐的行，其余行视为平坦方向。

**4. 曲率条件化多尺度动量融合：平坦方向降噪与尖锐方向稳态兼得**

即使采用在线投影，特征空间估计仍存在误差且 Hessian 主方向会随训练旋转；如果只用单一各向异性动量，尖锐方向的梯度突刺一旦渗入慢衰减通道就会长期滞留并引发震荡。本文在切空间内同时维护快动量 $M_k^{\text{fast}}$ 与慢动量 $M_k^{\text{slow}}$：尖锐方向仅依赖经 `msign` 预处理的 Nesterov 快动量以迅速响应曲率变化、守住边缘稳定性（Edge of Stability）；平坦方向则在此基础上按权重 $\chi$ 叠加经行归一化对齐尺度的慢动量，最终合成更新方向并做球面收缩：

$$U_k = \operatorname{Norm}_R\!\left(P_{T_{W_k} S_R}\operatorname{msign}(\widetilde{M}_k^{\text{fast}})\right) + \chi\, Q_k\!\left(\operatorname{RowScale}_{R/\sqrt{m}}(M_k^{\text{slow}})\right)$$

按行归一化处理慢动量而非为其专门构造二阶预处理器，既呼应了行间 Hessian 近似对角的经验观察，又使慢动量与 `msign` 项保持一致的范数量级，实现低开销的方差抑制。

### 损失函数 / 训练策略
- **参数分组策略**：2D Transformer 权重矩阵使用 `MuonM`（算法 1）；Bias、RMSNorm 向量与分组半径向量使用球面约束 Adam；Embedding 与 Output 层采用逐行球面约束的 Adam + 平坦行慢动量；独立标量（及可互换的合并标量半径）直接使用无权重衰减的 Adam，且所有参数共享同一套峰值学习率。
- **默认超参数**：除特别说明外，统一采用 $\alpha_{\text{fast}} = 0.05$（动量 0.95）、$\alpha_{\text{slow}} = 0.001$（动量 0.999）、慢动量融合系数 $\chi = 0.2$、尖锐子空间比例 10%；`msign` 采用 Polar Express 系数的 6 步 Newton-Schulz 迭代。
- **慢动量衰减预热（Warmup）**：训练初期梯度变化剧烈，因此对 $\alpha_{\text{slow}, t}$ 施加两阶段预热：在学习率预热阶段 $t \le T_{\text{warmup}}$ 保持 $\alpha_{\text{slow}, t} = \alpha_{\text{fast}}$，在 $(T_{\text{warmup}}, 2T_{\text{warmup}}]$ 内按倒数线性平滑过渡到目标 $\alpha_{\text{slow}}$，此后保持恒定。
- **峰值学习率经验法则**：在跨模型规模与长训练周期的实验中，作者发现 `MuonM` 无需单独网格搜索，直接取 `MuonS` 最优峰值学习率的约 $2/3$ 即可稳定取得最优结果。

## 实验关键数据

### 主实验
实验在 350B 高质量预训练语料上进行，覆盖 0.12B–1.4B 稠密（LLaMA 架构，约 100 TPP，batch size 约 0.5M tokens）与 0.64B/2.3B MoE（含 MLA 与共享专家，约 500 激活 TPP，batch size 4M tokens）模型，以及 Cosine 与 WSD 两种学习率调度。原文主结果多以验证损失曲线和幂律拟合图呈现，下表汇总了文中明确报告的定量指标与长周期标度律结果：

| 实验设定 / 模型 | 评估指标 | MuonM（本文） | MuonS（球面基线） | Muon（权重衰减基线） | 关键提升 |
|---|---|---|---|---|---|
| Dense 0.12B（100 TPP, Cosine） | 相对终末验证损失差 | **最低** | 比 MuonM 高 +0.019 | 比 MuonM 高 +0.028 | 较 Muon 降 0.028，较 MuonS 降 0.019；显著优于 AdEMAMix 与 EMA-Nesterov |
| Dense 0.12B–1.4B（0.12B/0.25B/0.6B/1.4B） | 终末验证损失（全规模一致） | **最低** | 比 MuonM 高约 +0.02 | 比 MuonM 高约 +0.03 | 在 0.12B 到 1.4B 全部 4 个规模上稳定领先 |
| Dense 0.12B 长周期标度律（100–1000 TPP） | 拟合渐近损失 $L_\infty$（$L(N)=L_\infty+AN^{-\gamma}$） | **2.8884** | 2.9100 | 2.9157 | 随 token 预算拉长，相对基线的优势持续扩大 |
| Dense 0.12B（20k → 200k steps） | 最优峰值学习率漂移 | 7e-3 → 4.5e-3（取 MuonS 的 2/3） | 1e-2 → 7e-3 | 5e-3 → 1e-3 | 球面方法最优学习率随训练步数衰减极缓，跨预算迁移性更强 |
| MoE 0.64B (A0.13B) & 2.3B (A0.36B) | 终末验证损失（Cosine & WSD） | **最低** | 次优 | 最高 | 在稠密与 MoE 架构、Cosine 与 WSD 调度下均保持显著领先 |

### 消融实验
下表汇总了在 Dense-0.12B 上围绕球面约束、投影方向与平行移动的关键消融与对照结果（依据正文 §4、§6.1、§6.2 及图 3、图 5、图 6）：

| 配置 | 相对损失变化 / 表现 | 说明 |
|---|---|---|
| MuonM（完整方法） | **基准（较 Muon -0.028，较 MuonS -0.019）** | 球面约束 + 平坦方向慢动量 + 双动量平行移动 |
| 朴素多尺度动量 + 权重衰减（Alg. 3, $\lambda=0.1$） | 较 Muon 仅降 0.008（< 0.01） | 慢动量导致权重范数膨胀、有效学习率过早坍缩，后期被追平 |
| 朴素多尺度动量 + 增大权重衰减（$\lambda=0.2$） | 终末损失高于 Muon 基线 | 强压权重范数虽能恢复范数水平，但直接损害训练质量 |
| 仅球面约束 MuonS（$\chi=0$） | 较 Muon 降 0.009，且优于 MuonH 与 SSO | 可学习标量半径适配层间异质性，但尚未释放多尺度动量加速 |
| MuonM Sharp（将 $Q_k$ 替换为尖锐方向投影） | 相对 MuonM 损失显著上升（图 5 曲线偏高约 +0.01 以上） | 在尖锐方向施加慢动量会引入过大偏差并破坏稳定性 |
| 去除快动量平行移动（`no T: mfast`） | 相对 MuonM 几乎无变化 | 快动量半衰期仅约 14 步，切空间旋转极小，可安全省略 |
| 去除慢动量平行移动（`no T: mslow`） | 相对 MuonM 损失明显上升 | 慢动量半衰期约 700 步，缺少平行移动会累积严重切空间畸变 |
| 同时去除快、慢动量平行移动（`no T: mfast, slow`） | 与仅去除慢动量平行移动接近 | 进一步证实平行移动的核心必要性完全落在慢动量上 |

### 关键发现
- **球面约束是释放多尺度动量的前提，而非简单叠加**：在权重衰减体系下加入平坦方向慢动量仅带来 0.008 的微弱收益，而在球面约束体系下同样加入慢动量带来 0.019 的净收益（叠加球面本身 0.009 共 0.028），说明消除有效学习率坍缩后多尺度动量的降噪红利才真正兑现。
- **曲率选择与平行移动缺一不可**：把慢动量放到尖锐子空间会直接劣于基线；把慢动量的平行移动去掉同样导致明显掉点，而快动量的平行移动几乎不影响性能，这一经验现象与两者半衰期相差约 50 倍（14 步 vs. 700 步）完全吻合。
- **长训练周期与超参迁移优势突出**：在 100–1000 TPP 范围内，`MuonM` 的渐近拟合损失 $L_\infty=2.8884$ 显著低于 `MuonS`（2.9100）和 `Muon`（2.9157），且优势随训练长度单调放大；同时 `MuonS/MuonM` 在 20k 到 200k 步间最优学习率仅从 `1e-2`/`7e-3` 微调至 `7e-3`/`4.5e-3`，远比 `Muon`（`5e-3` 骤降至 `1e-3`）稳定。
- **理论与实验一致**：在幂律谱特征空间线性回归代理模型下（定理 7.2 与推论 7.5），仅在平坦方向注入慢动量可通过降低学习率同时缩减噪声累积并加速信号学习，最优超参下的损失缩放比为 $\Gamma_\chi^{-s/(s+1)}$、迭代复杂度加速比为 $\Gamma_\chi^{-1}$，且随 $\chi/\alpha_{\text{slow}}$ 增大而增强。

## 亮点与洞察
- **精准定位朴素多尺度动量失效的动力学根因**：作者没有止步于「加慢动量效果不明显」的表面现象，而是结合范数演化曲线与随机游走理论，指明慢动量会推高权重范数从而导致归一化网络中的有效学习率坍缩。这一诊断解释了为何单纯调大权重衰减反而更差，也指明了用流形约束取代权重衰减的必然性。
- **工程开销极低的曲率估计与流形实现**：利用 Nesterov 快动量的低秩在线幂迭代和 `msign` 正交化，将平坦方向投影的计算量压到全矩阵 `msign` 的约 1%；配合 FSDP 分片，额外显存（一份慢动量状态）与通信开销在大规模预训练中均可忽略。
- **统一的连续时间高阶 ODE 视角**：附录 D 将本文方法与 AdEMAMix、GPA、EMA-Nesterov、SODA 统一到矩阵多项式微分算子方程 $A(\frac{d}{dt})w_t + B(\frac{d}{dt})\nabla f(w_t)=0$ 下（双尺度对应三阶 ODE），为理解和设计更高阶多尺度动量优化器提供了清晰的分析工具。
- **可迁移的设计范式**：这套「可学习半径球面约束 + 慢状态平行移动 + 低秩子空间筛选」不仅适用于 Muon，论文中已经将其直接迁移到 Embedding/Output 层的逐行 Adam 上，未来同样可用于 AdamW 或 SOAP 等任意自适应优化器。

## 局限与展望
- **作者明确指出的两点局限**：其一，球面约束优化器的最优学习率调度（LR schedule）尚未系统研究，目前沿用了为权重衰减设计的 Cosine 与 WSD 调度；其二，慢动量分支目前只做了简单行归一化，尚未探索专门的二阶预处理器设计，仍有进一步加速空间。
- **评测维度与规模边界**：实验虽然覆盖了 0.12B–2.3B 稠密与 MoE 模型及最高 1000 TPP 的长周期小模型验证，但尚未在 7B+ 工业级大模型和下游基准任务（如 MMLU、GSM8K、代码评测）上验证验证损失下降向实际能力的转化，也未给出端到端吞吐（tokens/s）的实测对比数据。
- **理论假设与固定子空间比例的限制**：理论分析基于静态固定投影 $Q$ 的二次代理模型，未涵盖真实训练中 Hessian 特征空间旋转与球面流形几何的耦合；同时尖锐子空间比例固定为 10%，未来可探索按层或按训练阶段自适应调整子空间比例与慢动量系数 $\chi$。

## 相关工作与启发
- **vs AdEMAMix / EMA-Nesterov / GPA / SODA**：这些工作同样引入多尺度动量或双时间尺度平均来加速训练，但大多面向确定性优化直觉、在全参数空间施加慢动量并依赖权重衰减。本文证明在噪声主导的 LLM 预训练中，必须将慢动量限制在平坦子空间并用球面约束替代权重衰减，在 0.12B 模型上显著超越 AdEMAMix 与 EMA-Nesterov。
- **vs MuonH / SSO**：这两类近期工作同样用球面约束取代权重衰减以稳定有效学习率，但仅采用固定半径或谱球面约束且未结合多尺度动量。本文的 `MuonS` 凭借可学习标量半径已优于 MuonH 和 SSO，而 `MuonM` 进一步叠加平坦方向慢动量与平行移动，取得了更大幅度的损失下降。
- **vs 放大平坦方向学习率的方法（如 Sharpness Disparity / BSFA / Flat-Direction Enhancement）**：前人工作通过识别平坦方向并调大该方向学习率来加速，但会同步放大随机梯度噪声；本文沿用其曲率子空间估计思路，却改用慢衰减动量做方差缩减而非放大步长，实现了更稳健的加速。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将曲率条件化多尺度动量、可学习半径球面约束与平行移动有机结合，切中权重范数膨胀这一核心痛点。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖稠密与 MoE、0.12B–2.3B、100–1000 TPP 与多类强基线及精细消融，但缺少下游评测与实测吞吐表。
- 写作质量: ⭐⭐⭐⭐⭐ 动机推导、玩具实验、算法设计与线性回归理论环环相扣，逻辑清晰易读。
- 价值: ⭐⭐⭐⭐⭐ 对 LLM 预训练优化器设计有直接启发意义，额外计算开销极低且超参迁移性好，具备工业落地潜力。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Memory-Efficient LLM Pretraining via Minimalist Optimizer Design](../../ICML2026/optimization/memory-efficient_llm_pretraining_via_minimalist_optimizer_design.md)
- [\[ICLR 2027\] Optimality in Decentralized Optimization under Bandwidth Constraints](optimality_in_decentralized_optimization_under_bandwidth_constraints.md)
- [\[ICML 2026\] AdaGC: Enhancing LLM Pretraining Stability via Adaptive Gradient Clipping](../../ICML2026/optimization/adagc_enhancing_llm_pretraining_stability_via_adaptive_gradient_clipping.md)
- [\[ICLR 2027\] Bandit Submodular Maximization under Matroid Constraints: Learning Compressed Exchange Policy](bandit_submodular_maximization_under_matroid_constraints_learning_compressed_exc.md)
- [\[ICLR 2027\] Search Hardness-Aware LLM-Based Problem Formulation for Expensive Simulation-Driven Design](search_hardness-aware_llm-based_problem_formulation_for_expensive_simulation-dri.md)

</div>

<!-- RELATED:END -->
