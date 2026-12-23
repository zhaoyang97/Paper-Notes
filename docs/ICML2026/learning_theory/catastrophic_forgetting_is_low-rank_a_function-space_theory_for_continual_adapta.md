---
title: >-
  [论文解读] Catastrophic Forgetting is Low-Rank: A Function-Space Theory for Continual Adaptation
description: >-
  [ICML 2026][学习理论][神经正切核] 不再把灾难性遗忘当成"参数漂移"，而是在 NTK 体系下给出函数空间的闭式刻画：新任务训练通过跨任务核 $K_{AB}$ 把旧任务预测拽偏，且这个"遗忘向量"在训练前就能精确预测，并集中在旧任务核 $K_{AA}$ 的极少数特征模态上（1–6 个模态承载 50–90% 的遗忘能量），由此解释了为何参数空间正则器在共享头基准上会失效，并导出一个只保护脆弱子空间的谱正则化方法。
tags:
  - "ICML 2026"
  - "学习理论"
  - "持续学习"
  - "灾难性遗忘"
  - "NTK"
  - "神经正切核"
  - "函数空间"
  - "谱正则化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICML2026/learning_theory/catastrophic_forgetting_is_low-rank_a_function-space_theory_for_continual_adapta/)  
📖 在 [papernotes.org](https://papernotes.org/ICML2026/learning_theory/catastrophic_forgetting_is_low-rank_a_function-space_theory_for_continual_adapta/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Catastrophic Forgetting is Low-Rank: A Function-Space Theory for Continual Adaptation

**会议**: ICML 2026  
**arXiv**: [2606.18024](https://arxiv.org/abs/2606.18024)  
**代码**: 待确认  
**领域**: 学习理论 / 持续学习 / 灾难性遗忘 / NTK  
**关键词**: 灾难性遗忘, 神经正切核, 函数空间, 持续学习, 谱正则化  
**网页版**: [https://papernotes.org/ICML2026/learning_theory/catastrophic_forgetting_is_low-rank_a_function-space_theory_for_continual_adapta/](https://papernotes.org/ICML2026/learning_theory/catastrophic_forgetting_is_low-rank_a_function-space_theory_for_continual_adapta/)  

## 一句话总结
不再把灾难性遗忘当成"参数漂移"，而是在 NTK 体系下给出函数空间的闭式刻画：新任务训练通过跨任务核 $K_{AB}$ 把旧任务预测拽偏，且这个"遗忘向量"在训练前就能精确预测，并集中在旧任务核 $K_{AA}$ 的极少数特征模态上（1–6 个模态承载 50–90% 的遗忘能量），由此解释了为何参数空间正则器在共享头基准上会失效，并导出一个只保护脆弱子空间的谱正则化方法。

## 研究背景与动机
**领域现状**：持续适配（continual adaptation）——微调、对齐维护、分布漂移下的适配——长期受灾难性遗忘困扰。过去十年的缓解策略五花八门：参数正则（EWC、SI）、回放（replay、DER++）、知识蒸馏（LwF）、梯度投影（GPM、OGD），以及近年针对冻结骨干的参数高效持续学习（prompt pool、低秩适配器）。

**现有痛点**：这些方法大多"工程绕过"遗忘，却**没有机制性解释**——到底是哪些输出方向被拽偏了？为什么有的方向脆弱、有的方向不受影响？最接近的理论工作（Doan et al., 2021；Bennani et al., 2020）引入了跨任务 NTK 重叠矩阵，但只关心遗忘的**标量幅度/风险界**，强调任务对齐如何控制遗忘大小，没有刻画真实遗忘向量的**特征空间结构**。

**核心矛盾**：现有视角（参数漂移、回放、蒸馏）都答不出"哪些输出方向脆弱"这个问题。而这恰恰是关键——如果遗忘只发生在少数输出方向上，那么在所有参数方向（EWC）或所有输出方向（LwF）上平摊保护力度，就是低效甚至错位的。

**本文目标**：在函数空间里刻画遗忘——(1) 能否在跑新任务训练**之前**就预测出遗忘向量的方向和大小？(2) 这个向量在什么子空间里？(3) 脆弱子空间的维度由什么决定？

**切入角度**：把遗忘看成"NTK 干涉"。在 NTK 线性化下，新任务训练对参数的更新 $\delta$ 是闭式的，旧任务预测的变化 $\Delta f_A = J_A \delta$ 也就闭式可写。关键观察：构造跨任务雅可比 $J_B$ 用的是**新任务输入但旧任务权重**，所以整个预测器在新任务训练前就能算。

**核心 idea**：遗忘 = 跨任务核 $K_{AB}$ 作用在新任务残差上，方向被旧任务核 $K_{AA}$ 的特征结构锁定，因此"遗忘是低秩的"。

## 方法详解

### 整体框架
考虑两任务持续回归：先在任务 A 上训到 $\theta_A$，再从 $\theta_A$ 出发在任务 B 上训到 $\theta_B$。遗忘定义为任务 A 预测的诱导漂移，写成扁平向量

$$\Delta f_A := \mathrm{vec}\left[f_A(\theta_B) - f_A(\theta_A)\right] \in \mathbb{R}^{n_A d}$$

全文围绕一个核心命题（Proposition 1，闭式遗忘预测器）展开，再从它直接推出三个结构性后果——遗忘低秩、冻结线性头下线性化精确、Kronecker 分解锁定脆弱秩——最后顺着理论导出一个谱正则化探针来验证诊断。所有雅可比和核都在 $\theta_A$ 处取值：$J_A := \nabla_\theta f_A|_{\theta_A}$、$J_B := \nabla_\theta f_B|_{\theta_A}$，核为 $K_{AA}=J_A J_A^\top$、$K_{BB}=J_B J_B^\top$、$K_{AB}=J_A J_B^\top$。

### 关键设计

**1. 闭式遗忘预测器：训练前就算出遗忘向量的方向和大小**

任务 B 的目标是带 $L_2$ 漂移惩罚的 MSE：$\mathcal{L}_B(\theta) = \frac{1}{2}\|f_B(\theta)-y_B\|^2 + \frac{\lambda}{2}\|\theta-\theta_A\|^2$。在 NTK 线性化（$f_B(\theta_A+\delta)\approx f_B(\theta_A)+J_B\delta$）下，$\mathcal{L}_B$ 变成凸二次型，其最优解满足岭回归正规方程，再用 push-through 恒等式化成对偶形式 $\delta^\star = -J_B^\top(K_{BB}+\lambda I)^{-1} r_B$，代回任务 A 线性化即得

$$\Delta f_A = -K_{AB}(K_{BB}+\lambda I)^{-1} r_B$$

其中 $r_B := f_B(\theta_A) - y_B$ 是任务 B 在 $\theta_A$ 处的残差，$\lambda=0$ 时取 Moore-Penrose 伪逆。这个预测器的杀手锏在于：$K_{AB}$、$K_{BB}$、$r_B$ 全都只依赖 $\theta_A$ 和两任务数据，**不需要真跑任务 B 训练**就能算出遗忘。实测它和真实遗忘向量的余弦相似度 $>0.99$（Split-MNIST/CIFAR-10），在冻结骨干线性头 PEFT-CL 体系下更是结构精确，ViT-B/16 和 DINOv2 上 $1-\cos\text{sim}$ 低到 $10^{-6}$。

**2. 低秩结构：遗忘集中在 $K_{AA}$ 的极少数特征模态上**

把预测器在 $K_{AA}=U\Lambda U^\top$ 的特征基下展开 $\Delta f_A=\sum_i c_i u_i$，代入 SVD $J_A=U\Sigma V_A^\top$，模态 $i$ 上的系数为

$$c_i = -\sigma_i\, v_{A,i}^\top J_B^\top (K_{BB}+\lambda I)^{-1} r_B$$

所以 $|c_i|$ 继承了 $\sigma_i$ 的衰减，再被"$v_{A,i}$ 与残差驱动的任务 B 方向的对齐度"调制。当 $\Lambda$ 因谱偏置快速衰减、且跨任务对齐因子没有反常地集中在小 $\sigma_i$ 方向时，$\Delta f_A$ 就集中在 $K_{AA}$ 的顶部特征模态——作者把 $\mathrm{span}(u_1,\dots,u_k)$ 称为**脆弱子空间**。这里作者特意澄清一个易混淆点：低秩的不是"学习"而是"遗忘"——谱偏置让任何任务的 NTK 都低秩（$\Lambda$ 衰减），但式 (5) 的新意在于遗忘系数 $c_i$ 由一个**特定的跨任务乘积**决定，是"谱偏置衰减"和"跨任务对齐选哪些模态能被任务 B 真正移动"两个因子的复合。实测 1–6 个模态承载 50–90% 的遗忘能量。

**3. Kronecker 分解：把脆弱秩锁死为 $k^\star \approx C \cdot k_G$**

当 $f$ 对 $\theta$ 线性（冻结骨干 + 可训练线性头）时，Taylor 展开是等式，Proposition 1 精确成立、可在机器精度上验证。此时对冻结特征 $\phi(x)\in\mathbb{R}^F$、线性头 $W\in\mathbb{R}^{C\times F}$，MSE 雅可比在输出类之间块对角，于是

$$K_{AA} = I_C \otimes G, \qquad G_{ij}=\phi(x_i)^\top\phi(x_j)$$

$G$ 是单输出的特征 Gram 矩阵。因此 $G$ 的每个特征值在 $K_{AA}$ 里都有重数 $C$，脆弱子空间维度按

$$k^\star \approx C \cdot k_G$$

缩放，其中 $k_G$ 是 $G$ 的有效秩（特征 Gram 的主导特征值个数），实测 $k_G\in[1,5]$。这给了一个干净的设计标尺：$C=10$ 输出时 $k^\star\in[10,50]$，$C=100$ 时 $k^\star\in[100,500]$。在 softmax 交叉熵下归一化会耦合 $W$ 的行，式 (6) 只近似成立，规则退化成带软平台的设计启发式。这条标度律解释了为什么 $C$ 很大时，LwF 那种"宽"惩罚其实已经大半落在 $C\cdot k_G$ 维脆弱子空间里——targeted 和 broad 两种函数空间方法会收敛。

**4. 谱正则化探针：只在脆弱子空间里压漂移**

既然遗忘集中在 $K_{AA}$ 的 top-$k$ 特征空间，就只在那里加惩罚。任务 $\tau$ 训完后，在 $n_{\text{probe}}$ 个探针上算 $K_{\tau\tau}$ 的 top-$k$ 特征向量 $\{u_j^{(\tau)}\}$ 并存下参考输出 $f_\tau^{\text{ref}}$，后续训练的损失为

$$\mathcal{L}(\theta)=\mathcal{L}_{\text{new}}(\theta)+\sum_{\tau<t}\frac{\mu}{k}\sum_{j=1}^k\left(u_j^{(\tau)\top}\left[f_\tau(\theta)-f_\tau^{\text{ref}}\right]\right)^2$$

补空间 $(nd-k)$ 维上的漂移完全不约束，保留充分可塑性——这正是它区别于 EWC（约束全部 $p$ 个参数方向）和 LwF（约束全部 $nd$ 个输出方向）的地方。作者强调谱正则只是理论的**诊断工具/探针**，它的稳定增益用来佐证"脆弱子空间"诊断，而非论文的中心主张。

## 实验关键数据

三个基准：Split-MNIST（5 任务，MLP）、Split-CIFAR-10（5 任务，~200k 参数 CNN），各有**共享头**（单输出层覆盖所有类的并集，更难的体制）和多头两种变体；Split-CIFAR-100 用冻结 ImageNet ResNet-18（10 任务，冻结骨干线性头 PEFT-CL 体制，线性化精确）。报告末任务准确率（Acc↑）和遗忘（Fgt↓，平均每任务准确率下降），5–10 个种子。

### 主实验：共享头上参数空间方法全军覆没，函数空间方法成功

| 方法 | MNIST Acc↑ | MNIST Fgt↓ | CIFAR-10 Acc↑ | CIFAR-10 Fgt↓ |
|------|-----------|-----------|--------------|--------------|
| No reg | 19.7 | 99.6 | 17.5 | 85.8 |
| EWC（参数空间） | 19.8 | 99.5 | 18.7 | 88.7 |
| SI（参数空间） | 22.2 | 96.4 | 17.8 | 85.5 |
| Replay | 56.7 | 53.3 | 21.5 | 82.7 |
| DER++ | 65.9 | 42.0 | 28.4 | 78.6 |
| LwF（函数空间·宽） | 80.3 | 23.9 | 29.0 | 77.4 |
| **Spectral（函数空间·targeted）** | **77.9** | **11.3** | **32.0** | **51.6** |

谱正则在 CIFAR-10 上显著胜过 LwF（$p=0.002$）。EWC、SI 这类参数空间方法和 No reg 几乎一样烂（Acc ~20%），因为对角 Fisher 在参数坐标里各向异性，跟输出空间的秩-$k$ 投影器 $U_k U_k^\top$ 对不齐，没法把"每参数 Fisher 质量"转成"选择性保护脆弱输出模态"。

### 漂移分解：直接验证低秩主张

| 方法 | 脆弱子空间漂移↓ | 补空间漂移 | 比值 |
|------|-------------|----------|------|
| No reg | 305.1 | 142.8 | 0.5:1 |
| EWC（best） | 262.5 | 92.9 | 0.4:1 |
| Replay（100） | 278.9 | 144.5 | 0.5:1 |
| LwF（50p） | 161.4 | 124.4 | 0.8:1 |
| **Spectral（μ=10）** | **2.0** | 146.7 | **75:1** |

Split-MNIST 共享头、$k=10$ 下，谱正则把脆弱子空间漂移压了 $150\times$（305.1→2.0），而补空间漂移几乎不动——LwF 是两者按比例同压，谱正则是"只压脆弱、放任补空间"，恰好是理论预测的结构性区别。

### 关键发现
- **遗忘活在输出空间、不在参数空间**：EWC/SI/GPM 四个参数空间方法在共享头上全失败，与"脆弱方向在输出空间"的论断一致。漂移分解探针里 EWC 和 No reg 的 Other:Vuln 比值几乎一样（0.033:1 vs 0.028:1），谱正则却翻到 32.7:1。
- **标度律下两类函数空间方法收敛**：Split-CIFAR-100（$C=100$，20 探针）上，谱正则 $k=100$ 和 LwF 不可区分（$39.9\%$ vs $39.8\%$），正好匹配在 $k^\star\approx C\cdot k_G$；偏离这个体制时二者按预测 trade-off。
- **预测器极准**：闭式预测的遗忘向量与真实向量余弦相似度 $>0.99$（一般情形），冻结线性头下精确到 float32 机器精度。

## 亮点与洞察
- **"训练前预测遗忘"**：最大的 aha——不用真跑新任务训练，光靠 $\theta_A$ 处的核和残差就能闭式算出旧任务会往哪偏、偏多少，余弦相似度 $>0.99$。这把遗忘从"事后现象"变成"事前可预测量"。
- **诊断为什么 EWC 会失效**：不是 EWC 力度不够，而是它在参数坐标里平摊保护，跟输出空间的脆弱投影器根本对不齐——这是对一个老方法失败原因的机制性解释，比"再调个超参"深刻得多。
- **$k^\star \approx C\cdot k_G$ 这条标度律**：给了"该保护多少维"一个可计算的标尺，还解释了 LwF 这种"全输出方向"方法为何在大 $C$ 时不亏（它已经大半落在脆弱子空间里）。可迁移到任何想做"选择性保护"的持续学习方法设计。
- **理论—探针—验证闭环干净**：谱正则不是卖点而是验钥匙，用漂移分解（75:1 vs 0.5:1）直接证明"targeted 保护"机制成立。

## 局限与展望
- **NTK/线性化前提**：核心命题在 NTK 线性化下精确，只有冻结骨干线性头时才是等式；非线性适配器（LoRA/adapter）或全量微调时退化成 $\theta_A$ 附近的局部近似，远离线性体制的可靠性未充分验证。
- **两任务 + 回归设定**：理论主要在两任务持续回归上推导，多任务长序列、交叉熵下只给了"软平台"启发式，作者也承认"扩展到交叉熵、演化表征、长任务序列仍是开放问题"。
- **依赖探针集和特征 Gram 估计**：$k_G$、脆弱子空间的 top-$k$ 特征向量都要在探针上估，探针数量/代表性对 $k$ 估计的影响是隐性敏感点。
- **表征冻结假设**：分析建立在冻结骨干（特征不变）上，真实持续学习里表征本身在演化，这会改变 $K_{AA}$ 的特征结构，理论怎么跟上没解决。

## 相关工作与启发
- **vs NTK 重叠理论 (Doan et al., 2021; Bennani et al., 2020)**：他们用同一个两任务表达式但只读出"标量幅度界"（任务对齐控制遗忘大小）；本文把它当成输出空间上的结构化算子来读，识别出哪些输出方向脆弱、并导出 Kronecker 分解和低秩图景。
- **vs 参数空间方法 (EWC/SI/GPM/OGD)**：它们约束参数漂移；本文证明脆弱方向在输出空间而非参数空间，解释了它们在共享头上为何失败。
- **vs 函数正则 (LwF/FRCL)**：LwF/FRCL 在所有输出方向上蒸馏漂移；本文把惩罚集中到 NTK 识别出的脆弱子空间，并证明大 $C$ 时两者在标度律下收敛。
- **vs 并发机制分析 (Imanov, 2026)**：他们按架构组件分解 LLM 遗忘（参数空间视角）；本文是互补的函数空间分解，按 NTK 特征模态看"哪些输出方向漂移"而非"哪些组件改变"。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 把灾难性遗忘重构为函数空间低秩干涉，给出训练前可算的闭式预测器和 Kronecker 标度律，视角全新
- 实验充分度: ⭐⭐⭐⭐ 三基准 + 共享/多头 + 冻结骨干，漂移分解直接验证低秩主张；但多为中小规模、未上 LLM 真实持续微调
- 写作质量: ⭐⭐⭐⭐⭐ 命题—推论—验证逻辑严密，主动澄清"低秩的是遗忘不是学习"等易混点
- 价值: ⭐⭐⭐⭐ 给持续学习方法设计提供机制性诊断标尺（保护哪些方向、保护多少维），理论指导意义强

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Active Learning with Low-Rank Structure for Data Selection](active_learning_with_low-rank_structure_for_data_selection.md)
- [\[ICLR 2026\] Function Spaces Without Kernels: Learning Compact Hilbert Space Representations](../../ICLR2026/learning_theory/function_spaces_without_kernels_learning_compact_hilbert_space_representations.md)
- [\[ICML 2026\] Performative Learning Theory](performative_learning_theory.md)
- [\[ICML 2026\] Task-Restricted Symmetries in Recurrent Weight Space](task-restricted_symmetries_in_recurrent_weight_space.md)
- [\[ICML 2026\] On the Robustness of Langevin Dynamics to Score Function Error](on_the_robustness_of_langevin_dynamics_to_score_function_error.md)

</div>

<!-- RELATED:END -->
