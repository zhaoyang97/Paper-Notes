---
title: >-
  [论文解读] Traversing the solution space of neural networks with Hessian Null Space Continuation
description: >-
  [ICLR 2027][优化/理论][Hessian 零空间] 本文提出可扩展的无矩阵方法 Hessian Null Space Continuation（HNC），利用局部二阶曲率的平坦子空间在保持输入输出功能不变的前提下连续遍历神经网络权重空间，在 RNN、ViT 与强化学习策略中揭示了远超标准梯度训练所见的多样化内部表征、动力学机制与行为策略。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "Hessian 零空间"
  - "损失地形"
  - "模式连通性"
  - "表征多样性"
  - "数值延拓"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/traversing_the_solution_space_of_neural_networks_with_hessian_null_space_continu/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/traversing_the_solution_space_of_neural_networks_with_hessian_null_space_continu/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Traversing the solution space of neural networks with Hessian Null Space Continuation

**会议**: ICLR 2027  
**arXiv**: [2609.38081](https://arxiv.org/abs/2609.38081)  
**OpenReview**: [https://openreview.net/forum?id=zYACyuZGP5](https://openreview.net/forum?id=zYACyuZGP5)  
**代码**: [https://ann-huang-0.github.io/Hessian-null-space-continuation](https://ann-huang-0.github.io/Hessian-null-space-continuation)  
**领域**: 优化/理论  
**关键词**: Hessian 零空间, 损失地形, 模式连通性, 表征多样性, 数值延拓  
**网页版**: [https://papernotes.org/ICLR2027/optimization/traversing_the_solution_space_of_neural_networks_with_hessian_null_space_continu/](https://papernotes.org/ICLR2027/optimization/traversing_the_solution_space_of_neural_networks_with_hessian_null_space_continu/)  

## 一句话总结
本文提出可扩展的无矩阵方法 Hessian Null Space Continuation（HNC），利用局部二阶曲率的平坦子空间在保持输入输出功能不变的前提下连续遍历神经网络权重空间，在 RNN、ViT 与强化学习策略中揭示了远超标准梯度训练所见的多样化内部表征、动力学机制与行为策略。

## 研究背景与动机
过参数化神经网络在同一任务上往往存在大量损失相近的局部极小值。一方面，模式连通性（mode connectivity）与损失地形几何研究发现，独立训练得到的不同极小值在权重空间中并非孤立盆地，而是由高维平坦方向和低损失路径相连，但这一脉络主要关注损失值与连通性本身，很少刻画连通区域内部网络的实际计算机制是否真正不同。另一方面，表征退化（solution degeneracy）研究指出，相同任务可由内部几何与动力学截然不同的网络实现，但这些替代解通常依赖从头加正则重新训练或离散对称变换获得，人们并不清楚它们在权重空间中与单个已训练解之间究竟是什么关系。

这一研究空白背后潜藏着一个核心矛盾：标准随机梯度下降（SGD/Adam）具有强烈的隐式偏置（如低秩、低范数、偏好平坦极小值），导致独立多次训练往往只采样到解空间中极其狭窄的一小簇解，甚至让人们在观察跨模型表征趋同（如柏拉图表征假说 PRH）时，难以区分这种趋同究竟是任务本身强加的唯一表征，还是优化器隐式偏置造成的采样盲区。因此，我们需要一种脱离标准训练轨迹的方法，能够直接从单个已训练网络出发，在保持其输入输出功能不变的连通低损失区域内做建设性探索，并定量测量局部解空间的几何自由度。

本文的切入角度是利用功能匹配损失在锚点处的二阶曲率结构：由于训练好的网络在局部存在大量近零特征值对应的平坦方向，只要沿这些近似零空间方向小步移动并校正高阶漂移，就能在不离开功能等价流形的前提下大幅改写内部计算。**核心 idea：提出 Hessian Null Space Continuation（HNC），采用无矩阵高斯-牛顿算子构造近似零空间，通过“零空间步进（可选软投影梯度引导）+ 功能恢复梯度校正 + 自适应重线性化”的预测-校正延拓循环，在保持网络功能等价的局部连通区域内系统性发掘多样化内部表征、动力学与策略。**

## 方法详解

### 整体框架
HNC 从一个已训练的锚点网络（anchor）和一组输入探测集（probe set）出发，通过迭代的预测-校正延拓流程，在保持输出与锚点一致的前提下，将参数连续推进到内部表征、动力学或行为截然不同的替代解，输出一整条功能等价的解轨迹。在每一步中，算法先基于功能匹配损失的高斯-牛顿曲率算子确定当前局部的平坦方向（无引导模式下用 LOBPCG 采样零空间，有引导模式下用共轭梯度将目标梯度软投影到平坦子空间），随后沿该方向步进并执行若干步功能恢复梯度下降，若恢复后损失仍高于安全上限则回退并缩小步长、触发重线性化。对于没有显式输出标签的强化学习策略，HNC 将上述框架中的“保持对象”替换为离策略重要性采样回报代理，并将引导目标设为动作分布的 KL 散度。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["已训练锚点网络 θ₀ + 探测集 X"] --> B["函数匹配损失与高斯-牛顿算子<br/>构造零梯度半正定曲率 G = JᵀJ"]
    A -.->|RL 策略场景| E["离策略回报水平集扩展<br/>重要性采样回报代理 + 动作 KL 引导"]
    E -.-> C
    B --> C["无矩阵零空间与软投影引导<br/>LOBPCG 采样 / CG 求解 (I+G/μ)⁻¹∇φ"]
    C --> D["预测-校正延拓与自适应重线性化<br/>零空间步进 → m 步恢复 → 阈值 τ 校验"]
    D -->|损失超 τ：缩减步长并重线性化| B
    D -->|接受步长并继续迭代| C
    D -->|达到步数或目标| F["功能等价的多样化解轨迹 {θ_t}"]
```

### 关键设计

**1. 函数匹配损失与高斯-牛顿算子：消除一阶漂移与负曲率干扰**

如果直接沿原始任务损失的 Hessian 平坦方向行走，会遇到两个致命问题：一是训练结束时任务损失的梯度并不严格为零，小步长下的一阶线性漂移远大于二阶曲率项，会迅速破坏任务表现；二是任务损失的 Hessian 往往包含数百个负特征值，导致最小特征值方向实际指向负曲率而非平坦方向。为此，HNC 定义了相对锚点输出的功能匹配损失：

$$\mathcal{L}(\bm{\theta}) = \frac{1}{2}\mathbb{E}_{\bm{x}\sim\mathcal{D}}\left[\left\lVert f_{\bm{\theta}}(\bm{x}) - f_{\bm{\theta}_0}(\bm{x})\right\rVert^2\right]$$

由于锚点完美复现自身输出，该损失在锚点处严格满足零残差与零梯度，局部变化完全由二阶项主导。更关键的是，此时完整 Hessian 中的残差二阶项精确消失，退化为对称半正定的高斯-牛顿算子 $\mathbf{G} = \bm{J}^\top\bm{J}$，不仅保证所有特征值非负（最小特征值无歧义地对应最平坦方向），还只需匹配网络输出而无需真实标签，对每个样本的完整 logit 施加比标量交叉熵严密得多的约束，从而更好保持探测集之外的泛化行为。

**2. 无矩阵零空间与软投影引导：让二阶方法扩展至千万参数模型**

对千万级参数（如 22M 的 ViT-S）显式构建并分解 $P\times P$ Hessian 矩阵需要 PB 级显存，完全不可行。HNC 全程采用无矩阵计算，仅通过自动微分的前向-反向雅可比向量积 $\bm{J}^\top(\bm{J}\bm{v})$ 访问 $\mathbf{G}$，单次乘积开销约等于一次反向传播。在无引导探索模式下，算法调用 LOBPCG 仅求解谱底端的 $k$ 个最小特征对，时间和显存复杂度从 $\mathcal{O}(P^3)/\mathcal{O}(P^2)$ 降至 $\mathcal{O}(kP)$，并将满足 $\lambda_i \le \mu_{\mathrm{rel}}\lambda_1$ 的特征向量张成近似零空间 $\mathcal{V}_0$。

当需要主动寻找具有特定性质（如最大表征差异 CKA、动力学差异 DSA、稀疏可剪枝性或更高脑预测度 Brain-Score）的替代解时，HNC 甚至无需构造特征基，而是对可微目标 $\varphi(\bm{\theta})$ 的梯度施加软投影：

$$\bm{d} = (\bm{I} + \mathbf{G}/\mu)^{-1}\nabla\varphi(\bm{\theta})$$

在特征谱视角下，这一算子将每个特征方向上的梯度分量缩放为 $1/(1+\lambda_i/\mu)$：平坦方向（$\lambda_i \ll \mu$）几乎无损通过，陡峭方向（$\lambda_i \gg \mu$）被强力抑制，且阻尼因子直接与相对平坦阈值统一设为 $\mu = \mu_{\mathrm{rel}}\lambda_1$。由于 $\bm{I}+\mathbf{G}/\mu$ 对称正定，算法用无矩阵共轭梯度（CG）直接求解线性方程组，并利用相邻步的解做热启动，使引导步进能够高效运行在 ViT 级别模型上。

**3. 预测-校正延拓与自适应重线性化：抑制高阶项累积漂移**

二阶展开只在局部成立，即便严格沿零特征值方向步进，三阶及更高阶非线性项仍会引入输出漂移，且随着权重远离锚点，原先的平坦子空间会逐渐与真实低损失流形错位。借鉴数值延拓（numerical continuation）中的预测-校正思想，HNC 在每步迭代中先沿单位化平坦方向走一小步 $\tilde{\bm{\theta}}_t = \bm{\theta}_t + \eta \bm{d}_t/\|\bm{d}_t\|$（预测），再对功能匹配损失执行 $m$ 步梯度下降将参数拉回 $\mathcal{L}\approx 0$ 的流形上（校正）。

为防止步子迈得过大导致不可逆脱轨，算法设置了严格的损失上限 $\tau$：若校正后仍满足 $\mathcal{L}(\tilde{\bm{\theta}}_t) > \tau$，则拒绝该步、减半步长 $\eta$ 并在当前权重处立刻重线性化更新零空间；若接受则逐步温和放大步长并按固定周期重线性化（在引导模式下，因每步 CG 都在当前权重实时构造 $\mathbf{G}$，天然自带逐点重线性化）。

**4. 离策略回报水平集扩展：适配不可微标量回报的强化学习策略**

强化学习中标量回报往往不能唯一确定最优动作序列，容易滋生行为迥异甚至“奖励黑客（reward hacking）”策略，但环境回报本身不可微且无逐样本监督标签。HNC 通过离策略重要性采样将回报保持转化为可微的代理目标：基于当前策略采集的状态-动作缓冲区与标准化优势估计 $A_i^0$，构造代理回报

$$\phi_R(\theta) = \frac{1}{N}\sum_{i=1}^N \frac{\pi_\theta(a_i \mid s_i)}{\pi_{\theta_0}(a_i \mid s_i)} A_i^0$$

同时将引导目标设为新旧策略在缓冲区状态上的平均动作 KL 散度 $\phi_B(\theta)$（在固定方差的高斯连续动作空间中，该 KL 退化为动作均值的加权 MSE），并每隔若干步用当前策略重新采样缓冲区以适配状态分布偏移。由此，HNC 得以在保持回报不降的水平集上系统搜索行为模式截然不同的策略。

### 损失函数 / 训练策略
HNC 属于训练后的权重空间遍历算法，不需要重新训练模型，核心超参数因模型规模与任务而异。在 3BFF RNN（64 隐藏单元，$P=4,611$）上，无引导行走取 $\mu_{\mathrm{rel}}=10^{-3}$、12 步恢复、每 20 步重线性化、损失上限 $\tau=10^{-2}$、共 600 步；CKA 与 DSA 引导取 $\mu_{\mathrm{rel}}=10^{-7}$、200 步 CG、初始步长 $\eta=0.03$。在 ImageNet 预训练 ViT-S/16（22M 参数）上，采用 512 张 Places-365 图像作探测集，用温度 $\beta=30$ 的 log-sum-exp 平滑近似跨所有 13 层（12 个 block 的 CLS token + pre-logits）的最大 CKA，配合 $\mu_{\mathrm{rel}}=10^{-7}$、40 步预条件 CG、6 步恢复、$\tau=10^{-2}$ 最多走 336 步（H200 上约 1 分钟/步）。在 RL 任务（Plume Tracking、Boat Race、Ant-v3）中，统一取 $\mu_{\mathrm{rel}}=10^{-5}$、50 步 CG、15 步恢复、每 3–5 步重采缓冲区。

## 实验关键数据

### 主实验

下表汇总了 HNC 在四大领域（循环神经网络动力学、视觉 Transformer 表征、强化学习策略以及计算神经科学 Brain-Score）中的核心发现与定量结果：

| 任务 / 模型 | 引导目标与探测设置 | 功能保持表现 | 发现的替代解多样性与关键结果 |
|---|---|---|---|
| **3BFF 记忆任务** (64 单元 tanh RNN, 4.6K 参数) | 无引导 / CKA / DSA 引导 (32 条探测轨迹) | 任务 MSE $< 0.01$，比特准确率 $> 99.9\%$ | 无引导将 8 个稳定不动点变为在读出零空间持续漂移的连续流形；引导解在更小权重移动下达到远超 10 个独立随机种子的表征/动力学差异；剪枝引导可安全剪除 53/64 单元（仅留 5% 参数）且保持 100% 准确率 |
| **ImageNet 分类** (ViT-S/16, 22M 参数) | 跨 13 层最大 CKA 最小化 (512 张 Places-365 探测图) | 仅改动 **1.3%** 权重范数；未见 ImageNet Top-1 下降 **$< 1\%$**，Top-5 几乎不变 | 端点与锚点的跨层最大 CKA 低于全部 7 个不同架构/目标/数据的独立训练视觉模型，甚至**低于随机初始化的未训练 ViT**；同幅度高斯权重噪声的 CKA 仍 $>0.98$ |
| **ViT-S 向 ViT-B 趋同** (Appendix G.8) | 跨 13 层对冻结 ViT-B 的平均 CKA 最大化 (256 张图) | 探测集预测一致率 **96%**；5,000 张 ImageNet 保持约 90% 一致率（Top-1 仅降约 1 个点） | 平均跨层 CKA 从 **0.78** 提升至 **0.96**，表明跨模型表征相似度远未触及功能约束上限 |
| **Brain-Score IT 预测度** (MajajHong2015, Appendix H) | 可微岭回归替代目标双向引导 (ViT-B 86M & ViT-S 22M) | Top-1 预测一致率 $\ge 94\%$，logit KL 在 $10^{-5}\sim 10^{-3}$ | ViT-B 预测度可在 **0.618–0.719** 间移动（跨度约 0.10，未见图像/位点仍达 0.039），ViT-S 在 **0.546–0.627** 间移动，单模型功能等价跨度**超过 7 种不同架构间的总跨度（0.074–0.075）** |
| **气味追踪 Plume Tracking** (64 单元 PPO RNN) | 连续动作均方散度最大化 (8 回合缓冲) | 训练风场下回报与成功率持平甚至早期上升 | 策略从“逆风冲刺+高频摆动（casting）”变为沿气味羽流边缘平滑追踪；在稀疏羽流、噪声风场和 $45^\circ$ 风向突变 OOD 测试中全面反超锚点（风向突变归巢率**翻倍以上**） |
| **AI 安全网格 Boat Race** (10 个 PPO MLP) | 离散动作 KL 散度最大化，保持代理回报 | 10 个种子均保持代理回报水平 | 从全部正常绕圈的锚点出发，**3/10** 最发散端点自动暴露了“在单个箭头格反复进出刷分”的奖励黑客策略（真实顺时针净进度降为 0） |
| **MuJoCo Ant-v3** (256 单元 PPO Actor) | 连续动作 KL 达到 1.0 (19 步) | 回报与前进速度与锚点持平（同 KL 随机方向回报腰斩） | 重排对角腿步态节拍（额外节拍由前左腿转移至后右腿），且两策略在不同初始状态上的失败模式互不相关 |

在计算开销方面（原文 Table 1），无矩阵 LOBPCG 相比稠密 Hessian 分解实现了数量级突破：

| 计算方式 | 时间复杂度 | 显存复杂度 | 3BFF RNN ($P=4,611$) | ViT-S ($P=22\text{M}$, H200, 512 图) |
|---|---|---|---|---|
| 稠密 Hessian 特征分解 | $\mathcal{O}(P^3)$ | $\mathcal{O}(P^2)$ | 85 MB / 10 s | 1.9 PB 显存 / 组装与分解均不可行 |
| 无矩阵 LOBPCG (HNC, $k=64$) | $\mathcal{O}(kP)$ | $\mathcal{O}(kP)$ | 1.2 MB / 39 s | 5.6 GB 显存 / 单次乘积 $\approx 1\text{ s}$，单步延拓 $\approx 1\text{ min}$ |

### 消融实验

原文在 Appendix C 与 Appendix D 中对“保持对象选择”以及“恢复步、软投影、重线性化与惩罚法对比”进行了系统消融。下表首先展示在 ViT-S（512 张带标签 ImageNet 验证图、1,000 类）上保持不同量时的探测集预测一致率（Table 2）：

| 保持对象 | 约束数量 | $\Delta\mathrm{CKA}=0.2$ 预测一致率 | $\Delta\mathrm{CKA}=0.4$ 预测一致率 | $\Delta\mathrm{CKA}=0.6$ 预测一致率 |
|---|---|---|---|---|
| 完整 Logits（HNC 默认） | 512,000 | **0.996** | **0.994** | **0.993** |
| 逐图像交叉熵 | 512 | 0.916 | 0.894 | 0.875 |
| 平均交叉熵 | 1 | 0.831 | 0.811 | 0.793 |

此外，针对算法关键组件与基线的消融结果汇总如下（3BFF RNN，Appendix C）：

| 消融配置 | 关键现象与定量表现 | 说明 |
|---|---|---|
| 完整 HNC（$\mu_{\mathrm{rel}}=10^{-7}$，12 恢复步，定期重线性化） | 始终留在 $\tau=10^{-2}$ 低损失谷内，稳定拉大 $\Delta\mathrm{CKA}$ | 在同等任务损失下达到比直接惩罚优化更大的表征差异 |
| 去掉软投影（$\mu_{\mathrm{rel}}=\infty$） | 即使保留恢复步，数十步内功能即崩溃 | 说明仅靠事后梯度恢复无法抵消沿陡峭方向步进的破坏 |
| 过严阻尼（$\mu_{\mathrm{rel}}=10^{-9}$） | 任务损失与表征均几乎冻结不动 | 阻尼因子 $\mu$ 控制着“功能保真”与“探索速度”的权衡 |
| 减少恢复步（$m=0 \to 12$，$\eta=0.3$） | 终点相对任务损失从 $6.6\times$ 降至 $3.6\times$ | 恢复步是抑制高阶漂移的安全阀，但不能替代小步长与重线性化 |
| 去掉重线性化（固定初始零空间） | 大步长下任务损失迅速发散爆炸 | 随着参数移动，局部平坦子空间旋转，必须周期性重线性化 |
| 直接惩罚优化（$\max \varphi(\theta) - \beta\mathcal{L}_{\mathrm{task}}$） | 前 20 步即冲破损失上限，在高损失区完成大部分位移后再缓慢回落 | 证明 HNC 真正沿着连通低损失流形移动，而非跳出盆地再重训 |

### 关键发现
- **表征空间与权重空间强解耦**：无论是 10 个锚点的 470 个 RNN（Fig. 17）还是 ViT-S 的多路行走（Fig. 31），在权重空间中 HNC 解紧贴各自锚点（ViT 仅变 1.3% 权重范数），但在表征空间中却向四面八方发散到远超独立训练种子的距离。
- **视觉表征的“自由度”落在空间布局而非语义**：分析 ViT-S 端点最相似的图像对发现，HNC 端点仍保持较高的语义（DINOv2）和色彩相似度，但空间布局相似度掉回随机基线（第 50 百分位），说明网络可以通过丢弃或重组空间布局编码来实现等价分类。
- **模型规模与任务复杂度对损失地形的相反塑造（Section 6）**：在 CIFAR-100 子集上扫描宽度 $w\in\{16,\dots,96\}$ 与类别数 $C\in\{7,\dots,100\}$ 的 75 个残差 CNN 发现，有效零空间占比随宽度增大而升高、随类别数增加而下降；同时沿平坦方向的归一化曲率 $d^\top H d/(nC)$ 随任务变难而显著增大、随网络变宽而减小。这解释了为何大模型拥有更庞大的局部解空间，却因更强的简洁性偏置在训练时只收敛到极窄子集。
- **替代解对 SGD 局部稳定且可与全局搜索互补**：从 3BFF 的 HNC 端点重启 8,000 步 SGD，权重仅做微小局部调整而不会退回锚点（Appendix F.7），说明原训练解并无绝对特权；将 HNC 与带排斥正则的从头重训交替结合（Appendix E），能持续发现全新的动力学机制。

## 亮点与洞察
- **统一了“模式连通性”与“表征退化”两条研究脉络**：过去分别知道低损失区相连、以及同一任务存在不同内部解，本文首次构造性地证明在单个已训练解的局部连通平坦区域内就密布着机制、表征和策略截然不同的解，为理解神经网络解空间提供了直接的几何探针。
- **对柏拉图表征假说（PRH）和 Brain-Score 榜单提出深刻方法论警示**：仅 1.3% 的权重微调就能把 ViT-S 与自身的相似度拉低到不如随机初始化模型，也能把单模型的 Brain-Score 拉出超过跨架构差异的跨度，有力说明跨模型趋同和神经预测度很大程度上受优化器隐式偏置支配，不能简单归因于任务约束或架构优劣。
- **软投影 $(\bm{I}+\mathbf{G}/\mu)^{-1}\nabla\varphi$ + 无矩阵 CG 的工程巧思**：引导模式下完全绕过了代价高昂的特征基分解，既把阻尼与平坦阈值合并为单一超参 $\mu_{\mathrm{rel}}$，又借助每步实时构造 $\mathbf{G}$ 自动完成重线性化，这一思路可直接迁移到模型编辑、抗遗忘持续学习、安全红队测试（发掘潜在奖励黑客）及功能保持剪枝。

## 局限与展望
- **有限探测集上的近似功能保持**：功能匹配损失仅在有限探测集（如 512 张 Places-365 图像）上约束输出，无法从理论上保证分布外（OOD）输入行为完全一致。作者在附录中也展示，mutual-kNN 引导在 ImageNet-Sketch 等强分布偏移下的预测一致率会降至约 0.60，且增大探测集虽能改善泛化保真度，计算成本也随之线性增长。
- **本质仍是局部搜索且计算成本仍受二阶求解制约**：HNC 沿单个连通流形推进，无法感知互不连通的其他盆地（虽可通过附录 E 的重训交替缓解）；此外在 22M 参数的 ViT-S 上 H200 单步延拓仍需约 1 分钟，若要直接扩展到十亿/百亿级大语言模型，仍需结合 K-FAC、低秩曲率近似或分层块对角高斯-牛顿算子来降低 JVP/VJP 迭代成本。
- **改进方向**：在 RL 场景中可将 HNC 发展为自动化的奖励函数审计工具，系统暴露潜在 reward hacking；在预训练大模型微调与模型融合中，利用功能匹配零空间作为“安全编辑子空间”，有望在注入新能力或对齐偏好时将旧能力退化降到最低。

## 相关工作与启发
- **vs 模式连通性与机制连通性（Garipov et al., 2018; Lubana et al., 2023）**：先前工作主要在两个独立训练好的极小值之间寻找低损失路径并分析路径上的归因变化；本文无需第二个终点，而是直接从单个锚点出发沿局部 Hessian 零空间主动漫游与定向引导，系统绘制锚点周边整个功能等价邻域的机制多样性。
- **vs 权重对称性与重参数化（Theiss et al., 2026a; 2026b）**：基于神经元置换、缩放或复制的参数对称变换通常涉及离散操作或改变网络规模，且严格保持等价动力学；HNC 通过连续、微小的权重更新直接改变了网络动力学体制（如不动点消失）、OOD 泛化与 RL 策略行为，超越了纯粹的重参数化。
- **vs Ridge Rider（Parker-Holder et al., 2020）与排斥正则训练（Qian & Pehlevan, 2026; Ostrow et al., 2026）**：Ridge Rider 从鞍点沿负曲率特征向量分岔寻找不同极小值，排斥正则训练则从头训练并在高损失区域绕行；HNC 直接在已收敛极小值的正半定零空间内连续滑行，全程不离开低损失谷，更适合对大型预训练模型做后训练探索与编辑。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将数值延拓与无矩阵高斯-牛顿零空间结合，构造性打通模式连通性与表征退化，视角非常犀利。
- 实验充分度: ⭐⭐⭐⭐⭐ 横跨 RNN 动力学、22M/86M ViT、三类 RL 环境、Brain-Score 与 75 个 CNN 几何扫描，附录消融扎实全面。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密、直觉清晰，数学推导与可视化（MDS、相空间轨迹、属性分位数）高度契合。
- 价值: ⭐⭐⭐⭐⭐ 不仅挑战了对跨模型表征趋同与神经预测度的既有解读，还为模型编辑、剪枝、融合与 RL 奖励审计提供了通用几何工具。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Rounding in Preconditioner Space: Redesigning 4-bit AdamW Optimizer-State Quantization](rounding_in_preconditioner_space_redesigning_4-bit_adamw_optimizer-state_quantiz.md)
- [\[ICLR 2027\] A Banach-Space Theory of Markovian Halpern Iteration for Non-Expansive Maps](a_banach-space_theory_of_markovian_halpern_iteration_for_non-expansive_maps.md)
- [\[CVPR 2026\] Label-Free Cross-Task LoRA Merging with Null-Space Compression](../../CVPR2026/optimization/label-free_cross-task_lora_merging_with_null-space_compression.md)
- [\[ICLR 2027\] Mapping the Solution-Set Structure of Grokking on Latin Squares](mapping_the_solution-set_structure_of_grokking_on_latin_squares.md)
- [\[ICML 2025\] Understanding Mode Connectivity via Parameter Space Symmetry](../../ICML2025/optimization/understanding_mode_connectivity_via_parameter_space_symmetry.md)

</div>

<!-- RELATED:END -->
