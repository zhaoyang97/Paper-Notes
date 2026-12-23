---
title: >-
  [论文解读] Bilinear World Models: Learning Representations with Structured Dynamics for Efficient Control
description: >-
  [ICLR 2027][强化学习][世界模型] 本文提出双线性世界模型（Bilinear World Models），在 JEPA 架构中将潜在动力学显式约束为经 Cholesky-QR 归一化的双线性形式，从而在结构上强制动作可恢复以防止表示坍缩，并结合高斯-牛顿规划器在 2D/3D 视觉控制基准上保持或超越现有 SOTA 成功率的同时将规划耗时降低近三个数量级，使世界模型得以扩展到长时域与 20 Hz 实时移动目标控制。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "世界模型"
  - "JEPA"
  - "双线性动力学"
  - "Koopman 表示"
  - "高斯-牛顿规划"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/bilinear_world_models_learning_representations_with_structured_dynamics_for_effi/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/bilinear_world_models_learning_representations_with_structured_dynamics_for_effi/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Bilinear World Models: Learning Representations with Structured Dynamics for Efficient Control

**会议**: ICLR 2027  
**arXiv**: [2609.36305](https://arxiv.org/abs/2609.36305)  
**OpenReview**: [https://openreview.net/forum?id=EKdVFcc2Vm](https://openreview.net/forum?id=EKdVFcc2Vm)  
**领域**: 强化学习  
**关键词**: 世界模型, JEPA, 双线性动力学, Koopman 表示, 高斯-牛顿规划  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/bilinear_world_models_learning_representations_with_structured_dynamics_for_effi/](https://papernotes.org/ICLR2027/reinforcement_learning/bilinear_world_models_learning_representations_with_structured_dynamics_for_effi/)  

## 一句话总结
本文提出双线性世界模型（Bilinear World Models），在 JEPA 架构中将潜在动力学显式约束为经 Cholesky-QR 归一化的双线性形式，从而在结构上强制动作可恢复以防止表示坍缩，并结合高斯-牛顿规划器在 2D/3D 视觉控制基准上保持或超越现有 SOTA 成功率的同时将规划耗时降低近三个数量级，使世界模型得以扩展到长时域与 20 Hz 实时移动目标控制。

## 研究背景与动机
潜在世界模型通过联合学习观测编码器与潜在动力学预测器，使智能体能够在低维潜在空间中直接针对高维图像观测进行规划与控制。早期的 PlaNet、Dreamer 依赖像素重建损失维持表示信息量，而近期的 JEPA（联合嵌入预测架构）类世界模型（如 LeWorldModel/LeWM、Sensorimotor World Models/SMWM）抛弃了重建解码器，完全在潜在空间中训练。然而，无论是重建式还是 JEPA 式世界模型，几乎都默认使用高度灵活的黑盒神经网络来拟合潜在动力学，这不仅在联合训练时极易引发编码器与预测器退化为常数的表示坍缩（representation collapse），还迫使测试时规划只能依赖交叉熵方法（CEM）等零阶采样算法。

这种做法背后潜藏着一个核心矛盾：过度灵活的神经网络动力学看似提升了拟合能力，却在表示学习与下游控制两方面同时带来反效果。在表示学习侧，因为自由动力学本身可以吸收复杂非线性，编码器缺乏动力去提取与动作几何结构对齐的状态坐标，且不得不借助分布正则化（如 LeWM）或额外的逆动力学神经网络（如 SMWM）来抑制坍缩；在控制侧，黑盒非线性预测器难以提供平滑、良态的局部敏感度信息，导致 CEM 在单回合 25 步规划中动辄耗时 7 至 32 分钟，更无法满足长时域或高频实时重规划的延迟要求。

本文反向而行，选择把建模负担从动力学预测器转移到编码器上，并借助 Koopman 算子理论证明：只要底层的非线性受控系统满足动作仿射、Lipschitz 连续且动作方向局部线性无关，就一定存在一个单射嵌入空间，使系统演化呈现严格的双线性形式且动作映射满列秩。**核心 idea：用 Cholesky-QR 归一化的双线性参数化取代黑盒神经网络动力学，借结构化的闭式伪逆在构造上强制动作可恢复以杜绝表示坍缩，并在规划期利用该可微结构运行降维子空间高斯-牛顿优化，实现千倍级规划加速与实时控制。**

## 方法详解

### 整体框架
Bilinear World Models 沿用 JEPA 范式，完全在潜在空间中学习，不设像素解码器。系统以原始图像观测和动作序列为输入，先经由编码器（沿用 LeWM 的 5M 参数 ViT-Tiny）将图像映射为 192 维潜在状态；训练阶段仅用四个矩阵参数化的归一化双线性动力学预测下一潜在状态，同时通过闭式伪逆从潜在状态跃迁中反推动作来防止坍缩；训练完成并冻结编码器与结构化动力学后，额外拟合一个正交投影残差以补偿接触丰富场景的建模误差；测试规划阶段则利用完整规划模型的敏感度信息，在相干动作子空间内运行高斯-牛顿规划器，快速输出平滑控制序列。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["图像观测与动作<br/>(s_t, a_t, s_{t+1})"] --> B["ViT-Tiny 编码器<br/>映射为 192 维潜在状态 z_t"]
    B --> C["归一化双线性潜在动力学<br/>Q(z_t)=CholQR(B+Cz_t), M=Q(z_t)R"]
    C --> D["闭式动作可恢复与防坍缩训练<br/>前向预测 + λ·伪逆动作重构"]
    D -->|冻结编码器与 A,B,C,R| E["正交投影规划残差<br/>在控制方向正交补空间拟合残差"]
    E --> F["降维子空间高斯-牛顿规划器<br/>批量差分雅可比 + 阻尼更新 + 线搜索"]
    F --> G["低抖动控制动作序列<br/>支持长时域与 20 Hz 实时重规划"]
```

### 关键设计

**1. 归一化双线性潜在动力学：用结构化参数替代黑盒预测器并保证全局满秩条件数**

若直接采用无约束神经网络预测潜在状态转移，编码器无需将物理可控自由度理顺，且测试期难以做高效二阶优化。本文从经典双线性动力学 $z_{t+1} = Az_t + (B+Cz_t)a_t$ 出发，但直接优化时状态相关的动作映射矩阵 $B+Cz_t$ 可能在部分状态退化或病态。为此，作者对动作映射施加可微的 Cholesky-QR 归一化，将其分解为列正交矩阵与状态无关的可学习缩放矩阵的乘积：

$$z_{t+1} = A z_t + M(z_t) a_t, \qquad M(z_t) = Q(z_t) R, \qquad Q(z_t) = \mathrm{CholQR}(B + C z_t)$$

虽然归一化引入了关于潜在状态的非线性依赖，使动力学不再严格双线性，但 $Q(z_t)$ 完整保留了 $B+Cz_t$ 所张成的状态相关动作子空间，同时带来一个极其干净的代数性质：$M(z)^\top M(z) = R^\top Q(z)^\top Q(z) R = R^\top R$。这意味着动作映射在所有潜在状态下的奇异值完全等同于常数矩阵 $R$ 的奇异值，即 $\sigma_{\min}(M(z)) = \sigma_{\min}(R)$ 对任意状态 $z$ 均成立。动力学预测器整体仅由 $(A, B, C, R)$ 四个矩阵构成，大幅压缩了预测器容量，倒逼 ViT-Tiny 编码器学习与物理位置、关节角度等可控自由度对齐的几何流形。

**2. 闭式动作可恢复与防坍缩训练：用解析伪逆替代独立逆模型从结构上杜绝坍缩**

JEPA 类世界模型极易出现编码器输出常数的平凡解；此前 SMWM 需要额外训练一个无约束的逆动力学神经网络来鼓励从状态转移中预测动作。在本文的归一化双线性结构下，只要 $M(z_t)$ 满列秩（等价于 $\sigma_{\min}(R) > 0$），触发该潜在跃迁的动作就存在精确的闭式解 $a_t = M(z_t)^\dagger (z_{t+1} - A z_t)$，其中 $M(z)^\dagger = (M(z)^\top M(z))^{-1} M(z)^\top$。

作者在训练中直接将该闭式反演嵌入目标函数，与前向动力学预测损失联合端到端优化。由于 Cholesky-QR 过程完全可微，梯度可直接穿透归一化层回传至编码器与 $(A, B, C, R)$。这一机制无需维护额外逆模型网络，也不必对潜在分布施加启发式正则；只要不同动作必须被解析反演出来，编码器就不可能把不同状态坍缩到同一点。作者在附录 C.1 中监测了整个训练过程的 $\sigma_{\min}(R)$，证实其在全部四个环境中始终远离零点，保证了动作映射的全局良态性。

**3. 正交投影规划残差：事后补偿接触动力学误差且不干扰表示与控制方向**

刻意限制动力学结构虽然极大改善了表示几何与规划效率，但在 PushT 或 Cube 这类接触丰富的环境中，纯结构化转移不可避免地会留下系统性的预测残差。如果直接在表示学习阶段放开预测器自由度，又会削弱对编码器的结构约束。

为此，作者采用严格的两阶段解耦策略：先完成编码器与 $(A, B, C, R)$ 的联合训练并将其全部冻结，再事后（a posteriori）训练一个辅助残差网络 $r_\psi(z, a)$ 仅用于规划期。更关键的是，残差输出并非直接叠加，而是通过投影算子 $(I - P(z)P(z)^\top)$ 限制在相干控制方向 $P(z)$ 的正交补空间内：

$$f_{\mathrm{plan}}(z, a) = A z + M(z) a + \bigl(I - P(z)P(z)^\top\bigr) r_\psi(z, a)$$

这种正交投影确保残差模块不会篡改已经学好的可控动作方向，同时又能补足结构化模型无法刻画的碰撞、摩擦等次生转移成分。

**4. 降维子空间高斯-牛顿规划器：利用末端敏感度实现千倍级加速与平滑控制**

面对目标到达优化 $\mathcal{L}(\mathbf{a}) = \frac{1}{2}\|z_H(\mathbf{a}) - z^\star\|^2 + \frac{c}{2}\|\mathbf{a}\|^2$，现有 JEPA 世界模型依赖 CEM 采样大量候选轨迹并滚动评估，不利用动力学导数信息。本文的高斯-牛顿（GN）规划器显式利用终点状态对动作序列的敏感度雅可比 $\mathcal{J}(\mathbf{a}) = \partial z_H(\mathbf{a}) / \partial \mathbf{a}$ 构建局部二次近似并迭代求解。

为了在真实控制任务中获得稳健且极速的收敛，实现中结合了三项紧凑的工程设计：首先，每个模型动作块包含 $k=5$ 个底层动作，直接优化所有坐标会导致病态线性系统，因此通过提升矩阵 $E$ 将优化变量压缩至块内一致变化的相干子空间（2D 任务由 50 维降至 6–10 维，Cube 由 125 维降至 15 维）；其次，用批量方向有限差分（$\varepsilon = 10^{-3}$）在单次并行前向滚动中同时估算含残差修正的降维雅可比 $\widehat{\mathcal{J}E}$；最后，在阻尼高斯-牛顿步（$\mu = 10^{-4}$）后并行评估步长集合 $\{1, \frac{1}{2}, \frac{1}{4}, \frac{1}{8}\}$ 的回溯线搜索，并在 PushT（16 个）和 Reacher（64 个）等非凸接触/旋转任务中配合多候选热启动初始化。动作正则项 $c=0.01$ 自然抑制了相邻动作剧烈跳变，使生成轨迹的抖动（jerk）远低于 CEM。

### 损失函数 / 训练策略
在有限转移数据集 $\Omega = \{(s_t, a_t, s_{t+1})_i\}_{i=1}^N$ 上，训练目标 $\hat{\mathrm{P}}$ 同时最小化前向归一化双线性预测误差与闭式伪逆动作恢复误差：

$$\min_{\phi_\theta, A, B, C, R} \frac{1}{N}\sum_{t}\Big\|\phi_\theta(s_{t+1}) - A\phi_\theta(s_t) - M\big(\phi_\theta(s_t)\big)a_t\Big\|^2 + \lambda \frac{1}{N}\sum_{t}\Big\|a_t - \big[M(\phi_\theta(s_t))\big]^\dagger \big(\phi_\theta(s_{t+1}) - A\phi_\theta(s_t)\big)\Big\|^2$$

其中 $M(z) = \mathrm{CholQR}(B + C z) R$。全部四个环境的实验统一取 $\lambda = 30$，编码器固定为 5M 参数的 ViT-Tiny（潜在维度 192），在单张 NVIDIA RTX 3090（24 GB）上以 `bf16` 精度端到端训练。规划阶段统一采用 $c = 0.01$、阻尼 $\mu = 10^{-4}$、差分步长 $\varepsilon = 10^{-3}$、收敛容差 $10^{-6}$。

## 实验关键数据
实验在 LeWM 基准套件的四个高维图像控制任务上展开：TwoRoom（2D 穿墙导航）、PushT（2D 接触推动 T 型物块）、Reacher（2D 旋转机械臂）以及 Cube / OG-Cube（3D 机械爪抓取搬运），每个环境评估 100 组起终点任务。对比基线为当前最强的两类 JEPA 世界模型 LeWM（LeWorld）与 Sensorimotor World Models（SMWM）。

### 主实验
下表汇总了论文正文明确报告的标准 25 步规划（@25）以及 20 Hz 实时移动目标控制（目标按随机游走持续移动、显式计入规划延迟 $L = \lceil \tau / \Delta \rceil$ 步，$\Delta = 50\text{ ms}$）结果。标准任务中基线使用原始论文的 CEM，实时任务因 CEM 超时改用更快的 iCEM，而本文在所有设定下均使用同一高斯-牛顿规划器。

| 任务 | 评测设定 | 本文（Bilinear + GN） | 最强基线（LeWorld / SMWM） | 对比与提升 |
|------|----------|----------------------|---------------------------|------------|
| TwoRoom | 标准 @25 成功率 | **100%** | 持平或更低（图 1） | 100% 满解 |
| PushT | 标准 @25 成功率 | **90%** | 持平或更低（图 1） | 保持顶尖精度 |
| Reacher | 标准 @25 成功率 | **75%** | 持平或更低（图 1） | 保持顶尖精度 |
| Cube (3D) | 标准 @25 成功率 | **99%** | 82%（文中报告落后 17 pp） | **+17 pp** |
| 全部四任务 | 标准 @25 单回合规划耗时 | **0.7–3.1 s** | 7–32 min（CEM） | 加速约 2–3 个数量级 |
| M-TwoRoom | 20 Hz 实时移动目标成功率 | **68%** | 46%（iCEM） | **+22 pp** |
| M-PushT | 20 Hz 实时移动目标成功率 | **77%** | 47%（iCEM） | **+30 pp** |
| M-Reacher | 20 Hz 实时移动目标成功率 | **71%** | 45%（iCEM） | **+26 pp** |
| M-Cube | 20 Hz 实时移动目标成功率 | **93%** | 63%（iCEM） | **+30 pp** |

### 消融实验
为剥离「结构化世界模型」与「规划器选择」各自的贡献，论文在附录 C.2 交叉评测了 CEM、iCEM 与 GN 在三种世界模型上的表现，并在第 6.2 节评测了目标步距拉长至 @50、@75 时的扩展性（以及表 1 中的任务规划超参配置）：

| 分析维度 / 组合 | 关键表现与实测数据 | 结论说明 |
|----------------|-------------------|----------|
| 长时域 TwoRoom @75 | 本文成功率 **>75%**；LeWorld / SMWM 跌至 **~40%** | 结构化动力学随规划步长增长退化显著更小 |
| 长时域 @75 单回合耗时 | 本文 **6.5 s**；SMWM **~22 min**；LeWorld **~1.4 h** | 规划步长拉长时计算优势进一步扩大至近千倍 |
| Bilinear + GN（本文） | 高成功率 + 秒级耗时（降维变量 $K_c$: 6–15，迭代 20–40 次） | 规划器与结构化动力学的协同释放最大效率 |
| SMWM / LeWorld + GN | 成功率或效率组合明显逊于 Bilinear + GN（附录图 8） | 无约束神经网络动力学缺乏良态敏感度，单换 GN 无效 |
| Bilinear + CEM | 成功率具备竞争力，但规划耗时远高于 GN | 说明双线性潜在表示本身质量过硬，但需 GN 兑现速度 |
| SMWM / LeWorld + iCEM | 相比 CEM 降低耗时，但在 Cube 等难任务上成功率明显下滑 | 实时采样器以牺牲复杂任务精度为代价换取速度 |

### 关键发现
- **效率红利来自「结构化动力学 + GN」的协同，而非单靠更换优化器**：直接把高斯-牛顿规划器套在 SMWM 或 LeWorld 的黑盒动力学上无法兼得高成功率与低耗时；反之，双线性动力学配合 CEM 虽能维持高成功率却依然缓慢，唯有二者结合才能将分钟级规划压缩到秒级。
- **潜在流形自发对齐物理可控自由度**：PCA 分析显示，潜在表示的大部分方差高度集中在与动作维度相近的前几个主成分上。TwoRoom 的 PC1/PC2 直接还原智能体的水平与垂直坐标；PushT、Reacher、Cube 的主成分则呈现对应物理旋转角的正弦-余弦圆环结构。
- **更低的控制抖动与更强的实时追踪能力**：得益于目标函数中的二次动作正则，TwoRoom 中本文生成的路径平滑笔直、平均 jerk 最低；在 20 Hz 实时闭环控制中，低延迟直接转化为平均约 27 个百分点的成功率领先。

## 亮点与洞察
- **用 Cholesky-QR 把状态相关的满秩约束解耦为常数矩阵条件数**：将 $M(z)$ 写成 $Q(z)R$ 后，$M(z)^\top M(z) = R^\top R$ 与状态完全无关，既保留了状态相关的控制方向灵活性，又让「全局满列秩」化简为单一标量指标 $\sigma_{\min}(R) > 0$，无需在状态空间采样检查病态性。
- **将防坍缩从「附加网络损失」升维为「动力学结构性质」**：相比 SMWM 训练独立的逆动力学 MLP，利用满秩双线性映射的解析伪逆直接反演动作不仅省去额外网络与超参调试，还把「动作可辨识」与「前向预测」绑定在同一组矩阵 $(A, B, C, R)$ 上，数学与实现都极其克制。
- **正交投影的事后残差设计极具可迁移性**：先冻结结构化世界模型再于控制方向正交补空间拟合残差，这一「保结构学习表示 + 补残差提精度」的思路可直接迁移到机器人 MPC、物理引导神经微分方程等需要在可微控制结构与接触非线性之间折中的任务。

## 局限与展望
- **理论保证与实际实现的鸿沟**：Proposition 1 的 Koopman 精确双线性嵌入依赖连续时间、可能无限维的观测空间以及系统动作仿射假设，而实际模型是有限维（192 维）、离散时间且经 Cholesky-QR 归一化后的近似，对于强非线性非仿射执行器或高度不连续的混合动力学，其近似误差界尚未从理论上刻画。
- **事后残差依赖与消融透明度不足**：附录 B.2.3 披露规划期引入了正交投影残差 $r_\psi(z, a)$ 来应对 PushT、Cube 等接触丰富任务，但正文中未给出「有无该规划残差」的定量消融对比，难以判断在强接触任务中纯归一化双线性模型与残差各自贡献了多少成功率。
- **实验规模与基线覆盖范围有限**：当前评测局限在 LeWM 的四个仿真视觉控制任务（2D/3D 低维动作空间，最大动作维度仅 Cube 的 5 维），尚未验证高自由度人形控制、真实机器人部署或部分可观测（需历史帧记忆/循环状态）场景；此外，未来若能将局部高斯-牛顿与全局采样或学习型初始化策略进一步结合，有望减少 Reacher（需 64 个候选初始化）等强非凸任务对多起点搜索的依赖。

## 相关工作与启发
- **vs LeWorldModel（LeWM, Maes et al., 2026）**：LeWM 同样基于 ViT-Tiny 编码器在像素上端到端训练 JEPA 世界模型，通过正则化潜在分布防止坍缩并用神经网络预测动力学、配合 CEM 规划；本文共享其编码器与基准套件，但将预测器替换为四矩阵归一化双线性动力学并用 GN 规划，在 Cube 上提升 17 pp、@75 步规划耗时从约 1.4 小时降至 6.5 秒。
- **vs Sensorimotor World Models（SMWM, Ivashkov et al., 2026）**：SMWM 通过引入额外的逆动力学神经网络来鼓励动作可恢复从而避免坍缩，但前向动力学仍为无约束黑盒网络；本文利用双线性结构的闭式伪逆直接在结构层面实现动作可恢复，省去逆模型的同时让梯度规划器有效工作，在 20 Hz 移动目标控制中大幅领先 SMWM+iCEM。
- **vs 深度 Koopman 控制（DeepKoCo 等）**：传统深度 Koopman 方法多基于低维状态测量或依赖编码器-解码器像素重建来学习线性/双线性提升坐标；本文将其与 JEPA 结合，无需像素解码即可直接从高维图像学习面向控制的近似双线性潜在表示，显著拓展了 Koopman 思想在视觉世界模型中的适用边界。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将 Koopman 双线性结构、Cholesky-QR 全局满秩归一化与 JEPA 防坍缩闭式反演融为一体，思路优雅且立意鲜明。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖标准、长时域、20 Hz 实时移动目标及模型×规划器交叉验证，但缺少规划残差模块和 $\lambda$ 等关键设计的定量消融表，且主图部分基线精确数值未列成表格。
- 写作质量: ⭐⭐⭐⭐⭐ 理论动机、结构设计与实验叙述层层递进，直观几何可视化（PCA 流形与轨迹抖动）说服力很强。
- 价值: ⭐⭐⭐⭐⭐ 直接打通了视觉 JEPA 世界模型从「分钟级离线规划」迈向「秒级/实时闭环控制」的关键瓶颈，对机器人与具身智能规划有很高参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Learning Commute-Time-Preserving World Models for Planning](learning_commute-time-preserving_world_models_for_planning.md)
- [\[ICLR 2026\] Learning Massively Multitask World Models for Continuous Control](../../ICLR2026/reinforcement_learning/learning_massively_multitask_world_models_for_continuous_control.md)
- [\[ICLR 2026\] WIMLE: Uncertainty-Aware World Models with IMLE for Sample-Efficient Continuous Control](../../ICLR2026/reinforcement_learning/wimle_uncertainty-aware_world_models_with_imle_for_sample-efficient_continuous_c.md)
- [\[ICML 2026\] DR.Q: Debiased Model-based Representations for Sample-efficient Continuous Control](../../ICML2026/reinforcement_learning/debiased_model-based_representations_for_sample-efficient_continuous_control.md)
- [\[AAAI 2027\] Zero-Shot Control from Latent World Models via Compiled Transition Memory](../../AAAI2027/reinforcement_learning/zero-shot_control_from_latent_world_models_via_compiled_transition_memory.md)

</div>

<!-- RELATED:END -->
