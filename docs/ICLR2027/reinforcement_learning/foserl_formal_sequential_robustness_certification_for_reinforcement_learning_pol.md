---
title: >-
  [论文解读] FoSeRL: Formal Sequential Robustness Certification for Reinforcement Learning Policies
description: >-
  [ICLR 2027][强化学习][形式化鲁棒性认证] FoSeRL 提出了一种事后形式化鲁棒性认证框架，无需修改已部署的强化学习策略或依赖解析动力学模型，通过同步耦合增广状态、时间相关神经障碍证书以及基于共形校准的有限样本验证，为时序稀疏动作攻击下的回合累计回报退化提供高置信度尾概率保证，在六个连续控制环境中认证出远超策略平滑基线的攻击预算。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "形式化鲁棒性认证"
  - "随机障碍证书"
  - "共形校准"
  - "时序稀疏动作攻击"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/foserl_formal_sequential_robustness_certification_for_reinforcement_learning_pol/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/foserl_formal_sequential_robustness_certification_for_reinforcement_learning_pol/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# FoSeRL: Formal Sequential Robustness Certification for Reinforcement Learning Policies

**会议**: ICLR 2027  
**arXiv**: [2610.04754](https://arxiv.org/abs/2610.04754)  
**OpenReview**: [https://openreview.net/forum?id=w2r3YhsbXj](https://openreview.net/forum?id=w2r3YhsbXj)  
**领域**: 强化学习  
**关键词**: 形式化鲁棒性认证, 强化学习, 随机障碍证书, 共形校准, 时序稀疏动作攻击  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/foserl_formal_sequential_robustness_certification_for_reinforcement_learning_pol/](https://papernotes.org/ICLR2027/reinforcement_learning/foserl_formal_sequential_robustness_certification_for_reinforcement_learning_pol/)  

## 一句话总结
FoSeRL 提出了一种事后形式化鲁棒性认证框架，无需修改已部署的强化学习策略或依赖解析动力学模型，通过同步耦合增广状态、时间相关神经障碍证书以及基于共形校准的有限样本验证，为时序稀疏动作攻击下的回合累计回报退化提供高置信度尾概率保证，在六个连续控制环境中认证出远超策略平滑基线的攻击预算。

## 研究背景与动机
深度强化学习策略已逐步进入物理控制系统（如托卡马克等离子体控制、平流层气球导航与竞速无人机），但策略部署后其动作指令需经通信链路与执行软件才能到达执行器，攻击者只需在少量关键时刻对执行动作施加扰动，便会通过闭环动力学放大为持久的轨迹偏离与回报崩塌。在随机环境中，即便没有攻击，回合回报本身也会因初始状态与环境随机性而波动；如果直接把受攻击轨迹与策略平均回报比较，就会把环境本身的随机方差错算到攻击者头上。

现有强化学习鲁棒方法在此存在明显缺口。一方面，鲁棒训练方法（如 RARL、ATLA、WocaR）通过重训加固策略但并不输出形式化证书；另一方面，现有认证方法（如策略平滑 Policy Smoothing、CROP、ReCePS、CAROL）大多只针对观测空间或全局 $\ell_p$ 范数球给出期望回报下界，且认证的对象是被平滑、重训或替换后的代理策略，而非真实部署的原策略。更关键的是，攻击文献早已指出攻击预算由「扰动步数 $K$」与「单步幅值 $b$」共同决定，但此前没有任何形式化证书同时刻画联合基数-幅值（cardinality-magnitude）边界，也没有针对已部署固定策略的动作通道给出配对回合退化的尾概率保证。

本文的切入角度是将同一回合的正常执行与受攻击执行通过共享随机性严格配对，把整条轨迹上的累计折扣回报差直接塞进系统状态中，使轨迹级性能鲁棒性等价转化为有限时域终端安全问题，从而接入随机障碍证书（stochastic barrier certificate）与有限样本统计验证工具。**核心 idea：构建同步耦合增广随机动力学系统将累计回报退化映射为终端状态坐标，先由采样轨迹学习时间相关神经障碍证书，再通过独立后继采样界与回合级共形校准完成解耦的高置信度操作认证。**

## 方法详解

### 整体框架
FoSeRL 的输入是一个已固定不变的部署策略 $\pi$、支持重置与共享随机数的仿真器、攻击预算 $(K, b)$、允许的回报退化容忍度 $\alpha$、目标可靠度 $\rho$ 及置信参数 $\beta$；输出是该规格下的高置信度操作鲁棒性证书（包括认证通过判定、可靠度下界 $\rho_{\mathrm{cert}}$ 以及可供诊断的状态-时间障碍函数 $B_{\phi}^*$）。整个流程分三步推进：首先用同步耦合构造包含正常状态、受攻击状态与累计回报差的增广系统，把轨迹性能认证转为终端安全问题；接着在合成阶段用采样轨迹联合训练有界神经障碍网络及其常数参数并冻结；最后在独立校准集上计算单步后继漂移上界与回合级验证分数，通过共形校准选择最优松弛秩并检验最终残差 $\bar{q}_4 \le 0$。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：固定部署策略 +<br/>攻击预算(K, b) + (α, ρ, β)"] --> B["同步耦合增广系统<br/>共享随机性，累计回报差入状态"]
    B --> C["神经障碍证书合成<br/>采样轨迹联合优化网络与常数并冻结"]
    C --> D["独立校准与后继界验证<br/>M个新鲜后继估计 + 回合级共形校准"]
    D -->|q̄4 ≤ 0| E["认证通过：输出 ρ_cert<br/>与状态-时间障碍见证"]
    D -->|q̄4 > 0| F["结果未定（不构成非鲁棒结论）"]
```

### 关键设计

**1. 同步耦合增广系统：剥离环境随机性并将轨迹退化转为终端安全**

在随机环境中直接衡量受攻击回报会混入回合间固有波动，且轨迹级累计回报无法直接套用状态空间安全验证工具。FoSeRL 针对预先承诺的时序稀疏动作攻击 $\upsilon = (\mathcal{T}_{\mathrm{atk}}, \Delta)$（满足 $|\mathcal{T}_{\mathrm{atk}}| \le K$ 且 $\|\Delta_t\|_p \le b$），让正常分支与受攻击分支从相同初始状态 $x(0)$ 出发，在每一步共享完全相同的环境与策略随机输入 $w(t) \sim P_w$；受攻击分支仅在攻击时刻将扰动叠加至动作并投影回合法动作集 $\mathcal{A}$。两分支的配对退化定义为 $D_{\mathrm{traj}}(\upsilon, \omega) = R_{\mathrm{nom}}(\omega) - R_{\mathrm{att}}(\upsilon, \omega)$，保证无攻击时严格为零。

为了将轨迹级尾概率目标 $\mathbb{P}_\omega(D_{\mathrm{traj}}(\upsilon, \omega) \le \alpha) \ge \rho$ 转化为状态安全问题，FoSeRL 构造增广状态 $\hat{x}(t) = (x^0(t), x^a(t), z(t))$，其中 $z(0)=0$ 且每步累加两分支的折扣单步奖励差：

$$z(t+1) = z(t) + \gamma^t \bigl[r(x^0(t), u^0(t)) - r(x^a(t), \bar{u}^a(t; \upsilon))\bigr]$$

由此在终端时刻严格有 $z(T) = D_{\mathrm{traj}}(\upsilon, \omega)$，不安全终端集合即 $\mathcal{X}_u^\alpha = \{\hat{x} : z > \alpha\}$。与要求每步都不越界的路径安全不同，这里只约束终端状态，允许回报差在回合中途短暂超出 $\alpha$ 后再恢复。在此增广系统上，论文推导了时间相关随机障碍证书 $B(\hat{x}, t) \ge 0$ 的四个充分条件（初始上界 $b_1$、不安全终端下界 $b_2$、一步期望漂移 $\mathbb{E}_w[B(f(\hat{x}, \upsilon, w, t), t+1)] \le \kappa B(\hat{x}, t) + b_3$，以及标量校准不等式），并由马尔可夫不等式与超鞅迭代证明了理想条件满足时可对所有合法预承诺攻击给出一致保证（Theorem 1）。引入几何衰减因子 $\kappa \in (0, 1]$ 及几何和 $\mathcal{G}_T(\kappa) = \sum_{j=0}^{T-1} \kappa^j$ 替代早期文献中的线性项 $b_3 T$，避免了在 $T=1000$ 这类长时域任务中漂移项被时域长度线性放大导致证书崩溃。

**2. 神经障碍证书合成：采样驱动的候选构造与严格冻结**

由于连续控制环境缺乏解析动力学方程，无法用符号求解器全局验证障碍不等式。FoSeRL 将候选障碍函数参数化为有界标量多层感知机 $B_\phi(\hat{x}, t) = B_{\max} \operatorname{sigmoid}(h_\phi(\hat{x}, t))$（使用 SiLU 激活，输出严格落在 $(0, B_{\max})$ 内），并引入仅用于优化裕量的合成目标 $\rho_{\mathrm{syn}} = \rho + \eta_{\mathrm{syn}}$。

合成阶段从合成攻击-回合分布 $\mathbb{Q}^{\mathrm{syn}}_{K, b_{\mathrm{cnd}}}$ 采样 $N_s$ 条耦合轨迹，收集初始状态、中间状态-攻击-时间元组以及终端不安全样本；对每个中间元组额外独立采样 $M_s$ 个新鲜随机输入估计下一步障碍期望 $\bar{E}_{it}$，并加上启发式裕量 $\epsilon$。随后通过最小化归一化加权 ReLU 违约损失 $\mathcal{L} / b_2$ 联合优化网络参数 $\phi$ 与常数 $(b_1, b_2, b_3, \kappa)$。训练完成后，候选网络与所有常数立即完全冻结，合成阶段本身不承担任何形式化保证责任，从而把高表达力的神经网络学习与严格的统计验证彻底解耦。

**3. 独立校准与后继界验证：无时间联合界的有限样本端到端认证**

验证阶段面对两个统计难点：一是每步期望漂移残差 $q_3$ 只能靠有限后继样本估计，二是同一回合内各时间步高度相关。FoSeRL 首先在冻结候选后，于新鲜独立的 $N$ 条操作分布 $\mathbb{Q}_{K,b}$ 校准回合上，对每个 $(\hat{x}, \upsilon, t)$ 独立抽取 $M$ 个新鲜后继样本，依据 Hoeffding 单边不等式构造带有限样本修正 $\epsilon_M$ 的经验漂移残差 $\bar{q}_3$（要求 $M \ge \lceil \frac{B_{\max}^2}{2\epsilon_M^2} \ln \frac{1}{\beta_0} \rceil$），确保单点上界以至少 $1-\beta_0$ 概率成立。

接着，论文在**回合层级**而非状态转移层级定义非一致性分数，彻底避开步间独立性假设，同时把终端分离作为不可松弛的硬约束：若终端违约 $\bar{q}_{2,i} > 0$ 则赋予分数 $+\infty$，否则取初始残差与全时域最大经验漂移残差的最大值 $S_i = \max\{\bar{q}_{1,i}, \max_t \bar{q}_3(\hat{x}_i(t), \upsilon_i, t)\}$。通过二项分布尾界（Lemma 2），在所有秩 $k \in [N]$ 上同时建立出样本违约概率上界 $\bar{v}_k$（总置信度 $1-\beta$），从而允许在所有有限秩中数据驱动地挑选使端到端可靠度下界最大的 $k^*$ 而不引入额外置信惩罚：

$$\rho_{\mathrm{cert}}(k) = 1 - \underbrace{\frac{b_1^*(\kappa^*)^T + b_3^* \mathcal{G}_T(\kappa^*)}{b_2^*}}_{\mathrm{Base}} - \underbrace{r_k \frac{(\kappa^*)^T + \mathcal{G}_T(\kappa^*)}{b_2^*}}_{\mathrm{Margin}_k} - \underbrace{\frac{\bar{v}_k}{1 - \beta_0}}_{\mathrm{Bridge}_k}$$

其中 $r_k = \max\{0, S_{(k)}\}$ 将初始和漂移常数统一放宽为 $\tilde{b}_1^* = b_1^* + r^*$ 与 $\tilde{b}_3^* = b_3^* + r^*$。证明中的一个精妙技巧是「首次精确违约检测」：给定任意一条精确障碍条件被违背的轨迹，只需在其**第一个**违约时刻 $\tau$ 调用一次单点 Hoeffding 界即可保证以至少 $1-\beta_0$ 概率触发经验违约，因此将经验违约率转为精确违约率仅付出 $\bar{v}_{k^*} / (1 - \beta_0)$ 的缩放代价，**完全不需要对时域 $T$ 做联合界（union bound）**。当 $\rho_{\mathrm{cert}}(k^*) \ge \rho$（等价于最终残差 $\bar{q}_4 \le 0$）时接受认证（Theorem 2）。

### 损失函数 / 训练策略
合成阶段最小化的归一化目标为 $\mathcal{L} / b_2$（约束 $b_2 < B_{\max}$），其中未归一化损失由四项 ReLU 惩罚组成，分别对应标量可靠度、初始集合、不安全终端集合以及带裕量 $\epsilon$ 的一步漂移条件：

$$\mathcal{L} = c_\rho \operatorname{ReLU}\!\left(b_1 \kappa^T + b_3 \mathcal{G}_T(\kappa) - b_2(1 - \rho_{\mathrm{syn}})\right) + c_I \sum_{i=1}^{N_s} \operatorname{ReLU}\!\left(B_\phi(\hat{x}_i(0), 0) - b_1\right) + c_U \sum_{i \in \mathcal{I}_u} \operatorname{ReLU}\!\left(b_2 - B_\phi(\hat{x}_i(T), T)\right) + c_f \sum_{i=1}^{N_s} \sum_{t=0}^{T-1} \operatorname{ReLU}\!\left(\bar{E}_{it} + \epsilon - \kappa B_\phi(\hat{x}_i(t), t) - b_3\right)$$

实验中所有环境的正式验证均统一设定目标可靠度 $\rho = 0.90$、置信参数 $\beta = \beta_0 = 0.001$（即 99.9% 置信度）；合成阶段使用 $N_s \in [1000, 2000]$、$M_s \in [8, 40]$，独立验证阶段使用 $N \in [1395, 3000]$ 条校准回合与 $M \in [20000, 50000]$ 个新鲜后继样本（详见原文 Table 2）。

## 实验关键数据

### 主实验
论文在 6 个连续控制环境（Inverted Pendulum、ACC、Unicycle、Hopper-v5、HalfCheetah-v5、Ant-v5）和 3 类 RL 策略（TD3、SAC、PPO）上系统验证了 FoSeRL。下表汇总了原文 Table 6 与 Table 3 中与唯一可比外部形式化基线——高斯策略平滑（Policy Smoothing, PS）——在对齐动作通道、配对退化事件及 $\rho=0.90, \beta=0.001$ 条件下的代表性正式认证结果（注：FoSeRL 为声明攻击分布下的操作保证，PS 为 $\ell_2$ 球 $\|\delta\|_2 \le b\sqrt{n_a K}$ 上的最坏情况保证）：

| 环境（策略） | 攻击步数 $K$（密度） | 退化容忍度 $\alpha_{\%}$ | 时域 $T$ | FoSeRL $b_{\mathrm{cert}}$ ($\rho_{\mathrm{cert}}$) | PS $b_{\mathrm{cert}}$ ($\rho_{\mathrm{cert}}$) | 认证预算倍率（全表非零行范围） |
|---|---|---|---|---|---|---|
| Inverted Pendulum (SAC) | 27 (13.5%) | 2.5% | 200 | **1.50** (0.9174) | 0.0101 (0.9000) | 148.5× – 301.2× |
| Hopper-v5 (TD3) | 50 (5.0%) | 2.5% | 1000 | **1.64** (0.9724) | 0.0020 (0.9000) | 512.5× – 1100× |
| HalfCheetah-v5 (SAC) | 50 (10.0%) | 10.0% | 500 | **0.35** (0.9132) | 0.0017 (0.9000) | 140× – 1575× |
| Ant-v5 (TD3/SAC/PPO) | 多档 (5%–30%) | 5%–20% | 1000 | **非零前沿**（如 SAC 20% 容忍下 0.70→0.23） | 0（全部失败） | PS 无法认证 |

此外，在原文主表（Table 1）与直接终端事件认证（Direct，单边 Clopper-Pearson 二项界）的内部对比中，FoSeRL 在代表性配置下保留了 Direct 认证预算的约 **71%–99%**，同时额外产出了可用于闭环诊断的状态-时间障碍函数与分项残差。

### 消融实验
论文未做传统模块删减式消融，而是通过完整的基数-幅值与容忍度剖面分析（原文 Table 3、Fig. 4、Fig. 5）考察攻击密度 $K/T$、退化容忍度 $\alpha_{\%}$ 以及经验参考 $b_{\mathrm{emp}}$ 到正式认证 $b_{\mathrm{cert}}$ 的保守度变化。下表摘录 Table 3 中典型环境-策略组合的敏感性对比：

| 环境与策略 | 攻击步数 $K$ ($K/T$) | 容忍度 $\alpha_{\%}$ | 经验参考 $b_{\mathrm{emp}}$ | FoSeRL $b_{\mathrm{cert}}$ | PS $b_{\mathrm{cert}}$ | 说明 |
|---|---|---|---|---|---|---|
| Inverted Pendulum (SAC) | 7 (3.5%) | 5% | 4.00 | 4.00 | 0.0198 | 低密度下 FoSeRL 无损保留经验预算 |
| Inverted Pendulum (SAC) | 27 (13.5%) | 1% | 1.02 | 0.65 | 0.0000 | 严格容忍度下 PS 失效，FoSeRL 仍有效 |
| Hopper-v5 (SAC) | 50 (5%) | 5% | 1.84 | 1.64 | 0.0032 | 长时域 $T=1000$ 保持高保留率 |
| Hopper-v5 (SAC) | 300 (30%) | 5% | 1.05 | 1.02 | 0.0013 | 高攻击密度显著压缩可认证幅值 |
| HalfCheetah-v5 (SAC) | 25 (5%) | 20% | 0.82 | 0.72 | 0.0032 | 放宽容忍度显著扩大认证边界 |
| HalfCheetah-v5 (SAC) | 150 (30%) | 5% | 0.17 | 0.13 | 0.0000 | 高密度+低容忍下 PS 归零，FoSeRL 仍非零 |

### 关键发现
- **基数与幅值存在显著权衡**：放宽退化容忍度 $\alpha_{\%}$ 会扩大可认证幅值，而提高时序攻击密度 $K/T$ 会明显收窄前沿（例如 Unicycle-TD3 在 $\alpha_{\%}=5\%$ 下从 $K/T=5\%$ 时的约 1.0 降至 $K/T=30\%$ 时的约 0.30；Ant-SAC 在 $\alpha_{\%}=20\%$ 下从约 0.70 降至约 0.23），说明对孤立扰动的鲁棒性不能直接外推到密集攻击。
- **验证保守度具有强任务与策略依赖性**：经验设计参考 $b_{\mathrm{emp}}$ 与独立认证值 $b_{\mathrm{cert}}$ 之间的留存率 $b_{\mathrm{cert}}/b_{\mathrm{emp}}$ 在中低攻击密度区较为稳定，在极高密度区明显下滑，且名义性能相近的不同策略（如 TD3 vs SAC vs PPO）呈现出迥异的鲁棒性前沿。
- **策略平滑在高维长时域下迅速退化**：PS 的轨迹级 $\ell_2$ 半径按 $b\sqrt{n_a K}$ 放缩，且要求平滑噪声与攻击通道重合（导致 ACC 不适用）及名义回报在 $\alpha$ 窗口内具备足够概率质量（导致 Unicycle 不可认证），因此在 MuJoCo 高维动作空间与长时域下几乎退化为零，而 FoSeRL 在 6 个环境全部获得非零前沿。
- **可靠度分解指导定向调优**：$\mathrm{Base}$、$\mathrm{Margin}_k$、$\mathrm{Bridge}_k$ 三项拆分明确区分了障碍函数表达力不足、后继估计误差/残差过大（需增 $M$ 或调 $\kappa$）与校准回合样本量不足（需增 $N$）三类瓶颈。

## 亮点与洞察
- **用同步耦合把「性能退化」真正做成了可验证的终端状态变量**：不同于把受攻击回报与标量均值比较的做法，共享初始状态与全序列随机数使无攻击时退化严格为零，既消除了环境方差干扰又保留了攻击后闭环分叉的真实随机性，这一耦合建模可直接迁移至任意随机序贯决策审计任务。
- **「首次精确违约检测」消除了时域 $T$ 上的联合界灾难**：在长时域（$T=1000$）随机系统验证中，如果对每个时间步的蒙特卡洛后继估计做 union bound，样本需求会随 $T$ 爆炸；本文利用条件化整条轨迹后仅在首个违约时刻调用一次 Hoeffding 界，加上几何和 $\mathcal{G}_T(\kappa)$ 抑制漂移线性累加，是整篇论文最让人拍案叫绝的理论技巧。
- **合成与验证严格解耦的工程范式**：允许用任意神经网络结构、启发式裕量甚至未来引入轻量代理模型来构造障碍候选，只要冻结后再用真实仿真器的新鲜独立样本跑共形校准，形式化置信度就完全不受训练技巧污染；这种「黑盒学习见证 + 白盒统计验签」范式非常适合迁移到安全强化学习与机器人控制审计。

## 局限与展望
- **数据驱动证书覆盖的是声明攻击分布而非最坏情况**：理想定理（Theorem 1）虽对全部预承诺攻击一致成立，但有限样本实用版本（Theorem 2）仅在声明的操作分布 $\mathbb{Q}_{K,b}$ 下成立，且目前假设攻击是预先承诺的（oblivious），尚未覆盖根据实时状态动态调整的自适应攻击者（state-adaptive adversary）。
- **高昂的仿真查询开销与强仿真器接口假设**：验证阶段需要 $N$ 条耦合回合及最多 $NTM$ 次可重置的条件一步后继查询（例如 $N=2000, T=1000, M=30000$ 量级），要求仿真器支持任意时刻状态重置与共享随机数，这在真实物理硬件或黑盒不可重置仿真器上难以直接满足。
- **单点规格置信度与公共障碍保守性**：每个 $(K, b, \alpha)$ 点的 99.9% 置信度彼此独立，曲线连线不代表插值或全族同时保证（跨点同时保证需按 Appendix B.7 做置信预算切分）；此外用单一攻击无关障碍覆盖多种攻击计划本身存在理论保守性（Appendix B.4）。未来可结合代理模型加速合成、利用残差诊断做证书感知的策略微调（certificate-aware policy improvement），并向状态自适应攻击与联合路径安全约束扩展。

## 相关工作与启发
- **vs Policy Smoothing (Kumar et al., 2022) / ReCePS (Mu et al., 2024)**：它们通过向观测或动作注入高斯噪声来认证平滑后的代理策略，给出 $\ell_2$ 球上的最坏情况或期望回报下界，但在高维多执行器长时域任务中半径按 $b\sqrt{n_a K}$ 急剧萎缩；FoSeRL 不改动部署策略且显式刻画 $(K, b)$ 联合预算，可认证预算大出 140×–1575×，但代价是数据驱动保证从最坏情况退让为声明攻击分布下的操作保证。
- **vs Direct Terminal-Event Certification（Clopper-Pearson 直接检验）**：直接检验对同一配对终端事件做单边二项界，无需障碍合成与条件后继查询，计算更省且标量预算通常更紧；FoSeRL 以保留 71%–99% 预算和更高采样成本为代价，换取了连接初始、单步漂移与终端分离的状态-时间障碍见证以及可定位薄弱阶段的残差诊断。
- **vs Taheri & Zamani (2026)（数据投毒概率鲁棒证书）**：该前序工作将监督学习训练过程建模为随机动力学系统并用时间相关障碍认证终端参数精度，但不涉及闭环决策与时序稀疏攻击分配；FoSeRL 将其推广到固定策略的闭环动作攻击，引入同步耦合增广状态、几何漂移和 $\mathcal{G}_T(\kappa)$ 以及无时间联合界的回合级共形校准。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次针对未修改的部署 RL 策略提出联合基数-幅值动作攻击的形式化序列鲁棒性认证，同步耦合增广状态与无时间联合界校准设计非常扎实。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 6 个连续控制环境（含高维 MuJoCo）与 3 类主流 RL 算法，参数透明；但与外部基线可比范围受限于基线适用条件，且主文未展开计算耗时与代理加速的消融。
- 写作质量: ⭐⭐⭐⭐⭐ 定义、定理、证明与边界条件极其严谨，对操作保证与最坏情况保证、单点置信与集合置信的边界交代得非常诚实清晰。
- 价值: ⭐⭐⭐⭐☆ 为安全攸关控制场景的事后策略审计提供了通用范式和诊断工具，不过在真实不可重置系统与自适应攻击场景下仍需后续降低采样门槛与扩展威胁模型。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] SAC Flow: Sample-Efficient Reinforcement Learning of Flow-Based Policies via Velocity-Reparameterized Sequential Modeling](../../ICLR2026/reinforcement_learning/sac_flow_sample-efficient_reinforcement_learning_of_flow-based_policies_via_velo.md)
- [\[ICLR 2027\] Hidden States as Value Gradients: The Pontryagin Structure of Recurrent Policies](hidden_states_as_value_gradients_the_pontryagin_structure_of_recurrent_policies.md)
- [\[ICLR 2026\] GAR: Generative Adversarial Reinforcement Learning for Formal Theorem Proving](../../ICLR2026/reinforcement_learning/gar_generative_adversarial_reinforcement_learning_for_formal_theorem_proving.md)
- [\[AAAI 2026\] Formal Verification of Diffusion Auctions](../../AAAI2026/reinforcement_learning/formal_verification_of_diffusion_auctions.md)
- [\[ICLR 2026\] Robustness in the Face of Partial Identifiability in Reward Learning](../../ICLR2026/reinforcement_learning/robustness_in_the_face_of_partial_identifiability_in_reward_learning.md)

</div>

<!-- RELATED:END -->
