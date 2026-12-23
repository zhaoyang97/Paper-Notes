---
title: >-
  [论文解读] Langevin Flow Maps: Efficient Molecular Dynamics and Transition Path Sampling
description: >-
  [ICLR 2027][物理/科学计算][朗之万流映射] 本文提出朗之万流映射（Langevin Flow Maps, LFM），将机器学习力场扩展为直接学习朗之万动力学路径级随机解映射的无轨迹框架，在 10 飞秒级大步长下实现比常规机器学习力场快一个数量级的分子动力学模拟，并能准确恢复平衡态分布与跨分子可迁移的过渡路径。
tags:
  - "ICLR 2027"
  - "物理/科学计算"
  - "朗之万流映射"
  - "分子动力学"
  - "过渡路径采样"
  - "随机微分方程"
  - "机器学习力场"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/physics/langevin_flow_maps_efficient_molecular_dynamics_and_transition_path_sampling/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/physics/langevin_flow_maps_efficient_molecular_dynamics_and_transition_path_sampling/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Langevin Flow Maps: Efficient Molecular Dynamics and Transition Path Sampling

**会议**: ICLR 2027  
**arXiv**: [2610.05998](https://arxiv.org/abs/2610.05998)  
**OpenReview**: [https://openreview.net/forum?id=x3Cf7xNaiQ](https://openreview.net/forum?id=x3Cf7xNaiQ)  
**代码**: [https://github.com/sammccallum/lfm](https://github.com/sammccallum/lfm)  
**领域**: 物理/科学计算  
**关键词**: 朗之万流映射, 分子动力学, 过渡路径采样, 随机微分方程, 机器学习力场  
**网页版**: [https://papernotes.org/ICLR2027/physics/langevin_flow_maps_efficient_molecular_dynamics_and_transition_path_sampling/](https://papernotes.org/ICLR2027/physics/langevin_flow_maps_efficient_molecular_dynamics_and_transition_path_sampling/)  

## 一句话总结
本文提出朗之万流映射（Langevin Flow Maps, LFM），将机器学习力场扩展为直接学习朗之万动力学路径级随机解映射的无轨迹框架，在 10 飞秒级大步长下实现比常规机器学习力场快一个数量级的分子动力学模拟，并能准确恢复平衡态分布与跨分子可迁移的过渡路径。

## 研究背景与动机
分子动力学（Molecular Dynamics, MD）通过数值积分运动方程来计算分子体系的平衡态与动力学性质。过去十余年里，机器学习力场（MLFF）已经大幅降低了量子力学（QM）级瞬时力场的计算开销，但力场计算只是模拟瓶颈的一半：为了解析原子级高频振动，经典朗之万动力学数值积分器（如 BAOAB）仍被迫采用约 1 飞秒（fs）的极小步长，而构象转变和平衡态采样往往发生在纳秒甚至更长的时间尺度上，导致整体模拟吞吐受限于海量的串行积分步数。

为突破小步长限制，现有大步长加速路线面临两难。一类是以 Timewarp、FlashMD、ITO 为代表的迁移算子（Transfer Operator）方法，通过生成模型直接学习大步长条件分布 $p_{\Delta t}(x_{t+\Delta t} \mid x_t)$，虽然能同时捕捉平衡态与过渡动力学，但训练高度依赖昂贵的经典 MD 长轨迹数据，且预测分辨率被锁死在训练集保存的时间步长上。另一类是近期兴起的无轨迹流映射路线，如哈密顿流映射（Hamiltonian Flow Maps, HFM），仅用静态构型和力数据即可学习确定性哈密顿方程的积分，在推理时再与朗之万控温随机步交替拼接；然而哈密顿更新算子与随机控温算子互不对易，这种算子分裂会引入 $O(\Delta t^3)$ 的局部弱误差，即便确定性流映射学得再精确，大步长下的过渡动力学依然存在不可消除的步长偏差。

本文的切入点在于把朗之万动力学作为加性噪声随机微分方程（SDE）整体建模：只要给定区间 $[s, t]$ 上的一条布朗运动实现路径 $W_{[s,t]}$，SDE 的路径级解映射就是关于初始状态和该随机路径的确定性函数。**核心 idea：利用平移勒让德多项式展开表示布朗路径及其子区间 Chen 复合规律，结合瞬时力/速度匹配与半群自蒸馏一致性目标，无需任何 MD 轨迹即可直接端到端学习朗之万动力学的随机解映射。**

## 方法详解

### 整体框架
朗之万流映射（LFM）将传统只预测瞬时力 $f(x)$ 的力场网络，扩展为同时预测时间区间 $[s, t]$ 内平均速度与平均力的路径级积分器。在训练阶段，模型只需输入无时间关联的静态构型与力标注 $(x, f(x))$，从麦克斯韦-玻尔兹曼分布独立采样速度 $v$，再随机采样时间步长 $h = t-s$ 与布朗路径多项式系数，通过瞬时匹配损失和半群一致性自蒸馏损失联合优化；在推理阶段，模型直接采样多项式系数并以 4–10 fs 大步长自回归推进 $(x_t, v_t)$，在可迁移肽段场景下辅以解析动能温度校正器以消除长程积分的温度漂移。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["无轨迹数据 (x, f(x))<br/>+ 采样热速度 v 与步长 h"] --> B["布朗路径多项式展开与 Chen 复合<br/>采样 I(n) 并合成区间路径"]
    B --> C["布朗条件化平移不变 Transformer<br/>AdaLN 注入步长/速度/质量/布朗系数"]
    C --> D["路径级解映射参数化<br/>预测平均速度 v_s,t 与平均力 f_s,t"]
    D -->|训练阶段| E["无轨迹一致性目标与 EMA 自蒸馏<br/>h=0 瞬时匹配 + 半群两步教师蒸馏"]
    D -->|推理阶段| F["温度校正与大步长推进<br/>输出 MD 轨迹与过渡路径"]
```

### 关键设计

**1. 布朗路径多项式展开与 Chen 复合：无须细粒度离散即可精确编码区间随机扰动**

朗之万动力学在 $[s, t]$ 区间上的状态演化不仅依赖布朗总增量 $W_t - W_s$，还依赖路径在区间内部的弯曲形状；若先用极细步长采样完整布朗轨迹再送入网络，又会退回小步长计算瓶颈。LFM 借鉴布朗运动的最优多项式逼近，在 $[0, 1]$ 上用 $N$ 阶平移勒让德多项式（文中取 $N=4$）把路径压缩为 $N$ 个独立高斯系数 $I^{(n)}_{s,t} \sim \mathcal{N}\!\left(0, \frac{t-s}{2n+1}\right)$，其中 0 阶系数即为总增量 $W_t - W_s$，高阶系数刻画路径偏离直线的局部形态。

更关键的是，这些系数满足精确的 Chen 复合关系 $I^{(n)}_{s,t} = I^{(n)}_{s,u} \oplus I^{(n)}_{u,t}$：例如 $I^{(0)}_{s,t} = I^{(0)}_{s,u} + I^{(0)}_{u,t}$，$I^{(1)}_{s,t} = \frac{1}{2}(I^{(1)}_{s,u} + I^{(1)}_{u,t}) + \frac{1}{2}(I^{(0)}_{u,t} - I^{(0)}_{s,u})$。因此训练时只需分别在前半段 $[s, u]$ 和后半段 $[u, t]$ 独立采样少量高斯向量，就能解析合成整段 $[s, t]$ 的完全一致布朗路径，从而为后续半群一致性训练提供零离散误差的路径对齐。

**2. 布朗条件化平移不变 Transformer 与温度校正：兼顾跨分子泛化与长程热力学稳定**

为支持单一模型泛化到不同原子数与化学组成的分子体系，LFM 沿用基于原子对距离的平移不变 Transformer 主干：以原子序数初始化节点特征，用余弦基展开的原子间距离与单位方向向量调制注意力权重与值投影。在此基础上，网络将步长 $h$（可学习高斯傅里叶特征）、初速度 $v_i$、原子质量 $m_i$ 以及该原子的布朗多项式系数 $I^{(n)}_{s,t,i} \in \mathbb{R}^3$ 拼接编码，通过自适应层归一化（AdaLN）对每一层 Transformer 模块及最终的速度/力预测头进行缩放、平移与门控调制。

在跨肽段长程推理（$10^7$ 步）中，网络残余拟合误差会在每步更新中累积，导致体系动能温度发生偏移。为此作者在推理端设计了轻量级解析温度校正器：对同质量原子群，将预测速度修正为 $\hat{v}_i = v_i + \alpha n_i$（其中 $n_i = \sigma I^{(0)}_{s,t,i}$ 为显式随机噪声项），直接求解使 $\mathbb{E}[\|\hat{v}_i\|^2] = 3k_BT/m$ 成立的一元二次方程以得到缩放因子 $\alpha$。由于修正等价于将噪声项缩放为 $(1+\alpha)\sigma I^{(0)}_{s,t,i}$，它完整保留了朗之万控温更新结构，仅在无合法实根时才退回速度重标定。

**3. 路径级解映射参数化：将 SDE 积分转化为平均速度与平均力回归**

现有 HFM 将哈密顿步与控温步拆分，导致不可消除的分裂误差。LFM 直接对完整朗之万 SDE 的积分形式建模，将状态 $z_t = (x_t, v_t)$ 写成显式包含步长因子 $(t-s)$ 与布朗总增量项的参数化形式：

$$
x_t = x_s + (t-s)\,v^{\theta}_{s,t}(z_s, I^N_{s,t}), \qquad
v_t = v_s - (t-s)\!\left[\gamma\, v^{\theta}_{s,t}(z_s, I^N_{s,t}) - \frac{1}{m} f^{\theta}_{s,t}(z_s, I^N_{s,t})\right] + \sigma\, I^{(0)}_{s,t}
$$

前置 $(t-s)$ 因子迫使两个神经网络输出 $v^{\theta}_{s,t}$ 与 $f^{\theta}_{s,t}$ 分别对应区间内的时间平均速度 $\frac{1}{t-s}\int_s^t v_u\,\mathrm{d}u$ 与时间平均力 $\frac{1}{t-s}\int_s^t f(x_u)\,\mathrm{d}u$。当步长收缩至 $s \to t$（此时 $I^N_{t,t} = 0$）时，该参数化天然退化为瞬时速度 $v_t$ 与瞬时力 $f(x_t)$，使单个网络同时充当零步长力场（MLFF）与任意步长随机积分器。

**4. 无轨迹一致性目标与 EMA 自蒸馏：仅靠静态力场数据唯一确定随机解映射**

文章通过命题 3.1 证明，对于加性噪声朗之万 SDE，只要候选映射 $\Psi_{s,t}$ 同时满足两个条件——在 $s=t$ 处精确匹配瞬时速度与瞬时力，并在任意中点 $u=(s+t)/2$ 处满足半群复合关系 $\Psi_{s,t}(z_s, W_{[s,t]}) = \Psi_{u,t}(\Psi_{s,u}(z_s, W_{[s,u]}), W_{[u,t]})$——即可唯一确定真实解映射。由于朗之万动力学时间齐次，这两个条件都不需要任何按时间排序的轨迹数据。

将两个条件直接转化为训练损失时，半群项若由当前网络同时充当单步与两步映射容易发散。LFM 采用自蒸馏策略：用指数移动平均（EMA）权重构成教师网络 $\Psi^{\hat{\theta}}$ 执行两步复合，并对教师输出施加停止梯度（stopgrad），学生网络则直接用 Chen 合成后的整段布朗系数预测单步结果，并按步长 $h_i$ 归一化误差，从而稳定地将小步长精确物理规律自底向上蒸馏到 10 fs 大步长。

### 损失函数 / 训练策略
总损失由瞬时匹配损失与半群自蒸馏损失相加构成：

$$
\mathcal{L}(\theta) = \mathbb{E}\!\left[\|v^{\theta}_{0}(z, 0) - v\|^2 + \|f^{\theta}_{0}(z, 0) - f(x)\|^2\right] + \mathbb{E}\!\left[\frac{1}{h}\,\big\|\Psi^{\theta}_{h}(z, I^N_{s,t}) - \operatorname{stopgrad}\!\big[\Psi^{\hat{\theta}}_{h/2}(\Psi^{\hat{\theta}}_{h/2}(z, I^N_{s,u}), I^N_{u,t})\big]\big\|^2\right]
$$

每个训练批次（batch size 512）按比例 $\eta = 0.25$ 分配给瞬时匹配项、$0.75$ 分配给半群项；步长 $h$ 从对数均匀分布 $\log\mathcal{U}(0.01\text{ fs}, 10\text{ fs})$ 采样；构型做中心化与随机旋转增强。模型共 6 层 Transformer（8 头、隐藏维 256、FFN 宽 1024、约 9M 参数），使用 Adam（$\beta_1=0.9, \beta_2=0.95$）、2,000 步 warmup 至 $10^{-3}$ 后余弦衰减至 $10^{-7}$，EMA 衰减系数 0.99，梯度裁剪阈值 10。单分子 MD17 训练 100k 步（500 K，$\gamma=10\text{ ps}^{-1}$），丙氨酸二肽训练 200k 步（300 K），可迁移模型在包含 21,700 条 2–8 残基肽段、4.34 亿构型的 Many Peptides Forces 数据集上按 100/200/480 原子/参数预算训练。

## 实验关键数据

### 主实验

**1. 单分子 MD17 瞬时力误差与丙氨酸二肽吞吐对比**

在 MD17 四个有机分子上，虽然 LFM 的 $h=0$ 瞬时力 MAE 略高于纯力场训练的 MLFF，但在 300 ps 模拟的原子间距离分布 $h(r)$ MAE 上全面优于 HFM 与 0.5 fs 积分的参考 MLFF（见原文图 3），且在乙醇上 10 fs 步长的路径积分 RMSE 与 1 fs BAOAB 相当。在丙氨酸二肽上，10 fs LFM 的平均首次通过时间（MFPT）、提交概率（committor）和路径通量均与 1 fs MLFF 及经典 Amber99SB 参考一致，同时单卡 RTX A6000 吞吐达到 **1726 ps/min**，是 MLFF（173 ps/min）的 **10.0 倍**，甚至略超经典 MD（1523 ps/min）。

| 分子 / 任务 | 指标 | MLFF | HFM | LFM（本文） |
|-------------|------|------|-----|------------|
| Aspirin (MD17) | Force MAE (meV/Å) ↓ | **3.8** | 7.0 | 5.9 |
| Ethanol (MD17) | Force MAE (meV/Å) ↓ | **1.5** | 2.8 | 2.9 |
| Naphthalene (MD17) | Force MAE (meV/Å) ↓ | **1.5** | 3.0 | 2.8 |
| Salicylic acid (MD17) | Force MAE (meV/Å) ↓ | **2.2** | 4.7 | 4.3 |
| Alanine dipeptide | 模拟吞吐 (ps/min) ↑ | 173 | — | **1726**（参考 MD 1523） |

**2. 可迁移 LFM 在未见肽段（Many Peptides）上的平衡态与过渡动力学**

在 9 条训练时从未见过的 2AA、4AA、8AA 肽段上运行 $10^7$ 次函数评估（每个长度取 3 条肽段均值），评估能量 2-Wasserstein 距离（E-W2）、主链扭转角 2-Wasserstein 距离（T-W2）、TICA 亚稳态占据率总变差（$\pi$-TV）及状态转移概率总变差（$P$-TV）：

| 力场 | 积分器 | 步长 | 2AA E-W2 ↓ | 2AA T-W2 ↓ | 2AA $\pi$-TV ↓ | 2AA $P$-TV ↓ | 4AA E-W2 ↓ | 4AA T-W2 ↓ | 4AA $\pi$-TV ↓ | 4AA $P$-TV ↓ | 8AA E-W2 ↓ | 8AA T-W2 ↓ | 8AA $\pi$-TV ↓ | 8AA $P$-TV ↓ |
|------|--------|------|-----------|-----------|--------------|------------|-----------|-----------|--------------|------------|-----------|-----------|--------------|------------|
| LFM | LFM | 8 fs | 3.64 | 0.81 | 0.13 | 0.10 | 11.75 | 2.31 | 0.26 | 0.19 | 25.91 | 4.17 | **0.03** | **0.45** |
| LFM | LFM | 4 fs | 2.73 | 0.61 | **0.07** | **0.04** | 8.76 | 2.10 | **0.08** | **0.18** | 20.90 | 4.08 | **0.03** | 0.49 |
| LFM | LFM | 2 fs | 1.81 | 0.62 | 0.28 | 0.06 | 7.45 | 1.95 | 0.14 | 0.32 | 18.57 | 4.27 | 0.19 | 0.48 |
| LFM | LFM | 1 fs | 1.20 | 0.73 | 0.21 | 0.07 | 5.08 | 1.70 | 0.15 | 0.43 | 11.45 | 4.26 | 0.05 | 0.47 |
| LFM | BAOAB | 1 fs | 0.49 | 0.44 | 0.21 | 0.13 | 1.22 | 1.42 | 0.34 | 0.31 | 6.10 | **3.18** | 0.07 | 0.49 |
| Amber14 | BAOAB | 1 fs | **0.30** | **0.35** | 0.15 | 0.12 | **1.04** | **1.13** | 0.18 | 0.27 | **4.04** | 3.41 | 0.07 | 0.47 |

### 消融实验

| 消融维度 | 配置 | 关键表现 | 说明 |
|----------|------|---------|------|
| 布朗多项式阶数（Ethanol, 5/10 fs） | $W^{(1)}$（仅总增量） | 积分 RMSE 与 $h(r)$ MAE 最高 | 缺少区间路径形态信息，大步长误差陡增 |
| 布朗多项式阶数（Ethanol, 5/10 fs） | $W^{(2)} \to W^{(4)}$ | 误差单调下降，$W^{(1)}\to W^{(2)}$ 降幅最显著 | 纳入一阶弯曲系数即可消除大部分路径离散误差，$N=4$ 最佳 |
| 推理步长权衡（未见 4AA 肽段） | LFM 1 fs vs 4 fs vs 8 fs | E-W2: 5.08 / 8.76 / 11.75；$\pi$-TV: 0.15 / 0.08 / 0.26；$P$-TV: 0.43 / 0.18 / 0.19 | 小步长更保真平衡态能量分布，4–8 fs 大步长在固定计算预算下显著提升亚稳态探索与转移统计 |
| 训练计算规模（92 条未见肽段） | 100 / 200 / 480 A/N | 随原子/参数比增加，1–10 fs 积分 RMSE 持续下降并显著优于 BAOAB | 更大训练预算带来清晰的可迁移积分精度扩展趋势 |

### 关键发现
- **“光靠力误差不够”的直接实证**：在 MD17 上 LFM 的静态力 MAE 高于纯 MLFF，但其动态模拟得到的原子间距分布 $h(r)$ MAE 却全面低于 0.5 fs BAOAB 积分的 MLFF，说明半群一致性训练对长程动力学稳定性的价值远大于单纯压低瞬时力误差。
- **10 倍级玻尔兹曼收敛加速与新亚稳态发现**：在乙醇、萘、水杨酸上，9 fs LFM 仅需约 100 次网络评估即达到与 0.5 fs MLFF 约 1,000 次评估相当的扭转角收敛精度；在未见八肽 ANKSMIEA 上，大步长 LFM 甚至探索出了参考长轨迹 MD 未曾到达的新亚稳态，经三次独立 Amber14 验证 MD 证实其真实稳定（存活时间分别为 11.5、6.8 和 15.8 ns）。
- **大小步长互补策略**：表 3 清楚展示了大步长 LFM 在亚稳态占据与转移概率（$\pi$-TV、$P$-TV）上优于 Amber14，但在能量分布（E-W2）上随步长增大出现偏差；结合“大步长 LFM 探索状态空间 + 小步长 $h=0$ 力场弛豫”可以同时兼得快速采样与高保真平衡态。

## 亮点与洞察
- **用路径级确定性把随机动力学拉回无轨迹监督学习**：将朗之万 SDE 视为给定布朗实现路径 $W_{[s,t]}$ 下的确定性映射，并用平移勒让德多项式与 Chen 复合实现精确子区间拼接，巧妙绕开了强随机流映射需要细粒度轨迹采样的死结。
- **单模型统一零步长力场与大步长随机积分器**：通过 $(t-s)$ 前置参数化与 $h=0$ 瞬时匹配，同一套权重在 $h=0$ 时是标准 MLFF、在 $h>0$ 时是朗之万积分器，为“大步长探索 + 小步长精修”提供了零切换成本的原生架构。
- **可迁移至一般加性噪声 SDE 加速**：该“多项式展开 + Chen 复合 + 半群 EMA 自蒸馏”框架不局限于分子动力学，只要能查询漂移项且噪声为加性，就可直接迁移至扩散采样加速、随机控制系统仿真或材料/流体随机演化建模。

## 局限与展望
- **缺少物理对称性与能量守恒硬约束**：当前的类 Euler-Maruyama 更新形式未显式施加能量均分（equipartition）或时间可逆性约束，且直接力预测头在 $h=0$ 处也不严格保守；作者指出未来可探索混合保守头 $f^\theta_{s,t} = -\nabla U^\theta(x_s) + (t-s)\bar{f}^\theta_{s,t}$。
- **可迁移场景下大步长平衡态仍有偏差**：在未见 8AA 肽段上，8 fs LFM 的能量距离 E-W2 达到 25.91（远高于 Amber14 的 4.04），说明跨体系泛化时大步长自回归仍存在高频键长/能量分布偏移，尚需依赖温度校正器或小步长弛豫弥补。
- **主干复杂度受限于 $O(N^2)$ 全连接注意力**：平移不变 Transformer 基于全对原子距离计算，难以直接扩展到含数万原子的显式溶剂或大蛋白体系；引入局部截断图网络与全局长程分解是下一步工程化的关键。

## 相关工作与启发
- **vs Hamiltonian Flow Maps (HFM, Ripken et al., 2026)**：HFM 同样无须轨迹数据，但只学习确定性哈密顿流，推理时必须与朗之万 O 步交替分裂，导致不可避免的 $O(\Delta t^3)$ 非对易过渡偏差；LFM 直接学习耦合随机步的完整朗之万流映射，在所有 MD17 分子与步长上均取得更低的结构误差并准确还原过渡动力学。
- **vs Transfer Operators (Timewarp / ITO / FlashMD)**：迁移算子通过生成模型学习大步长转移分布，能跨出更大时间步，但高度依赖昂贵的参考 MD 轨迹且受限于保存分辨率；LFM 完全无轨迹、支持连续步长查询，不过单步跨度目前仍在 10 fs 量级，与纳秒级粗粒化迁移算子形成互补。
- **vs Boltzmann Generators**：玻尔兹曼生成器直接生成独立同分布平衡构型并通过重要性采样重加权，不产生真实动力学轨迹与过渡路径；LFM 保留完整物理动力学与路径观测量（如 MFPT、提交概率、过渡态能垒），更适合研究反应机理与构象转变路径。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将布朗路径多项式展开、Chen 复合与半群自蒸馏优雅结合，首次实现无轨迹的朗之万动力学路径级随机流映射。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖单分子 MD17、丙氨酸二肽过渡动力学及大规模跨肽段迁移验证，但缺少更大规模蛋白/显式溶剂体系及与迁移算子的直接对比。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导清晰紧凑，正文与附录完整给出理论证明、网络架构、温度校正器及可复现资源。
- 价值: ⭐⭐⭐⭐⭐ 为“通用分子动力学基础积分器”开辟了无轨迹新范式，单卡 10 倍级加速与新亚稳态发现极具实用潜力。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Speculative Sampling for Faster Molecular Dynamics](../../ICML2026/physics/speculative_sampling_for_faster_molecular_dynamics.md)
- [\[ICLR 2027\] Backward-Consistent Diffusion Sampling for Sparsely Observed PDE Inverse Problems](backward-consistent_diffusion_sampling_for_sparsely_observed_pde_inverse_problem.md)
- [\[ICLR 2026\] ATOM: A Pretrained Neural Operator for Multitask Molecular Dynamics](../../ICLR2026/physics/atom_a_pretrained_neural_operator_for_multitask_molecular_dynamics.md)
- [\[ICML 2026\] Teaching Molecular Dynamics to a Non-Autoregressive Ionic Transport Predictor](../../ICML2026/physics/teaching_molecular_dynamics_to_a_non-autoregressive_ionic_transport_predictor.md)
- [\[ICLR 2027\] LunaTP: Enabling Efficient and Scalable Tensor Product for Equivariant MLIPs](lunatp_enabling_efficient_and_scalable_tensor_product_for_equivariant_mlips.md)

</div>

<!-- RELATED:END -->
