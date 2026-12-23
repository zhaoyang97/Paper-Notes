---
title: >-
  [论文笔记] Tyche: One Step Flow for Efficient Probabilistic Weather Forecasting
description: >-
  [NeurIPS 2026][时间序列][概率天气预报] 针对多步扩散模型推理开销随预报时效和集合规模乘性膨胀的瓶颈，提出基于目标感知平均速度场与JVP正则化校正的单步条件流匹配框架Tyche，结合CRPS课程微调实现与多步扩散匹敌的集合技巧与12-45倍推理加速。
tags:
  - NeurIPS 2026
  - 时间序列
  - 概率天气预报
  - 单步流匹配
  - 集合预报
date: 2026-10-30
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/time_series/tyche_one_step_flow_for_efficient_probabilistic_weather_forecasting/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/time_series/tyche_one_step_flow_for_efficient_probabilistic_weather_forecasting/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Tyche: One Step Flow for Efficient Probabilistic Weather Forecasting

**会议**: NeurIPS 2026  
**arXiv**: [2605.06916](https://arxiv.org/abs/2605.06916)  
**OpenReview**: [https://openreview.net/forum?id=JTuJz4sg7i](https://openreview.net/forum?id=JTuJz4sg7i)  
**代码**: [https://github.com/Sunxkissed/Tyche](https://github.com/Sunxkissed/Tyche)  
**领域**: 时间序列  
**关键词**: 概率天气预报、单步流匹配、平均速度场、雅可比向量积、CRPS课程微调  
**网页版**: [https://papernotes.org/NeurIPS2026/time_series/tyche_one_step_flow_for_efficient_probabilistic_weather_forecasting/](https://papernotes.org/NeurIPS2026/time_series/tyche_one_step_flow_for_efficient_probabilistic_weather_forecasting/)  

## 一句话总结
针对概率天气预报中多步生成模型推理成本高昂的难题，Tyche 通过目标感知平均速度流与雅可比向量积（JVP）正则化实现无需蒸馏的单步条件传输（1-NFE），并结合 CRPS 课程自回归微调抑制长时间预报的误差累积，在保持物理一致性与集合校准度的同时实现了 12 至 45 倍的生成加速。

## 研究背景与动机
中长期全球天气预报对于航空交通、清洁能源调度、农业防灾以及气候极端风险管控至关重要。由于大气系统具有高度混沌性，微小的初始扰动会在前向演化中呈指数级发散，因此业务决策高度依赖于对未来大气状态可能分布的精确概率建模，而非单一的确定性轨迹。虽然以 Pangu-Weather、GraphCast 和 NeuralGCM 为代表的确定性机器学习天气预报系统取得了超越传统数值预报（NWP）的均方误差指标，但其均方误差（MSE）回归目标在长预报时效下不可避免地陷入向均值收缩的过度平滑陷阱，难以捕捉极端突发事件。近期以 GenCast、ARCI 和 ERDM 为代表的生成扩散模型成功生成了逼真的高频气象细节并实现了良好的不确定性量化，但其高昂的推理代价成为了落地的最大阻碍。

当前概率生成预报的核心矛盾在于推理开销的四重乘性缩放：总体函数评估次数（NFE）与预报自回归时程 $L$、集合成员数 $K$ 以及每个转移步内的去噪步数 $N_{\text{NFE}}$ 严格成正比（$\mathcal{O}(L \times K \times N_{\text{NFE}} \times M)$）。为了模拟真实的天气不确定性，业务预报往往需要生成包含 20 至 50 个成员、长达 10 至 15 天的集合预报，这意味着多步扩散或标准流匹配模型（通常需要 $N_{\text{NFE}} \ge 20$）需要花费数十分钟甚至数小时进行积分计算。现有的单步方案（如基于一致性模型蒸馏的 Swift）依赖于复杂的教师模型蒸馏框架，在自回归多步递归中极易产生严重的分布漂移与误差放大。

本文的切入视角是重新审视生成传输算子的物理数学本质：标准流匹配通过瞬时速度场建模，因而测试期必须依赖逐步数值积分求解常微分方程（ODE）；而如果直接建模跨越整个时间间隔的“目标感知平均速度场”，就能在数学上天然支持单步跳跃。**核心 idea：将单步生成建模为端点感知的平均速度场传输，利用前向模式自动微分与雅可比向量积（JVP）推导出无需显式雅可比矩阵的自校正学习目标，并在第二阶段引入基于连续分级概率评分（CRPS）的短时程课程自回归微调，彻底打通 1-NFE 高效生成与长时间集合校准的闭环。**

## 方法详解

### 整体框架
Tyche 旨在给定当前观测的大气状态 $c = x^\tau \in \mathbb{R}^{C \times H \times W}$ 作为条件，直接建模下一时刻大气场 $x = x^{\tau+1}$ 的条件概率分布。模型由三个协同部分构成：首先，采用线性概率路径定义源分布与目标分布之间的传输，通过目标感知平均速度场将从高斯噪声到未来气象场的积分轨迹简化为单步预测，并借助雅可比向量积（JVP）正则化实现端到端的一阶校正训练；其次，网络主干使用各向同性的 Swin-Transformer 结构（IsoSwin），在保持全分辨率网格的前提下通过局部窗口自注意力与 2D 轴向旋转位置编码（RoPE）精细捕捉大气平流与涡旋旋转；最后，在两阶段训练策略中，预训练阶段学习单步基础传输，微调阶段则采用多成员自回归展开与 CRPS 目标进行概率校准。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入数据: 当前气象状态 $x^\\tau$ 与高斯噪声 $\\epsilon$"] --> B["目标感知平均速度场<br/>前向JVP高效计算校正目标"]
    B --> C["等分辨率 IsoSwin 骨干<br/>局部窗口注意力与2D轴向RoPE"]
    C --> D["单步端点传输生成<br/>$\\hat{x}^{\\tau+1} = \\epsilon - u_\\theta(\\epsilon, 0, 1, x^\\tau)$"]
    D --> E["CRPS 课程自回归微调<br/>短时程两阶段修正分布漂移"]
    E --> F["输出: 1-NFE 高保真并行集合预报"]
```

### 关键设计

**1. 目标感知平均速度场与 JVP 约束校正：摆脱多步数值积分实现 1-NFE 确定性直接传输**  
针对多步 ODE 求解器推理缓慢的瓶颈，Tyche 放弃了传统流匹配对瞬时速度场 $v(z_s, s, x^\tau)$ 的拟合，转而直接学习从当前流时间 $t$ 传输到目标终点时间 $r$（$0 \le r < t \le 1$）的平均速度场 $u^\star(z_t, r, t, x^\tau) \triangleq \frac{1}{t-r}\int_r^t v(z_s, s, x^\tau) \, \mathrm{d}s = \frac{z_t - z_r}{t-r}$。由于该积分在训练期间无法显式计算，作者利用平均速度场对时间 $t$ 的全微分恒等式 $u^\star = v_t - (t-r)\frac{\mathrm{d}}{\mathrm{d}t}u^\star$，其中全导数展开为 $\frac{\mathrm{d}}{\mathrm{d}t}u^\star = v_t \partial_z u^\star + \partial_t u^\star$。这一全导数在计算图上恰好对应雅可比矩阵与切向量 $[v_t, 0, 1]$ 的雅可比向量积（JVP），因而可通过前向模式自动微分高效求得，避免了物理解析雅可比矩阵的巨大计算开销。通过构造校正目标：
$$u_{\mathrm{tgt}}(z_t, r, t, x^\tau) = v_t - (t-r)\left(v_t \partial_z u_\theta^\star + \partial_t u_\theta^\star\right)$$
并以均方误差损失 $\mathcal{L}_{\text{ave}}(\theta) = \mathbb{E}\left[ \| u_\theta(z_t, r, t, x^\tau) - \operatorname{sg}(u_{\text{tgt}}) \|_F^2 \right]$ 进行训练。在推理时，只需将起点设为纯高斯噪声 $t=1, z_1=\epsilon$ 并指定目标时刻 $r=0$，通过一次神经网络前向传播计算 $\hat{x}^{\tau+1} = \epsilon - u_\theta(\epsilon, 0, 1, x^\tau)$ 即可生成下一时步预报，实现严格的 1-NFE 单步采样。

**2. 等分辨率非下采样 Swin 骨干与 2D 轴向 RoPE：高保真捕获大气平流与涡旋动态**  
标准多尺度视觉 Transformer（如经典分层 Swin）在多次下采样与上采样过程中会永久性丢失细粒度的次网格物理结构与锐利锋面信息。为了保持地表与高空气压层微观气象变量的保真度，Tyche 构建了非分层的等分辨率 IsoSwin 骨干（含 12 个 Block，隐藏维度 1024，共约 9.1 亿参数）。输入端将物理条件 $x^\tau$ 与含噪状态 $z_t$ 沿通道维度拼接后打块，引入可学习的绝对地理位置编码 $P_{\text{abs}}$；时间步 $t$ 与目标步 $r$ 经独立正弦编码与 MLP 后叠加，通过自适应 RMSNorm 对各个注意力层与前馈层进行尺度缩放、位移与门控调制。在空间交互层面，将注意力严格限制在 $10 \times 10$ 的局部网格窗口内，并利用交替出现的 $5 \times 5$ 循环移位窗口实现跨区域遥相关信息传递。尤为关键的是，作者在局部窗口的 Query 和 Key 上沿经纬度双轴施加了 2D 轴向旋转位置编码（2D Axial RoPE），使注意力权重内嵌相对位移与空间方向旋转对称性，从而极好地适应了大气旋衡流、气旋弯折与平流涡旋的相对动力学特征。

**3. 基于理论界指导的短时程 CRPS 课程微调：抑制自回归误差累积与集合坍塌**  
单步流模型在单步转移上能较好拟合真实流形，但在长时间自回归展开时，微小的单步截断误差会被大气混沌系统的敏感因子 $\Lambda > 1$ 指数级放大。定理 1 严格证明了 $H$ 步自回归滚动的 Wasserstein-1 误差界为 $W_{1,w}(\mu_H^\theta, \mu_H^\star) \le \sum_{j=0}^{H-1} \Lambda^{H-1-j} \mathbb{E}_{c \sim \mu_j^\theta}[\delta_\theta(c)]$。该理论清晰指出：必须使模型在其自身生成的漂移分布 $\mu_j^\theta$（on-policy）上最小化局部门误差。为此，Stage II 阶段采用集合规模 $K=2$ 进行自回归滚动展开，并在展开终点利用连续分级概率评分（CRPS）进行监督：
$$\mathcal{L}_{\mathrm{CRPS}}(l) = \frac{1}{K}\sum_{k=1}^K \|\hat{x}_k^{\tau+l} - x^{\tau+l}\|_1 - \frac{1}{2K^2}\sum_{k=1}^K \sum_{k'=1}^K \|\hat{x}_k^{\tau+l} - \hat{x}_{k'}^{\tau+l}\|_1$$
由于在数学上一维 CRPS 的数学期望严格等价于基于加权 $L_1$ 地面代价的 Wasserstein-1 距离（$\mathbb{E}[\mathcal{L}_{\text{CRPS}}] \equiv W_{1,w}(\hat{P}, P^\star)$），该损失函数提供了最小化理论误差界的精确代理目标。第一项约束集合准确性，第二项鼓励集合成员的合理离散度，有效防止了集合坍塌（ensemble collapse）。同时，算法仅针对短时程（$R_m = 1 \to 2$ 步）实施课程推进，不仅避开了长时程反向传播时混沌动力系统导致的梯度爆炸和向条件均值坍缩的过度平滑，又精准矫正了起始阶段的截断漂移。

### 损失函数 / 训练策略
整个训练分为两阶段：
1. **Stage I（单步平均速度流预训练）**：在 69 个气象变量上从头训练。使用 AdamW 优化器，权重衰减 $10^{-4}$，初始学习率 $10^{-4}$，采用余弦退火衰减至 $10^{-6}$，训练 300 个 epoch。利用 JVP 目标计算 $\mathcal{L}_{\text{ave}}$，随机采样 $t \in [0, 1]$ 和 $r \in [0, t]$，同时以固定比例保留 $r=t$ 的边界样本以兼顾标准瞬时流匹配。
2. **Stage II（课程概率校准微调）**：学习率降为固定值 $10^{-5}$，集合数 $K=2$。先以时程 $R_1=1$ 步微调 15 个 epoch，随后增加到 $R_2=2$ 步微调 15 个 epoch，仅对轨迹终点计算纬度加权的经验 CRPS 损失。

## 实验关键数据

### 主实验
在 ERA5 1.5° 分辨率（$120 \times 240$ 网格，6 小时间隔，共 69 个特征通道）上进行系统评测。训练集覆盖 1979–2017 年，验证集为 2018–2019 年，测试集为 2020 年。

下表给出了在单成员确定性评估设置下，Tyche 与当前两类主流基线（确定性系统 Pangu 与 GraphCast，多步扩散生成系统 ARCI、Swift 与 ArchesWeatherGen）在 10 米纬向风（u10）、2 米温度（t2m）以及海平面气压（mslp）上的纬度加权均方根误差（RMSE）对比：

| 模型 | 采样步数 | 6-Hour (u10/t2m/mslp) | 1-Day (u10/t2m/mslp) | 3-Day (u10/t2m/mslp) | 7-Day (u10/t2m/mslp) | 10-Day (u10/t2m/mslp) |
|---|---|---|---|---|---|---|
| Pangu | 1 | 0.58 / 0.92 / 0.64 | 1.14 / 1.50 / 1.47 | 2.53 / 1.90 / 3.62 | 4.05 / 3.23 / 7.02 | 4.85 / 4.05 / 10.29 |
| GraphCast | 1 | **0.48** / **0.75** / 0.53 | **0.96** / 1.24 / 1.09 | 2.21 / 2.28 / 2.86 | 3.97 / 3.62 / 6.64 | 4.94 / 4.50 / 10.28 |
| ARCI | 10 | 0.89 / 1.41 / 0.95 | 1.45 / 2.40 / 1.63 | 2.75 / 3.55 / 3.50 | 5.32 / 5.23 / 8.47 | 5.92 / 6.37 / 11.26 |
| Swift | 1 | 0.85 / 1.32 / 0.88 | 1.46 / 2.32 / 1.56 | 2.81 / 3.32 / 3.26 | 5.14 / 5.11 / 7.54 | 5.24 / 5.58 / 10.49 |
| ArchesWeatherGen | 10 | 0.62 / 0.82 / 0.57 | 1.11 / 1.25 / 1.27 | 2.15 / 1.88 / 2.71 | 4.25 / 3.35 / 6.84 | 4.88 / 4.17 / 9.91 |
| **Tyche (本文)** | **1** | 0.51 / 0.76 / **0.49** | 1.09 / **1.19** / **0.93** | **2.13** / **1.68** / **2.49** | **3.89** / **2.77** / **6.03** | **4.71** / **3.74** / **8.58** |

此外，在单张 H100 GPU 上生成包含 20 个集合成员、预报时长 15 天（共 60 轮自回归迭代）的完整集合推断中，各系统的推理耗时与函数评估次数对比见下表：

| 模型 | 方法机制 | 转移步 NFE | 20成员×15天 耗时 | 加速倍率 |
|---|---|---|---|---|
| IFS-ENS (业务基准) | 动力学数值求解 (NWP) | N/A | 数小时 (集群并行) | - |
| GenCast | 多步扩散模型 (EDM) | 20 | ~45 分钟 | 基准 (1.0×) |
| ARCI | 连续前向扩散模型 | 20 | ~12 分钟 | ~3.8× |
| ArchesWeatherGen | 扩散残差流匹配 | 25 | ~37 分钟 | ~1.2× |
| **Tyche (本文)** | **目标感知平均流 (1-NFE)** | **1** | **~62 秒** | **12× – 45×** |

### 消融实验
为验证平均速度流设计相较于现有前沿生成策略的优越性，作者在完全相同的 IsoSwin 骨干网络下，对生成传输策略进行了受控消融对比。分别评测了 1 步自回归与 10 步自回归滚动的平均 RMSE：

| 传输策略类型 | 1-NFE (Step-1 / Step-10) | 3-NFE (Step-1 / Step-10) | 10-NFE (Step-1 / Step-10) |
|---|---|---|---|
| 统一扩散模型 (EDM) | – / – | 0.145 / 0.428 | 0.108 / 0.245 |
| 流匹配 (TrigFlow) | – / – | 0.134 / 0.390 | 0.101 / 0.250 |
| 连续时间一致性模型 (sCM) | 0.154 / 0.462 | 0.151 / 0.454 | – / – |
| **Tyche (本文平均流)** | **0.103** / **0.242** | **0.099** / **0.237** | – / – |

### 关键发现
- **1-NFE 即可达到甚至超越 10-NFE 传统扩散表现**：消融实验显示，Tyche 仅需 1 个 NFE 便在 Step-1（0.103）和 Step-10（0.242）上打平了需要 10 个 NFE 的 EDM 模型（0.108 和 0.245），并在 Step-10 上大幅领先 1-NFE 的一致性模型 sCM（0.462），摆脱了传统蒸馏方案在长滚动下误差失控发散的固有缺陷。
- **中长期预报精度反超确定性模型**：在预报初期（1天以内），以 GraphCast 为代表的确定性回归模型凭借局部时序拟合略占上风；但随着预报时效延伸至 3–10 天，混沌误差显著上升，Tyche 单轨迹展现出卓越的抗平滑能力，全面压制 GraphCast（在 7 天 t2m 上从 3.62 降低至 2.77，mslp 从 6.64 降低至 6.03）。
- **集合离散度与技能比（SSR）逼近理论理想值**：集合评测表明，Tyche 的 SSR 曲线在经历短暂的起始微调后稳定收敛于 1.0，表明集合成员的物理离散度精准对应了集合平均的真实误差水平，并在台风马鞍（Ma-on）和埃内斯托（Ernesto）的路径追踪中展现出极高保真度的不确定性预测锥，完美捕捉到了业务预报 IFS-HRES 出现明显偏移的复杂转向路径。

## 亮点与洞察
- **将多步 ODE 求解内化为端点平均速度**：巧妙之处在于绕过了传统连续流匹配中必须沿时间轴小步积分的刚性需求，用严格的全导数展开配合前向模式 JVP，把复杂的轨迹积分学习转化为单次神经网络前向预测，兼顾了数学严密性与工程高效性。
- **从理论误差界直接推导出 Stage II 的短时程 CRPS 微调**：作者从动力系统敏感因子出发推导了自回归累积界，指明 Stage II 微调的关键不在于长轨迹反向传播（那会导致混沌梯度爆炸），而在于利用极短时程（1–2步）让模型感知 on-policy 的分布漂移并利用 CRPS 的 Wasserstein 等价性完成纠偏。
- **单 GPU 上实现全集合秒级并行推断**：由于彻底将单次转移降至 1-NFE，生成包含 20 个成员的完整集合预测可直接通过批处理在单张 H100 上并行完成，将长达半小时的生成耗时压缩至 1 分钟左右，首次让生成式概率气象预报在推理速度上达到了实用业务门槛。

## 局限与展望
- **作者承认的显存开销限制**：为了追求极限的推理效率，将 20 个集合成员在单张 GPU 上进行全分辨率批次并行，导致瞬时 GPU 显存占用较高，对硬件设备的显存容量提出了一定要求。
- **空间分辨率仍有提升空间**：当前实验基于 1.5° 的粗网格 ERA5 数据（$120 \times 240$），虽然验证了核心方法论，但尚未拓展至 0.25° 或更高分辨率的操作级业务场景，更高维度下 JVP 训练的计算可扩展性仍需进一步验证。
- **未来改进方向**：可进一步探索基于显存优化的分块并行策略，将 Tyche 拓展至 0.25° 高分辨率全球全变量预报，并尝试将平均流公式推广至降水等高度间歇性、非高斯变量的概率生成任务。

## 相关工作与启发
- **vs GenCast / ARCI**: 后两者是当前概率天气预报的标杆扩散模型，需要 20 步以上的反向去噪迭代，生成全套中长程集合预报耗时极长；Tyche 提出平均流匹配公式，通过 1-NFE 将推理加速了 12 至 45 倍，且集合校准与极端天气追踪能力毫不逊色。
- **vs Swift (一致性模型)**: Swift 采用教师模型蒸馏的方式实现单步生成，但在自回归长距离推断中面临严重的复合误差累计；Tyche 则是无需蒸馏的原生单步流模型，并结合短时程 CRPS 微调从根源上稳固了自回归一致性。
- **vs GraphCast / Pangu-Weather**: 经典确定性基线虽然单步也是前向推理，但均方误差损失导致其在 3 天以上出现严重的物理模糊与极值消失；Tyche 在保持同等秒级推理效率的前提下，给出了严格标定的概率集合与清晰的物理涡旋结构。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ [将目标感知平均流与前向 JVP 校正成功引入全球地球科学预报，摆脱了多步扩散与模型蒸馏的固有范式]
- 实验充分度: ⭐⭐⭐⭐⭐ [涵盖确定性、多步概率、业务数值预报等多维度对比，且包含严格的效率、消融、离散度与极端台风追踪验证]
- 写作质量: ⭐⭐⭐⭐⭐ [理论推导严密自洽，从 Wasserstein 误差界到实操 CRPS 微调的逻辑链条极为清晰]
- 价值: ⭐⭐⭐⭐⭐ [打破了高保真生成式集合预报落地的推理开销瓶颈，对 AI 天气预报走向业务化部署具有里程碑意义]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Otter Weather: Skillful and Computationally Efficient Medium-Range Weather Forecasting](https://papernotes.org/NeurIPS2026/time_series/otter_weather_skillful_and_computationally_efficient_medium_range_weather_foreca/)
- [\[ICML 2026\] U-Cast: A Surprisingly Simple and Efficient Frontier Probabilistic AI Weather Forecasting](../../ICML2026/time_series/u-cast_a_surprisingly_simple_and_efficient_frontier_probabilistic_ai_weather_for.md)
- [\[NeurIPS 2026\] Njord: A Probabilistic Graph Neural Network for Ensemble Ocean Forecasting](njord_a_probabilistic_graph_neural_network_for_ensemble_ocean_forecasting.md)
- [\[NeurIPS 2026\] STEP: Learning STructured Embeddings for Progressive Time Series](https://papernotes.org/NeurIPS2026/time_series/step_learning_structured_embeddings_for_progressive_time_series/)
- [\[NeurIPS 2026\] TimeES: Probabilistic and Deterministic Time Series Forecasting via Evolutionary Spectra](https://papernotes.org/NeurIPS2026/time_series/timees_probabilistic_and_deterministic_time_series_forecasting_via_evolutionary_/)

</div>

<!-- RELATED:END -->
