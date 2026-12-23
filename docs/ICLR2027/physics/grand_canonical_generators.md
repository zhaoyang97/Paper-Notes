---
title: >-
  [论文解读] Grand Canonical Generators
description: >-
  [ICLR 2027][物理/科学计算][巨正则系综] 本文提出首个无需晶格约束且具备可计算联合似然的巨正则系综生成框架 Grand Canonical Generators (GCG)，通过将分布因子分解为解析化学势倾斜的粒子数模型与周期性条件流匹配玻尔兹曼生成器，在 Lennard-Jones 流体与 MFI 沸石甲烷吸附任务上准确复现热力学观测量、实现跨化学势外推，并通过分层重要性采样将达到同等精度的能量评估次数比传统 GCMC 降低 25 至 92 倍。
tags:
  - "ICLR 2027"
  - "物理/科学计算"
  - "巨正则系综"
  - "玻尔兹曼生成器"
  - "流匹配"
  - "重要性采样"
  - "分子模拟"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/physics/grand_canonical_generators/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/physics/grand_canonical_generators/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Grand Canonical Generators

**会议**: ICLR 2027  
**arXiv**: [2610.00683](https://arxiv.org/abs/2610.00683)  
**OpenReview**: [https://openreview.net/forum?id=1rjUGTgKvy](https://openreview.net/forum?id=1rjUGTgKvy)  
**领域**: 物理/科学计算  
**关键词**: 巨正则系综, 玻尔兹曼生成器, 流匹配, 重要性采样, 分子模拟  
**网页版**: [https://papernotes.org/ICLR2027/physics/grand_canonical_generators/](https://papernotes.org/ICLR2027/physics/grand_canonical_generators/)  

## 一句话总结
本文提出首个无需晶格约束且具备可计算联合似然的巨正则系综生成框架 Grand Canonical Generators (GCG)，通过将分布因子分解为解析化学势倾斜的粒子数模型与周期性条件流匹配玻尔兹曼生成器，在 Lennard-Jones 流体与 MFI 沸石甲烷吸附任务上准确复现热力学观测量、实现跨化学势外推，并通过分层重要性采样将达到同等精度的能量评估次数比传统 GCMC 降低 25 至 92 倍。

## 研究背景与动机
在多孔材料气体吸附（如碳捕集）与药物设计中的溶剂化自由能计算等核心问题中，分子系统会与外部粒子库交换粒子，其平衡态由巨正则系综（$\mu VT$ 系综）描述。该系综的平衡分布同时跨越可变的粒子数 $N$ 与每个 $N$ 对应的连续三维构型空间 $X \in \mathbb{R}^{3N}$。目前主流的采样工具是巨正则蒙特卡洛（GCMC），即在常规移动之外引入粒子插入与删除操作；但在致密流体或受限孔道中，试探性插入极易与已有粒子重叠，导致接受率极低、自相关时间漫长，且在粒子数跨度较大时难以充分访问所有相关粒子数扇区以可靠估计统计权重。

玻尔兹曼生成器（Boltzmann Generators）为平衡态模拟提供了摊销式的独立采样替代方案，结合可计算似然的重要性重加权即可在不重新训练的情况下消除残余模型偏差。然而，现有玻尔兹曼生成器几乎全部局限于固定粒子数的正则系综（$NVT$）。从正则系综迈向巨正则系综面临两道本质障碍：其一，状态空间变为不同维度连续构型空间的并集；其二，各粒子数的边缘概率直接依赖不可计算的正则配分函数 $Z_N$，且随化学势 $\mu$ 呈指数偏移。在正则重加权中会被自动消去的 $Z_N$，在巨正则设定下必须被隐式或显式地刻画，才能学到不同粒子数之间的自由能差。

因此，将玻尔兹曼生成器推广至开放系统需要同时满足三个条件：具备变维生成能力、粒子数分布遵循已知的化学势解析依赖、提供可计算的联合似然以支持推理期校正。本文的切入角度在于利用巨正则系综自身的概率结构：一旦粒子数 $N$ 固定，条件构型分布就严格退化为与化学势 $\mu$ 无关的正则玻尔兹曼分布。**核心 idea：将巨正则生成分解为解析引入 $\beta\mu N - \log(N!)$ 倾斜项的粒子数模型与任意条件正则玻尔兹曼生成器，既在连续周期空间实现无晶格变维采样，又通过可计算联合似然支持分层自归一化重要性采样（SNIS）与跨化学势迁移。**

## 方法详解

### 整体框架
Grand Canonical Generators (GCG) 的目标是在给定逆温度 $\beta$、化学势 $\mu$ 及环境上下文 $c$（如周期盒尺寸或沸石晶格）的条件下，从非归一化巨正则密度 $\gamma_\mu(N, X; c) = \exp[-\beta U_N(X; c) + \beta\mu N] / (N!\,\Lambda^{3N})$ 中采样粒子数 $N$ 与连续坐标 $X$。论文围绕同一套周期性 Diffusion Transformer 骨干提出了两条实现路径：联合式 GCG 通过单个变维马尔可夫过程同步演化粒子数与坐标；因子分解式 GCG 则先由解析倾斜的粒子数模型生成或分层指定 $N$，再交由不依赖 $\mu$ 的周期性条件连续归一化流生成构型 $X$。最终，因子分解路径输出的精确联合对数似然可直接用于分层重要性采样（或 Bennett 接受率估计）以校正模型偏差，而两条路径生成的构型也均可作为 GCMC 链的近平衡态初始构型。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["输入条件<br/>(β, μ, 环境 c)"] --> Arch["双路径架构构造<br/>因子分解 GCG / 联合式 GCG"]
    Arch -->|因子分解路径| NModel["解析化学势倾斜粒子数模型<br/>βμN - log(N!) + r_ϕ(N,β,c)"]
    NModel -->|采样或分层分配 N| Torus["周期性环面流匹配骨干<br/>最小镜像偏移 + 周期性 OT 耦合"]
    Arch -->|联合式路径：图级插入 + 同步漂移| Torus
    Torus -->|精确联合似然 / 初始构型| Corr["分层重要性采样与 GCMC 校正<br/>分层 SNIS / 条件 SNIS / BAR / 热启动"]
    Corr --> Out["巨正则系综平衡态样本<br/>与无偏热力学观测量"]
```

### 关键设计

**1. 双路径架构构造：权衡生成灵活性与精确联合似然**

为了在开放系统中系统评估结构先验的作用，作者提出了联合式（Joint GCG）与因子分解式（Factorized GCG）两种构造。联合式 GCG 基于 Generator Matching 与 Morph 框架，在单个变维马尔可夫过程中同时执行连续坐标漂移与离散粒子增删，对分布形态几乎不施加额外约束；但它必须完全从数据中拟合化学势依赖，且由于跳跃过程需要积分所有到达终态的历史路径，其终点似然不可计算。

因子分解式 GCG 则直接利用巨正则分布的精确分解：

$$
q_{\phi,\theta}(N, X \mid \beta, \mu, c) = q_\phi(N \mid \beta, \mu, c)\,q_\theta(X \mid N, \beta, c)
$$

一旦给定粒子数 $N$，条件分布 $\pi(X \mid N, \beta, c) = \exp[-\beta U_N(X; c)] / Z_N(\beta, c)$ 就是标准的正则玻尔兹曼分布，完全不依赖化学势 $\mu$。这一分解带来三重直接收益：任意成熟的正则玻尔兹曼生成器只要加上 $N$ 条件即可直接复用为 $q_\theta$；不同化学势下的数据可以在同一条件构型生成器上共享统计强度；只要 $q_\phi$ 与 $q_\theta$ 各自具备可计算似然，两者乘积便直接给出精确的巨正则联合似然。

**2. 解析化学势倾斜粒子数模型：免重训实现跨化学势外推**

在巨正则系综中，将构型空间积分掉后，粒子数边缘概率满足 $\pi(N \mid \beta, \mu, c) \propto e^{\beta\mu N} Z_N(\beta, c) / (N!\,\Lambda^{3N})$，随 $\mu$ 呈剧烈指数偏移。若直接用无约束神经网络输入 $\mu$ 预测分类 logits，模型在超出训练 $\mu$ 范围后会迅速崩溃。作者将热德布罗意波长 $\Lambda^3$ 吸收进活度 $e^{\beta\mu}$，对非归一化权重取对数后分离出解析已知项与未知的正则配分函数对数 $\log Z_N$，只用轻量 MLP 学习不依赖 $\mu$ 的残差项 $r_\phi$：

$$
q_\phi(N \mid \beta, \mu, c) = \operatorname{softmax}_N \bigl[\beta\mu N - \log(N!) + r_\phi(N, \beta, c)\bigr]
$$

通过固定规范自由度 $r_\phi(0, \beta, c) = 0$，模型实际只需学习配分函数比值 $\log(Z_N / Z_0)$。这一参数化在数学上等价于统计物理中的多直方图重加权（WHAM/MBAR）：当推理期改变化学势 $\mu$ 时，解析项 $\beta\mu N$ 自动完成指数倾斜而无需重新训练，外推难度被完全压缩为向未见粒子数延拓平滑函数 $\log Z_N$。在附录 A.1.2 中，作者进一步引入解析单粒子参考项 $N \log q_1(\beta, c)$（如均匀流体的理想气体项 $N \log V$）并将网络末层零初始化，使模型从理想气体泊松分布出发仅学习相互作用偏差，进一步压低高化学势外推误差。

**3. 周期性环面流匹配骨干：消除分子设计先验带来的空间偏差**

直接把面向孤立分子设计的变维生成模型（如 Morph）搬到周期性流体模拟上会遭遇严重的空间不均匀性：Morph 依赖高斯先验、非周期坐标、质心移除以及基于已有父原子的局部插入机制，导致粒子在盒子中心异常聚集且径向分布函数峰位偏移。为此，作者在共享的 Diffusion Transformer 骨干上实施了三项面向物理周期系统的改造：将坐标定义在周期性环面上并采用均匀先验，每步 ODE 积分后将坐标包裹回模拟盒内；在截断半径 $r_c < L/2$ 内按最小镜像约定聚合邻近粒子的相对偏移，并乘以平滑包络函数消除盒边界与截断处的不连续性（这对基于散度积分的似然计算至关重要）；在流匹配训练中采用基于最小镜像距离的匈牙利匹配周期性最优传输（OT）耦合，并去掉在固定周期盒中不合法的 Kabsch 旋转对齐。

在此基础上，联合式 GCG 用图级插入强度与轻量条件流匹配插入头取代父节点插入，从而自然支持空状态 $N=0$ 与空间均匀流体；因子分解式 GCG 则以条件连续归一化流实现 $q_\theta(X \mid N, \beta, c)$，接收 $(N, \beta, c, t)$ 而不接收 $\mu$。针对破坏平移对称性的 MFI 沸石吸附体系，作者额外加入环面傅里叶绝对位置编码，取消平移与立方旋转数据增强，并用独立耦合与局部消息传递替代 OT 耦合与全局注意力偏置以提升大体系（高达 140 个分子）的可扩展性。

**4. 分层重要性采样与 GCMC 校正：推理期消除模型残余偏差**

因子分解式 GCG 给出精确联合对数似然 $\log q_{\phi,\theta}(N, X) = \log q_\phi(N) + \log q_\theta(X \mid N)$（其中 $\log q_\theta$ 通过连续归一化流的变量替换与速度场散度积分求得），使自归一化重要性采样（SNIS）中的未知巨配分函数 $\Xi$ 自动消去。然而直接按 $q_\phi(N)$ 采样可能漏掉提案概率虽小但目标权重显著的粒子数扇区。作者因此采用分层采样：为每个粒子数 $N$ 分配固定样本数 $n_N$（占比 $\alpha_N = n_N / K$，总样本数 $K = \sum_N n_N$），按 $X_{N,i} \sim q_\theta(\cdot \mid N, \beta, c)$ 采样并计算分层巨正则权重：

$$
w_{N,i}^{\mathrm{strat}} = \frac{\gamma_\mu(N, X_{N,i}; c)}{\alpha_N\,q_\theta(X_{N,i} \mid N, \beta, c)}, \qquad \widehat{\mathbb{E}}_{\pi}^{\mathrm{strat}}[\mathcal{O}] = \frac{\sum_N \sum_{i=1}^{n_N} w_{N,i}^{\mathrm{strat}}\,\mathcal{O}(N, X_{N,i})}{\sum_N \sum_{i=1}^{n_N} w_{N,i}^{\mathrm{strat}}}
$$

当模型学得的 $q_\phi(N)$ 已经足够准确、而全局巨正则权重方差反而引入有限样本噪声时，还可使用仅在固定 $N$ 内部重加权构型的条件 SNIS，或结合 Bennett 接受率（BAR）利用相邻扇区 $N$ 与 $N+1$ 的插入/删除能量差稳健估计 $Z_{N+1}/Z_N$。对于无需评估似然的场景（包括联合式 GCG），则可直接用生成构型热启动传统 GCMC 马尔可夫链，在严格保持目标平稳分布的前提下大幅缩短平衡弛豫期。

### 损失函数 / 训练策略
因子分解式 GCG 在 GCMC 参考平衡轨迹数据上端到端联合训练：条件流匹配网络 $v_\theta$ 最小化标准条件流匹配均方误差 $\mathcal{L}_{\mathrm{FM}}(\theta) = \mathbb{E}_{t, X_0, X_1, X_t}\|v_\theta(X_t, t; N, \beta, c) - u_t(X_t \mid X_0, X_1)\|^2$，粒子数模型 $q_\phi$ 同步最小化负对数似然 $\mathcal{L}_N(\phi) = -\mathbb{E}[\log q_\phi(N \mid \beta, \mu, c)]$。联合式 GCG 则沿用 Generator Matching 损失联合拟合连续漂移场与离散增删转移率。实验均在单卡 NVIDIA A100 上训练 10 至 20 GPU 小时，采用 Muon/AdamW 混合优化器；Lennard-Jones 流体使用 8 层 512 维骨干（batch 1024、60k 步、EMA 0.999），MFI 沸石使用 8 层 768 维骨干（batch 128、200k 步、关闭 EMA），推理期均采用 200 步 ODE 积分。

## 实验关键数据

### 主实验
作者在理想气体（解析真值验证）、周期性 Lennard-Jones 流体（$L=6.5\sigma, T^*=1.5$，在 $\beta\mu \in \{-3.75, -3.25, -3.00, -2.75\}$ 训练并在 $\beta\mu=-3.5$ 内插测试）以及刚性全硅 MFI 沸石甲烷吸附（$T=298\text{ K}$，在 $0.1$–$70\text{ bar}$ 的 7 个压力点训练并在高达 $150\text{ bar}$ 的 5 个未见压力点测试）三个递进体系上验证方法：

| 测试体系与任务 | 指标 | Morph 基线 | Joint GCG | Factorized GCG | 参考真值 / 说明 |
|---|---|---|---|---|---|
| 理想气体（活度 $e^{\beta\mu}=4$） | 粒子数 $W_1$ ($\downarrow$) | 1.15 | 0.034 | **0.005** | 解析泊松分布；活度 1 时 Morph 中心密度高估 $\sim 13\times$ |
| 理想气体（活度 $e^{\beta\mu}=4$） | 坐标边缘 $\mathrm{TV}_{\mathrm{coord}}$ ($\downarrow$) | 0.143 | **0.0036** | 0.0041 | 解析均匀边缘分布 |
| 理想气体（活度 $e^{\beta\mu}=4$） | 径向分布 $\mathrm{MAE}_g$ ($\downarrow$) | 0.509 | 0.216 | **0.052** | 有限样本噪声下界为 0.021 |
| LJ 流体（$\beta\mu=-3.5$ 内插） | $g(r)$ 首峰 / 平均势能 $\langle U \rangle$ | $1.5\sigma$ / $-1.9\epsilon$ | $1.1\sigma$ / 贴合参考 | **$1.1\sigma$ / 贴合参考** | 参考值：$1.1\sigma$ / $-2.7\epsilon$；Joint GCG $\langle N \rangle=10.4$ 略高于参考 9.9 |
| LJ 流体推理期校正（$1.6\times 10^4$ 次能量评估） | 势能 $W_1$ / 对距离 $W_1$ ($\downarrow$) | — | — | **0.3 / $9\times 10^{-4}$**（条件 SNIS） | 校正前为 0.6 / $1.6\times 10^{-3}$；GCMC 需 $92\times$ / $25\times$ 评估次数才达到同等误差 |
| MFI 沸石甲烷吸附（$50$–$150\text{ bar}$ 含 $2\times$ 压力外推） | 吸附等温线平均粒子数误差 ($\downarrow$) | — | — | **$\le 0.5$ 分子（$<0.4\%$）** | 3 个随机种子均值；单胞最高约 130–140 个甲烷分子 |

### 消融实验
下表对比不同粒子数建模策略在 Lennard-Jones 流体化学势内插与外推（$\beta\mu \in \{-2.6, -2.5, -2.4\}$，参考 $\langle N \rangle$ 从 28.4 增至 65.4）上的平均粒子数相对误差：

| 配置 | 训练区间内留出误差 | 外推 $\beta\mu=-2.6$ | 外推 $\beta\mu=-2.5$ | 外推 $\beta\mu=-2.4$ | 说明 |
|---|---|---|---|---|---|
| Joint GCG | $\le 8\%$ | $21\%$ | $38\%$ | $55\%$ | 隐式从数据学习 $\mu$ 依赖，外推迅速退化 |
| Factorized GCG（无结构 $q_\phi(N)$） | $\le 6\%$ | 崩溃（$\langle N \rangle \approx 1$） | 崩溃（$\langle N \rangle \approx 1$） | 崩溃（$\langle N \rangle \approx 1$） | 直接将 $\mu$ 输入网络，离开训练域即失效 |
| Factorized GCG（$\beta\mu$ 倾斜 $q_\phi(N)$） | **$\le 1.1\%$** | **$0.6\%$** | $6\%$（附录图 8 为 $5\%$） | $20\%$（附录图 8 为 $19\%$） | 解析编码 $\beta\mu N - \log(N!)$，显著拓宽准确外推区 |
| Factorized GCG（$\beta\mu$ 倾斜 + 理想气体参考 $q_1=V$） | 极低 | $<1\%$ | **$3\%$** | **$14\%$** | 分离 $N\log V$ 线性项后进一步改善高 $\mu$ 外推（附录 A.1.2） |

在推理期校正对比中（LJ 流体，每个 $N \in [10, 50]$ 采样 400 构型，共 16,400 样本覆盖 99.7% 质量）：条件 SNIS 与巨正则 SNIS 的整体归一化有效样本量（$\mathrm{ESS}/M$）分别为 13% 与 12%（$N \le 20$ 时单扇区可达 30%–50%，$N \ge 35$ 降至 10%–20%）。巨正则 SNIS 虽然理论上可同时修正 $p(N)$，但在此体系上因 $q_\phi(N)$ 自身已很准，有限样本权重方差反而将粒子数 $W_1$ 从 0.08 抬升至 0.2，而结合 99% 分位权重截断的 BAR 估计能有效缓解这一问题。在无需似然的 GCMC 热启动对比中（64 条链），每条链仅运行 2 次试探步后，GCG 初始化的粒子数 $W_1$ 即比冷启动 GCMC 低 $23\times$（1.2 vs. 28），且在约 $4\times 10^6$ 次能量评估前始终保持粒子数与能量误差优势。

### 关键发现
- **结构化分解与解析倾斜贡献最大**：相比直接端到端变维生成（Joint GCG）或无结构分类头，显式因子分解加上 $\beta\mu N - \log(N!)$ 解析倾斜将训练域内误差从 6%–8% 降至 1.1% 以内，并避免了域外崩溃。
- **一阶边缘准确不代表对关联正确**：理想气体实验揭示了一个敏锐的现象——Joint GCG 的单坐标边缘 $\mathrm{TV}_{\mathrm{coord}}$（0.0036）甚至略优于 Factorized GCG（0.0041），但其径向分布函数误差 $\mathrm{MAE}_g$ 高达 0.216（Factorized GCG 为 0.052），说明变维跳跃过程容易在空间中引入虚假的粒子对关联。
- **SNIS 的权重方差与高维衰减瓶颈**：随粒子数 $N$ 增大（配置维度 $3N$ 升高），单扇区 $\mathrm{ESS}/M$ 显著下降（在 $N=45, 50$ 时跌至约 2%），因此在 $q_\phi(N)$ 已较准的区间，条件 SNIS 往往比全局巨正则 SNIS 更稳健。
- **高压力受限吸附场景泛化表现亮眼**：在 MFI 沸石这类强限域、多通道体系中，因子分解 GCG 仅用 0.1–70 bar 的训练数据即可准确外推至两倍压力（150 bar），说明在存在饱和上限的物理吸附体系中，解析倾斜的粒子数模型具有极佳实用性。

## 亮点与洞察
- **用统计物理的精确结构约束神经网络自由度**：将巨正则分布拆解为 $\beta\mu N - \log(N!) + r_\phi(N, \beta, c)$ 与不依赖 $\mu$ 的正则玻尔兹曼生成器，使网络只需拟合平滑的配分函数比值；这一设计天然等价于神经网络化的多直方图重加权（WHAM/MBAR），同时对底层正则生成器架构完全解耦。
- **分层 SNIS、条件 SNIS、BAR 与 GCMC 热启动构成的完整校正谱系**：作者并未盲目吹捧全局重要性采样，而是清晰揭示了巨正则 SNIS 在校正 $p(N)$ 时的有限样本方差问题，并展示了如何用条件 SNIS、权重截断 BAR 与无似然 GCMC 热启动按需互补。
- **以理想气体作为空间无偏性探针的诊断范式**：在无相互作用的理想气体上，模型缺陷无法被能量势垒掩盖，借此直接揪出 Morph 中心密度高估 $13\times$ 以及 Joint GCG 残余对关联的问题；这种解析基准测试非常值得迁移到其他物理生成模型的消融验证中。
- **可迁移的设计思路**：这种「解析热力学倾斜项 + 单粒子参考 + 神经网络残差 + 条件流匹配」的分解框架，可直接推广至等温等压（$NPT$）系综的体积涨落采样、多组分混合气体吸附（多化学势向量 $\boldsymbol{\mu}$）以及恒电位电化学界面模拟。

## 局限与展望
- **仍依赖 GCMC 预采样的平衡态训练数据**：当前训练全部基于离线 GCMC 轨迹，尚未接入无需平衡样本的能量驱动训练目标，也没有验证跨不同多孔材料宿主（如多种沸石/MOF）的联合摊销训练。
- **物理体系假设较为理想化**：实验中甲烷被简化为单点粒子、MFI 沸石骨架保持刚性，且只涉及单组分体系；面对水分子等强极性多原子吸附质、多组分竞争吸附或柔性生物大分子宿主时，取向自由度与宿主-客体耦合将显著增加采样难度。
- **精确似然开销与高维有效样本量衰减**：连续归一化流的散度积分使每个样本的似然计算成本较高，且在 $N \ge 45$ 时单扇区 $\mathrm{ESS}/M$ 已跌至约 2%；作者指出，结合似然流映射（likelihood flow maps）加速密度评估、自适应扇区样本分配以及融合自回归玻尔兹曼生成器（天然逐粒子变维且具精确似然）是极具潜力的后续方向。

## 相关工作与启发
- **vs 经典正则玻尔兹曼生成器（Noé et al., 2019; Klein et al., 2023; Hoffmann et al., 2026）**：前人工作在固定粒子数 $N$ 下发展了等变流匹配与周期性凝聚态玻尔兹曼生成器，但无法处理变维空间和粒子数自由能差；本文的因子分解式 GCG 直接将任意正则玻尔兹曼生成器封装为条件组件，使其无缝扩展至巨正则系综。
- **vs 晶格巨正则神经采样器（Damewood et al., 2022; Du et al., 2026; Blessing et al., 2026; Lee et al., 2026）**：此前面向开放系综的神经采样器（如半巨正则自回归模型、指数倾斜热力学映射及 JANUS）均依赖离散晶格位点；本文摆脱晶格约束，在连续三维周期空间中首次同时实现变维采样与归一化联合似然。
- **vs 变维分子生成模型（Holderrieth et al., 2025; Franke et al., 2026）**：Generator Matching 与 Morph 利用跳跃过程与非平衡最优传输解决变维分子设计，但缺乏周期均匀先验、化学势解析结构与可计算终点似然；本文既给出了周期化改进的 Joint GCG，也用系统对照证明了 Factorized GCG 在物理保真度与推理期无偏校正上的显著优势。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首个连续无晶格且支持精确联合似然的巨正则玻尔兹曼生成器框架，将统计物理多直方图重加权优雅融入条件流匹配。
- 实验充分度: ⭐⭐⭐⭐☆ 涵盖理想气体解析基准、LJ 流体、化学势外推、SNIS/BAR/GCMC 校正与真实 MFI 沸石吸附，唯独缺少多组分或柔性宿主验证。
- 写作质量: ⭐⭐⭐⭐⭐ 物理推导严谨、对比实验设计有针对性，对巨正则 SNIS 方差等局限的讨论非常坦诚清晰。
- 价值: ⭐⭐⭐⭐⭐ 为多孔材料吸附与开放系综平衡态模拟提供了可扩展、可插拔的基础生成采样范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Few-Step Boltzmann Generators via Scalable Likelihood Flow Maps](../../NeurIPS2026/physics/few_step_boltzmann_generators_via_scalable_likelihood_flow_maps.md)
- [\[ICLR 2026\] Learning Boltzmann Generators via Constrained Mass Transport](../../ICLR2026/physics/learning_boltzmann_generators_via_constrained_mass_transport.md)
- [\[ICLR 2026\] Efficient Regression-based Training of Normalizing Flows for Boltzmann Generators](../../ICLR2026/physics/efficient_regression-based_training_of_normalizing_flows_for_boltzmann_generator.md)
- [\[ICLR 2027\] Continuous-Time Trajectory Generation from Discrete Observations with Stochasticity](continuous-time_trajectory_generation_from_discrete_observations_with_stochastic.md)
- [\[ICLR 2027\] SPLICE: Sparse Physics Library Identification and Compositional Expansion](splice_sparse_physics_library_identification_and_compositional_expansion.md)

</div>

<!-- RELATED:END -->
