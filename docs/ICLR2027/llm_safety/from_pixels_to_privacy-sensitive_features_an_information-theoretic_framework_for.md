---
title: >-
  [论文解读] From Pixels to Privacy-Sensitive Features: An Information-Theoretic Framework for Reconstruction Bounds
description: >-
  [ICLR 2027][安全][差分隐私] 本文提出一个模块化信息论框架，将 DP-SGD 训练前即可计算的轨迹信息泄露上界与有限样本估计的源分布微分熵下置信界通过率失真理论结合，在像素空间与 LPIPS 感知特征空间给出覆盖任意有偏重构攻击的期望失真下界，并在 $\varepsilon>10$ 的常规“弱隐私”区间仍保持非平凡防护保证。
tags:
  - "ICLR 2027"
  - "安全"
  - "差分隐私"
  - "数据重构下界"
  - "率失真理论"
  - "条件互信息"
  - "LPIPS 感知隐私"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_safety/from_pixels_to_privacy-sensitive_features_an_information-theoretic_framework_for/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_safety/from_pixels_to_privacy-sensitive_features_an_information-theoretic_framework_for/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# From Pixels to Privacy-Sensitive Features: An Information-Theoretic Framework for Reconstruction Bounds

**会议**: ICLR 2027  
**arXiv**: [2610.13768](https://arxiv.org/abs/2610.13768)  
**OpenReview**: [https://openreview.net/forum?id=SRoOGSmAlw](https://openreview.net/forum?id=SRoOGSmAlw)  
**代码**: [https://github.com/h-0-0/info_reconstruction_bound](https://github.com/h-0-0/info_reconstruction_bound)  
**领域**: 安全  
**关键词**: 差分隐私, 数据重构下界, 率失真理论, 条件互信息, LPIPS 感知隐私  
**网页版**: [https://papernotes.org/ICLR2027/llm_safety/from_pixels_to_privacy-sensitive_features_an_information-theoretic_framework_for/](https://papernotes.org/ICLR2027/llm_safety/from_pixels_to_privacy-sensitive_features_an_information-theoretic_framework_for/)  

## 一句话总结
本文提出一个模块化信息论框架，将 DP-SGD 训练前即可计算的轨迹信息泄露上界与有限样本估计的源分布微分熵下置信界通过率失真理论结合，在像素空间与 LPIPS 感知特征空间给出覆盖任意有偏重构攻击的期望失真下界，并在 $\varepsilon>10$ 的常规“弱隐私”区间仍保持非平凡防护保证。

## 研究背景与动机
使用差分隐私随机梯度下降（DP-SGD）训练模型时，标准保证由隐私预算 $(\varepsilon,\delta)$ 给出，但这一抽象参数无法直接回答部署者最关心的操作性问题：即便攻击者已经知道某条记录在训练集中、掌握其余所有训练样本和总体数据分布、甚至能观测完整带噪参数轨迹，它究竟能把目标样本还原到什么程度？在图像等高维数据上，维持可用模型精度往往需要较大的隐私预算（例如 $1<\varepsilon\le 10$ 甚至 $\varepsilon>10$），此时业界多依赖经验攻击来“感觉”是否安全，缺乏事前可验证的理论底线。

现有重构保证路线各自卡在关键瓶颈上。以 Reconstruction Robustness（ReRo）为代表的概率型界限（如 Balle et al., 2022；Hayes et al., 2023；Kaissis et al., 2023）刻画“误差小于阈值 $\eta$ 的成功概率”，适合秘密字符串这类近似精确恢复即泄露的场景，却难以衡量图像中“部分还原已足够暴露身份”的连续失真，且其先验成功概率多依赖解析假设而缺乏有限样本置信覆盖。另一条以 Fisher 信息或 Cramér–Rao / HCRB 为基础的期望误差下界（如 Guo et al., 2022；Chaudhuri et al., 2024）可部署形式仅适用于无偏重构器，一旦攻击者利用数据先验（有偏估计）就可能击穿下界；即便是引入样本先验的 van Trees 界（Maeng et al., 2023）也只给出点估计，并需直接扰动输入数据。此外，像素级 MSE 与人类感知的身份泄露并不一致，此前尚无直接针对 LPIPS 等感知距离的重构下界。

作者从信息论视角拆解这一难题：一次重构攻击能把误差压低多少，本质上受制于“训练机制泄露了多少关于目标记录的比特”与“数据分布本身在所选表示下固有多少不确定性”这两者的差值。**核心 idea：通过率失真理论的香农下界，将仅依赖 DP-SGD 采样率与噪声乘数的先验条件互信息上界，与在任意分析者选定表示 $\Psi$ 上经正交分块紧化和有限样本置信估计得到的源微分熵下界解耦组合，直接导出针对任意（含先验利用型）重构规则的期望失真下界。**

## 方法详解

### 整体框架
整个框架在知情攻击者（informed adversary）威胁模型下工作：攻击者知道网络架构、训练算法与超参数、数据总体分布 $P_x$ 以及除目标 $x_i$ 外的全部训练记录 $X^{-i}$，并观测完整带噪参数轨迹 $\theta_{0:T}$，可使用任意（含随机化与有偏）重构规则 $\hat{z}_i^\Psi = g(\theta_{0:T}, X^{-i})$。框架完全解耦为机制侧与源侧两条支路：机制侧由先验泄露记账器在训练前直接从 DP-SGD 调度 $(q_t,\sigma_t)_{t=1}^T$ 算出单样本条件互信息上界 $\gamma$；源侧先在分析者选定的隐私敏感表示 $\Psi$（如恒等像素映射或冻结 LPIPS 特征）上引入可精确扣除的高斯抖动以定义微分熵，再在独立校准集 $D_\perp$ 上构造正交分块旋转并估计参考方差 $\mathrm{tr}\,\hat{\Sigma}_\Psi$，随后在估计集 $D_{\mathrm{est}}$ 上给出覆盖候选网格的有限样本表示熵下置信界 $\bar{h}_{\mathrm{LB}}(k)$；最后通过带抖动的表示空间率失真下界并在网格上取最大值，输出相对于最优纯先验猜测（即先验均值）的重构误差比值下界 $\rho_\Psi^\star$（$\rho_\Psi^\star=1$ 表示训练未泄露任何优于先验的信息，越大越安全）。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["DP-SGD 调度 (q_t, σ_t)<br/>与隐私敏感表示 Ψ"] --> B["先验泄露记账器<br/>主导对 KL 求和得泄露上界 γ"]
    A --> C["正交分块紧化<br/>D_⊥ 构造 Hadamard-特征基旋转 U"]
    C --> D["有限样本表示熵下置信界<br/>D_est 插件估计 + 双重置信余量"]
    B --> E["带抖动的表示空间率失真下界<br/>香农下界扣除抖动并网格寻优"]
    D --> E
    E --> F["期望重构误差比值下界 ρ*_Ψ<br/>(像素空间 / LPIPS 感知空间)"]
```

### 关键设计

**1. 先验泄露记账器：训练前仅凭采样率与噪声乘数界定 DP-SGD 轨迹泄露**

要约束知情攻击者从整条参数轨迹 $\theta_{0:T}$ 中获取的信息量，需要给出单样本条件互信息 $\gamma_i := I(x_i; \theta_{0:T} \mid X^{-i})$ 的严格上界，且不能依赖具体模型参数量、梯度分布或训练后的实测结果。作者利用互信息链式法则把整条轨迹的泄露精确拆为每一步的增量，在给定历史轨迹、其余样本与其余批索引的条件下，泊松子采样 DP-SGD 的单步更新可等价归约到一个伯努利门控的高斯信道。

通过互信息的黄金公式并取“目标样本未参与”的纯噪声分布为参考，每步互信息被上界为单样本裁剪梯度下的最坏情况 KL 散度；进一步借助泊松子采样高斯机制的一维主导对（Mironov et al., 2019），这一高维最坏散度被精确压回一维标量积分：

$$\gamma \le \frac{1}{\ln 2}\sum_{t=1}^{T} D_{\mathrm{KL}}\!\left((1-q_t)\mathcal{N}(0,\sigma_t^2)+q_t\mathcal{N}(1,\sigma_t^2)\;\Big\|\;\mathcal{N}(0,\sigma_t^2)\right)$$

其中每步代价正是 PRV 记账器中隐私损失随机变量的期望，仅由 $(q_t,\sigma_t)$ 决定，与裁剪范数 $C$、网络架构和参数维度无关，不仅可在训练前通过一维数值积分快速算出，还天然支持跨多次训练运行（如超参搜索）直接线性累加。

**2. 正交分块紧化：用 Hadamard-特征基旋转破解高维熵估计难题**

直接对数万维的图像像素或 LPIPS 特征应用率失真下界存在双重障碍：一方面高维非高斯源的全局微分熵几乎无法从有限样本准确估计，另一方面不同坐标方差极不均衡会导致香农下界严重松弛。为此，作者对表示向量施加一个正交变换 $U \in \mathbb{R}^{m\times m}$，并将旋转后的 $m$ 维向量均分为 $N_k = m/k$ 个互不相交的 $k$ 维正交块 $\Pi_b = \sqrt{N_k} P_b U$。由于正交变换保持欧氏范数不变，全局期望平方重构误差严格等于所有块误差的均值，因此可在每个低维 $k$ 维块上分别套用率失真下界再通过 Jensen 不等式合并为块平均熵 $\bar{h}_U(k)$ 的函数。

旋转矩阵的具体构造为 $U = m^{-1/2} H_m V^\top$，其中 $V$ 是在独立校准集 $D_\perp$ 上估计的协方差特征基，$H_m$ 为 Hadamard 矩阵（以小矩阵 Kronecker 积存储避免稠密乘法；当样本不足或用于 LPIPS 时可用固定随机符号翻转对角阵 $D$ 替代 $V^\top$ 实现无数据旋转）。先去相关再等权混合的设计让每个输出块都拥有相同的方差 $\mathrm{tr}\,\Sigma_\Psi$，并把高维投影推向近似高斯分布（香农下界在高斯源上取等），从而在任意块大小 $k$ 下同时最大化块平均熵。块大小 $k$ 体现核心权衡：减小 $k$ 通常提高每维可认证熵，但每个块都要支付完整的泄露惩罚 $\gamma/k$；增大 $k$ 则摊薄泄露惩罚但降低每维熵。因此框架在预设网格 $\mathcal{G}$ 上联合优化 $(k, \nu_\Psi^2)$。

**3. 有限样本表示熵下置信界：利用向下偏置插件估计量给出高置信度保守界**

率失真下界关于源微分熵单调递增，因此只要拿到块平均熵 $\bar{h}_U(k)$ 的高置信度下界，就能得到严格保守的重构保证。现有近邻熵估计量存在未知方向的密度相关偏差，而平滑熵的常规双侧有限样本界必须控制估计偏差，会产生随维度指数爆炸的因子，在常见数据集规模下完全退化。

作者选用 Goldfeld et al. (2020) 的高斯混合插件估计量 $\hat{h}_n$（即经验样本与高斯抖动卷积后的混合分布熵），巧妙利用了它在任意有限样本量下都具有确定性向下偏置（$\mathbb{E}[\hat{h}_n] \le \bar{h}_U(k)$）这一性质——偏差天然落在保守方向，无需任何额外余量。余下的随机波动被拆为两项：样本波动通过证明单样本替换的有界差分常数严格为二元熵 $H_b(1/n)$（与维度 $k$ 和块数 $N_k$ 无关），用 McDiarmid 不等式给出 $\tilde{O}(n^{-1/2})$ 级别的采样余量 $t_{\mathrm{MD}}$；用于计算插件熵的蒙特卡洛积分误差则利用已知条件方差通过 Cantelli 不等式给出余量 $t_{\mathrm{MC}}$。对预设候选网格 $\mathcal{G}$ 做联合界（union bound）后，即可在观测数据后合法挑选最优 $(k,\nu^2)$ 而不破坏 $1-\alpha$ 置信覆盖，同时保持校准集 $D_\perp$（用于估计 $U$ 与 $\mathrm{tr}\,\hat{\Sigma}_\Psi$）与估计集 $D_{\mathrm{est}}$ 严格互斥。

**4. 带抖动的表示空间率失真下界：把信息泄露转化为任意表示下的重构误差下界**

香农下界要求连续源的微分熵，但数字图像属于有限精度离散空间。作者在分析内部为选定表示 $z_i^\Psi = \Psi(x_i)$ 加上独立同分布的零均值高斯抖动 $W_i \sim \mathcal{N}(0, s^2 I)$ 得到 $\tilde{z}_i^\Psi$：这一抖动绝不施加于训练数据、也不被攻击者观测，仅作为分析桥梁使微分熵有限且良定义。由于马尔可夫链 $\tilde{z}_i^\Psi \to x_i \to \hat{z}_i^\Psi$ 与数据处理不等式保证了 $I(\tilde{z}_i^\Psi; \hat{z}_i^\Psi) \le \gamma_i$，对抖动表示套用失真率函数的香农下界后，再因抖动与重构残差独立且零均值，其带来的平方误差 $k s^2$ 可从下界中精确扣除。

为便于跨数据集与跨表示比较，论文以“完全不看模型、仅靠总体分布的最优重构误差”即先验均值误差 $\mathrm{RMSE}_{\mathrm{prior}}(\Psi) = \sqrt{\mathrm{tr}\,\Sigma_\Psi}$ 进行归一化，定义重构比值 $\rho_\Psi(g) := \sqrt{\mathbb{E}\|z_i^\Psi - \hat{z}_i^\Psi\|^2} / \mathrm{RMSE}_{\mathrm{prior}}(\Psi)$。结合分块下置信熵 $\bar{h}_{\mathrm{LB}}(k)$ 与网格最大化，最终给出面向任意重构规则的有限样本下界：

$$\rho_\Psi(g) \ge \max_{(k,\nu^2)\in\mathcal{G}} \left(\frac{k}{2\pi e\,\mathrm{tr}\,\hat{\Sigma}_\Psi}\,2^{2(\bar{h}_{\mathrm{LB}}(k)-\gamma)/k} - \nu^2\right)_+^{1/2}$$

其中 $\nu^2 = ks^2/\mathrm{tr}\,\hat{\Sigma}_\Psi$ 为归一化抖动代价。当 $\Psi = \mathrm{id}$ 时得到像素空间下界 $\rho_{\mathrm{px}}^\star$；当 $\Psi = \Psi_{\mathrm{LPIPS}}$（拼接并加权归一化后的冻结 AlexNet LPIPS 特征，使欧氏平方距离恰好等于 LPIPS 距离）时，即得到首个直接以 LPIPS 衡量的感知重构下界 $\rho_{\Psi_{\mathrm{LPIPS}}}^\star$，且切换表示完全无需重算泄露 $\gamma$。

## 实验关键数据

### 主实验
实验在 MNIST（$d=784$）、CIFAR-10（$d=3{,}072$）、CelebA（$d=12{,}288$）和 ImageNette（$d=49{,}152$）四个图像数据集上展开，使用泊松子采样 DP-SGD（期望批大小 1024、100 epoch、$C=1$、$\delta = n_{\mathrm{train}}^{-1.1}$、3 组随机种子平均，采用 GroupNorm、4 倍数据增强复用与 EMA 权重平均），将训练前可算出的 95% 置信度重构下界（像素与 LPIPS）与实际测试准确率对照（ImageNette 因源自 LPIPS 训练集 ImageNet 而未评 LPIPS）：

| $\varepsilon$ | MNIST acc / $\rho_{\mathrm{px}}^\star$ / $\rho_{\mathrm{LPIPS}}^\star$ | CIFAR-10 acc / $\rho_{\mathrm{px}}^\star$ / $\rho_{\mathrm{LPIPS}}^\star$ | CelebA acc / $\rho_{\mathrm{px}}^\star$ / $\rho_{\mathrm{LPIPS}}^\star$ | ImageNette acc / $\rho_{\mathrm{px}}^\star$ |
|---------------|-----------------------------------------------------------------------|--------------------------------------------------------------------------|------------------------------------------------------------------------|---------------------------------------------|
| 1 | 0.313 / 0.907 / 0.908 | 0.187 / 0.887 / 0.952 | 0.923 / 0.888 / 0.944 | 0.122 / 0.865 |
| 2 | 0.865 / 0.892 / 0.886 | 0.373 / 0.867 / 0.940 | 0.946 / 0.861 / 0.931 | 0.239 / 0.845 |
| 4 | 0.953 / 0.845 / 0.831 | 0.564 / 0.815 / 0.901 | 0.954 / 0.805 / 0.892 | 0.440 / 0.795 |
| 8 | 0.970 / 0.754 / 0.726 | 0.655 / 0.711 / 0.822 | 0.957 / 0.696 / 0.801 | 0.603 / 0.683 |
| 16 | 0.971 / 0.556 / 0.536 | 0.703 / 0.523 / 0.612 | 0.961 / 0.513 / 0.588 | 0.662 / 0.445 |
| 32 | 0.972 / 0.131 / 0.169 | 0.739 / 0.131 / 0.188 | 0.967 / 0.131 / 0.174 | 0.702 / 0.000 |
| 64 | 0.976 / 0.000 / 0.000 | 0.765 / 0.000 / 0.000 | 0.963 / 0.000 / 0.000 | 0.723 / 0.000 |
| 无隐私基线 | 0.989 / — / — | 0.905 / — / — | 0.971 / — / — | 0.779 / — |

### 消融实验
为诊断下界与实际强重构攻击之间差距的来源，作者在固定泄露比特 $R=\gamma$ 下构建了重构最优的矢量量化码本机制（输出最近码字索引），并在 MNIST 与 CelebA 上评估分解链 $\rho^\star \le \rho_{\mathrm{blk}} \le \rho_{\mathrm{cb}} \le \rho_{\mathrm{dpsgd}}$（其中 $\rho_{\mathrm{blk}}$ 按每块实际收到的泄露 $\gamma_b$ 计费，$\rho_{\mathrm{cb}}$ 为码本最优解码误差，$\rho_{\mathrm{dpsgd}}$ 为对单层线性模型施加 Hayes et al. (2023) 先验感知后验均值攻击在 100 个留出目标上的误差）：

| 配置（数据集 / 表示 / 泄露比特） | 下界 $\rho^\star$ | 分块实扣界 $\rho_{\mathrm{blk}}$ | 码本攻击 $\rho_{\mathrm{cb}}$ | 扣费差距 $\rho_{\mathrm{blk}}-\rho^\star$ | 率失真残余 $\rho_{\mathrm{cb}}-\rho_{\mathrm{blk}}$ | DP-SGD 攻击（$q=1$ / $q=0.02,T=100$） |
|----------------------------------|-------------------|----------------------------------|-------------------------------|-------------------------------------------|-----------------------------------------------------|---------------------------------------|
| CelebA / 像素 / $R=1$ | 0.760 | 0.858 | 0.862 | +0.098 | +0.004 | 0.920 / 0.970（于 $\gamma=0.72$） |
| CelebA / 像素 / $R=8$ | 0.374 | 0.641 | 0.651 | +0.267 | +0.010 | 0.768 / 0.840（于 $\gamma=8.01$） |
| CelebA / LPIPS / $R=1$ | 0.851 | 0.962 | 0.980 | +0.112 | +0.017 | 0.983 / 0.991（于 $\gamma=0.72$） |
| CelebA / LPIPS / $R=7$ | 0.506 | 0.839 | 0.862 | +0.333 | +0.023 | 0.911 / 0.975（于 $\gamma=8.01$） |
| MNIST / 像素 / $R=8$ | 0.397 | 0.658 | 0.691 | +0.261 | +0.032 | 0.848 / 0.921（于 $\gamma=8.01$） |
| MNIST / LPIPS / $R=7$ | 0.446 | 0.657 | 0.678 | +0.211 | +0.021 | 0.845 / 0.926（于 $\gamma=8.01$） |

### 关键发现
- **在“弱隐私”区间仍具非平凡保护**：在 $\varepsilon=8$ 时，四个数据集的像素下界 $\rho_{\mathrm{px}}^\star$ 均维持在 $0.68\text{--}0.75$；在 CelebA 上即便放宽到 $\varepsilon=16$，测试准确率已达 $96.1\pm 0.3\%$（仅比无隐私基线低 1 个百分点），像素下界仍高达 $0.513$，LPIPS 感知下界更达 $0.588$，且在 $\varepsilon=32$ 时三个人脸/自然图像/手写体数据集依然有非零下界（$0.131\text{--}0.188$）。
- **松弛的主因被精确定位**：误差分解链显示，从 $\rho^\star$ 到 $\rho_{\mathrm{blk}}$ 的差距高达 $0.10\text{--}0.33$，说明最主要的可识别松弛源于“给每个正交块都重复扣除完整泄露 $\gamma$”；一旦改按每块实际泄露 $\gamma_b$ 计费，$\rho_{\mathrm{blk}}$ 与最优码本攻击 $\rho_{\mathrm{cb}}$ 之间差距至多仅 $0.03$，表明香农下界本身对图像源已经接近紧致。
- **机制与置信余量各自的影响**：码本攻击到 DP-SGD 攻击的剩余差距反映了“比特质量”差异——码本把每个比特都花在降低失真上，而 DP-SGD 的带噪裁剪梯度将比特分散在所有方向；此外，在同等 $\gamma$ 下，泊松子采样（$q=0.02, T=100$）因隐藏目标参与时刻，相比单步全批（$q=1$）使攻击误差进一步升高最多 $0.08$。采样与蒙特卡洛置信余量带来的代价相对温和（在 $\varepsilon=8,16$ 时仅使 $\rho^\star$ 降低 $0.01\text{--}0.035$）。
- **均值保证与个体波动**：所有攻击的平均误差均严格高于理论下界，但单个目标样本可低于下界（例如在 $\gamma \le 0.72$ 比特时有 $9\%\text{--}40\%$ 的个体样本低于下界，在 $8.01$ 比特时降至至多 $3\%$），这与理论控制“总体期望失真”而非最坏个体样本的定义一致。

## 亮点与洞察
- **机制侧与源侧彻底解耦的模块化架构**：将训练泄露（仅依赖 DP-SGD 调度，与架构、维度和表示 $\Psi$ 无关）与数据不确定性（仅依赖参考样本与 $\Psi$）拆开，使得同一份 DP-SGD 调度可以“一次记账、多表示复用”，既可事前反推满足目标重构下界所需的噪声乘数 $\sigma$，也可事后审计已公开发表训练配置的隐私防护水平。
- **“向上取下界”的向下偏置插件熵估计**：不同于常见统计估计拼命消偏的思路，作者敏锐抓住 Goldfeld 插件估计量在任意有限样本下天然向下偏置的特性，把原本令人头疼的偏差转化为免费的安全余量，再配合与维度无关的 $H_b(1/n)$ 有界差分常量，绕开了高维平滑熵双侧置信界指数爆炸的死结。
- **分析内部抖动与 Hadamard 均匀化设计**：只在理论推导中加高斯抖动并最终精确扣除 $ks^2$，避免像既有 van Trees 路线那样污染真实训练输入；同时用特征基加 Hadamard 旋转把各向异性的图像方差均摊到每个低维块并趋近高斯分布，这一“正交均匀化 + 低维分块下界”思路可直接迁移到音频、表格或模型隐层表征的隐私下界估计中。

## 局限与展望
- **期望意义下的保护无法覆盖离群个体**：下界约束的是源分布 $P_x$ 上的期望失真，并不能排除特定离群样本或少数子群体被更精确地重构；同时，完整轨迹观测假设对仅发布最终权重 $\theta_T$ 的部署场景过于保守。
- **重复扣费与数据假设限制**：当前对每个 $k$ 维块都扣除完整泄露 $\gamma$，导致 $0.10\text{--}0.33$ 的主要松弛，且插件估计量本身受限于 $\log_2 n$ 的信息上限，限制了更高维度块或极大泄露下的紧致度；此外，i.i.d. 假设排除了跨样本预处理（如在训练集上计算全局均值/白化或 BatchNorm），并且主实验沿用惯例未将超参搜索的泄露计入最终 $\gamma$。
- **可行的演进方向**：未来可结合“仅最终迭代泄露”（如隐私放大或混洗/迭代隐藏）或利用具体架构的梯度结构以换取更紧的特定模型下界，也可将源熵与泄露同时条件化在辅助信息上，拓展至含额外背景知识的攻击者或群体级重构保证。

## 相关工作与启发
- **vs ReRo 概率型重构界（Balle et al., 2022；Hayes et al., 2023；Kaissis et al., 2023）**：后者通过 DP 吹胀函数或 $f$-DP 权衡函数界定“误差落入阈值 $\eta$ 内（或精确命中）的概率”，且通常假设解析均匀先验或无有限样本覆盖的先验估计；本文改用期望失真比值，天然刻画图像等连续数据的部分重构风险，并用有限样本置信界从数据本身控制源先验，但代价是不直接给出单个高危样本的尾部成功概率界。
- **vs Fisher 信息 / Cramér–Rao 与 van Trees 期望误差界（Guo et al., 2022；Chaudhuri et al., 2024；Maeng et al., 2023）**：Guo et al. 与 Chaudhuri et al. 的可部署界限依赖无偏重构器假设，会排除利用数据先验的攻击并在实验中出现先验均值轻松优于“完美隐私线”的现象；Maeng et al. 的 van Trees 界虽引入样本先验，却只提供可能被攻击击穿的点估计且需扰动输入。本文通过率失真理论涵盖任意有偏与随机重构器，且以先验均值归一化确保下界永不超过 1、以有限样本置信界保证保守有效。
- **vs 信息论联邦防御与 PAC Privacy（Tan et al., 2024；Xiao & Devadas, 2023）**：Tan et al. 同样联系熵幂不等式但仅用作联邦学习防御正则动机，未估计高维源熵也未给出重构下界；Xiao & Devadas 依赖事后模拟机制计算数据集级互信息，而本文在训练前即可解析/数值算出单样本留一条件互信息并直接对接高维感知失真。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将先验 DP-SGD 互信息记账、正交分块与有限样本向下偏置插件熵估计融合成模块化率失真框架，并给出首个 LPIPS 感知重构下界。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖四个不同分辨率图像数据集的隐私-效用谱、强先验攻击验证及极具洞察力的码本松弛分解，唯一小缺憾是未在更复杂的生成式扩散先验攻击上测试。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导严谨清晰，数据切分规范（Appendix F）与符号约定交代得极为透明，直指核心松弛来源。
- 价值: ⭐⭐⭐⭐⭐ 为隐私计算实践者提供了训练前即可校准噪声、解释大 $\varepsilon$ 下实际图像防护能力的实用工具，且方法模块具有很强的可扩展性。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] A Unified Framework for Adversary-Aware Differential Privacy Bounds](../../NeurIPS2026/llm_safety/a_unified_framework_for_adversary-aware_differential_privacy_bounds.md)
- [\[NeurIPS 2025\] Bits Leaked per Query: Information-Theoretic Bounds on Adversarial Attacks Against LLMs](../../NeurIPS2025/llm_safety/bits_leaked_per_query_information-theoretic_bounds_on_adversarial_attacks_agains.md)
- [\[ICLR 2027\] What Your Posts Reveal: A Benchmark and Agentic Framework for User-Level Privacy Leakage on Social Media](what_your_posts_reveal_a_benchmark_and_agentic_framework_for_user-level_privacy_.md)
- [\[ICLR 2027\] Shift-Aware Score Transport for Privacy Auditing Without Retraining](shift-aware_score_transport_for_privacy_auditing_without_retraining.md)
- [\[ICLR 2027\] PrivacyAlign: Contextual Privacy Alignment for LLM Agents](privacyalign_contextual_privacy_alignment_for_llm_agents.md)

</div>

<!-- RELATED:END -->
