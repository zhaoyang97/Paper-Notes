---
title: >-
  [论文解读] Livin' on a Prior: Likelihood Score Approximation for Inverse Problems
description: >-
  [ICLR 2027][图像恢复][逆问题] 本文提出 Likelihood Score Approximation (LSA)，在冻结预训练无条件生成先验的前提下，仅用少量真实配对样本或先验自生成样本学习一个独立轻量的似然分数近似网络，在语音与图像逆问题上以低至数十分之一的函数评估次数超越主流后验采样与低数据适配方法，并支持训练后免重训的先验热替换。
tags:
  - "ICLR 2027"
  - "图像恢复"
  - "逆问题"
  - "似然分数近似"
  - "扩散模型"
  - "随机插值"
  - "图像与语音恢复"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_restoration/livin_on_a_prior_likelihood_score_approximation_for_inverse_problems/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_restoration/livin_on_a_prior_likelihood_score_approximation_for_inverse_problems/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Livin' on a Prior: Likelihood Score Approximation for Inverse Problems

**会议**: ICLR 2027  
**arXiv**: [2609.34446](https://arxiv.org/abs/2609.34446)  
**OpenReview**: [https://openreview.net/forum?id=PojV5P2w7y](https://openreview.net/forum?id=PojV5P2w7y)  
**领域**: 图像恢复  
**关键词**: 逆问题, 似然分数近似, 扩散模型, 随机插值, 图像与语音恢复  
**网页版**: [https://papernotes.org/ICLR2027/image_restoration/livin_on_a_prior_likelihood_score_approximation_for_inverse_problems/](https://papernotes.org/ICLR2027/image_restoration/livin_on_a_prior_likelihood_score_approximation_for_inverse_problems/)  

## 一句话总结
本文提出 Likelihood Score Approximation (LSA)，在冻结预训练无条件生成先验的前提下，仅用少量真实配对样本或先验自生成样本学习一个独立轻量的似然分数近似网络，在语音与图像逆问题上以低至数十分之一的函数评估次数超越主流后验采样与低数据适配方法，并支持训练后免重训的先验热替换。

## 研究背景与动机
图像超分辨率、去模糊、修复、高动态范围重建以及语音增强、带宽扩展和 STFT 相位恢复等任务，本质上都属于逆问题：从经退化算子与加性噪声破坏的观测 $y = \mathcal{A}(x_0) + \eta$ 中恢复干净信号 $x_0$。在贝叶斯视角下，后验分布 $p(x_0 \mid y) \propto p(y \mid x_0) p(x_0)$ 天然拆分为可复用的干净数据先验与任务相关的观测似然。近年来基于扩散模型和流匹配的求解方法分化为两条路线：一类（如 DPS、DAPS、RED-diff、RePS）在已知精确退化算子 $\mathcal{A}$ 时，将无条件生成先验与观测模型在推理阶段结合做后验采样，虽然无需配对训练数据，但每步往往要对退化算子和去噪网络反向传播，动辄消耗上千次网络评估（NFE），且无法处理未知退化；另一类（如 ControlNet、LoRA 或端到端条件扩散）直接从配对数据学习条件生成，却在退化未知且配对样本极度稀缺时容易过拟合，或者将观测分支与先验权重、中间特征深度耦合，一旦更换或升级先验就必须重新训练。

这一现状背后的核心矛盾在于：现实中的逆问题横跨「退化未知、只有极少配对样本」与「退化已知、希望零真实配对且高效推理」两种场景，但现有方法要么把观测约束完全推到昂贵的推理期反传中，要么在训练期直接改写或耦合先验内部特征，没能真正兑现贝叶斯分解所承诺的模块化——即让干净数据先验保持只读复用，把全部任务特异性都隔离进一个轻量的似然项里。

本文沿着高斯随机插值（stochastic interpolant）框架切入，指出无论是分数（score）坐标还是速度（velocity）坐标，后验向量场与先验向量场之差都严格正比于插值时刻的似然分数 $\nabla_x \log p_t(y \mid x)$。**核心 idea：彻底冻结预训练无条件先验，仅通过加性残差回归训练一个仅以 $(x, y, t)$ 为输入的独立似然分数近似网络 LSA——退化未知时用极少真实配对（如 1 分钟语音或 25–128 张图像）学习，退化已知时直接用先验自生成样本配合已知算子学习，从而在统一框架下兼顾极低数据效率、极低推理 NFE 与训练后先验热替换。**

## 方法详解

### 整体框架
LSA 建立在单边高斯随机插值路径 $X_t = \alpha_t X_0 + \sigma_t \epsilon$ 之上，把无条件先验与观测条件后验统一到同一套概率路径中。整个流程分为数据准备、解耦残差训练和可控后验采样三个阶段：首先根据退化算子是否已知构造配对数据；接着冻结预训练无条件先验，用止梯度残差回归训练一个不共享任何权重或中间特征的轻量 LSA 网络，使其输出补齐先验场与后验场之差；推理阶段按需替换同路径兼容的先验，并结合时间相关引导缩放与单步重启精修，通过确定性 ODE 或随机 SDE 积分输出恢复信号 $\hat{x}_0$。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["观测问题与冻结先验<br/>未知退化少样本 / 已知算子 A"] --> B["双源配对数据构造<br/>少量真配对或先验自生成 (X0, Y)"]
    B --> C["解耦加性似然分数近似<br/>冻结先验 f_theta + 独立网络 l_psi 残差回归"]
    C -->|推理期按需升级或跨域适配| D["训练后先验热替换<br/>免重训替换同路径兼容先验"]
    C -->|沿用原冻结先验| E["引导缩放与重启后验采样<br/>ODE/SDE + 引导权重 zeta_t + 重启精修"]
    D --> E
    E --> F["恢复后的干净信号 x_hat_0"]
```

### 关键设计

**1. 双源配对数据构造：统一未知退化少样本与已知算子零真样本场景**

现有方法通常把「有配对数据」和「有已知算子」割裂成两套完全不同的算法。LSA 将两者统一为同一种配对数据接口 $(X_0, Y) \sim \pi_{\mathrm{pair}}$：当退化过程未知时，直接固定使用极小规模的真实配对集（例如 EARS 上仅 1 分钟或 10 分钟语音，约占训练集 $0.16\%$ 与 $1.6\%$；ImageNet-256 上仅 128 对图像，约占训练集 $0.01\%$；ImageNet-512 上低至 25 对图像），在训练 epoch 内重复采样并辅以二面角对称增强（$90^\circ$ 旋转与水平翻转），全程不接触退化算子。

当退化算子 $\mathcal{A}$ 已知且希望避免任何真实配对数据时，LSA 转入自生成（self-generated）模式：每个训练 epoch 从冻结先验中采样 128 个干净样本加入不断增长的样本池，再实时通过已知算子 $\mathcal{A}$ 合成对应观测。这样相当于把昂贵的算子反传从每次测试采样中「摊销」到一次性的离线似然学习里，测试阶段只需几十步前向积分，无需再对算子求导。

**2. 解耦加性似然分数近似：任意坐标与冻结先验零耦合对接**

传统条件适配（ControlNet、LoRA）需要向先验内部注入特征或改写注意力投影，而 DEFT 等残差方法仍依赖先验的 Tweedie 去噪输出或算子梯度作为额外输入特征，导致似然网络与特定先验或算子强绑定。本文利用高斯路径下分数与速度之间的解析线性关系，证明后验场与先验场在分数、速度乃至数据预测坐标下都只相差一个已知时间系数缩放后的插值时刻似然分数：

$$s_{\mathrm{post}}(x,y,t) - s_{\mathrm{prior}}(x,t) = \ell_t(x,y), \qquad v_{\mathrm{post}}(x,y,t) - v_{\mathrm{prior}}(x,t) = \kappa_t \ell_t(x,y)$$

其中 $\kappa_t = \sigma_t(\dot{\alpha}_t \sigma_t - \alpha_t \dot{\sigma}_t)/\alpha_t$，在数据预测坐标下缩放系数则为 $\sigma_t^2/\alpha_t$。因此，先验无论原本是分数模型（如 NCSN++）还是流匹配速度模型（如 PixelDiT），都可以先通过解析公式转换到 LSA 选定的目标坐标 $f \in \{s, v\}$，再与独立的 LSA 网络直接相加构造后验场估计 $\widehat{f}_{\theta,\psi}(x, y, t) = f_\theta(x, t) + \widehat{\ell}_\psi^f(x, y, t)$。LSA 仅接收 $(x, y, t)$，与先验不共享任何参数或中间特征；在图像任务上，仅需 1M–2.16M 参数的轻量 NCSN++ 即可驱动 797M 参数的冻结 PixelDiT-XL，极大降低了少样本场景下的过拟合风险。

**3. 训练后先验热替换：零重训实现模型升级与跨域泛化**

从总体最优解分析可知，在冻结先验 $f_\theta$ 下，LSA 学到的理论最优输出 $\widehat{\ell}^{f*} = \ell_t^f(x,y) + \bigl(f_{\mathrm{prior}}(x,t) - f_\theta(x,t)\bigr)$ 等于真实似然分数加上先验自身的近似误差补偿。由于先验与 LSA 之间不存在特征层面的接口依赖，只要新先验采用相同的插值调度 $(\alpha_t, \sigma_t)$，推理时就可以直接把原冻结先验替换为训练数据更广、领域更匹配甚至不同网络架构的新先验，而保持 LSA 权重完全不动。

虽然先验近似误差项 $\Delta_\theta^f$ 在替换后不再严格匹配原训练先验，但实验表明只要似然项占主导，这种热替换就能在零额外训练成本下显著缓解跨域性能退化——例如在 VoiceBank-DEMAND 跨域语音增强中，将 EARS 先验替换为 Urgent 或 VoiceBank 先验后，PESQ 和 FAD 均明显改善；甚至把 NCSN++ 先验直接换成同数据训练的 ADM 架构先验也能保持相当性能。

**4. 引导缩放与重启后验采样：低 NFE 下平衡保真度与感知质量**

获得加性后验场后，只需利用分数与速度的解析转换即可同时支持确定性概率流 ODE 采样与随机插值 SDE 采样（扩散系数 $w_t = \rho w_t^{\mathrm{KL}}$，$\rho=0$ 退化为 ODE）。为了在极低评估步数下进一步提升恢复质量，本文在推理期引入两项无需重训的精修机制：其一是类似无分类器引导的线性时间相关权重 $\zeta_t = (1-t)\zeta_0 + t\zeta_1$，在采样轨迹不同阶段动态调节 LSA 相对先验的贡献 $\widehat{f}_\zeta = f_\theta + \zeta_t \widehat{\ell}_\psi^f$；其二是单步重启精修（restart refinement），先积分得到初步恢复结果 $\widehat{X}_0$，再沿同一高斯路径加噪回跳到中间时刻 $\tau$ 并采样新噪声，从 $X_\tau = \alpha_\tau \widehat{X}_0 + \sigma_\tau \epsilon$ 出发在同一观测 $y$ 条件下二次积分至数据端。所有重启步数均计入总 NFE，通过验证集 HyperOpt 自动搜索步数、$(\zeta_0, \zeta_1)$ 与 $\tau$。

### 损失函数 / 训练策略

固定冻结先验的梯度，对随机采样的配对 $(X_0, Y)$、高斯噪声 $\epsilon$ 和插值时刻 $t \sim \mathcal{U}(t_{\mathrm{eps}}, 1-t_{\mathrm{eps}})$，LSA 通过时间加权均方残差回归进行训练：

$$\mathcal{L}_{\mathrm{LSA}}^{f}(\psi) = \mathbb{E}_{(X_0, Y), t, \epsilon}\!\left[\lambda_f(t)\left\|\operatorname{sg}\!\left[f_\theta(X_t, t)\right] + \widehat{\ell}_\psi^f(X_t, Y, t) - T_t^f\right\|_2^2\right]$$

其中 $T_t^s = -\epsilon/\sigma_t$、$T_t^v = \dot{X}_t$（数据预测下 $T_t^d = X_0$）。作者证明，在相容表示 $\widehat{\ell}_\psi^v = \kappa_t \widehat{\ell}_\psi^s$ 下，速度损失与分数损失在任意时刻仅相差因子 $\kappa_t^2$，选取 $\lambda_s(t) = \kappa_t^2 \lambda_v(t)$ 即完全等价。全部实验统一采用线性高斯路径 $\alpha_t = 1-t, \sigma_t = ct$（图像 $c=1$，语音复数 STFT 经幅值压缩 $\alpha=0.5, \beta=0.15$ 后取 $c=0.5$）。优化使用 Adam，批大小 64，学习率在 150 个 epoch 内从 $2\times 10^{-4}$ 阶梯衰减至 $2.5\times 10^{-5}$，直接采用最终 checkpoint 而不按验证指标早停。

## 实验关键数据

### 主实验

在 ImageNet-256 的 DAPS 基准（100 张测试图，观测噪声 $\sigma_y=0.05$，已知算子自生成设定）上，LSA 与主流后验采样方法及 ControlNet 的对比如下（均不使用真实配对数据，NFE 已包含重启精修步数）：

| 任务 | 方法 | NFE ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ |
|------|------|-------|--------|--------|---------|-------|
| $4\times$ 超分辨率 | DMAP | ~300 | 25.39 | .661 | .229 | 74.65 |
| $4\times$ 超分辨率 | DAPS | 1k | **25.89** | .694 | .276 | 83.57 |
| $4\times$ 超分辨率 | ControlNet | 26 | 25.06 | .675 | .237 | 92.15 |
| $4\times$ 超分辨率 | LSA (本文) | **23** | 25.57 | **.700** | **.215** | **70.38** |
| 高斯去模糊 | DAPS | 1k | **26.15** | .684 | .253 | 75.68 |
| 高斯去模糊 | ControlNet | 26 | 25.08 | .668 | .242 | 99.82 |
| 高斯去模糊 | LSA (本文) | **21** | 25.39 | **.690** | **.212** | **69.34** |
| 运动去模糊 | RePS | 1k | **28.95** | .801 | .169 | 53.15 |
| 运动去模糊 | DAPS† | 1k | – | .769 | .175 | 47.09 |
| 运动去模糊 | LSA (本文) | **42** | 28.18 | **.802** | **.130** | **32.45** |
| 非线性去模糊 | RED-diff | 1k | **30.07** | .754 | .211 | 51.22 |
| 非线性去模糊 | DAPS | 4k | 27.73 | .724 | .169 | 59.87 |
| 非线性去模糊 | LSA (本文) | **18** | 27.10 | **.789** | **.148** | **41.78** |
| 方框修复 | MAS | – | 21.15 | **.817** | .168 | 95.96 |
| 方框修复 | DAPS | 1k | **21.43** | .725 | .214 | 109.85 |
| 方框修复 | LSA (本文) | **34** | 20.42 | .782 | **.161** | **92.43** |
| 随机修复 | RePS | 1k | **28.97** | .829 | .115 | 27.52 |
| 随机修复 | LSA (本文) | **12** | 28.75 | **.847** | **.113** | **27.36** |
| 高动态范围 (HDR) | RePS | 4k | 26.37 | .843 | .157 | 37.23 |
| 高动态范围 (HDR) | DAPS | 4k | 26.30 | .717 | .175 | 64.19 |
| 高动态范围 (HDR) | LSA (本文) | **20** | **28.30** | **.871** | **.120** | **25.64** |

在极低数据真实配对场景下，LSA 同样在图像与语音两端全面领先。ImageNet-512 $8\times$ 超分辨率（CSE 基准）上，LSA 仅用 25 对图像和 12 NFE 就取得 FID 40.76（大幅优于 DPS+CSE 的 75.64 / 500 NFE），仅用 100 对图像（FID 36.48）即超越 DMAP+CSE 使用 1,000 对图像的结果（FID 36.64）；ImageNet-256 仅 128 对真实配对下，LSA 在 5 项任务上的 LPIPS 和 FID 均优于 ControlNet、LoRA 与 DEFT（如非线性去模糊 FID 52.21 vs LoRA 100.87 / ControlNet 119.78）。语音任务上，EARS 1 分钟配对语音增强中 LSA 取得 PESQ 1.63 / FAD 0.58（高于 ControlNet 1.48 / 0.74 与直接条件后验 1.44 / 1.95）；STFT 相位恢复自生成设定下达到 PESQ 4.55 / FAD 0.011，接近无损重建。

### 消融实验

下表汇总两项核心消融：（1）1 分钟 EARS 语音增强上的推理精修消融（固定同一训练好的 LSA 模型）；（2）ImageNet-256 128 对高斯去模糊上的参数化与骨干网络消融。

| 实验维度 | 配置 | NFE ↓ | 关键指标 1 | 关键指标 2 | 说明 |
|----------|------|-------|------------|------------|------|
| 推理精修 (1 min 语音) | 无重启, $\zeta=1$ | – | PESQ 1.36 | FAD 1.11 | 朴素 ODE 采样基线，nMOS 2.76 |
| 推理精修 (1 min 语音) | 重启, $\zeta=1$ | – | PESQ 1.47 | FAD 0.70 | 单步重启显著改善感知与分布质量 |
| 推理精修 (1 min 语音) | 重启, $\zeta=2$ | – | PESQ 1.51 | FAD 1.82 | 恒定高引导提升 SI-SDR (10.56) 但严重劣化 FAD |
| 推理精修 (1 min 语音) | 无重启, $\zeta: 3\to 0$ | – | PESQ **1.52** | FAD 1.29 | 时变衰减引导提升 PESQ 但缺少重启时 FAD 仍高 |
| 推理精修 (1 min 语音) | 重启, $\zeta: 3\to 0$ | – | PESQ 1.51 | FAD **0.35** | 两者协同取得最佳 nMOS (3.81) 与 FAD |
| 参数化 (IN256 去模糊) | Score (观测边际, $t_{\mathrm{start}}=.878$) | 41 | LPIPS .217 | FID 72.86 | 需避开 $t=1$ 奇点 |
| 参数化 (IN256 去模糊) | Velocity (高斯, $t_{\mathrm{start}}=.907$) | 49 | LPIPS .216 | FID 70.23 | 速度坐标表现最佳且支持 $t_{\mathrm{start}}=1.0$ |
| 参数化 (IN256 去模糊) | Data pred (观测边际, $t_{\mathrm{start}}=.819$) | 31 | LPIPS .229 | FID 75.72 | PSNR 略高 (25.10) 但感知指标偏弱 |
| 骨干网络 (IN256 去模糊) | PixelDiT LSA (0.98M, $t_{\mathrm{start}}=.840$) | **22** | LPIPS **.213** | FID **68.31** | 同参数量下比 NCSN++ (1.01M) 步数减半且质量更优 |

### 关键发现
- **引导缩放与重启精修缺一不可**：在 1 分钟语音增强消融中，单独把引导权重拉高到常数 2 虽然把 SI-SDR 推到 10.56，却因过度偏向观测而让 FAD 恶化至 1.82；采用高噪端强引导、低噪端退回纯先验的线性衰减 $\zeta: 3\to 0$ 并叠加单步重启后，FAD 骤降至 0.35，平均 nMOS 提升至 3.81。
- **先验热替换有效缓解跨域退化**：在 VoiceBank-DEMAND 跨域语音增强测试中，直接用 EARS 训练的 LSA 配 EARS 先验时 PESQ 仅 2.19、FAD 为 1.02；保持 LSA 不变，仅把先验换成 Urgent 或 VoiceBank 先验后，PESQ 均升至 2.32，FAD 分别降至 0.78 和 0.52，优于全量训练的直接条件模型（PESQ 2.23, FAD 0.89）。
- **跨参数化与轻度随机采样的稳健性**：速度、分数和数据预测三种坐标在 128 对图像去模糊上表现接近，其中速度坐标兼具无端点奇点与更优 FID 的优势；此外，在语音带宽扩展中引入轻度 SDE 随机性（$\rho \in [0.09, 0.18]$）相对确定性 ODE（$\rho=0$）能带来稳定增益。
- **极端低数据与算力权衡优势突出**：在所有图像任务上，LSA 仅需 12–42 NFE（相比 DAPS/RePS 的 1k–4k NFE 降低 1–2 个数量级），在感知指标（LPIPS、FID）和结构指标（SSIM）上全面占优，仅在部分任务（如非线性去模糊、运动去模糊）的像素级 PSNR 上略低于高 NFE 失真导向基线。

## 亮点与洞察
- **彻底解耦的「向量场级」条件接口**：LSA 不向先验注入任何中间激活，也不读取先验的去噪预测或算子梯度，仅在输出向量场层面做加法。这种极简设计一方面让 1M 级小网络足以驱动 800M 级大先验，在 $0.01\%$ 数据量下不崩塌；另一方面天然解锁了跨 checkpoint、跨数据集乃至跨架构（NCSN++ 换 ADM）的先验热替换。
- **将已知算子后验采样「摊销」为自生成残差学习**：当退化算子已知时，传统 DPS/DAPS 需要在每次推理时反复穿过算子反传，而 LSA 用先验自生成样本构造离线配对，把观测模型知识蒸馏进轻量似然网络里，测试时彻底告别算子求导，把 NFE 从数千压缩到几十步。
- **可迁移的模块化条件生成范式**：本文在分数/速度/数据预测三种坐标间建立的解析残差等价关系不仅适用于图像与语音恢复，也可直接迁移至医学成像重建、科学计算物理场反演或多条件组合生成——任何已有强无条件流/扩散先验、但观测配对昂贵或先验持续迭代的领域，都能通过冻结先验 + 独立似然残差头实现低成本复用。

## 局限与展望
- **任务专属训练开销**：在已知退化算子场景下，传统零样本后验采样（如 DAPS、RePS）拿到算子即可直接推理，而 LSA 仍需针对每个退化算子单独生成样本并训练一个似然网络，只有在需要批量高效推理或重复处理同一类退化时才能摊回训练成本。
- **先验热替换存在近似误差失配**：由总体最优解 $\widehat{\ell}^{f*} = \ell_t^f + \Delta_\theta^f$ 可见，LSA 隐式吸收了原冻结先验的误差项 $\Delta_\theta^f$；当新旧先验分布或质量差异过大时，误差补偿项不再匹配，可能导致恢复质量波动，且新先验必须严格遵循同一 $(\alpha_t, \sigma_t)$ 概率路径。
- **推理超参依赖验证集搜索**：当前方法依赖在留出验证集上执行 150 次 Ray Tune / HyperOpt 试验来联合寻找 NFE、$(\zeta_0, \zeta_1)$、$t_{\mathrm{start}}$ 和重启时刻 $\tau$；如何用自适应或免调参策略自动确定引导调度与重启时机，以及如何扩展到单一 LSA 网络联合处理多类未知/盲退化，是值得推进的方向。

## 相关工作与启发
- **vs DAPS / RePS / RED-diff（推理期后验采样）**: 这类方法利用已知退化算子在推理期构造似然引导并反传，无需针对任务训练，但推理代价高达 1k–4k NFE 且无法处理未知退化；LSA 通过少量真实配对或先验自生成离线学习似然场，将推理降至 12–42 NFE 且能处理未知退化，代价是每个任务需要一次轻量训练。
- **vs ControlNet / LoRA（低数据条件适配）**: ControlNet 复制半数先验块注入中间特征（125M 参数），LoRA 修改先验注意力权重，二者均与特定先验架构深度绑定且在极少样本下易过拟合；LSA 仅用 1M–2M 独立网络在输出场相加，不仅在 25–128 对样本上大幅领先，还能训练后自由更换先验。
- **vs DEFT / Supervised Guidance Training（残差 $h$-transform 学习）**: DEFT 同样用免模拟去噪目标学习后验-先验残差，但需要把先验的 Tweedie 预测、算子衍生特征甚至掩码作为输入，且仅限于分数扩散框架；LSA 仅输入 $(x, y, t)$，不依赖先验内部输出或算子特征，并统一支持分数、速度与数据预测坐标及 ODE/SDE 采样。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 在随机插值框架下将加性似然残差彻底与先验解耦，统一了少样本未知退化、自生成已知算子与训练后先验热替换，思想简洁通透。
- 实验充分度: ⭐⭐⭐⭐⭐ 横跨语音与图像两大模态、10 余项逆问题与多档极低数据预算，配套参数化、骨干、随机采样、推理精修与先验替换的完整消融。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导清晰严密，附录完整交代实验与实现细节，图表与主文呼应紧密。
- 价值: ⭐⭐⭐⭐⭐ 兼顾极低数据效率、数十倍推理加速与先验可替换性，对扩散/流匹配逆问题求解的工程落地具有很高的实用与启发价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] FAST-DIPS: Adjoint-Free Analytic Steps and Hard-Constrained Likelihood Correction for Diffusion-Prior Inverse Problems](../../ICLR2026/image_restoration/fastdips_adjointfree_analytic_steps_and_hardconstrained_likelihood_correction_fo.md)
- [\[ICLR 2027\] LyapuFlow: Controlling Generative Flows with Lyapunov Feedback for Inverse Problems](lyapuflow_controlling_generative_flows_with_lyapunov_feedback_for_inverse_proble.md)
- [\[NeurIPS 2026\] Exact Posterior Score Estimation for Solving Linear Inverse Problems](../../NeurIPS2026/image_restoration/exact_posterior_score_estimation_for_solving_linear_inverse_problems.md)
- [\[ICLR 2027\] Reconstruction-Aware Distribution Matching for Inverse Problems with Unpaired Data](reconstruction-aware_distribution_matching_for_inverse_problems_with_unpaired_da.md)
- [\[ICLR 2027\] Getting Your Guidance Weights Right in diffusion and flow-matching posterior sampling](getting_your_guidance_weights_right_in_diffusion_and_flow-matching_posterior_sam.md)

</div>

<!-- RELATED:END -->
