---
title: >-
  [论文解读] Shift-Aware Score Transport for Privacy Auditing Without Retraining
description: >-
  [ICLR 2027][安全][隐私审计] 本文面向无法重训练模型的黑盒观测式隐私审计场景，提出基于预训练表示的反事实分数传输与面向偏移的保守校准框架，利用域外（OOD）非成员数据重建域内（IID）非成员分数分布并估计外推审计误差，在图像、语言和点击率预测等多类分布偏移基准上给出稳定且更紧的 $\mu$-GDP 隐私下界。
tags:
  - "ICLR 2027"
  - "安全"
  - "隐私审计"
  - "成员推理攻击"
  - "分布偏移"
  - "反事实分数传输"
  - "差分隐私"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_safety/shift-aware_score_transport_for_privacy_auditing_without_retraining/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_safety/shift-aware_score_transport_for_privacy_auditing_without_retraining/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Shift-Aware Score Transport for Privacy Auditing Without Retraining

**会议**: ICLR 2027  
**arXiv**: [2610.31549](https://arxiv.org/abs/2610.31549)  
**OpenReview**: [https://openreview.net/forum?id=ruNZQYtXsp](https://openreview.net/forum?id=ruNZQYtXsp)  
**领域**: 安全  
**关键词**: 隐私审计, 成员推理攻击, 分布偏移, 反事实分数传输, 差分隐私  
**网页版**: [https://papernotes.org/ICLR2027/llm_safety/shift-aware_score_transport_for_privacy_auditing_without_retraining/](https://papernotes.org/ICLR2027/llm_safety/shift-aware_score_transport_for_privacy_auditing_without_retraining/)  

## 一句话总结
本文面向无法重训练模型的黑盒观测式隐私审计场景，提出基于预训练表示的反事实分数传输与面向偏移的保守校准框架，利用域外（OOD）非成员数据重建域内（IID）非成员分数分布并估计外推审计误差，在图像、语言和点击率预测等多类分布偏移基准上给出稳定且更紧的 $\mu$-GDP 隐私下界。

## 研究背景与动机
隐私审计（Privacy Auditing）通过成员推理攻击（Membership Inference Attack, MIA）区分训练集成员与非成员，为机器学习算法的隐私泄露给出经验下界（如 $\mu$-GDP 下界）。传统审计方法大多依赖对训练过程的主动干预——例如在相邻数据集上重训练模型（Jagielski et al., 2020; Nasr et al., 2023）、插入金丝雀样本（canary）或在单次训练中随机化候选样本的纳入（Steinke et al., 2023; Mahloujifar et al., 2025）。然而，对于已经部署的第三方黑盒模型或大规模基础模型，重训练与训练期干预既缺乏权限也代价高昂，审计者往往只能面对固定模型和既有的成员与非成员集合，即「观测式隐私审计」（observational privacy auditing）。

一旦失去训练期随机化能力，观测式审计就会立刻撞上一个棘手问题：可用的已知非成员往往并非来自与训练集相同的同分布（IID），而是带有自然时间偏移、采集来源差异或图像退化的域外（OOD）数据。此时，MIA 分数不仅反映成员身份，还会捕捉成员与非成员之间的输入分布差异，将成员推理与分布偏移检测混为一谈，导致未校正的隐私下界严重高估真实泄露风险。现有应对方案各有软肋：生成式替代方案（如 Panoramia）需要额外训练生成模型并承担真实样本与生成样本之间的失配误差；而基于全局组合或倾向得分加权的显式偏移校正方法（Cebere et al., 2026）高度依赖源域与目标域的支撑重叠和倾向得分精度，一旦分布偏移变大就会变得过度保守，甚至给出接近于零的无信息下界。

作者注意到，虽然无法直接观测 IID 非成员的 MIA 分数，但审计者同时掌握了 OOD 非成员的「表示-分数」配对关系以及已知成员的目标表示分布；如果借用外部冻结预训练表示来刻画非成员分数随协变量变化的条件机制，就能把 OOD 非成员的分数机制迁移到目标分布上。不过，单纯的分数传输在支撑重叠不足（需要外推）或条件不变性不完美时仍可能偏乐观，因此必须在 OOD 内部构造可控的代理外推任务来量化外推带来的审计高估量。**核心 idea：先在预训练表示空间中学习 OOD 非成员的条件分数机制并传输至目标协变量分布，以重建反事实 IID 非成员分数；再沿 OOD 到 IID 的白化均值偏移方向在 OOD 内部切分源/目标切片，拟合「表示位移-审计误差」的上包络曲线，用目标位移处的误差预测值对名义隐私下界做保守扣减。**

## 方法详解

### 整体框架
审计者仅拥有目标模型的黑盒查询权限、固定成员集 $\mathcal{D}_M$ 和 OOD 非成员集 $\mathcal{D}_N^Q$，首先将两者各自划分为互不相交的参考集（用于学习传输与校准）和审计集（保留至最终审计），并用冻结的外部预训练编码器（图像用 DINOv2-B/14、文本用冻结 GPT-2、CTR 用独立辅助 DLRM）将所有输入映射到表示空间 $Z$。整个流程分两阶段串行推进：第一阶段做反事实分数传输，在 OOD 参考非成员上学习表示到 MIA 分数的条件映射，并将其迁移到成员的参考表示分布上，得到名义传输分数与名义隐私下界 $\hat{\mu}_{\mathrm{trans}}$；第二阶段做偏移感知保守校准，沿白化后的 OOD-to-IID 偏移方向在 OOD 参考集内部构造多组不同跨度的切片外推任务，测量传输诱发的审计误差并拟合 95% 分位数误差增长包络，在真实位移 $d^*$ 处读出保守扣减项 $\hat{r}$，最终输出校正后的 $\mu$-GDP 下界 $\hat{\mu}_{\mathrm{corr}} = [\hat{\mu}_{\mathrm{trans}} - \hat{r}]_+$，并辅以 200 次参考集 Bootstrap 刻画有限样本不确定性。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["黑盒成员集与 OOD 非成员集<br/>划分参考集 / 审计集 + 冻结预训练编码"] --> B["反事实分数传输<br/>线性残差 / 条件分位数迁移至目标分布"]
    B --> C["名义传输下界<br/>对比审计成员分数得 nominal bound"]
    A --> D["白化偏移轴与切片外推校准<br/>沿 OOD→IID 方向切分 50 组源/目标切片"]
    D --> E["误差增长包络与保守扣减<br/>95% 单调分位数回归 + Bootstrap 置信下界"]
    C --> E
    E --> F["校正后 μ-GDP 隐私下界"]
```

### 关键设计

**1. 反事实分数传输：用条件分数不变性重建缺失的 IID 非成员分布**

在协变量偏移下，真实 IID 非成员的分数分布不可观测，但对于固定黑盒模型，若给定足够充分的输入表示 $Z$，非成员的 MIA 分数条件分布理应满足域不变性（$S_N \perp D \mid Z, A=-1$）。据此，作者用 OOD 参考非成员学习条件分数机制，再用参考成员的表示提供目标协变量分布 $P_Z$，通过两种基于残差 MLP 的传输器生成反事实 IID 非成员分数。第一种是**线性残差传输**，用均方误差回归拟合条件均值 $\hat{m}(z)$，对每个审计 OOD 非成员保留其残差 $\hat{\epsilon}_i^Q = s_i^{Q,\text{aud}} - \hat{m}(z_i^{Q,\text{aud}})$，并将其平移到随机采样的参考成员表示 $z'_{i,b}$ 上，得到 $\tilde{s}_{i,b}^{P,lr} = \hat{m}(z'_{i,b}) + \hat{\epsilon}_i^Q$；第二种是**条件分位数传输**，在 13 个分位点网格（从 0.005 到 0.995）上最小化 pinball loss 估计条件分位数函数 $\hat{q}_\tau(z)$，先求每个审计非成员在源分布中的条件分位秩 $\hat{\tau}_i$，再映射到目标协变量处的同一条件分位数 $\tilde{s}_{i,b}^{P,qr} = \hat{q}_{\hat{\tau}_i}(z'_{i,b})$。

为降低目标锚点采样方差且避免直接平均单个样本分数破坏尾部分布，两种方法均对每个样本抽取 $B=100$ 个独立成员锚点，先求各重复的经验 CDF 再平均得到聚合 CDF，最后通过等距分位插值按原分位秩还原标量分数用于审计。线性残差传输假设加性同方差残差，在支撑稀疏、需要强外推时更稳健；条件分位数传输能刻画方差、偏度与尾部的协变量依赖，在支撑重叠较好但高阶矩发生偏移时更准确。实际部署时，作者直接报告两个校正后变体中较大的那个下界，以兼顾不同偏移形态。

**2. 白化偏移轴与切片外推校准：在 OOD 内部制造可观测的代理偏移任务**

作者通过基于域倾向得分分箱的 PIT（概率积分变换）诊断发现，名义分数传输会在两种情况下失效：一是源域与目标域在表示空间中缺乏足够支撑重叠（必须外推），二是条件不变性本身不完美（如 CINIC-10、DomainNet 上 IID 非成员 PIT 曲线位于对角线下方，意味着真实 IID 非成员分数高于 OOD 预测值，名义传输会系统性高估隐私泄露）。由于真实 IID 非成员分数不可见，作者的核心巧思是在**全部已知真实分数的 OOD 参考非成员内部**，沿着真实 OOD 到 IID 偏移的同一方向构造代理外推任务。

具体来说，先用 Ledoit–Wolf 收缩估计 OOD 参考表示的协方差 $\widehat{\Sigma}_Q$ 并构造白化变换 $W = \widehat{\Sigma}_Q^{-1/2}$，消除特征尺度与相关性干扰，再在白化空间中定义指向成员均值的单位偏移轴与标量位移：

$$\mathcal{O} = \frac{W(\bar{z}_M^P - \bar{z}_N^Q)}{\|W(\bar{z}_M^P - \bar{z}_N^Q)\|}, \qquad d(z) = \langle W(z - \bar{z}_N^Q), \mathcal{O} \rangle, \qquad d^* = \|W(\bar{z}_M^P - \bar{z}_N^Q)\|$$

随后将 OOD 参考非成员按投影坐标 $d(z)$ 从小到大排序，对 50 个均匀分布的比例 $f \in [0.1, 0.5]$，分别取底部 $f$ 作为源切片、顶部 $f$ 作为目标切片。比例 $f$ 越小，两个切片在偏移轴上的均值间距 $\Delta_f$ 越大。在源切片上重新拟合相同的传输模型并预测目标切片的分数 $\tilde{\mathcal{S}}_f^{\text{pred}}$，由于目标切片的真实分数 $\mathcal{S}_f^{\text{obs}}$ 完全已知，便可直接测出位移 $\Delta_f$ 下传输诱发的审计高估误差 $e_f = \hat{\mu}(\tilde{\mathcal{S}}_f^{\text{pred}}; \mathcal{S}_M^{\text{ref}}) - \hat{\mu}(\mathcal{S}_f^{\text{obs}}; \mathcal{S}_M^{\text{ref}})$。

**3. 误差增长包络与保守扣减：将位移-误差规律外推至目标偏移并量化不确定性**

拿到 50 组 $(\Delta_f, e_f)$ 校准点后，需要从中估计在真实目标位移 $d^*$ 处传输误差可能达到的上界。作者在非负斜率约束（$b \ge 0$，保证误差随位移单调不减）下，对 $(\Delta_f, e_f)$ 拟合 $\tau = 0.95$ 的线性分位数回归，得到上包络函数 $\hat{g}(\Delta) = \hat{a}_\tau + \hat{b}_\tau \Delta$，并在 $\bar{d} = \max(d^*, \Delta_{\min})$ 处读出保守误差估计 $\hat{r} = [\hat{g}(\bar{d})]_+$，最终将名义下界扣减为 $\hat{\mu}_{\mathrm{corr}} = [\hat{\mu}_{\mathrm{trans}} - \hat{r}]_+$。

从理论上，Theorem 1 证明只要目标位移落在校准位移区间 $[\Delta_{\min}, \Delta_{\max}]$ 内，且真实 OOD-to-IID 误差的上尾不超过同位移下 OOD 内部切片误差的条件上分位数（Assumption 2–4），则校正下界以至少 $\tau - \eta$ 的概率保守低于 Oracle IID 审计下界（$\mathbb{P}(\hat{\mu}_{\mathrm{corr}} \le \hat{\mu}_{\mathrm{oracle}}) \ge \tau - \eta$）。为计入参考集有限样本波动，整个流程（传输、切片校准与扣减）被包裹进 200 次带中位数偏差校正的 Bootstrap 重采样中，并将 0.05 的总错误率平分为 0.025（隐私审计检验）与 0.025（Bootstrap 不确定性）。此外，附录 E 还给出了可选的分布级实现：在分位数空间中将名义传输分布向成员分数分布线性退缩，取使诱发下界不超过 $\hat{\mu}_{\mathrm{corr}}$ 的最小退缩系数 $\gamma^*$。

### 损失函数 / 训练策略
两种传输器共享相同的残差 MLP 骨干（输入映射至 256 维 → 两个 256 维残差块 → 128 维隐藏层，采用 GELU、LayerNorm 与 0.1 Dropout）；图像任务额外拼接 one-hot 类别编码并在同类内传输，arXiv 文本任务不做类别条件化。线性传输以均方误差（MSE）训练，分位数传输在 13 个分位点上以 pinball loss 训练；优化器采用 Adam（学习率 $10^{-3}$、权重衰减 $10^{-4}$、最多 250 epochs），留出 20% 参考数据作验证集并采用 patience=20、最小改善 $10^{-4}$ 的早停。单次完整审计包含 $(200+1)\times 50 = 10,100$ 个轻量 MLP 拟合，在单张 V100 GPU 上约耗时 1.13–2.75 小时，无需任何目标模型重训练。

## 实验关键数据

### 主实验
实验覆盖图像（CIFAR-10-C 亮度退化 1–5 级、CINIC-10 自然来源偏移、DomainNet Real→Painting 跨域偏移）、语言建模（GPT-2 在 arXiv 2023-02 训练、2026-02 作为 OOD 非成员的时间偏移）以及附录中的点击率预测（Criteo 7 天 / 23 天时间偏移），均采用基于损失的 MIA 和单次运行 $f$-DP / $\mu$-GDP 审计，报告 5 个随机种子的均值与标准差（表中为论文正文明确给出的核心 $\mu$ 下界数值；Cebere et al. 的全局/条件校正基线在正文图中展示，随偏移加剧迅速趋近于零）。

| 基准与偏移类型 | Oracle IID ($\mu$) | 未校正 OOD ($\mu$) | 校正残差传输 ($\mu$) | 校正分位数传输 ($\mu$) | 相对基线与 Oracle 表现 |
|---|---|---|---|---|---|
| CIFAR-10-C 亮度偏移 (Level 5) | 0.76 | 1.51（严重高估） | 稳定保守（略低于分位数版） | 0.42 | 消除近 2 倍高估；全局/条件基线退化至极低或近零 |
| CINIC-10 自然来源偏移 | 0.76 | 2.00（严重高估） | 稳定保守 | 0.59 | 保持保守且紧贴 Oracle，显著紧于 Cebere et al. 基线 |
| DomainNet (Real → Painting) | 0.49 | 显著高估 | 0.31 | 低于残差版（稀疏支撑尾部外推弱） | 强跨域偏移下残差传输更稳健，保持紧致有效下界 |
| arXiv 时间偏移 (2023 → 2026) | 1.49 | 显著高估 | 1.37 | 1.39 | 位置偏移主导场景下双变体均非常接近 Oracle IID |
| Criteo CTR 时间偏移 (23 天) | 基准水平 | 显著高估 | 保守有效 | 更紧于残差传输 | 跨表格推荐领域同样稳定抑制时间偏移高估 |

### 消融实验
论文在附录 C.2、C.5 与 D.2 中系统评估了保守校准模块、切片数量超参、校准位移覆盖范围与多重假设检验校正的影响。

| 消融/敏感性维度 | 配置对比 | 关键观测与量化结果 | 说明 |
|---|---|---|---|
| 去除保守校准 (w/o Correction) | 仅名义传输 vs 完整方法 | 名义传输在多数据集上仍会**超过 Oracle IID 下界** | 单靠分数传输不足以保证有效性，保守扣减是防止高估的关键 |
| 切片数量 $|\mathcal{F}|$ | $20$ vs $50$ vs $100$ | 两种传输器在所有数据集上结果高度一致，波动在标准差内 | 对校准切片数超参不敏感 |
| 校准位移范围截断 (D.2) | 保留全部 50 点 vs 最小 25 / 33 点 | DomainNet 残差传输均值从 0.281 降至 0.060 / 0.136；其余数据集几乎不变 | 即使目标位移超出校准范围（违反 Theorem 1 区间条件），预测误差仍保守覆盖真实误差 |
| Bonferroni 多重比较校正 (C.2) | 无校正 vs 4 档猜测数 $c$ 校正 | 最大相对降幅为 CINIC-10 分位数传输的 15.7%（0.5262 → 0.4434） | 轻微更保守，但不改变方法排序与相对基线的显著优势 |
| 合成联合均值+协方差偏移 (D.3) | 偏移强度 $t \in [0, 64]$，真实 $\mu=0.67$ | $t \le 16$ 时残差传输紧于分位数传输；$t=64$ 时两者均失效 | 揭示极端支撑无重叠是校准流程的根本失效边界 |

### 关键发现
- **两种传输器存在清晰的互补适用域**：当偏移主要是位置移动或支撑重叠较差（如 DomainNet、强合成偏移 $t \le 16$）时，条件尾部外推容易失真，线性残差传输明显更稳健；而当支撑重叠尚可但方差/尾部形态改变（如 CIFAR-10-C、CINIC-10、Criteo）时，条件分位数传输能给出更紧的下界。
- **偏移-误差包络的经验保守性非常强**：在所有真实基准上，用 OOD 内部切片拟合出的 95% 分位数上包络在目标位移 $d^*$ 处预测的误差，均严格大于事后对照 Oracle 测得的真实传输误差。
- **纯 IID 场景存在保守性代价**：当可用非成员本身就是严格 IID 时，所有校正方法（含本文与基线）都会因预留误差缓冲而损失一部分隐私证据，此时应优先使用标准 IID 审计。
- **表征空间偏移普遍包含一阶与二阶变化**：附录 C.1 对冻结表示的均值与协方差偏移度量表明，所有基准都同时存在显著均值位移和协方差矩阵结构变化，单一白化均值位移虽未捕获全部高维几何，但经验上足以有效预测传输审计误差。

## 亮点与洞察
- **把「不可观测的跨域外推误差」转化为「可观测的域内切片外推任务」**：在没有真实 IID 非成员分数的情况下，直接沿 OOD-to-IID 方向在 OOD 内部切分源/目标切片来测外推膨胀量，相当于给分数传输器做了一次「方向对齐的自校准」，思路干净且不依赖目标模型内部信息。
- **在白化表示空间做一维偏移投影**：利用 Ledoit–Wolf 收缩协方差对表示白化后再提取均值差方向，避免高方差噪声维度主导位移度量，使不同数据集的偏移尺度都落在约等于源域标准差的统一坐标系下。
- **用外部冻结表示解耦黑盒访问限制**：整个传输与校准仅依赖 DINOv2、预训练 GPT-2 等外部公开编码器与黑盒 MIA 分数，完全不需要目标模型梯度、隐藏状态或训练管线接入，可以直接迁移到其他黑盒模型评估、OOD 置信度校准或无重训练的成员推断去偏任务中。
- **分布级退缩引理提供可解释的分数级保守输出**：附录 E 证明提高非成员分数单调不增正确猜测数（Lemma 1），从而可通过在分位数空间向成员分布线性插值，把标量 $\mu$ 扣减无损还原成一条保守的非成员分数分布。

## 局限与展望
- **理论保证依赖较强且难以直接验证的假设**：Theorem 1 要求真实目标位移落在校准切片位移区间内（$d^* \in [\Delta_{\min}, \Delta_{\max}]$），且假定同位移下跨域误差的上尾不超过 OOD 内部切片误差（Assumption 2）；一旦遭遇极端支撑分离（如合成实验 $t=64$），两种变体都会退化失效。
- **标量均值位移无法刻画纯高阶或复杂多模态偏移**：切片排序依赖一维均值偏移轴 $\mathcal{O}$，如果 OOD 与 IID 的均值接近但协方差或局部簇结构差异巨大，单轴投影可能低估真实外推难度；未来可探索结合多主方向或域倾向得分轴来构造校准切片。
- **计算开销虽免重训练但仍偏重**：单次完整审计需要拟合 10,100 个 MLP（单卡 V100 约 1.1–2.8 小时），在审计多个模型检查点或超参网格时成本可观；采用闭式核岭回归、共享特征头的并行多切片拟合或解析不确定性估计有望大幅提速。
- **当前仅验证了基于损失的黑盒 MIA 与协变量偏移**：论文未测试 LiRA、参考模型校准攻击等更强 MIA 或标签偏移/类别缺失（class-support shift）场景，在非协变量偏移下的表现仍有待扩展验证。

## 相关工作与启发
- **vs Cebere et al. (2026)（Zero-run 偏移校正审计）**：他们通过全局分布偏移组合或倾向得分条件加权来校正观测式审计，理论依赖分布重叠与倾向得分估计精度，在大偏移下极易崩塌到接近零的下界；本文改用反事实分数传输加域内外推校准，在强偏移下保留了紧得多的有效下界，代价是理论假设更偏经验充分条件。
- **vs Panoramia (Kazmi et al., 2024)**：Panoramia 在已知成员上训练生成模型合成伪非成员，再用基线分类器扣除真实与生成分布的差异，生成模型本身的训练开销与高维模态保真度是瓶颈；本文不生成原始输入，只用外部冻结编码器在低维表示上直接传输标量 MIA 分数，跨模态适用性更强。
- **vs Bertran et al. (2023) / Thaker et al. (2026)（分位数回归 MIA）**：二者同样利用条件分位数回归刻画样本依赖的非成员分数分布，但主要面向攻击设计或缺失类别的 class-support shift；本文聚焦协变量偏移下的观测式隐私下界审计，核心增量在于提出针对外推失效与条件不变性违背的切片校准误差包络。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 反事实分数传输结合沿白化偏移轴的域内切片外推校准，巧妙破解了无重训练 OOD 隐私审计的过保守与过乐观两难。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖图像、语言、CTR 推荐与可控合成偏移，诊断与消融扎实，唯独未纳入强参考模型 MIA 与大规模 LLM 全量预训练审计。
- 写作质量: ⭐⭐⭐⭐⭐ 问题形式化、失效模式诊断、算法流程与附录几何解释清晰严密，诚实讨论强假设与失效边界。
- 价值: ⭐⭐⭐⭐☆ 为已部署闭源/大型模型的黑盒隐私审计提供了即插即用、无需重训练的实用方案，具有较高工程与研究参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Auditing Agent Harness Safety](auditing_agent_harness_safety.md)
- [\[NeurIPS 2026\] A Unified Framework for Adversary-Aware Differential Privacy Bounds](../../NeurIPS2026/llm_safety/a_unified_framework_for_adversary-aware_differential_privacy_bounds.md)
- [\[ICML 2025\] The Canary's Echo: Auditing Privacy Risks of LLM-Generated Synthetic Text](../../ICML2025/llm_safety/the_canarys_echo_auditing_privacy_risks_of_llm-generated_synthetic_text.md)
- [\[ICLR 2027\] From Pixels to Privacy-Sensitive Features: An Information-Theoretic Framework for Reconstruction Bounds](from_pixels_to_privacy-sensitive_features_an_information-theoretic_framework_for.md)
- [\[AAAI 2027\] Does LLM Unlearning Really Forget? Auditing Membership via Relative Rank Comparison](../../AAAI2027/llm_safety/does_llm_unlearning_really_forget_auditing_membership_via_relative_rank_comparis.md)

</div>

<!-- RELATED:END -->
