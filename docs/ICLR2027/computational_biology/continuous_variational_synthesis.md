---
title: >-
  [论文解读] Continuous Variational Synthesis
description: >-
  [ICLR 2027][计算生物][变分合成] 本文提出连续变分合成（cVS），先在无约束的连续单纯形空间中通过梯度下降进行前向 KL 预训练与反向 KL 微调，再经后训练量化映射到合成仪的离散碱基混合目录，在酶、多肽、抗体 CDRH3 与启动子设计四类任务上全面推进质量-多样性帕累托前沿，并经湿实验测序验证其在体外得以保持。
tags:
  - "ICLR 2027"
  - "计算生物"
  - "变分合成"
  - "DNA 文库设计"
  - "后训练量化"
  - "反向 KL 微调"
  - "蛋白质与调控元件设计"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/computational_biology/continuous_variational_synthesis/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/computational_biology/continuous_variational_synthesis/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Continuous Variational Synthesis

**会议**: ICLR 2027  
**arXiv**: [2609.35083](https://arxiv.org/abs/2609.35083)  
**OpenReview**: [https://openreview.net/forum?id=mYDDvIglKc](https://openreview.net/forum?id=mYDDvIglKc)  
**领域**: 计算生物  
**关键词**: 变分合成, DNA 文库设计, 后训练量化, 反向 KL 微调, 蛋白质与调控元件设计  
**网页版**: [https://papernotes.org/ICLR2027/computational_biology/continuous_variational_synthesis/](https://papernotes.org/ICLR2027/computational_biology/continuous_variational_synthesis/)  

## 一句话总结
本文提出连续变分合成（cVS），先在无约束的连续单纯形空间中通过梯度下降进行前向 KL 预训练与反向 KL 微调，再经后训练量化映射到合成仪的离散碱基混合目录，在酶、多肽、抗体 CDRH3 与启动子设计四类任务上全面推进质量-多样性帕累托前沿，并经湿实验测序验证其在体外得以保持。

## 研究背景与动机
生物机器学习已经能够借助深度模型设计 DNA、RNA 与蛋白质序列，但实验验证长期受限于 DNA 合成通量：传统逐条确定性合成难以规模化。变分合成（Variational Synthesis, VS）通过生成模型控制固相寡核苷酸合成过程中的随机化学反应，使采样直接发生在化学合成阶段，从而以 $M$ 个反应孔的混合模型一次制造出高达 $\sim 10^{16}$ 量级（PB 级）的 DNA 序列文库。然而，真实合成仪的储液瓶数量有限，每个孔、每个位点的核苷酸配比参数 $\theta_\ell^m$ 往往只能从有限离散目录 $\mathcal{U}$（如 $2^4-1=15$ 种等权碱基混合物）中取值。

这种高维离散合成约束给生成模型训练带来了尖锐的矛盾：早期方法（EM VS）采用在线期望最大化算法在每步 M 步直接投影回离散目录，不仅极易陷入局部最优（在长序列设计中几乎所有样本都会出现内部终止密码子），还仅支持前向 KL 极大似然训练，无法直接优化外部奖励模型；同期方法 PGLD 虽然通过引入元分布 $q_\phi(\theta)$ 支持反向 KL 强化学习目标，但在离散参数空间中通过策略梯度搜索仍然方差高、收敛慢且对超参数敏感。

受大语言模型「预训练 + 正则化强化学习微调 + 后训练量化部署」范式的启发，本文跳出在离散空间内直接优化的桎梏。**核心 idea：先将合成约束松弛为连续单纯形上的「自由」变分合成模型，结合前向 KL 预训练、低方差反向 KL 微调与孔分裂合并策略用 Adam 充分优化，最后通过最小化 KL 散度的后训练量化将连续参数（及可选预设混合瓶）精确离散化到目标合成硬件的物理约束上。**

## 方法详解

### 整体框架
连续变分合成（cVS）以 $M$ 个反应孔的混合分布 $q_\theta(X) = \frac{1}{M}\sum_{m=1}^M \prod_{\ell=1}^L \theta_{\ell, X_\ell}^m$ 作为物理合成模型，输入为序列数据或先验模型 $\pi(x)$ 与奖励模型 $r(x)$，输出为可直接驱动 DNA 合成仪的离散碱基混合方案 $\tilde{\theta} \in \mathcal{U}$（或经密码子映射的 $\mathcal{T}(\mathcal{U})$）。整个流程分为三步：先在无约束连续空间用前向 KL 预训练建立覆盖度，再借助方差缩减技术与分裂-合并机制进行反向 KL 微调以提升序列质量，最后通过后训练量化将连续参数离散化并适配到指定硬件目录。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：序列数据集 / 先验 π(x) 与奖励模型 r(x)"] --> B["连续松弛与双阶段 KL 训练<br/>softmax 连续参数化 + 前向 KL 预训练 → 反向 KL 微调"]
    B --> C["利用模型结构的梯度方差缩减<br/>解析熵分解 + 自回归先验 Rao-Blackwellization + LOO 控制变量"]
    C --> D["孔分裂-合并与硬件后训练量化<br/>低权重孔重采样 + 最小 KL 投影到目录 U / T(U) 及预设混合瓶"]
    D --> E["输出：离散合成协议 θ̃ → 湿实验 PB 级随机 DNA 合成"]
```

### 关键设计

**1. 连续松弛与双阶段 KL 训练：打通预训练与奖励驱动微调**

直接在离散碱基目录 $\mathcal{U}$ 上优化容易卡在局部最优，且无法复用成熟的梯度优化器。cVS 首先解除硬件约束，将每个孔、每个位点的分布参数化为 $\theta_\ell^m = \mathrm{softmax}(\phi_\ell^m)$（DNA/RNA 对应 $\phi_\ell^m \in \mathbb{R}^4$，蛋白质对应 $\mathbb{R}^{21}$），使模型成为单纯形上的「自由」混合分布，从而能够统一使用 Adam 进行随机梯度优化。

在训练目标上，cVS 结合了前向 KL 与反向 KL 两种互补特性：先用前向 KL（极大似然，覆盖模式）在进化比对数据或按 $\exp(\alpha r(x))$ 重加权的先验样本上预训练，确保文库覆盖高潜力序列空间；再用反向 KL（避免低质区域）直接优化奖励模型与先验的权衡，使文库逼近倾斜目标分布 $\tilde{p}(x) \propto \pi(x)\exp(\alpha r(x))$：

$$\theta_\star = \arg\max_{\theta}\; \alpha\,\mathbb{E}_{q_\theta}[r(X)] - \mathrm{KL}(q_\theta \,\|\, \pi)$$

与只能做前向 KL 的 EM VS 相比，双阶段训练赋予了变分合成面向实验反馈和预测器的定向优化能力；而相较于从零开始做反向 KL，先预训练再微调在相同奖励评估预算下也能带来显著提升。

**2. 利用模型结构的梯度方差缩减：让反向 KL 梯度稳定高效**

在离散序列上优化反向 KL 的期望项时，朴素 REINFORCE 梯度方差极大，难以在有限奖励评估次数内收敛。cVS 将反向 KL 目标拆解为奖励期望、先验对数似然期望与模型熵三项 $\mathbb{E}_{q_\theta}[r(X)] + \mathbb{E}_{q_\theta}[\log \pi(X)] + \mathcal{H}(q_\theta)$，针对后两项利用混合模型和自回归先验的结构构造了部分解析估计，并叠加基于留一法（leave-one-out）的 REINFORCE 控制变量。

具体而言，针对模型熵 $\mathcal{H}(q_\theta)$，引入指示序列来自哪个反应孔的隐变量 $z$ 及其后验归属度 $r(z=m \mid X) = q_\theta(X \mid m)/(M q_\theta(X))$，将熵分解为：

$$\mathcal{H}(q_\theta) = \frac{1}{M}\sum_{m=1}^{M}\mathcal{H}(q(X \mid m)) + \log M - \mathbb{E}_{q_\theta}[\mathcal{H}(r(z \mid X))]$$

前两项梯度完全解析、零方差，鼓励单孔内位点多样性，只有刻画孔间重叠的第三项需要蒙特卡洛估计。针对自回归语言模型先验 $\pi(x)$，作者观察到单次前向传播不仅给出当前采样字符的对数概率，还零额外代价地返回该位点所有候选字符的条件分布 $\pi(b \mid X_{1:\ell-1})$，而混合模型的条件分布 $q_\theta(X_\ell \mid X_{1:\ell-1})$ 亦可解析算出，因此对每个位点的内层期望直接解析求和实现 Rao-Blackwellization，进一步压低梯度方差。

**3. 孔分裂-合并与硬件后训练量化：跳出局部极值并无损适配多样合成仪**

训练过程中部分反应孔容易塌缩或陷入次优局部峰，导致有限的孔容量被浪费。为此，cVS 在训练时为每个孔引入辅助权重 $w_m$（即使实际合成浓度固定为 $1/M$），持续监测各孔权重；一旦某个孔的 $w_m$ 过低，便对当前最高权重孔 $m'$ 的参数 $\theta^{m'}$ 施加扰动并重采样覆盖该低效孔，从而动态释放并再利用反应孔容量。

训练完成后，cVS 通过后训练量化将连续参数映射到物理合成目录：对每个位点寻找使距离 $d(\theta, \theta_\ell^m) = \mathrm{KL}(\theta \,\|\, \theta_\ell^m)$ 最小的离散配比 $\tilde{\theta}_\ell^m = \arg\min_{\theta \in \mathcal{U}} d(\theta, \theta_\ell^m)$。若合成仪支持额外配置 $K$ 个全局共享的预设碱基混合瓶 $\psi_1, \dots, \psi_K \in \Delta^4$，则先用 Adam 优化分段线性目标 $\psi_\star = \arg\min_\psi \sum_{\ell, m} \min_{\theta \in \mathcal{U}_\psi} d(\theta, \theta_\ell^m)$ 联合设计最优混合瓶，再执行离散化。对于蛋白质设计，模型直接在氨基酸空间训练，并投影到由核苷酸目录 $\mathcal{U}$ 经三联体密码子所能编码的 $|\mathcal{U}|^3$ 种氨基酸分布集合 $\mathcal{T}(\mathcal{U}) \subset \Delta^{21}$ 中。这种「先连续优化、后硬件量化」的解耦设计使同一自由模型可以灵活部署到不同容量的合成平台。

### 损失函数 / 训练策略
- **前向 KL 预训练**：在真实比对数据（如 CYP 酶）或从先验采样 2000 万条序列并按 $\exp(\alpha r(x))$ 重加权（有效样本量 100 万或 0.5%–5%）构成的数据集上用 Adam 最小化负对数似然（如 TCRm 任务训练 8000 步收敛）。
- **反向 KL 微调**：使用 Adam 优化器，对每个权衡系数 $\alpha$ 扫描 5 组学习率（如 0.003–0.3）并选取最优目标值；TCRm 任务中批次大小 1024、总计 500 万次奖励评估，配合 1000 步预热、余弦退火，并在前半程将 $\alpha$ 从 $2\alpha$ 退火至 $\alpha$ 以鼓励探索。
- **计算开销**：前向 KL 在单张 A100/H100 上耗时不足 5 分钟；反向 KL 训练中超过 99% 的运行时间消耗在先验与奖励模型前向计算上，变分合成模型本身的开销几乎可忽略。

## 实验关键数据

### 主实验
论文在四类跨模态、跨长度的生物序列设计任务上系统对比了 cVS、EM VS 与 PGLD（均在相同低容量硬件约束下，即 15 种等权碱基混合目录 $\mathcal{U}$ 与 $M=16$ 或 $32$ 反应孔；注：论文主结果以帕累托前沿曲线与分布图呈现，以下汇总文中明确给出的定量指标与前沿对比结论）。

| 任务 / 生物体系 | 序列与合成设置 | 目标与评测指标 | cVS 表现 | 对比基线（EM VS / PGLD） |
|---|---|---|---|---|
| 全长细胞色素 P450 酶（CYP2C9） | 434 aa 蛋白质，$M=16$，前向 KL | 无终止密码子比例；ESMFold pTM / pLDDT / TM-score 与汉明距离 | 几乎无内部终止密码子；与人源 CYP2C9 的 TM-score > 0.8，pTM/pLDDT 与多样性和天然进化序列相近 | EM VS 仅 $2 \times 10^{-6}$ 样本无内部终止密码子，长序列下完全失效 |
| HLA-A*02:01 呈递多肽基准 | 9 aa 多肽，$M=32$，反向 KL（MHCflurry 2.0 奖励） | 平均结合分位数 vs 理论多样性帕累托前沿 | 严格帕累托支配 PGLD（尤其在高多样性区间），量化前后差距很小 | 论文复现并调优学习率与最大化 $N_{MC}$ 后的 PGLD 仍显著落后于量化后 cVS |
| TCR 模拟抗体 scFv CDRH3 | 15 aa 蛋白，$M=32$，7M Transformer 预测 pHLA 结合计数 | 平均预测结合计数 vs 对人类先验的 KL 散度（及香农熵 / 核 2-Rényi 熵） | 全面帕累托支配 EM VS 与 PGLD；无论以先验 KL、香农熵还是低带宽核 Rényi 熵衡量均占优 | EM VS 仅支持前向 KL；即使给 PGLD 补上前向 KL 预训练，cVS 仍全面领先 |
| 人类 EF1$\alpha$ 启动子调控 DNA | 129–150 bp DNA，$M=32$，BPNet 预测 Jurkat vs HEK 染色质可及性差值 + MarinDNA 先验 | 细胞类型特异性可及性差值 vs 对人类基因组先验的 KL；湿实验 KSD-B | 显著推进帕累托前沿，学到结构化平铺基序；湿实验合成 $9.6 \times 10^{14}$ 分子（2447 万全长测序读段），体外 KSD-B 与奖励均优于硅基 PGLD | PGLD 难以学到清晰平铺基序，硅基指标仍落后于 cVS 的体外测序实测结果 |

### 消融实验
论文在 scFv CDRH3 与硬件容量扩展设定下对各组件进行了系统消融（见原文图 3b-c、图 10–12、图 15–16）：

| 配置 / 变量 | 关键观察 | 说明 |
|---|---|---|
| 完整 cVS（前向 KL 预训练 + 反向 KL 微调 + 量化） | 最优质量-多样性帕累托前沿 | 所有对比配置中的最佳性能 |
| 去掉前向 KL 预训练（仅反向 KL） | 前沿明显下滑 | 即使固定总奖励评估次数为 500 万次，预训练仍显著有益 |
| 去掉反向 KL 微调（仅前向 KL cVS） | 质量明显低于完整 cVS | 但仍优于同样优化前向 KL 的 EM VS |
| 去掉孔分裂-合并策略（w/o split-merge） | 最终性能下降 | 证明重采样低权重孔能有效避免局部最优 |
| 去掉先验 Rao-Blackwellization 或 LOO 控制变量 | 梯度方差增大，但最终性能仅轻微下降 | 说明 cVS 的核心优势主要来自「连续松弛 + 后训练量化」范式 |
| 扩展硬件容量（增加预设混合瓶 $K$ 或反应孔数 $M$） | 性能单调平滑提升并逼近自由 cVS | 自由模型随 $M$ 增大呈现类似 McKean-Vlasov 相互作用粒子极限的稳定收敛 |

### 关键发现
- **核心增益来源明确**：消融表明，梯度方差缩减虽能明显降低估计方差，但 cVS 压倒性优势的根本原因在于打破了离散空间的优化壁垒——先在连续单纯形上用双阶段 KL 充分优化，再通过最小 KL 散度量化落地。
- **量化代价小且可随硬件平滑缩减**：在 DNA 调控元件设计中，自由 cVS 与等权目录量化后的 cVS 差距极小；在蛋白质密码子映射任务中，随着预设混合瓶数量 $K$ 增加，量化性能系统性地逼近自由模型（受限于核苷酸独立采样无法覆盖全部氨基酸分布，无穷 $K$ 极限未必完全等同自由模型）。
- **模式宽度与超参鲁棒性更优**：通过核 2-Rényi 熵分析发现，在同等平均奖励与平均汉明距离下，cVS 与 PGLD 在大带宽上多样性相近，但 cVS 在小带宽上多样性高得多，说明 PGLD 找到的是分散但狭窄的尖峰模式，而 cVS 能维持更宽的局部覆盖；同时 cVS 对学习率、Adam 超参和批次大小的敏感度均低于 PGLD。
- **体外湿实验高度保真**：在 EF1$\alpha$ 启动子湿实验验证中，合成收率达 1.6 nM（$9.6 \times 10^{14}$ 条 DNA 分子），经 Illumina NextSeq 2000 双端测序与组装获得 2800 万配对读段（24,471,996 条全长读段）；采用离散序列核 Stein 散度（KSD-B）评估，体外文库在奖励、先验似然与目标分布拟合度上均保持了硅基 cVS 的水准，甚至全面超越了硅基（理想无合成误差）的 PGLD。

## 亮点与洞察
- **用大语言模型后训练与量化思路重构湿实验合成**：把「连续预训练 + 反向 KL 对齐 + 后训练量化」迁移到化学合成控制中，彻底解耦了算法优化与合成仪物理约束，同一训练好的自由模型可直接量化到不同硬件平台。
- **贴合混合模型与自回归先验的解析方差缩减**：充分利用自回归语言模型单次前向传播即可输出全词表条件概率的特性做 Rao-Blackwellization，并将混合分布熵拆出零方差解析项，几乎零额外算力地稳定了反向 KL 优化。
- **严谨的无归一化常数体外分布检验**：面对湿实验仅有测序样本、目标倾斜分布无归一化常数的评估难题，没有停留在乐观的熵上界估计，而是引入离散核 Stein 散度（KSD-B）做非参数拟合优度检验，为可编程湿实验建立了可靠的闭环评估标准。
- **可迁移的设计思路**：先在连续松弛空间做双阶段分布匹配（前向 KL 覆域 + 反向 KL 提质）、再通过最小散度投影满足物理或制造约束的范式，可直接迁移到小分子组合化学库设计、材料配方优化以及受离散硬件约束的实验设计任务中。

## 局限与展望
- **长序列物理合成仍受限于组装与酶法合成误差**：作者指出，像 434 氨基酸全长 CYP 酶这样超出单条寡核苷酸长度的设计，仍需依赖基因组装或酶法合成，可能引入额外约束与序列错误，且不同奖励模型对合成误差的敏感度不一（染色质可及性较鲁棒，但精细结合或催化任务可能更脆弱）。
- **孔权重固定与量化非联合微调**：文中为简化设定将所有反应孔浓度固定为 $1/M$ 且单孔长度固定为 $L$，同时量化仅在训练后一次性完成；未来可将孔混合比例、可变长度纳入联合优化，或探索类似量化感知训练（QAT）的直通估计器以进一步缩小蛋白质密码子映射中的量化落差。
- **定量数值呈现以图表为主**：正文与附录主要通过帕累托曲线与箱线图展示对比，缺少汇总各关键点精确数值的对照表，给后续外部研究者做精确数值复现带来一定不便（且 PGLD 官方代码尚未公开）。

## 相关工作与启发
- **vs EM VS (Weinstein et al., 2022)**：EM VS 使用在线期望最大化在每步 M 步直接投影回离散目录，仅支持前向 KL 目标，在长序列强约束下极易陷入局部最优（如产生大量终止密码子）；cVS 在连续空间用梯度下降同时支持前向与反向 KL，彻底解决了长序列覆盖和奖励优化问题。
- **vs PGLD (Sussex et al., 2026)**：PGLD 同期提出用反向 KL 设计多反应孔文库，但通过在离散目录上参数化元分布 $q_\phi(\theta)$ 并用策略梯度优化来满足约束，导致方差高、模式窄、对超参敏感；cVS 用连续松弛加后训练量化取代元分布搜索，在所有四类任务上实现了更优且更稳健的帕累托前沿。
- **vs 传统简并密码子优化方法（SwiftLib / DeCoDe 等）与单孔优化（Zhu et al., 2024）**：传统简并密码子工具多依赖动态规划或组合启发式，缺乏对高维概率生成模型与语言模型先验的联合优化能力，而 Zhu et al. (2024) 仅考虑 $M=1$ 单孔合成；cVS 支持多反应孔混合模型并与现代蛋白/基因组语言模型无缝结合。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将 LLM 预训练-微调-后训练量化范式系统引入化学变分合成，思路简洁且直击离散优化痛点
- 实验充分度: ⭐⭐⭐⭐⭐ 横跨酶、多肽、抗体、启动子四类任务，兼具全面消融与近 $10^{15}$ 分子规模的湿实验测序验证
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义清晰、数学推导简洁、动机与实验层层递进，唯一小缺憾是正文缺少汇总精确数值的表格
- 价值: ⭐⭐⭐⭐⭐ 显著拓展了低容量合成硬件制造高质多样 PB 级生物文库的能力，对闭环 AI 生物实验具有极高实用价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Diffusion Alignment as Variational Expectation-Maximization](../../ICLR2026/computational_biology/diffusion_alignment_as_variational_expectation-maximization.md)
- [\[ICML 2026\] From Feasible to Practical: Pareto-Optimal Synthesis Planning](../../ICML2026/computational_biology/from_feasible_to_practical_pareto-optimal_synthesis_planning.md)
- [\[ICLR 2026\] Continuous Multinomial Logistic Regression for Neural Decoding](../../ICLR2026/computational_biology/continuous_multinomial_logistic_regression_for_neural_decoding.md)
- [\[ICLR 2026\] Unified Biomolecular Trajectory Generation via Pretrained Variational Bridge](../../ICLR2026/computational_biology/unified_biomolecular_trajectory_generation_via_pretrained_variational_bridge.md)
- [\[ICLR 2026\] Riemannian Variational Flow Matching for Material and Protein Design](../../ICLR2026/computational_biology/riemannian_variational_flow_matching_for_material_and_protein_design.md)

</div>

<!-- RELATED:END -->
