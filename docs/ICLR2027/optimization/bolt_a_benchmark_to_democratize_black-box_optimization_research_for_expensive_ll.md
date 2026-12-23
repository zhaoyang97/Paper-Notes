---
title: >-
  [论文解读] BoLT: A Benchmark to Democratize Black-box Optimization Research for Expensive LLM Tasks
description: >-
  [ICLR 2027][优化/理论][黑盒优化] 本文提出面向现代大语言模型（LLM）流水线优化的黑盒优化基准 BoLT，基于 2.2 万余次真实 LLM 训练与评测构建了涵盖 LoRA 超参优化、数据配比、提示词优化与多卡并行配置的四大任务族（共 13 个问题实例），通过轻量级代理仿真器与查表数据集让研究者在几乎零算力成本下复现并评估贝叶斯优化等黑盒优化方法。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "黑盒优化"
  - "贝叶斯优化"
  - "大语言模型基准"
  - "多保真度优化"
  - "代理模型仿真器"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/bolt_a_benchmark_to_democratize_black-box_optimization_research_for_expensive_ll/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/bolt_a_benchmark_to_democratize_black-box_optimization_research_for_expensive_ll/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# BoLT: A Benchmark to Democratize Black-box Optimization Research for Expensive LLM Tasks

**会议**: ICLR 2027  
**arXiv**: [2605.17000](https://arxiv.org/abs/2605.17000)  
**OpenReview**: [https://openreview.net/forum?id=jRLlZdU76s](https://openreview.net/forum?id=jRLlZdU76s)  
**代码**: [https://github.com/chewwt/bolt](https://github.com/chewwt/bolt)  
**领域**: 优化/理论  
**关键词**: 黑盒优化, 贝叶斯优化, 大语言模型基准, 多保真度优化, 代理模型仿真器  
**网页版**: [https://papernotes.org/ICLR2027/optimization/bolt_a_benchmark_to_democratize_black-box_optimization_research_for_expensive_ll/](https://papernotes.org/ICLR2027/optimization/bolt_a_benchmark_to_democratize_black-box_optimization_research_for_expensive_ll/)  

## 一句话总结
本文提出面向现代大语言模型（LLM）流水线优化的黑盒优化基准 BoLT，基于 2.2 万余次真实 LLM 训练与评测构建了涵盖 LoRA 超参优化、数据配比、提示词优化与多卡并行配置的四大任务族（共 13 个问题实例），通过轻量级代理仿真器与查表数据集让研究者在几乎零算力成本下复现并评估贝叶斯优化等黑盒优化方法。

## 研究背景与动机
在 LLM 的训练与推理管线中，超参数选择、多域数据配比、提示词设计以及多 GPU 并行策略都会显著影响最终性能与算力开销，但在工程实践中往往依赖人工启发式或粗粒度网格搜索，效率低下且容易陷入次优解。这类问题具有评估成本极高、观测存在随机噪声且无法获取解析梯度的典型特征，天然契合样本高效的贝叶斯优化（BO）与其他黑盒优化（BBO）方法。然而，现有 BBO 社区长期受制于高昂的算力门槛——验证一次真实 LLM 优化实验动辄消耗数十至数百 GPU 天——导致大量新算法仍只能在 Ackley、BBOB 等合成测试函数，或 HPOBench、YAHPO Gym、HPO-B 等面向传统机器学习模型的旧基准上进行评测。

这种评测脱节带来了双重困境：一方面，传统合成函数和小型 ML 基准无法反映现代 LLM 任务的真实结构难题，例如 LoRA 超参的混合变量空间、分阶段数据课程的单纯形约束与异方差噪声、高维离散提示词嵌入空间以及带显存 OOM 黑盒约束的多卡并行吞吐量平台期；另一方面，即便有研究者尝试在真实 LLM 上直接跑 BBO，也常因训练细节欠定义、随机种子方差大以及算力不可复现而难以横向比较不同算法。此前之所以缺少面向 LLM 的标准 BBO 基准，核心壁垒既在于大规模真机采样数据收集成本极高（本文共投入数百个 H200/GH200/H100/L40 GPU 天），也在于如何将连续混合空间与离散不可插值空间分别封装为既廉价又忠实于真机排序的评测接口。

借助成熟的多保真代理建模（emulator）范式与开源评测生态，本文得以将真实 LLM 评测轨迹沉淀为可复现、即插即用的 BoTorch 兼容基准。**核心 idea：围绕 LLM 研发全流程提炼出 HPO、DMO、PO、PCO 四大真实优化任务族，按搜索空间特性分别用实测数据训练的轻量级神经网络/核回归仿真器或完备查表数据集替代昂贵真机评估，并注入实测观测噪声与真机排序一致性验证，从而以极低成本打通 BBO 算法研究与现代 LLM 优化需求的鸿沟。**

## 方法详解

### 整体框架
BoLT 的核心工作流分为「离线真实数据构建与封装」和「在线低成本黑盒基准评测」两个阶段：首先在真实 GPU 集群上针对四类 LLM 核心决策问题执行大规模训练与推理评测，按任务结构分别训练确定性 MLP/核回归仿真器（用于连续/混合空间）或构建完备查表候选集（用于离散文本与硬件配置空间）；随后通过统一的 BoTorch 兼容 API 向各类 BO/BBO 算法暴露带实测噪声的目标值、多保真成本函数或黑盒显存约束，实现秒级可复现评测。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["真实 LLM 集群采样<br/>22k+ 次训练与评测"] --> B["四大 LLM 任务族建模<br/>HPO / DMO / PO / PCO"]
    B -->|连续与混合空间| C["高保真代理仿真器与噪声建模<br/>MLP 仿真器 + 实测/异方差噪声"]
    B -->|离散不可插值空间| D["完备查表数据集与离散适配<br/>PO 嵌入池 / PCO 吞吐与显存表"]
    C --> E["统一 BoTorch 评测接口与真机校准<br/>简单遗憾 / 超体积差 / 排序一致性"]
    D --> E
```

### 关键设计

**1. 四大 LLM 任务族建模：覆盖现代 LLM 流水线的五类核心黑盒优化挑战**

现有 BBO 基准大多局限于低维无约束或传统 ML 超参，无法检验算法在 LLM 真实结构下的短板。BoLT 将 LLM 生命周期中最关键的四个决策环节形式化为 13 个问题实例，系统覆盖混合变量、多保真度、多目标、异方差噪声、高维离散和黑盒约束六类挑战：
- **LoRA 超参数优化（HPO）**：在 OpenMathInstruct-2（100k 子集）上微调 Qwen3-4B/8B 并在 MATH-500 上评测，构成 7 维混合空间（连续学习率与 dropout、整数 batch size / LoRA rank / alpha / 层数、类别目标模块）。衍生出基础单保真 `HPO`、连续 token 预算保真 `HPO-MF-Cont`（8 维，token 数从 $10^5$ 到 $9.1\times 10^6$）和离散模型规模保真 `HPO-MF-Disc`（8 维，4B 低保真 vs. 8B 高保真）。
- **分阶段数据配比优化（DMO）**：在 Qwen3-4B 上用 TULU-3 的指令遵循、数学、代码三域数据做两阶段 SFT（0–5M 与 5M–10M tokens），搜索空间为双单纯形约束，衍生出三任务均分单目标 `DMO`、直接返回 IFEval / MATH-500 / MBPP+ 三维向量的多目标 `DMO-MO`，以及在 MATH-500 上引入输入相关噪声 $\sigma_{\text{DMO}}(x)$ 的异方差版本 `DMO-Het`。
- **提示词优化（PO）**：用 Qwen3-14B 生成并去重 5,014 条数学推理系统提示词（含经典方法提示词与 12 类元提示词），通过支持套娃表征学习（MRL）的 EmbeddingGemma 截断为 128、256、512、768 四个维度（`PO-{128,256,512,768}`），在 Qwen3-14B 非思考模式下以 MATH-500 准确率作为目标。
- **多卡并行配置优化（PCO）**：基于 NeMo 框架在 16×H100（Llama-2-7B）、32×GH200（Qwen3-14B）和 64×GH200（Qwen3-32B）上穷举合法的 8 维整数并行配置（DP/TP/PP/CP/SP、FSDP 阶段、bucket size、虚拟流水线块与梯度累积），最大化训练吞吐量 $f_{\text{PCO}}(x)$ 并满足归一化峰值显存黑盒约束 $c_{\text{PCO}}(x) < 0$（OOM 记为 $m_{\text{OOM}}=0.2$，其吞吐量取最近可行邻居值以保证代理可拟合）。

其中 DMO 的两阶段双单纯形搜索空间定义为：

$$\mathcal{X}_{\text{DMO}} \triangleq \left\{x \in \mathbb{R}_{\ge 0}^{6} \;\middle|\; \sum_{i=1}^{3} x_i = 1,\; \sum_{j=4}^{6} x_j = 1\right\}$$

**2. 高保真代理仿真器与噪声建模：在连续混合空间上复刻真实目标地形与随机性**

在 HPO 与 DMO 这类连续或混合空间中，若仅靠稀疏查表会严重扭曲局部梯度与连续松弛行为，而直接调用真机又成本不可承受。BoLT 采用「随机采样 + 双自适应采样」收集训练数据（HPO-8B 8,513 点、HPO-4B 7,970 点、DMO-4B 5,931 点）：一路最大化当前仿真器的梯度模长以加密剧烈变化区域，另一路最大化预测目标值以锚定高性能区域，再通过网络深度与宽度消融选定 3 层 1024 宽 MLP（HPO-4B/8B）与 3 层 512 宽 MLP（DMO-4B）。

为避免确定性代理掩盖 LLM 训练与评测的固有随机性，BoLT 对每个任务在 30–100 组配置上做 5 次重复真机评测以标定经验噪声标准差 $\sigma_N$（如 HPO 为 0.0290、DMO 为 0.0114）。对于 `DMO-Het`，则基于 100 组配置×5 次重复实验拟合拉普拉斯核岭回归（$\gamma=0.5$，10 折交叉验证选型）作为噪声仿真器，精准捕捉「低一阶段指令比例 + 高数学比例」区域方差显著偏大的异方差特征。多保真评估则通过仿射成本函数 $\lambda(x)=(1-\gamma)\cdot\mathrm{fid}(x)+\gamma$ 将单次查询归一化到最高保真成本为 1（`HPO-MF-Cont` 取 $\gamma=0.05$ 反映固定加载/评测开销，`HPO-MF-Disc` 按 4B/8B 每 token FLOPs 比取 $\gamma=0.53$）。

**3. 完备查表数据集与离散适配：解决不可插值空间评测并重构高维/约束 BO 基线**

对于提示词嵌入空间（PO）与多卡并行配置（PCO），在连续空间插值得到的向量无法解码为自然语言提示词，也不满足 GPU 拓扑整除约束，因此 BoLT 坚持使用完备真机查表池（PO 为 5,014 点，PCO-16/32/64 分别为 919/379/780 点）而非拟合黑盒代理，从根本上消除无效候选与代理偏差。

同时，针对现有连续空间高维与约束 BO 算法无法直接运行在离散池上的障碍，作者给出了通用的离散化适配方案 `dTuRBO`、`dBAxUS` 与 `dSCBO`：将连续信赖域超矩形替换为当前最优点周围的自适应 $k$ 近邻集合（初始 $k_{\text{init}}=\lfloor N/2\rfloor$，连续成功 $\tau_{\text{succ}}=3$ 次加倍、连续失败 $\tau_{\text{fail}}$ 次减半，dSCBO 按 ARD 长度尺度加权距离）；在单纯形约束的 DMO 信息论采集函数中改用对称 Dirichlet 采样生成可行候选集；并在 PCO 中引入基于通信与显存解析代价模型的 GP 均值先验（前 20 轮由先验主导，随后线性过渡至常数均值）。

**4. 统一 BoTorch 评测接口与真机校准：用简单遗憾与真机实测验证基准可迁移性**

为降低复用门槛，BoLT 将所有任务封装为统一 BoTorch 风格接口，直接暴露 `bounds` 与连续/离散/类别变量索引，单次查询耗时可忽略不计。在指标设计上，基准默认使用无噪真实目标下的对数简单遗憾 $\log(f^* - \max_{t'\le t} f(x_{t'}))$（多目标用对数超体积差），并在附录中通过五折分半稳定性检验（Spearman $\rho$：简单遗憾 0.709 vs. 归一化观测遗憾 0.505）证明简单遗憾能有效消除观测噪声对算法排名的乐观偏差。

更关键的是，为验证「仿真器上胜出的算法在真机上是否依然胜出」，作者在 HPO、DMO、DMO-Het 上额外投入 73 个 H200 GPU 天与 32+ 个 L40 GPU 天，进行了 50 轮×5 种子的真机在环 BBO 对比，同时在真机 BBO 实际访问的高性能密集区域单独检验仿真器拟合度，确认代理结论具备可靠的真机迁移性。

## 实验关键数据

### 主实验
下表汇总了各代理仿真器在 Sobol 留出测试集以及真机 BBO 实际查询轨迹上的拟合质量（Table 3 与 Table 7）：

| 仿真器 / 评测集 | 覆盖问题 | 目标指标 | 训练集/测试集 Spearman $\rho$ | 训练集/测试集 $R^2$ | 样本数（训练/测试）或 RMSE |
|---|---|---|---|---|---|
| **HPO-8B**（Sobol 测试集） | HPO / MF-Cont / MF-Disc (HF) | MATH-500 | 0.972 / **0.940** | 0.946 / **0.926** | 8,513 / 785 |
| **HPO-4B**（Sobol 测试集） | HPO-MF-Disc (LF) | MATH-500 | 0.956 / **0.907** | 0.936 / **0.786** | 7,970 / 819 |
| **DMO-4B**（Sobol 测试集） | DMO / DMO-MO / DMO-Het | IFEval / MATH / MBPP+ | 0.776–0.819 / **0.761–0.835** | 0.642–0.713 / **0.638–0.664** | 5,931 / 788 |
| **DMO-Noise**（10 折 CV） | DMO-Het | MATH-500 $\sigma$ | 0.826 / **0.598** (CV) | 0.611 / **0.298** (CV) | 100 配置 × 5 种子 |
| **真机 BBO 轨迹校验（DMO）** | DMO（798 查询点） | Mean (3 任务) | — / **0.73** [0.70, 0.77] | — / **0.60** [0.55, 0.63] | RMSE = **0.009** |
| **真机 BBO 轨迹校验（HPO）** | HPO（800 查询点） | MATH-500 | — / **0.66** [0.61, 0.70] | — / **0.50** [0.40, 0.58] | RMSE = **0.044** |

四大任务族上的主流 BO/BBO 算法横向基准结果汇总如下（HPO/DMO/PCO 为 10 种子均值，PO 为 5 种子均值；200 轮或 PCO 50/100 轮）：

| 任务族 | 问题实例 | 最强方法（200 轮或最终预算） | 关键基线对比与核心量化结果 |
|---|---|---|---|
| **HPO** | HPO / MF-Cont / MF-Disc | (MF-)GIBBON, UCB, LogEI, PES | GP-BO 整体显著优于 TPE / CMA-ES / BOHB / ASHA；TPE 仅在 <30 轮短预算领先，UCB($\beta=2$) 在 <10 轮领先 |
| **DMO** | DMO / DMO-MO / DMO-Het | TS, KG, LogNEI / NEHVI, JES_MO / LogNEI+MLHGP | 多目标上 NSGA-II（每轮 50 点）前 100 轮领先，100 轮后被每轮仅 1 点的 BO 反超；批大小 $q=5/10$ 几乎无损 |
| **PO** | PO-{128,256,512,768} | dTuRBO+LogNEI($q=5$), dBAxUS+LogNEI($q=5$) | 标准采集函数在 -3 至 -5 处停滞与随机无异；信赖域 + 批采样在几乎所有维度全部触及对数遗憾下界 $\approx -18.42$ |
| **PCO** | PCO-{16,32,64} | UCB-C+prior (16/64), LogNEIC+prior & cKG (32) | 加入并行解析先验后，PCO-16 最优命中率由 3–5/10 升至 7–8/10；PCO-64 上多数无先验方法甚至弱于随机搜索 |

### 消融实验
下表展示高维提示词优化（PO）中批采样（$q=5$）与离散信赖域/子空间方法相对于 `LogNEI` 基线在第 200 轮的对数简单遗憾变化量（Table 15，负值越低越好；† 表示全部 5 个种子均触及下界 $\approx -18.42$）：

| 增强配置（基于 LogNEI） | PO-128 | PO-256 | PO-512 | PO-768 | 说明 |
|---|---|---|---|---|---|
| **+ 批采样 ($q=5$)** | $-8.67 \pm 7.75$ | $-8.23 \pm 7.61$ | $-8.40 \pm 7.54$ | $-8.85 \pm 7.67$ | 无需信赖域即可大幅降低遗憾，均值达约 $-12.5$ |
| **+ dTuRBO** | $-5.87 \pm 7.55$ | $-10.61 \pm 7.10$ | $-5.12 \pm 7.78$ | $-5.67 \pm 7.67$ | $k$-NN 局部搜索在全维度均带来稳定收益 |
| **+ dBAxUS** | $-0.43 \pm 1.09$ | $-2.27 \pm 6.57$ | $-10.82 \pm 6.72$ | $-5.99 \pm 7.38$ | 低维嵌入冗余度低（PO-128 需 74.2% 主成分解释 95% 方差）导致失效 |
| **+ dTuRBO + $q=5$** | **$-14.05 \pm 0.63$†** | **$-13.61 \pm 0.46$†** | **$-13.78 \pm 0.41$†** | **$-14.09 \pm 0.87$†** | 全维度 5/5 种子收敛至全局最优提示词（81.0% MATH-500） |
| **+ dBAxUS + $q=5$** | $-8.61 \pm 6.88$ | **$-13.61 \pm 0.46$†** | **$-13.78 \pm 0.41$†** | **$-14.09 \pm 0.87$†** | 高维（$\ge 256$）恢复与 dTuRBO+$q=5$ 齐平 |

### 关键发现
- **没有放之四海而皆准的单一赢家，算法表现高度依赖 LLM 任务的几何与统计结构**：虽然 GP 类 BO 普遍优于传统 HPO（TPE/CMA-ES/BOHB/ASHA）和进化算法（NSGA-II），且多出几秒的 GP 拟合耗时相比真实 LLM 训练微不足道，但在不同任务上胜出者截然不同（HPO 偏向 GIBBON/UCB/LogEI，DMO 偏向 TS/KG/LogNEI，PO 必须依赖信赖域或批采样，PCO 高度依赖领域先验）。
- **LLM 嵌入空间不满足传统高维 BO 的低维线性子空间假设**：PCA 分析表明 PO-128 需要 74.2% 的主成分才能解释 95% 的方差，导致基于随机线性投影的 `dBAxUS` 在 128 维显著落后于直接在原空间做 $k$-NN 局部搜索的 `dTuRBO`，直到 512/768 维出现冗余后才追平。
- **多保真代价缩放与并行平台期暴露了现有 BO 的两类痛点**：在多保真 HPO 中，仿射成本权重 $\alpha$ 对 PES、UCB 等算法影响极大且无通用设定法则；在 PCO-16（16/632 个配置在最优 2.5% 内）与 PCO-64（6/560 个配置在 2.5% 内，次优仅差 0.6%）的平坦近优平台期上，无先验 BO 极易过早陷入局部开发而停滞，而连续空间设计的 CMES-IBO 在离散池上甚至将 81%–87% 的预算浪费在重复查询已观测点上。
- **仿真器排序可迁移至真实 LLM 训练，但异方差噪声模型存在放大效应**：真机在环验证表明，HPO 在约 30 轮后、DMO 在约 20 轮后，仿真器与真机的算法排序高度一致（均呈现 LogNEI $\gg$ UCB $\gg$ TS $\gg$ Random）；唯一明显偏差出现在 DMO-Het 中低估了 UCB，原因是噪声模型的微小误差会在置信上界中被放大。

## 亮点与洞察
- **兼顾「真机真实性」与「秒级复现性」的混合基准范式**：论文没有盲目对所有任务套用神经网络代理，而是按搜索空间可插值性明确划分——连续/混合空间用梯度与峰值双自适应采样训练的 MLP 仿真器 + 实测噪声，离散不可解码空间（提示词、多卡并行拓扑）用完备真机查表池。这种工程取舍避免了「垃圾进、垃圾出」的虚假代理问题，值得后续系统优化基准直接复用。
- **批采样在 LLM 高维提示词优化中的独立增益**：一个反直觉的「啊哈」发现是，即便不加任何信赖域约束，仅仅将 `LogNEI` 改为批大小 $q=5$ 的贪心并行采集，就能将 PO 全维度的对数遗憾从 $-3\sim -5$ 骤降至约 $-12.5$。这说明并行采集不仅能利用多卡缩短墙钟时间，还能通过强制单轮探索多样性打破高维 GP 的局部停滞。
- **真机在环轨迹校验弥补了静态测试集评估的盲区**：多数代理基准只在均匀随机测试集上汇报 $R^2$，但 BO 算法实际会将绝大部分查询集中在最优点附近的小区域。本文专门提取真实 BBO 跑出来的查询点重新检验仿真器的 $\rho$、$R^2$ 和 RMSE，并额外跑了 50 轮真机在环排序对比，为「代理基准是否可信」树立了新的验证标准。
- **可迁移的离散化 BO 改造模板**：文中将 TuRBO、BAxUS、SCBO 的连续超矩形信赖域改写为「自适应 $k$-NN 候选子集（带 ARD 距离加权）」，并将单纯形约束与 Dirichlet 采样结合进信息论采集函数，这套适配方法可直接迁移至分子筛选、代码片段检索、检索增强配置调优等离散结构化黑盒任务。

## 局限与展望
- **为控制采样预算所做的训练与推理截断**：作者坦言，为在有限算力内跑完 2.2 万余次真实实验，HPO 仅使用答案监督而未包含长思维链（CoT），PO 将最大生成长度限制在 1,024 tokens（远低于 Qwen3 官方 32,768 设定）且采用非思考模式，DMO 单阶段仅 5M tokens。虽然搜索空间的数学结构具有普适性，但最优配置的具体落点未必直接等同于长 CoT 大预算生产环境。
- **DMO 仿真器拟合度与噪声样本量仍有提升空间**：相比 HPO-8B 高达 0.926 的测试集 $R^2$，DMO-4B 的测试集 $R^2$ 处于 0.638–0.664 区间，且 DMO-Het 的噪声模型仅基于 100 个配置拟合（高噪声端存在一定低估），导致真机与仿真器在 DMO-Het 上对 UCB 的排序出现偏差。
- **覆盖任务与模型代际的可扩展性**：当前实验集中在 Qwen3-4B/8B/14B/32B 与 Llama-2-7B，尚未纳入 MoE 架构或超大规模预训练场景；未来可沿着同一接口扩展至推理阶段解码超参（temperature / top-p / 推测解码参数）、RLHF 奖励权重调优、上下文相关（contextual）黑盒优化以及离散-连续联合提示词生成。

## 相关工作与启发
- **vs HPOBench / YAHPO Gym / HPO-B**: 这些经典代理/查表基准推动了传统 ML 与中小规模深度学习的 HPO 研究，但缺乏高维嵌入离散空间、双单纯形分阶段数据配比以及 GPU 显存 OOM 黑盒约束等现代 LLM 特有结构；BoLT 将这一成功范式全面升级到了 LLM 研发管线。
- **vs BBOB / COCO / EXPObench**: 合成函数与经典工程基准便于理论分析但与 LLM 实际地形（如 PCO 的近优平台期、LLM 嵌入的弱线性可压缩性）差距悬殊；BoLT 通过实测数据揭示了标准高维/约束 BO 在真实 LLM 地形上的失效模式。
- **vs DUET / ZOPO / INSTINCT / Hemachandra et al. (2026)**: 这些工作分别在数据配比、提示词优化或并行训练单点上展示了 BO 用于 LLM 的潜力，但各自搭建私有评测管线、难以横向复用；BoLT 将这四条分散的探索汇集成统一、开源、低成本的标准试验场。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首个系统覆盖现代 LLM 全流程四大任务族与多类 BO 核心难题的黑盒优化基准，问题形式化与混合封装设计扎实。
- 实验充分度: ⭐⭐⭐⭐⭐ 投入数百 GPU 天采样并系统评测数十种 BO/BBO 基线，且难得地补齐了真机在环迁移验证、轨迹局部拟合校验与墙钟开销分析。
- 写作质量: ⭐⭐⭐⭐☆ 脉络清晰，问题设定、实验洞察与附录复现细节详尽，图文对照直观（正文个别图号引用略有笔误，不影响理解）。
- 价值: ⭐⭐⭐⭐⭐ 显著降低了 BBO 社区切入现代 LLM 优化研究的算力门槛，对后续高维离散 BO、噪声感知 BO 与先验融合研究具有很高的长期复用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Search Hardness-Aware LLM-Based Problem Formulation for Expensive Simulation-Driven Design](search_hardness-aware_llm-based_problem_formulation_for_expensive_simulation-dri.md)
- [\[ICLR 2026\] Online Black-Box Prompt Optimization with Regret Guarantees under Noisy Feedback](../../ICLR2026/optimization/online_black-box_prompt_optimization_with_regret_guarantees_under_noisy_feedback.md)
- [\[AAAI 2026\] Instance Generation for Meta-Black-Box Optimization through Latent Space Reverse Engineering](../../AAAI2026/optimization/instance_generation_for_meta-black-box_optimization_through_latent_space_reverse.md)
- [\[ICLR 2026\] HeuriGym: An Agentic Benchmark for LLM-Crafted Heuristics in Combinatorial Optimization](../../ICLR2026/optimization/heurigym_an_agentic_benchmark_for_llm-crafted_heuristics_in_combinatorial_optimi.md)
- [\[ICLR 2027\] Online Automated Algorithm Design with Large Language Models](online_automated_algorithm_design_with_large_language_models.md)

</div>

<!-- RELATED:END -->
