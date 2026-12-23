---
title: >-
  [论文解读] LLM-PowerTrace: A Dataset of Time-Resolved GPU Power Traces for AI Compute
description: >-
  [ICLR 2027][LLM效率][GPU 功耗轨迹] 本文发布开源数据集 LLM-PowerTrace，以 100 ms 采样率记录 1,788 次微调与 405 次推理服务的单卡 GPU 功耗时间序列及完整配置元数据，并提出面向电网的动态指标与微调/推理功耗缩放定律（推理未见配置中位误差 1.3%–6.1%）。
tags:
  - "ICLR 2027"
  - "LLM效率"
  - "GPU 功耗轨迹"
  - "大语言模型效率"
  - "电力系统影响"
  - "缩放定律"
  - "推理与微调基准"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_efficiency/llm-powertrace_a_dataset_of_time-resolved_gpu_power_traces_for_ai_compute/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_efficiency/llm-powertrace_a_dataset_of_time-resolved_gpu_power_traces_for_ai_compute/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LLM-PowerTrace: A Dataset of Time-Resolved GPU Power Traces for AI Compute

**会议**: ICLR 2027  
**arXiv**: [2610.38315](https://arxiv.org/abs/2610.38315)  
**OpenReview**: [https://openreview.net/forum?id=kEzHZvnAee](https://openreview.net/forum?id=kEzHZvnAee)  
**代码**: [https://systems-power-review.github.io/training-power-trace-explorer/](https://systems-power-review.github.io/training-power-trace-explorer/)  
**领域**: LLM效率  
**关键词**: GPU 功耗轨迹, 大语言模型效率, 电力系统影响, 缩放定律, 推理与微调基准  
**网页版**: [https://papernotes.org/ICLR2027/llm_efficiency/llm-powertrace_a_dataset_of_time-resolved_gpu_power_traces_for_ai_compute/](https://papernotes.org/ICLR2027/llm_efficiency/llm-powertrace_a_dataset_of_time-resolved_gpu_power_traces_for_ai_compute/)  

## 一句话总结
本文发布开源数据集 LLM-PowerTrace，以 100 ms 采样率记录 1,788 次微调与 405 次推理服务的单卡 GPU 功耗时间序列及完整配置元数据，并提出面向电网的动态指标与微调/推理功耗缩放定律（推理未见配置中位误差 1.3%–6.1%）。

## 研究背景与动机
AI 数据中心已成为增长最快的电力负荷来源之一，但其对配电设施与电网的冲击远不止于总能耗。现代 AI 集群会让成千上万张加速器在计算受限、访存受限、通信受限与空闲状态之间高度同步地切换，在亚秒到分钟尺度上引发剧烈的功率峰谷与爬坡波动——例如 2024 年 7 月北弗吉尼亚单次输电故障就导致约 1,500 MW 数据中心负荷几乎同时脱网。然而，现有 LLM 能耗基准（如 Words to Watts、ML.ENERGY、MLPerf Power）大多只报告焦耳/token、单次查询能耗或整次运行总能耗等汇总标量，几乎不公开原始时间序列；而 BurstGPT 这类服务日志只有请求到达时间却无功耗测量，MIT Supercloud 等集群遥测则混杂异构用户任务，缺乏受控的 LLM 配置标签。

这一数据空白使研究者无法把「模型结构、并发度、量化精度、并行策略、到达分布」与「瞬时功率波形、爬坡速率、跨卡同步性」直接建立因果联系。过去之所以难以补齐，是因为需要同时跨越 ML 系统工程与电力系统建模两套语境：既要在多代 NVIDIA GPU 上系统性地执行单因素受控扫描并同步记录高精度遥测与请求时间线，又要把底层功耗波形翻译成电网与数据中心运维可使用的量化指标与可外推解析模型。

随着开源 LLM 家族（Gemma、Llama、Qwen、DeepSeek、Mistral/Mixtral）以及 vLLM、SGLang 等标准化服务框架成熟，构建配置标注完备、可复现的跨平台功耗波形基准成为可能。本文的**核心 idea：通过系统性的受控配置扫描采集 100 ms 级单卡 GPU 功耗轨迹与执行事件日志，围绕「工作负载-执行配置-硬件平台」三层因素定义面向电网的动态指标，并分别建立基于解析 FLOPs 的微调能耗缩放定律与饱和型推理功耗缩放定律，实现向未测量配置与真实流量波形的定量外推。**

## 方法详解

### 整体框架
LLM-PowerTrace 的整体流程围绕「受控数据采集 → 面向电网的波形表征 → 缩放定律与解析模型校准」三阶段展开。输入端覆盖微调（Transformers + Accelerate）与推理服务（vLLM，另含 SGLang 分离式服务校准集）两类任务，在 L40S、A100、H100、H200 四代 GPU 上按单因素受控扫描记录 100 ms 级单卡功耗与时间戳事件；中间层提取能耗、功率分位数、99 分位爬坡率、谱熵与跨卡同步因子五类电网指标，揭示三层因素对波形的影响；输出端利用轨迹数据拟合微调能耗缩放定律、推理饱和功耗缩放定律，并校准 prefill-decode 分离式推理的容量与功耗解析模型。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["受控配置输入<br/>工作负载 + 执行策略 + GPU 平台"] --> B["多平台高分辨率轨迹采集<br/>1,788 微调 + 405 推理 (100 ms)"]
    B --> C["面向电网的动态指标体系<br/>能耗 / 分位数 / 爬坡 / 谱熵 / 同步性"]
    C --> D["微调 FLOPs 能耗缩放定律<br/>计算量 + 步级固定开销摊销"]
    C --> E["推理饱和功耗缩放定律<br/>并发/模型/长度/时钟/量化联合建模"]
    C --> F["分离式推理模型校准<br/>Prefill-Decode 容量与总功耗验证"]
    D --> G["未见配置外推与真实流量预测"]
    E --> G
    F --> G
```

### 关键设计

**1. 多平台高分辨率轨迹采集：打通配置、事件与 100 ms 单卡功耗**

针对现有基准只有汇总能耗或缺少受控标签的痛点，数据集分为微调与推理两大子集并实施单因素受控扫描。微调子集共 1,788 次运行，在 L40S、A100、H100、H200（主集合每节点 4 张同构 GPU）上使用 Alpaca 数据集（最多 52K 样本），覆盖 Gemma 1–4、Llama 2/3.x、Qwen2/3、DeepSeek、Mistral/Mixtral 等稠密与 MoE 模型，扫描微调方式（Full、LoRA、QLoRA）、微批次大小（1–32）、序列长度（128–2048）、梯度累积与检查点间隔（1–16）、精度（BF16/FP16/4-bit NF4）及并行策略（DP 与层间 MP），通过 `nvidia-smi` 以标称 100 ms 间隔采集单卡瞬时功耗、SM 频率与利用率。

推理子集共 405 次完整服务运行，使用 vLLM 在 A100、H100、H200 上服务 Qwen3（0.6B–32B 稠密与 30B-A3B MoE）及 Llama-3.1（8B、70B），在张量并行度 TP 1/2/4 下分别扫描最大并发度（1–256）、锁定 SM 时钟（345–1980 MHz）、权重与 KV 缓存量化（BF16/FP8/GPTQ-INT4）、输入/输出长度组合以及到达模式（闭环固定并发、泊松到达、BurstGPT 真实流量回放）。采集器通过 DCGM 每 100 ms 同步轮询节点全部 GPU 的功耗（field 155）、硬件累计能耗（field 156）、时钟与活动计数器，并将每条请求的时间线与功耗波形对齐。作者同时提供了在线交互浏览器与自动校验管道，支持社区按统一格式扩展轨迹。

**2. 面向电网的动态指标体系：从平均能耗转向峰谷、爬坡与同步性**

平均能耗与焦耳/token 无法反映数据中心配电与电网调频最关心的短时冲击。论文针对单卡功耗 $P_i(t)$ 与节点总功耗 $P_\Sigma(t)=\sum_{i=1}^G P_i(t)$ 定义了五类指标：能耗（总能耗 $E$ 与单 token 能耗 $e_{\mathrm{tok}}$）、功率水平（均值 $\bar{P}$ 与抗离群点的 5%/95% 分位数）、爬坡速率（时间滞后 $\Delta$ 下绝对变化率 $|R_\Delta(t)|=|P(t)-P(t-\Delta)|/\Delta$ 的 99 分位数 $R_\Delta^{(0.99)}$）、时序规律性以及跨卡同步性。

其中，时序规律性通过去均值功耗序列的 FFT 功率谱归一化分布 $p_k$ 计算归一化谱熵 $H_{\mathrm{spec}} = -\sum_{k=1}^K p_k \log p_k / \log K$，值越低表示功率能量集中在少数周期频率（如规则的梯度累积或检查点周期），越高表示波动更随机。跨卡同步性衡量多卡爬坡是同相叠加还是相互抵消：

$$\Gamma_{\Delta} = \frac{R_{\Delta}^{(0.99)}\!\left(\sum_{i=1}^{G} P_i\right)}{\sum_{i=1}^{G} R_{\Delta}^{(0.99)}(P_i)}$$

当 $\Gamma_{\Delta}$ 接近 1 时，节点内各卡同时剧烈升降，节点级爬坡等于单卡爬坡之和。实测张量并行推理的 1 s 同步因子中位数达 0.93（范围 0.76–1.01），说明多卡并发推理的瞬时冲击在节点级几乎完全叠加。

**3. 微调 FLOPs 能耗缩放定律：解耦计算做功与步级固定开销**

为了在不重新实测的情况下外推到更大模型或不同批次/序列长度，作者先根据 Transformer 架构（含 GQA、门控 MLP、滑动窗口注意力与 MoE 激活专家）以及微调方法（Full 反向约 2 倍前向 GEMM，LoRA/QLoRA 冻结主干仅算激活梯度与适配器梯度）解析推导单个优化器步的矩阵乘法计算量 $F_{\mathrm{step}} \propto A B_\mu (N_{\mathrm{act}} S + \kappa_{\mathrm{att}} L d_{\mathrm{model}} S^2)$。在固定硬件与执行配置下，实测步级能耗与解析 FLOPs 呈高度仿射关系（H200 QLoRA 校准 $R^2=0.992$），除以步内处理 token 数 $A B_\mu S$ 后得到单 token 能耗缩放律：

$$e_{\mathrm{tok}} = \frac{E_{\mathrm{step}}}{A B_{\mu} S} \sim c_1 N_{\mathrm{act}} + c_2 S + \frac{c_3}{A B_{\mu} S}$$

该式直观地把单 token 能耗拆为三项：随激活参数量线性增长的线性层计算成本、随序列长度线性增长的二次注意力分摊成本，以及随总批次 token 数反比衰减的步级固定开销。同时，结合 $E_{\mathrm{step}}=\bar{P}_{\mathrm{step}} T_{\mathrm{step}}$，一旦平均功率逼近硬件持续功耗包络 $P_{\mathrm{sat},H}$，额外计算量不再推高功率，而是几乎完全转化为更长的单步执行时间。

**4. 推理饱和功耗缩放定律：以在途请求数驱动瞬时波形预测**

与固定迭代结构的微调不同，推理服务的功率随在途活跃请求数 $n(t)$ 动态起伏，且接近设备 TDP 上限时呈强非线性饱和——简单幂律在轻载与重载间会严重失真（留一模型/并发外推误差 0.239）。作者通过 8 步严格的前向特征筛选与联合拟合，建立基于 Logistic 饱和函数 $\sigma(z)=1/(1+e^{-z})$ 的瞬时节点功耗定律：

$$P(t) = G P_{0,H} + \mathbf{1}[n(t)>0]\, G S_H \phi(f) m_{\mathrm{KV}} \sigma\!\big(z(t)\big)$$

其中 $P_{0,H}$ 为实测加载模型后的单卡空闲功耗，$S_H$ 为平台功耗跨度，$\phi(f)=e^{\beta \ell_f + \beta_2 \ell_f^2}$ 刻画锁定 SM 时钟的非线性缩放，$m_{\mathrm{KV}}$ 为 FP8 KV 缓存缩放因子（0.967），负载指数 $z(t)=\theta_H + \delta \ell_N + \gamma_1 \ell_n(t) + \gamma_2 \ell_n(t)^2 + b_{\mathrm{len}} \ell_L + b_w$ 在对数尺度上综合了单卡激活参数量（$\ell_N=\log(N_{\mathrm{act}}/(8G))$）、在途请求数（$\ell_n=\log(n(t)/32)$）、解码平均上下文长度（$\ell_L=\log((\mathrm{ISL}+\mathrm{OSL}/2)/512)$）以及 Hopper 平台上的权重精度偏移 $b_w$（FP8 为 -0.814，INT4 为 -0.918；A100 因缺乏原生 FP8 Tensor Core、经 Marlin 核反量化反增耗电而不加该项）。由于模型直接输出瞬时功率轨迹，请求到达过程仅通过 $n(t)$ 进入，即可同步推导平均功耗、95 分位峰值与 1 s 波形。

**5. 分离式推理模型校准：验证轨迹对系统解析建模的支撑力**

为检验数据集在新型服务架构中的实用性，作者还基于 SGLang 在 H200 上采集了 prefill-decode 分离式部署的校准轨迹（固定长度以及 Mooncake、Azure 真实对话长度分布），用 905 条 prefill 与 781 条 decode 单卡观测一次性拟合出计算/带宽利用率及角色级分段线性功耗斜坡，然后在不针对具体部署重调参数的情况下直接预测 24 种 $x\mathrm{p}\,y\mathrm{d}$ 实例配比的服务容量与总 GPU 功耗，验证了统一标定跨分布泛化的可行性。

## 实验关键数据

### 主实验

下表汇总了本文三类核心建模验证的定量精度：微调能耗缩放定律校准（H200 QLoRA）、冻结推理功耗缩放定律在拟合集与多个严格留出集上的表现，以及分离式推理跨 24 种部署的统一校准误差。

| 任务 / 评测集 | 样本数 $n$ | 关键指标 | 结果 | 备注 |
|---|---|---|---|---|
| 微调：步级能耗 vs FLOPs（H200 QLoRA） | — | $R^2$ | 0.992 | 去除检查点后近乎严格仿射 |
| 微调：$e_{\mathrm{tok}}$ vs 批次 / 序列长度 / 模型规模 | — | $R^2$ | 0.997 / 1.000 / 0.940 | 留一水平外推基本落在 $\pm 5\%$ 内 |
| 推理缩放律：拟合集（平均功耗） | 253 | 中位绝对误差 / $\le 5\%$ 占比 | 2.7% / 68% | 偏差 +0.1% |
| 推理缩放律：自由长度生成（留出） | 9 | 中位绝对误差 / $\le 5\%$ 占比 | 4.6% / 78% | 偏差 -3.5% |
| 推理缩放律：泊松到达 2 分钟片段（留出） | 120 | 中位绝对误差 / $\le 5\%$ 占比 | 2.3% / 100% | 基于逐请求日志重建 $n(t)$ |
| 推理缩放律：BurstGPT H200 平均功耗（留出） | 25 | 中位绝对误差 / $\le 5\%$ 占比 | 2.3% / 68% | 1 s 预测轨迹中位相关系数 0.83 |
| 推理缩放律：BurstGPT Llama-3.1-70B（留出） | 10 | 中位绝对误差 / $\le 5\%$ 占比 | 2.4% / 100% | 跨未见模型家族外推 |
| 推理缩放律：BurstGPT H100 锁频（留出） | 23 | 中位绝对误差 / $\le 5\%$ 占比 | 6.1% / 39% | 锁频主机误差相对较高 |
| 分离式推理：Fixed / Mooncake / Azure | 各 24 部署 | 容量 MAPE / 总功耗 MAPE | 1.25%/2.28%、3.15%/2.35%、1.68%/2.23% | SGLang on H200，共享一套标定参数 |

### 消融实验

推理缩放定律在构建阶段对每一项函数形式进行了严格的留出 RMS 消融（对数空间 $\log(\bar{P}-G P_{0,H})$），以下列出关键步骤的候选形式对比（主评分为各项留出测试的均值，越低越好）：

| 构建步骤与候选形式 | 参数量 $k$ | 主评分 (留出 RMS) | 说明 |
|---|---|---|---|
| Step 1：幂律（线性负载） | 5 | 0.239 | 高并发逼近功率上限时严重失真 |
| Step 1：饱和 Logistic（线性负载） | 8 | 0.196 | 引入饱和包络显著降低误差 |
| Step 1：饱和 Logistic + 二次负载项（采用） | 9 | **0.110** | 留一模型 0.107，1–64→128–256 外推 0.114 |
| Step 2：TP 复用 $\alpha=-\delta$（采用） | 3 | **0.170** | 等效为单卡持有 $1/G$ 模型，优于自由指数 0.178 |
| Step 3：时钟项放 $z$ 内（线性 / 二次） | 2 / 3 | 0.332 / 0.222 | 改变饱和前斜率但无法缩放上限 |
| Step 3：时钟项乘在 $S_H$ 上（二次，采用） | 3 | **0.057** | 降频直接缩放功率上限，误差大幅下降 |
| Step 4：无长度项 vs 解码平均上下文（采用） | 3 vs 4 | 0.086 → **0.0577** | $\mathrm{ISL}+\mathrm{OSL}/2$ 略优于总长度 0.0583 |
| Step 5：H200 FP8 / INT4 权重放 $z$ 内（采用） | — | 0.197→**0.032** / 0.232→**0.025** | 显著优于无该项（$p=0.012 / 0.015$）；A100 不显著故省略 |

### 关键发现
- **到达过程是推理爬坡的最大驱动因素**：在相同模型与硬件（Qwen3-32B, 2×H200）下，将 BurstGPT 稳态段切换为突发段，5%–95% 功率带宽从约 20 W 暴涨至 1,100 W，99 分位 1 s 爬坡率从 35 W/s 飙升约 20 倍至 738 W/s；泊松到达在 $\le 1$ req/s 时爬坡超过 330 W/s，而达到 $\ge 2$–4 req/s 保持忙碌后爬坡回落近 10 倍至 29–73 W/s。
- **功率饱和导致爬坡率非单调**：在 18 组并发扫描中有 12 组的爬坡率在中低并发（8–64 请求）达到峰值，高并发或 2,048 token 长提示将 GPU 压在功率上限附近，反而压缩了波动空间（长提示爬坡仅 20 W/s，低于短提示的 39–56 W/s）。
- **能效优化与电网友好并不总是一致**：H100 锁频扫描显示单 token 能耗在 1,200 MHz 达到最低（0.13 J/tok），但 99 分位爬坡率随频率从 8 W/s 单调升至 68 W/s；类似地，MoE（Qwen3-30B-A3B）比稠密 Qwen3-32B 单 token 能耗更低（0.29 vs 0.52 J/tok），但爬坡快 1.6 倍（76 vs 48 W/s）且谱熵更高（0.74 vs 0.58）；微调中 QLoRA 虽省显存，却因反量化开销执行更慢且能耗高于 Full 与 LoRA。
- **批处理与权重量化是降能耗主力，KV 量化影响微弱**：并发从 1 增至 256 可把单输出 token 能耗降低 17–72 倍；FP8 与 GPTQ-INT4 权重分别带来中位 30% 与 39% 的单 token 能耗降幅，而 FP8 KV 缓存中位仅降 2.7%（最多 5%）。

## 亮点与洞察
- **把电力系统视角系统性地引入 LLM 基准**：论文没有停留在「焦耳/token」的传统 ML 效率视角，而是定义了 99 分位爬坡率、谱熵与跨卡同步因子 $\Gamma_\Delta$，直接揭示了张量并行下多卡爬坡近乎完全同相叠加（中位 0.93）与突发流量 20 倍爬坡冲击等对数据中心配电和电网调频至关重要的现象。
- **推理饱和缩放定律的物理可解释性与高外推力**：用 Logistic 饱和函数统一刻画模型规模、并发、上下文长度与量化如何沿同一条包络曲线把 GPU 推向 TDP 上限，并区分「进负载指数 $z$」与「乘在功率跨度 $S_H$」的物理机制（如锁频和 FP8 KV 缓存缩放上限，而 Hopper 权重量化仅减轻有效负载），仅凭 13 个共享连续参数即可在未见 BurstGPT 流量上达到 2.3% 平均功耗误差与 0.83 的 1 s 波形相关性。
- **可复用的数据与社区扩展范式**：将 100 ms 遥测与逐请求时间线、完整运行配置绑定发布，并配套交互式探索工具与自动验证管道，这种受控扫描 + 统一 Schema 的做法可直接迁移至多节点预训练、投机解码、异构集群调度等更广泛的绿色计算与电网交互研究。

## 局限与展望
- **传感器平滑与亚 100 ms 盲区**：微调使用 `nvidia-smi`、推理主集使用 DCGM field 155（平滑平均功率），且 A100/H100 板载传感器存在采样窗口平均效应，会衰减亚秒级短时尖峰；作者计划在后续版本全面改用 DCGM field 157 瞬时功耗。
- **缩放定律的若干薄弱环节**：推理缩放定律对张量并行的拟合最弱（高估 4.8%–8.7%），对闭环下的 Llama-3.1-70B 高估 10.4%，且由于 $S_H$ 为自由拟合参数，H200 预测上限（725 W）略高于 700 W TDP；此外该模型无法捕捉满载闭环下由批次轮换（batch turnover）引发的内部爬坡，且系数绑定于 vLLM 与已测平台。
- **尺度与系统边界仍待扩展**：当前微调仅覆盖单节点 4 卡，尚未包含跨节点大规模预训练（涉及 InfiniBand/NVLink 跨机集合通信同步波动）、整机/机房级功耗（CPU、内存、冷却与电源损耗），以及关闭 chunked prefill、投机解码等现代推理策略，这些均是极具价值的后续方向。

## 相关工作与启发
- **vs ML.ENERGY (Chung et al., 2025) / Words to Watts (Samsi et al., 2023)**：前者自动化评测了多种推理配置下的汇总能耗（焦耳/token），但未释放高分辨率时间序列；本文以 100 ms 采样公开原始单卡波形并同时覆盖微调与推理，使峰值、爬坡与同步性分析成为可能。
- **vs BurstGPT (Wang et al., 2025)**：BurstGPT 提供了真实的 LLM 请求到达与长度分布日志，但缺乏配套硬件功耗数据；本文直接回放 BurstGPT 的稳态与突发窗口，补齐了从真实到达过程到 GPU 功率波形的缺失一环。
- **vs MIT Supercloud (Samsi et al., 2021)**：MIT Supercloud 同样提供 100 ms 级单卡遥测，但来自异构无控用户作业，难以归因；本文通过单因素受控配置扫描与完整元数据标注，使因果分析与缩放定律拟合成为可能。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统性地发布覆盖微调与推理、配置标注完备的 100 ms 级 GPU 功耗时间序列基准，并建立面向电网的指标与双场景缩放定律。
- 实验充分度: ⭐⭐⭐⭐⭐ 2,193 次受控运行横跨四代 GPU、五大主流开源 LLM 家族与全套微调/服务旋钮，留出验证与分离式服务校准扎实且诚实披露局限。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰，三层因素框架与物理直觉贯穿全文，附录推导、超参、质检标记与异常主机排除透明规范。
- 价值: ⭐⭐⭐⭐⭐ 为 AI 系统能效优化、数据中心配电规划与电网负荷预测架起稀缺的开源数据桥梁，具有长期社区基础设施价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] WarmServe：一次加载多模型的 GPU 预热机制](../../ICML2026/llm_efficiency/warmserve_enabling_one-for-many_gpu_prewarming_for_multi-llm_serving.md)
- [\[ICLR 2027\] LT2: Linear-Time Looped Transformers](lt2_linear-time_looped_transformers.md)
- [\[ICLR 2027\] Learning to Predict Distributions over Weight Updates for Test-Time Adaptation](learning_to_predict_distributions_over_weight_updates_for_test-time_adaptation.md)
- [\[NeurIPS 2025\] On the Expressive Power of Mixture-of-Experts for Structured Complex Tasks](../../NeurIPS2025/llm_efficiency/on_the_expressive_power_of_mixture-of-experts_for_structured_complex_tasks.md)
- [\[ICML 2026\] FOCUS: DLLMs Know How to Tame Their Compute Bound](../../ICML2026/llm_efficiency/focus_dllms_know_how_to_tame_their_compute_bound.md)

</div>

<!-- RELATED:END -->
