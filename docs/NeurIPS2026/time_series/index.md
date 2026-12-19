---
title: >-
  NeurIPS2026 时间序列论文汇总 · 15篇论文解读
description: >-
  15篇NeurIPS2026的时间序列方向论文解读，涵盖时序预测、压缩/编码、少样本学习、异常检测、图神经网络、Agent等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想。
tags:
  - "NeurIPS2026"
  - "时间序列"
  - "论文解读"
  - "论文笔记"
  - "时序预测"
  - "压缩/编码"
  - "少样本学习"
  - "异常检测"
  - "图神经网络"
  - "Agent"
item_list:
  - u: "tirex-2_generalizing_tirex_to_multivariate_data_and_streaming/"
    t: "TiRex-2: Generalizing TiRex to Multivariate Data and Streaming"
  - u: "tempopfn_synthetic_pre_training_of_linear_rnns_for_zero_shot_time_series_forecas/"
    t: "TempoPFN: Synthetic Pre-training of Linear RNNs for Zero-shot Time Series Forecasting"
  - u: "glucofm_a_dual_stream_foundation_model_for_continuous_glucose_monitoring/"
    t: "GlucoFM: A Dual-Stream Foundation Model for Continuous Glucose Monitoring"
  - u: "falcon_x_a_time_series_foundation_model_for_heterogeneous_multivariate_modeling/"
    t: "Falcon-X: A Time Series Foundation Model for Heterogeneous Multivariate Modeling"
  - u: "learning_the_context_of_errors_black_box_online_adaptation_of_time_series_f/"
    t: "Learning the Context of Errors: Black-Box Online Adaptation of Time Series Foundation Models"
  - u: "kairos_toward_adaptive_and_parameter-efficient_time_series_foundation_models/"
    t: "Kairos: Toward Adaptive and Parameter-Efficient Time Series Foundation Models"
  - u: "kairos_toward_adaptive_and_parameter_efficient_time_series_foundation_models/"
    t: "Kairos: Toward Adaptive and Parameter-Efficient Time Series Foundation Models"
  - u: "ordinary_least_squares_as_an_attention_mechanism/"
    t: "Ordinary Least Squares as an Attention Mechanism"
  - u: "sdflow_similarity-driven_flow_matching_for_time_series_generation/"
    t: "SDFlow: Similarity-Driven Flow Matching for Time Series Generation"
  - u: "sdflow_similarity_driven_flow_matching_for_time_series_generation/"
    t: "SDFlow: Similarity-Driven Flow Matching for Time Series Generation"
  - u: "star_boosting_time_series_foundation_models_for_anomaly_detection_through_state_/"
    t: "STAR: boosting time series foundation models for anomaly detection through STate-aware AdapteR"
  - u: "ts_icl_a_flexible_time_indexed_foundation_model_for_tim/"
    t: "TS-ICL: A Flexible Time-Indexed Foundation Model for Time Series via In-Context Learning"
  - u: "njord_a_probabilistic_graph_neural_network_for_ensemble_ocean_forecasting/"
    t: "Njord: A Probabilistic Graph Neural Network for Ensemble Ocean Forecasting"
  - u: "tyche_one_step_flow_for_efficient_probabilistic_weather_forecasting/"
    t: "Tyche: One Step Flow for Efficient Probabilistic Weather Forecasting"
  - u: "timeclaw_a_time_series_ai_agent_with_exploratory_execution_learning/"
    t: "TimeClaw: A Time-Series AI Agent with Exploratory Execution Learning"
item_total: 15
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 📈 时间序列

**🧠 NeurIPS2026** · **15** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (13)](../../ICLR2027/time_series/index.md) · [🤖 AAAI2027 (14)](../../AAAI2027/time_series/index.md) · [📷 CVPR2026 (11)](../../CVPR2026/time_series/index.md) · [🔬 ICLR2026 (123)](../../ICLR2026/time_series/index.md) · [💬 ACL2026 (8)](../../ACL2026/time_series/index.md) · [🧪 ICML2026 (46)](../../ICML2026/time_series/index.md)

🔥 **高频主题：** 时序预测 ×12

**[TiRex-2: Generalizing TiRex to Multivariate Data and Streaming](tirex-2_generalizing_tirex_to_multivariate_data_and_streaming.md)**

:   TiRex-2 扩展了基于 xLSTM 的循环时序基座模型，提出双向时间混合与非对称分组注意力变量混合机制，在不读取后续目标 token 的前提下双向整合未来已知协变量；仅流式接收目标和过去协变量时，循环状态的单块更新开销不随历史长度增长。

**[TempoPFN: Synthetic Pre-training of Linear RNNs for Zero-shot Time Series Forecasting](tempopfn_synthetic_pre_training_of_linear_rnns_for_zero_shot_time_series_forecas.md)**

:   TempoPFN 提出首个基于 GatedDeltaProduct 线性循环神经网络的单变量时间序列基础模型，完全依赖统一了体制转换 Ornstein–Uhlenbeck SDE、因果 SCM 与音频合成的纯合成数据管线进行预训练，配合层间状态编织机制，在无需窗口切分或分块启发式策略下实现了全序列并行训练与长视界零样本预测，在 Gift-Eval 和 fev-bench 榜单上超越全部纯合成基线并比肩主流真实数据预训练大模型。

**[GlucoFM: A Dual-Stream Foundation Model for Continuous Glucose Monitoring](glucofm_a_dual_stream_foundation_model_for_continuous_glucose_monitoring.md)**

:   GlucoFM 是一个面向连续血糖监测 (CGM) 的轻量化自监督基础模型，通过保留观测掩码将不规则数据对齐至 24 小时昼夜网格，采用可学习因果高斯滤波将血糖动态解耦为状态（慢变化趋势）与事件（短程波动）双流，并基于联合嵌入预测架构（JEPA）进行掩码上下文隐空间预测与时序动力学预测，在代谢表型分类与餐后血糖响应预测上全面超越现有通用时序模型及专用 CGM 基线。

**[Falcon-X: A Time Series Foundation Model for Heterogeneous Multivariate Modeling](falcon_x_a_time_series_foundation_model_for_heterogeneous_multivariate_modeling.md)**

:   Falcon-X 提出将物理变量解耦并投影至统一的潜在原型空间，利用差分注意力显式建模正负语义亲和度与协同/拮抗动态，在 GIFT-Eval 与 fev-bench 基准上大幅刷新多变量零样本预测 SOTA。

**[Learning the Context of Errors: Black-Box Online Adaptation of Time Series Foundation Models](learning_the_context_of_errors_black_box_online_adaptation_of_time_series_f.md)**

:   针对时序基础模型（TSFM）走向商业化闭源API后无法访问模型参数与内部梯度的困境，本文提出仅依赖外部输入输出接口的黑盒在线自适应框架ORCA，通过学习以历史输入和基础预测为条件的误差上下文分布，并结合结构化偏置线性适配器、带衰减经验回放与玻尔兹曼路由机制，在5个最新SOTA基础模型与8个基准数据集上取得了稳健的残差修正效果。

**[Kairos: Toward Adaptive and Parameter-Efficient Time Series Foundation Models](kairos_toward_adaptive_and_parameter-efficient_time_series_foundation_models.md)**

:   固定长度分块难以兼顾时间序列中的快速变化和长期周期。Kairos 用自适应分尺度编码、动态旋转位置编码和多片段并行解码，在不逐步自回归的情况下预测未来序列。在含 97 个任务的 GIFT-Eval 零样本评测中，53M 参数的 Kairos-Base 取得 MASE 0.738、CRPS 0.548。

**[Kairos: Toward Adaptive and Parameter-Efficient Time Series Foundation Models](kairos_toward_adaptive_and_parameter_efficient_time_series_foundation_models.md)**

:   Kairos 把时间序列的局部复杂度和实例级频谱差异分别交给混合粒度编码与动态旋转位置编码处理，再并行预测多个未来块，以 53M 参数在 GIFT-Eval 达到 0.738 的归一化 MASE，但概率预测与逐任务表现并非全面领先。

**[Ordinary Least Squares as an Attention Mechanism](ordinary_least_squares_as_an_attention_mechanism.md)**

:   论文证明了普通最小二乘法 (OLS) 样本外预测与受限线性注意力机制严格等价，将相关系数估计重塑为正交特征空间中的样本内积检索，并由此提出基于多头非线性注意力回归与基于多项式特征回归的轻量级 Transformer 模块（Regression Block）。

**[SDFlow: Similarity-Driven Flow Matching for Time Series Generation](sdflow_similarity-driven_flow_matching_for_time_series_generation.md)**

:   针对向量量化时间序列生成中自回归曝光偏差导致的长序列质量退化，SDFlow 提出在冻结 VQ 隐空间中执行非自回归流匹配，结合可学习低秩流形锚点先验与离散监督的分类流动力学，实现了高保真度、消除累积误差的长序列并行生成并取得 3–10 倍推理加速。

**[SDFlow: Similarity-Driven Flow Matching for Time Series Generation](sdflow_similarity_driven_flow_matching_for_time_series_generation.md)**

:   针对自回归离散时间序列生成中曝光偏差导致的误差级联累积与高维隐空间传输难题，SDFlow 在冻结的 VQ-VAE 空间中提出非自回归流匹配框架，通过端到端低秩流形分解构建锚点先验，并结合分类后验交叉熵实现连续传输下的离散监督，在长序列生成中取得 SOTA 质量与 3–10 倍推理加速。

**[STAR: boosting time series foundation models for anomaly detection through STate-aware AdapteR](star_boosting_time_series_foundation_models_for_anomaly_detection_through_state_.md)**

:   STAR 提出了即插即用的状态感知适配器（STate-aware AdapteR），通过标识引导的状态编码器、条件瓶颈适配器与数值-状态对比匹配机制，在微调阶段赋予时间序列基础模型对离散系统状态的感知与条件调制能力，显著提升复杂工业场景下的异常检测性能。

**[TS-ICL: A Flexible Time-Indexed Foundation Model for Time Series via In-Context Learning](ts_icl_a_flexible_time_indexed_foundation_model_for_tim.md)**

:   TS-ICL 将时间序列预测与插补统一表述为基于任意时间戳的上下文回归问题，通过结构因果模型合成多元先验并结合编码器-回归器架构，实现了高效的零样本插补与协变量感知预测。

**[Njord: A Probabilistic Graph Neural Network for Ensemble Ocean Forecasting](njord_a_probabilistic_graph_neural_network_for_ensemble_ocean_forecasting.md)**

:   Njord 首次将条件深层隐变量模型与分层图神经网络引入高分辨率全球与区域海洋预报，结合球面 K-means 自适应几何网格与海冰物理约束，实现单次前向传播高效采样高保真海洋集合预报。

**[Tyche: One Step Flow for Efficient Probabilistic Weather Forecasting](tyche_one_step_flow_for_efficient_probabilistic_weather_forecasting.md)**

:   针对概率天气预报中多步生成模型推理成本高昂的难题，Tyche 通过目标感知平均速度流与雅可比向量积（JVP）正则化实现无需蒸馏的单步条件传输（1-NFE），并结合 CRPS 课程自回归微调抑制长时间预报的误差累积，在保持物理一致性与集合校准度的同时实现了 12 至 45 倍的生成加速。

**[TimeClaw: A Time-Series AI Agent with Exploratory Execution Learning](timeclaw_a_time_series_ai_agent_with_exploratory_execution_learning.md)**

:   TimeClaw 针对时序智能体在数值可验证任务中“仅凭完成度监督”和“工具先验坍塌”两大瓶颈，构建了“探索-比较-蒸馏-重注入”闭环，利用真实误差指标对比候选执行轨迹并提炼参数外层次化经验，在基座模型完全冻结下刷新了 17 项金融与气象基准任务。
