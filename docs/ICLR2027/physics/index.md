---
title: >-
  ICLR2027 物理/科学计算论文汇总 · 23篇论文解读
description: >-
  23篇ICLR2027的物理/科学计算方向论文解读，涵盖时序预测、生物分子、布局/合成等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "物理/科学计算"
  - "论文解读"
  - "论文笔记"
  - "时序预测"
  - "生物分子"
  - "布局/合成"
item_list:
  - u: "backward-consistent_diffusion_sampling_for_sparsely_observed_pde_inverse_problem/"
    t: "Backward-Consistent Diffusion Sampling for Sparsely Observed PDE Inverse Problems"
  - u: "continuous-time_trajectory_generation_from_discrete_observations_with_stochastic/"
    t: "Continuous-Time Trajectory Generation from Discrete Observations with Stochasticity"
  - u: "debiased_neural_operators/"
    t: "Debiased Neural Operators"
  - u: "differentiate_the_solver_not_the_equation_reverse-sweep_adjoints_for_block_impli/"
    t: "Differentiate the Solver, Not the Equation: Reverse-Sweep Adjoints for Block Implicit Simulation"
  - u: "generative_forecasting_from_coarse_observations_does_cascading_help/"
    t: "Generative Forecasting from Coarse Observations: Does Cascading Help?"
  - u: "grand_canonical_generators/"
    t: "Grand Canonical Generators"
  - u: "identifiability_guarantees_for_drivers_and_dynamics_of_delayed_physical_systems/"
    t: "Identifiability Guarantees for Drivers and Dynamics of Delayed Physical Systems"
  - u: "langevin_flow_maps_efficient_molecular_dynamics_and_transition_path_sampling/"
    t: "Langevin Flow Maps: Efficient Molecular Dynamics and Transition Path Sampling"
  - u: "learning_to_outgrow_a_theory_experimental_discovery_beyond_the_initial_hypothesi/"
    t: "Learning to Outgrow a Theory: Experimental Discovery Beyond the Initial Hypothesis Space"
  - u: "lunatp_enabling_efficient_and_scalable_tensor_product_for_equivariant_mlips/"
    t: "LunaTP: Enabling Efficient and Scalable Tensor Product for Equivariant MLIPs"
  - u: "not_every_term_adds_new_structure_sobolev_novelty_for_symbolic_regression/"
    t: "Not Every Term Adds New Structure: Sobolev Novelty for Symbolic Regression"
  - u: "opine_orthogonal_projection_in_invertible_nonlinear_embeddings_for_turbulent_flo/"
    t: "OPINE: Orthogonal Projection in Invertible Nonlinear Embeddings for Turbulent Flows"
  - u: "oxigen_oxidation-state-aware_crystal_generation/"
    t: "OxiGen: Oxidation-State-Aware Crystal Generation"
  - u: "rainatlas_a_multi-continental_dataset_for_precipitation_downscaling/"
    t: "RainAtlas: A Multi-Continental Dataset for Precipitation Downscaling"
  - u: "scale-split_neural_operator_for_memory-_and_data-efficient_3d_turbulence_predict/"
    t: "Scale-Split Neural Operator for Memory- and Data-Efficient 3D Turbulence Prediction"
  - u: "scaling_density_functional_theory_with_gaussian_splatting/"
    t: "Scaling Density Functional Theory with Gaussian Splatting"
  - u: "scent_aligning_mass_spectra_with_molecular_structure_for_olfactory_perception/"
    t: "SCENT: Aligning Mass Spectra with Molecular Structure for Olfactory Perception"
  - u: "spbench_a_multi-task_evaluation_benchmark_for_exploration_seismic_processing/"
    t: "SPBench: A Multi-Task Evaluation Benchmark for Exploration Seismic Processing"
  - u: "splice_sparse_physics_library_identification_and_compositional_expansion/"
    t: "SPLICE: Sparse Physics Library Identification and Compositional Expansion"
  - u: "symmetric_composition_of_anisotropic_operators_for_global_subseasonal-to-seasona/"
    t: "Symmetric Composition of Anisotropic Operators for Global Subseasonal-to-Seasonal Climate Forecasting"
  - u: "test-time_forecasting_recurrent_depth_enables_in-context_dynamics_prediction/"
    t: "Test-Time Forecasting: Recurrent Depth Enables In-Context Dynamics Prediction"
  - u: "vesper_online_learning_of_free_energies_with_a_multi-tempered_variational_object/"
    t: "VESPER: Online Learning of Free Energies with a Multi-Tempered Variational Objective"
  - u: "walking_the_score_manifold_continuous-time_generative_dynamics_on_learned_data_m/"
    t: "Walking the Score Manifold: Continuous-time Generative Dynamics on Learned Data Manifolds"
item_total: 23
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# ⚛️ 物理/科学计算

**🔬 ICLR2027** · **23** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (4)](../../AAAI2027/physics/index.md) · [🧠 NeurIPS2026 (12)](../../NeurIPS2026/physics/index.md) · [📷 CVPR2026 (16)](../../CVPR2026/physics/index.md) · [🔬 ICLR2026 (85)](../../ICLR2026/physics/index.md) · [🧪 ICML2026 (38)](../../ICML2026/physics/index.md) · [🤖 AAAI2026 (19)](../../AAAI2026/physics/index.md)

🔥 **高频主题：** 时序预测 ×3 · 生物分子 ×2 · 布局/合成 ×2

**[Backward-Consistent Diffusion Sampling for Sparsely Observed PDE Inverse Problems](backward-consistent_diffusion_sampling_for_sparsely_observed_pde_inverse_problem.md)**

:   针对稀疏观测 PDE 逆问题中输出空间扩散求解器无法修正观测零空间误差的缺陷，本文提出函数空间后向一致采样方法 FunBCS，将观测一致性优化前移至去噪器输入空间并配以基于选择窗口的步数调度器，在四个 PDE 基准上将重建误差降低 27%–69% 同时实现 1.4–2.1 倍加速。

**[Continuous-Time Trajectory Generation from Discrete Observations with Stochasticity](continuous-time_trajectory_generation_from_discrete_observations_with_stochastic.md)**

:   本文提出无模型、无得分的连续时间轨迹生成框架 PhiBE-Flow，利用离散观测的短时增量与 Fokker–Planck 方程分部积分直接估计未知 SDE 诱导的概率速度场，在给出时间离散与有限样本收敛界的同时，在随机动力系统、2D 随机 Navier–Stokes 涡量演化与 KTH 视频生成上均显著优于 MCVD 和 PFI（KTH 标准 FVD 从 280.1 降至 227.5）。

**[Debiased Neural Operators](debiased_neural_operators.md)**

:   本文提出面向神经算子下游标量泛函推断的半参数去偏框架 DOPE，将神经算子视为算子值冗余函数，利用 Riesz 回归与自动微分构造 Neyman 正交一步去偏估计量，在不规则稀疏观测下消除一阶代入偏差，在药代动力学、2D Darcy 流与真实变压器数据 ETTh1 上相比朴素代入估计将 RMSE 最高降低 35.4% 至 90.8%。

**[Differentiate the Solver, Not the Equation: Reverse-Sweep Adjoints for Block Implicit Simulation](differentiate_the_solver_not_the_equation_reverse-sweep_adjoints_for_block_impli.md)**

:   本文提出面向块坐标隐式物理求解器的“求解器级微分”框架，通过逆序执行与前向同构的局部 $3\times 3$ 伴随求解替代全局稀疏伴随方程与展开式自动微分，在有限迭代深度下达到机器精度，比展开式自动微分提速 $33\times$、省显存 $71\times$，并首次在单卡上将可微弹性接触仿真扩展至 $10^6$ 个软体（约 800 万顶点）。

**[Generative Forecasting from Coarse Observations: Does Cascading Help?](generative_forecasting_from_coarse_observations_does_cascading_help.md)**

:   本文通过构建带真值条件系综的五类物理系统基准与可解解析模型，揭示直接端到端生成式预测器在粗粒度观测下会严重学偏条件分布，并系统阐明了级联短程预测在近似增益与非马尔可夫记忆损失之间何时有效、何时有害。

**[Grand Canonical Generators](grand_canonical_generators.md)**

:   本文提出首个无需晶格约束且具备可计算联合似然的巨正则系综生成框架 Grand Canonical Generators (GCG)，通过将分布因子分解为解析化学势倾斜的粒子数模型与周期性条件流匹配玻尔兹曼生成器，在 Lennard-Jones 流体与 MFI 沸石甲烷吸附任务上准确复现热力学观测量、实现跨化学势外推，并通过分层重要性采样将达到同等精度的能量评估次数比传统 GCMC 降低 25 至 92 倍。

**[Identifiability Guarantees for Drivers and Dynamics of Delayed Physical Systems](identifiability_guarantees_for_drivers_and_dynamics_of_delayed_physical_systems.md)**

:   本文提出基于松弛 $L_0$ 输入门控的神经时滞微分方程方法 $L_0$-NDDE，在较宽松的物理正则与遍历性假设下，从总体和有限样本两个层面首次证明了随机时滞微分方程（SDDE）瞬时与时滞结构驱动因子及漂移项的可辨识性，并在 CausalDynamics 因果结构发现（SHD/AUROC/AUPRC 平均排名均居第一）与 40 个 Dysts 混沌系统长期统计重构上优于现有特征选择与因果发现方法。

**[Langevin Flow Maps: Efficient Molecular Dynamics and Transition Path Sampling](langevin_flow_maps_efficient_molecular_dynamics_and_transition_path_sampling.md)**

:   本文提出朗之万流映射（Langevin Flow Maps, LFM），将机器学习力场扩展为直接学习朗之万动力学路径级随机解映射的无轨迹框架，在 10 飞秒级大步长下实现比常规机器学习力场快一个数量级的分子动力学模拟，并能准确恢复平衡态分布与跨分子可迁移的过渡路径。

**[Learning to Outgrow a Theory: Experimental Discovery Beyond the Initial Hypothesis Space](learning_to_outgrow_a_theory_experimental_discovery_beyond_the_initial_hypothesi.md)**

:   本文提出面向共享结构误设的实验性模型类修正框架，通过学习“结构编辑—诊断实验”联合策略，将共享参数下的类级可区分性评分与随时有效序贯检验结合，在 400 个受控动力学环境中以 32 次真实实验预算达到 89.5% 的精确恢复率（较最强匹配基线提升 10.0 个百分点），并在开集机制下实现 88.0% 的库不足检测率。

**[LunaTP: Enabling Efficient and Scalable Tensor Product for Equivariant MLIPs](lunatp_enabling_efficient_and_scalable_tensor_product_for_equivariant_mlips.md)**

:   LunaTP 针对等变机器学习原子间势（MLIP）的核心瓶颈 Clebsch-Gordan 张量积（CGTP）卷积，提出融合节点中心片上归约、受控路径组并行与多级编译期复用的 GPU 算子并扩展至三阶导数，在不改变数学表达的前提下在 H100 上实现最高 250.0× 算子加速（对比 e3nn）与最高 28.7× 端到端训练吞吐提升。

**[Not Every Term Adds New Structure: Sobolev Novelty for Symbolic Regression](not_every_term_adds_new_structure_sobolev_novelty_for_symbolic_regression.md)**

:   本文提出面向符号回归的项级结构独立性度量 **Sobolev Novelty**，通过联合函数值与一阶解析导数的留一重构残差量化每个加性项贡献的新行为，并推导出免调参理论阈值 $\tau_{\mathrm{id}}=1/\sqrt{10}$，作为轻量插件接入遗传规划、蒙特卡洛树搜索、LLM 引导搜索与生成式预训练后，在 SRBench 基准及周期山湍流封闭建模中均取得显著提升。

**[OPINE: Orthogonal Projection in Invertible Nonlinear Embeddings for Turbulent Flows](opine_orthogonal_projection_in_invertible_nonlinear_embeddings_for_turbulent_flo.md)**

:   针对湍流等输运主导非线性物理场中本征正交分解（POD）需要过多模态、而标准非线性自编码器缺乏正交有序嵌套表示的痛点，本文提出 OPINE 框架，将可逆非线性坐标变换与显式 POD 投影解耦，并设计带 Procrustes 对齐的阻尼正交迭代进行无特征分解反传的联合训练，在合成流形、1D 混沌动力学及 2D/3D 湍流上于所有大于 1 的保留维度全面超越 POD，且在 1D 动力学大维度上比自编码器精度高出两个数量级以上。

**[OxiGen: Oxidation-State-Aware Crystal Generation](oxigen_oxidation-state-aware_crystal_generation.md)**

:   OxiGen 提出一种显式建模原子氧化态的晶体扩散模型，通过将电荷中性约束编码为分层有限状态自动机并执行精确动态规划采样，在保证全局电荷中性的同时大幅提升氧化态分布保真度与稳定新颖晶体（S.U.N.）生成率。

**[RainAtlas: A Multi-Continental Dataset for Precipitation Downscaling](rainatlas_a_multi-continental_dataset_for_precipitation_downscaling.md)**

:   RainAtlas 发布了首个统一到 2 km 等面积网格、覆盖北美、欧洲与东亚三大洲且超 120 万样本的 ML 就绪小时级降水降尺度数据集与基准，并系统评测了主流确定性与生成式降尺度模型在域内和跨区域地理泛化下的表现。

**[Scale-Split Neural Operator for Memory- and Data-Efficient 3D Turbulence Prediction](scale-split_neural_operator_for_memory-_and_data-efficient_3d_turbulence_predict.md)**

:   本文提出尺度分离神经算子 ScaleSplit-NO，将三维高分辨率湍流演化拆分为粗网格全局预测（Parent）与局部全分辨率块预测（Child）两个独立监督的傅里叶神经算子，在 $256^3$ 湍流基准上将预测误差相对最强基线降低 53%，同时将训练显存压低 79% 至 3.0 GiB。

**[Scaling Density Functional Theory with Gaussian Splatting](scaling_density_functional_theory_with_gaussian_splatting.md)**

:   本文提出 GS-DFT，用一组位置、形状与混合系数均可微优化的浮动各向异性 3D 高斯基元（splats）替代传统固定原子中心基组，并结合自适应密度拟合与正则化正交化，在无需训练数据的变分能量优化下实现 2.3 倍更陡峭的精度缩放律与 $\mathcal{O}(M^2)$ 峰值显存，在单台四卡 H100 节点上即可求解高达 2,742 个原子（10,406 个电子）的蛋白质级体系。

**[SCENT: Aligning Mass Spectra with Molecular Structure for Olfactory Perception](scent_aligning_mass_spectra_with_molecular_structure_for_olfactory_perception.md)**

:   本文提出跨模态对比学习框架 SCENT，在训练阶段将直接电子电离质谱（EI-MS）表征与冻结的预训练分子结构表征对齐，从而在推理时仅依赖秒级采集的原始质谱即可在 GS-LF 气味预测上达到 89.99% Micro-AUC，显著超越纯质谱基线并逼近结构模型表现。

**[SPBench: A Multi-Task Evaluation Benchmark for Exploration Seismic Processing](spbench_a_multi-task_evaluation_benchmark_for_exploration_seismic_processing.md)**

:   本文提出面向勘探地震处理的多任务评测基准 SPBench，在 6 类代表性任务、10 个数据集和 43 个标准化设定下复现了 24 种监督学习方法并引入信号分量分解诊断 SCoRE 与无参考脊线曲率指标 $\mathrm{RC}_{\mathrm{norm}}$，系统揭示了合成与实测排序差异及退化敏感性规律。

**[SPLICE: Sparse Physics Library Identification and Compositional Expansion](splice_sparse_physics_library_identification_and_compositional_expansion.md)**

:   本文提出无标签物理算子库发现与扩展框架 SPLICE，通过交替求解凸非负最小二乘权重分配与多步滚动潜码优化，从多种物理机制同时作用的无标签混合轨迹中适配并重播生长神经算子，再用独立参考求解器对学到的算子做事后物理身份识别，在 1D 混合 PDE（5/5 机制恢复、95.0% 活跃机制选择准确率）和 2D 耦合 Navier-Stokes（NRMSE 0.139，优于纯机制监督库 0.159）上实现了接近甚至超越监督算子库的零样本组合仿真。

**[Symmetric Composition of Anisotropic Operators for Global Subseasonal-to-Seasonal Climate Forecasting](symmetric_composition_of_anisotropic_operators_for_global_subseasonal-to-seasona.md)**

:   针对现有次季节到季节（S2S）气候预报模型未能显式区分并组织纬向与经向各向异性交互的问题，本文提出无注意力机制的 AnisoCast 架构，将纬圈整体嵌入与受 Strang 算子分裂启发的权重共享对称算子组合（$\mathcal{Z} \circ \mathcal{M} \circ \mathcal{Z}$）相结合，在 ERA5 全球 S2S 基准上全面刷新预测精度并实现 2 倍至 5 倍以上的推理加速。

**[Test-Time Forecasting: Recurrent Depth Enables In-Context Dynamics Prediction](test-time_forecasting_recurrent_depth_enables_in-context_dynamics_prediction.md)**

:   本文建立循环线性注意力与（扩展）动态模态分解（DMD/EDMD）之间的理论等价性，并将其推广为将隐空间单步预测回归与梯度下降迭代嵌入循环深度的 Test-Time Forecasting（TTF）框架，使参数量极轻的 ODE/PDE 模型在测试时能泛化到未见且更难的系统参数与长程自回归推演。

**[VESPER: Online Learning of Free Energies with a Multi-Tempered Variational Objective](vesper_online_learning_of_free_energies_with_a_multi-tempered_variational_object.md)**

:   本文提出 VESPER，通过一个对所有回火层级共享同一物理自由能极小值点的凸变分目标，将偏置分子动力学采样、持久辅助集体变量随机游走与神经网络自由能在线学习耦合为单一优化问题，在多肽、表面催化反应和 17 维 Chignolin 折叠探索上实现了高精度重建与高效越垒采样。

**[Walking the Score Manifold: Continuous-time Generative Dynamics on Learned Data Manifolds](walking_the_score_manifold_continuous-time_generative_dynamics_on_learned_data_m.md)**

:   本文利用预训练分数模型诱导的黎曼几何先验构造流形感知插值路径，将时间序列、PDE 时空场、分子动力学和自然视频的连续时间生成转化为无需 ODE 求解器反传的局部速度回归问题，并通过路径相对横向指数稳定目标与潜在变量 CVAE 框架实现长时稳定且多模态的连续时间演化。
