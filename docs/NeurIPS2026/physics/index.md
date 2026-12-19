---
title: >-
  NeurIPS2026 物理/科学计算论文汇总 · 12篇论文解读
description: >-
  12篇NeurIPS2026的物理/科学计算方向论文解读，收录 GeoTransolver、DiscoverPhysics、Efficient, Accurate and Stable等。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想。
tags:
  - "NeurIPS2026"
  - "物理/科学计算"
  - "论文解读"
  - "论文笔记"
item_list:
  - u: "geotransolver_learning_physics_on_irregular_domains_using_multi-scale_geometry_a/"
    t: "GeoTransolver: Learning Physics on Irregular Domains using Multi-scale Geometry Aware Physics Attention Transformer"
  - u: "discoverphysics_benchmarking_llms_for_out-of-the-box_scientific_thinking/"
    t: "DiscoverPhysics: Benchmarking LLMs for Out-of-the-Box Scientific Thinking"
  - u: "efficient_accurate_and_stable_gradients_for_neural_odes/"
    t: "Efficient, Accurate and Stable Gradients for Neural ODEs"
  - u: "coupled_integral_pinn_for_discontinuity/"
    t: "Coupled Integral PINN for Discontinuity"
  - u: "rigidformer_learning_rigid_dynamics_using_transformers/"
    t: "RigidFormer: Learning Rigid Dynamics using Transformers"
  - u: "atommof_all-atom_flow_matching_for_mof-adsorbate_structure_prediction/"
    t: "AtomMOF: All-Atom Flow Matching for MOF-Adsorbate Structure Prediction"
  - u: "optimal_ansatz-free_hamiltonian_learning_in_situ/"
    t: "Optimal Ansatz-free Hamiltonian Learning In Situ"
  - u: "the_spectral_amplitude_principle_for_dynamics_of_quantum_neural_networks/"
    t: "The Spectral Amplitude Principle for Dynamics of Quantum Neural Networks"
  - u: "few_step_boltzmann_generators_via_scalable_likelihood_flow_maps/"
    t: "Few-Step Boltzmann Generators via Scalable Likelihood Flow Maps"
  - u: "how_deep_is_your_network_deep_vs_shallow_learning_of_transfer_operators/"
    t: "How deep is your network? Deep vs. shallow learning of transfer operators"
  - u: "spdebench_an_extensive_benchmark_for_learning_stochastic_pdes/"
    t: "SPDEBench: An Extensive Benchmark for Learning Stochastic PDEs"
  - u: "structured_unitary_tensor_network_representations_for_circuit-efficient_quantum_/"
    t: "Structured Unitary Tensor Network Representations for Circuit-Efficient Quantum Data Encoding"
item_total: 12
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# ⚛️ 物理/科学计算

**🧠 NeurIPS2026** · **12** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (23)](../../ICLR2027/physics/index.md) · [🤖 AAAI2027 (4)](../../AAAI2027/physics/index.md) · [📷 CVPR2026 (16)](../../CVPR2026/physics/index.md) · [🔬 ICLR2026 (85)](../../ICLR2026/physics/index.md) · [🧪 ICML2026 (38)](../../ICML2026/physics/index.md) · [🤖 AAAI2026 (19)](../../AAAI2026/physics/index.md)

**[GeoTransolver: Learning Physics on Irregular Domains using Multi-scale Geometry Aware Physics Attention Transformer](geotransolver_learning_physics_on_irregular_domains_using_multi-scale_geometry_a.md)**

:   针对工业CAE中几何细节沿网络深度稀释、非均匀网格尺度失配及单次工况调节漂移三大失效模式，本文提出GeoTransolver，在Transolver切片注意力基础上引入多尺度几何感知潜在嵌入（GALE）与持久上下文投影，在整车气动与碰撞动力学仿真中大幅降低流场与结构变形预测误差。

**[DiscoverPhysics: Benchmarking LLMs for Out-of-the-Box Scientific Thinking](discoverphysics_benchmarking_llms_for_out-of-the-box_scientific_thinking.md)**

:   提出了交互式科学发现基准 DiscoverPhysics，构建了 22 个具有非标准物理规律（如屏蔽引力、分数阶拉普拉斯、隐粒子等）的模拟世界，通过多轮实验设计与假说迭代，从轨迹预测精度（MSE）与专家规则概念解释得分（LLM Judge）双轴评测大模型的科学思考与探索能力。

**[Efficient, Accurate and Stable Gradients for Neural ODEs](efficient_accurate_and_stable_gradients_for_neural_odes.md)**

:   提出一种通用的代数可逆单步数值ODE求解器架构，在反向传播中实现精确梯度、高阶收敛性与非零线性数值稳定性，以 $\mathcal{O}(n)$ 时间和 $\mathcal{O}(1)$ 显存大幅超越递归检查点机制。

**[Coupled Integral PINN for Discontinuity](coupled_integral_pinn_for_discontinuity.md)**

:   针对强形式物理信息神经网络（PINN）在间断界面处导数发散且陷入过平滑伪解的优化屏障，CI-PINN 引入原变量与积分势能双网络耦合架构，以无网格积分形式与熵条件无缝捕捉激波和稀疏波。

**[RigidFormer: Learning Rigid Dynamics using Transformers](rigidformer_learning_rigid_dynamics_using_transformers.md)**

:   针对传统基于网格和顶点消息传递的刚体物理仿真计算冗余与拓扑依赖痛点，RigidFormer 提出一种物体级无网格 Transformer 仿真器，结合锚点旋转位置编码（ARoPE）、锚点-顶点池化（AVP）与可微 Kabsch 刚体投影，在仅需点云输入下实现高保真度、跨步长可控的超实时（23.9 FPS）多刚体接触动力学建模。

**[AtomMOF: All-Atom Flow Matching for MOF-Adsorbate Structure Prediction](atommof_all-atom_flow_matching_for_mof-adsorbate_structure_prediction.md)**

:   本文提出首个面向金属有机框架（MOF）及主客体吸附复合物的全原子变分流匹配生成模型 AtomMOF，直接从构建单元与吸附物的 2D 分子图无约束预测全原子 3D 晶体坐标与晶胞参数，结合机器学习原子间势（MLIP）驱动的 Feynman-Kac 采样引导，在 BW 基准上将结构匹配率提升 35.00%、RMSD 降低 32.68%，并在 ODAC25 吸附构型采样中比传统巨正则蒙特卡洛（GCMC）快数个数量级。

**[Optimal Ansatz-free Hamiltonian Learning In Situ](optimal_ansatz-free_hamiltonian_learning_in_situ.md)**

:   针对近中期量子设备缺乏相干控制与辅助比特的实验瓶颈，提出首个仅依赖泡利乘积态制备与测量的无构型哈密顿量学习算法，以最优演化时间 $\Theta(\frac{\Lambda}{\varepsilon^2}\log\frac{\Lambda}{\varepsilon})$ 达成标准量子极限。

**[The Spectral Amplitude Principle for Dynamics of Quantum Neural Networks](the_spectral_amplitude_principle_for_dynamics_of_quantum_neural_networks.md)**

:   揭示并严格证明了量子神经网络（QNN）训练中的“谱振幅优先原理”（Spectral Amplitude Priority），指出 QNN 的拟合优先级由信号振幅决定而非频率阶次，从而打破了经典深度神经网络固有的低频谱偏置，为量子机器学习在高频强非线性任务中的表达优势提供了动力学解释。

**[Few-Step Boltzmann Generators via Scalable Likelihood Flow Maps](few_step_boltzmann_generators_via_scalable_likelihood_flow_maps.md)**

:   针对连续流模型似然估计依赖高方差 Hutchinson 迹估计或高阶雅可比行列式的计算瓶颈，本文提出无迹估计且可向量化的条件散度匹配目标 SCALLOP，实现分子玻尔兹曼生成器在数步函数评估下的高效采样与精确似然协同推断。

**[How deep is your network? Deep vs. shallow learning of transfer operators](how_deep_is_your_network_deep_vs_shallow_learning_of_transfer_operators.md)**

:   本文提出了基于随机神经网络与变分原理的动力系统转移算子学习框架 RaNNDy，固定隐层随机特征权重并仅训练输出层，将谱分解与本征函数学习转化为解析特征值求解，在保持与深度 VAMPnets 相当精度的同时实现了两到三个数量级的训练加速。

**[SPDEBench: An Extensive Benchmark for Learning Stochastic PDEs](spdebench_an_extensive_benchmark_for_learning_stochastic_pdes.md)**

:   针对随机偏微分方程（SPDE）学习缺乏可控数据生成与多维度评估的空白，SPDEBench 构建了涵盖正则与奇性 SPDE（含严谨重整化方案）的跨维度统一基准，并引入 Sobolev 及路径空间分布等 7 大评估指标与物理感知基线模型 NSPDE-S。

**[Structured Unitary Tensor Network Representations for Circuit-Efficient Quantum Data Encoding](structured_unitary_tensor_network_representations_for_circuit-efficient_quantum_.md)**

:   提出基于结构化酉张量网络表示的量子数据编码框架 TNQE，将经典数据解耦为局部张量核并映射为浅层量子线路，不仅支持顺序与无纠缠并行的直接编译，还引入酉感知约束将张量核参数化为可直接优化的可学习块酉算子，在真实量子硬件与高分辨率图像上实现低至振幅编码 0.04 倍深度的保真编码。
