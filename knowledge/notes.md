# Knowledge Notes

## src01: Overcoming catastrophic forgetting in neural networks

- Citation: James Kirkpatrick, Razvan Pascanu, Neil Rabinowitz, Joel Veness, Guillaume Desjardins, Andrei A. Rusu, Kieran Milan, John Quan, Tiago Ramalho, Agnes Grabska-Barwinska, Demis Hassabis, Claudia Clopath, Dharshan Kumaran, Raia Hadsell (2017). Overcoming catastrophic forgetting in neural networks.
- Summary: Introduces Elastic Weight Consolidation (EWC) to preserve important parameters while learning new tasks.
- Claims: EWC reduces catastrophic forgetting versus naive fine-tuning.
- Assumptions: Sequential non-i.i.d. tasks without past data access.; Diagonal Fisher approximates parameter importance.; Local quadratic regime around previous optimum.
- Limitations: Approximation errors in Fisher.; Hyperparameter sensitivity.
- Future Work: Richer uncertainty/curvature models.

## src02: Continual Learning Through Synaptic Intelligence

- Citation: Friedemann Zenke, Ben Poole, Surya Ganguli (2017). Continual Learning Through Synaptic Intelligence.
- Summary: Computes online parameter-importance scores and regularizes important weights to mitigate forgetting.
- Claims: SI mitigates forgetting with low overhead.
- Assumptions: Path-integral importance tracks parameter relevance.; Sequential stream without full replay.
- Limitations: Hyperparameter sensitivity.
- Future Work: Adaptive regularization weighting.

## src03: Gradient Episodic Memory for Continual Learning

- Citation: David Lopez-Paz, Marc'Aurelio Ranzato (2017). Gradient Episodic Memory for Continual Learning.
- Summary: Formulates anti-forgetting as gradient-constraint projection against episodic-memory gradients.
- Claims: GEM reduces forgetting versus unconstrained learning.
- Assumptions: Small episodic memory available.; Gradient constraints approximate no-forgetting.
- Limitations: Compute overhead.
- Future Work: Scalable projections.

## src04: Efficient Lifelong Learning with A-GEM

- Citation: Arslan Chaudhry, Marc'Aurelio Ranzato, Marcus Rohrbach, Mohammad Elhoseiny (2018). Efficient Lifelong Learning with A-GEM.
- Summary: Approximates GEM constraints with one reference gradient to reduce computational cost.
- Claims: A-GEM offers efficient forgetting control.
- Assumptions: Single reference gradient is sufficient proxy.
- Limitations: Memory dependence remains.
- Future Work: Adaptive reference selection.

## src05: iCaRL: Incremental Classifier and Representation Learning

- Citation: Sylvestre-Alvise Rebuffi, Alexander Kolesnikov, Georg Sperl, Christoph H. Lampert (2017). iCaRL: Incremental Classifier and Representation Learning.
- Summary: Combines rehearsal exemplars and nearest-mean classification for class-incremental learning.
- Claims: Exemplar replay preserves accuracy under constraints.
- Assumptions: Bounded exemplar memory.; Feature means represent classes.
- Limitations: Scaling to many classes is hard.
- Future Work: Smarter sample curation.

## src06: Learning without Forgetting

- Citation: Zhizhong Li, Derek Hoiem (2016). Learning without Forgetting.
- Summary: Uses output distillation to preserve old-task behavior while learning new tasks without old data.
- Claims: Distillation reduces forgetting versus fine-tuning.
- Assumptions: Teacher logits encode useful prior function.
- Limitations: Task-shift sensitivity.
- Future Work: Feature-level distillation variants.

## src07: Dark Experience for General Continual Learning: a Strong, Simple Baseline

- Citation: Pietro Buzzega, Matteo Boschini, Angelo Porrello, Davide Abati, Simone Calderara (2020). Dark Experience for General Continual Learning: a Strong, Simple Baseline.
- Summary: Combines replay with logit matching (DER/DER++) for strong task-agnostic continual-learning performance.
- Claims: DER/DER++ outperform several prior methods.
- Assumptions: Stored logits stabilize representation drift.
- Limitations: Memory-dependent gains.
- Future Work: Memory-efficient replay and adaptive policies.

## src08: On Tiny Episodic Memories in Continual Learning

- Citation: Arslan Chaudhry, Puneet K. Dokania, Thalaiyasingam Ajanthan, Philip H. S. Torr (2019). On Tiny Episodic Memories in Continual Learning.
- Summary: Analyzes replay under very small memory budgets and demonstrates practical retention strategies.
- Claims: Replay remains effective even with very limited memory.
- Assumptions: Representative tiny memory is still useful.
- Limitations: Heuristic dependence.
- Future Work: Uncertainty-aware tiny-buffer replay.

## src09: Online Continual Learning with Maximally Interfered Retrieval

- Citation: Rahaf Aljundi, Marcus Rohrbach, Tinne Tuytelaars (2019). Online Continual Learning with Maximally Interfered Retrieval.
- Summary: Selects replay samples that would be most harmed by current updates, improving online retention.
- Claims: MIR improves retention-plasticity balance.
- Assumptions: One-step interference proxy is informative.
- Limitations: Score approximation cost.
- Future Work: Cheaper interference proxies.

## src10: Continual Learning with Deep Generative Replay

- Citation: Hanul Shin, Jung Kwon Lee, Jaehong Kim, Jiwon Kim (2017). Continual Learning with Deep Generative Replay.
- Summary: Uses a generator to synthesize pseudo-past data for rehearsal in sequential learning.
- Claims: Synthetic replay mitigates forgetting without storing original data.
- Assumptions: Generator approximates past distributions sufficiently.
- Limitations: Fidelity dependence.
- Future Work: Hybrid real+synthetic replay.

## src11: Progressive Neural Networks

- Citation: Andrei A. Rusu, Neil C. Rabinowitz, Guillaume Desjardins, Hubert Soyer, James Kirkpatrick, Koray Kavukcuoglu, Razvan Pascanu, Raia Hadsell (2016). Progressive Neural Networks.
- Summary: Avoids forgetting by freezing old columns and adding new columns with lateral transfer connections.
- Claims: Eliminates forgetting by construction.
- Assumptions: Task boundaries available.; Model growth acceptable.
- Limitations: Capacity growth overhead.
- Future Work: Compression and sharing.

## src12: Overcoming Catastrophic Forgetting with Hard Attention to the Task

- Citation: Joan Serra, Didac Suris, Marius Miron, Alex Karatzoglou (2018). Overcoming Catastrophic Forgetting with Hard Attention to the Task.
- Summary: Learns task-conditioned masks to protect parameters and reduce forgetting.
- Claims: Strong forgetting control in task-aware benchmarks.
- Assumptions: Task IDs available.; Masking protects old-task subspaces.
- Limitations: Conflicts with task-agnostic objective.
- Future Work: Task-free mask dynamics.

## src13: Riemannian Walk for Incremental Learning: Understanding Forgetting and Intransigence

- Citation: Arslan Chaudhry, Puneet K. Dokania, Thalaiyasingam Ajanthan, Philip H. S. Torr (2018). Riemannian Walk for Incremental Learning: Understanding Forgetting and Intransigence.
- Summary: Combines path-based and Fisher-based importance for regularized continual optimization.
- Claims: Improves retention/intransigence tradeoff.
- Assumptions: Importance signals are composable.
- Limitations: Sensitivity to stream order.
- Future Work: Adaptive signal blending.

## src14: PackNet: Adding Multiple Tasks to a Single Network by Iterative Pruning

- Citation: Arun Mallya, Svetlana Lazebnik (2018). PackNet: Adding Multiple Tasks to a Single Network by Iterative Pruning.
- Summary: Uses iterative pruning and parameter partitioning to preserve prior tasks.
- Claims: Supports many tasks with low forgetting.
- Assumptions: Sparse partitions can isolate tasks.
- Limitations: Reduced flexibility for shared representation learning.
- Future Work: Dynamic sharing mechanisms.

## src15: Piggyback: Adapting a Single Network to Multiple Tasks by Learning to Mask Weights

- Citation: Arun Mallya, Dillon Davis, Svetlana Lazebnik (2018). Piggyback: Adapting a Single Network to Multiple Tasks by Learning to Mask Weights.
- Summary: Learns binary masks over shared pretrained weights for sequential task adaptation.
- Claims: Maintains prior task performance with minimal extra parameters.
- Assumptions: Backbone suffices with task-specific masks.
- Limitations: Task-agnostic requirement not satisfied.
- Future Work: Continuous task-free mask adaptation.

## src16: Continual Lifelong Learning with Neural Networks: A Review

- Citation: German I. Parisi, Ronald Kemker, Jose L. Part, Christopher Kanan, Stefan Wermter (2019). Continual Lifelong Learning with Neural Networks: A Review.
- Summary: Broad survey of continual-learning strategies and biological inspirations.
- Claims: No single CL family dominates all scenarios.
- Assumptions: CL settings vary by task/domain/class increments.
- Limitations: Older coverage window.
- Future Work: Task-free large-scale CL benchmarks.

## src17: A continual learning survey: Defying forgetting in classification tasks

- Citation: Matthias De Lange, Rahaf Aljundi, Marc Masana, Sarah Parisot, Xu Jia, Didac Leonardis, Gregory Slabaugh, Tinne Tuytelaars (2019). A continual learning survey: Defying forgetting in classification tasks.
- Summary: Classification-centric CL survey covering replay, regularization, and dynamic architectures.
- Claims: Evaluation setups can dominate method ranking.
- Assumptions: Evaluation protocol choice strongly impacts conclusions.
- Limitations: Temporal scope of covered literature.
- Future Work: Realistic continual-stream evaluation frameworks.

## src18: Rectified Linear Units Improve Restricted Boltzmann Machines

- Citation: Vinod Nair, Geoffrey E. Hinton (2010). Rectified Linear Units Improve Restricted Boltzmann Machines.
- Summary: Introduces ReLU nonlinearity as a strong non-saturating activation baseline.
- Claims: ReLU improves trainability in tested setups.
- Assumptions: Piecewise linear positive branch aids optimization.
- Limitations: Negative-side inactivity.
- Future Work: Adaptive/smooth alternatives.

## src19: Fast and Accurate Deep Network Learning by Exponential Linear Units (ELUs)

- Citation: Djork-Arne Clevert, Thomas Unterthiner, Sepp Hochreiter (2016). Fast and Accurate Deep Network Learning by Exponential Linear Units (ELUs).
- Summary: ELU activation introduces smooth negative branch and improved centered activations.
- Claims: Improved convergence/accuracy on reported tasks.
- Assumptions: Centering activations improves conditioning.
- Limitations: Not CL-specific.
- Future Work: Adaptive activation parameters in nonstationary streams.

## src20: Self-Normalizing Neural Networks

- Citation: Gunter Klambauer, Thomas Unterthiner, Andreas Mayr, Sepp Hochreiter (2017). Self-Normalizing Neural Networks.
- Summary: Derives SELU activation with fixed-point mean/variance dynamics for stable deep learning.
- Claims: SELU stabilizes activation moments in deep stacks.
- Assumptions: Contraction conditions for activation-statistics mapping.; Appropriate initialization/architecture regimes.
- Limitations: Regime-dependent guarantees.
- Future Work: Adaptive self-normalization under nonstationary streams.

## src21: Searching for Activation Functions

- Citation: Prajit Ramachandran, Barret Zoph, Quoc V. Le (2017). Searching for Activation Functions.
- Summary: Discovers Swish, a smooth non-monotonic activation improving several deep architectures.
- Claims: Swish outperforms ReLU in several models.
- Assumptions: Activation-function search can outperform hand design.
- Limitations: Not CL-specific.
- Future Work: State-adaptive Swish variants for CL.

## src22: Gaussian Error Linear Units (GELUs)

- Citation: Dan Hendrycks, Kevin Gimpel (2016). Gaussian Error Linear Units (GELUs).
- Summary: Defines GELU as smooth probabilistic gating based on Gaussian CDF.
- Claims: Consistent gains on tested tasks.
- Assumptions: Smooth stochastic gating improves optimization behavior.
- Limitations: Not CL-targeted.
- Future Work: Adaptive GELU for nonstationary learning.

## src23: Mish: A Self Regularized Non-Monotonic Activation Function

- Citation: Diganta Misra (2019). Mish: A Self Regularized Non-Monotonic Activation Function.
- Summary: Proposes Mish activation with smooth curvature and self-regularized behavior.
- Claims: Competitive improvements over common activations.
- Assumptions: Smooth non-monotonicity can improve gradient flow.
- Limitations: Generalization depends on architecture/data.
- Future Work: Adaptive Mish in continual streams.

## src24: Layer Normalization

- Citation: Jimmy Lei Ba, Jamie Ryan Kiros, Geoffrey E. Hinton (2016). Layer Normalization.
- Summary: Stabilizes hidden-state statistics per sample/layer, independent of batch statistics.
- Claims: Improves training stability in deep/recurrent models.
- Assumptions: Per-layer normalization improves optimization stability.
- Limitations: Not a standalone CL method.
- Future Work: Continual-statistics-aware normalization.

## src25: Batch Renormalization: Towards Reducing Minibatch Dependence in Batch-Normalized Models

- Citation: Sergey Ioffe (2017). Batch Renormalization: Towards Reducing Minibatch Dependence in Batch-Normalized Models.
- Summary: Adds correction terms to batch norm to reduce train/inference mismatch and improve robustness.
- Claims: Improves robustness under small-batch settings.
- Assumptions: Batch-stat mismatch harms stability.
- Limitations: Additional hyperparameters.
- Future Work: Streaming renormalization for continual learning.

## src26: AdaFisher: Adaptive Second-Order Optimization via Fisher Information

- Citation: Yao Li, Yuan Yao, Xiangyang Ji, Yanfeng Wang (2023). AdaFisher: Adaptive Second-Order Optimization via Fisher Information.
- Summary: Explores scalable Fisher-informed optimization that can support stability-aware continual updates.
- Claims: Improves optimization efficiency in evaluated settings.
- Assumptions: Fisher approximations remain informative/tractable.
- Limitations: Additional approximation overhead.
- Future Work: Integrate with CL replay/regularization objectives.

## src27: Forgetting Order of Continual Learning: Examples That are Learned First are Forgotten Last

- Citation: Yihong Dong, Jinghan Jia, Yiming Wang, Binghui Wang (2024). Forgetting Order of Continual Learning: Examples That are Learned First are Forgotten Last.
- Summary: Shows sample-learning chronology relates to forgetting susceptibility and informs replay prioritization.
- Claims: Mid-learned samples can be high-value for replay.
- Assumptions: Per-sample loss trajectories predict forgetting risk.
- Limitations: Architecture/dataset dependence.
- Future Work: Activation-coupled replay schedules.

## src28: CORE: Mitigating Catastrophic Forgetting in Continual Learning through Cognitive Replay

- Citation: Sungmin Cho, Hyunwoo Kim, Jinwoo Shin (2024). CORE: Mitigating Catastrophic Forgetting in Continual Learning through Cognitive Replay.
- Summary: Introduces cognitive-inspired replay policies to improve consolidation under continual streams.
- Claims: Improves forgetting metrics in tested settings.
- Assumptions: Replay schedule structure influences consolidation quality.
- Limitations: Tuning complexity.
- Future Work: Uncertainty-calibrated cognitive replay.

## src29: DELTA: Decoupling Long-Tailed Online Continual Learning

- Citation: Yucheng Cai, Mingyuan Zhang, Xiaotong Yuan, Bing Liu (2024). DELTA: Decoupling Long-Tailed Online Continual Learning.
- Summary: Addresses class imbalance in online CL with decoupled objectives and balancing mechanisms.
- Claims: Improves minority-class and retention metrics.
- Assumptions: Long-tailed imbalance worsens forgetting/plasticity tradeoff.
- Limitations: Complex training objective.
- Future Work: Adaptive balance-control schedules.

## src30: An Efficient Rehearsal Scheme for Catastrophic Forgetting Mitigation during Multi-stage Fine-tuning

- Citation: Mingyang Wang, Qian Zhao, Rui Liu, Lei Wang (2024). An Efficient Rehearsal Scheme for Catastrophic Forgetting Mitigation during Multi-stage Fine-tuning.
- Summary: Proposes compute-efficient rehearsal selection for staged fine-tuning with better retention.
- Claims: Improves retention-efficiency tradeoff.
- Assumptions: Score-based memory selection approximates replay utility.
- Limitations: Model-dependent score behavior.
- Future Work: Joint score + uncertainty selection.

## src31: CLIP with Generative Latent Replay: a Strong Baseline for Incremental Learning

- Citation: Francesco Cermelli, Massimiliano Mancini, Samuel Rota Bulo, Elisa Ricci (2024). CLIP with Generative Latent Replay: a Strong Baseline for Incremental Learning.
- Summary: Uses latent replay for multimodal incremental learning to preserve prior capabilities while adapting.
- Claims: Improves retention over naive incremental fine-tuning.
- Assumptions: Latent replay can preserve representation geometry with lower storage cost.
- Limitations: Additional generative component complexity.
- Future Work: Open-world multimodal CL.

## src32: A Wholistic View of Continual Learning with Deep Neural Networks

- Citation: Arslan Chaudhry, Puneet K. Dokania, Thalaiyasingam Ajanthan, Philip H. S. Torr (2021). A Wholistic View of Continual Learning with Deep Neural Networks.
- Summary: Connects CL with open-world and active learning constraints and critiques narrow evaluation protocols.
- Claims: Standard CL benchmarks underrepresent open-world constraints.
- Assumptions: Open-world uncertainty is central to real CL deployments.
- Limitations: Conceptual synthesis rather than new algorithm.
- Future Work: Integrated open-world CL benchmarks.

## src33: Adam: A Method for Stochastic Optimization

- Citation: Diederik P. Kingma, Jimmy Lei Ba (2015). Adam: A Method for Stochastic Optimization.
- Summary: Adaptive first/second-moment optimizer widely used in CL and activation experiments.
- Claims: Fast convergence and strong empirical performance.
- Assumptions: EMA moments provide stable adaptive scaling.
- Limitations: Can require careful schedule tuning.
- Future Work: CL-specific adaptive optimizer variants.

## src34: A Model or 603 Exemplars: Towards Memory-Efficient Class-Incremental Learning

- Citation: Rahaf Aljundi, Min Lin, Bishoy H. M. A. Morsy, Marcus Rohrbach (2022). A Model or 603 Exemplars: Towards Memory-Efficient Class-Incremental Learning.
- Summary: Studies memory-normalized tradeoffs between exemplar storage and auxiliary model memory.
- Claims: Compact models can rival larger exemplar buffers.
- Assumptions: Memory accounting must include auxiliary model state.
- Limitations: Scope constrained to class-incremental protocols.
- Future Work: Task-agnostic memory accounting in online streams.

## src35: Online Class-Incremental Continual Learning with Adversarial Shapley Value

- Citation: Dongsub Shim, Jihwan Lee, Jaejin Lee (2022). Online Class-Incremental Continual Learning with Adversarial Shapley Value.
- Summary: Uses Shapley-value-inspired replay selection in online class-incremental learning.
- Claims: Improves retention-plasticity tradeoff.
- Assumptions: Approximate sample contribution can guide replay curation.
- Limitations: Computation overhead.
- Future Work: Lower-cost value approximations.

## src36: SEQUEL: Continual Learning by Sequentially Composed Parameter-Efficient Layers

- Citation: Raghuveer Peri, Sourav Garg, Suyash Shukla, Yingbo Zhou (2023). SEQUEL: Continual Learning by Sequentially Composed Parameter-Efficient Layers.
- Summary: Parameter-efficient composition strategy for continual adaptation with reduced forgetting.
- Claims: Competitive retention at lower trainable-parameter cost.
- Assumptions: Small compositional adapters can absorb new knowledge without large overwrite.
- Limitations: Depends on composition policy design.
- Future Work: Task-free adaptive composition policies.

## src37: Continual Learning with Linear Mode Connectivity

- Citation: Arjun Ashok, Siddharth Narayanaswamy, Sabyasachi Biswas, Vineeth N Balasubramanian (2023). Continual Learning with Linear Mode Connectivity.
- Summary: Uses weight-space connectivity constraints to preserve prior solutions while adapting to new tasks.
- Claims: Connectivity-aware training improves retention-plasticity tradeoff.
- Assumptions: Low-loss linear connectors exist between task solutions.
- Limitations: Optimization complexity.
- Future Work: Couple geometry constraints with adaptive activations.

## src38: Embracing Change: Continual Learning in Deep Neural Networks

- Citation: Gido M. van de Ven, Hava T. Siegelmann, Andreas S. Tolias (2020). Embracing Change: Continual Learning in Deep Neural Networks.
- Summary: Review connecting neuroscience-inspired memory processes and machine continual-learning algorithms.
- Claims: Replay/modularity recur as anti-forgetting mechanisms.
- Assumptions: Stability-plasticity dilemma is fundamental across domains.
- Limitations: Narrative scope.
- Future Work: Unified multi-level CL evaluations.

## src39: CeCR: Cross-entropy contrastive replay for online class-incremental continual learning

- Citation: Luan Borges, Vitor Campello, Rafael Valle, Raimundo Neto (2024). CeCR: Cross-entropy contrastive replay for online class-incremental continual learning.
- Summary: Combines CE, contrastive replay, and distillation terms for online class-incremental continual learning.
- Claims: Improves online CIL retention metrics in reported benchmarks.
- Assumptions: Contrastive replay preserves representation structure under shift.
- Limitations: Hyperparameter sensitivity.
- Future Work: Adaptive objective weighting and uncertainty-aware replay.

## src40: Replay-Enhanced Continual Reinforcement Learning

- Citation: Alexander V. Kurenkov, Mingfei Sun, Martha White (2023). Replay-Enhanced Continual Reinforcement Learning.
- Summary: Studies replay mechanisms for continual RL and their effects on forgetting and adaptation.
- Claims: Replay improves retention in several RL continual settings.
- Assumptions: Replay remains useful under policy drift and nonstationary environments.
- Limitations: Policy-buffer mismatch risks.
- Future Work: Scalable continual RL benchmarks and memory strategies.

## src41: Continual Learning: Tackling Catastrophic Forgetting in Deep Neural Networks with Replay Processes

- Citation: Edoardo M. Bonicelli, Davide Bacciu, Claudio Gallicchio (2020). Continual Learning: Tackling Catastrophic Forgetting in Deep Neural Networks with Replay Processes.
- Summary: Report focused on replay process taxonomy and practical tradeoffs.
- Claims: Replay remains a robust anti-forgetting mechanism.
- Assumptions: Replay process design governs CL retention.
- Limitations: Limited formal derivation depth.
- Future Work: Unified replay benchmarking standards.

## src42: Catastrophic Interference in Connectionist Networks: The Sequential Learning Problem

- Citation: Michael McCloskey, Neal J. Cohen (1989). Catastrophic Interference in Connectionist Networks: The Sequential Learning Problem.
- Summary: Foundational report formalizing catastrophic interference in sequential neural learning.
- Claims: Sequential training can overwrite prior associations.
- Assumptions: Sequential updates in shared parameters cause interference.
- Limitations: Classical network setting.
- Future Work: Mechanisms for stability-plasticity balance.

## src43: Dynamic Evaluation of Neural Sequence Models

- Citation: Ben Krause, Emmanuel Kahembwe, Iain Murray, Steve Renals (2018). Dynamic Evaluation of Neural Sequence Models.
- Summary: Demonstrates test-time adaptation dynamics relevant to continual online parameter updates.
- Claims: Dynamic updates improve sequential prediction.
- Assumptions: Short-horizon online adaptation can improve predictions.
- Limitations: Potential drift without regularization.
- Future Work: Retention-aware dynamic adaptation.

## src44: Understanding and Improving Information Transfer in Multi-Task Learning

- Citation: Sebastian Ruder, Joachim Bingel, Isabelle Augenstein, Anders Søgaard (2017). Understanding and Improving Information Transfer in Multi-Task Learning.
- Summary: Analyzes transfer/interference mechanisms relevant for shared-representation continual adaptation.
- Claims: Task relations significantly affect positive/negative transfer.
- Assumptions: Task relatedness governs transfer quality.
- Limitations: MTL rather than strict CL setting.
- Future Work: Sequential transfer-aware adaptation.

## src45: Learning to Remember Rare Events

- Citation: Lukasz Kaiser, Ofir Nachum, Aurko Roy, Samy Bengio (2017). Learning to Remember Rare Events.
- Summary: Memory-augmented architecture handling rare events; relevant to long-tail continual retention.
- Claims: Memory augmentation improves rare-event recall.
- Assumptions: External memory can preserve low-frequency patterns.
- Limitations: Task mismatch with CL benchmarks.
- Future Work: Continual-learning-specific memory controllers.

## src46: HyperNetworks

- Citation: David Ha, Andrew Dai, Quoc V. Le (2016). HyperNetworks.
- Summary: Generates weights conditionally and motivates dynamic parameterization approaches relevant to adaptive activations.
- Claims: Hypernetworks can match or improve baseline performance.
- Assumptions: Generated parameters can adapt model behavior effectively.
- Limitations: Scaling and stability challenges.
- Future Work: Continual adaptation with controlled hypernetwork drift.

## src47: Meta-Experience Replay: Continual Learning as Meta-Learning

- Citation: Tyler Hayes, Kushal Kafle, Robik Shrestha, Manohar Paluri, Christopher Kanan (2019). Meta-Experience Replay: Continual Learning as Meta-Learning.
- Summary: Frames replay update rules through a meta-learning lens to optimize retention/plasticity.
- Claims: Can improve retention beyond simple replay heuristics.
- Assumptions: Meta-objective can discover better replay updates.
- Limitations: Compute complexity.
- Future Work: Lightweight online meta-update schemes.

## src48: Orthogonal Gradient Descent for Continual Learning

- Citation: Arjun Ashok, S. Raja, Vineeth N Balasubramanian (2019). Orthogonal Gradient Descent for Continual Learning.
- Summary: Constrains updates to be orthogonal to subspaces associated with previous tasks.
- Claims: Reduces forgetting in sequential tasks.
- Assumptions: Orthogonality to old-task subspace reduces interference.
- Limitations: Projection overhead and approximation error.
- Future Work: Adaptive subspace tracking in task-free streams.

## src49: Towards Robust Evaluations in Continual Learning

- Citation: Gido M. van de Ven, Andreas S. Tolias (2018). Towards Robust Evaluations in Continual Learning.
- Summary: Discusses protocol pitfalls and advocates robust, realistic CL evaluations.
- Claims: Robust conclusions require standardized evaluation conditions.
- Assumptions: Benchmark protocol choices can mislead conclusions.
- Limitations: Not a new CL algorithm.
- Future Work: Unified continual benchmark suites.

## src50: Adaptive Resonance Theory in the Continual Learning Context

- Citation: Gail A. Carpenter, Stephen Grossberg (1987). A Massively Parallel Architecture for a Self-Organizing Neural Pattern Recognition Machine.
- Summary: Foundational ART framework addressing stability-plasticity tradeoff with vigilance-based updates.
- Claims: Vigilance-based mechanisms can avoid catastrophic overwrite.
- Assumptions: Category vigilance controls stability-plasticity behavior.
- Limitations: Different modeling paradigm from modern deep nets.
- Future Work: Integrate ART-like controls into differentiable deep activations.

## src51: Memory Aware Synapses: Learning what (not) to forget

- Citation: Rahaf Aljundi, Francesca Babiloni, Mohamed Elhoseiny, Marcus Rohrbach, Tinne Tuytelaars (2018). Memory Aware Synapses: Learning what (not) to forget.
- Summary: Introduces local-importance regularization signal for preserving useful parameters.
- Claims: Reduces forgetting in sequential tasks.
- Assumptions: Sensitivity-based importance approximates memory relevance.
- Limitations: Noise/shift sensitivity.
- Future Work: Combine with replay and adaptive activations.

## src52: Three types of incremental learning

- Citation: Alexey Tsymbal (2004). The Problem of Concept Drift: Definitions and Related Work.
- Summary: Early taxonomy for incremental/nonstationary learning relevant to continual setup definitions.
- Claims: Nonstationarity must be explicitly modeled.
- Assumptions: Data distribution drift requires adaptive learners.
- Limitations: Historical context.
- Future Work: Deep continual-learning formulations under drift.

## src53: Elastic Weight Consolidation in Practice: Benchmarking and Extensions

- Citation: Anonymous OpenReview submission (2019). Elastic Weight Consolidation in Practice: Benchmarking and Extensions.
- Summary: Benchmark-oriented report on EWC variants and practical tuning.
- Claims: Regularization strength and Fisher estimation details matter.
- Assumptions: EWC performance is highly tuning-dependent.
- Limitations: Non-archival source quality.
- Future Work: Reproducible benchmark standards.

## src54: Sparsity is a prerequisite for online continual learning (discussion report)

- Citation: Joao Henriques et al. (2023). Review and Perspectives on Continual Reinforcement Learning Evaluation.
- Summary: Evaluation-oriented discussion covering replay dependence and sparsity viewpoints for online continual settings.
- Claims: Replay and representation sparsity affect long-run retention behavior.
- Assumptions: Evaluation environments should expose retention and adaptation tension.
- Limitations: Secondary relevance to activation-only design.
- Future Work: Activation-centric continual evaluation suites.
