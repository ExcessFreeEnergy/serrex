# 1000-Layer Networks for Self-Supervised RL: Scaling Depth Can Enable New Goal-Reaching Capabilities

> **Abstract & Overview**: Scaling model capacity has driven dramatic phase transitions in natural language processing and computer vision, yet reinforcement learning (RL) has historically remained confined to shallow architectures (2–5 layers). When scaled deep, standard temporal difference (TD) methods (e.g., SAC, TD3, Q-learning) collapse due to non-stationarity, bootstrapping error propagation, and capacity/plasticity loss. This paper demonstrates that **Self-Supervised Goal-Conditioned Contrastive Reinforcement Learning (CRL)** unlocks monotonic depth scaling up to **1024 layers**, yielding $2\times$ to $50\times$ performance gains across complex locomotion, navigation, and manipulation tasks. Deeper networks not only improve success rates, but also unlock larger batch sizes, induce emergent topological representations of environment geometry, enable partial experience stitching, and exhibit qualitative behavioral phase transitions.

---

## 1. The Scaling Paradox in Reinforcement Learning

### 1.1 Why Standard Deep RL Collapses at Scale
In supervised learning and generative modeling (e.g., Llama 3, Stable Diffusion 3), networks scale to hundreds of layers because training optimizes a stationary cross-entropy or diffusion loss over fixed datasets. In contrast, deep RL typically employs networks with only 2 to 5 multi-layer perceptron (MLP) layers. Previous attempts to scale depth in RL have repeatedly encountered severe obstacles:

1. **Bootstrapping Instability & Overestimation**: Temporal Difference (TD) learning relies on the Bellman operator:
   $$Q(s, a) \leftarrow r + \gamma \max_{a'} Q(s', a')$$
   Errors in deep value approximators propagate recursively, leading to divergence, value explosion, and catastrophic policy degradation.
2. **Plasticity and Capacity Loss**: Continual distribution shifts in RL cause deeper networks to lose gradient rank and feature plasticity, collapsing into un-trainable representations.
3. **Low Feedback-to-Parameter Ratio**: RL rewards are sparse scalar signals. A sparse scalar reward provides very few informational bits per transition, making it difficult for millions of parameters to obtain sufficient supervisory signal.

### 1.2 The Resolution: Self-Supervised Contrastive RL (CRL)
The core insight is that **reinforcement learning and self-supervised learning are complementary**. Rather than performing scalar value regression over Bellman targets, **Contrastive RL** reformulates goal-reaching as self-supervised representation learning via a generalized cross-entropy / classification objective (InfoNCE). Because it discards recursive bootstrapping in favor of trajectory classification, the training dynamics remain stable even when scaled to 1,000+ layers.

---

## 2. Theoretical Foundations: Goal-Conditioned Contrastive RL

### 2.1 Goal-Conditioned Markov Decision Processes (GCMDP)
A goal-conditioned MDP is formalized as $\mathcal{M}_g = (\mathcal{S}, \mathcal{A}, p_0, p, p_g, r_g, \gamma)$:
- State space $\mathcal{S}$, Action space $\mathcal{A}$.
- Goal space $\mathcal{G}$, related to states via mapping $f: \mathcal{S} \to \mathcal{G}$.
- Prior goal distribution $p_g(g)$.
- Sparse indicator reward:
  $$r_g(s_t, a_t) \triangleq (1 - \gamma) p(s_{t+1} = g \mid s_t, a_t)$$
- The goal-conditioned value function corresponds to the discounted state visitation density:
  $$Q^\pi_g(s, a) \triangleq p^{\pi(\cdot \mid \cdot, g)}_\gamma(g \mid s, a) = (1 - \gamma) \sum_{t=0}^\infty \gamma^t p^\pi_t(s_t = g \mid s_0 = s, a_0 = a)$$

### 2.2 The Contrastive Actor-Critic Objective
Contrastive RL parameterizes the critic as an energy-based metric between a state-action embedding $\phi(s, a)$ and a goal embedding $\psi(g)$:
$$f_{\phi, \psi}(s, a, g) = -\|\phi(s, a) - \psi(g)\|_2$$

The critic is trained using the **InfoNCE** mutual information lower bound across batches $\mathcal{B}$:
$$\mathcal{L}_{\text{critic}}(\phi, \psi) = -\mathbb{E}_{\mathcal{B}} \left[ \log \frac{\exp\left(f_{\phi, \psi}(s_i, a_i, g_i)\right)}{\exp\left(f_{\phi, \psi}(s_i, a_i, g_i)\right) + \sum_{j \neq i} \exp\left(f_{\phi, \psi}(s_i, a_i, g_j)\right)} \right]$$
where:
- $(s_i, a_i, g_i)$ is a **positive pair**: goal $g_i$ is a future state sampled from the same trajectory as $(s_i, a_i)$.
- $g_j$ are **negative pairs**: goals sampled from independent, random trajectories.

The actor $\pi_\theta(a \mid s, g)$ is trained to directly maximize the critic's predicted similarity:
$$\mathcal{L}_{\text{actor}}(\theta) = -\mathbb{E}_{s \sim \mathcal{B}, g \sim \mathcal{B}, a \sim \pi_\theta(\cdot \mid s, g)} \left[ f_{\phi, \psi}(s, a, g) \right]$$

Because InfoNCE is mathematically equivalent to categorical cross-entropy over trajectory classification, it eliminates the deadly triad of RL (function approximation + bootstrapping + off-policy training) by removing bootstrapping entirely.

---

## 3. Architecture for Extreme Depth (Up to 1024 Layers)

To prevent vanishing/exploding gradients across hundreds of layers, the network architecture integrates three essential components:

```
Input Representation h_0: (s, a) or (g)
      │
      ▼
┌────────────────────────────────────────────────────────┐
│ Residual Block i                                       │
│                                                        │
│  h_i ──┬───────────────────────────────────────┐       │
│        ▼                                       │       │
│  [ Dense Layer 1 (Width W) ]                   │       │
│        ▼                                       │       │
│  [ Layer Normalization ]                       │       │
│        ▼                                       │       │
│  [ Swish (SiLU) Activation ]                   │       │
│        ▼                                       │ (Skip)│
│  [ Dense Layer 2 (Width W) ]                   │       │
│        ▼                                       │       │
│  [ Layer Normalization ]                       │       │
│        ▼                                       │       │
│  [ Swish (SiLU) Activation ]                   │       │
│        ▼                                       │       │
│        + <─────────────────────────────────────┘       │
│        ▼                                               │
│  h_{i+1}                                               │
└────────────────────────────────────────────────────────┘
      │
     ... (Repeated across D layers: 8, 16, 32, 64, 256, 1024)
      ▼
Output Embedding: \phi(s, a) \in R^d  or  \psi(g) \in R^d
```

### 3.1 The Architectural Triad
1. **Residual Identity Connections**:
   $$h_{i+1} = h_i + F_i(h_i)$$
   Guarantees direct gradient highways from the output loss back to the earliest layers, preventing gradient dissipation.
2. **Pre-Activation Layer Normalization**:
   Stabilizes internal covariate shift across layers and prevents unbounded activation norm growth.
3. **Smooth Non-Linearities (Swish / SiLU)**:
   Swish ($x \cdot \sigma(\beta x)$) provides non-zero gradient flow in the negative regime, outperforming ReLU, which causes dead-neuron collapses in 100+ layer networks.
4. **Hyperspherical Weight Normalization (SimBa-v2 upgrade)**:
   Projecting weight tensors onto the unit-norm hypersphere after gradient updates further accelerates training stability and sample efficiency.

---

## 4. Key Empirical Discoveries & Analysis

### 4.1 Depth vs. Width: Depth is the Superior Scaling Axis
- **Parameter Efficiency**: A network of width 2048 with 4 layers contains $\sim 35\text{M}$ parameters ($O(D \cdot W^2)$). A network of depth 32 with width 256 contains only $\sim 2\text{M}$ parameters.
- **Performance**: Doubling depth to 8 layers with width 256 consistently outperforms 4-layer networks of width 2048 across all tested environments.
- **Dimensionality Correlation**: The advantage of depth scaling becomes more pronounced as observation dimensionality increases (e.g., Humanoid with $\dim = 268$ exhibits massive depth scaling gains compared to simple planar arms).

### 4.2 Actor vs. Critic Scaling Dynamics
- Scaling the **Critic depth** is the primary driver of performance in goal-conditioned RL.
- While prior TD-scaling works (SimBa, BRO) found that scaling the actor degraded performance, scaled CRL benefits from **joint scaling**: a deep critic provides a smooth, un-corrupted gradient landscape that enables deep actors to optimize effectively.

### 4.3 Deep Networks Unlock Large Batch Size Scaling
In classical RL, increasing batch size provides diminishing returns or hurts learning. In CRL, scaling batch size is strictly coupled with network depth:
- Shallow networks (depth 4) saturate and cannot exploit batch sizes beyond 512.
- Deep networks (depth 64+) continue to improve monotonically as batch size scales from 512 to 2048 and 8192, unlocking massive distributed GPU parallelism.

### 4.4 Emergence of Qualitative Behavioral Phase Transitions
Rather than continuous linear improvements, depth scaling produces sudden, non-linear **emergent behaviors** once critical depth thresholds are crossed:

```
[Depth 4]   --> Flailing / Falling (rudimentary forward momentum)
[Depth 16]  --> Emergence of coordinated, upright bipedal walking
[Depth 64]  --> Navigating around complex U-Maze obstacles
[Depth 256] --> Parkour-like maneuvering: folding into leveraged positions
                to vault over barriers and worming through tight corridors
[Depth 1024]--> Robust long-horizon traversal across the hardest maze domains
```

### 4.5 Why Depth Scaling Works in CRL
1. **Topological Representation Learning**: Shallow critics proxy temporal distance with naive Euclidean distance, getting trapped when goals are on the other side of an obstacle. Deep critics learn the true geodesic manifold topology of the environment.
2. **Goal-Proximal Capacity Allocation**: Deep networks dedicate higher representational density and embedding variance to state-space regions near the goal, providing high-resolution policy guidance near task completion.
3. **Partial Experience Stitching**: Deeper networks effectively stitch non-overlapping sub-trajectories $(A \to B)$ and $(B \to C)$ to navigate long-horizon goals $(A \to C)$ without explicit demonstration.

---

## 5. PufferLib Integration & Automated Proof Search in Serrex

While the original paper evaluated continuous robotics benchmarks (JaxGCRL, Brax, MJX), the principles of **1000-Layer Self-Supervised Contrastive RL** directly empower high-speed mathematical theorem proving and discrete Lie group untangling in Serrex.

```
       SERREX MATHEMATICAL THEOREM PROVING PIPELINE
============================================================
[Hypothesis Frame S_0] ---> (Discrete Lie Actions GL(d, R))
                                    │
                                    ▼
       High-Throughput PufferLib Vectorized C Engine
           (10M+ SPS via OpenMP + AVX2 SIMD)
                                    │
                                    ▼
       Self-Supervised Contrastive Lie Manifold Critic
       [128 - 256 Layer ResNet + LayerNorm + Swish]
           Computes Geodesic Distance d(S_t, I_d)
                                    │
                                    ▼
       Curriculum Scaffolding & Go-Explore Stepping Stones
           (Peephole Rewriting -> Certificate Export)
```

### 5.1 High-Throughput C Simulation Meets Deep Contrastive Critics
1. **Overcoming Sample Starvation**:
   - Deep residual networks (128–1024 layers) require enormous data coverage to avoid representation collapse and overfitting.
   - PufferLib's pure C environment engine executes at **> 1,000,000 steps per second per core**, streaming millions of transitions directly into pinned GPU memory. This eliminates the CPU environment bottleneck, allowing deep networks to be trained on mathematical proof search using single-node commodity workstations.
2. **Replacing Euclidean Loss with Manifold Geodesic Critics**:
   - In Serrex, the objective is to find a generator word $W = \prod G_{w_i}$ such that $W S_0 = I_d$.
   - Naive Frobenius norm loss $\|S_t - I_d\|_F^2$ is extrinsic and deceptive (acting like the Euclidean distance proxy in the Ant U-Maze). Two matrices can be close in Euclidean norm but separated by vast Cayley graph distances due to non-commutative group structure.
   - A deep Contrastive Critic trained via InfoNCE learns the **intrinsic Riemannian / Cayley distance** on the Lie group $SL(d, \mathbb{R})$ or $Sp(2n, \mathbb{R})$, guiding the agent along shortest geodesic paths and bypassing local algebraic obstructions.

### 5.2 The PufferLib Engineering Hierarchy (The Choe Doctrine)
In *"Scaffolding to Superhuman: How Curriculum Learning Solved 2048 and Tetris"*, Kyoung Whan Choe established the foundational engineering hierarchy for conquering hard combinatorial environments:
> **"Nail observation and reward design first $\to$ design curriculum scaffolding second $\to$ scale network capacity last."**

Applied to Serrex's automated mathematical proof search:

1. **Phase 1: Observation & Invariant Design (Representation First)**:
   - Feeding raw matrix entries $S_t \in \mathbb{R}^{d \times d}$ causes coordinate-frame disorientation.
   - Augment observations with coordinate-invariant algebraic features:
     - Characteristic polynomial invariants ($\text{tr}(S_t^k)$ for $k \in \{1, \dots, d\}$).
     - Lie algebra projection $\log(S_t)$ and commutator bracket norms $\|[S_t, G_i]\|_F$.
     - Symplectic bilinear defect $J - S_t^T J S_t$.
   - Just as logarithmic tile representations and corner-alignment heuristics unlocked 2048, algebraic invariant embeddings provide the inductive bias necessary for early gradient flow.

2. **Phase 2: Curriculum Scaffolding & Endgame Environments**:
   - In 2048, an agent starting from empty grids rarely sees 4096+ tiles. Spawning directly into endgame states (e.g., 8192/16384 tiles pre-placed in corners) allowed the policy to master high-tile merges first.
   - **Serrex Homotopy Scaffolding**: Initializing environments with an Automatic Domain Randomization (ADR) scramble depth $k_{\text{scramble}} \in [1, K_{\max}]$. At early stages, the policy learns to untangle matrices scrambled by only 1 to 3 generator steps.
   - **Endgame-Only Environments**: Allocating a fixed worker pool (e.g., 20% of PufferLib vector environments) exclusively to endgame states (states with proof loss $\mathcal{L} < 0.1$ or Cayley distance $\le 4$ from identity). This guarantees persistent gradient coverage on the delicate final proof steps and eliminates late-stage policy collapse.

3. **Phase 3: Network Depth Scaling (Capacity Last)**:
   - Only after observation invariants and curriculum scaffolding are stabilized does scaling network depth from 4 to 64, 128, or 256 layers yield its full phase-transition potential.
   - Extreme depth unlocks **Partial Experience Stitching** across disjoint algebraic lemmas:
     $$S_0 \xrightarrow{\;W_1\;} S_{\text{lemma}} \quad \text{and} \quad S_{\text{lemma}} \xrightarrow{\;W_2\;} I_d \implies S_0 \xrightarrow{\;W_2 W_1\;} I_d$$
     The deep contrastive critic stitches independent theorem reductions discovered across disparate rollouts into a unified, minimal-length formal certificate word $W$.

### 5.3 Pareto Hyperparameter Sweeps at Ultra-High SPS
PufferLib's execution speed (1M–4M SPS/core) fundamentally changes the iteration cycle:
- A complete 50-million-step proof search trial completes in **15 to 30 seconds** across an 8-core CPU.
- This speed unlocks exhaustive **Pareto hyperparameter sweeps** (using PufferLib's Protein sweeper):
  - Jointly sweeping learning rates ($\alpha \in [10^{-5}, 10^{-3}]$), batch sizes ($B \in [512, 8192]$), InfoNCE temperature ($\tau \in [0.05, 0.5]$), and ResNet block depth ($D \in [16, 256]$).
  - Rapidly pruning suboptimal architectures and converging onto the Pareto frontier of proof resolution speed vs. certificate word length.

---

## 6. Citation & References

```bibtex
@article{cai20251000layer,
  title         = {1000 Layer Networks for Self-Supervised RL: Scaling Depth Can Enable New Goal-Reaching Capabilities},
  author        = {Colin Cai and Ishaan Javali and Michal Bortkiewicz and Benjamin Eysenbach},
  journal       = {arXiv preprint arXiv:2503.14858},
  year          = {2025},
  eprint        = {2503.14858},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2503.14858}
}

@article{eysenbach2022contrastive,
  title     = {Contrastive Learning as Goal-Conditioned Reinforcement Learning},
  author    = {Benjamin Eysenbach and Tianjun Zhang and Sergey Levine and Ruslan Salakhutdinov},
  journal   = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {35},
  pages     = {35603--35620},
  year      = {2022}
}

@misc{choe2025curriculum2048,
  title        = {Scaffolding to Superhuman: How Curriculum Learning Solved 2048 and Tetris},
  author       = {Kyoung Whan Choe},
  howpublished = {\url{https://kywch.github.io/blog/2025/12/curriculum-learning-2048-tetris/}},
  year         = {2025},
  note         = {PufferLib Technical Blog}
}
```
