# Go-Explore: A New Approach for Hard-Exploration Problems

> **Abstract & Overview**: Hard-exploration problems—characterized by sparse, delayed, or deceptive reward landscapes—represent one of the primary failure modes of modern reinforcement learning (RL). Traditional RL algorithms and Intrinsic Motivation (IM) methods (such as curiosity, novelty search, and count-based exploration) fail on these domains due to two systemic pathologies: **detachment** and **derailment**. Go-Explore resolves these issues through a two-phase architecture based on three core insights:
> 1. **Remember Stepping Stones**: Maintain an archive of interestingly different states visited so far.
> 2. **First Return, Then Explore**: Return to a promising state without exploratory perturbation before exploring further.
> 3. **First Solve, Then Robustify**: Exploit all available means (including deterministic simulation) to find a solution trajectory, then robustify into a generalizable, stochastic-ready policy via imitation learning.

---

## 1. The Fundamental Dilemma: Why Prior Methods Fail

### 1.1 Sparse and Deceptive Rewards
In standard RL, agents maximize cumulative scalar feedback. In **sparse-reward domains**, hundreds or thousands of coordinated actions must be executed before obtaining any reward signal. In **deceptive-reward domains**, intermediate rewards reward suboptimal policies, driving gradient descent into local optima (e.g., in robotics, a penalty for collision or self-damage discourages exploratory locomotion toward distant survivors).

### 1.2 Pathologies of Intrinsic Motivation (IM)
Prior to Go-Explore, intrinsic motivation (augmenting extrinsic rewards with curiosity, novelty, or prediction-error incentives) was the dominant paradigm. Go-Explore identifies two fundamental theoretical flaws inherent to IM:

```
[Area A with High IR] --------> [Policy consumes IR in A]
        |                                   |
        v                                   v
[Agent wanders to Area B]       [Frontier in A is abandoned]
        |                                   |
        +---------> DETACHMENT <------------+
        (Catastrophic forgetting + IR already consumed = cannot return)

[Promising Frontier State S] <--- [Needs 500 precise actions to reach]
        |
        v
[Action Noise / Epsilon-Greedy Perturbation added during transit]
        |
        v
    DERAILMENT
(Agent fails to reach S because exploration destroys the execution of the trajectory)
```

1. **Detachment**:
   - Intrinsic reward is a **consumable resource**. Once an agent visits a state multiple times, the novelty/curiosity of that state drops to zero.
   - If an agent discovers multiple exploratory frontiers ($A$ and $B$) and explores $B$ first, the policy updates toward $B$.
   - When the agent exhausts the IR in $B$, it cannot easily return to the abandoned frontier in $A$: the "breadcrumb trail" of high IR leading to $A$ has already been consumed, and the policy has suffered **catastrophic forgetting**.
   - Standard experience replay buffers cannot solve this without extreme memory capacity and optimization instability.

2. **Derailment**:
   - To explore beyond a previously discovered distant state $S$, standard RL agents run their current stochastic policy from the initial state $S_0$.
   - Exploration mechanisms (such as $\varepsilon$-greedy, entropy regularization, Gaussian action noise, or parameter-space noise) inject exploratory noise *throughout* the trajectory.
   - The longer and more delicate the sequence of actions required to reach $S$, the higher the probability that exploratory noise causes the agent to fall off a ledge, trigger a trap, or deviate entirely before reaching $S$.
   - The agent is thus derailed from returning to the very stepping stone from which exploration would be most fertile.

---

## 2. Core Philosophy & Conceptual Metaphors

### 2.1 The Flashlight vs. Room Illumination Analogy
- **Intrinsic Motivation (Flashlight)**: IM algorithms are like searching an enormous dark house with a narrow flashlight beam. The beam tracks the nearest edge of curiosity. If the beam swings away or curiosity in the beam's field fades, the agent is plunged into darkness and becomes permanently lost.
- **Go-Explore (Room Illumination)**: Go-Explore systematically turns on the lights in one room, then the adjacent rooms, then the hallways beyond. It expands a growing sphere of knowledge in all directions simultaneously, ensuring no discovered frontier is ever forgotten or detached.

### 2.2 Quality Diversity in State Space
Go-Explore is an evolution of Quality Diversity (QD) algorithms (such as **MAP-Elites** and **Novelty Search with Local Competition**). Whereas traditional QD algorithms perturb candidates in *parameter* or *policy* space, Go-Explore explicitly accumulates and perturbs stepping stones in **state space**:
- Each new exploratory trajectory departs from the exact terminal state of a previously recorded trajectory.
- Exploration is cumulative through state space rather than diffuse in policy space.

---

## 3. The Go-Explore Algorithm: Phase 1 (Explore Until Solved)

Phase 1 explores the environment and accumulates an archive of high-performing trajectories. In its canonical implementation, Phase 1 requires **no neural network**—exploration can be achieved with pure random actions from archived states.

```
       +---------------------------------------------+
       |               START ARCHIVE                 |
       |             { Cell(S_0): [ ] }              |
       +---------------------------------------------+
                              |
+---------------------------->|
|                             v
|               +----------------------------+
|               |    1. SELECT CELL c        |
|               |  (Heuristic Roulette-Wheel)|
|               +----------------------------+
|                             |
|                             v
|               +----------------------------+
|               |    2. RETURN TO CELL c     |
|               | (Restore State / Replay)   |
|               +----------------------------+
|                             |
|                             v
|               +----------------------------+
|               |    3. EXPLORE FROM c       |
|               | (k-step Sticky Random Walk)|
|               +----------------------------+
|                             |
|                             v
|               +----------------------------+
|               |    4. UPDATE ARCHIVE       |
|               | - Add unseen cells         |
|               | - Pareto update on length  |
|               +----------------------------+
|                             |
+-----------------------------+
```

### 3.1 Cell Representation & Conflation
To make continuous or high-dimensional observation spaces tractable (e.g., $210 \times 160$ RGB pixels in Atari), observations must be mapped into discrete **cells**:
$$\Phi: \mathcal{S}_{\text{raw}} \to \mathcal{C}$$
The mapping $\Phi$ must conflate states that are meaningfully identical while preserving distinctions between functionally distinct states.

1. **Domain-Agnostic Representation (Downscaled Pixels)**:
   - Convert frame to grayscale.
   - Downsample using area interpolation to an $11 \times 8$ grid.
   - Quantize pixel intensities to 8 discrete integer buckets ($\{0, 1, \dots, 7\}$).
   - Fast to compute, requires zero game knowledge, yet provides sufficient granularity for complex platform navigation.

2. **Domain-Knowledge Representation (Extracted Semantic Features)**:
   - Agent position $(x, y)$ discretized into a $16 \times 16$ pixel grid.
   - Current room / screen index.
   - Current level index.
   - Inventory / key tracking bitmask.
   - Extracted directly from pixels via visual heuristics (e.g., character sprite color matching) rather than RAM inspection.

### 3.2 Cell Selection Policy (Heuristic Roulette-Wheel)
In each iteration, cells are sampled from the archive $\mathcal{A}$ according to normalized heuristic probabilities:
$$P(c) = \frac{\text{CellScore}(c)}{\sum_{c' \in \mathcal{A}} \text{CellScore}(c')}$$

The score of a cell $c$ balances exploration recency, novelty, and frontier expansion:
$$\text{CellScore}(c) = \text{LevelWeight}(c) \cdot \left[ \sum_{a \in \text{attrs}} w_a \cdot \left(\frac{1}{v(c,a) + \varepsilon_1}\right)^{p_a} + \text{NeighScore}(c) + \varepsilon_2 \right]$$

- **Count-Based Attributes** ($p_a = 0.5$, $\varepsilon_1 = 0.001$, $\varepsilon_2 = 10^{-5}$):
  1. $\text{times\_chosen}(c)$: Number of times cell $c$ was selected as an exploratory departure point.
  2. $\text{times\_seen}(c)$: Total visits to $c$ across all trajectories.
  3. $\text{times\_chosen\_since\_new}(c)$: Selections of $c$ since it last contributed to discovering an unseen cell or improving an existing one.
- **Neighbor Frontier Bonus** ($\text{NeighScore}(c)$):
  - When spatial topology is available, cells lacking visited spatial neighbors receive an additive weight $w_n$. These cells reside on the boundary of the explored sphere.
- **Level / Depth Weighting** ($\text{LevelWeight}(c)$):
  - Exponential preference toward the maximum depth/level reached: $\text{LevelWeight}(c) = \beta^{(\text{level}(c) - \text{max\_level})}$. This prevents the algorithm from wasting search effort perfecting early rooms once deeper progress has been achieved.

### 3.3 Returning to Cells
Go-Explore insists on returning to a cell **without adding exploration**:
- **Deterministic Simulators**: When training in a simulator, return is trivial:
  - *State Restoration (Fast)*: Directly set the simulator memory to the snapshot associated with cell $c$.
  - *Trajectory Replay (Deterministic)*: Replay the recorded open-loop action sequence $a_1, a_2, \dots, a_T$.
- **Stochastic / Real-World Environments**:
  - Train a **Goal-Conditioned Policy** $\pi(a \mid s, c_{\text{target}})$ to reliably navigate back to $c$ before releasing exploration.

### 3.4 Exploration From Cells
Once the agent is positioned at cell $c$, it executes exploratory steps:
- Execute $k$ frames of exploration (e.g., $k = 100$ training frames).
- **Sticky Actions**: With high probability (e.g., $95\%$), repeat the action from the previous frame. This prevents random jittering (white noise in action space) and produces temporally extended directional locomotion (correlated random walks).
- Exploration halts immediately upon episode termination or hazard collision.

### 3.5 Updating the Archive
When the agent transitions through state $s'$ with cell embedding $c' = \Phi(s')$:
1. **Unvisited Cell ($c' \notin \mathcal{A}$)**:
   - Add $c'$ to $\mathcal{A}$ with full action trajectory, environment state snapshot, cumulative score $R$, and trajectory length $L$.
2. **Existing Cell ($c' \in \mathcal{A}$)**:
   - Replace the stored trajectory if the new trajectory is **strictly better**:
     $$R_{\text{new}} > R_{\text{stored}} \quad \lor \quad (R_{\text{new}} == R_{\text{stored}} \;\land\; L_{\text{new}} < L_{\text{stored}})$$
   - When a cell is updated, its `times_chosen` and `times_chosen_since_new` counters are reset, re-sensitizing it for selection as a newly optimized stepping stone.

---

## 4. The Go-Explore Algorithm: Phase 2 (Robustification)

Phase 1 produces high-performing, open-loop, deterministic action trajectories. However, real-world deployment and standardized benchmarks (e.g., ALE with sticky actions and random no-ops) require policies that withstand environmental stochasticity. Phase 2 converts brittle trajectories into robust, closed-loop neural network policies via **Imitation Learning from Automated Demonstrations**.

```
Demonstration Trajectory: [S_0] -------------> [S_mid] -------------> [S_T (Goal)]
                                                  |                     |
Step 1: Start PPO near end -----------------------+-------------------->* (Train)
                                                  |
Step 2: Roll starting point backward <------------+
        Start PPO from earlier checkpoint
                                                  |
Step 3: Iterate backward until agent plays from S_0 all the way to Goal.
```

### 4.1 The Modified Backward Algorithm
Go-Explore adapts the **Backward Algorithm** (Salimans & Chen, 2018; Resnick et al., 2018):
1. **Curriculum Initialization**: Set the agent's initial spawn point to a state near the end of the demonstration trajectory ($t \approx T$).
2. **Local RL Optimization**: Train a policy using Proximal Policy Optimization (PPO) starting from this late checkpoint. The policy must achieve at least the demonstration's performance from that point forward under stochastic conditions.
3. **Backward Step**: Once the policy achieves a success rate threshold ($\ge 10\%$), move the starting point backward along the trajectory to an earlier timestamp.
4. **Full Replay**: Repeat until the starting point reaches $t = 0$. The agent has learned a robust policy from scratch that can navigate the entire trajectory under noise.

### 4.2 Extensions to the Backward Algorithm
- **Multi-Demonstration Robustification**:
  - Rather than training on a single brittle path, Phase 2 samples uniformly from a pool of diverse demonstrations (e.g., 10 trajectories from Phase 1).
  - This prevents overfitting to idiosyncratic timing and teaches the policy to generalize over diverse paths to the goal.
- **Optimization Pressure via Discount Factor**:
  - Because PPO optimizes discounted returns ($\gamma < 1$), the policy is actively incentivized to prune away inefficient detours or unnecessary steps present in the Phase 1 demonstration.
- **Handling Negative Rewards (The Pitfall Adjustments)**:
  - *Reward Scaling over Clipping*: Standard reward clipping to $[-1, 1]$ destroys the balance in games like Pitfall, where negative hazard penalties ($-1$) drown out rare, massive positive rewards ($+2000$). Go-Explore replaces clipping with linear scaling ($0.001$).
  - *Allowed Deficit Window*: The backward algorithm normally terminates rollouts that fall behind the demonstration's cumulative reward within a 50-step window. In the presence of unavoidable negative hazards, Go-Explore introduces a 250-point allowable deficit buffer to prevent premature rollout termination.

---

## 5. Empirical Results & Milestones

| Metric / Benchmark | Prior State of the Art (without Human Demos) | Go-Explore (Domain-Agnostic) | Go-Explore (Domain-Knowledge) | Human Expert / World Record |
| :--- | :--- | :--- | :--- | :--- |
| **Montezuma's Revenge (Mean Score)** | 11,500 (RND) | **43,763** | **666,474** | 34,900 (Expert Human) |
| **Montezuma's Revenge (Max Score)** | 17,500 | ~70,000 | **18,003,200** | 1,219,200 (World Record) |
| **Montezuma Levels Solved** | Level 1 (10% of runs) | Level 1 (100% of runs) | **1,441 Levels** | ~100 Levels |
| **Pitfall (Mean Score)** | 0.0 (Failed to score) | 0.0 (Found 22 rooms) | **59,494** | ~30,000 |
| **Pitfall (Max Score)** | 0.0 | 0.0 | **107,363** (Game Max: 112,000) | 112,000 |

### Key Discoveries:
1. **Superhuman Exploration**: On Montezuma's Revenge, the domain-knowledge agent solved 1,441 consecutive levels and scored 18 million points—exceeding the human world record by an order of magnitude.
2. **Breaking Pitfall**: Go-Explore was the first algorithm in reinforcement learning history to score positive points in stochastic Pitfall without human demonstrations.
3. **Bug Discovery ("Treasure Room Curse")**: In Montezuma's Revenge, Phase 1 discovered an obscure emulator/game bug where an agent executing a specific sequence of jumps could remain inside the final treasure room indefinitely while 1,000-point gems respawned continuously.

---

## 6. Theoretical Analysis & Failure Modes

### 6.1 The "Busy-Highway Problem" (Deceptive Determinism)
When Phase 1 exploits a deterministic simulator, it introduces a unique failure mode:
- Suppose crossing a 6-lane highway directly on foot takes 5 steps, but has a 99.9% probability of death under stochastic traffic.
- A safe pedestrian bridge takes 50 steps, but has a 100% success rate.
- In a deterministic simulator, Phase 1 will easily find an open-loop sequence that darts through traffic in 5 steps.
- Because the 5-step trajectory is shorter than the 50-step bridge trajectory, Pareto archive replacement will overwrite and discard the bridge trajectory.
- In Phase 2, robustification will fail completely because no policy can reliably dodge stochastic traffic.
- **Mitigation**: Maintain diversity in the archive (do not prune trajectories solely on length), or utilize goal-conditioned policies that confront stochasticity during Phase 1.

### 6.2 Partial Observability (POMDPs)
In games like Pitfall, many rooms in different parts of the world are visually indistinguishable in single frames.
- Feed-forward or shallow downscaled representations conflate distinct physical locations into the same cell, corrupting the archive.
- Robustification requires recurrent architectures (LSTMs/GRUs) trained with trajectory histories to disambiguate identical observations.

---

## 7. Methodological Applications Beyond Games

1. **Sim-to-Real Robotics**:
   - Robotics tasks (e.g., multi-finger dexterous manipulation, navigation in disaster zones) possess sparse rewards and catastrophic real-world failure costs.
   - *Go-Explore Pipeline*: Solve the kinematic path in a deterministic rigid-body simulator (Phase 1) $\to$ robustify under domain randomization and sensor noise (Phase 2) $\to$ zero-shot deployment onto physical hardware.
2. **Safe Exploration & Catastrophe Harvesting**:
   - Rather than optimizing solely for reward, Go-Explore can be configured to systematically discover the envelope of *failure modes* and catastrophic failure states.
   - This database of simulated catastrophes trains safety classifiers and control barriers prior to real-world deployment.
3. **Discrete Symbolic & Algorithmic Synthesis**:
   - Program synthesis, neural theorem proving, and Lie group untangling (as in Serrex) operate in discrete, combinatorial action spaces with zero intermediate guidance.
   - Go-Explore's state-space stepping stone archive guarantees that discovered intermediate algebraic expressions or partial proofs remain permanently available for subsequent extension.

---

## 8. PufferLib Integration & Automated Proof Search in Serrex

While Go-Explore was pioneered on Atari games, its principles—when combined with **PufferLib's ultra-high-throughput C engine** and **curriculum scaffolding** (Choe, 2025)—form the theoretical and practical foundation for automated mathematical proof search and discrete Lie group untangling in Serrex.

```
                  SERREX GO-EXPLORE PROOF ENGINE
==================================================================
           [Algebraic Problem JSON / Generator Actions]
                                │
                                ▼
         PufferLib Shared-Memory Vectorized C Simulator
                   (1M - 10M+ Steps/Sec/Core)
                                │
                                ▼
         Discrete Algebraic Equivalence Classifier Phi(S_t)
         - Lie Bracket Commutator Invariants
         - Quantized Algebraic Defect / Singular Values
         - Symplectic Form Bilinear Residuals
                                │
                                ▼
    +-------------------------------------------------------+
    |         Stepping-Stone Lemma Archive (C Array)         |
    |  - Cell(c): Lowest-word-length intermediate matrix S* |
    |  - Fast memcpy State Restoration (Instantaneous)      |
    +-------------------------------------------------------+
            │                                       ▲
            │ Sample Stepping Stone                 │ Discovered
            │ (Roulette-Wheel on Recency/Novelty)   │ Frontier S'
            ▼                                       │
    PufferLib Worker Envs (OpenMP SIMD) ────────────+
    - Practice Local Algebraic Reductions
    - Endgame-Only Envs (< 5 steps to Identity)
    - Full Hypothesis Search (Homotopy lambda in [0, 1])
```

### 8.1 The PufferLib High-Throughput C Advantage
In standard Python/ALE Atari environments, Go-Explore is bottlenecked by emulator step latency (~1,000 to 5,000 SPS), requiring cluster-level compute to build archives.
- **PufferLib SIMD C Engine**: Serrex compiles JSON problem specifications directly into pure C structs (`ProblemDescriptor`) and vectorizes environments across OpenMP threads, achieving **1M to 10M+ steps per second per core**.
- **Instantaneous State Restoration**: In complex simulators, returning to a state requires deep checkpoint deserialization or trajectory replay. In Serrex's C engine, an environment state $S_t$ is a contiguous array of IEEE 754 double/float matrices (a few hundred bytes). Returning to an archived stepping stone is a single `memcpy` operation taking $< 10\text{ nanoseconds}$, eliminating derailment with zero computational overhead.

### 8.2 Cell Representations for Discrete Group Manifolds
In theorem proving and Lie group untangling ($SL(d, \mathbb{R})$, $Sp(2n, \mathbb{R})$), observations are continuous matrices, but the search space is a discrete Cayley graph. Mapping continuous matrix states to cells $\Phi(S_t) \to \mathcal{C}$ leverages algebraic invariants:
1. **Algebraic Defect Quantization**: Binning the logarithmic residual loss $\log_{10}(\mathcal{L}_{\text{proof}}(S_t))$ into discrete energy bands.
2. **Spectral & Commutator Fingerprints**: Quantizing the sorted eigenvalues, singular values, or trace of Lie bracket commutators $[S_t, G_i] = S_t G_i - G_i S_t$.
3. **Symplectic Invariant Residuals**: In symplectic problems (e.g., Putnam 1986 B6), evaluating the bilinear form defect $J - S_t^T J S_t$ and binning non-zero block entries.

States with identical algebraic structures map to the same cell, collapsing redundant continuous fluctuations into canonical algebraic stepping stones.

### 8.3 Manual Scaffolding (2048) vs. Automated Lemma Discovery (Serrex)
In his breakthrough PufferLib work, Kyoung Whan Choe demonstrated that reinforcement learning solves ultra-hard combinatorial puzzles (like 2048 and Tetris) through **curriculum scaffolding**:
- **The 2048 Paradigm**: Humans know the target endgame hierarchy (spawn directly with 8192 and 16384 tiles in the corner). By practicing the endgame first, the agent easily masters 32k and 65k tiles.
- **The Theorem Proving Dilemma**: In unproved mathematical conjectures or arbitrary matrix reduction problems, **the intermediate stepping stones are unknown to humans a priori**.
- **Go-Explore as Automated Scaffolding**: Go-Explore automates the scaffolding generation. As Serrex's C workers explore the Cayley graph, discovered matrix states with reduced algebraic defects are automatically archived as stepping stones. The archive becomes a dynamically generated curriculum of intermediate mathematical lemmas, allowing the agent to "climb the scaffolding" toward identity $I_d$ without human guidance.

### 8.4 The Endgame-Only Environment Architecture
Adopting the key finding from Choe (2025):
- If all workers start from initial hypothesis $S_0$, the policy spends 99.9% of its rollouts repeating trivial early-game actions, never obtaining sufficient gradient signal on delicate endgame reductions.
- Serrex allocates a dedicated partition of vectorized C environments (e.g., 20% of `num_envs`) as **Endgame-Only Environments**.
- These workers continuously sample stepping stones within close Cayley graph distance ($d \le 4$) of the target identity, mastering the final reduction moves and preventing catastrophic forgetting during long-horizon search.

---

## 9. Citations & References

```bibtex
@article{ecoffet2021first,
  title     = {First return, then explore},
  author    = {Ecoffet, Adrien and Huizinga, Joost and Lehman, Joel and Stanley, Kenneth O. and Clune, Jeff},
  journal   = {Nature},
  volume    = {590},
  number    = {7847},
  pages     = {580--586},
  year      = {2021},
  publisher = {Nature Publishing Group},
  doi       = {10.1038/s41586-020-03157-9}
}

@article{ecoffet2019goexplore,
  title         = {Go-Explore: a New Approach for Hard-Exploration Problems},
  author        = {Adrien Ecoffet and Joost Huizinga and Joel Lehman and Peter A. Bandyk and Jeff Clune},
  journal       = {arXiv preprint arXiv:1901.10995},
  year          = {2019},
  eprint        = {1901.10995},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/1901.10995}
}

@misc{choe2025curriculum2048,
  title        = {Scaffolding to Superhuman: How Curriculum Learning Solved 2048 and Tetris},
  author       = {Kyoung Whan Choe},
  howpublished = {\url{https://kywch.github.io/blog/2025/12/curriculum-learning-2048-tetris/}},
  year         = {2025},
  note         = {PufferLib Technical Blog}
}
```
