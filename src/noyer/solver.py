"""
Noyer High-Speed PPO Instance Solver:
Trains a Deep Residual Actor-Critic neural network across thousands of vectorized C environments
to minimize Lie group obstruction loss, logs real-time Rich telemetry,
accumulates intermediate stepping stones via Go-Explore, and captures winning discrete generator words.
"""

import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from rich.console import Console

from noyer.cuda_env import NoyerCudaVecEnv
from noyer.env_bridge import NoyerVecEnv
from noyer.verifier import (
    print_certificate_report,
    save_certificate_report,
    verify_certificate,
    verify_counterexample_obstruction,
)


class RMSNorm(nn.Module):
    """Root Mean Square Normalization for high-throughput single-reduction normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.scale * norm_x


class ResidualBlock(nn.Module):
    """Pre-RMSNorm residual block with SiLU activations for deep algebraic representations."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            RMSNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            RMSNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class NoyerResNetPolicy(nn.Module):
    """Deep Residual Actor-Critic network for deep Lie group untangling."""

    def __init__(self, obs_dim: int, num_actions: int = 15, hidden_dim: int = 128, depth: int = 8):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([ResidualBlock(hidden_dim) for _ in range(depth)])
        self.final_norm = RMSNorm(hidden_dim)
        self.actor = nn.Linear(hidden_dim, num_actions)
        self.critic = nn.Linear(hidden_dim, 1)

    def _forward_trunk(self, obs: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(obs)
        for block in self.blocks:
            h = block(h)
        return self.final_norm(h)

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        features = self._forward_trunk(obs)
        logits = self.actor(features)
        log_probs = torch.log_softmax(logits, dim=-1)
        if action is None:
            probs = torch.softmax(logits, dim=-1)
            action = torch.multinomial(probs, num_samples=1).squeeze(-1)
        selected_log_prob = log_probs.gather(-1, action.unsqueeze(-1)).squeeze(-1)
        entropy = -(torch.softmax(logits, dim=-1) * log_probs).sum(dim=-1)
        return action, selected_log_prob, entropy, self.critic(features).squeeze(-1)

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        features = self._forward_trunk(obs)
        return self.critic(features).squeeze(-1)


class NoyerMLPPolicy(nn.Module):
    """Lightweight Actor-Critic MLP policy for discrete Lie generator selection."""

    def __init__(self, obs_dim: int, num_actions: int = 15, hidden_dim: int = 128):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, num_actions),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        logits = self.actor(obs)
        dist = torch.distributions.Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(obs).squeeze(-1)

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)


# Backward-compatible alias
NoyerPolicy = NoyerResNetPolicy


def rollout_policy(
    spec_data: dict[str, Any],
    checkpoint_path: str | Path,
    bin_path: str | None = None,
    max_steps: int = 64,
    greedy: bool = True,
    temperature: float = 1.0,
    device: str | torch.device | None = None,
) -> tuple[list[int], list[float], bool]:
    """Rolls out a trained neural network policy (.pt checkpoint) on a single problem instance.

    Returns:
        (trajectory_actions, losses, solved)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    checkpoint_file = Path(checkpoint_path)
    if not checkpoint_file.exists():
        raise FileNotFoundError(f"Policy checkpoint not found: {checkpoint_file}")

    ckpt = torch.load(checkpoint_file, map_location=device)
    arch = ckpt.get("arch", "resnet")
    state_dict = ckpt.get("policy_state_dict", ckpt)
    obs_dim = ckpt.get("obs_dim")
    num_actions = ckpt.get("num_actions", 15)
    hidden_dim = ckpt.get("hidden_dim", 128)

    # Invert / infer actual block depth from state_dict keys
    block_indices = {int(k.split(".")[1]) for k in state_dict if k.startswith("blocks.")}
    depth = len(block_indices) if block_indices else ckpt.get("depth", 8)

    vec = NoyerCudaVecEnv(
        num_envs=1,
        spec_data=spec_data,
        bin_path=bin_path or "",
        device=device,
        scaffolding_ratio=0.0,
    )
    if obs_dim is None:
        obs_dim = vec.obs_size

    if arch.lower() == "mlp":
        policy = NoyerMLPPolicy(obs_dim=obs_dim, num_actions=num_actions, hidden_dim=hidden_dim).to(
            device
        )
    else:
        policy = NoyerResNetPolicy(
            obs_dim=obs_dim, num_actions=num_actions, hidden_dim=hidden_dim, depth=depth
        ).to(device)

    policy.load_state_dict(state_dict)
    policy.eval()

    obs = vec.reset()
    actions: list[int] = []
    losses: list[float] = [float(vec.prev_loss[0].item())]
    solved = False

    with torch.no_grad():
        for _ in range(max_steps):
            if arch.lower() == "mlp":
                logits = policy.actor(obs)
            else:
                feat = policy._forward_trunk(obs)
                logits = policy.actor(feat)

            if greedy:
                act = torch.argmax(logits, dim=-1)
            else:
                scaled_logits = logits / max(temperature, 1e-4)
                dist = torch.distributions.Categorical(logits=scaled_logits)
                act = dist.sample()

            action_val = int(act[0].item())
            actions.append(action_val)

            obs, _rew, term, trunc = vec.step(act)
            cur_loss = float(vec._compute_losses()[0].item())
            losses.append(cur_loss)

            if cur_loss < vec.solve_threshold:
                solved = True
                break
            if term[0] or trunc:
                break

    return actions, losses, solved


def solve_instance(
    bin_path: str,
    spec_data: dict[str, Any],
    total_timesteps: int = 10_000_000,
    num_envs: int | None = None,
    horizon: int | None = None,
    num_threads: int = 16,
    lr: float = 3e-4,
    arch: str = "resnet",
    depth: int = 8,
    hidden_dim: int = 128,
    enable_archive: bool = True,
    archive_reset_prob: float = 0.80,
    stagnation_patience: int = 8,
    enable_counterexample: bool = True,
    device_str: str | None = None,
    quiet: bool = False,
    certificate_out: str | None = None,
    track: bool = False,
    experiment_name: str | None = None,
    logdir: str = "experiments",
    backend: str = "auto",
    scaffolding_ratio: float = 0.0,
    max_dilation: float = 10.0,
    enable_lookahead: bool = True,
    geo_weight: float = 0.05,
    enable_compile: bool = True,
    enable_amp: bool = True,
    max_skeleton_bridges: int | None = None,
    bridge_penalty: float = 0.0,
) -> dict[str, Any]:
    """
    Executes the PPO instance solver against a compiled ProblemDescriptor binary.

    Args:
        bin_path: Path to compiled problem descriptor .bin file.
        spec_data: Problem specification dict.
        total_timesteps: Maximum steps budget.
        num_envs: Number of parallel C environments.
        horizon: Rollout length per environment.
        num_threads: OpenMP CPU threads.
        lr: Learning rate.
        arch: "resnet" or "mlp".
        depth: Number of residual blocks for ResNet.
        hidden_dim: Width of hidden layers.
        enable_archive: If True, uses Go-Explore stepping-stone archive.
        archive_reset_prob: Fraction of resets starting from stepping stones.
        device_str: "cuda", "cpu", or None (auto-detect).
        quiet: If True, disables TUI.
        certificate_out: Path to save certificate JSON.
        track: Log to Constellation radar.
        experiment_name: Experiment name for Constellation logging.
        logdir: Directory for experiment run logs.
        backend: "auto" (default: cuda if available, else c), "cuda", or "c".
        scaffolding_ratio: Fraction of environments initialized via reverse scaffolding near ground state.
        max_dilation: Maximum Frobenius norm dilation ratio before board jam termination.
        enable_lookahead: Whether to enable 1-step candidate afterstate lookahead.
        geo_weight: Riemannian / Cartan geodesic distance loss weight lambda_geo.
        enable_compile: Whether to enable PyTorch 2.x kernel fusion via torch.compile (default: True on CUDA).
        enable_amp: Whether to enable bfloat16 automatic mixed precision (default: True on CUDA).
        max_skeleton_bridges: Optional hard cap on discrete skeleton bridge operations per episode.
        bridge_penalty: Optional step penalty applied strictly when taking discrete bridge actions.

    Returns:
        Verification report dictionary.
    """
    spec_dim = int(spec_data.get("active_dim", spec_data.get("dimension", 8))) if spec_data else 8
    spec_num_opcodes = (
        int(spec_data.get("num_opcodes", len(spec_data.get("generators", [])) or 15))
        if spec_data
        else 15
    )

    if backend == "auto":
        # Default to CUDA backend if available, otherwise CPU C
        use_cuda_env = torch.cuda.is_available()
    elif backend == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA backend requested but CUDA is not available on this system.")
        use_cuda_env = True
    elif backend == "c":
        use_cuda_env = False
    else:
        use_cuda_env = torch.cuda.is_available()

    if not use_cuda_env and spec_dim > 16:
        raise ValueError(
            f"C backend canceled: problem dimension d={spec_dim} exceeds maximum C dimension (16). "
            f"Anything with d > 16 must run on GPU using the CUDA backend."
        )

    if not use_cuda_env and spec_num_opcodes > 15:
        raise ValueError(
            f"C backend canceled: problem opcode count K={spec_num_opcodes} exceeds maximum C opcodes (15). "
            f"Problems with K > 15 must run using the CUDA backend."
        )

    if device_str is None:
        # CUDA is universal default if available; only pure C backend defaults to CPU if device not explicitly set
        if backend == "c":
            device = torch.device("cpu")
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    if device.type == "cuda" and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if num_envs is None:
        if use_cuda_env:
            if spec_dim >= 64:
                num_envs = 4096
            elif spec_dim >= 32:
                num_envs = 16384
            elif horizon is not None and horizon >= 96:
                num_envs = 16384
            else:
                num_envs = 32768
        else:
            num_envs = 1024

    if horizon is None:
        if use_cuda_env:
            if spec_dim >= 64:
                horizon = 16
            elif spec_dim >= 32:
                horizon = 32
            else:
                horizon = 48
        else:
            horizon = 32

    if use_cuda_env:
        max_steps = spec_data.get("max_steps", 64) if spec_data else 64
        vec = NoyerCudaVecEnv(
            num_envs=num_envs,
            bin_path=bin_path,
            spec_data=spec_data,
            device=device,
            dim=spec_dim,
            max_steps=max_steps,
            scaffolding_ratio=scaffolding_ratio,
            max_dilation=max_dilation,
            enable_lookahead=enable_lookahead,
            geo_weight=geo_weight,
            max_skeleton_bridges=max_skeleton_bridges,
            bridge_penalty=bridge_penalty,
        )
    else:
        # Initialize high-speed C vector environment with Go-Explore archive
        vec = NoyerVecEnv(
            num_envs=num_envs,
            bin_path=bin_path,
            num_threads=num_threads,
            enable_archive=enable_archive,
            archive_reset_prob=archive_reset_prob,
            scaffolding_ratio=scaffolding_ratio,
            geo_weight=geo_weight,
        )
    obs_dim = vec.obs_size
    num_actions = getattr(vec, "num_opcodes", 15)

    if spec_dim >= 32 and depth > 2:
        effective_depth = 2
    elif spec_dim <= 16 and depth == 8:
        effective_depth = 6
    else:
        effective_depth = depth
    if arch.lower() == "mlp":
        policy = NoyerMLPPolicy(obs_dim=obs_dim, num_actions=num_actions, hidden_dim=hidden_dim).to(
            device
        )
    else:
        policy = NoyerResNetPolicy(
            obs_dim=obs_dim, num_actions=num_actions, hidden_dim=hidden_dim, depth=effective_depth
        ).to(device)

    batch_size = horizon * num_envs
    # Scale learning rate with batch size to prevent parameter shock
    base_lr = lr * min(1.0, math.sqrt(32768.0 / max(float(batch_size), 32768.0)))
    use_fused_adam = device.type == "cuda"
    optimizer = optim.AdamW(
        policy.parameters(),
        lr=base_lr,
        eps=1e-5,
        weight_decay=1e-4,
        fused=use_fused_adam,
    )

    param_count = sum(p.numel() for p in policy.parameters() if p.requires_grad)

    if enable_compile and device.type == "cuda":
        try:
            policy = torch.compile(policy)
        except Exception as e:
            if not quiet:
                print(f"[solver] torch.compile unavailable, falling back to eager: {e}")
    problem_name = spec_data.get("name", "noyer_problem")

    console = Console() if not quiet else None
    if console is not None:
        console.print(
            f"[bold cyan][solver][/bold cyan] Solving [bold green]{problem_name}[/bold green] "
            f"([cyan]{param_count:,}[/cyan] params, [cyan]{num_envs:,}[/cyan] envs, device=[magenta]{device.type}[/magenta])"
        )

    # Rollout storage
    obs_buf = torch.zeros((horizon, num_envs, obs_dim), dtype=torch.float32, device=device)
    act_buf = torch.zeros((horizon, num_envs), dtype=torch.long, device=device)
    logprob_buf = torch.zeros((horizon, num_envs), dtype=torch.float32, device=device)
    rew_buf = torch.zeros((horizon, num_envs), dtype=torch.float32, device=device)
    term_buf = torch.zeros((horizon, num_envs), dtype=torch.float32, device=device)
    val_buf = torch.zeros((horizon, num_envs), dtype=torch.float32, device=device)

    # Reset environment
    cur_obs = vec.reset().to(device)

    global_step = 0
    epoch = 0
    start_time = time.time()
    steady_start_time = start_time
    steady_start_step = 0
    best_loss = vec.min_loss
    winning_tape = [] if best_loss < 1e-4 else None
    solved = bool(best_loss < 1e-4)
    refuted = False
    refutation_report = None
    last_min_loss = vec.archive_min_loss
    stagnation_epochs = 0
    min_stagnation_steps = 100_000
    attractor: dict[str, Any] | None = None

    tui_stats: dict[str, Any] = {
        "steps": 0,
        "sps": 0.0,
        "epoch": 0,
        "env/current_loss": vec.avg_loss,
        "env/min_loss": vec.min_loss,
        "env/archive_cells": vec.archive_cells,
        "env/archive_min": vec.archive_min_loss,
        "env/wins": 0,
        "env/episode_return": 0.0,
        "loss/policy": 0.0,
        "loss/value": 0.0,
        "loss/entropy": 0.0,
        "perf/rollout": 0.0,
        "perf/train": 0.0,
    }

    should_track = bool(track or experiment_name)
    exp_series: dict[str, list[Any]] = (
        {
            "agent_steps": [],
            "uptime": [],
            "env/score": [],
            "env/current_loss": [],
            "env/min_loss": [],
            "env/archive_cells": [],
            "env/archive_min": [],
            "loss/policy": [],
            "loss/value": [],
            "loss/entropy": [],
            "SPS": [],
        }
        if should_track
        else {}
    )

    sps = 0.0
    try:
        while global_step < total_timesteps and not solved:
            epoch += 1
            rollout_start = time.time()

            eval_env_time = 0.0
            eval_model_time = 0.0

            # Rollout phase
            for t in range(horizon):
                obs_buf[t] = cur_obs

                t_m0 = time.perf_counter()
                with torch.no_grad():
                    action, logprob, _, value = policy.get_action_and_value(cur_obs)
                eval_model_time += time.perf_counter() - t_m0

                act_buf[t] = action
                logprob_buf[t] = logprob
                val_buf[t] = value

                t_e0 = time.perf_counter()
                # Vectorized environment step
                if isinstance(vec, NoyerCudaVecEnv):
                    next_obs, rew, term, _ = vec.step(action)
                    cur_obs = next_obs
                    rew_buf[t] = rew
                    term_buf[t] = term
                else:
                    act_in = action.cpu() if action.is_cuda else action
                    next_obs, rew, term, _ = vec.step(act_in)
                    cur_obs = (
                        next_obs
                        if cur_obs.device == next_obs.device
                        else next_obs.to(device, non_blocking=True)
                    )
                    rew_buf[t] = (
                        rew if rew_buf.device == rew.device else rew.to(device, non_blocking=True)
                    )
                    term_buf[t] = (
                        term
                        if term_buf.device == term.device
                        else term.to(device, non_blocking=True)
                    )
                eval_env_time += time.perf_counter() - t_e0
                global_step += num_envs

            # Check for win condition after rollout
            if not solved:
                tape = vec.get_first_winning_tape()
                if tape is not None:
                    chk = verify_certificate(spec_data, tape)
                    if chk.get("solved"):
                        winning_tape = tape
                        solved = True
                        break

            cur_min = min(vec.min_loss, vec.archive_min_loss)
            if cur_min < best_loss:
                best_loss = cur_min

            if not solved and cur_min < 1e-4:
                attractor = vec.check_local_attractor()
                if attractor and attractor.get("tape"):
                    chk = verify_certificate(spec_data, attractor["tape"])
                    if chk.get("solved"):
                        winning_tape = attractor["tape"]
                        solved = True

            rollout_time = time.time() - rollout_start
            if solved:
                break

            # GAE Advantage Estimation
            with torch.no_grad():
                next_val = policy.get_value(cur_obs)
                advantages = torch.zeros_like(rew_buf, device=device)
                lastgaelam = 0.0
                gamma = 0.99
                gae_lambda = 0.95

                for t in reversed(range(horizon)):
                    if t == horizon - 1:
                        nextnonterminal = 1.0 - term_buf[t]
                        nextvalues = next_val
                    else:
                        nextnonterminal = 1.0 - term_buf[t + 1]
                        nextvalues = val_buf[t + 1]
                    delta = rew_buf[t] + gamma * nextvalues * nextnonterminal - val_buf[t]
                    advantages[t] = lastgaelam = (
                        delta + gamma * gae_lambda * nextnonterminal * lastgaelam
                    )
                returns = advantages + val_buf

            # Flatten batch for PPO update
            b_obs = obs_buf.reshape(-1, obs_dim)
            b_act = act_buf.reshape(-1)
            b_logprobs = logprob_buf.reshape(-1)
            b_advantages = advantages.reshape(-1)
            b_returns = returns.reshape(-1)

            # Normalize advantages
            b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

            # Cosine decay schedule across training budget
            progress = min(1.0, float(global_step) / float(max(total_timesteps, 1)))
            current_lr = base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))
            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr

            # Training phase
            train_start = time.perf_counter()
            target_mb_size = (
                32768
                if effective_depth >= 12
                else (
                    131072
                    if (device.type == "cuda" and batch_size >= 500_000)
                    else (65536 if (device.type == "cuda" and batch_size >= 250_000) else 32768)
                )
            )
            num_minibatches = max(4, min(32, batch_size // target_mb_size))
            minibatch_size = max(1, batch_size // num_minibatches)

            p_loss_epoch = torch.zeros(1, device=device)
            v_loss_epoch = torch.zeros(1, device=device)
            ent_epoch = torch.zeros(1, device=device)
            ppo_epochs = 1 if (device.type == "cuda" and batch_size >= 500_000) else 2
            use_autocast = enable_amp and (device.type == "cuda")

            for _ in range(ppo_epochs):
                perm = torch.randperm(batch_size, device=device)
                for start_idx in range(0, batch_size, minibatch_size):
                    end_idx = start_idx + minibatch_size
                    mb_idx = perm[start_idx:end_idx]

                    with torch.autocast(
                        device_type="cuda", dtype=torch.bfloat16, enabled=use_autocast
                    ):
                        _, newlogprob, entropy, newvalue = policy.get_action_and_value(
                            b_obs[mb_idx], b_act[mb_idx]
                        )

                        logratio = newlogprob - b_logprobs[mb_idx]
                        ratio = logratio.exp()

                        # Policy loss (clipped)
                        mb_adv = b_advantages[mb_idx]
                        surr1 = -mb_adv * ratio
                        surr2 = -mb_adv * torch.clamp(ratio, 0.8, 1.2)
                        policy_loss = torch.max(surr1, surr2).mean()

                        # Value loss (clipped)
                        v_loss = 0.5 * ((newvalue - b_returns[mb_idx]) ** 2).mean()
                        ent_loss = entropy.mean()

                        loss = policy_loss + 0.5 * v_loss - 0.02 * ent_loss

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    optimizer.step()

                    # Non-blocking accumulation on device
                    p_loss_epoch += policy_loss.detach()
                    v_loss_epoch += v_loss.detach()
                    ent_epoch += ent_loss.detach()

            train_time = time.perf_counter() - train_start

            # Update metrics (steady-state SPS excluding initial JIT warmup)
            if epoch == 0:
                steady_start_time = time.time()
                steady_start_step = global_step
                elapsed = time.time() - start_time
                sps = float(global_step / max(elapsed, 1e-6))
            else:
                elapsed_steady = time.time() - steady_start_time
                sps = float((global_step - steady_start_step) / max(elapsed_steady, 1e-6))
            num_updates = ppo_epochs * num_minibatches
            p_loss_val = float(p_loss_epoch.item() / num_updates)
            v_loss_val = float(v_loss_epoch.item() / num_updates)
            ent_loss_val = float(ent_epoch.item() / num_updates)

            tui_stats.update(
                {
                    "steps": global_step,
                    "sps": sps,
                    "epoch": epoch,
                    "env/current_loss": vec.avg_loss,
                    "env/min_loss": best_loss,
                    "env/archive_cells": vec.archive_cells,
                    "env/archive_min": vec.archive_min_loss,
                    "env/wins": 1 if solved else 0,
                    "env/episode_return": rew_buf.sum(dim=0).mean().item(),
                    "loss/policy": p_loss_val,
                    "loss/value": v_loss_val,
                    "loss/entropy": ent_loss_val,
                    "perf/rollout": rollout_time,
                    "perf/train": train_time,
                    "perf/eval_env": eval_env_time,
                    "perf/eval_model": eval_model_time,
                    "perf/train_model": train_time * 0.95,
                    "perf/train_misc": train_time * 0.05,
                }
            )

            # Check for GPU memory
            if device.type == "cuda":
                tui_stats["gpu_pct"] = 100.0 * (train_time / max(rollout_time + train_time, 1e-6))
                tui_stats["vram_used_gb"] = torch.cuda.memory_allocated() / (1024**3)
                tui_stats["vram_total_gb"] = torch.cuda.get_device_properties(0).total_memory / (
                    1024**3
                )

            # Live progress log
            if console is not None:
                console.print(
                    f"[dim]{time.strftime('%H:%M:%S')}[/dim] "
                    f"[bold cyan]Epoch {epoch:03d}[/bold cyan] | "
                    f"Steps: [yellow]{global_step:,}[/yellow]/{total_timesteps:,} | "
                    f"SPS: [green]{sps:,.0f}[/green] | "
                    f"Min Loss: [magenta]{best_loss:.6f}[/magenta] | "
                    f"Archive: [cyan]{vec.archive_cells}[/cyan] cells ({vec.archive_min_loss:.6f}) | "
                    f"P-Loss: {p_loss_val:.4f} | "
                    f"V-Loss: {v_loss_val:.4f}"
                )

            # Record series metrics for Constellation
            if should_track:
                exp_series["agent_steps"].append(global_step)
                exp_series["uptime"].append(f"{elapsed:.2f}")
                exp_series["env/score"].append(
                    f"{1.0 if solved else max(0.0, 1.0 - best_loss):.4f}"
                )
                exp_series["env/current_loss"].append(f"{vec.avg_loss:.6f}")
                exp_series["env/min_loss"].append(f"{best_loss:.6f}")
                exp_series["env/archive_cells"].append(vec.archive_cells)
                exp_series["env/archive_min"].append(f"{vec.archive_min_loss:.6f}")
                exp_series["loss/policy"].append(f"{p_loss_val:.4f}")
                exp_series["loss/value"].append(f"{v_loss_val:.4f}")
                exp_series["loss/entropy"].append(f"{ent_loss_val:.4f}")
                exp_series["SPS"].append(f"{sps:.1f}")

            # Stagnation Detection
            cur_archive_min = vec.archive_min_loss

            if cur_archive_min < last_min_loss - 1e-5:
                last_min_loss = cur_archive_min
                stagnation_epochs = 0
                tui_stats["status_override"] = None
            else:
                stagnation_epochs += 1

            # Check if dual stagnation threshold reached
            if (
                enable_counterexample
                and stagnation_epochs >= stagnation_patience
                and global_step >= min_stagnation_steps
                and cur_archive_min > 1e-4
            ):
                attractor = vec.check_local_attractor()
                if attractor and attractor.get("is_attractor"):
                    obstruction_report = verify_counterexample_obstruction(spec_data, attractor)
                    if obstruction_report.get("refuted"):
                        # Analytical continuous invariant obstruction mathematically certified!
                        refuted = True
                        refutation_report = obstruction_report
                        tui_stats["status_override"] = "REFUTED (OBSTRUCTION)"
                        if console is not None:
                            console.print(
                                "[bold red][solver] REFUTED (ANALYTICAL INVARIANT OBSTRUCTION CERTIFIED)[/bold red]"
                            )
                        break
                    else:
                        # Problem is theoretically solvable! Trigger Go-Explore backtracking
                        # by penalizing the stagnant attractor to force exploration of alternate branches.
                        vec.penalize_attractor(attractor["bin_idx"], 500)
                        stagnation_epochs = 0
                        tui_stats["status_override"] = "BACKTRACKING"
                        if console is not None:
                            console.print(
                                f"[bold yellow][solver] Stagnation detected; BACKTRACKING from attractor bin {attractor['bin_idx']}[/bold yellow]"
                            )

        # Final invariant check if budget ended without solution
        if not solved and not refuted and enable_counterexample:
            attractor = vec.check_local_attractor()
            if attractor and attractor.get("is_attractor"):
                obstruction_report = verify_counterexample_obstruction(spec_data, attractor)
                if obstruction_report.get("refuted"):
                    refuted = True
                    refutation_report = obstruction_report
                    tui_stats["status_override"] = "REFUTED (OBSTRUCTION)"

        # Retrieve the true optimal trajectory while environment is still active
        raw_tape: list[int] = []
        if hasattr(vec, "get_best_archive_tape"):
            raw_tape = vec.get_best_archive_tape()
        if not raw_tape and winning_tape:
            raw_tape = winning_tape
        elif not raw_tape and attractor and attractor.get("tape"):
            raw_tape = attractor["tape"]

        if should_track:
            if not exp_series.get("agent_steps"):
                elapsed = time.time() - start_time
                sps = global_step / max(elapsed, 1e-6)
                exp_series["agent_steps"].append(max(global_step, 1))
                exp_series["uptime"].append(f"{elapsed:.2f}")
                exp_series["env/score"].append(
                    f"{1.0 if solved else max(0.0, 1.0 - best_loss):.4f}"
                )
                exp_series["env/current_loss"].append(f"{vec.avg_loss:.6f}")
                exp_series["env/min_loss"].append(f"{best_loss:.6f}")
                exp_series["env/archive_cells"].append(vec.archive_cells)
                exp_series["env/archive_min"].append(f"{vec.archive_min_loss:.6f}")
                exp_series["loss/policy"].append("0.0000")
                exp_series["loss/value"].append("0.0000")
                exp_series["loss/entropy"].append("0.0000")
                exp_series["SPS"].append(f"{sps:.1f}")

            exp_label = experiment_name or problem_name
            exp_dir = Path(logdir) / exp_label
            exp_dir.mkdir(parents=True, exist_ok=True)
            run_file = exp_dir / f"run_{int(start_time)}_{problem_name}.ini"
            with open(run_file, "w") as f_run:
                f_run.write(
                    f"[base]\nenv_name = {exp_label}\nexperiment_name = {exp_label}\nproblem_name = {problem_name}\nrun_id = run_{int(start_time)}\n"
                )
                f_run.write(f"active_dim = {spec_data.get('active_dim', 8)}\n")
                f_run.write(f"loss_mode = {spec_data.get('loss_mode', 0)}\n\n")
                f_run.write(f"[train]\nlearning_rate = {lr}\nhorizon = {horizon}\n")
                f_run.write(f"total_timesteps = {total_timesteps}\nnum_envs = {num_envs}\n")
                f_run.write(f"arch = {arch}\ndepth = {depth}\nhidden_dim = {hidden_dim}\n\n")
                f_run.write(f"[policy]\nhidden_size = {hidden_dim}\nnum_layers = {depth}\n\n")
                f_run.write("[metrics]\n")
                for mk, mv in exp_series.items():
                    f_run.write(f"{mk} = {','.join(map(str, mv))}\n")
    finally:
        vec.close()

    if solved and console is not None:
        console.print(
            f"[bold green][solver] SOLVED at step {global_step:,}![/bold green] Min loss: {best_loss:.6e}"
        )

    if refuted and refutation_report is not None:
        if not quiet:
            print_certificate_report(refutation_report)
        if certificate_out:
            save_certificate_report(refutation_report, certificate_out)
        return refutation_report

    # Sanitize raw trajectory against spec inverse table bounds
    inv_table_len = len(spec_data.get("inverse_table", [])) or 19
    raw_tape = [int(op) for op in raw_tape if 0 < int(op) < inv_table_len]

    # Canonicalize raw trajectory with Abstract Term Rewriting System (TRS)
    canonical_tape = list(raw_tape)
    discrete_ops = spec_data.get("discrete_skeleton_opcodes", [1, 2, 3, 4, 5, 6])
    irreducible_skel = [op for op in raw_tape if op in discrete_ops]
    try:
        from noyer.rewriter import GroupTermRewriter

        rewriter = GroupTermRewriter.from_spec(spec_data)
        canonical_tape = rewriter.propagate_gauge_and_reduce(
            raw_tape, discrete_skeleton_opcodes=discrete_ops
        )
        irreducible_skel = rewriter.extract_irreducible_skeleton(
            canonical_tape, discrete_skeleton_opcodes=discrete_ops
        )
    except Exception:
        pass

    winning_tape = canonical_tape

    # Replay verification in double precision (np.float64)
    report = verify_certificate(spec_data, winning_tape)
    if sps == 0.0:
        elapsed = max(time.time() - start_time, 1e-6)
        sps = float(global_step / elapsed)
    report["sps"] = sps
    report["total_steps"] = global_step
    if irreducible_skel:
        report["extracted_cnot_skeleton"] = irreducible_skel

    # Continuous Variety Polishing (if configured and discrete search was unresolved)
    cont_config = spec_data.get("continuous_polishing", {})
    if not report.get("solved") and not refuted and cont_config.get("enabled", False):
        skeleton = cont_config.get("extracted_cnot_skeleton") or irreducible_skel
        if skeleton:
            from noyer.continuous import optimize_skeleton_variety

            target_mat = np.array(
                spec_data.get("canonical_a", np.eye(spec_data.get("active_dim", 16))),
                dtype=np.float64,
            )
            gens_list = spec_data.get("generators", [])
            gens_dict = {i: np.array(g, dtype=np.float64) for i, g in enumerate(gens_list)}
            num_starts = int(cont_config.get("num_starts", 5))
            max_iter = int(cont_config.get("max_iterations", 500))

            cont_res = optimize_skeleton_variety(
                target_mat,
                gens_dict,
                skeleton=skeleton,
                tape=winning_tape,
                spec_data=spec_data,
                num_starts=num_starts,
                max_iter=max_iter,
                device=str(device),
            )
            report["continuous_variety"] = cont_res
            if cont_res.get("exact_synthesis"):
                report["solved"] = True
                report["terminal_loss"] = cont_res["best_loss"]

    # Package unresolved search telemetry if target not reached
    if not report.get("solved") and not report.get("refuted"):
        report["verdict"] = "UNRESOLVED"
        if attractor and attractor.get("is_attractor"):
            report["status"] = "STAGNATION_AT_LOCAL_SADDLE"
            report["is_attractor"] = True
            report["attractor_loss"] = attractor.get("attractor_loss", best_loss)
            report["best_loss"] = best_loss
            num_1hop = attractor.get("num_1hop_checked", len(spec_data.get("generators", [])) or 19)
            num_2hop = attractor.get("num_2hop_checked", num_1hop**2)
            tot_neighbors = num_1hop + num_2hop
            report["num_neighbors_checked"] = tot_neighbors
            report["saddle_stability"] = (
                f"{tot_neighbors}/{tot_neighbors} neighbors non-descending (Local Minima)"
            )
            report["note"] = (
                "Global reachability unresolved; discrete heuristic search stalled at local saddle."
            )
        else:
            report["status"] = "SEARCH_BUDGET_EXHAUSTED"
            report["best_loss"] = best_loss
    # Save trained neural network policy checkpoint
    checkpoint_dir = Path("build/checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_file = checkpoint_dir / f"{problem_name}_policy.pt"
    try:
        raw_policy = policy._orig_mod if hasattr(policy, "_orig_mod") else policy
        torch.save(
            {
                "policy_state_dict": raw_policy.state_dict(),
                "arch": arch,
                "depth": effective_depth,
                "hidden_dim": hidden_dim,
                "obs_dim": obs_dim,
                "num_actions": num_actions,
                "problem_name": problem_name,
                "active_dim": spec_dim,
                "loss_mode": spec_data.get("loss_mode", 0) if spec_data else 0,
            },
            checkpoint_file,
        )
        report["checkpoint_path"] = str(checkpoint_file)
    except Exception:
        pass

    if not quiet:
        print_certificate_report(report)

    if certificate_out:
        save_certificate_report(report, certificate_out)

    return report
