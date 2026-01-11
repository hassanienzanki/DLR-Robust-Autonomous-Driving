# this is Phase 3's PPO with DLR implementation for discrete actions
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # ensure CUDA DLLs never load in workers

import json, random, argparse, datetime, math
import numpy as np
import pandas as pd
import gymnasium as gym

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecEnv, VecMonitor, SubprocVecEnv
from stable_baselines3.common.logger import configure

# ===================================================
# 1. PARAMETERS
# ===================================================
SEED = 42
ENV_DURATION = 300
COLLISION_REWARD = -1
OFFROAD_TERMINAL = False
CONTROLLED_VEHICLES = 1
BATCH_SIZE = 240
ROBUST_EVAL = True
N_CPU = 12
EVAL_RENDER_MODE = "rgb_array"
TRIAL = "S1_3"
TRAIN_HARSH = False
TOTAL_TIMESTAMPS = 100000
NUM_EPISODES = 75
VEHICLES_COUNT = 60
LANES = 4
WRAPPER_WARMUP_STEPS = 0.0
ACTION_MODE = "Discrete"
ACTION_NOISE_STD = 0.0
ACTION_STICKY_PROB =0.0
WRAPPER_OBS_NOISE = 2.5
WRAPPER_OBS_MISSING = 0.32
NOISE_LEVEL_OBS = WRAPPER_OBS_NOISE
MISSING_PROB = WRAPPER_OBS_MISSING
ROBUST_EVAL_FAULT_BUDGET = 0.4
LEARNING_RATE = 0.00025
DISCOUNT_FACTOR = 0.99
MAX_FAULT_STEPS = 30000
TRAIN_DURATION = 150
LAMBDA_DLR = 0.02
DLR_NOISE_STD = 0.12
DLR_MISSING_PROB = 0.4
TRAIN_BURST_LEN = 12
DISCRETE_FAULT_PROB = 0.5

# ===================================================
# 2. Shared directories
# ===================================================
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)
TENSORBOARD_LOG_DIR = os.path.join("results", "tensorboard_phase3_dlr")
MODEL_PATH = os.path.join("models", f"phase3_dlr_trial_{TRIAL}.zip")
VECNORM_PATH = os.path.join("results", f"vecnorm_phase3_trial_{TRIAL}.pkl")
DEVICE = "cpu"

# ===================================================
# 3. env_config
# ===================================================
env_config = {
    "duration": ENV_DURATION,
    "collision_reward": COLLISION_REWARD,
    "offroad_terminal": False,
    "controlled_vehicles": CONTROLLED_VEHICLES,
    "vehicles_count": VEHICLES_COUNT,
    "lanes_count": LANES,
    "action": {"type": "DiscreteAction"},
}
print(f"🚨 CONFIG CHECK: offroad_terminal = {env_config.get('offroad_terminal', 'MISSING')}")

# ===================================================
# 5. (optional) NumPy corruptor to avoid top-level torch
# ===================================================
def corrupt_obs_tensor(x, noise_std: float, missing_prob: float):
    x = np.asarray(x, dtype=np.float32).copy()
    if noise_std > 0:
        x += np.random.randn(*x.shape).astype(np.float32) * noise_std
    if missing_prob > 0:
        mask = (np.random.rand(*x.shape) > missing_prob).astype(np.float32)
        x *= mask
    return x

# ===================================================
# 6. Faults & Wrapper
# ===================================================
def apply_observation_faults_np(obs, noise_level=NOISE_LEVEL_OBS, missing_prob=MISSING_PROB, rng=None):
    if rng is None:
        rng = np.random
    noisy = obs + rng.normal(0, noise_level, size=obs.shape)
    mask = rng.binomial(1, 1 - missing_prob, size=obs.shape)
    return noisy * mask

def apply_discrete_action_faults(action, act_space, rng=None, fault_prob=0.2):
    if rng is None:
        rng = np.random
    if rng.random() < fault_prob:
        return rng.integers(0, act_space.n)
    else:
        return action

# ===================================================
# 7. GlobalBudgetScheduler
# ===================================================
class GlobalBudgetScheduler:
    def __init__(self, max_fault_steps: int, total_timesteps: int, seed: int):
        self.max_fault_steps = max_fault_steps
        self.total_timesteps = max(1, int(total_timesteps))
        self.global_step = 0
        self.fault_steps_applied = 0
        self.rng = np.random.default_rng(seed)

    def should_apply(self) -> bool:
        remaining_faults = self.max_fault_steps - self.fault_steps_applied
        remaining_total = self.total_timesteps - self.global_step
        if remaining_total <= 0:
            self.global_step += 1
            return False
        p = max(0.0, min(1.0, remaining_faults / remaining_total))
        apply = (self.rng.random() < p)
        if apply:
            self.fault_steps_applied += 1
        self.global_step += 1
        return apply

# ===================================================
# 8. FaultInjectionWrapper
# ===================================================
class FaultInjectionWrapper(gym.Wrapper):
    def __init__(self, env, scheduler, enable_faults: bool, obs_noise=NOISE_LEVEL_OBS,
                 obs_missing=MISSING_PROB, seed=SEED, burst_len: int = 6):
        super().__init__(env)
        self.scheduler = scheduler
        self.enable_faults = enable_faults
        self.obs_noise = obs_noise
        self.obs_missing = obs_missing
        self.rng = np.random.default_rng(seed)
        self.burst_len = max(1, int(burst_len))
        self.burst_left = 0
        self.steps_since_reset = 0
        self.warmup_steps = 0
        assert isinstance(self.action_space, (gym.spaces.Box, gym.spaces.Discrete)), "Box or Discrete actions expected."

    def _fault_this_step(self) -> bool:
        if not self.enable_faults:
            return False
        if self.steps_since_reset < self.warmup_steps:
            self.scheduler.global_step += 1
            self.steps_since_reset += 1
            return False
        if self.burst_left > 0:
            self.burst_left -= 1
            self.scheduler.fault_steps_applied += 1
            self.scheduler.global_step += 1
            return True
        apply_now = self.scheduler.should_apply()
        if apply_now:
            self.burst_left = self.burst_len - 1
        return apply_now

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.steps_since_reset = 0
        if self._fault_this_step():
            obs = apply_observation_faults_np(obs, self.obs_noise, self.obs_missing, rng=self.rng)
        return obs, info

    def step(self, action):
        fault_now = self._fault_this_step()
        a = action
        if fault_now:
            a = apply_discrete_action_faults(a, self.action_space, rng=self.rng)
        obs, reward, terminated, truncated, info = self.env.step(a)
        self.steps_since_reset += 1
        if fault_now:
            obs = apply_observation_faults_np(obs, self.obs_noise, self.obs_missing, rng=self.rng)
        return obs, reward, terminated, truncated, info

# ===================================================
# 9. make_train_env
# ===================================================
def _ensure_highway_registered():
    try:
        gym.spec("intersection-v1")
    except Exception:
        import highway_env  # noqa: F401

def make_train_env(n_envs):
    base_fault, rem_fault = divmod(MAX_FAULT_STEPS, n_envs)
    base_total, rem_total = divmod(TOTAL_TIMESTAMPS, n_envs)

    def _make_env(env_idx: int):
        def _factory():
            _ensure_highway_registered()
            per_env_budget = base_fault + (1 if env_idx < rem_fault else 0)
            per_env_total = base_total + (1 if env_idx < rem_total else 0)

            worker_seed = SEED + 1000 + env_idx
            scheduler = GlobalBudgetScheduler(
                max_fault_steps=int(per_env_budget),
                total_timesteps=int(per_env_total),
                seed=worker_seed + 12345,
            )

            env = gym.make("intersection-v1")
            cfg = {
                "duration": TRAIN_DURATION,
                "collision_reward": COLLISION_REWARD,
                "offroad_terminal": False,
                "controlled_vehicles": CONTROLLED_VEHICLES,
                "vehicles_count": 60,
                "lanes_count": 3,
                "action": {"type": "DiscreteAction"},
            }
            env.unwrapped.configure(cfg)
            env.reset(seed=worker_seed)

            wrapped = FaultInjectionWrapper(
                env,
                scheduler=scheduler,
                enable_faults=True,
                seed=worker_seed,
                burst_len=TRAIN_BURST_LEN,
            )
            return wrapped
        return _factory

    env_fns = [_make_env(i) for i in range(n_envs)]
    return SubprocVecEnv(env_fns)

# ===================================================
# 10. make_eval_env
# ===================================================
def make_eval_env(robust: bool, steps_budget_ratio: float, render_mode=EVAL_RENDER_MODE):
    _ensure_highway_registered()
    env = gym.make("intersection-v1", render_mode=render_mode)
    eval_cfg = {
        "duration": ENV_DURATION,
        "collision_reward": COLLISION_REWARD,
        "offroad_terminal": False,
        "controlled_vehicles": CONTROLLED_VEHICLES,
        "vehicles_count": 60,
        "lanes_count": 3,
        "action": {"type": "DiscreteAction"},
    }
    env.unwrapped.configure(eval_cfg)
    env.reset(seed=SEED + 7)

    if not robust:
        return env

    approx_total_steps = max(1, NUM_EPISODES * ENV_DURATION)
    scheduler = GlobalBudgetScheduler(
        max_fault_steps=int(steps_budget_ratio * approx_total_steps),
        total_timesteps=approx_total_steps,
        seed=SEED + 999,
    )
    wrapper = FaultInjectionWrapper(
        env, scheduler=scheduler, enable_faults=True, seed=SEED + 11, burst_len=6,
    )
    wrapper.obs_noise = 5.0
    wrapper.obs_missing = 0.8
    wrapper.warmup_steps = 0
    return wrapper

# ===================================================
# TEST FUNCTION
# ===================================================
def test_fixed_environment():
    print("🧪 TESTING FIXED ENVIRONMENT...")
    _ensure_highway_registered()
    env = gym.make("intersection-v1")
    test_config = {
        "duration": 150,
        "collision_reward": -1,
        "offroad_terminal": False,
        "controlled_vehicles": 1,
        "vehicles_count": 60,
        "lanes_count": 3,
        "action": {"type": "DiscreteAction"},
    }
    env.unwrapped.configure(test_config)
    obs, info = env.reset(seed=42)
    for step in range(10):
        action = 1
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"Step {step + 1}: terminated={terminated}, reward={reward:.3f}")
        if terminated:
            print(f"❌ Still terminating early at step {step + 1}")
            break
    else:
        print("✅ SUCCESS! Environment running for full steps")
    env.close()

# ===================================================
# 14. __main__
# ===================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--aggregate_csv", type=str, default="results/summary_all_phases.csv")
    parser.add_argument("--robust_eval_fault_budget", type=float, default=ROBUST_EVAL_FAULT_BUDGET)
    parser.add_argument("--eval_render_mode", type=str, choices=["human", "rgb_array"], default=EVAL_RENDER_MODE)
    parser.add_argument("--robust_eval", action=argparse.BooleanOptionalAction, default=ROBUST_EVAL)
    parser.add_argument("--train", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num_eval_episodes", type=int, default=NUM_EPISODES)
    parser.add_argument("--eval_only", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()

    # Light seeding (no torch here)
    random.seed(SEED)
    np.random.seed(SEED)

    test_fixed_environment()

    with open(os.path.join("results", f"run_config_phase3_trial_{TRIAL}.json"), "w") as f:
        json.dump({
            "SEED": SEED, "MAX_FAULT_STEPS": MAX_FAULT_STEPS, "TOTAL_TIMESTAMPS": TOTAL_TIMESTAMPS,
            "NOISE_LEVEL_OBS": NOISE_LEVEL_OBS, "MISSING_PROB": MISSING_PROB,
            "NUM_EPISODES": NUM_EPISODES, "ROBUST_EVAL": args.robust_eval,
            "ROBUST_EVAL_FAULT_BUDGET": args.robust_eval_fault_budget,
            "LEARNING_RATE": LEARNING_RATE, "DISCOUNT_FACTOR": DISCOUNT_FACTOR,
            "BATCH_SIZE": BATCH_SIZE, "N_CPU": N_CPU, "TRIAL": TRIAL,
            "LAMBDA_DLR": LAMBDA_DLR, "DLR_NOISE_STD": DLR_NOISE_STD, "DLR_MISSING_PROB": DLR_MISSING_PROB,
        }, f, indent=2)

    # ---------------- Train envs BEFORE importing torch ----------------
    raw_vec_env = make_train_env(N_CPU)
    raw_vec_env = VecMonitor(raw_vec_env)
    vec_env = VecNormalize(raw_vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    # ---------------- Now import torch/SB3 types and define PPO_DLR ----
    import torch
    import torch.nn.functional as F
    from torch.distributions.kl import kl_divergence
    from stable_baselines3.ppo.ppo import PPO
    from stable_baselines3.common.type_aliases import RolloutReturn
    from stable_baselines3.common.utils import explained_variance

    torch.manual_seed(SEED)
    torch.set_num_threads(1)

    class PPO_DLR(PPO):
        def __init__(self, *args, lambda_dlr: float, dlr_noise_std: float, dlr_missing_prob: float, **kwargs):
            super().__init__(*args, **kwargs)
            self.lambda_dlr = float(lambda_dlr)
            self.dlr_noise_std = float(dlr_noise_std)
            self.dlr_missing_prob = float(dlr_missing_prob)
            self.rollout_count = 0

        def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps: int) -> RolloutReturn:
            obs = self._last_obs  # type: ignore
            rollout_buffer.reset()
            for step in range(n_rollout_steps):
                with torch.no_grad():
                    obs_tensor = torch.as_tensor(obs).to(self.device)
                    actions, values, log_probs = self.policy(obs_tensor)
                actions = actions.cpu().numpy()

                clipped_actions = actions
                if isinstance(self.action_space, gym.spaces.Box):
                    clipped_actions = np.clip(actions, self.action_space.low, self.action_space.high)

                new_obs, rewards, dones, infos = env.step(clipped_actions)
                self.num_timesteps += env.num_envs

                callback.update_locals(locals())
                if not callback.on_step():
                    return RolloutReturn(0.0, 0.0, False)

                rollout_buffer.add(obs, actions, rewards, self._last_episode_starts, values, log_probs)
                obs = new_obs
                self._last_episode_starts = dones

            with torch.no_grad():
                obs_tensor = torch.as_tensor(obs).to(self.device)
                values = self.policy.predict_values(obs_tensor)  # type: ignore

            self.rollout_count += 1
            mean_reward = float(np.mean(rollout_buffer.rewards)) if getattr(rollout_buffer, "rewards", None) is not None else 0.0
            print(f"🚀 Training Rollout #{self.rollout_count}: steps={self.num_timesteps}, mean_reward={mean_reward:.3f}")

            return RolloutReturn(0.0, 0.0, False)

        @torch.no_grad()
        def _get_clean_dist(self, obs_tensor: torch.Tensor):
            obs = obs_tensor.to(self.policy.device).float()
            f_c = self.policy.extract_features(obs)
            lat_pi_c, _ = self.policy.mlp_extractor(f_c)
            dist_c = self.policy._get_action_dist_from_latent(lat_pi_c)
            return getattr(dist_c, "distribution", dist_c)

        def _kl_clean_noisy(self, obs_tensor: torch.Tensor) -> torch.Tensor:
            device = self.policy.device
            obs = obs_tensor.to(device).float()

            vecnorm = getattr(self, "_vec_normalize_env", None)
            if vecnorm is None:
                vecnorm = getattr(self, "env", None)

            obs_std = None
            try:
                if vecnorm is not None and getattr(vecnorm, "obs_rms", None) is not None:
                    var = torch.as_tensor(vecnorm.obs_rms.var, device=device)
                    obs_std = torch.sqrt(torch.clamp(var, min=1e-8))
            except Exception:
                obs_std = None

            def add_scaled_noise(x: torch.Tensor) -> torch.Tensor:
                if self.dlr_noise_std <= 0:
                    return x
                if obs_std is None:
                    return x + torch.randn_like(x) * self.dlr_noise_std
                return x + torch.randn_like(x) * (self.dlr_noise_std / (obs_std + 1e-8))

            with torch.no_grad():
                f_c = self.policy.extract_features(obs)
                lat_pi_c, _ = self.policy.mlp_extractor(f_c)
                dist_c = self.policy._get_action_dist_from_latent(lat_pi_c)
                dist_c = getattr(dist_c, "distribution", dist_c)

            noisy = add_scaled_noise(obs)
            if self.dlr_missing_prob > 0:
                mask = torch.bernoulli(torch.full_like(noisy, 1.0 - self.dlr_missing_prob))
                noisy = noisy * mask

            f_n = self.policy.extract_features(noisy)
            lat_pi_n, _ = self.policy.mlp_extractor(f_n)
            dist_n = self.policy._get_action_dist_from_latent(lat_pi_n)
            dist_n = getattr(dist_n, "distribution", dist_n)

            def _valid(dist):
                if hasattr(dist, "logits"):
                    return not (torch.isnan(dist.logits).any() or torch.isinf(dist.logits).any())
                if hasattr(dist, "mean") and hasattr(dist, "stddev"):
                    bad = (torch.isnan(dist.mean).any() or torch.isinf(dist.mean).any()
                           or torch.isnan(dist.stddev).any() or torch.isinf(dist.stddev).any()
                           or (dist.stddev <= 0).any())
                    return not bad
                return False

            if not (_valid(dist_c) and _valid(dist_n)):
                return torch.tensor(0.0, device=device)

            try:
                kl = kl_divergence(dist_c, dist_n)
                kl = torch.clamp(kl, min=0.0, max=1e4)
                if kl.ndim >= 2:
                    kl = kl.sum(dim=-1)
                kl = torch.nan_to_num(kl, nan=0.0, posinf=0.0, neginf=0.0).mean()
            except Exception:
                kl = torch.tensor(0.0, device=device)
            return kl

        def train(self) -> None:
            self.policy.set_training_mode(True)
            entropy_losses, all_kl_divs, pg_losses, value_losses = [], [], [], []
            clip_fracs = []
            continue_training = True

            clip_range = self.clip_range(self._current_progress_remaining) if callable(self.clip_range) else self.clip_range
            clip_range_vf = (self.clip_range_vf(self._current_progress_remaining)
                             if (self.clip_range_vf is not None and callable(self.clip_range_vf))
                             else self.clip_range_vf)

            for epoch in range(self.n_epochs):
                approx_kl_divs = []
                for rollout_data in self.rollout_buffer.get(self.batch_size):
                    actions = rollout_data.actions
                    if isinstance(self.action_space, gym.spaces.Box):
                        actions = actions.reshape((-1, self.action_space.shape[0]))

                    values, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)

                    advantages = rollout_data.advantages
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                    ratio = torch.exp(log_prob - rollout_data.old_log_prob)
                    policy_loss_1 = advantages * ratio
                    policy_loss_2 = advantages * torch.clamp(ratio, 1 - clip_range, 1 + clip_range)
                    policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()

                    kl_c_n = self._kl_clean_noisy(rollout_data.observations)
                    progress = 1.0 - float(self._current_progress_remaining)  # 0..1
                    dlr_loss = (self.lambda_dlr * progress) * kl_c_n

                    values_flat = values.flatten()
                    old_values_flat = rollout_data.old_values.flatten()
                    returns_flat = rollout_data.returns.flatten()
                    if clip_range_vf is None:
                        values_pred = values_flat
                    else:
                        values_pred = old_values_flat + torch.clamp(
                            values_flat - old_values_flat, -clip_range_vf, clip_range_vf
                        )
                    value_loss = F.mse_loss(returns_flat, values_pred)

                    entropy_loss = -torch.mean(entropy)

                    loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss + dlr_loss

                    self.policy.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                    self.policy.optimizer.step()

                    pg_losses.append(policy_loss.item())
                    value_losses.append(value_loss.item())
                    entropy_losses.append(entropy_loss.item())
                    all_kl_divs.append(kl_c_n.item())

                    with torch.no_grad():
                        approx_kl_div = torch.mean(rollout_data.old_log_prob - log_prob).cpu().item()
                        approx_kl_divs.append(approx_kl_div)
                        clip_frac = torch.mean((torch.abs(ratio - 1.0) > clip_range).float()).cpu().item()
                        clip_fracs.append(clip_frac)

                if (self.target_kl is not None) and (np.mean(approx_kl_divs) > 1.5 * self.target_kl):
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at epoch {epoch} due to reaching max kl: {np.mean(approx_kl_divs):.2f}")
                    break

            self._n_updates += self.n_epochs
            explained_var = explained_variance(self.rollout_buffer.values.flatten(),
                                               self.rollout_buffer.returns.flatten())
            self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
            self.logger.record("train/value_loss", np.mean(value_losses))
            self.logger.record("train/entropy_loss", np.mean(entropy_losses))
            self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
            self.logger.record("train/clip_fraction", np.mean(clip_fracs))
            self.logger.record("train/explained_variance", explained_var)
            self.logger.record("train/dlr_kl", np.mean(all_kl_divs))

    # ---------------- training config ----------------
    import math

    # Heuristic base like before
    base = max(128, 4096 // N_CPU)

    # Pick n_steps so that (N_CPU * n_steps) is divisible by BATCH_SIZE.
    # This enforces clean mini-batches without changing your preferred BATCH_SIZE when possible.
    k = BATCH_SIZE // math.gcd(BATCH_SIZE, N_CPU)  # required multiple for n_steps
    n_steps = ((base + k - 1) // k) * k  # round base up to that multiple
    rollout = n_steps * N_CPU

    # Choose batch_size ≤ BATCH_SIZE that divides rollout and is a multiple of N_CPU.
    # If BATCH_SIZE already works, it stays unchanged.
    g = math.gcd(rollout, BATCH_SIZE)
    batch_size = (g // N_CPU) * N_CPU
    if batch_size < N_CPU:  # ultra edge case guard
        batch_size = N_CPU

    # (optional) sanity checks
    # assert rollout % batch_size == 0, "batch_size must divide rollout"
    # assert batch_size % N_CPU == 0, "batch_size should be multiple of N_CPU for even per-env batches"

    print(f"[cfg] n_envs={N_CPU} n_steps={n_steps} rollout={rollout} batch_size={batch_size}")

    from stable_baselines3.common.callbacks import BaseCallback
    class TrainingProgressCallback(BaseCallback):
        def __init__(self, verbose=0):
            super().__init__(verbose)
            self.rollout_count = 0
        def _on_rollout_start(self) -> None:
            self.rollout_count += 1
            if self.rollout_count % 5 == 0:
                progress = (self.model.num_timesteps / TOTAL_TIMESTAMPS) * 100
                print(f"🔄 Training Progress: {progress:.1f}% ({self.model.num_timesteps}/{TOTAL_TIMESTAMPS} steps)")
        def _on_step(self) -> bool:
            return True

    model = PPO_DLR(
        "MlpPolicy",
        vec_env,
        learning_rate=LEARNING_RATE,
        gamma=DISCOUNT_FACTOR,
        batch_size=batch_size,
        n_steps=n_steps,
        n_epochs=10,
        verbose=2,
        ent_coef=0.005,
        tensorboard_log=TENSORBOARD_LOG_DIR,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        device="cpu",
        seed=SEED,
        lambda_dlr=LAMBDA_DLR,
        dlr_noise_std=DLR_NOISE_STD,
        dlr_missing_prob=DLR_MISSING_PROB,
    )

    model.set_logger(configure(TENSORBOARD_LOG_DIR, ["tensorboard"]))
    print(f"\n🎯 Starting Training - {TOTAL_TIMESTAMPS} total timesteps")
    print("=" * 50)

    progress_callback = TrainingProgressCallback()
    model.learn(total_timesteps=TOTAL_TIMESTAMPS, callback=progress_callback)

    print("=" * 50)
    print("✅ Training completed!")
    model.save(MODEL_PATH)
    vec_env.save(VECNORM_PATH)
    print("✅ Phase 3 DLR model + VecNormalize stats saved.")

    # =========================
    # 16. EVALUATE
    # =========================
    logger = configure(TENSORBOARD_LOG_DIR, ["tensorboard"])
    model.set_logger(logger)
    EVAL_GRACE_STEPS = 0
    SAFE_ACTION = 1  # IDLE

    def _eval_factory():
        return make_eval_env(args.robust_eval, args.robust_eval_fault_budget, args.eval_render_mode)

    eval_vec = DummyVecEnv([_eval_factory])
    eval_vec.seed(SEED + 777)
    eval_env: VecEnv = VecNormalize.load(VECNORM_PATH, eval_vec)
    eval_env.training = False
    eval_env.norm_reward = False

    steps_results, ep_len_results, ep_rew_results, collisions = [], [], [], []

    print(f"\n🎯 Starting Evaluation - {NUM_EPISODES} episodes")
    print("=" * 50)

    for ep in range(1, NUM_EPISODES + 1):
        obs = eval_env.reset()
        done = False
        step_count, total_reward, collided = 0, 0.0, 0
        episode_rewards = []

        while not done:
            if step_count < EVAL_GRACE_STEPS:
                action = np.array([[SAFE_ACTION]], dtype=np.float32)  # safe formatting
            else:
                action, _ = model.predict(obs, deterministic=True)

            obs, rewards, dones, infos = eval_env.step(action)
            step_count += 1
            total_reward += float(rewards[0])
            episode_rewards.append(float(rewards[0]))

            info = infos[0]
            env_done = bool(dones[0])

            offroad = (info.get("on_road_reward", 1.0) == 0.0)
            if info.get("collision", False) or info.get("crashed", False):
                collided = 1
            elif env_done and offroad:
                collided = 1

            done = env_done

        status = "💥 COLLISION" if collided else "✅ SUCCESS"
        avg_step_reward = np.mean(episode_rewards) if episode_rewards else 0
        max_step_reward = np.max(episode_rewards) if episode_rewards else 0
        min_step_reward = np.min(episode_rewards) if episode_rewards else 0

        print(f"📊 Episode {ep:2d}/{NUM_EPISODES}: {status}")
        print(f"   Steps: {step_count:3d}, Total Reward: {total_reward:7.2f}")
        print(f"   Step Rewards - Avg: {avg_step_reward:6.3f}, Max: {max_step_reward:6.3f}, Min: {min_step_reward:6.3f}")
        if ep < NUM_EPISODES:
            print("   " + "-" * 40)

        steps_results.append(step_count if collided else np.nan)
        ep_len_results.append(step_count)
        ep_rew_results.append(total_reward)
        collisions.append(collided)

    print("=" * 50)

    def summarize_and_save(base_name, steps, ep_lens, ep_rews, collisions):
        prefix = os.path.join("results", f"{base_name}_trial_{TRIAL}")
        pd.DataFrame({"Episode": np.arange(1, len(ep_lens) + 1), "EpisodeLengthMean": ep_lens}).to_csv(
            f"{prefix}_ep_len_mean.csv", index=False
        )
        pd.DataFrame({"Episode": np.arange(1, len(ep_rews) + 1), "EpisodeReward": ep_rews}).to_csv(
            f"{prefix}_ep_rew.csv", index=False
        )
        pd.DataFrame({"Episode": np.arange(1, len(collisions) + 1), "Collision": collisions}).to_csv(
            f"{prefix}_collision_count.csv", index=False
        )
        steps_arr = np.asarray(steps, dtype=float)
        def stats_arr(x):
            arr = np.asarray(x, dtype=float)
            valid = arr[np.isfinite(arr)]
            if valid.size == 0:
                return {"mean": None, "std": None, "median": None, "min": None, "max": None}
            return {"mean": float(np.mean(valid)), "std": float(np.std(valid)),
                    "median": float(np.median(valid)), "min": float(np.min(valid)), "max": float(np.max(valid))}
        def stats(x):
            arr = np.asarray(x, dtype=float)
            return {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "median": float(np.median(arr)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
            }
        summary = {
            "steps_till_collision": stats_arr(steps_arr),
            "episode_length_mean": stats(ep_lens),
            "episode_reward_total": stats(ep_rews),
            "collision_rate": float(np.mean(collisions)),
            "survival_rate": float(1.0 - np.mean(collisions)),
            "total_collisions": int(np.sum(collisions)),
        }
        with open(f"{prefix}_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        return summary

    summary = summarize_and_save("phase3_dlr", steps_results, ep_len_results, ep_rew_results, collisions)

    avg_steps = summary["steps_till_collision"]["mean"]
    def _fmt(x, nd=2):
        return f"{x:.{nd}f}" if isinstance(x, (int, float)) and np.isfinite(x) else "n/a"

    avg_len = summary["episode_length_mean"]["mean"]
    avg_rew = summary["episode_reward_total"]["mean"]
    avg_steps_str = _fmt(avg_steps) if avg_steps is not None else "n/a (no collisions)"

    print("\n===== PHASE 3 DLR – RUN SUMMARY =====")
    print(f"Total collisions:             {summary['total_collisions']}")
    print(f"Average steps till collision: {avg_steps_str}")
    print(f"Average episode length mean:  {_fmt(avg_len)}")
    print(f"Average episode reward mean:  {_fmt(avg_rew, nd=4)}")
    print("=====================================\n")

    try:
        inner = eval_env.venv.envs[0]
        while hasattr(inner, "env"):
            if isinstance(inner, FaultInjectionWrapper):
                print(f"⚙️  Eval faults used steps: {inner.scheduler.fault_steps_applied}")
                print(f"⚙️  Eval burst_len: {inner.burst_len}, warmup_steps: {inner.warmup_steps}, "
                      f"obs_noise: {inner.obs_noise}, obs_missing: {inner.obs_missing}")
                break
            inner = inner.env
    except Exception:
        pass

    def append_to_aggregate_csv(aggregate_csv_path, row_dict):
        header = [
            "timestamp", "trial", "seed", "robust_eval", "num_episodes",
            "avg_steps_till_collision", "avg_episode_length_mean", "avg_episode_reward_mean",
            "total_collisions", "collision_rate", "survival_rate"
        ]
        df_row = pd.DataFrame([{k: row_dict.get(k, "") for k in header}])
        if not os.path.exists(aggregate_csv_path):
            df_row.to_csv(aggregate_csv_path, index=False)
        else:
            df_row.to_csv(aggregate_csv_path, mode="a", header=False, index=False)

    now = datetime.datetime.now().isoformat(timespec="seconds")
    agg_row = {
        "timestamp": now,
        "trial": TRIAL,
        "seed": SEED,
        "robust_eval": args.robust_eval,
        "num_episodes": NUM_EPISODES,
        "avg_steps_till_collision": f"{avg_steps:.6f}" if isinstance(avg_steps, (int, float)) else "",
        "avg_episode_length_mean": f"{avg_len:.6f}" if isinstance(avg_len, (int, float)) else "",
        "avg_episode_reward_mean": f"{avg_rew:.6f}" if isinstance(avg_rew, (int, float)) else "",
        "total_collisions": summary["total_collisions"],
        "collision_rate": f"{summary['collision_rate']:.6f}",
        "survival_rate": f"{summary['survival_rate']:.6f}",
    }
    append_to_aggregate_csv(args.aggregate_csv, agg_row)
    print(f"📄 Aggregated summary appended to: {args.aggregate_csv}")
    print("✅ Evaluation metrics saved successfully.")
