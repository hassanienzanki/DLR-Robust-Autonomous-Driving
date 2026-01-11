import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import json, random, argparse, datetime, math
import numpy as np
import pandas as pd
import torch
import time
import torch.nn.functional as F
from torch.distributions.kl import kl_divergence
import gymnasium as gym
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecEnv, VecMonitor
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.ppo.ppo import PPO
from stable_baselines3.common.type_aliases import TrainFreq, RolloutReturn
from stable_baselines3.common.utils import explained_variance
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
import gymnasium as gym
import highway_env
from stable_baselines3.common.logger import configure
def format_hms(seconds: float) -> str:
    seconds = float(seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h}h {m}m {s}s"

# ===================================================
# 1. PARAMETERS
# ===================================================
SEED = 42
# Eval/train durations
ENV_DURATION = 300          # default for eval
TRAIN_DURATION = 200        # shorter episodes for training only IT was 150

LANES = 4
COLLISION_REWARD = -1
OFFROAD_TERMINAL = False
CONTROLLED_VEHICLES = 1
VEHICLES_COUNT = 60

# Fault scheduling — env-side (like Phase 2)
MAX_FAULT_STEPS = 30000
TOTAL_TIMESTEPS = 100000
NOISE_LEVEL_OBS = 0.2
MISSING_PROB = 0.32

# Eval
NUM_EPISODES = 75
ROBUST_EVAL = True
ROBUST_EVAL_FAULT_BUDGET = 0.4
EVAL_RENDER_MODE = "rgb_array"

# PPO base
LEARNING_RATE = 0.00025
DISCOUNT_FACTOR = 0.99
BATCH_SIZE = 409
N_CPU = 10
TRIAL = "S1_3"

# DLR (this is Phase 3's secret sauce)
LAMBDA_DLR = 0.01                  # weight of the KL consistency term
DLR_NOISE_STD = 0.12              # Gaussian noise on obs for the "noisy" pass
DLR_MISSING_PROB = 0.4              # drop features with this prob in the "noisy" pass

# Train difficulty toggle (keep as you prefer)
TRAIN_HARSH = True                 # you can flip True if you want
TRAIN_BURST_LEN = 4 if not TRAIN_HARSH else 12

# Continuous-action fault params (env-side)
ACT_FAULT_MASK = np.array([1.0, 0.0], dtype=np.float32)  # steer noisy, throttle clean
ACT_NOISE_STD = 0.5
ACT_SPIKE_PROB = 0.05
P_SATURATE = 0.1
P_FULL_BRAKE = 0.1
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
    "offroad_terminal": False,  # 🚨 CHANGE FROM True TO False
    "controlled_vehicles": CONTROLLED_VEHICLES,
    "vehicles_count": VEHICLES_COUNT,
    "lanes_count": LANES,
    "action": {"type": "ContinuousAction"},

}
# Add this right after your env_config to debug:
print(f"🚨 CONFIG CHECK: offroad_terminal = {env_config.get('offroad_terminal', 'MISSING')}")
# ===================================================
# 4. Utils / Seeding
# ===================================================
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.set_num_threads(1)

# ===================================================
# 5. corrupt_obs_tensor
# ===================================================
def corrupt_obs_tensor(x: torch.Tensor, noise_std: float, missing_prob: float) -> torch.Tensor:
    if noise_std > 0:
        x = x + torch.randn_like(x) * noise_std
    if missing_prob > 0:
        mask = torch.bernoulli(torch.full_like(x, 1.0 - missing_prob))
        x = x * mask
    return x

# ===================================================
# 6. Faults & Wrapper (same pattern as Phase 2, continuous)
# ===================================================

def apply_observation_faults_np(obs, noise_level=NOISE_LEVEL_OBS, missing_prob=MISSING_PROB, rng=None):
    if rng is None:
        rng = np.random
    noisy = obs + rng.normal(0, noise_level, size=obs.shape)
    mask = rng.binomial(1, 1 - missing_prob, size=obs.shape)
    return noisy * mask

def apply_continuous_action_faults(action, act_space, rng=None,
                                  noise_std=ACT_NOISE_STD, spike_prob=ACT_SPIKE_PROB):
    if rng is None:
        rng = np.random
    a = np.asarray(action, dtype=np.float32)
    spike_mult = 1.0 + 2.0 * (rng.random(size=a.shape) < spike_prob)
    noise = rng.normal(0.0, noise_std, size=a.shape) * spike_mult
    noise = noise * ACT_FAULT_MASK
    a_noisy = a + noise
    # saturate steering occasionally
    if rng.random() < P_SATURATE:
        steer_val = np.sign(rng.normal())
        if a_noisy.ndim == 1:
            a_noisy[0] = steer_val
        else:
            a_noisy[:, 0] = steer_val
    # occasional full brake/idle
    if a_noisy.shape[-1] >= 2 and rng.random() < P_FULL_BRAKE:
        if a_noisy.ndim == 1:
            a_noisy[1] = -1.0
        else:
            a_noisy[:, 1] = -1.0
    return np.clip(a_noisy, act_space.low, act_space.high)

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
        self.warmup_steps = 0  # you can set this in eval to avoid insta-crashes
        assert isinstance(self.action_space, gym.spaces.Box), "Continuous Box actions expected."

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
            a = apply_continuous_action_faults(a, self.action_space, rng=self.rng)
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
        import highway_env  # noqa: F401  # register envs with Gym

# --- replace your make_train_env with this ---

def make_train_env(n_envs):
    base_fault, rem_fault = divmod(MAX_FAULT_STEPS, n_envs)
    base_total, rem_total = divmod(TOTAL_TIMESTEPS, n_envs)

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

            # 🚨 USE intersection-v1 INSTEAD
            env = gym.make("intersection-v1")

            cfg = {
                "duration": TRAIN_DURATION,
                "collision_reward": COLLISION_REWARD,
                "offroad_terminal": False,  # 🚨 DISABLE OFF-ROAD TERMINATION
                "controlled_vehicles": CONTROLLED_VEHICLES,
                "vehicles_count": 60,  # Reduced for stability
                "lanes_count": 4,
                "action": {"type": "ContinuousAction"},
                # 🚨 REMOVE offroad_reward or set to 0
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
    env = gym.make("intersection-v1", render_mode=render_mode)  # 🚨 USE intersection-v1
    eval_cfg = {
        "duration": ENV_DURATION,
        "collision_reward": COLLISION_REWARD,
        "offroad_terminal": False,  # 🚨 DISABLE OFF-ROAD TERMINATION
        "controlled_vehicles": CONTROLLED_VEHICLES,
        "vehicles_count": 60,  # Reduced for evaluation
        "lanes_count": 4,
        "action": {"type": "ContinuousAction"},
    }
    env.unwrapped.configure(eval_cfg)
    env.reset(seed=SEED + 7)

    if not robust:
        return env

    # Robust branch
    approx_total_steps = max(1, NUM_EPISODES * ENV_DURATION)
    scheduler = GlobalBudgetScheduler(
        max_fault_steps=int(steps_budget_ratio * approx_total_steps),
        total_timesteps=approx_total_steps,
        seed=SEED + 999,
    )
    wrapper = FaultInjectionWrapper(
        env, scheduler=scheduler, enable_faults=True, seed=SEED + 11, burst_len=6,
    )
    wrapper.obs_noise = 0.2
    wrapper.obs_missing = 0.32
    wrapper.warmup_steps = 0
    return wrapper

# ===================================================
# 11. PPO_DLR
# ===================================================
class PPO_DLR(PPO):
    def __init__(self, *args, lambda_dlr: float = LAMBDA_DLR,
                 dlr_noise_std: float = DLR_NOISE_STD, dlr_missing_prob: float = DLR_MISSING_PROB,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.lambda_dlr = float(lambda_dlr)
        self.dlr_noise_std = float(dlr_noise_std)
        self.dlr_missing_prob = float(dlr_missing_prob)
        self.rollout_count = 0  # Add this counter

    def collect_rollouts(
            self,
            env: VecEnv,
            callback,
            rollout_buffer,
            n_rollout_steps: int,
    ) -> RolloutReturn:
        """
        Collect experiences using the current policy and fill a ``RolloutBuffer``.
        """
        obs = self._last_obs  # type: ignore
        rollout_buffer.reset()

        for step in range(n_rollout_steps):
            with torch.no_grad():
                # Convert to pytorch tensor
                obs_tensor = torch.as_tensor(obs).to(self.device)
                actions, values, log_probs = self.policy(obs_tensor)
            actions = actions.cpu().numpy()

            # Rescale and perform action
            clipped_actions = actions
            # Clip the actions to avoid out of bound error
            if isinstance(self.action_space, gym.spaces.Box):
                clipped_actions = np.clip(actions, self.action_space.low, self.action_space.high)

            new_obs, rewards, dones, infos = env.step(clipped_actions)

            self.num_timesteps += env.num_envs

            # Give access to local variables
            callback.update_locals(locals())
            if not callback.on_step():
                return RolloutReturn(0.0, 0.0, False)

            rollout_buffer.add(obs, actions, rewards, self._last_episode_starts, values, log_probs)
            obs = new_obs
            self._last_episode_starts = dones

        with torch.no_grad():
            # Compute value for the last timestep
            obs_tensor = torch.as_tensor(obs).to(self.device)
            values = self.policy.predict_values(obs_tensor)  # type: ignore

        # Print rollout information - FIXED CALCULATION
        self.rollout_count += 1
        total_steps = self.num_timesteps

        # Fix the mean reward calculation
        if hasattr(rollout_buffer, 'rewards') and rollout_buffer.rewards is not None:
            # Calculate mean reward across all environments and steps in this rollout
            mean_reward = np.mean(rollout_buffer.rewards)
        else:
            mean_reward = 0.0

        print(f"🚀 Training Rollout #{self.rollout_count}: steps={total_steps}, mean_reward={mean_reward:.3f}")

        return RolloutReturn(0.0, 0.0, False)

    @torch.no_grad()
    def _get_clean_dist(self, obs_tensor: torch.Tensor):
        """Helper: get action distribution for clean observations (no grad)."""
        obs = obs_tensor.to(self.policy.device).float()
        f_c = self.policy.extract_features(obs)
        lat_pi_c, _ = self.policy.mlp_extractor(f_c)
        dist_c = self.policy._get_action_dist_from_latent(lat_pi_c)
        # For DiagGaussian, SB3 wraps a .distribution (Normal); keep it consistent
        return getattr(dist_c, "distribution", dist_c)

    def _kl_clean_noisy(self, obs_tensor: torch.Tensor) -> torch.Tensor:
        """
        KL( π(.|clean) || π(.|noisy) ) for diagonal-Gaussian actions.
        Noise is scaled by VecNormalize's running obs std if available.
        """
        device = self.policy.device
        obs = obs_tensor.to(device).float()

        # Try to get VecNormalize running variance for scaling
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

        # Clean distribution (no grad)
        with torch.no_grad():
            dist_c = self._get_clean_dist(obs)

        # Noisy forward (with grad)
        noisy = add_scaled_noise(obs)
        if self.dlr_missing_prob > 0:
            mask = torch.bernoulli(torch.full_like(noisy, 1.0 - self.dlr_missing_prob))
            noisy = noisy * mask

        f_n = self.policy.extract_features(noisy)
        lat_pi_n, _ = self.policy.mlp_extractor(f_n)
        dist_n = self.policy._get_action_dist_from_latent(lat_pi_n)
        dist_n = getattr(dist_n, "distribution", dist_n)

        # ========== ADD DISTRIBUTION VALIDATION HERE ==========
        def validate_distribution(dist, name=""):
            """Validate distribution parameters"""
            if hasattr(dist, 'mean'):
                if torch.isnan(dist.mean).any() or torch.isinf(dist.mean).any():
                    if self.verbose >= 1:
                        print(f"Warning: Invalid {name} distribution mean")
                    return False
            if hasattr(dist, 'stddev'):
                if torch.isnan(dist.stddev).any() or torch.isinf(dist.stddev).any():
                    if self.verbose >= 1:
                        print(f"Warning: Invalid {name} distribution stddev")
                    return False
                if (dist.stddev <= 0).any():
                    if self.verbose >= 1:
                        print(f"Warning: Non-positive {name} distribution stddev")
                    return False
            return True

        # Validate distributions before KL computation
        if not validate_distribution(dist_c, "clean") or not validate_distribution(dist_n, "noisy"):
            return torch.tensor(0.0, device=device)
        # ========== END DISTRIBUTION VALIDATION ==========

        # KL per dim -> sum dims -> mean batch
        try:
            kl = kl_divergence(dist_c, dist_n)

            # Add numerical stability checks
            kl = torch.clamp(kl, min=0.0, max=1e4)  # Prevent explosion
            kl = kl.sum(-1)  # Sum over action dimensions

            # Check for NaN/Inf and handle gracefully
            if torch.isnan(kl).any() or torch.isinf(kl).any():
                if self.verbose >= 1:
                    print(f"Warning: Invalid KL values detected, using zeros")
                kl = torch.zeros_like(kl)

            # Final mean over batch
            kl_mean = kl.mean()

            # Additional safety check on final result
            if torch.isnan(kl_mean) or torch.isinf(kl_mean):
                kl_mean = torch.tensor(0.0, device=device)

        except Exception as e:
            if self.verbose >= 1:
                print(f"KL computation failed: {e}, using zero")
            kl_mean = torch.tensor(0.0, device=device)

        return kl_mean

    def train(self) -> None:
        """
        Same as SB3 PPO.train(), but we add lambda_dlr * KL(clean||noisy) to the policy loss.
        """
        self.policy.set_training_mode(True)
        entropy_losses, all_kl_divs, pg_losses, value_losses = [], [], [], []
        clip_fracs = []
        continue_training = True

        # Resolve schedules once
        clip_range = self.clip_range(self._current_progress_remaining) if callable(self.clip_range) else self.clip_range
        clip_range_vf = None
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining) if callable(
                self.clip_range_vf) else self.clip_range_vf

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

                # DLR term
                kl_c_n = self._kl_clean_noisy(rollout_data.observations)
                # Ramp DLR from 0 -> lambda_dlr over training progress
                progress = 1.0 - float(self._current_progress_remaining)  # 0..1
                lam = self.lambda_dlr * progress
                dlr_loss = lam * kl_c_n

                # Value loss (with optional clipping)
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

                # Logging
                pg_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropy_losses.append(entropy_loss.item())
                all_kl_divs.append(kl_c_n.item())

                with torch.no_grad():
                    approx_kl_div = torch.mean(rollout_data.old_log_prob - log_prob).cpu().item()
                    approx_kl_divs.append(approx_kl_div)
                    clip_frac = torch.mean((torch.abs(ratio - 1.0) > clip_range).float()).cpu().item()
                    clip_fracs.append(clip_frac)

            # Early stop if target_kl hit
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


# ===================================================
# 13. summarize_and_save
# ===================================================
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
    # steps: may contain np.nan for non-collision episodes; compute stats ignoring nan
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


# ===================================================
# TEST FUNCTION - ADD THIS RIGHT HERE
# ===================================================
def test_fixed_environment():
    """Test if the environment now runs for full duration"""
    print("🧪 TESTING FIXED ENVIRONMENT...")

    env = gym.make("intersection-v1")
    test_config = {
        "duration": 150,
        "collision_reward": -1,
        "offroad_terminal":False,  # KEY FIX
        "controlled_vehicles": 1,
        "vehicles_count": 60,
        "lanes_count": 4,
        "action": {"type": "ContinuousAction"},
    }

    env.unwrapped.configure(test_config)
    obs, info = env.reset(seed=42)

    for step in range(10):  # Test 10 steps
        action = np.array([0.0, 0.1], dtype=np.float32)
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
    parser.add_argument("--robust_eval", action=argparse.BooleanOptionalAction, default=ROBUST_EVAL )
    # put with your other parser.add_argument(...) lines
    parser.add_argument("--train", action=argparse.BooleanOptionalAction, default=True )
    parser.add_argument("--num_eval_episodes", type=int, default=NUM_EPISODES )
    parser.add_argument("--eval_only", action=argparse.BooleanOptionalAction, default=False)

    args = parser.parse_args()
    test_fixed_environment()
    # Save config
    with open(os.path.join("results", f"run_config_phase3_trial_{TRIAL}.json"), "w") as f:
        json.dump({
            "SEED": SEED, "MAX_FAULT_STEPS": MAX_FAULT_STEPS, "TOTAL_TIMESTEPS": TOTAL_TIMESTEPS,
            "NOISE_LEVEL_OBS": NOISE_LEVEL_OBS, "MISSING_PROB": MISSING_PROB,
            "NUM_EPISODES": NUM_EPISODES, "ROBUST_EVAL": args.robust_eval,
            "ROBUST_EVAL_FAULT_BUDGET": args.robust_eval_fault_budget,
            "LEARNING_RATE": LEARNING_RATE, "DISCOUNT_FACTOR": DISCOUNT_FACTOR,
            "BATCH_SIZE": BATCH_SIZE, "N_CPU": N_CPU, "TRIAL": TRIAL,
            "LAMBDA_DLR": LAMBDA_DLR, "DLR_NOISE_STD": DLR_NOISE_STD, "DLR_MISSING_PROB": DLR_MISSING_PROB,
        }, f, indent=2)

# ===================================================
# 15. train_scheduler
# ===================================================
    raw_vec_env = make_train_env(N_CPU)
    raw_vec_env = VecMonitor(raw_vec_env)
    vec_env = VecNormalize(raw_vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    # Compute initial rollout
    n_steps = max(128, 4096 // N_CPU)
    rollout = n_steps * N_CPU
    batch_size = BATCH_SIZE


    def largest_divisor_leq(x, cap):
        # pick the largest divisor of x that is <= cap (fallback to 1)
        for d in range(min(cap, x), 0, -1):
            if x % d == 0:
                return d
        return 1


    if rollout % batch_size != 0:
        # First, try to keep n_steps and adjust batch_size to a divisor of rollout
        new_bs = largest_divisor_leq(rollout, max(512, batch_size))
        if new_bs >= 64:
            batch_size = new_bs
        else:
            # Otherwise, keep batch_size (e.g., 240) and nudge n_steps so rollout divides batch_size
            # Find the nearest n_steps >= 128 such that (n_steps * N_CPU) % batch_size == 0
            candidate = max(128, n_steps)
            while (candidate * N_CPU) % batch_size != 0:
                candidate += 1
            n_steps = candidate
            rollout = n_steps * N_CPU

    print(f"[cfg] n_envs={N_CPU} n_steps={n_steps} rollout={rollout} batch_size={batch_size}")

    # Add training progress callback FIRST (before model creation)
    from stable_baselines3.common.callbacks import BaseCallback

    class TrainingProgressCallback(BaseCallback):
        def __init__(self, verbose=0):
            super().__init__(verbose)
            self.rollout_count = 0

        def _on_rollout_start(self) -> None:
            self.rollout_count += 1
            if self.rollout_count % 5 == 0:  # Print every 5 rollouts
                progress = (self.model.num_timesteps / TOTAL_TIMESTEPS) * 100
                print(f"🔄 Training Progress: {progress:.1f}% ({self.model.num_timesteps}/{TOTAL_TIMESTEPS} steps)")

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

    print(f"\n🎯 Starting Training - {TOTAL_TIMESTEPS} total timesteps")
    print("=" * 50)

    # Create callback instance and fix the typo in TOTAL_TIMESTEPS
    progress_callback = TrainingProgressCallback()
    t_train_start = time.perf_counter()  # ADD: start training timer
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=progress_callback)  # Fixed typo
    train_sec = time.perf_counter() - t_train_start  # ADD: end training timer
    print(f"⏱️ Training time: {format_hms(train_sec)} ({train_sec:.2f}s)")
    # Optional: log to TensorBoard
    model.logger.record("time/train_seconds", train_sec)
    model.logger.dump(step=model.num_timesteps)

    print("=" * 50)
    print("✅ Training completed!")

    model.save(MODEL_PATH)
    vec_env.save(VECNORM_PATH)
    print("✅ Phase 3 DLR model + VecNormalize stats saved.")

# =========================
# 16. EVALUATE
# =========================
    model = PPO_DLR.load(MODEL_PATH, device=DEVICE)
    logger = configure(TENSORBOARD_LOG_DIR, ["tensorboard"])
    model.set_logger(logger)
    EVAL_GRACE_STEPS = 0
    SAFE_ACTION = np.array([0.0, 0.1], dtype=np.float32)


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
        t_eval_start = time.perf_counter()  # ADD: start eval timer
        obs = eval_env.reset()
        done = False
        step_count, total_reward, collided = 0, 0.0, 0
        episode_rewards = []  # Track step rewards

        while not done:
            if step_count < EVAL_GRACE_STEPS:
                action = SAFE_ACTION.astype(np.float32)[None, :]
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
        ep_sec = time.perf_counter()   # ADD: episode timer end
        print(f"   Time: {format_hms(ep_sec)} ({ep_sec:.2f}s)")  # Include with other stats

        # Print detailed episode summary
        status = "💥 COLLISION" if collided else "✅ SUCCESS"
        avg_step_reward = np.mean(episode_rewards) if episode_rewards else 0
        max_step_reward = np.max(episode_rewards) if episode_rewards else 0
        min_step_reward = np.min(episode_rewards) if episode_rewards else 0

        print(f"📊 Episode {ep:2d}/{NUM_EPISODES}: {status}")
        print(f"   Steps: {step_count:3d}, Total Reward: {total_reward:7.2f}")
        print(
            f"   Step Rewards - Avg: {avg_step_reward:6.3f}, Max: {max_step_reward:6.3f}, Min: {min_step_reward:6.3f}")
        if ep < NUM_EPISODES:  # Don't print separator after last episode
            print("   " + "-" * 40)

        # Store results
        steps_results.append(step_count if collided else np.nan)
        ep_len_results.append(step_count)
        ep_rew_results.append(total_reward)
        collisions.append(collided)
        eval_sec = time.perf_counter() - t_eval_start  # ADD: end eval timer
        print(f"⏱️ Evaluation time: {format_hms(eval_sec)} ({eval_sec:.2f}s)")
        # Optional: log to TensorBoard
        model.logger.record("time/eval_seconds", eval_sec)
        model.logger.dump(step=model.num_timesteps)

    print("=" * 50)

    summary = summarize_and_save("phase3_dlr", steps_results, ep_len_results, ep_rew_results, collisions)

    total_collisions = summary["total_collisions"]
    steps_stats = summary["steps_till_collision"]
    avg_steps = steps_stats["mean"]

    def _fmt(x, nd=2):
        import numpy as _np
        return f"{x:.{nd}f}" if isinstance(x, (int, float)) and _np.isfinite(x) else "n/a"


    avg_len = summary["episode_length_mean"]["mean"]
    avg_rew = summary["episode_reward_total"]["mean"]  # <- note: using the 'total' key from your summarize()
    avg_steps_str = _fmt(avg_steps) if avg_steps is not None else "n/a (no collisions)"

    print("\n===== PHASE 3 DLR – RUN SUMMARY =====")
    print(f"Total collisions:             {summary['total_collisions']}")
    print(f"Average steps till collision: {avg_steps_str}")
    print(f"Average episode length mean:  {_fmt(avg_len)}")
    print(f"Average episode reward mean:  {_fmt(avg_rew, nd=4)}")
    print("=====================================\n")

    # Inspect how many eval fault steps fired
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

    # --- Aggregated CSV row (avoid writing 'None' strings) ---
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