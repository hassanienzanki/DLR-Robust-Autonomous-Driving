# phase2_discrete.py
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # hide TF INFO logs
import json, random, argparse, datetime
import numpy as np
import pandas as pd
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.logger import configure
import highway_env  # noqa: F401
import torch

# ===================================================
# PARAMETERS
# ===================================================
SEED = 42
ENV_DURATION = 300
COLLISION_REWARD = -1
OFFROAD_TERMINAL = False
CONTROLLED_VEHICLES = 1
BATCH_SIZE = 240
ROBUST_EVAL = True
N_CPU = max(2, (os.cpu_count() or 4) - 2)
EVAL_RENDER_MODE = "rgb_array"
TRIAL = "S1_2"
TRAIN_HARSH = False
TOTAL_TIMESTAMPS = 100000
NUM_EPISODES = 75
VEHICLES_COUNT = 60
LANES = 4
WRAPPER_WARMUP_STEPS = 0
ACTION_MODE = "Discrete"
ACTION_NOISE_STD = 0.0
ACTION_STICKY_PROB = 0.0
WRAPPER_OBS_NOISE = 2.5
WRAPPER_OBS_MISSING = 0.32
ROBUST_EVAL_FAULT_BUDGET = 0.4
LEARNING_RATE = 0.00025
DISCOUNT_FACTOR = 0.99
TRAIN_BURST_LEN = 12
NOISE_LEVEL_OBS = WRAPPER_OBS_NOISE
MISSING_PROB = WRAPPER_OBS_MISSING
MAX_FAULT_STEPS = 28000

# ===================================================

# Shared directories
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)
TENSORBOARD_LOG_DIR = os.path.join("results", "tensorboard_phase2_discrete")

MODEL_PATH = os.path.join("models", f"phase2_discrete_trial_{TRIAL}.zip")

env_config = {
    "duration": ENV_DURATION,
    "collision_reward": COLLISION_REWARD,
    "offroad_terminal": OFFROAD_TERMINAL,
    "controlled_vehicles": CONTROLLED_VEHICLES,
    "vehicles_count": VEHICLES_COUNT,
    "lanes_count": LANES,
    "action": {"type": "DiscreteMetaAction"},
}

# ===================================================
# Seeding
# ===================================================
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# ===================================================
# Fault helpers
# ===================================================
def apply_observation_faults(obs, noise_level, missing_prob, rng=None):
    rng = rng or np.random
    noisy = obs + rng.normal(0, noise_level, size=obs.shape)
    mask  = rng.binomial(1, 1 - missing_prob, size=obs.shape)
    return noisy * mask

def apply_discrete_action_faults(action, rng=None):
    if rng is None:
        rng = np.random
    a = int(np.asarray(action).squeeze())          # handles (n_env,) or scalar
    delta = int(rng.integers(0, 2)) * 2 - 1        # -> {-1, +1}
    return a + delta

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


class FaultInjectionWrapper(gym.Wrapper):
    """
    Discrete Phase-2 fault-injection with warmup + 'burst' behavior.
    - No faults applied for the first `warmup_steps` steps of each episode.
    - If a fault triggers, it remains active for `burst_len` consecutive steps.
    - Each faulted step consumes global budget from the scheduler.
    """
    def __init__(
        self,
        env,
        scheduler,
        enable_faults: bool,
        obs_noise: float,
        obs_missing: float,
        seed: int,
        burst_len: int,
        warmup_steps: int = 0,     # <-- NEW
    ):
        super().__init__(env)
        self.scheduler = scheduler
        self.enable_faults = enable_faults
        self.obs_noise = float(obs_noise)
        self.obs_missing = float(obs_missing)
        self.rng = np.random.default_rng(seed)
        self.burst_len = max(1, int(burst_len))
        self.burst_left = 0
        self.warmup_steps = max(0, int(warmup_steps))   # <-- NEW
        self.ep_step = 0                                # <-- NEW: steps since reset

        assert isinstance(self.action_space, gym.spaces.Discrete), \
            "phase2_discrete expects Discrete action space."

    def _fault_this_step(self) -> bool:
        if not self.enable_faults:
            return False
        # Respect episode warmup (no faults before warmup boundary)
        if self.ep_step < self.warmup_steps:
            return False

        # Continue an active burst?
        if self.burst_left > 0:
            self.burst_left -= 1
            # consume budget for continuation
            self.scheduler.fault_steps_applied += 1
            self.scheduler.global_step += 1
            return True

        # Start a new burst?
        apply_now = self.scheduler.should_apply()
        if apply_now:
            self.burst_left = self.burst_len - 1
        return apply_now

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.ep_step = 0                 # <-- reset step counter
        # If you want "faults only after first action", leave as-is (no fault at reset).
        return obs, info

    def step(self, action):
        fault_now = self._fault_this_step()

        a = action
        if fault_now:
            # random "different" action (more general than ±1)
            a_int = int(np.asarray(action).squeeze())
            choices = [x for x in range(self.action_space.n) if x != a_int]
            a = int(self.rng.choice(choices)) if choices else a_int

        obs, reward, terminated, truncated, info = self.env.step(a)

        if fault_now:
            obs = apply_observation_faults(obs, self.obs_noise, self.obs_missing, rng=self.rng)

        self.ep_step += 1
        return obs, reward, terminated, truncated, info


def make_train_env(n_envs, max_fault_steps, total_timesteps):
    per_env_fault_steps = max(0, int(max_fault_steps // n_envs))
    per_env_total_steps = max(1, int(total_timesteps // n_envs))

    def _factory():
        env = gym.make("intersection-v1")
        env.unwrapped.configure(env_config)
        env.reset(seed=SEED)
        scheduler = GlobalBudgetScheduler(per_env_fault_steps, per_env_total_steps, seed=SEED + 123 + np.random.randint(1_000_000))
        return FaultInjectionWrapper(
            env,
            scheduler=scheduler,
            enable_faults=True,
            obs_noise=WRAPPER_OBS_NOISE,         # from new knobs
            obs_missing=WRAPPER_OBS_MISSING,     # from new knobs
            seed=SEED,
            burst_len=TRAIN_BURST_LEN,           # training burst length
            warmup_steps=WRAPPER_WARMUP_STEPS,   # warmup per episode
        )
    return make_vec_env(_factory, n_envs=n_envs, vec_env_cls=DummyVecEnv, seed=SEED)


def make_eval_env(robust: bool, steps_budget_ratio: float, render_mode=EVAL_RENDER_MODE):
    env = gym.make("intersection-v1", render_mode=render_mode)
    env.unwrapped.configure(env_config)
    env.reset(seed=SEED + 7)

    if not robust:
        return env

    approx_total_steps = max(1, NUM_EPISODES * ENV_DURATION)
    scheduler = GlobalBudgetScheduler(
        max_fault_steps=int(steps_budget_ratio * approx_total_steps),
        total_timesteps=approx_total_steps,
        seed=SEED + 999,
    )
    # reuse the same obs faults + warmup for eval (you can separate later if needed)
    return FaultInjectionWrapper(
        env,
        scheduler=scheduler,
        enable_faults=True,
        obs_noise=WRAPPER_OBS_NOISE,
        obs_missing=WRAPPER_OBS_MISSING,
        seed=SEED + 11,
        burst_len=TRAIN_BURST_LEN,          # reuse; or create EVAL_BURST_LEN if you prefer
        warmup_steps=WRAPPER_WARMUP_STEPS,
    )

# ===================================================
# Helpers for saving results
# ===================================================
def summarize_and_save(base_name, steps, ep_lens, ep_rews, collisions):
    prefix = os.path.join("results", f"{base_name}_trial_{TRIAL}")

    pd.DataFrame({"Episode": np.arange(1, len(steps) + 1), "StepsTillCollision": steps}).to_csv(
        f"{prefix}_steps_till_collision.csv", index=False
    )
    pd.DataFrame({"Episode": np.arange(1, len(ep_lens) + 1), "EpisodeLengthMean": ep_lens}).to_csv(
        f"{prefix}_ep_len_mean.csv", index=False
    )
    pd.DataFrame({"Episode": np.arange(1, len(ep_rews) + 1), "EpisodeRewardMean": ep_rews}).to_csv(
        f"{prefix}_ep_rew_mean.csv", index=False
    )
    pd.DataFrame({"Episode": np.arange(1, len(collisions) + 1), "Collision": collisions}).to_csv(
        f"{prefix}_collision_count.csv", index=False
    )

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
        "steps_till_collision": stats(steps),
        "episode_length_mean": stats(ep_lens),
        "episode_reward_mean": stats(ep_rews),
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
# MAIN
# ===================================================
if __name__ == "__main__":
    if ACTION_MODE.lower() != "discrete":
        raise ValueError(
            "This script implements the Discrete pipeline. Use your continuous script for Gaussian actions.")
    if ACTION_NOISE_STD != 0.0 or ACTION_STICKY_PROB != 0.0:
        print("[note] ACTION_NOISE_STD / ACTION_STICKY_PROB are ignored in Discrete mode.")

    parser = argparse.ArgumentParser()
    parser.add_argument("--aggregate_csv", type=str, default="results/summary_all_phases.csv")
    parser.add_argument("--robust_eval", action="store_true", default=ROBUST_EVAL)
    parser.add_argument("--robust_eval_fault_budget", type=float, default=ROBUST_EVAL_FAULT_BUDGET)
    parser.add_argument("--eval_render_mode", type=str, choices=["human", "rgb_array"], default=EVAL_RENDER_MODE)
    args = parser.parse_args()

    # Save config for traceability
    with open(os.path.join("results", f"run_config_trial_{TRIAL}.json"), "w") as f:
        json.dump({
            "SEED": SEED, "MAX_FAULT_STEPS": MAX_FAULT_STEPS, "TOTAL_TIMESTEPS": TOTAL_TIMESTAMPS,
            "NOISE_LEVEL_OBS": NOISE_LEVEL_OBS, "MISSING_PROB": MISSING_PROB,
            "NUM_EPISODES": NUM_EPISODES, "ROBUST_EVAL": args.robust_eval,
            "ROBUST_EVAL_FAULT_BUDGET": args.robust_eval_fault_budget,
            "LEARNING_RATE": LEARNING_RATE, "DISCOUNT_FACTOR": DISCOUNT_FACTOR,
            "BATCH_SIZE": BATCH_SIZE, "N_CPU": N_CPU, "TRIAL": TRIAL
        }, f, indent=2)

    # =========================
    # TRAIN
    # =========================

    vec_env = make_train_env(N_CPU, MAX_FAULT_STEPS, TOTAL_TIMESTAMPS)

    n_steps = max(128, 2048 // N_CPU)  # e.g., 341 with N_CPU=6
    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=LEARNING_RATE,
        gamma=DISCOUNT_FACTOR,
        batch_size=BATCH_SIZE,
        n_steps=n_steps,
        n_epochs=10,
        verbose=2,
        tensorboard_log=TENSORBOARD_LOG_DIR,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        device="cpu",  # ← switch to CPU
        seed=SEED,
    )

    model.learn(total_timesteps=TOTAL_TIMESTAMPS)
    model.save(MODEL_PATH)
    print("✅ Model trained and saved successfully.")

    # =========================
    # EVALUATE
    # =========================
    model = PPO.load(MODEL_PATH, device= "cpu")
    logger = configure(TENSORBOARD_LOG_DIR, ["tensorboard"])
    model.set_logger(logger)

    eval_env = make_eval_env(args.robust_eval, args.robust_eval_fault_budget, args.eval_render_mode)

    steps_results, ep_len_results, ep_rew_results, collisions = [], [], [], []
    print("\n===== EPISODE SUMMARIES =====")
    for ep in range(1, NUM_EPISODES + 1):
        obs, info = eval_env.reset()
        terminated, truncated = False, False
        step_count, total_reward, collided = 0, 0.0, 0
        step_rewards = []  # NEW: track per-step rewards

        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = eval_env.step(action)
            step_count += 1
            total_reward += float(reward)
            step_rewards.append(float(reward))  # NEW
            if info.get("collision", False) or info.get("crashed", False):
                collided = 1
                break

        ep_rew_mean = total_reward / step_count if step_count > 0 else 0.0

        # NEW: print per-episode summary like your screenshot
        status = "💥 COLLISION" if collided else "✅ SUCCESS"
        avg_r = (sum(step_rewards) / len(step_rewards)) if step_rewards else 0.0
        max_r = max(step_rewards) if step_rewards else 0.0
        min_r = min(step_rewards) if step_rewards else 0.0
        print(f"Episode {ep}/{NUM_EPISODES}: {status}")
        print(f"Steps: {step_count}, Total Reward: {total_reward:.2f}")
        print(f"Step Rewards - Avg: {avg_r:.3f}, Max: {max_r:.3f}, Min: {min_r:.3f}")
        print("-" * 56)

        # existing bookkeeping
        steps_results.append(step_count)
        ep_len_results.append(step_count)
        ep_rew_results.append(ep_rew_mean)
        collisions.append(collided)


    summary = summarize_and_save("phase2_discrete", steps_results, ep_len_results, ep_rew_results, collisions)

    total_collisions = summary["total_collisions"]
    avg_steps = summary["steps_till_collision"]["mean"]
    avg_len = summary["episode_length_mean"]["mean"]
    avg_rew = summary["episode_reward_mean"]["mean"]

    print("\n===== PHASE 2 DISCRETE – RUN SUMMARY =====")
    print(f"Total collisions:             {total_collisions}")
    print(f"Average steps till collision: {avg_steps:.2f}")
    print(f"Average episode length mean:  {avg_len:.2f}")
    print(f"Average episode reward mean:  {avg_rew:.4f}")
    print("==========================================\n")

    # Append to aggregate
    now = datetime.datetime.now().isoformat(timespec="seconds")
    agg_row = {
        "timestamp": now, "trial": TRIAL, "seed": SEED, "robust_eval": args.robust_eval,
        "num_episodes": NUM_EPISODES, "avg_steps_till_collision": f"{avg_steps:.6f}",
        "avg_episode_length_mean": f"{avg_len:.6f}", "avg_episode_reward_mean": f"{avg_rew:.6f}",
        "total_collisions": total_collisions, "collision_rate": f"{summary['collision_rate']:.6f}",
        "survival_rate": f"{summary['survival_rate']:.6f}"
    }
    append_to_aggregate_csv(args.aggregate_csv, agg_row)
    print(f"📄 Aggregated summary appended to: {args.aggregate_csv}")
    print("✅ Evaluation metrics saved successfully.")
