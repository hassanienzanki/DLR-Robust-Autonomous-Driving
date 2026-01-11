# phase2_continuous.py
import time
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # hide TF INFO logs
import json, random, argparse, datetime
import numpy as np
import pandas as pd
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecEnv
from stable_baselines3.common.logger import configure
import highway_env  # noqa: F401
import torch
# ---- Time formatting helper (add once near the top) ----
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
ENV_DURATION = 300
LANES = 4
COLLISION_REWARD = -1
OFFROAD_TERMINAL = False
CONTROLLED_VEHICLES = 1
VEHICLES_COUNT = 60

# Fault scheduling — Phase 2 (training only)
MAX_FAULT_STEPS = 36000
TOTAL_TIMESTEPS = 100000
NOISE_LEVEL_OBS = 2.5
MISSING_PROB = 0.32

# Eval
NUM_EPISODES = 75
ROBUST_EVAL = True
# Harsher at eval: bigger default fault budget
ROBUST_EVAL_FAULT_BUDGET = 0.4
EVAL_RENDER_MODE = "rgb_array"

# PPO
LEARNING_RATE = 0.00025
DISCOUNT_FACTOR = 0.99
BATCH_SIZE = 204
N_CPU = 10
TRIAL = "S1_2"
TRAIN_HARSH = True
# Continuous-action fault params (final)
ACT_FAULT_MASK = np.array([1.0, 0.0], dtype=np.float32)  # steer noisy, throttle clean
ACT_NOISE_STD = 0.5
ACT_SPIKE_PROB = 0.05
# Saturation spikes (to trigger sharper failures at eval too)
P_SATURATE = 0.01     # chance to saturate steering to ±max when faulted
P_FULL_BRAKE = 0.1   # chance to slam throttle/brake when faulted

# Shared directories
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)
TENSORBOARD_LOG_DIR = os.path.join("results", "tensorboard_phase2_continuous")

MODEL_PATH = os.path.join("models", f"phase2_continuous_trial_{TRIAL}.zip")

env_config = {
    "duration": ENV_DURATION,
    "collision_reward": COLLISION_REWARD,
    "offroad_terminal": OFFROAD_TERMINAL,
    "controlled_vehicles": CONTROLLED_VEHICLES,
    "vehicles_count": VEHICLES_COUNT,
    "lanes_count": LANES,
    # switch to continuous actions
    "action": {"type": "ContinuousAction"},
}

# ===================================================
# 2. Seeding
# ===================================================
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# ===================================================
# 3. Fault helpers
# ===================================================
def apply_observation_faults(obs, noise_level=NOISE_LEVEL_OBS, missing_prob=MISSING_PROB, rng=None):
    if rng is None:
        rng = np.random
    noisy = obs + rng.normal(0, noise_level, size=obs.shape)
    mask = rng.binomial(1, 1 - missing_prob, size=obs.shape)
    return noisy * mask

def apply_continuous_action_faults(action, act_space, rng=None,
                                  noise_std=ACT_NOISE_STD, spike_prob=ACT_SPIKE_PROB):
    """
    Add Gaussian noise (optionally spiked) + occasional saturation spikes to a continuous action and clip to bounds.
    Handles scalar, 1D, or batched actions shaped like act_space.shape or (n_envs, act_dim).
    """
    if rng is None:
        rng = np.random
    a = np.asarray(action, dtype=np.float32)
    spike_mult = 1.0 + 2.0 * (rng.random(size=a.shape) < spike_prob)  # 1 or 3x
    noise = rng.normal(0.0, noise_std, size=a.shape) * spike_mult
    if 'ACT_FAULT_MASK' in globals() and ACT_FAULT_MASK is not None:
        noise = noise * ACT_FAULT_MASK  # broadcast-safe for batch or single
    a_noisy = a + noise

    # Saturate steering to +/-1 occasionally
    if rng.random() < P_SATURATE:
        steer_val = np.sign(rng.normal())  # +1 or -1
        if a_noisy.ndim == 1:
            a_noisy[0] = steer_val
        else:
            a_noisy[:, 0] = steer_val

    # Slam throttle/brake occasionally (second dim if available)
    if a_noisy.shape[-1] >= 2 and rng.random() < P_FULL_BRAKE:
        if a_noisy.ndim == 1:
            a_noisy[1] = -1.0   # use -1.0 or 0.0 depending on throttle semantics
        else:
            a_noisy[:, 1] = -1.0

    return np.clip(a_noisy, act_space.low, act_space.high)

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
    Phase-2 fault-injection with 'burst' behavior for continuous actions.
    - If a fault triggers, keep it active for `burst_len` consecutive steps.
    - Each faulted step (including burst continuations) consumes budget.
    """
    def __init__(
        self,
        env,
        scheduler,
        enable_faults: bool,
        obs_noise=NOISE_LEVEL_OBS,
        obs_missing=MISSING_PROB,
        seed=SEED,
        burst_len: int = 4,
    ):
        super().__init__(env)
        self.scheduler = scheduler
        self.enable_faults = enable_faults
        self.obs_noise = obs_noise
        self.obs_missing = obs_missing
        self.rng = np.random.default_rng(seed)
        self.burst_len = max(1, int(burst_len))
        self.burst_left = 0  # steps remaining in current burst

        assert isinstance(self.action_space, gym.spaces.Box), \
            "phase2_continuous expects Box (continuous) action space."

    def _fault_this_step(self) -> bool:
        if not self.enable_faults:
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
        if self._fault_this_step():
            obs = apply_observation_faults(obs, self.obs_noise, self.obs_missing, rng=self.rng)
        return obs, info

    def step(self, action):
        fault_now = self._fault_this_step()

        a = action
        if fault_now:
            a = apply_continuous_action_faults(a, self.action_space, rng=self.rng)

        obs, reward, terminated, truncated, info = self.env.step(a)

        if fault_now:
            obs = apply_observation_faults(obs, self.obs_noise, self.obs_missing, rng=self.rng)

        return obs, reward, terminated, truncated, info


# ===================================================
# 4. Make Functions
# ===================================================
def make_train_env(n_envs, scheduler):
    def _factory():
        env = gym.make("intersection-v1")
        cfg = dict(env_config)
        if TRAIN_HARSH:
            cfg.update({
                "vehicles_count": 70,     # override ONLY for training
                "lanes_count": 4,
                "offroad_terminal": True,
            })
        env.unwrapped.configure(cfg)
        env.reset(seed=SEED)
        return FaultInjectionWrapper(
            env,
            scheduler=scheduler,
            enable_faults=True,
            seed=SEED,
            burst_len=6 if TRAIN_HARSH else 4,
        )
    return make_vec_env(_factory, n_envs=n_envs, vec_env_cls=DummyVecEnv, seed=SEED)


def make_eval_env(robust: bool, steps_budget_ratio: float, render_mode=EVAL_RENDER_MODE):
    # Base eval env; make it harsher than training
    env = gym.make("intersection-v1"
                   ""
                   ""
                   ""
                   ""
                   ""
                   "", render_mode=render_mode)
    eval_cfg = {
        **env_config,
        "vehicles_count": VEHICLES_COUNT,     # harsher density
        "lanes_count": LANES,        # more interactions
        "offroad_terminal": True  # ending early counts as failure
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
        env,
        scheduler=scheduler,
        enable_faults=True,
        seed=SEED + 11,
        burst_len= 6,  # keep a fault active longer at eval
    )
    # Make eval observations rougher than train
    wrapper.obs_noise = 2.5
    wrapper.obs_missing = 0.32
    return wrapper

# ===================================================
# 5. Helpers for saving results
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
# 6. MAIN
# ===================================================
if __name__ == "__main__":
    t_total_start = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--aggregate_csv", type=str, default="results/summary_all_phases.csv")
    parser.add_argument("--robust_eval", action="store_true", default=ROBUST_EVAL)
    parser.add_argument("--robust_eval_fault_budget", type=float, default=ROBUST_EVAL_FAULT_BUDGET)
    parser.add_argument("--eval_render_mode", type=str, choices=["human", "rgb_array"], default=EVAL_RENDER_MODE)
    args = parser.parse_args()

    # Save config for traceability
    with open(os.path.join("results", f"run_config_trial_{TRIAL}.json"), "w") as f:
        json.dump({
            "SEED": SEED, "MAX_FAULT_STEPS": MAX_FAULT_STEPS, "TOTAL_TIMESTEPS": TOTAL_TIMESTEPS,
            "NOISE_LEVEL_OBS": NOISE_LEVEL_OBS, "MISSING_PROB": MISSING_PROB,
            "NUM_EPISODES": NUM_EPISODES, "ROBUST_EVAL": args.robust_eval,
            "ROBUST_EVAL_FAULT_BUDGET": args.robust_eval_fault_budget,
            "LEARNING_RATE": LEARNING_RATE, "DISCOUNT_FACTOR": DISCOUNT_FACTOR,
            "BATCH_SIZE": BATCH_SIZE, "N_CPU": N_CPU, "TRIAL": TRIAL,
            "ACT_NOISE_STD": ACT_NOISE_STD, "ACT_SPIKE_PROB": ACT_SPIKE_PROB,
            "P_SATURATE": P_SATURATE, "P_FULL_BRAKE": P_FULL_BRAKE
        }, f, indent=2)

    # =========================
    # 7. TRAIN
    # =========================

    train_scheduler = GlobalBudgetScheduler(MAX_FAULT_STEPS, TOTAL_TIMESTEPS, SEED + 123)

    # Make raw vectorized env (already includes FaultInjectionWrapper inside)
    raw_vec_env = make_train_env(N_CPU, scheduler=train_scheduler)

    # Normalize observations (and rewards, if you like)
    vec_env = VecNormalize(
        raw_vec_env,
        norm_obs=True,
        norm_reward=True,  # set False if you prefer
        clip_obs=10.0
    )

    n_steps = max(128, 2048 // N_CPU)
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
        device="cpu",
        seed=SEED,
    )

    t_train_start = time.perf_counter()
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    t_train = time.perf_counter() - t_train_start
    print(f"⏱️ Training time: {format_hms(t_train)}")

    # Save model + VecNormalize stats
    model.save(MODEL_PATH)
    vecnorm_path = os.path.join("results", f"vecnorm_phase2_trial_{TRIAL}.pkl")
    vec_env.save(vecnorm_path)
    print("✅ Model and VecNormalize stats saved:", vecnorm_path)

    # =========================
    # 8. EVALUATE
    # =========================
    t_eval_start = time.perf_counter()
    model = PPO.load(MODEL_PATH, device="cpu")
    logger = configure(TENSORBOARD_LOG_DIR, ["tensorboard"])
    model.set_logger(logger)

    # Build a fresh *vectorized* eval env
    def _eval_factory():
        return make_eval_env(args.robust_eval, args.robust_eval_fault_budget, args.eval_render_mode)

    eval_vec = DummyVecEnv([_eval_factory])  # n_envs = 1
    eval_vec.seed(SEED + 777)

    # Load VecNormalize stats learned during training and wrap eval env
    eval_env: VecEnv = VecNormalize.load(vecnorm_path, eval_vec)
    eval_env.training = False  # IMPORTANT: eval mode (use running means/vars, no updates)
    eval_env.norm_reward = False  # Log rewards in the original scale

    steps_results, ep_len_results, ep_rew_results, collisions = [], [], [], []

    for ep in range(1, NUM_EPISODES + 1):
        obs = eval_env.reset()  # shape: (1, obs_dim)
        done = False
        step_count, total_reward, collided = 0, 0.0, 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)  # action shape: (1, act_dim)
            obs, rewards, dones, infos = eval_env.step(action)  # vectorized returns
            step_count += 1
            total_reward += float(rewards[0])
            info = infos[0]
            # Primary signals
            if info.get("collision", False) or info.get("crashed", False):
                collided = 1
                done = True
            done = bool(dones[0])

        # If it ended way before duration without explicit collision, count as failure
        if collided == 0 and step_count < int(0.85 * ENV_DURATION):
            collided = 1

        ep_rew_mean = total_reward / step_count if step_count > 0 else 0.0
        steps_results.append(step_count)
        ep_len_results.append(step_count)
        ep_rew_results.append(ep_rew_mean)
        collisions.append(collided)

    t_eval = time.perf_counter() - t_eval_start
    print(f"⏱️ Evaluation time: {format_hms(t_eval)}")

    summary = summarize_and_save("phase2_continuous", steps_results, ep_len_results, ep_rew_results, collisions)

    total_collisions = summary["total_collisions"]
    avg_steps = summary["steps_till_collision"]["mean"]
    avg_len = summary["episode_length_mean"]["mean"]
    avg_rew = summary["episode_reward_mean"]["mean"]

    print("\n===== PHASE 2 CONTINUOUS – RUN SUMMARY =====")
    print(f"Total collisions:             {total_collisions}")
    print(f"Average steps till collision: {avg_steps:.2f}")
    print(f"Average episode length mean:  {avg_len:.2f}")
    print(f"Average episode reward mean:  {avg_rew:.4f}")
    print("============================================\n")

    # Try to expose how many eval fault steps actually fired
    try:
        inner = eval_env.venv.envs[0]
        while hasattr(inner, "env"):
            if isinstance(inner, FaultInjectionWrapper):
                print(f"⚙️  Eval faults used steps: {inner.scheduler.fault_steps_applied}")
                break
            inner = inner.env
    except Exception:
        pass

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
    t_total = time.perf_counter() - t_total_start
    print(f"⏱️ Total run time: {format_hms(t_total)} "
          f"(train {format_hms(t_train)}, eval {format_hms(t_eval)})")
