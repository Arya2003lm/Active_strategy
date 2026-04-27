import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR  = PROJECT_ROOT
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import scripts.intersection_env1  # noqa
from scripts.utils import RollingMeanCallback  # noqa

# ------------------------------
# 配置
# ------------------------------
save_dir = "./models"
log_dir  = "./logs/airl_experiment"
os.makedirs(save_dir, exist_ok=True)
os.makedirs(log_dir,  exist_ok=True)

total_timesteps_expert   = 200000
expert_model_path        = os.path.join(save_dir, "ppo_expert")
NOTRAIN = False  # 设置为 True 以跳过专家训练，直接加载模型进行评估和 AIRL 训练

# ------------------------------
# 环境构造
# ------------------------------
# !修改了action，取消了横向控制，来检查AIRL存在的问题
def make_env():
    env = gym.make("intersection-v2")
    env.unwrapped.configure({
        "policy_frequency": 10,
        "duration": 35,
    })
    env = Monitor(env)
    return env


def evaluate_success_rate(policy, n_episodes=50) -> tuple[float, int]:
    """稳定计算成功率：按每回合结束时是否到达目标判断。"""
    eval_env = gym.make("intersection-v2")
    eval_env.unwrapped.configure({
        "policy_frequency": 10,
        "duration": 40,
    })

    success_count = 0
    for _ in range(n_episodes):
        obs, _ = eval_env.reset()
        done = False
        while not done:
            action, _ = policy.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = eval_env.step(action)
            done = terminated or truncated

        # 优先使用 info 中的 is_success；缺失时退化为 has_arrived 判定
        is_success = bool(info.get("is_success", False)) if isinstance(info, dict) else False
        if not is_success:
            try:
                is_success = bool(eval_env.unwrapped.has_arrived(eval_env.unwrapped.vehicle))
            except Exception:
                is_success = False
        success_count += int(is_success)

    eval_env.close()
    return success_count / n_episodes, success_count

venv         = DummyVecEnv([make_env])

# ------------------------------
# 加载或训练 PPO 专家策略
# ------------------------------
if NOTRAIN:
    print("=== Loading PPO Expert ===")
    expert = PPO.load(expert_model_path, env=venv)
else:
    print("=== Training PPO Expert ===")
    callback = RollingMeanCallback(window_size=20)
    expert = PPO(
        "MlpPolicy",
        venv,
        verbose=1,
        policy_kwargs=dict(net_arch=[256, 256]),
        tensorboard_log=log_dir,
    )
    expert.learn(total_timesteps=total_timesteps_expert, callback=callback)
    expert.save(expert_model_path)
    print(f"Expert policy saved to {expert_model_path}.zip")


# ------------------------------
# 评估专家质量
# ------------------------------
print("=== Evaluating Expert Quality ===")
mean_reward, std_reward = evaluate_policy(expert, venv, n_eval_episodes=20, deterministic=True)
print(f"Expert mean reward: {mean_reward:.2f} ± {std_reward:.2f}")

# ------------------------------
# 成功率评估
# ------------------------------
success_rate, success_count = evaluate_success_rate(expert, n_episodes=100)
print(f"Expert success rate: {success_rate * 100:.1f}%  ({success_count}/100)")

# ------------------------------
# 轨迹可视化
# ------------------------------
def visualize_trajectory(policy, max_steps=500, title="Vehicle trajectory"):
    vis_env = gym.make("intersection-v2")
    vis_env.unwrapped.configure({
        "policy_frequency": 10,
        "duration": 40,
    })
    obs, _ = vis_env.reset()
    done = False
    traj_x, traj_y = [], []
    steps = 0

    while not done and steps < max_steps:
        vehicle = vis_env.unwrapped.vehicle
        traj_x.append(float(vehicle.position[0]))
        traj_y.append(float(vehicle.position[1]))
        action, _ = policy.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = vis_env.step(action)
        done = terminated or truncated
        steps += 1

    vis_env.close()

    if len(traj_x) < 2:
        print("[WARNING] Trajectory too short to visualize.")
        return

    plt.figure(figsize=(10, 6))
    plt.plot(traj_x, traj_y, '-o', markersize=3, label='trajectory')
    plt.scatter(traj_x[0],  traj_y[0],  c='green', s=100, zorder=5, label='Start')
    plt.scatter(traj_x[-1], traj_y[-1], c='red',   s=100, zorder=5, label='End')
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{title.replace(' ', '_')}.png"), dpi=150)
    plt.show()

print("=== Visualizing Expert Trajectory ===")
visualize_trajectory(expert,      title="Expert PPO trajectory")
print("PPO training/evaluation finished. AIRL pipeline removed.")