import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import gymnasium as gym
import highway_env
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR  = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import intersection_env1  # type: ignore  # noqa
import numpy as np
from stable_baselines3 import PPO


def make_render_env():
    render_env = gym.make("intersection-v2", render_mode="human")
    render_env.unwrapped.configure({
        "policy_frequency": 10,
        "duration": 40,
        "offroad_terminal": True,
    })
    return render_env


def _print_vehicle_state(env, step, reward, info):
    """打印真实世界坐标/速度（直接读取仿真车辆状态）。"""
    ego = env.unwrapped.vehicle
    if ego is not None:
        x, y = float(ego.position[0]), float(ego.position[1])
        vx, vy = float(ego.velocity[0]), float(ego.velocity[1])
        print(f"  step={step:03d} | "
              f"x={x:7.2f}  y={y:7.2f} | "
              f"vx={vx:6.2f}  vy={vy:6.2f} | "
              f"reward={reward:7.3f} | "
              f"threat={info.get('threat_penalty', float('nan')):7.3f} | "
              f"pet={info.get('pet', float('nan')):6.3f} | "
              f"pet_hit={info.get('pet_reward_given', False)} | "
              f"recover={info.get('recovery_speed_bonus', float('nan')):7.3f} | "
              f"crashed={info.get('crashed', '?')}")


def render_episodes(model, n_episodes=3):
    env = make_render_env()

    for ep in range(n_episodes):
        obs, _ = env.reset()
        done = truncated = False
        ep_reward, step = 0, 0

        print(f"\n--- Episode {ep+1}/{n_episodes} ---")
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            ep_reward += reward
            step += 1
            _print_vehicle_state(env, step, reward, info)

        print(f"  回合结束 | 总奖励={ep_reward:.2f} | "
              f"成功={info.get('is_success')} | 碰撞={info.get('crashed')}")

    env.close()


if __name__ == "__main__":
    # 用一个不渲染的环境加载模型（避免开两个pygame窗口）
    load_env = gym.make("intersection-v2")
    load_env.unwrapped.configure({
        "policy_frequency": 10,
        "duration": 40,
    })
    load_env.reset()

    expert_model_path = PROJECT_ROOT / "models" / "ppo_expert47_baoshou"
    model = PPO.load(str(expert_model_path), env=load_env)
    load_env.close()

    render_episodes(model, n_episodes=10)