import gymnasium as gym
import highway_env
import intersection_env1  # noqa: F401  # side-effect: register intersection-v2
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

EXPERT_SUCCESS_THRESHOLD = 0.7   # 专家成功率下限，低于此值则警告
# ------------------------------
# 定量评估 PPO 专家
# ------------------------------
def evaluate_expert(expert, venv, n_eval_episodes=20):
    """
    评估专家策略的核心指标：
    - 平均奖励 / 标准差
    - 成功率（通过交叉口）
    - 碰撞率
    - 平均回合长度
    """
    mean_reward, std_reward = evaluate_policy(
        expert, venv,
        n_eval_episodes=n_eval_episodes,
        deterministic=True,
        return_episode_rewards=False,
    )
    print(f"\n{'='*40}")
    print(f"  评估回合数       : {n_eval_episodes}")
    print(f"  平均奖励         : {mean_reward:.3f} ± {std_reward:.3f}")
    print(f"  成功率下限阈值   : {EXPERT_SUCCESS_THRESHOLD}")

    if mean_reward < EXPERT_SUCCESS_THRESHOLD:
        print("  ⚠️  警告：专家成功率低于阈值，建议增加训练步数！")
    else:
        print("  ✅  专家策略达标")
    print(f"{'='*40}\n")
    return mean_reward, std_reward


# 逐回合详细记录
def collect_episode_stats(expert, env_fn, n_episodes=20):
    """
    收集逐回合统计：奖励、步数、是否成功、是否碰撞
    """
    env = env_fn()
    rewards, lengths, successes, collisions = [], [], [], []

    for ep in range(n_episodes):
        obs, _ = env.reset()
        done = truncated = False
        ep_reward, ep_len = 0, 0

        while not (done or truncated):
            action, _ = expert.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            ep_reward += reward
            ep_len    += 1

        rewards.append(ep_reward)
        lengths.append(ep_len)
        # highway_env 标准 info 字段
        successes.append(float(info.get("is_success", False)))
        collisions.append(float(info.get("crashed",    False)))

    env.close()

    print(f"平均奖励   : {np.mean(rewards):.3f} ± {np.std(rewards):.3f}")
    print(f"平均步数   : {np.mean(lengths):.1f}")
    print(f"成功率     : {np.mean(successes)*100:.1f}%")
    print(f"碰撞率     : {np.mean(collisions)*100:.1f}%")

    return {
        "rewards": rewards, "lengths": lengths,
        "successes": successes, "collisions": collisions,
    }

def make_env():
    env = gym.make("intersection-v2")
    env.unwrapped.configure({
        "observation": {"type": "Kinematics", "vehicles_count": 5},
        "policy_frequency": 1,
    })
    return env
venv = make_env()
expert = PPO.load("ppo_expert.zip", env=venv)
mean_r, std_r = evaluate_expert(expert, venv)
stats = collect_episode_stats(expert, make_env, n_episodes=20)