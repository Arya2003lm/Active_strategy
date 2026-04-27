import os
import gym
import torch
import numpy as np
import highway_env
from imitation.data import rollout
from imitation.algorithms.airl import AIRL
from stable_baselines3 import PPO

# ------------------------------
# 配置
# ------------------------------
data_dir = "./data"
save_dir = "./models"
log_dir = "./logs/airl_experiment"
os.makedirs(save_dir, exist_ok=True)
os.makedirs(log_dir, exist_ok=True)

total_timesteps = 50000
gen_algo = "ppo"
normalize_obs = True

# 安全奖励开关
use_safety_reward = True
ttc_threshold = 2.0   # 时间到碰撞阈值
penalty_value = 1.0   # 安全惩罚权重

# ------------------------------
# 加载实验数据
# ------------------------------
obs_array = np.load(os.path.join(data_dir, "scenes_obs.npy"))
act_array = np.load(os.path.join(data_dir, "scenes_act.npy"))
scene_lengths = np.sum(np.any(obs_array != 0, axis=2), axis=1)

# ------------------------------
# 转换为 imitation Rollout 格式
# ------------------------------
transitions_list = []
for i in range(len(scene_lengths)):
    T = int(scene_lengths[i])
    obs = obs_array[i, :T, :]
    acts = act_array[i, :T, :]
    for t in range(T):
        transitions_list.append(
            rollout.transition(obs[t], acts[t], None, None, False)
        )

demo_rollout = rollout.rollouts_from_transitions(transitions_list)

# ------------------------------
# highway-env 环境
# ------------------------------
env = gym.make("highway-v0")
env.configure({
    "observation": {"type": "Kinematics", "vehicles_count": 5},
    "policy_frequency": 1
})

# ------------------------------
# 可选安全奖励封装
# ------------------------------
if use_safety_reward:
    class SafetyRewardWrapper(gym.RewardWrapper):
        def reward(self, reward):
            # 获取主车和其他车辆
            vehicle = self.env.unwrapped.vehicle
            other_vehicles = self.env.unwrapped.road.vehicles
            # 计算 TTC
            ttc_list = [v.distance_to(vehicle)/max(v.velocity[0], 1e-3)
                        for v in other_vehicles if v != vehicle]
            if ttc_list and min(ttc_list) < ttc_threshold:
                reward -= penalty_value
            return reward

    env = SafetyRewardWrapper(env)

# ------------------------------
# AIRL 训练
# ------------------------------
airl_trainer = AIRL(
    venv=env,
    demonstrations=demo_rollout,
    gen_algo=gen_algo,
    n_disc_updates_per_round=4,
    normalize_obs=normalize_obs,
    log_dir=log_dir
)

airl_trainer.train(total_timesteps=total_timesteps)

# ------------------------------
# 保存生成器策略
# ------------------------------
policy = airl_trainer.gen_algo
policy.save(os.path.join(save_dir, "airl_generator"))

# ------------------------------
# 测试生成器策略
# ------------------------------
obs = env.reset()
done = False
while not done:
    action, _ = policy.predict(obs)
    obs, reward, done, info = env.step(action)
    env.render()