import argparse
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import gymnasium as gym
import highway_env
import intersection_env1  # noqa: F401  # side-effect: register intersection-v2
import numpy as np
from stable_baselines3 import PPO


def make_env():
	env = gym.make("intersection-v2")
	env.unwrapped.configure({
		"policy_frequency": 1
	})
	return env


def evaluate(model_path: str, episodes: int = 100, deterministic: bool = True, max_steps: int = 400):
	env = make_env()
	model = PPO.load(model_path)

	success_count = 0
	collision_count = 0
	offroad_count = 0
	wrong_lane_count = 0
	rewards = []
	steps_list = []

	valid_lanes = {
		('o1', 'ir1', 0),
		('ir1', 'il2', 0),
		('il2', 'o2', 0)
	}

	for _ in range(episodes):
		obs, _ = env.reset()
		terminated, truncated = False, False
		ep_reward = 0.0
		ep_steps = 0

		while not (terminated or truncated) and ep_steps < max_steps:
			action, _ = model.predict(obs, deterministic=deterministic)
			obs, reward, terminated, truncated, _ = env.step(action)
			ep_reward += float(reward)
			ep_steps += 1

		vehicle = env.unwrapped.vehicle
		arrived = env.unwrapped.has_arrived(vehicle)
		crashed = bool(vehicle.crashed)
		offroad = not bool(vehicle.on_road)
		wrong_lane = vehicle.lane_index not in valid_lanes

		success = arrived and (not crashed) and (not offroad) and (not wrong_lane)

		success_count += int(success)
		collision_count += int(crashed)
		offroad_count += int(offroad)
		wrong_lane_count += int(wrong_lane and not success)

		rewards.append(ep_reward)
		steps_list.append(ep_steps)

	env.close()

	print("=== Evaluation Summary (intersection-v2) ===")
	print(f"Episodes: {episodes}")
	print(f"Success rate: {success_count / episodes:.2%}")
	print(f"Collision rate: {collision_count / episodes:.2%}")
	print(f"Off-road rate: {offroad_count / episodes:.2%}")
	print(f"Wrong-lane termination rate: {wrong_lane_count / episodes:.2%}")
	print(f"Avg episode steps: {np.mean(steps_list):.2f}")
	print(f"Avg episode reward: {np.mean(rewards):.3f}")


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--model-path", type=str, default="./models/ppo_expert")
	parser.add_argument("--episodes", type=int, default=100)
	parser.add_argument("--deterministic", action="store_true")
	parser.add_argument("--max-steps", type=int, default=400)
	args = parser.parse_args()

	evaluate(
		model_path=args.model_path,
		episodes=args.episodes,
		deterministic=args.deterministic,
		max_steps=args.max_steps
	)
