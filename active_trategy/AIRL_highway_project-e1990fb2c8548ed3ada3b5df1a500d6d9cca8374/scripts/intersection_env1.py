from typing import Dict, Tuple
from gymnasium.envs.registration import register
import numpy as np
# import pygame
from highway_env import utils
from highway_env.envs.common.abstract import AbstractEnv, MultiAgentWrapper
from highway_env.road.lane import LineType, StraightLane, CircularLane, AbstractLane
from highway_env.road.regulation import RegulatedRoad
from highway_env.road.road import RoadNetwork
from highway_env.vehicle.kinematics import Vehicle
from highway_env.vehicle.controller import ControlledVehicle

class IntersectionEnv(AbstractEnv):

    ACTIONS: Dict[int, str] = {
        0: 'SLOWER',
        1: 'IDLE',
        2: 'FASTER'
    }
    ACTIONS_INDEXES = {v: k for k, v in ACTIONS.items()}

    @classmethod
    def default_config(cls) -> dict:
        config = super().default_config()
        config.update({
            "observation": {
                "type": "Kinematics",
                "vehicles_count": 2,
                "features": ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h", "lat_off", "ang_off"],
                "features_range": {
                    "x": [-100, 100],
                    "y": [-100, 100],
                    "vx": [-20, 20],
                    "vy": [-20, 20],
                },
                "absolute": True,
                "flatten": False,
                "observe_intentions": False
            },
            "action": {
                "type": "ContinuousAction",
                "longitudinal": True,
                "lateral": True,
                "steering_range": [-np.pi / 4, np.pi / 4],
                "dynamical": False
            },
            "duration": 20,
            "destination": "o2",
            "controlled_vehicles": 1,
            "initial_vehicle_count": 2,
            "spawn_probability": 0.6,
            "screen_width": 1000,
            "screen_height": 1000,
            "centering_position": [0.5, 0.6],
            "scaling": 7.5 * 1.8,

            # 基础奖励项
            "collision_reward":   -20,
            "high_speed_reward":    3,
            "arrived_reward":      20,
            "wrong_lane_reward":   -5,
            "reward_speed_range": [3.0, 12.0],

            # 进度增量奖励
            "progress_reward_weight": 1,

            # 时间惩罚（防止慢行刷分）
            "time_penalty": 0.05,

            # 超时惩罚
            "timeout_penalty": -5.0,

            # TTC 风险惩罚参数
            "conflict_point":      [7.0, -17.9],
            "ttc_horizon":          6.0,   # [s] PET仅统计该时间窗内通过冲突点的车辆
            "ttc_dist_threshold":  35.0,   # [m] 只考虑冲突点附近车辆
            "pet_safe_gap":         2.0,   # [s] PET安全阈值（>=该值视为安全）
            "pet_reward_weight":    5.0,   # PET稀疏奖励权重（一次性）
            "pet_conflict_radius":  2.5,   # [m] 判定“通过冲突点”的邻域半径
            "normalize_reward": False,
            "offroad_terminal": True,
            "real_time_rendering": True
        })
        return config

    def _reward(self, action: int) -> float:
        # Cooperative multi-agent reward
        return sum(self._agent_reward(action, vehicle) for vehicle in self.controlled_vehicles) \
               / len(self.controlled_vehicles)

    def _agent_reward(self, action: np.ndarray, vehicle: Vehicle) -> float:
        scaled_speed = utils.lmap(vehicle.speed, self.config["reward_speed_range"], [0, 1])
        ang_off = abs(vehicle.lane_offset[2])

        valid_lanes = {('o1', 'ir1', 0), ('ir1', 'il2', 0), ('il2', 'o2', 0)}
        wrong_lane = vehicle.lane_index not in valid_lanes

        # 1. 基础项（保留）
        ang   = 1 / (1 + 10 * ang_off ** 2)          # 0~1，保持车道对齐
        speed = self.config["high_speed_reward"] \
                * np.clip(scaled_speed, 0, 1)          # 0~3，鼓励适速行驶
        crash = self.config["collision_reward"] \
                * vehicle.crashed                       # -30，碰撞惩罚

        # 2. 导航：只用增量，去掉绝对值 navi
        curr_progress = self._get_progress(vehicle)
        # vid = id(vehicle)
        # prev_progress = self._prev_progress.get(vid, curr_progress)
        # progress_delta = curr_progress - prev_progress
        # self._prev_progress[vid] = curr_progress
        progress_bonus = float(self.config["progress_reward_weight"]) \
                        * curr_progress

        # 3. 时间惩罚（保留，防止磨时间）
        time_penalty = -float(self.config["time_penalty"])  # -0.05/步

        # 4. 偏道惩罚（保留）
        lane_penalty = self.config["wrong_lane_reward"] * wrong_lane  # -5

        # 5. TTC交互塑形：只保留风险惩罚，去掉动作塑形
        threat_penalty = self._threat_penalty(vehicle)
        self._last_threat_penalty = float(threat_penalty)

        reward = crash + speed + ang + progress_bonus \
            + time_penalty + lane_penalty + threat_penalty

        # 到达奖励覆盖
        reward = self.config["arrived_reward"] if self.has_arrived(vehicle) else reward
        reward = 0 if (not vehicle.on_road and not self.has_arrived(vehicle)) else reward

        self._last_agent_reward_by_id[id(vehicle)] = float(reward)

        return reward

    def _get_progress(self, vehicle: Vehicle) -> float:
        """把三段车道映射到0~3的连续进度值"""
        ego_d = vehicle.lane.local_coordinates(vehicle.position)[0]
        lane_index_to_progress = {
            ('o1', 'ir1', 0):  lambda d, l: 0 + d / l,
            ('ir1', 'il2', 0): lambda d, l: 0.25 + d / l,
            ('il2', 'o2', 0):  lambda d, l: 0.5 + d / l,
        }
        return lane_index_to_progress.get(
            vehicle.lane_index, lambda d, l: 0
        )(ego_d, vehicle.lane.length)

    def _threat_penalty(self, vehicle: Vehicle) -> float:
        """
        PET 稀疏奖励：
        仅在 ego 与其他车辆都“通过冲突点”后触发一次，
        PET = |t_ego - t_other|，并映射到 [-w, +w]：
            reward = w * (2 * clip(PET / pet_safe_gap, 0, 1) - 1)
        含义：
            PET < pet_safe_gap  -> 负奖励（时间间隔不足）
            PET >= pet_safe_gap -> 正奖励（安全通过）
        """
        CONFLICT_POINT = np.array(self.config["conflict_point"])
        horizon  = float(self.config["ttc_horizon"])
        dist_thr = float(self.config["ttc_dist_threshold"])
        safe_gap = float(self.config["pet_safe_gap"])
        reward_w = float(self.config["pet_reward_weight"])
        pass_radius = float(self.config["pet_conflict_radius"])

        # 已发放过PET奖励则后续全为0（保证稀疏一次性）
        if self._pet_reward_given:
            return 0.0

        # 记录 ego 通过冲突点的时间
        ego_rel = CONFLICT_POINT - vehicle.position
        ego_dist = np.linalg.norm(ego_rel)
        ego_approaching = np.dot(ego_rel, vehicle.velocity) > 0 and vehicle.speed > 0.1
        ego_id = id(vehicle)
        if ego_id not in self._pet_cross_times and ego_dist <= pass_radius and not ego_approaching:
            self._pet_cross_times[ego_id] = self.steps / self.config["policy_frequency"]

        # 记录其它车辆通过冲突点的时间
        for other in self.road.vehicles:
            if other is vehicle:
                continue
            other_rel = CONFLICT_POINT - other.position
            other_dist = np.linalg.norm(other_rel)
            if other_dist > dist_thr:
                continue
            other_approaching = np.dot(other_rel, other.velocity) > 0 and other.speed > 0.1
            other_id = id(other)
            if other_id in self._pet_cross_times:
                continue
            if other_dist <= pass_radius and not other_approaching:
                self._pet_cross_times[other_id] = self.steps / self.config["policy_frequency"]

        # ego未通过冲突点，未触发
        ego_cross_t = self._pet_cross_times.get(ego_id)
        if ego_cross_t is None:
            return 0.0

        # 在时间窗和空间窗内，查找已通过的交互车辆
        candidate_other_times = []
        for other in self.road.vehicles:
            if other is vehicle:
                continue
            other_id = id(other)
            other_cross_t = self._pet_cross_times.get(other_id)
            if other_cross_t is None:
                continue
            other_dist = np.linalg.norm(other.position - CONFLICT_POINT)
            if other_dist > dist_thr:
                continue
            if abs(ego_cross_t - other_cross_t) > horizon:
                continue
            candidate_other_times.append(other_cross_t)

        if not candidate_other_times:
            return 0.0

        pet = min(abs(ego_cross_t - t) for t in candidate_other_times)
        self._last_pet = float(pet)

        pet_ratio = float(np.clip(pet / (safe_gap + 1e-6), 0.0, 1.0))
        sparse_reward = reward_w * (2.0 * pet_ratio - 1.0)

        self._pet_reward_given = True
        return float(sparse_reward)

    def _is_terminated(self) -> bool:
        '''
        Episode 提前终止（碰撞、压线、出路外、到达终点）
        目前按照w2n（西进口道左转至北出口道）设置判断条件
        '''
        # 只以主车到达终点作为完成条件，避免背景车先到达导致回合过早结束
        arrived        = self.has_arrived(self.vehicle)
        offroad        = self.config["offroad_terminal"] and not self.vehicle.on_road
        negative_speed = self.vehicle.speed < -0.1  # 给一点容忍余量，让agent有机会通过减速来避让对向来车
        crashed        = any(v.crashed for v in self.controlled_vehicles)

        if arrived or offroad or negative_speed or crashed:
            reason = []
            if arrived:        reason.append("arrived")
            if offroad:        reason.append(f"offroad(on_road={self.vehicle.on_road})")
            if negative_speed: reason.append(f"negative_speed({self.vehicle.speed:.2f}m/s)")
            if crashed:        reason.append("crashed")

            # 终止瞬间的奖励快照（与环境奖励函数保持一致）
            term_reward = self._agent_reward(np.zeros(2, dtype=np.float32), self.vehicle)
            print(f"[terminated] step={self.steps}  lane={self.vehicle.lane_index}  "
                f"speed={self.vehicle.speed:.2f}  reward={term_reward:.3f}  reason={reason}")

        return arrived or offroad or negative_speed or crashed

    def _is_truncated(self) -> bool:
        '''超时截断'''
        truncated = self.steps >= self.config["duration"] * self.config["policy_frequency"]
        if truncated:
            print(f"[truncated] step={self.steps} >= max_steps={self.config['duration'] * self.config['policy_frequency']}")
        return truncated

    def _agent_is_terminal(self, vehicle: Vehicle) -> bool:
        """The episode is over when a collision occurs or when the access ramp has been passed."""
        return (
            vehicle.crashed
            or self.steps >= self.config["duration"] * self.config["policy_frequency"]
            or self.has_arrived(vehicle, 1)
            or (self.config["offroad_terminal"] and not self.vehicle.on_road)
        )

    def _info(self, obs: np.ndarray, action: np.ndarray) -> dict:
        info = super()._info(obs, action)
        threat_penalty = float(self._last_threat_penalty)

        info["agents_rewards"] = tuple(
            self._last_agent_reward_by_id.get(id(vehicle), 0.0)
            for vehicle in self.controlled_vehicles
        )
        info["agents_dones"] = tuple(self._agent_is_terminal(vehicle) for vehicle in self.controlled_vehicles)
        info["threat_penalty"] = threat_penalty
        info["pet"] = float(self._last_pet)
        info["pet_reward_given"] = bool(self._pet_reward_given)
        info["time_penalty"] = -float(self.config["time_penalty"])
        info["timeout_penalty"] = 0.0
        info["crashed"] = self.vehicle.crashed   
        info["is_success"] = self.has_arrived(self.vehicle) 
        return info

    def _reset(self) -> None:
        self.steps = 0  # 显式清零全局步数，在所有初始化前
        self._prev_progress = {}
        self._pet_cross_times = {}
        self._pet_reward_given = False
        self._last_pet = -1.0
        self._last_threat_penalty = 0.0
        self._last_agent_reward_by_id = {}
        self._make_road()
        self._make_vehicles(self.config["initial_vehicle_count"])

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        obs, reward, terminated, truncated, info = super().step(action)

        # 超时惩罚：防止通过拖延时间抬高累计奖励
        if truncated and not terminated:
            timeout_penalty = float(self.config["timeout_penalty"])
            reward += timeout_penalty
            info["timeout_penalty"] = timeout_penalty

        self._clear_vehicles()
        # self._spawn_vehicle(spawn_probability=self.config["spawn_probability"])
        return obs, reward, terminated, truncated, info

    def _make_road(self) -> None:

        lane_width = AbstractLane.DEFAULT_WIDTH
        right_turn_radius = lane_width + 5  # [m}
        left_turn_radius = right_turn_radius + lane_width  # [m}
        outer_distance = right_turn_radius + lane_width / 2
        access_length = 50 + 50  # [m]

        net = RoadNetwork()
        n, c, s = LineType.NONE, LineType.CONTINUOUS, LineType.STRIPED
# 西方向
    # 进口道
        net.add_lane("o1", "ir1", StraightLane([-30, -14.3], [-1.63, -14.3], line_types=[c, s],
                                               width=3, priority=0, speed_limit=15))
        net.add_lane("o1a", "ir1a", StraightLane([-30, -11.3], [-1.63, -11.3], width=3,
                                                line_types=[n, c], priority=0, speed_limit=15))
    # 连接段
    #     # 2条直行车道
    #     net.add_lane("ir1", "il3",
    #                  StraightLane([-1.63, -14.3], [31.14, -14.9], width=3, line_types=[n, n], priority=0,
    #                               speed_limit=30))
        net.add_lane("ir1a", "il3a",
                     StraightLane([-1.63, -11.3], [31.14, -11.9], width=3, line_types=[n, n], priority=0,
                                  speed_limit=15))
        # 右转车道,连接南出口道
        net.add_lane("ir1a", "il0",
                     CircularLane([-1.3, 2.7], 14.1, np.radians(265), np.radians(350), width=3,
                                  line_types=[n, c], priority=0, speed_limit=15))
        # 左转车道,连接北出口道
        net.add_lane("ir1", "il2",
                     CircularLane([-2, -31], 17, np.radians(95), np.radians(-5), width=5,clockwise=False,
                                  line_types=[n, n], priority=0, speed_limit=15))
    # 右侧出口道
        net.add_lane("il0", "o0",
                     StraightLane([12.95, 0.33], [12.95, 10.5], width=3.5,line_types=[n, c], priority=0,
                                  speed_limit=15))
# 东方向
    # 进口道
        net.add_lane("o3", "ir3", StraightLane([51.14, -17.9], [31.14, -17.9], line_types=[n, n],
                                               width=3, priority=0, speed_limit=15))
        net.add_lane("o3a", "ir3a", StraightLane([51.14, -20.9], [31.14, -20.9], width=3,
                                                 line_types=[s, c], priority=0, speed_limit=15))
    # 连接段
        # 2条直行车道
        net.add_lane("ir3", "il1",
                     StraightLane([31.14, -17.9], [-1.63, -17.3], width=3, line_types=[n, n], priority=0,
                                  speed_limit=15))
        net.add_lane("ir3a", "il1a",
                     StraightLane([31.14, -20.9], [-1.63, -20.3], width=3, line_types=[n, n], priority=0,
                                  speed_limit=15))
        # 右转车道,连接北出口道
        net.add_lane("ir3a", "il2",
                     CircularLane([29.65, -35.5], 15, np.radians(85), np.radians(170), width=3.7,
                                  line_types=[n, c], priority=0, speed_limit=15))
    # 右侧出口道
        net.add_lane("il2", "o2",
                     StraightLane([14.81, -32.28], [14.81, -42.45], width=4, line_types=[n, c], priority=0,
                                  speed_limit=15))
# 南方向
     # 进口道
        net.add_lane("o0", "ir0", StraightLane([16.7, 10.33], [16.7, 0.1], line_types=[c, c],
                                               width=4, priority=0, speed_limit=15))
     # 连接段
     #    net.add_lane("ir0", "il2",
     #                 StraightLane([16.7, 0.33], [14.81, -32.28], width=4, line_types=[n, n], priority=0,
     #                              speed_limit=30))
        # 右转车道,连接南出口道
        net.add_lane("ir0", "il3a",
                     CircularLane([29.9, 0.8], 13, np.radians(180), np.radians(275), width=3.7,
                                  line_types=[n, c], priority=0, speed_limit=15))
        # 左转车道,连接西出口道
        net.add_lane("ir0", "il1",
                     CircularLane([-2, 0], 18.5, np.radians(360), np.radians(270), width=7,clockwise=False,
                                  line_types=[n, n], priority=0, speed_limit=15))
     # 右侧出口道
        net.add_lane("il3", "o3",
                     StraightLane([31.14, -14.9], [51.14, -14.9], width=3, line_types=[c, s], priority=0,
                                  speed_limit=15))
        net.add_lane("il3a", "o3",
                     StraightLane([31.14, -11.9], [51.14, -11.9], width=3, line_types=[n, c], priority=0,
                                  speed_limit=15))
# 北方向
    # 进口道
        net.add_lane("o2", "ir2", StraightLane([11, -42.28], [11, -32.1], line_types=[n, c],
                                               width=3.6, priority=0, speed_limit=15))
    # 连接段
        net.add_lane("ir2", "il0",
                     StraightLane([11, -32.28], [12.95, 0.33], width=3.5, line_types=[n, n], priority=0,
                                  speed_limit=15))
        # 右转车道,连接西出口道
        net.add_lane("ir2", "il1a",
                     CircularLane([-0.55, -31.55], 11.671, np.radians(-5), np.radians(95), width=3.5,
                                  line_types=[n, c], priority=0, speed_limit=15))
    # 右侧出口道
        net.add_lane("il1", "o1",
                     StraightLane([-1.63, -17.2], [-30, -17.3], width=3, line_types=[n, n], priority=0,
                                  speed_limit=15))
        net.add_lane("il1a", "o1",
                     StraightLane([-1.63, -20.3], [-30, -20.3], width=3, line_types=[s, c], priority=0,
                                  speed_limit=15))

        road = RegulatedRoad(network=net, np_random=self.np_random, record_history=self.config["show_trajectories"])
        self.road = road

    def _make_vehicles(self, n_vehicles: int = 10) -> None:

        # Configure vehicles
        vehicle_type = utils.class_from_path(self.config["other_vehicles_type"])
        vehicle_type.DISTANCE_WANTED = 7  # Low jam distance
        vehicle_type.COMFORT_ACC_MAX = 6
        vehicle_type.COMFORT_ACC_MIN = -6

        # 两车交互初始位置组合
        # ego_longi: 主车在西进口道起点的纵向初始位置(m)，均值5m，标准差2m，clip防越界
        # ego_speed: 主车初始速度(m/s)，约36km/h，符合交叉口进口道行驶速度
        # obj_longi: 对向直行车在东进口道起点的纵向初始位置(m)
        # obj_speed: 对向直行车初始速度(m/s)，约40km/h，模拟正常直行速度
        #两车交互初始位置组合
        ego_longi = np.clip(5 + 2 * self.np_random.normal(), 1, 15)
        ego_speed = np.clip(8 + 5 * self.np_random.normal(), 0, 30)
        # print(ego_longi, ego_speed)
        obj_longi = np.clip(2 + 2 * self.np_random.normal(), 0, 15)
        obj_speed = np.clip(6 + 5 * self.np_random.normal(), 0, 30)
        # 主车固定为：西进口道 -> 左转 -> 北出口道
        ego_lane_index = ("o1", "ir1", 0)
        ego_target = "o2"

        # 仅保留对向直行背景车：东进口道 -> 西出口道
        self._spawn_vehicle(
            obj_longi,
            obj_speed,
            spawn_probability=1,
            position_deviation=0.1,
            speed_deviation=0,
            lane_index=("o3", "ir3", 0),
            dest_index="o1"
        )

        # Controlled vehicles
        self.controlled_vehicles = []
        for ego_id in range(0, self.config["controlled_vehicles"]):
            ego_lane = self.road.network.get_lane(ego_lane_index)
            ego_vehicle = self.action_type.vehicle_class(
                             self.road,
                             ego_lane.position(ego_longi, 0.1),
                             speed=ego_speed,
                             heading=ego_lane.heading_at(0))
            try:
                ego_vehicle.plan_route_to(ego_target)
                ego_vehicle.speed_index = ego_vehicle.speed_to_index(ego_lane.speed_limit)
                ego_vehicle.target_speed = ego_vehicle.index_to_speed(ego_vehicle.speed_index)
            except AttributeError:
                pass

            self.road.vehicles.append(ego_vehicle)
            self.controlled_vehicles.append(ego_vehicle)
            for v in self.road.vehicles:  # Prevent early collisions
                if v is not ego_vehicle and np.linalg.norm(v.position - ego_vehicle.position) < 3:
                    self.road.vehicles.remove(v)

    def _spawn_vehicle(self,
                       longitudinal: float = 0,
                       speed: float = 5,
                       position_deviation: float = 1.,
                       speed_deviation: float = 1.,
                       spawn_probability: float = 0.6,
                       lane_index: str = ("o3", "ir3", 0),
                       dest_index: str = "o1",
                       go_straight: bool = False) -> None:
        # if self.np_random.rand() > spawn_probability:
        #     return

        vehicle_type = utils.class_from_path(self.config["other_vehicles_type"])
        vehicle = vehicle_type.make_on_lane(self.road, lane_index,
                                            longitudinal=longitudinal,
                                            speed=speed)
        for v in self.road.vehicles:
            if np.linalg.norm(v.position - vehicle.position) < 5:
                return
        vehicle.plan_route_to(dest_index)
        vehicle.randomize_behavior()
        self.road.vehicles.append(vehicle)
        return vehicle

    def _clear_vehicles(self) -> None:
        is_leaving = lambda vehicle: "il" in vehicle.lane_index[0] and "o" in vehicle.lane_index[1] \
                                     and vehicle.lane.local_coordinates(vehicle.position)[0] \
                                     >= vehicle.lane.length - 0.5 * vehicle.LENGTH
        self.road.vehicles = [vehicle for vehicle in self.road.vehicles if
                              vehicle in self.controlled_vehicles or not (is_leaving(vehicle) or vehicle.route is None)]

    def has_arrived(self, vehicle: Vehicle, exit_distance: float = 5) -> bool:
        return "il" in vehicle.lane_index[0] \
               and vehicle.lane_index[1] == self.config["destination"] \
               and vehicle.lane.local_coordinates(vehicle.position)[0] >= exit_distance

    def _cost(self, action: int) -> float:
        """The constraint signal is the occurrence of collisions."""
        return float(self.vehicle.crashed)


class MultiAgentIntersectionEnv(IntersectionEnv):
    @classmethod
    def default_config(cls) -> dict:
        config = super().default_config()
        config.update({
            "action": {
                 "type": "MultiAgentAction",
                 "action_config": {
                     "type": "DiscreteMetaAction",
                     "lateral": False,
                     "longitudinal": True
                 }
            },
            "observation": {
                "type": "MultiAgentObservation",
                "observation_config": {
                    "type": "Kinematics"
                }
            },
            "controlled_vehicles": 2
        })
        return config


TupleMultiAgentIntersectionEnv = MultiAgentWrapper(MultiAgentIntersectionEnv)


register(
    id='intersection-v2',
    entry_point='intersection_env1:IntersectionEnv',
)

# register(
#     id='intersection-multi-agent-v0',
#     entry_point='highway_env.envs:MultiAgentIntersectionEnv',
# )

# register(
#     id='intersection-multi-agent-v1',
#     entry_point='highway_env.envs:TupleMultiAgentIntersectionEnv',
# )
