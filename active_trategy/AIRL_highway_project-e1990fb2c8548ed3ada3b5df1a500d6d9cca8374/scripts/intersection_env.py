from typing import Dict, Tuple

from gym.envs.registration import register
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
                # "type": "DiscreteMetaAction",
                "type": "ContinuousAction",
                "longitudinal": True,
                "lateral": True,
                # "target_speeds": [0, 4.5, 9],
                "steering_range": [-np.pi / 4, np.pi / 4],
                "dynamical": False
            },
            "duration": 20,  # [s]
            "destination": "o2",
            "controlled_vehicles": 1,
            "initial_vehicle_count": 20,
            "spawn_probability": 0.6,
            "screen_width": 1000,
            "screen_height": 1000,
            "centering_position": [0.5, 0.6],
            "scaling": 7.5 * 1.8,
            "collision_reward": -3,
            "high_speed_reward": 1.5,
            "arrived_reward": 10,
            "reward_speed_range": [1.0, 9.0],
            "normalize_reward": False,
            "offroad_terminal": True,
            "real_time_rendering": True
        })
        return config

    def _reward(self, action: int) -> float:
        # Cooperative multi-agent reward
        return sum(self._agent_reward(action, vehicle) for vehicle in self.controlled_vehicles) \
               / len(self.controlled_vehicles)

    def _navi_reward(self, vehicle: Vehicle):
        '''计算连续动作空间中的车辆导航奖励
                north 2
         west 1         east 3
                south 0
        '''
        # 获取车辆 frenet 纵向位置
        ego_d = vehicle.lane.local_coordinates(vehicle.position)[0]

        # 定义车道索引到导航奖励的映射,南转西
        lane_index_to_navi = {
            ('o0', 'ir0', 0): lambda d, length: d / length,
            ('ir0', 'il1', 0): lambda d, length: 1 + d / length,
            ('il1', 'o1', 0): lambda d, length: 2 + d / length,
            ('ir0', 'il2', 0): lambda d, length: 1,
        }
        # 获取对应的导航奖励(先根据字典的key获取value，即lambda函数，再输入当前位置和总长度计算奖励
        return lane_index_to_navi.get(vehicle.lane_index, lambda d, length: 0)(ego_d, vehicle.lane.length)

    def _agent_reward(self, action: int, vehicle: Vehicle) -> float:
        # 将车辆速度映射到指定的速度范围内，得到一个标准化的速度值 scaled_speed
        scaled_speed = utils.lmap(self.vehicle.speed, self.config["reward_speed_range"], [0, 1])
        ang_off = abs(vehicle.lane_offset[2])

        # 获取对应的导航奖励
        navi = self._navi_reward(vehicle)  # 3
        ang = 1 / (1 + 10 * ang_off ** 2)  # 1
        speed = self.config["high_speed_reward"] * np.clip(scaled_speed, 0, 1) # 1.5
        crash = self.config["collision_reward"] * vehicle.crashed  # -3
        reward = crash + speed + ang + navi

        # 如果车辆已经到达目的地，则将到达奖励 self.config["arrived_reward"] 赋值给总奖励
        reward = self.config["arrived_reward"] if self.has_arrived(vehicle) else reward
        if self.config["normalize_reward"]:
            reward = utils.lmap(reward, [self.config["collision_reward"], self.config["arrived_reward"]], [0, 1])
        reward = 0 if not vehicle.on_road else reward

        return reward

    def _is_terminal(self) -> bool:
        '''
        决定强化学习过程中的状态终止
        目前按照s2n设置判断条件
        '''
        arr =False
        for vehicle in self.road.vehicles:
            if self.has_arrived(vehicle):
                arr = True

        return  arr \
                or self.steps >= self.config["duration"] * self.config["policy_frequency"] \
                or (self.config["offroad_terminal"] and not self.vehicle.on_road)\
                or self.vehicle.speed < 0 \
                or any(vehicle.crashed for vehicle in self.controlled_vehicles) \
                or (self.vehicle.lane_index != ('o0', 'ir0', 0)) and (self.vehicle.lane_index != ('ir0', 'il1', 0)) and (
                self.vehicle.lane_index != ('il1', 'o1', 0)) \

    def _agent_is_terminal(self, vehicle: Vehicle) -> bool:
        """The episode is over when a collision occurs or when the access ramp has been passed."""
        # print(self.has_arrived(vehicle))
        return vehicle.crashed \
            or self.steps >= self.config["duration"] * self.config["policy_frequency"] \
            or self.has_arrived(vehicle, 1) \
            or (self.config["offroad_terminal"] and not self.vehicle.on_road)
    #车道边界终止条件

    def _info(self, obs: np.ndarray, action: int) -> dict:
        info = super()._info(obs, action)
        info["agents_rewards"] = tuple(self._agent_reward(action, vehicle) for vehicle in self.controlled_vehicles)
        info["agents_dones"] = tuple(self._agent_is_terminal(vehicle) for vehicle in self.controlled_vehicles)
        return info

    def _reset(self) -> None:
        self._make_road()
        self._make_vehicles(self.config["initial_vehicle_count"])

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        obs, reward, done, info = super().step(action)
        self._clear_vehicles()
        # self._spawn_vehicle(spawn_probability=self.config["spawn_probability"])
        return obs, reward, done, info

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
        net.add_lane("o1", "ir1", StraightLane([-21.63, -14.3], [-1.63, -14.3], line_types=[c, s],
                                               width=3, priority=0, speed_limit=30))
        net.add_lane("o1a", "ir1a", StraightLane([-21.63, -11.3], [-1.63, -11.3], width=3,
                                                line_types=[n, c], priority=0, speed_limit=30))
    # 连接段
    #     # 2条直行车道
    #     net.add_lane("ir1", "il3",
    #                  StraightLane([-1.63, -14.3], [31.14, -14.9], width=3, line_types=[n, n], priority=0,
    #                               speed_limit=30))
        net.add_lane("ir1a", "il3a",
                     StraightLane([-1.63, -11.3], [31.14, -11.9], width=3, line_types=[n, n], priority=0,
                                  speed_limit=30))
        # 右转车道,连接南出口道
        net.add_lane("ir1a", "il0",
                     CircularLane([-1.3, 2.7], 14.1, np.radians(265), np.radians(350), width=3,
                                  line_types=[n, c], priority=0, speed_limit=30))
        # 左转车道,连接北出口道
        net.add_lane("ir1", "il2",
                     CircularLane([-2, -31], 17, np.radians(95), np.radians(-5), width=5,clockwise=False,
                                  line_types=[n, n], priority=0, speed_limit=30))
    # 右侧出口道
        net.add_lane("il0", "o0",
                     StraightLane([12.95, 0.33], [12.95, 10.5], width=3.5,line_types=[n, c], priority=0,
                                  speed_limit=30))
# 东方向
    # 进口道
        net.add_lane("o3", "ir3", StraightLane([51.14, -17.9], [31.14, -17.9], line_types=[n, n],
                                               width=3, priority=0, speed_limit=30))
        net.add_lane("o3a", "ir3a", StraightLane([51.14, -20.9], [31.14, -20.9], width=3,
                                                 line_types=[s, c], priority=0, speed_limit=30))
    # 连接段
        # 2条直行车道
        # net.add_lane("ir3", "il1",
        #              StraightLane([31.14, -17.9], [-1.63, -17.3], width=3, line_types=[n, n], priority=0,
        #                           speed_limit=30))
        net.add_lane("ir3a", "il1a",
                     StraightLane([31.14, -20.9], [-1.63, -20.3], width=3, line_types=[n, n], priority=0,
                                  speed_limit=30))
        # 右转车道,连接北出口道
        net.add_lane("ir3a", "il2",
                     CircularLane([29.65, -35.5], 15, np.radians(85), np.radians(170), width=3.7,
                                  line_types=[n, c], priority=0, speed_limit=30))
    # 右侧出口道
        net.add_lane("il2", "o2",
                     StraightLane([14.81, -32.28], [14.81, -42.45], width=4, line_types=[n, c], priority=0,
                                  speed_limit=30))
# 南方向
     # 进口道
        net.add_lane("o0", "ir0", StraightLane([16.7, 10.33], [16.7, 0.1], line_types=[c, c],
                                               width=4, priority=0, speed_limit=30))
     # 连接段
     #    net.add_lane("ir0", "il2",
     #                 StraightLane([16.7, 0.33], [14.81, -32.28], width=4, line_types=[n, n], priority=0,
     #                              speed_limit=30))
        # 右转车道,连接南出口道
        net.add_lane("ir0", "il3a",
                     CircularLane([29.9, 0.8], 13, np.radians(180), np.radians(275), width=3.7,
                                  line_types=[n, c], priority=0, speed_limit=30))
        # 左转车道,连接西出口道
        net.add_lane("ir0", "il1",
                     CircularLane([-2, 0], 18.5, np.radians(360), np.radians(270), width=7,clockwise=False,
                                  line_types=[n, n], priority=0, speed_limit=30))
     # 右侧出口道
        net.add_lane("il3", "o3",
                     StraightLane([31.14, -14.9], [51.14, -14.9], width=3, line_types=[c, s], priority=0,
                                  speed_limit=30))
        net.add_lane("il3a", "o3",
                     StraightLane([31.14, -11.9], [51.14, -11.9], width=3, line_types=[n, c], priority=0,
                                  speed_limit=30))
# 北方向
    # 进口道
        net.add_lane("o2", "ir2", StraightLane([11, -42.28], [11, -32.1], line_types=[n, c],
                                               width=3.6, priority=0, speed_limit=30))
    # 连接段
        net.add_lane("ir2", "il0",
                     StraightLane([11, -32.28], [12.95, 0.33], width=3.5, line_types=[n, n], priority=0,
                                  speed_limit=30))
        # 右转车道,连接西出口道
        net.add_lane("ir2", "il1a",
                     CircularLane([-0.55, -31.55], 11.671, np.radians(-5), np.radians(95), width=3.5,
                                  line_types=[n, c], priority=0, speed_limit=30))
    # 右侧出口道
        net.add_lane("il1", "o1",
                     StraightLane([-1.63, -17.2], [-21.63, -17.3], width=3, line_types=[n, n], priority=0,
                                  speed_limit=30))
        net.add_lane("il1a", "o1",
                     StraightLane([-1.63, -20.3], [-21.63, -20.3], width=3, line_types=[s, c], priority=0,
                                  speed_limit=30))

        road = RegulatedRoad(network=net, np_random=self.np_random, record_history=self.config["show_trajectories"])
        self.road = road

    def _make_vehicles(self, n_vehicles: int = 10) -> None:

        # Configure vehicles
        vehicle_type = utils.class_from_path(self.config["other_vehicles_type"])
        vehicle_type.DISTANCE_WANTED = 7  # Low jam distance
        vehicle_type.COMFORT_ACC_MAX = 6
        vehicle_type.COMFORT_ACC_MIN = -6

        #两车交互初始位置组合
        ego_longi = 2 + 3 * self.np_random.randn()
        ego_speed = 20 + 5 * self.np_random.randn()
        # print(ego_longi, ego_speed)
        obj_longi = 2 + 2 * self.np_random.randn()
        obj_speed = 8 + 5 * self.np_random.randn()
        #选择主车进入的交叉口
        mode = 's2n'
        # mode = 'w2e'
        if mode == 'w2e':
            ego_lane = ("o1", "ir1", 0)
            ego_target = "o2"
            #东侧直行车
            self._spawn_vehicle(8, 10, spawn_probability=1, go_straight=True, position_deviation=0.1,
                                speed_deviation=0, lane_index=("o3", "ir3", 0))
            #西侧直行车
            self._spawn_vehicle(5, lane_index=("ir1a", "il3a", 0), dest_index="o3", speed=12)#纵向最小为5
            # 由东侧进口道直行
            self._spawn_vehicle(25, lane_index=("ir3a", "il1a", 0), dest_index="o1", speed=8)
            #西出口道直行
            self._spawn_vehicle(3, lane_index=("il1", "o1", 0), dest_index="o1", speed=8)
            #西出口道右转
            self._spawn_vehicle(7, lane_index=("o1a", "ir1a", 0), dest_index="o0", speed=12)
            self._spawn_vehicle(11, lane_index=("ir1a", "il0", 0), dest_index="o0", speed=9)

            for t in range(3):
                #由东侧进口道右转到北
                self._spawn_vehicle([1, 5, 14][t], lane_index=("o3a", "ir3a", 0), dest_index="o2", speed=15)
        else:
            ego_lane = ("o0", "ir0", 0)
            ego_target = "o1"
            # #北侧直行车
            self._spawn_vehicle(obj_longi, obj_speed, spawn_probability=1, dest_index="o0", position_deviation=0.1,
                                speed_deviation=0, lane_index=("o2", "ir2", 0))
            #西出口道右转
            self._spawn_vehicle(7, lane_index=("o1a", "ir1a", 0), dest_index="o0", speed=12)
            self._spawn_vehicle(11, lane_index=("ir1a", "il0", 0), dest_index="o0", speed=9)
            for t in range(3):
                #由东侧进口道右转到北
                self._spawn_vehicle([1, 5, 14][t], lane_index=("o3a", "ir3a", 0), dest_index="o2", speed=15)

        # Controlled vehicles
        self.controlled_vehicles = []
        for ego_id in range(0, self.config["controlled_vehicles"]):
            ego_lane = self.road.network.get_lane(ego_lane)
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
                       lane_index: str = ("o3a", "ir3a", 0),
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
               and "o" in vehicle.lane_index[1] \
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
    id='intersection-v0',
    entry_point='highway_env.envs:IntersectionEnv',
)

register(
    id='intersection-multi-agent-v0',
    entry_point='highway_env.envs:MultiAgentIntersectionEnv',
)

register(
    id='intersection-multi-agent-v1',
    entry_point='highway_env.envs:TupleMultiAgentIntersectionEnv',
)
