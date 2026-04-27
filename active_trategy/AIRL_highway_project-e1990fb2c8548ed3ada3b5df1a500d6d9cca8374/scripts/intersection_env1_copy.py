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
            "initial_vehicle_count": 2,
            "spawn_probability": 0.6,
            "screen_width": 1000,
            "screen_height": 1000,
            "centering_position": [0.5, 0.6],
            "scaling": 7.5 * 1.8,
            "collision_reward": -30,
            "high_speed_reward":   3,
            "arrived_reward": 50,
            "wrong_lane_reward": -5,
            # TTC 交互塑形参数（冲突点附近让行/通过）
            "conflict_point": [8.0, -17.9],
            "ttc_safe_gap": 3.0,           # [s] 期望最小时间间隔
            "ttc_horizon": 6.0,            # [s] 仅在该时间窗内考虑冲突互动
            "ttc_dist_threshold": 35.0,    # [m] 仅考虑冲突点附近车辆
            "ttc_risk_weight": 3.0,        # TTC 过小惩罚权重
            "ttc_action_weight": 1.5,      # 动作匹配奖励权重（该让行就减速、该通过就加速）
            # 冲突区外速度恢复奖励（threat≈0 且在目标路线时生效）
            "recovery_speed_target": 8.0,  # [m/s] 冲突后期望巡航速度
            "recovery_speed_weight": 1.2,  # 奖励权重
            "recovery_threat_eps": 1e-3,  # |threat| 小于该阈值视为冲突结束
            # 防止慢行刷分：时间惩罚 + 进度增量奖励 + 冲突区外低速惩罚 + 超时惩罚
            "time_penalty": 0.05,
            "progress_reward_weight": 2.0,
            "timeout_penalty": -5.0,
            "reward_speed_range": [5.0, 13.0],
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

        # 定义车道索引到导航奖励的映射,西转北
        lane_index_to_navi = {
            ('o1', 'ir1', 0): lambda d, length: d / length,
            ('ir1', 'il2', 0): lambda d, length: 1 + d / length,
            ('il2', 'o2', 0): lambda d, length: 2 + d / length,
        }
        # 获取对应的导航奖励(先根据字典的key获取value，即lambda函数，再输入当前位置和总长度计算奖励
        return lane_index_to_navi.get(vehicle.lane_index, lambda d, length: 0)(ego_d, vehicle.lane.length)
    
    def _threat_penalty(self, vehicle: Vehicle, action: np.ndarray) -> float:
        """
        基于冲突点 TTC 的交互塑形：
        - TTC 差过小 => 风险惩罚
        - 对方更近（对方更可能先到）=> 鼓励减速让行
        - 对方更远（ego 更可能先到）=> 鼓励适度加速通过
        """
        penalty = 0.0
        conflict_point = np.array(self.config["conflict_point"], dtype=np.float32)
        safe_gap = float(self.config["ttc_safe_gap"])
        horizon = float(self.config["ttc_horizon"])
        dist_threshold = float(self.config["ttc_dist_threshold"])
        risk_w = float(self.config["ttc_risk_weight"])
        action_w = float(self.config["ttc_action_weight"])

        # 连续动作下，默认 action[0] 为纵向控制命令（近似加速度指令）
        action_arr = np.asarray(action, dtype=np.float32).reshape(-1)
        long_cmd = float(action_arr[0]) if action_arr.size > 0 else 0.0
        long_cmd = float(np.clip(long_cmd, -1.0, 1.0))

        # 计算 ego 到冲突点 TTC
        ego_dist = np.linalg.norm(vehicle.position - conflict_point)

        ego_rel_pos = conflict_point - vehicle.position
        ego_approaching = np.dot(ego_rel_pos, vehicle.velocity) > 0

        if (not ego_approaching) or vehicle.speed < 1e-1:
            return 0.0

        ego_ttc = ego_dist / (vehicle.speed + 1e-6)
        if ego_ttc > horizon or ego_dist > dist_threshold:
            return 0.0

        # 找到最有冲突风险的对向车（TTC 最接近）
        best_other_ttc = None
        best_ttc_gap = None

        for other in self.road.vehicles:
            if other is vehicle:
                continue

            other_dist = np.linalg.norm(other.position - conflict_point)
            if other_dist > dist_threshold:
                continue

            other_rel_pos = conflict_point - other.position
            other_approaching = np.dot(other_rel_pos, other.velocity) > 0

            if not other_approaching or other.speed < 1e-1:
                continue

            other_ttc = other_dist / (other.speed + 1e-6)
            if other_ttc > horizon:
                continue

            ttc_gap = abs(ego_ttc - other_ttc)
            if best_ttc_gap is None or ttc_gap < best_ttc_gap:
                best_ttc_gap = ttc_gap
                best_other_ttc = other_ttc

        if best_other_ttc is None:
            return 0.0

        # TTC 差：>0 表示 ego 更晚到（对方更近），<0 表示 ego 更早到（对方更远）
        ttc_delta = ego_ttc - best_other_ttc

        # 1) 风险惩罚：|ttc_delta| 越小越危险
        risk_ratio = np.clip((safe_gap - abs(ttc_delta)) / safe_gap, 0.0, 1.0)
        penalty += -risk_w * float(risk_ratio)

        # 2) 决策动作塑形：
        # 对方更近 -> 期望减速(-1)；对方更远 -> 期望加速(+1)
        desired_long_cmd = -1.0 if ttc_delta >= 0 else 1.0
        cmd_alignment = 1.0 - abs(long_cmd - desired_long_cmd)  # [-1, 1]
        penalty += action_w * float(cmd_alignment)

        return penalty

    def _speed_recovery_reward(self, vehicle: Vehicle, threat_penalty: float, valid_lanes: set) -> float:
        """
        冲突区外恢复速度奖励：
        - 仅当 threat_penalty≈0（冲突塑形不再生效）
        - 且 ego 仍在目标路线车道上
        - 速度越接近 recovery_speed_target，奖励越高
        """
        if abs(threat_penalty) > float(self.config["recovery_threat_eps"]):
            return 0.0
        if vehicle.lane_index not in valid_lanes:
            return 0.0
        if vehicle.position[0] < self.config["conflict_point"][0]:  # 只有通过冲突点后才考虑恢复奖励
            return 0.0

        target_speed = float(self.config["recovery_speed_target"])
        weight = float(self.config["recovery_speed_weight"])
        speed_error = abs(float(vehicle.speed) - target_speed)
        match_score = np.clip(1.0 - speed_error / max(target_speed, 1e-6), 0.0, 1.0)
        return weight * float(match_score)

    def _agent_reward(self, action: np.ndarray, vehicle: Vehicle) -> float:
        # 将车辆速度映射到指定的速度范围内，得到一个标准化的速度值 scaled_speed
        scaled_speed = utils.lmap(vehicle.speed, self.config["reward_speed_range"], [0, 1])
        ang_off = abs(vehicle.lane_offset[2])

        # 获取对应的导航奖励
        # 检查主车是否偏离预定路线车道
        valid_lanes = {('o1', 'ir1', 0), ('ir1', 'il2', 0), ('il2', 'o2', 0)}
        wrong_lane = vehicle.lane_index not in valid_lanes

        navi = self._navi_reward(vehicle)  # 3
        ang = 1 / (1 + 10 * ang_off ** 2)  # 1
        speed = self.config["high_speed_reward"] * np.clip(scaled_speed, 0, 1) # 1.5
        crash = self.config["collision_reward"] * vehicle.crashed  # -10
        lane_penalty = self.config["wrong_lane_reward"] * wrong_lane  # -5
        # TTC 交互塑形（让行/通过）
        threat_penalty = self._threat_penalty(vehicle, action)
        recovery_speed_bonus = self._speed_recovery_reward(vehicle, threat_penalty, valid_lanes)

        # 每步时间惩罚，抑制“慢行刷累计奖励”
        time_penalty = -float(self.config["time_penalty"])

        # 进度增量奖励：只奖励前进增量，不奖励原地耗时
        curr_progress = float(navi)
        vid = id(vehicle)
        prev_progress = self._prev_progress.get(vid, curr_progress)
        progress_delta = curr_progress - prev_progress
        self._prev_progress[vid] = curr_progress
        progress_bonus = float(self.config["progress_reward_weight"]) * max(0.0, progress_delta)

        reward = (
            crash + speed + ang + navi + lane_penalty
            + threat_penalty + recovery_speed_bonus
            + time_penalty + progress_bonus
        )

        # 如果车辆已经到达目的地，则将到达奖励 self.config["arrived_reward"] 赋值给总奖励
        reward = self.config["arrived_reward"] if self.has_arrived(vehicle) else reward
        if self.config["normalize_reward"]:
            reward = utils.lmap(reward, [self.config["collision_reward"], self.config["arrived_reward"]], [0, 1])
        reward = 0 if not vehicle.on_road else reward

        return reward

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
        valid_lanes = {('o1', 'ir1', 0), ('ir1', 'il2', 0), ('il2', 'o2', 0)}
        threat_penalty = float(self._threat_penalty(self.vehicle, action))
        recovery_speed_bonus = float(self._speed_recovery_reward(self.vehicle, threat_penalty, valid_lanes))

        info["agents_rewards"] = tuple(self._agent_reward(action, vehicle) for vehicle in self.controlled_vehicles)
        info["agents_dones"] = tuple(self._agent_is_terminal(vehicle) for vehicle in self.controlled_vehicles)
        info["threat_penalty"] = threat_penalty
        info["recovery_speed_bonus"] = recovery_speed_bonus
        info["time_penalty"] = -float(self.config["time_penalty"])
        info["progress_now"] = float(self._navi_reward(self.vehicle))
        info["timeout_penalty"] = 0.0
        info["crashed"] = self.vehicle.crashed   
        info["is_success"] = self.has_arrived(self.vehicle) 
        return info

    def _reset(self) -> None:
        self.steps = 0  # 显式清零全局步数，在所有初始化前
        self._prev_progress = {}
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
        obj_speed = np.clip(10 + 5 * self.np_random.normal(), 0, 30)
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
