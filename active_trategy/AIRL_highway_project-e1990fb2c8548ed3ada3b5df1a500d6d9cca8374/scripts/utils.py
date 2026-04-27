from stable_baselines3.common.callbacks import BaseCallback
from collections import deque
import numpy as np

# 回调函数：计算并记录最近10个episode的平均长度和奖励
class RollingMeanCallback(BaseCallback):
    def __init__(self, window_size=10, verbose=0):
        super().__init__(verbose)
        self.window_size = window_size
        self.ep_lens = deque(maxlen=window_size)
        self.ep_rews = deque(maxlen=window_size)

    def _on_step(self) -> bool:
        # 从 infos 里读取每个 episode 结束时的数据
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.ep_lens.append(info["episode"]["l"])
                self.ep_rews.append(info["episode"]["r"])

                if len(self.ep_lens) == self.window_size:
                    self.logger.record("rollout/ep_len_mean_10", np.mean(self.ep_lens))
                    self.logger.record("rollout/ep_rew_mean_10", np.mean(self.ep_rews))
        return True