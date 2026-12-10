"""Phase II reward adapter; original environment and checkpoints untouched."""
import math
import numpy as np
from residual_rl.carla_env import LBCResidualEnv


def route_lane_penalty(geometry, weight):
    error = float(geometry['route_cte'])
    if geometry['route_segment_index'] < 0 or not math.isfinite(error) or error < 0:
        raise RuntimeError(f'Invalid route projection: {geometry}')
    return -weight * min(error, 5.0)


class Phase2Env(LBCResidualEnv):
    def __init__(self, *, full_route_reward=False, **kwargs):
        self.full_route_reward = full_route_reward
        super().__init__(**kwargs)

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        xy = np.asarray(self._route_xy)
        if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2 or not np.isfinite(xy).all():
            raise RuntimeError(f'Invalid route geometry: {self.route}')
        if not np.any(np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-5):
            raise RuntimeError(f'Degenerate route: {self.route}')
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        # Validate projections for every arm, not just the full-route arms.
        new_lane = route_lane_penalty(info, self.lane_reward_weight)
        info['original_lateral_error'] = info['lateral_error']
        info['full_route_reward'] = self.full_route_reward
        if self.full_route_reward:
            info['lateral_error'] = float(info['route_cte'])
            info['reward_terms']['lane'] = new_lane
            reward = float(sum(info['reward_terms'].values()))
        return obs, reward, terminated, truncated, info
