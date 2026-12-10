import numpy as np

from residual_rl.carla_env import LBCResidualEnv

env = LBCResidualEnv(
    visual_features=True,
    structured_actions=True,
    junction_route_tracking=True,
    lane_reward_weight=1.0,
    invasion_penalty=10.0,
    lateral_lane_reward=True,
    routes=[(180, 190)],
)

try:
    obs, info = env.reset(
        seed=42,
        options={"route": (180, 190)}
    )

    print("\n========== V5 SMOKE TEST ==========")
    print("Observation shape:", obs.shape)
    print("Action shape:", env.action_space.shape)

    action = np.zeros(
        env.action_space.shape,
        dtype=np.float32
    )

    for step in range(100):

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        if step % 5 == 0 or terminated or truncated:
            print(
                f"Step={step + 1:3d} | "
                f"CTE={info['cross_track']:.3f} | "
                f"Lateral={info['lateral_error']:.3f} | "
                f"Heading={info['heading_error']:.3f} | "
                f"Lane reward={info['reward_terms']['lane']:.3f} | "
                f"Junction active={env._junction_tracking_active} | "
                f"Reward={reward:.3f}"
            )

        if terminated or truncated:
            print("Episode ended:", info)
            break

    print("\nV5 smoke test completed.")

finally:
    env.close()
