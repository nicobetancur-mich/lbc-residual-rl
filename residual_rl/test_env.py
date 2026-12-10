import argparse
import numpy as np

from residual_rl.carla_env import LBCResidualEnv

parser = argparse.ArgumentParser()
parser.add_argument("--random", action="store_true")
parser.add_argument("--start", type=int, default=220)
parser.add_argument("--target", type=int, default=216)
parser.add_argument("--steps", type=int, default=500)
args = parser.parse_args()

env = LBCResidualEnv(max_steps=args.steps)

try:
    obs, info = env.reset(
        seed=42,
        options={
            "route": (args.start, args.target)
        }
    )

    print("Initial observation:", obs)
    print("Observation shape:", obs.shape)
    print("Action shape:", env.action_space.shape)
    print("Route:", info["route"])

    episode_reward = 0.0

    for t in range(args.steps):

        if args.random:
            action = env.action_space.sample()
        else:
            action = np.zeros(10, dtype=np.float32)

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        episode_reward += reward

        if t % 20 == 0 or terminated or truncated:
            print(
                f"Step={t+1:4d} | "
                f"Speed={info['speed']:.2f} | "
                f"Goal={info['distance_to_goal']:.2f} | "
                f"CTE={info['cross_track']:.2f} | "
                f"Reward={reward:.3f}"
            )

        if terminated or truncated:
            print("\nEpisode finished.")
            print("Terminated:", terminated)
            print("Truncated:", truncated)
            print("Success:", info["success"])
            print("Collision:", info["collision"])
            print("Rollover:", info["rollover"])
            print("Stuck:", info["stuck"])
            print("Total reward:", episode_reward)
            break

finally:
    env.close()
