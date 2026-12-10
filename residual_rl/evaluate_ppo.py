import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from residual_rl.carla_env import (
    LBCResidualEnv,
    TRAIN_ROUTES,
)


DIAGNOSTIC_ROUTES = [
    (220, 216),
    (217, 72),
    (249, 253),
    (214, 207),
    (110, 53),
    (13, 239),
]


def evaluate_episode(env, model, route):

    obs, info = env.reset(
        seed=42,
        options={"route": route},
    )

    episode_reward = 0.0
    residuals = []
    cross_track_errors = []
    speeds = []

    steps = 0
    start_time = time.time()

    while True:

        if model is None:
            action = np.zeros(
                env.action_space.shape,
                dtype=np.float32,
            )
        else:
            action, _ = model.predict(
                obs,
                deterministic=True,
            )

        if env.structured_actions:
            from residual_rl.structured_actions import (
                structured_residual,
            )

            residual = structured_residual(
                env.targets,
                action,
            )
        else:
            residual = (
                action.reshape(5, 2)
                * env.residual_scale
            )

        residuals.append(
            np.abs(residual).mean()
        )

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        episode_reward += reward
        steps += 1

        cross_track_errors.append(
            info["cross_track"]
        )

        speeds.append(info["speed"])

        if terminated or truncated:
            break

    return {
        "start": route[0],
        "target": route[1],
        "success": info["success"],
        "collision": info["collision"],
        "rollover": info["rollover"],
        "stuck": info["stuck"],
        "timeout": info["timeout"],
        "truncated": truncated,
        "steps": steps,
        "reward": episode_reward,
        "mean_cte": np.mean(cross_track_errors),
        "mean_speed": np.mean(speeds),
        "mean_abs_residual": np.mean(residuals),
        "wall_time": time.time() - start_time,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--models",
        nargs="+",
        default=["baseline", "final"],
    )

    parser.add_argument(
        "--all-routes",
        action="store_true",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=2000,
    )

    parser.add_argument(
        "--root",
        default="runs/ppo_residual_town01",
    )

    args = parser.parse_args()

    root = Path(args.root)

    output = root / "evaluation"
    output.mkdir(parents=True, exist_ok=True)

    routes = (
        TRAIN_ROUTES
        if args.all_routes
        else DIAGNOSTIC_ROUTES
    )

    reference_model = PPO.load(
        root / "final_model.zip",
        device="cpu",
    )

    visual_features = (
        reference_model.observation_space.shape == (3087,)
    )

    structured_actions = (
        reference_model.action_space.shape == (3,)
    )

    print("Visual features:", visual_features)
    print("Structured actions:", structured_actions)
    print("Policy observation shape:",
          reference_model.observation_space.shape)
    print("Action shape:",
          reference_model.action_space.shape)

    del reference_model

    env = LBCResidualEnv(
        port=args.port,
        visual_features=visual_features,
        structured_actions=structured_actions,
    )

    results = []

    try:

        for name in args.models:

            if name == "baseline":

                model = None

            elif name == "final":

                model = PPO.load(
                    root / "final_model.zip",
                    device="cpu",
                )

            else:

                model = PPO.load(
                    root / "checkpoints"
                    / f"ppo_residual_{name}_steps.zip",
                    device="cpu",
                )

            print(f"\n{'=' * 60}")
            print(f"EVALUATING: {name}")
            print(f"{'=' * 60}")

            model_results = []

            for route in routes:

                result = evaluate_episode(
                    env, model, route
                )

                result["model"] = name

                results.append(result)
                model_results.append(result)

                print(
                    f"Route={route} | "
                    f"Success={result['success']} | "
                    f"Collision={result['collision']} | "
                    f"Reward={result['reward']:.2f} | "
                    f"CTE={result['mean_cte']:.3f} | "
                    f"Residual={result['mean_abs_residual']:.3f}m | "
                    f"Steps={result['steps']}"
                )

                # Save after every completed episode.
                pd.DataFrame(results).to_csv(
                    output / "results.csv",
                    index=False,
                )

                pd.DataFrame(model_results).to_csv(
                    output / f"{name}.csv",
                    index=False,
                )

    finally:

        env.close()

    df = pd.DataFrame(results)

    summary = df.groupby(
        "model", sort=False
    ).agg(
        routes=("success", "size"),
        success_rate=("success", "mean"),
        collision_rate=("collision", "mean"),
        mean_reward=("reward", "mean"),
        mean_cte=("mean_cte", "mean"),
        mean_abs_residual=(
            "mean_abs_residual", "mean"
        ),
    )

    print("\n========== EVALUATION SUMMARY ==========")
    print(summary.to_string())

    summary.to_csv(output / "summary.csv")


if __name__ == "__main__":
    main()
