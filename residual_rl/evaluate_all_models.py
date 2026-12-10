
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from residual_rl.carla_env import (
    LBCResidualEnv,
    STRAIGHT_ROUTES,
    TURN_ROUTES,
)
from residual_rl.structured_actions import structured_residual


MODELS = {
    "LBC_BASELINE": None,
    "PPO_V3": {
        "path": "runs/ppo_residual_town01_v3_extended/final_model.zip",
        "structured": False,
        "action_dim": 10,
    },
    "PPO_V4": {
        "path": "runs/ppo_residual_town01_v4/final_model.zip",
        "structured": True,
        "action_dim": 3,
    },
}

ROUTES = (
    [("straight", r) for r in STRAIGHT_ROUTES]
    + [("turn", r) for r in TURN_ROUTES]
)


def evaluate_episode(env, model, name, route, category):

    structured = (
        name == "PPO_V4"
    )

    env.structured_actions = structured

    obs, _ = env.reset(
        seed=42,
        options={"route": route},
    )

    total_reward = 0.0
    cte_values = []
    speed_values = []
    residual_values = []

    start_time = time.time()

    while True:

        if model is None:
            action = np.zeros(
                3 if structured else 10,
                dtype=np.float32,
            )
        else:
            action, _ = model.predict(
                obs,
                deterministic=True,
            )

        if structured:
            residual = structured_residual(
                env.targets,
                action,
            )
        else:
            residual = (
                np.asarray(action).reshape(5, 2)
                * env.residual_scale
            )

        residual_values.append(
            np.linalg.norm(
                residual,
                axis=1,
            ).mean()
        )

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        total_reward += reward

        cte_values.append(
            info["cross_track"]
        )

        speed_values.append(
            info["speed"]
        )

        if terminated or truncated:
            break

    return {
        "model": name,
        "category": category,
        "start": route[0],
        "target": route[1],
        "success": info["success"],
        "collision": info["collision"],
        "rollover": info["rollover"],
        "stuck": info["stuck"],
        "timeout": info["timeout"],
        "steps": len(cte_values),
        "reward": total_reward,
        "mean_cte": np.mean(cte_values),
        "mean_speed": np.mean(speed_values),
        "mean_abs_residual": np.mean(
            residual_values
        ),
        "wall_time": time.time() - start_time,
    }


def main():

    root = Path(
        "runs/final_validation_20261204"
    )

    root.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = root / "results.csv"

    models = {
        "LBC_BASELINE": None
    }

    for name, config in MODELS.items():

        if config is None:
            continue

        path = Path(config["path"])

        if not path.exists():
            raise FileNotFoundError(path)

        model = PPO.load(
            path,
            device="cpu",
        )

        if model.observation_space.shape != (3087,):
            raise ValueError(
                f"{name}: unexpected observation shape "
                f"{model.observation_space.shape}"
            )

        if model.action_space.shape != (
            config["action_dim"],
        ):
            raise ValueError(
                f"{name}: unexpected action shape "
                f"{model.action_space.shape}"
            )

        models[name] = model

    metadata = {
        "environment": "CARLA Town01",
        "weather": "PRESET_WEATHERS[1]",
        "visual_features": True,
        "simulator_seed": 2019,
        "reset_seed": 42,
        "route_count": len(ROUTES),
        "models": {
            name: config["path"]
            for name, config in MODELS.items()
            if config is not None
        },
        "note": "Single fixed-seed evaluation pass.",
    }

    (root / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    env = LBCResidualEnv(
        visual_features=True,
        structured_actions=False,
        max_steps=2000,
    )

    results = []

    try:

        for name, model in models.items():

            print("\n" + "=" * 60)
            print(f"EVALUATING {name}")
            print("=" * 60, flush=True)

            for category, route in ROUTES:

                result = evaluate_episode(
                    env,
                    model,
                    name,
                    route,
                    category,
                )

                results.append(result)

                pd.DataFrame(results).to_csv(
                    output,
                    index=False,
                )

                print(
                    f"{route} | "
                    f"Success={result['success']} | "
                    f"Collision={result['collision']} | "
                    f"CTE={result['mean_cte']:.3f} | "
                    f"Residual="
                    f"{result['mean_abs_residual']:.3f}m",
                    flush=True,
                )

    finally:
        env.close()

    df = pd.DataFrame(results)

    overall = df.groupby("model").agg(
        routes=("success", "size"),
        success_rate=("success", "mean"),
        collision_rate=("collision", "mean"),
        mean_reward=("reward", "mean"),
        mean_cte=("mean_cte", "mean"),
        mean_speed=("mean_speed", "mean"),
        mean_abs_residual=(
            "mean_abs_residual",
            "mean",
        ),
    )

    by_category = df.groupby(
        ["model", "category"]
    ).agg(
        routes=("success", "size"),
        success_rate=("success", "mean"),
        collision_rate=("collision", "mean"),
        mean_reward=("reward", "mean"),
        mean_cte=("mean_cte", "mean"),
    )

    overall.to_csv(
        root / "summary_overall.csv"
    )

    by_category.to_csv(
        root / "summary_by_category.csv"
    )

    paired = df.pivot(
        index=["start", "target", "category"],
        columns="model",
        values=[
            "success",
            "collision",
            "mean_cte",
            "reward",
        ],
    )

    paired.to_csv(
        root / "paired_route_comparison.csv"
    )

    print("\n========== OVERALL RESULTS ==========")
    print(overall.to_string())

    print("\n========== CATEGORY RESULTS ==========")
    print(by_category.to_string())

    print(f"\nResults saved to: {root}")


if __name__ == "__main__":
    main()
