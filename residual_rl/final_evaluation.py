import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from residual_rl.carla_env import LBCResidualEnv
from residual_rl.structured_actions import structured_residual


MODELS = {
    "LBC_BASELINE": (None, False),
    "PPO_V3": (
        "runs/ppo_residual_town01_v3_extended/final_model.zip",
        False,
    ),
    "PPO_V4": (
        "runs/ppo_residual_town01_v4/final_model.zip",
        True,
    ),
    "PPO_V5_6144": (
        "runs/ppo_residual_town01_v5/checkpoints/"
        "ppo_residual_6144_steps.zip",
        True,
    ),
    "PPO_V5_EXTENDED": (
        "runs/ppo_residual_town01_v5_extended/final_model.zip",
        True,
    ),
}

ROUTES = [
    (220, 216),
    (217, 72),
    (41, 37),
    (249, 253),
    (188, 206),
    (195, 197),
    (209, 192),
    (4, 61),
    (223, 88),
    (230, 237),
    (13, 239),
    (209, 240),
    (230, 247),
    (214, 207),
    (11, 27),
    (110, 53),
    (191, 18),
    (14, 205),
    (180, 190),
    (210, 217),
]


def mean_or_nan(values):
    return float(np.mean(values)) if len(values) else np.nan


def max_or_nan(values):
    return float(np.max(values)) if len(values) else np.nan


def atomic_csv(df, path):
    temporary = path.with_suffix(".tmp")
    df.to_csv(temporary, index=False)
    temporary.replace(path)


def evaluate(env, model, name, route, seed):

    random.seed(seed)
    np.random.seed(seed)

    obs, _ = env.reset(
        seed=seed,
        options={"route": route},
    )

    reference = env._route_xy.copy()

    rows = []
    reward_total = 0.0
    stationary_run = 0
    max_stationary_run = 0
    has_moved = False
    t0 = time.time()

    for step in range(1, 2001):

        if model is None:
            action = np.zeros(10, dtype=np.float32)
        else:
            action, _ = model.predict(
                obs,
                deterministic=True,
            )
            action = np.asarray(action, dtype=np.float32)

        original = np.asarray(env.targets[1:]).copy()

        if env.structured_actions:
            residual = structured_residual(
                env.targets, action
            )
        else:
            residual = (
                action.reshape(5, 2)
                * env.residual_scale
            )

        refined = original + residual

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        reward_total += reward
        speed = float(info["speed"])

        if speed >= 0.5:
            has_moved = True

        if has_moved and speed < 0.1:
            stationary_run += 1
        else:
            stationary_run = 0

        max_stationary_run = max(
            max_stationary_run,
            stationary_run,
        )

        def target_speed(points):
            points = np.vstack([
                np.zeros((1, 2)),
                points,
            ])
            return float(
                np.linalg.norm(
                    np.diff(points, axis=0),
                    axis=1,
                ).mean() / 0.5
            )

        row = {
            "model": name,
            "seed": seed,
            "start": route[0],
            "target": route[1],
            "step": step,

            "x": info["x"],
            "y": info["y"],
            "yaw": info["yaw"],
            "speed": speed,

            "route_cte": info["route_cte"],
            "route_signed_cte": info["route_signed_cte"],
            "route_inside_cte": info["route_inside_cte"],
            "route_outside_cte": info["route_outside_cte"],
            "route_turn_sign": info["route_turn_sign"],
            "route_segment_index": info["route_segment_index"],
            "route_completion": info["route_completion"],

            "cross_track": info["cross_track"],
            "heading_error": info["heading_error"],

            "steer": info["steer"],
            "throttle": info["throttle"],
            "brake": info["brake"],

            "lbc_target_speed": target_speed(original),
            "refined_target_speed": target_speed(refined),

            "residual_mean_abs": float(
                np.abs(residual).mean()
            ),
            "reward": reward,
            "success": info["success"],
            "collision": info["collision"],
            "terminated": terminated,
            "truncated": truncated,
        }

        for j, value in enumerate(action):
            row[f"action_{j}"] = float(value)

        for j in range(5):
            for k, axis in enumerate(["x", "y"]):
                row[f"lbc_wp{j+1}_{axis}"] = original[j, k]
                row[f"refined_wp{j+1}_{axis}"] = refined[j, k]

        rows.append(row)

        if terminated or truncated:
            break

    df = pd.DataFrame(rows)

    moving = df[df.speed >= 0.1]

    turning = moving[
        moving.route_turn_sign != 0
    ]

    valid = df[
        (df.route_segment_index >= 0)
        & np.isfinite(df.route_cte)
    ]

    moving_valid = valid[valid.speed >= 0.1]

    collision_event = info.get("collision_event") or {}

    summary = {
        "model": name,
        "seed": seed,
        "start": route[0],
        "target": route[1],

        "success": bool(info["success"]),
        "collision": bool(info["collision"]),
        "collision_actor_type": collision_event.get(
            "other_actor_type"
        ),

        "stuck": bool(info["stuck"]),
        "timeout": bool(info["timeout"]),
        "truncated": bool(truncated),

        "steps": len(df),
        "reward": reward_total,
        "route_completion": info["route_completion"],

        "mean_route_cte": mean_or_nan(valid.route_cte),
        "max_route_cte": max_or_nan(valid.route_cte),

        "moving_route_cte": mean_or_nan(
            moving_valid.route_cte
        ),

        "turning_route_cte": mean_or_nan(
            turning.route_cte
        ),

        "turning_inside_cte": mean_or_nan(
            turning.route_inside_cte
        ),

        "max_inside_cte": max_or_nan(
            turning.route_inside_cte
        ),

        "turning_frames": len(turning),

        "mean_speed": float(df.speed.mean()),
        "moving_mean_speed": mean_or_nan(moving.speed),

        "stationary_fraction": float(
            (df.speed < 0.1).mean()
        ),

        "max_stationary_run": max_stationary_run,
        "sustained_stop": max_stationary_run >= 100,

        "full_brake_fraction": float(
            (df.brake >= 0.99).mean()
        ),

        "mean_abs_residual": float(
            df.residual_mean_abs.mean()
        ),

        "invalid_geometry_frames": len(df) - len(valid),

        "wall_time_sec": time.time() - t0,
    }

    return summary, df, reference


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--repeats", type=int, default=1
    )

    parser.add_argument(
        "--output",
        default="runs/final_evaluation_development",
    )

    parser.add_argument(
        "--smoke", action="store_true"
    )

    parser.add_argument(
        "--routes-file", default=None
    )

    args = parser.parse_args()

    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)

    episodes = root / "episodes"
    episodes.mkdir(exist_ok=True)

    references = root / "references"
    references.mkdir(exist_ok=True)

    routes = ROUTES

    if args.routes_file:
        routes = [
            tuple(map(int, line.split()))
            for line in Path(args.routes_file).read_text().splitlines()
            if line.strip()
        ]

    if args.smoke:
        routes = [(220, 216)]

    config = {
        "models": MODELS,
        "routes": routes,
        "max_steps": 2000,
        "visual_features": True,
        "junction_route_tracking": False,
        "lane_reward_weight": 0.5,
        "invasion_penalty": 2.0,
        "lateral_lane_reward": False,
        "seeds": [
            42 + i for i in range(args.repeats)
        ],
    }

    (root / "config.json").write_text(
        json.dumps(config, indent=2)
    )

    models = {}

    for name, (path, structured) in MODELS.items():
        models[name] = (
            PPO.load(path, device="cpu")
            if path else None
        )

    summary_path = root / "summary.csv"

    if summary_path.exists():
        results = pd.read_csv(
            summary_path
        ).to_dict("records")
    else:
        results = []

    completed = {
        (
            r["model"],
            int(r["seed"]),
            int(r["start"]),
            int(r["target"]),
        )
        for r in results
    }

    jobs = []

    # Evaluate all models on each route before
    # advancing to the next route.
    for repeat in range(args.repeats):
        seed = 42 + repeat

        for route in routes:

            names = list(MODELS)

            random.Random(
                seed + route[0] * 1000 + route[1]
            ).shuffle(names)

            for name in names:
                jobs.append((name, seed, route))

    env = LBCResidualEnv(
        visual_features=True,
        structured_actions=False,
        max_steps=2000,
        junction_route_tracking=False,
        lane_reward_weight=0.5,
        invasion_penalty=2.0,
        lateral_lane_reward=False,
    )

    try:
        for index, (name, seed, route) in enumerate(
            jobs, start=1
        ):

            key = (name, seed, *route)

            if key in completed:
                continue

            env.structured_actions = MODELS[name][1]

            print(
                f"\n[{index}/{len(jobs)}] "
                f"{name} | Route={route} | Seed={seed}",
                flush=True,
            )

            summary, df, reference = evaluate(
                env,
                models[name],
                name,
                route,
                seed,
            )

            filename = (
                f"{name}_{route[0]}_{route[1]}"
                f"_seed{seed}.csv"
            )

            atomic_csv(df, episodes / filename)

            atomic_csv(
                pd.DataFrame(
                    reference,
                    columns=["x", "y"],
                ),
                references / filename,
            )

            results.append(summary)

            atomic_csv(
                pd.DataFrame(results),
                summary_path,
            )

            completed.add(key)

            print(
                f"Success={summary['success']} | "
                f"Collision={summary['collision']} | "
                f"Completion={summary['route_completion']:.1%} | "
                f"Moving CTE={summary['moving_route_cte']:.3f} m | "
                f"Sustained stop={summary['sustained_stop']} | "
                f"Steps={summary['steps']}",
                flush=True,
            )

    finally:
        env.close()

    print("\n========== FINAL SUMMARY ==========")

    if results:
        df = pd.DataFrame(results)

        print(
            df.groupby("model").agg(
                episodes=("success", "size"),
                success_rate=("success", "mean"),
                collision_rate=("collision", "mean"),
                completion=("route_completion", "mean"),
                moving_cte=("moving_route_cte", "mean"),
                inside_cte=("turning_inside_cte", "mean"),
                sustained_stop_rate=("sustained_stop", "mean"),
                mean_residual=("mean_abs_residual", "mean"),
            ).round(4).to_string()
        )


if __name__ == "__main__":
    main()
