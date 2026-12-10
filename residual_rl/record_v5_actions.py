import time
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from residual_rl.carla_env import LBCResidualEnv
from residual_rl.structured_actions import structured_residual


MODELS = {
    "LBC_BASELINE": {
        "kind": "baseline",
        "path": None,
        "structured": False,
    },
    "PPO_V3": {
        "kind": "ppo",
        "path": "runs/ppo_residual_town01_v3_extended/final_model.zip",
        "structured": False,
    },
    "PPO_V4": {
        "kind": "ppo",
        "path": "runs/ppo_residual_town01_v4/final_model.zip",
        "structured": True,
    },
    "PPO_V5_2048": {
        "kind": "ppo",
        "path": "runs/ppo_residual_town01_v5/checkpoints/ppo_residual_2048_steps.zip",
        "structured": True,
    },
    "PPO_V5_4096": {
        "kind": "ppo",
        "path": "runs/ppo_residual_town01_v5/checkpoints/ppo_residual_4096_steps.zip",
        "structured": True,
    },
    "PPO_V5_6144": {
        "kind": "ppo",
        "path": "runs/ppo_residual_town01_v5/checkpoints/ppo_residual_6144_steps.zip",
        "structured": True,
    },
}

MODELS = {
    name: MODELS[name]
    for name in ("LBC_BASELINE", "PPO_V4", "PPO_V5_6144")
}

# Pick a few representative routes for poster plots.
# You can change these later if another route looks better.
ROUTES = [
    ("straight_good", (220, 216)),
    ("turn_good", (13, 239)),
    ("turn_hard", (180, 190)),
    ("mixed_case", (214, 207)),
]


def get_action(env, model, model_name, obs):
    if model_name == "LBC_BASELINE":
        return np.zeros(env.action_space.shape, dtype=np.float32)

    action, _ = model.predict(obs, deterministic=True)
    return np.asarray(action, dtype=np.float32)


def get_residual(env, action):
    if env.structured_actions:
        return structured_residual(env.targets, action)
    return action.reshape(5, 2) * env.residual_scale


def evaluate_episode(env, model, model_name, route_name, route):
    obs, _ = env.reset(seed=42, options={"route": route})

    step_rows = []
    observation_history = []
    episode_reward = 0.0
    residual_history = []
    cte_history = []
    speed_history = []

    t0 = time.time()
    step_idx = 0

    while True:
        # Save the exact observation before applying the action.
        observation_history.append(
            np.asarray(obs, dtype=np.float32).copy()
        )

        action = get_action(env, model, model_name, obs)
        original_targets = np.asarray(
            env.targets[1:]
        ).copy()

        residual = get_residual(env, action)
        refined_targets = original_targets + residual

        obs, reward, terminated, truncated, info = env.step(action)

        collision_event = info.get("collision_event") or {}

        step_idx += 1
        episode_reward += reward
        residual_history.append(float(np.abs(residual).mean()))
        cte_history.append(float(info["cross_track"]))
        speed_history.append(float(info["speed"]))

        row = {
            "model": model_name,
            "route_name": route_name,
            "start": route[0],
            "target": route[1],
            "step": step_idx,
            "x": info["x"],
            "y": info["y"],
            "yaw": info["yaw"],
            "speed": info["speed"],
            "cross_track": info["cross_track"],
            "heading_error": info["heading_error"],
            "lane_error_reason": info["lane_error_reason"],
            "waypoint_found": info["waypoint_found"],
            "waypoint_is_junction": info["waypoint_is_junction"],
            "waypoint_road_id": info["waypoint_road_id"],
            "waypoint_lane_id": info["waypoint_lane_id"],
            "checkpoint_exists": info["checkpoint_exists"],
            "checkpoint_waypoint_exists": info["checkpoint_waypoint_exists"],
            "reference_x": info["reference_x"],
            "reference_y": info["reference_y"],
            "reference_yaw": info["reference_yaw"],
            "reference_road_id": info["reference_road_id"],
            "reference_lane_id": info["reference_lane_id"],
            "debug_dx": info["debug_dx"],
            "debug_dy": info["debug_dy"],
            "debug_signed_cross_track": info.get(
                "debug_signed_cross_track"
            ),
            "distance_to_goal": info["distance_to_goal"],
            "route_distance_remaining": info[
                "route_distance_remaining"
            ],
            "route_distance_traveled": info[
                "route_distance_traveled"
            ],
            "route_completion": info["route_completion"],
            "euclidean_goal_distance": info[
                "euclidean_goal_distance"
            ],
            "signed_cross_track": info[
                "signed_cross_track"
            ],

            # Global route geometry diagnostics.
            "route_cte": info["route_cte"],
            "route_signed_cte": info["route_signed_cte"],
            "route_inside_cte": info["route_inside_cte"],
            "route_outside_cte": info["route_outside_cte"],
            "route_turn_sign": info["route_turn_sign"],
            "route_segment_index": info["route_segment_index"],

            "reward": reward,
            "residual_mean_abs": float(np.abs(residual).mean()),
            "steer": info["steer"],
            "throttle": info["throttle"],
            "brake": info["brake"],
            "terminated": terminated,
            "truncated": truncated,
            "success": info["success"],
            "collision": info["collision"],
            "collision_frame": collision_event.get("frame"),
            "collision_x": collision_event.get("x"),
            "collision_y": collision_event.get("y"),
            "collision_z": collision_event.get("z"),
            "collision_yaw": collision_event.get("yaw"),
            "collision_actor_id": collision_event.get("other_actor_id"),
            "collision_actor_type": collision_event.get("other_actor_type"),
            "obstacle_x": collision_event.get("other_x"),
            "obstacle_y": collision_event.get("other_y"),
            "obstacle_z": collision_event.get("other_z"),
            "obstacle_yaw": collision_event.get("other_yaw"),
            "obstacle_extent_x": collision_event.get("other_bbox_extent_x"),
            "obstacle_extent_y": collision_event.get("other_bbox_extent_y"),
            "obstacle_extent_z": collision_event.get("other_bbox_extent_z"),
            "collision_impulse": collision_event.get("impulse"),
            "rollover": info["rollover"],
            "stuck": info["stuck"],
            "timeout": info["timeout"],
        }
        for j, value in enumerate(action):
            row[f"action_{j}"] = float(value)

        if env.structured_actions:
            row["action_heading"] = float(action[0])
            row["action_bend"] = float(action[1])
            row["action_speed"] = float(action[2])

        for j in range(5):
            row[f"lbc_wp{j+1}_x"] = float(original_targets[j, 0])
            row[f"lbc_wp{j+1}_y"] = float(original_targets[j, 1])

            row[f"refined_wp{j+1}_x"] = float(refined_targets[j, 0])
            row[f"refined_wp{j+1}_y"] = float(refined_targets[j, 1])

            row[f"residual_wp{j+1}_x"] = float(residual[j, 0])
            row[f"residual_wp{j+1}_y"] = float(residual[j, 1])

        step_rows.append(row)

        if terminated or truncated:
            break

    summary = {
        "model": model_name,
        "route_name": route_name,
        "start": route[0],
        "target": route[1],
        "success": info["success"],
        "collision": info["collision"],
        "collision_frame": (info.get("collision_event") or {}).get("frame"),
        "collision_x": (info.get("collision_event") or {}).get("x"),
        "collision_y": (info.get("collision_event") or {}).get("y"),
        "collision_z": (info.get("collision_event") or {}).get("z"),
        "collision_yaw": (info.get("collision_event") or {}).get("yaw"),
        "collision_actor_id": (info.get("collision_event") or {}).get("other_actor_id"),
        "collision_actor_type": (info.get("collision_event") or {}).get("other_actor_type"),
        "collision_impulse": (info.get("collision_event") or {}).get("impulse"),
        "rollover": info["rollover"],
        "stuck": info["stuck"],
        "timeout": info["timeout"],
        "truncated": truncated,
        "steps": step_idx,
        "reward": episode_reward,
        "mean_cte": float(np.mean(cte_history)) if cte_history else np.nan,
        "max_cte": float(np.max(cte_history)) if cte_history else np.nan,
        "mean_signed_cte": float(
            np.mean([r["signed_cross_track"] for r in step_rows])
        ) if step_rows else np.nan,

        "mean_route_cte": float(
            np.mean([r["route_cte"] for r in step_rows])
        ) if step_rows else np.nan,

        "max_route_cte": float(
            np.max([r["route_cte"] for r in step_rows])
        ) if step_rows else np.nan,

        "mean_route_inside_cte": float(
            np.mean([r["route_inside_cte"] for r in step_rows])
        ) if step_rows else np.nan,

        "max_route_inside_cte": float(
            np.max([r["route_inside_cte"] for r in step_rows])
        ) if step_rows else np.nan,

        "mean_route_outside_cte": float(
            np.mean([r["route_outside_cte"] for r in step_rows])
        ) if step_rows else np.nan,

        "max_route_outside_cte": float(
            np.max([r["route_outside_cte"] for r in step_rows])
        ) if step_rows else np.nan,

        "turning_fraction": float(
            np.mean([
                r["route_turn_sign"] != 0
                for r in step_rows
            ])
        ) if step_rows else np.nan,
        "mean_euclidean_goal_distance": float(
            np.mean([r["euclidean_goal_distance"] for r in step_rows])
        ) if step_rows else np.nan,
        "final_route_completion": float(
            step_rows[-1]["route_completion"]
        ) if step_rows else np.nan,
        "mean_speed": float(np.mean(speed_history)) if speed_history else np.nan,
        "mean_abs_residual": float(np.mean(residual_history)) if residual_history else 0.0,
        "wall_time_sec": time.time() - t0,
    }

    # Save observations separately from the step CSV.
    observation_dir = Path(
        "runs/v5_action_analysis/observations"
    )
    observation_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        observation_dir / f"{model_name}_{route_name}.npz",
        observations=np.asarray(
            observation_history,
            dtype=np.float32,
        ),
    )

    return summary, step_rows


def main():
    output_root = Path(
        "runs/v5_action_analysis"
    )
    output_root.mkdir(parents=True, exist_ok=True)

    # One environment with visual features enabled.
    env = LBCResidualEnv(
        visual_features=True,
        structured_actions=False,
        max_steps=2000,

        # Common evaluation conditions for every model.
        junction_route_tracking=False,
        lane_reward_weight=0.5,
        invasion_penalty=2.0,
        lateral_lane_reward=False,
    )

    summaries = []
    step_rows = []

    try:
        for model_name, cfg in MODELS.items():
            print("\n" + "=" * 60)
            print(f"EVALUATING {model_name}")
            print("=" * 60)

            if cfg["kind"] == "baseline":
                model = None
            else:
                model = PPO.load(cfg["path"], device="cpu")

            env.structured_actions = cfg["structured"]

            for route_name, route in ROUTES:
                summary, rows = evaluate_episode(
                    env, model, model_name, route_name, route
                )

                summaries.append(summary)
                step_rows.extend(rows)

                print(
                    f"{route_name:12s} {route} | "
                    f"Success={summary['success']} | "
                    f"Collision={summary['collision']} | "
                    f"CTE={summary['mean_cte']:.3f} | "
                    f"Residual={summary['mean_abs_residual']:.3f}m | "
                    f"Steps={summary['steps']}"
                )

    finally:
        env.close()

    summary_df = pd.DataFrame(summaries)
    steps_df = pd.DataFrame(step_rows)

    summary_df.to_csv(output_root / "summary.csv", index=False)
    steps_df.to_csv(output_root / "steps.csv", index=False)

    print("\nSaved:")
    print(output_root / "summary.csv")
    print(output_root / "steps.csv")

    print("\n========== SUMMARY ==========")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
