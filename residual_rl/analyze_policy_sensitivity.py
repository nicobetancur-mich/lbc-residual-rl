from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO


OBS_DIR = Path("runs/v5_action_analysis/observations")

MODELS = {
    "PPO_V4": "runs/ppo_residual_town01_v4/final_model.zip",
    "PPO_V5": "runs/ppo_residual_town01_v5/final_model.zip",
}

ROUTES = [
    "straight_good",
    "turn_good",
    "turn_hard",
    "mixed_case",
]

ACTION_NAMES = ["heading", "bend", "spacing"]

models = {
    name: PPO.load(path, device="cpu")
    for name, path in MODELS.items()
}

results = []

for route in ROUTES:

    files = sorted(OBS_DIR.glob(f"*_{route}.npz"))

    if not files:
        print(f"No observations found for {route}")
        continue

    observations = np.concatenate([
        np.load(f)["observations"]
        for f in files
    ])

    print("\n" + "=" * 70)
    print(f"ROUTE: {route}")
    print("Shared observation count:", len(observations))
    print("Observation shape:", observations.shape)

    # Compare both policies on identical observations.
    for name, model in models.items():

        actions, _ = model.predict(
            observations,
            deterministic=True,
        )

        actions = np.asarray(actions)

        print(f"\n{name}")

        for i, action_name in enumerate(ACTION_NAMES):

            values = actions[:, i]

            mean = values.mean()
            std = values.std()
            low, high = np.percentile(values, [5, 95])

            print(
                f"{action_name:10s} "
                f"mean={mean:+.5f} "
                f"std={std:.5f} "
                f"P05={low:+.5f} "
                f"P95={high:+.5f}"
            )

            results.append({
                "route": route,
                "model": name,
                "action": action_name,
                "mean": mean,
                "std": std,
                "p05": low,
                "p95": high,
            })

    # Direct policy disagreement on identical observations.
    a4, _ = models["PPO_V4"].predict(
        observations, deterministic=True
    )

    a5, _ = models["PPO_V5"].predict(
        observations, deterministic=True
    )

    difference = np.asarray(a5) - np.asarray(a4)

    print("\nV5 - V4 action differences:")
    for i, action_name in enumerate(ACTION_NAMES):
        print(
            f"{action_name:10s} "
            f"mean={difference[:, i].mean():+.5f} "
            f"RMSE={np.sqrt(np.mean(difference[:, i]**2)):.5f}"
        )

output = Path("runs/v5_action_analysis")
pd.DataFrame(results).to_csv(
    output / "policy_sensitivity.csv",
    index=False,
)

print("\nSaved policy_sensitivity.csv")
