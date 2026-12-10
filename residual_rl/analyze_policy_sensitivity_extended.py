from pathlib import Path
import itertools

import numpy as np
import pandas as pd
from stable_baselines3 import PPO


OBS_DIR = Path("runs/v5_action_analysis/observations")

MODELS = {
    "V4": "runs/ppo_residual_town01_v4/final_model.zip",
    "V5_6144": "runs/ppo_residual_town01_v5/checkpoints/ppo_residual_6144_steps.zip",
    "V5_51200": "runs/ppo_residual_town01_v5_extended/final_model.zip",
}

ROUTES = [
    "straight_good",
    "turn_good",
    "turn_hard",
    "mixed_case",
]

ACTION_NAMES = ["heading", "bend", "spacing"]

OUTPUT = Path("runs/v5_extended_analysis")
OUTPUT.mkdir(parents=True, exist_ok=True)


print("Loading policies...")
models = {
    name: PPO.load(path, device="cpu")
    for name, path in MODELS.items()
}

for name, model in models.items():
    print(
        f"{name}: obs={model.observation_space.shape}, "
        f"actions={model.action_space.shape}"
    )

policy_rows = []
comparison_rows = []

for route in ROUTES:

    files = sorted(OBS_DIR.glob(f"*_{route}.npz"))

    if not files:
        print(f"\nWARNING: No observations found for {route}")
        continue

    observations = np.concatenate([
        np.load(f)["observations"]
        for f in files
    ])

    if not np.isfinite(observations).all():
        raise ValueError(f"Non-finite observations in {route}")

    print("\n" + "=" * 75)
    print(f"ROUTE: {route}")
    print("Shared observations:", len(observations))

    predictions = {}

    # Every policy receives exactly the same observations.
    for name, model in models.items():

        actions, _ = model.predict(
            observations,
            deterministic=True,
        )

        actions = np.asarray(actions)
        predictions[name] = actions

        print(f"\n{name}")

        for i, action_name in enumerate(ACTION_NAMES):

            values = actions[:, i]

            row = {
                "route": route,
                "model": name,
                "action": action_name,
                "mean": values.mean(),
                "std": values.std(),
                "min": values.min(),
                "max": values.max(),
                "p05": np.percentile(values, 5),
                "p95": np.percentile(values, 95),
                "mean_absolute": np.abs(values).mean(),
            }

            policy_rows.append(row)

            print(
                f"{action_name:10s} "
                f"mean={row['mean']:+.5f} "
                f"std={row['std']:.5f} "
                f"P05={row['p05']:+.5f} "
                f"P95={row['p95']:+.5f} "
                f"MA={row['mean_absolute']:.5f}"
            )

    # Compare every pair of policies.
    print("\nPAIRWISE POLICY COMPARISON")

    for a, b in itertools.combinations(MODELS.keys(), 2):

        delta = predictions[b] - predictions[a]

        print(f"\n{b} - {a}")

        for i, action_name in enumerate(ACTION_NAMES):

            x = predictions[a][:, i]
            y = predictions[b][:, i]
            d = delta[:, i]

            correlation = (
                np.corrcoef(x, y)[0, 1]
                if x.std() > 1e-12 and y.std() > 1e-12
                else np.nan
            )

            rmse = np.sqrt(np.mean(d**2))

            row = {
                "route": route,
                "model_a": a,
                "model_b": b,
                "action": action_name,
                "mean_delta": d.mean(),
                "mean_abs_delta": np.abs(d).mean(),
                "rmse": rmse,
                "correlation": correlation,
            }

            comparison_rows.append(row)

            print(
                f"{action_name:10s} "
                f"mean_delta={d.mean():+.5f} "
                f"RMSE={rmse:.5f} "
                f"correlation={correlation:.4f}"
            )


pd.DataFrame(policy_rows).to_csv(
    OUTPUT / "policy_action_distributions.csv",
    index=False,
)

pd.DataFrame(comparison_rows).to_csv(
    OUTPUT / "policy_pairwise_comparison.csv",
    index=False,
)

print("\n" + "=" * 75)
print("ANALYSIS COMPLETE")
print("=" * 75)
print("Saved:")
print(OUTPUT / "policy_action_distributions.csv")
print(OUTPUT / "policy_pairwise_comparison.csv")
