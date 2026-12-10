from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO


OBS_DIR = Path("runs/v5_action_analysis/observations")
OUTPUT_DIR = Path("runs/v5_action_analysis/feature_sensitivity")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

STRUCTURED_DIM = 15
VISUAL_DIM = 3072

ACTION_NAMES = ["heading", "bend", "spacing"]


def predict(model, observations):
    actions, _ = model.predict(
        observations.astype(np.float32),
        deterministic=True,
    )
    return np.asarray(actions)


def analyze(model_name, model, route, observations):

    structured = observations[:, :STRUCTURED_DIM]
    visual = observations[:, STRUCTURED_DIM:]

    # Original policy output.
    baseline = predict(model, observations)

    # Reference values across this evaluation dataset.
    mean_structured = structured.mean(axis=0)
    mean_visual = visual.mean(axis=0)

    # Test A: Remove observation-specific visual information.
    no_visual = observations.copy()
    no_visual[:, STRUCTURED_DIM:] = mean_visual

    # Test B: Remove observation-specific structured information.
    no_structured = observations.copy()
    no_structured[:, :STRUCTURED_DIM] = mean_structured

    # Test C: Break visual/state correspondence.
    rng = np.random.default_rng(42)
    shuffled_visual = observations.copy()
    shuffled_visual[:, STRUCTURED_DIM:] = visual[
        rng.permutation(len(visual))
    ]

    # Test D: Break structured/state correspondence.
    shuffled_structured = observations.copy()
    shuffled_structured[:, :STRUCTURED_DIM] = structured[
        rng.permutation(len(structured))
    ]

    interventions = {
        "full": baseline,
        "visual_mean": predict(model, no_visual),
        "structured_mean": predict(model, no_structured),
        "visual_shuffled": predict(model, shuffled_visual),
        "structured_shuffled": predict(model, shuffled_structured),
    }

    rows = []

    for test_name, actions in interventions.items():

        difference = actions - baseline

        for i, action_name in enumerate(ACTION_NAMES):

            rows.append({
                "model": model_name,
                "route": route,
                "test": test_name,
                "action": action_name,
                "mean_action": actions[:, i].mean(),
                "std_action": actions[:, i].std(),
                "mean_abs_change": np.abs(
                    difference[:, i]
                ).mean(),
                "rmse_change": np.sqrt(
                    np.mean(difference[:, i] ** 2)
                ),
            })

    return rows


def main():

    models = {
        name: PPO.load(path, device="cpu")
        for name, path in MODELS.items()
    }

    all_rows = []

    for route in ROUTES:

        files = sorted(
            OBS_DIR.glob(f"*_{route}.npz")
        )

        if not files:
            print(f"Missing observations: {route}")
            continue

        observations = np.concatenate([
            np.load(f)["observations"]
            for f in files
        ])

        if observations.shape[1] != (
            STRUCTURED_DIM + VISUAL_DIM
        ):
            raise ValueError(
                f"Unexpected observation shape: "
                f"{observations.shape}"
            )

        print("\n" + "=" * 75)
        print(f"ROUTE: {route}")
        print("Observations:", observations.shape)

        for name, model in models.items():

            print(f"\nAnalyzing {name}")

            rows = analyze(
                name,
                model,
                route,
                observations,
            )

            all_rows.extend(rows)

            for row in rows:
                print(
                    f"{row['test']:20s} "
                    f"{row['action']:10s} "
                    f"std={row['std_action']:.5f} "
                    f"change={row['mean_abs_change']:.5f} "
                    f"RMSE={row['rmse_change']:.5f}"
                )

    results = pd.DataFrame(all_rows)

    results.to_csv(
        OUTPUT_DIR / "feature_sensitivity.csv",
        index=False,
    )

    print("\nSaved:")
    print(OUTPUT_DIR / "feature_sensitivity.csv")

    print("\n========== AGGREGATED RESULTS ==========")

    aggregate = (
        results.groupby(
            ["model", "test", "action"]
        )[
            ["std_action", "mean_abs_change", "rmse_change"]
        ]
        .mean()
    )

    print(aggregate.to_string())


if __name__ == "__main__":
    main()
