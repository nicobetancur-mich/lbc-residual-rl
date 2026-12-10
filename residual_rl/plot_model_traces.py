from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


INPUT_CSV = Path("runs/model_trace_comparison/steps.csv")
OUTPUT_DIR = Path("runs/model_trace_comparison/plots")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)

    print("Loaded:", INPUT_CSV)
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())

    route_order = [
        "straight_good",
        "turn_good",
        "turn_hard",
        "mixed_case",
    ]

    for route_name in route_order:
        route_df = df[df["route_name"] == route_name].copy()

        if route_df.empty:
            print(f"Skipping {route_name}: no rows found")
            continue

        plt.figure(figsize=(8, 6))

        for model_name in [
            "LBC_BASELINE",
            "PPO_V3",
            "PPO_V4",
        ]:
            model_df = route_df[
                route_df["model"] == model_name
            ].sort_values("step")

            if model_df.empty:
                continue

            plt.plot(
                model_df["x"].to_numpy(),
                model_df["y"].to_numpy(),
                label=model_name,
            )

            # mark start
            plt.scatter(
                model_df["x"].iloc[0],
                model_df["y"].iloc[0],
                marker="o",
                s=40,
            )

            # mark end
            plt.scatter(
                model_df["x"].iloc[-1],
                model_df["y"].iloc[-1],
                marker="x",
                s=60,
            )

        start = int(route_df["start"].iloc[0])
        target = int(route_df["target"].iloc[0])

        plt.title(
            f"Trajectory Comparison: {route_name}\n"
            f"Route ({start}, {target})"
        )
        plt.xlabel("x")
        plt.ylabel("y")
        plt.legend()
        plt.axis("equal")
        plt.grid(True)

        out_path = OUTPUT_DIR / f"{route_name}_xy.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close()

        print("Saved:", out_path)

    # Also make one combined CSV summary for convenience
    summary = (
        df.groupby(["model", "route_name"], as_index=False)
        .agg(
            start=("start", "first"),
            target=("target", "first"),
            steps=("step", "max"),
            mean_cte=("cross_track", "mean"),
            max_cte=("cross_track", "max"),
            mean_speed=("speed", "mean"),
            final_x=("x", "last"),
            final_y=("y", "last"),
            success=("success", "last"),
            collision=("collision", "last"),
            timeout=("timeout", "last"),
        )
    )

    summary_path = OUTPUT_DIR / "plot_summary.csv"
    summary.to_csv(summary_path, index=False)
    print("Saved:", summary_path)


if __name__ == "__main__":
    main()
