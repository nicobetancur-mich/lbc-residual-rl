import pandas as pd
from pathlib import Path

ROOT = Path("runs/model_trace_comparison")
df = pd.read_csv(ROOT / "steps.csv")

routes = ["turn_hard", "mixed_case"]

columns = [
    "model",
    "route_name",
    "step",
    "x",
    "y",
    "yaw",
    "speed",
    "cross_track",
    "heading_error",
    "distance_to_goal",
    "residual_mean_abs",
    "steer",
    "throttle",
    "brake",
    "success",
    "collision",
]

windows = []

print("\n========== TERMINAL EVENT ANALYSIS ==========")

for route in routes:
    for model in ["LBC_BASELINE", "PPO_V3", "PPO_V4"]:

        data = df[
            (df["route_name"] == route)
            & (df["model"] == model)
        ].sort_values("step").reset_index(drop=True)

        if data.empty:
            continue

        # Locate first collision, if any.
        collisions = data.index[data["collision"] == True]

        if len(collisions):
            event_idx = collisions[0]
            event = "COLLISION"
        else:
            event_idx = len(data) - 1
            last = data.iloc[event_idx]

            if last["success"]:
                event = "SUCCESS"
            elif last["rollover"]:
                event = "ROLLOVER"
            elif last["stuck"]:
                event = "STUCK"
            elif last["timeout"] or last["truncated"]:
                event = "TIMEOUT"
            else:
                event = "UNKNOWN"

        terminal = data.iloc[event_idx]

        print(f"\n{'=' * 65}")
        print(f"ROUTE: {route} | MODEL: {model}")
        print(f"EVENT: {event}")
        print(f"STEP: {int(terminal['step'])}")
        print(f"POSITION: ({terminal['x']:.2f}, {terminal['y']:.2f})")
        print(f"SPEED: {terminal['speed']:.2f} m/s")
        print(f"CTE: {terminal['cross_track']:.3f} m")
        print(f"HEADING ERROR: {terminal['heading_error']:.3f} rad")
        print(f"RESIDUAL: {terminal['residual_mean_abs']:.4f} m")

        # Capture the final 15 steps, including terminal event.
        start_idx = max(0, event_idx - 14)
        window = data.iloc[start_idx:event_idx + 1].copy()

        window["event"] = event
        windows.append(window)

        print("\nFINAL 15 STEPS:")
        print(
            window[columns].to_string(
                index=False,
                formatters={
                    "x": "{:.2f}".format,
                    "y": "{:.2f}".format,
                    "speed": "{:.2f}".format,
                    "cross_track": "{:.3f}".format,
                    "heading_error": "{:.3f}".format,
                    "residual_mean_abs": "{:.4f}".format,
                    "steer": "{:.3f}".format,
                }
            )
        )

if windows:
    result = pd.concat(windows, ignore_index=True)

    output = ROOT / "failure_windows.csv"
    result.to_csv(output, index=False)

    print(f"\nSaved detailed windows to: {output}")

print("\nAnalysis complete.")
