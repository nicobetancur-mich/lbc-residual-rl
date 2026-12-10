from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load all three repetitions of the selected route.
files = sorted(
    Path("runs/phase3/test_E_200k/episodes").glob(
        "*157_58_*.csv"
    )
)

candidates = []

for file in files:
    df = pd.read_csv(file)

    # Only consider successful episodes.
    if not df["success"].any():
        continue

    # Select moving frames during turns.
    frames = df[
        (df["speed"] > 1.0) &
        (df["route_turn_sign"] != 0)
    ].copy()

    if frames.empty:
        continue

    # Measure lateral correction independently
    # of longitudinal waypoint spacing.
    frames["lateral_correction"] = np.mean(
        np.abs(np.column_stack([
            frames[f"refined_wp{i}_y"] -
            frames[f"lbc_wp{i}_y"]
            for i in range(1, 6)
        ])),
        axis=1
    )

    candidates.append(
        frames.loc[frames["lateral_correction"].idxmax()]
    )

if not candidates:
    raise RuntimeError("No suitable frames found.")

row = max(
    candidates,
    key=lambda r: r["lateral_correction"]
)

# Extract both sets of waypoints.
lbc = np.array([
    [row[f"lbc_wp{i}_x"], row[f"lbc_wp{i}_y"]]
    for i in range(1, 6)
])

ppo = np.array([
    [row[f"refined_wp{i}_x"], row[f"refined_wp{i}_y"]]
    for i in range(1, 6)
])

lbc_path = np.vstack([[0, 0], lbc])
ppo_path = np.vstack([[0, 0], ppo])

# Plotting configuration.
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42
})

fig, ax = plt.subplots(figsize=(4, 5))

# Original LBC prediction.
ax.plot(
    lbc_path[:, 1], lbc_path[:, 0],
    "--o",
    color="royalblue",
    linewidth=2,
    markersize=5,
    label="LBC"
)

# PPO-refined prediction.
ax.plot(
    ppo_path[:, 1], ppo_path[:, 0],
    "-o",
    color="crimson",
    linewidth=2,
    markersize=5,
    label="LBC + PPO"
)

# Correction vectors.
for original, refined in zip(lbc, ppo):
    ax.annotate(
        "",
        xy=(refined[1], refined[0]),
        xytext=(original[1], original[0]),
        arrowprops=dict(
            arrowstyle="->",
            color="black",
            linewidth=1.2
        )
    )

# Ego vehicle footprint.
vehicle = plt.Rectangle(
    (-0.9, -2.2),
    1.8, 4.4,
    facecolor="gray",
    edgecolor="black",
    alpha=0.4,
    label="Ego vehicle"
)

ax.add_patch(vehicle)
ax.scatter(0, 0, color="black", s=15, zorder=5)

ax.set_xlabel("Lateral displacement (m)")
ax.set_ylabel("Forward displacement (m)")
ax.set_aspect("equal")
ax.grid(alpha=0.2)
ax.legend(loc="best")

ax.autoscale_view()
ax.margins(0.15)

plt.tight_layout()
plt.savefig("waypoint_corrections.pdf", bbox_inches="tight")
plt.savefig("waypoint_corrections.png", dpi=300,
            bbox_inches="tight")

print("\n===== SELECTED FRAME =====")
print(f"Route: {row['start']} -> {row['target']}")
print(f"Seed: {row['seed']}")
print(f"Step: {row['step']}")
print(f"Speed: {row['speed']:.2f} m/s")
print(f"Route CTE: {row['route_cte']:.3f} m")

print("\n===== PPO ACTIONS =====")
print(f"Heading: {10 * row['action_0']:.3f} deg")
print(f"Bend: {row['action_1']:.3f} m")
print(f"Spacing: {1 + 0.2 * row['action_2']:.3f}x")

print("\n===== LBC WAYPOINTS =====")
print(lbc)

print("\n===== REFINED WAYPOINTS =====")
print(ppo)

print("\n===== RESIDUAL CORRECTIONS =====")
print(ppo - lbc)

plt.show()
