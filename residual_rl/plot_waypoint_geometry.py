from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


CSV_PATH = Path("runs/v5_action_analysis/steps.csv")
OUT_DIR = Path("runs/v5_action_analysis/waypoint_geometry")
OUT_DIR.mkdir(parents=True, exist_ok=True)

ROUTES = ["turn_good", "turn_hard"]
MODELS = ["LBC_BASELINE", "PPO_V4", "PPO_V5_6144"]


def local_to_world(row, pts_local):
    """
    Convert local waypoint coordinates in the ego frame
    into world coordinates using ego pose from the row.
    """
    yaw = np.deg2rad(row["yaw"])
    c = np.cos(yaw)
    s = np.sin(yaw)

    R = np.array([
        [c, -s],
        [s,  c],
    ])

    pts_world = pts_local @ R.T
    pts_world[:, 0] += row["x"]
    pts_world[:, 1] += row["y"]
    return pts_world


def get_waypoints(row, prefix):
    """
    prefix examples:
      lbc_wp
      refined_wp
      residual_wp
    """
    pts = []
    for j in range(1, 6):
        pts.append([
            row[f"{prefix}{j}_x"],
            row[f"{prefix}{j}_y"],
        ])
    return np.array(pts, dtype=float)


def choose_sample_indices(n, collision_index=None):
    """
    Pick representative steps across the episode.
    If collision exists, bias one sample near the end.
    """
    if n <= 1:
        return [0]

    base = [0.10, 0.35, 0.60, 0.85]
    idxs = sorted(set(min(n - 1, max(0, int(p * (n - 1)))) for p in base))

    if collision_index is not None:
        idxs.append(max(0, collision_index - 5))
        idxs.append(collision_index)

    idxs = sorted(set(i for i in idxs if 0 <= i < n))
    return idxs[:6]


def plot_route_overview(route_df, route_name):
    fig, ax = plt.subplots(figsize=(10, 8))

    for model in MODELS:
        d = route_df[route_df["model"] == model].copy()
        if d.empty:
            continue

        ax.plot(
            d["x"],
            d["y"],
            label=model,
            linewidth=2,
        )

        # Mark start
        ax.scatter(
            d.iloc[0]["x"],
            d.iloc[0]["y"],
            s=60,
            marker="o",
        )

        # Mark collision point if any
        coll = d[d["collision"] == True]
        if not coll.empty:
            c = coll.iloc[0]
            ax.scatter(
                c["collision_x"],
                c["collision_y"],
                s=120,
                marker="x",
                label=f"{model} collision",
            )

            if pd.notna(c.get("obstacle_x")) and pd.notna(c.get("obstacle_y")):
                ax.scatter(
                    c["obstacle_x"],
                    c["obstacle_y"],
                    s=120,
                    marker="s",
                    label=f"{model} obstacle",
                )

    ax.set_title(f"World Trajectories: {route_name}")
    ax.set_xlabel("World X")
    ax.set_ylabel("World Y")
    ax.axis("equal")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{route_name}_trajectory_overview.png", dpi=180)
    plt.close(fig)


def plot_waypoint_geometry(route_df, route_name):
    for model in MODELS:
        d = route_df[route_df["model"] == model].copy().reset_index(drop=True)
        if d.empty:
            continue

        coll = d[d["collision"] == True]
        collision_index = None
        if not coll.empty:
            collision_index = int(coll.index[0])

        sample_idxs = choose_sample_indices(len(d), collision_index)

        ncols = len(sample_idxs)
        fig, axes = plt.subplots(
            1,
            ncols,
            figsize=(4.5 * ncols, 5.0),
            squeeze=False,
        )
        axes = axes[0]

        for ax, idx in zip(axes, sample_idxs):
            row = d.iloc[idx]

            lbc_local = get_waypoints(row, "lbc_wp")
            refined_local = get_waypoints(row, "refined_wp")

            lbc_world = local_to_world(row, lbc_local)
            refined_world = local_to_world(row, refined_local)

            ego_x = row["x"]
            ego_y = row["y"]

            # Plot ego
            ax.scatter([ego_x], [ego_y], s=100, marker="o", label="ego")

            # Plot original LBC waypoints
            ax.plot(
                lbc_world[:, 0],
                lbc_world[:, 1],
                marker="o",
                linewidth=1.8,
                label="LBC",
            )

            # Plot refined waypoints
            ax.plot(
                refined_world[:, 0],
                refined_world[:, 1],
                marker="x",
                linewidth=1.8,
                label="refined",
            )

            # Residual arrows
            for p0, p1 in zip(lbc_world, refined_world):
                ax.arrow(
                    p0[0],
                    p0[1],
                    p1[0] - p0[0],
                    p1[1] - p0[1],
                    length_includes_head=True,
                    head_width=0.15,
                    alpha=0.8,
                )

            # If this exact row is collision row, mark it
            if bool(row["collision"]):
                ax.scatter(
                    [row["collision_x"]],
                    [row["collision_y"]],
                    s=120,
                    marker="x",
                    label="collision",
                )
                if pd.notna(row.get("obstacle_x")) and pd.notna(row.get("obstacle_y")):
                    ax.scatter(
                        [row["obstacle_x"]],
                        [row["obstacle_y"]],
                        s=120,
                        marker="s",
                        label="obstacle",
                    )

            ax.set_title(
                f"{model}\nstep={int(row['step'])}"
            )
            ax.set_xlabel("World X")
            ax.set_ylabel("World Y")
            ax.axis("equal")
            ax.grid(alpha=0.3)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=5)
        fig.suptitle(f"Waypoint Geometry: {route_name} | {model}", y=1.03)
        fig.tight_layout()
        fig.savefig(
            OUT_DIR / f"{route_name}_{model}_waypoint_geometry.png",
            dpi=180,
            bbox_inches="tight",
        )
        plt.close(fig)


def plot_pre_collision_zoom(route_df, route_name, window=12):
    """
    For models with a collision, show the last N steps before impact
    with both trajectory and refined waypoint snapshots.
    """
    for model in MODELS:
        d = route_df[route_df["model"] == model].copy().reset_index(drop=True)
        if d.empty:
            continue

        coll = d[d["collision"] == True]
        if coll.empty:
            continue

        collision_idx = int(coll.index[0])
        start_idx = max(0, collision_idx - window + 1)
        window_df = d.iloc[start_idx:collision_idx + 1].copy()

        fig, ax = plt.subplots(figsize=(9, 8))

        ax.plot(
            window_df["x"],
            window_df["y"],
            marker="o",
            linewidth=2,
            label="ego path",
        )

        # Draw a few waypoint snapshots near collision
        sample_local_idxs = np.linspace(
            0,
            len(window_df) - 1,
            min(4, len(window_df)),
            dtype=int,
        )

        for k, local_idx in enumerate(sample_local_idxs):
            row = window_df.iloc[local_idx]
            lbc_world = local_to_world(row, get_waypoints(row, "lbc_wp"))
            refined_world = local_to_world(row, get_waypoints(row, "refined_wp"))

            ax.plot(
                lbc_world[:, 0],
                lbc_world[:, 1],
                marker="o",
                linewidth=1.2,
                alpha=0.8,
                label="LBC waypoints" if k == 0 else None,
            )

            ax.plot(
                refined_world[:, 0],
                refined_world[:, 1],
                marker="x",
                linewidth=1.2,
                alpha=0.8,
                label="Refined waypoints" if k == 0 else None,
            )

        crow = coll.iloc[0]
        ax.scatter(
            [crow["collision_x"]],
            [crow["collision_y"]],
            s=140,
            marker="x",
            label="collision",
        )

        if pd.notna(crow.get("obstacle_x")) and pd.notna(crow.get("obstacle_y")):
            ax.scatter(
                [crow["obstacle_x"]],
                [crow["obstacle_y"]],
                s=140,
                marker="s",
                label="obstacle",
            )

        ax.set_title(f"Pre-Collision Zoom: {route_name} | {model}")
        ax.set_xlabel("World X")
        ax.set_ylabel("World Y")
        ax.axis("equal")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(
            OUT_DIR / f"{route_name}_{model}_pre_collision_zoom.png",
            dpi=180,
        )
        plt.close(fig)


def main():
    df = pd.read_csv(CSV_PATH)

    print("Loaded:", CSV_PATH)
    print("Shape:", df.shape)

    for route_name in ROUTES:
        route_df = df[df["route_name"] == route_name].copy()

        if route_df.empty:
            print(f"Skipping {route_name}: no data")
            continue

        print(f"\nProcessing route: {route_name}")
        print(route_df["model"].value_counts())

        plot_route_overview(route_df, route_name)
        plot_waypoint_geometry(route_df, route_name)
        plot_pre_collision_zoom(route_df, route_name)

    print("\nSaved plots to:", OUT_DIR)


if __name__ == "__main__":
    main()
