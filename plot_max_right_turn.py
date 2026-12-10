from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

files = sorted(
    Path("runs/phase3").glob("*/episodes/*.csv")
)

candidates = []

MIN_TURN_ANGLE = 25.0
MIN_LATERAL = 2.0

for file in files:
    df = pd.read_csv(file)

    for _, row in df.iterrows():

        if row["speed"] < 1.0:
            continue

        lbc = np.array([
            [row[f"lbc_wp{i}_x"], row[f"lbc_wp{i}_y"]]
            for i in range(1, 6)
        ])

        ppo = np.array([
            [row[f"refined_wp{i}_x"], row[f"refined_wp{i}_y"]]
            for i in range(1, 6)
        ])

        # Calculate segment headings.
        path = np.vstack([[0, 0], lbc])
        segments = np.diff(path, axis=0)

        headings = np.unwrap(np.arctan2(
            segments[:, 1],
            segments[:, 0]
        ))

        # Change in heading across the prediction.
        turn_angle = np.degrees(
            headings[-1] - headings[0]
        )

        # Require an actual right-curving prediction.
        if turn_angle < MIN_TURN_ANGLE:
            continue

        if lbc[-1, 1] < MIN_LATERAL:
            continue

        if lbc[-1, 0] <= 0:
            continue

        # Reject degenerate waypoint segments.
        if np.min(np.linalg.norm(segments, axis=1)) < 0.1:
            continue

        correction = np.linalg.norm(
            ppo - lbc, axis=1
        ).max()

        candidates.append({
            "file": str(file),
            "row": row,
            "lbc": lbc,
            "ppo": ppo,
            "turn_angle": turn_angle,
            "correction": correction
        })

print(f"Found {len(candidates)} right-turn predictions.")

if not candidates:
    raise RuntimeError(
        "No suitable turns. Try MIN_TURN_ANGLE = 15."
    )

candidates.sort(
    key=lambda c: c["correction"],
    reverse=True
)

# Plot the nine strongest corrections so we can choose.
fig, axes = plt.subplots(3, 3, figsize=(12, 12))

for ax, c in zip(axes.flat, candidates[:9]):

    lbc = np.vstack([[0, 0], c["lbc"]])
    ppo = np.vstack([[0, 0], c["ppo"]])

    ax.plot(
        lbc[:, 1], lbc[:, 0],
        "--o", color="royalblue",
        label="LBC"
    )

    ax.plot(
        ppo[:, 1], ppo[:, 0],
        "-o", color="crimson",
        label="LBC + PPO"
    )

    for original, refined in zip(lbc[1:], ppo[1:]):
        ax.annotate(
            "",
            xy=(refined[1], refined[0]),
            xytext=(original[1], original[0]),
            arrowprops=dict(
                arrowstyle="->",
                color="black"
            )
        )

    ax.set_title(
        f"Turn: {c['turn_angle']:.1f} deg\n"
        f"Correction: {c['correction']:.3f} m"
    )

    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)

for ax in list(axes.flat)[len(candidates[:9]):]:
    ax.set_visible(False)

plt.tight_layout()
plt.savefig("right_turn_candidates.png", dpi=200)

print("\n===== TOP CANDIDATES =====")

for i, c in enumerate(candidates[:9]):
    print(
        f"{i+1}: {c['file']} | "
        f"Step {c['row']['step']} | "
        f"Turn {c['turn_angle']:.1f} deg | "
        f"Correction {c['correction']:.3f} m"
    )

plt.show()
