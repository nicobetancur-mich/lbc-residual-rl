from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

base = Path("runs/phase2/test_200k/episodes")
explore = Path("runs/phase3/test_E_200k/episodes")

route = "157_58"
seeds = [42, 43, 44]

models = {
    "LBC": (base, "LBC_BASELINE"),
    "D": (base, "PHASE2_D_200K"),
    "E": (explore, "PHASE3_E_200K")
}

colors = {
    "LBC": "royalblue",
    "D": "darkorange",
    "E": "crimson"
}

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

for ax, seed in zip(axes, seeds):

    for label, (directory, model) in models.items():

        file = directory / f"{model}_{route}_seed{seed}.csv"

        if not file.exists():
            print("Missing:", file)
            continue

        df = pd.read_csv(file)

        success = df["success"].any()
        collision = df["collision"].any()

        ax.plot(
            df["x"], df["y"],
            linewidth=2,
            color=colors[label],
            label=label
        )

        ax.scatter(
            df["x"].iloc[0],
            df["y"].iloc[0],
            color=colors[label],
            marker="o",
            s=25
        )

        ax.scatter(
            df["x"].iloc[-1],
            df["y"].iloc[-1],
            color=colors[label],
            marker="x" if collision else "*"
                   if success else "s",
            s=100,
            zorder=5
        )

        print(
            f"{label} | Seed {seed} | "
            f"Success: {success} | "
            f"Collision: {collision}"
        )

    ax.set_title(f"Seed {seed}")
    ax.set_xlabel("World X (m)")
    ax.set_ylabel("World Y (m)")
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.grid(alpha=0.2)
    ax.legend()

plt.tight_layout()
plt.savefig("closed_loop_comparison.pdf", bbox_inches="tight")
plt.savefig("closed_loop_comparison.png", dpi=300,
            bbox_inches="tight")
plt.show()
