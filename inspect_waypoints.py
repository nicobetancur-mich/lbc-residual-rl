import numpy as np
import matplotlib.pyplot as plt

from bird_view.utils.datasets.birdview_lmdb import BirdViewDataset
from bird_view.utils.carla_utils import visualize_birdview


dataset = BirdViewDataset(
    dataset_path="data/smoke/train",
    gap=5,
    n_step=5,
    crop_x_jitter=0,
    crop_y_jitter=0,
    angle_jitter=0
)

print("Usable samples:", len(dataset))

command_names = {
    1: "Left",
    2: "Right",
    3: "Straight",
    4: "Lane follow"
}

indices = np.linspace(
    0, len(dataset) - 1, 12, dtype=int
)

fig, axes = plt.subplots(3, 4, figsize=(16, 12))

for ax, idx in zip(axes.flat, indices):

    bev, locations, command, speed = dataset[idx]

    # Convert tensor back into an image
    bev = bev.numpy().transpose(1, 2, 0)
    bev = (bev * 255).astype(np.uint8)

    canvas = visualize_birdview(bev)

    ax.imshow(canvas)

    # Plot the five ground-truth waypoints
    ax.plot(
        locations[:, 0],
        locations[:, 1],
        color="cyan",
        marker="o",
        linewidth=2
    )

    for j, (x, y) in enumerate(locations):
        ax.text(
            x + 4, y,
            f"{(j + 1) * 0.5:.1f}s",
            color="white",
            fontsize=8
        )

    ax.set_title(
        f"Frame {idx}\n"
        f"{command_names[int(command)]} | "
        f"{speed:.2f} m/s"
    )

    ax.set_xlim(0, 192)
    ax.set_ylim(192, 0)
    ax.set_aspect("equal")

plt.tight_layout()
plt.savefig("waypoint_labels.png", dpi=150)
plt.show()