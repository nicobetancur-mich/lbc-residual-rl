import lmdb
import numpy as np
import matplotlib.pyplot as plt

from bird_view.utils.carla_utils import visualize_birdview
from bird_view.models.common import crop_birdview

env = lmdb.open(
    "data/smoke/train/000",
    readonly=True,
    lock=False
)

with env.begin() as txn:

    n = int(txn.get(b"len"))
    print("Total frames:", n)

    measurements = np.stack([
        np.frombuffer(
            txn.get(f"measurements_{i:04d}".encode()),
            dtype=np.float32
        )
        for i in range(n)
    ])

    speeds = np.linalg.norm(
        measurements[:, 5:8], axis=1
    )

    commands = measurements[:, 11].astype(int)

    print("Measurement shape:", measurements.shape)
    print("Mean speed:", speeds.mean(), "m/s")
    print("Max speed:", speeds.max(), "m/s")

    print("\nCommand distribution:")

    names = {
        1: "Left",
        2: "Right",
        3: "Straight",
        4: "Lane follow"
    }

    for cmd, count in zip(
        *np.unique(commands, return_counts=True)
    ):
        print(
            names.get(cmd, "Unknown"),
            count,
            f"({100 * count / n:.1f}%)"
        )

    # Select five frames throughout the episode
    indices = np.linspace(
        0, n - 26, 5, dtype=int
    )

    fig, axes = plt.subplots(
        5, 3, figsize=(13, 16)
    )

    for row, i in enumerate(indices):

        rgb = np.frombuffer(
            txn.get(f"rgb_{i:04d}".encode()),
            dtype=np.uint8
        ).reshape(160, 384, 3)

        bev = np.frombuffer(
            txn.get(f"birdview_{i:04d}".encode()),
            dtype=np.uint8
        ).reshape(320, 320, 7)

        cropped = crop_birdview(bev, dx=-10)

        axes[row, 0].imshow(rgb)
        axes[row, 0].set_title(
            f"RGB | Frame {i}"
        )

        axes[row, 1].imshow(
            visualize_birdview(bev)
        )
        axes[row, 1].set_title("Raw BEV")

        axes[row, 2].imshow(
            visualize_birdview(cropped)
        )
        axes[row, 2].set_title(
            f"Teacher BEV | {names.get(commands[i])}"
        )

        for ax in axes[row]:
            ax.axis("off")

    plt.tight_layout()
    plt.savefig("dataset_preview.png", dpi=150)
    plt.show()

env.close()