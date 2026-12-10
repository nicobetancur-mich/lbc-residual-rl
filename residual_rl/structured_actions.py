import numpy as np


MAX_HEADING_DEG = 5.0
MAX_BEND = 0.5
MAX_SPEED_SCALE = 0.2


def structured_residual(targets, action):
    """
    Convert three structured actions into five
    longitudinal/lateral waypoint residuals.

    targets: (6, 2), including ego origin
    action:  (3,), normalized to [-1, 1]

    Returns: (5, 2) residuals in meters
    """

    action = np.clip(
        np.asarray(action, dtype=np.float32),
        -1.0,
        1.0,
    ).reshape(3)

    original = np.asarray(targets[1:]).copy()

    # Preserve exact zero-action equivalence.
    if np.all(action == 0):
        return np.zeros_like(original)

    heading, bend, speed = action

    # 1. Rotate trajectory around ego origin.
    theta = np.radians(
        MAX_HEADING_DEG * heading
    )

    rotation = np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta),  np.cos(theta)],
    ])

    refined = original @ rotation.T

    # 2. Apply smooth lateral deformation.
    tau = np.arange(1, 6) / 5.0

    refined[:, 1] += (
        MAX_BEND * bend * tau**2
    )

    # 3. Scale trajectory spacing.
    refined *= (
        1.0 + MAX_SPEED_SCALE * speed
    )

    return refined - original
