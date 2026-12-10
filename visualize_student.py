import sys
from unittest.mock import MagicMock

sys.modules["carla"] = MagicMock()

import torch
import matplotlib.pyplot as plt
from bird_view.models.image import ImagePolicyModelSS

torch.manual_seed(42)

model = ImagePolicyModelSS(
    backbone="resnet18",
    warp=False,
    pretrained=False,
    all_branch=True
).cuda()

model.eval()

image = torch.rand(1, 3, 160, 384).cuda()
velocity = torch.tensor([5.0]).cuda()

with torch.no_grad():

    # Stage 1: Normalize image
    normalized = model.rgb_transform(image)

    # Stage 2: Extract visual features
    features = model.conv(normalized)

    print("ResNet output:", features.shape)

    # Stage 3: Add velocity information
    b, c, h, w = features.shape

    speed = velocity[..., None, None, None]
    speed = speed.repeat(1, 128, h, w)

    fused = torch.cat((features, speed), dim=1)

    print("Fused features:", fused.shape)

    # Stage 4: Upsample features
    decoded = model.deconv(fused)

    print("Decoder output:", decoded.shape)

    # Stage 5: Follow-lane prediction branch
    branch = model.location_pred[3]

    # Stop before spatial softmax
    heatmaps = branch[1](branch[0](decoded))

    print("Heatmaps:", heatmaps.shape)

    # Stage 6: Spatial softmax
    waypoints = branch[2](heatmaps)

    print("Waypoints:", waypoints.shape)

# Convert tensors to numpy
heatmaps = heatmaps[0].cpu().numpy()
waypoints = waypoints[0].cpu().numpy()

# Visualize the five heatmaps
fig, axes = plt.subplots(1, 5, figsize=(16, 4))

for i, ax in enumerate(axes):

    ax.imshow(heatmaps[i], cmap="viridis")

    h, w = heatmaps[i].shape

    x = (waypoints[i, 0] + 1) * (w - 1) / 2
    y = (waypoints[i, 1] + 1) * (h - 1) / 2

    ax.scatter(x, y, color="red", s=40)
    ax.set_title(f"Waypoint {i+1}")

plt.tight_layout()
plt.savefig("waypoint_heatmaps.png", dpi=150)
plt.show()

