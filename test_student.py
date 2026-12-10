import sys
from unittest.mock import MagicMock

sys.modules["carla"] = MagicMock()

import torch
from bird_view.models.image import ImagePolicyModelSS

torch.manual_seed(42)
device = torch.device("cuda")

# Initialize LBC student
model = ImagePolicyModelSS(
    backbone="resnet18",
    warp=False,
    pretrained=False,
    all_branch=True
).to(device)

model.eval()

# Inputs
image = torch.rand(1, 3, 160, 384).to(device)
velocity = torch.tensor([5.0]).to(device)
command = torch.tensor([[0., 0., 0., 1.]]).to(device)

# Inference
with torch.no_grad():
    waypoints, all_waypoints = model(
        image, velocity, command
    )

print("Input image:", image.shape)
print("Velocity:", velocity)
print("Command:", command)

print("\nSelected waypoints:", waypoints.shape)
print(waypoints.cpu().numpy())

print("\nAll waypoints:", all_waypoints.shape)
print(all_waypoints.cpu().numpy())
