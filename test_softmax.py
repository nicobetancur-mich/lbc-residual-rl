import torch
from bird_view.models.common import SpatialSoftmax

# Create a heatmap filled with zeros
heatmap = torch.zeros(1, 1, 40, 96)

# Initialize LBC's spatial softmax layer
spatial_softmax = SpatialSoftmax(96, 40, 1)

print("Uniform heatmap:")
print(spatial_softmax(heatmap))

# Artificially create a strong peak
# at row 30, column 75
heatmap[0, 0, 30, 75] = 20.0

print("\nHeatmap with a peak:")
print(spatial_softmax(heatmap))

