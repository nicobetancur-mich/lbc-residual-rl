import carla
import numpy as np
import matplotlib.pyplot as plt
import pygame

from bird_view.utils.map_utils import Wrapper
from bird_view.utils.carla_utils import (
    get_birdview,
    visualize_birdview
)
from bird_view.models.common import crop_birdview


client = carla.Client("localhost", 2000)
client.set_timeout(30.0)

world = client.get_world()
carla_map = world.get_map()

print("Map:", carla_map.name)

blueprints = world.get_blueprint_library()

vehicle_bp = blueprints.find("vehicle.ford.mustang")
vehicle_bp.set_attribute("role_name", "hero")

ego = None

try:
    # Spawn ego vehicle
    for spawn_point in carla_map.get_spawn_points():

        ego = world.try_spawn_actor(
            vehicle_bp, spawn_point
        )

        if ego is not None:
            break

    if ego is None:
        raise RuntimeError("Could not spawn vehicle")

    print("Ego vehicle spawned:", ego.id)

    # Initialize original LBC map renderer
    print("Initializing LBC BEV renderer...")

    Wrapper.init(
        client,
        world,
        carla_map,
        ego
    )

    print("Renderer initialized")

    # Generate BEV observations
    Wrapper.tick()

    observations = Wrapper.get_observations()

    # Combine semantic layers
    bev = get_birdview(observations)

    print("Raw BEV shape:", bev.shape)

    # Apply original teacher inference crop
    cropped_bev = crop_birdview(bev, dx=-10)

    print("Cropped BEV shape:", cropped_bev.shape)

    # Convert semantic channels to visualization
    raw_visual = visualize_birdview(bev)
    cropped_visual = visualize_birdview(cropped_bev)

    # Save visualization
    plt.imsave("bev_raw.png", raw_visual)
    plt.imsave("bev_cropped.png", cropped_visual)

    np.save("bev_raw.npy", bev)
    np.save("bev_cropped.npy", cropped_bev)

    print("Saved BEV images and arrays")

finally:
    Wrapper.clear()
    pygame.quit()

    if ego is not None:
        ego.destroy()