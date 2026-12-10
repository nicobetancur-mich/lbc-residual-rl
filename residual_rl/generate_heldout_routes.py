import random
from pathlib import Path

import carla
import numpy as np

from agents.navigation.global_route_planner import GlobalRoutePlanner
from agents.navigation.global_route_planner_dao import GlobalRoutePlannerDAO

from residual_rl.final_evaluation import ROUTES

rng = random.Random(535)

client = carla.Client("localhost", 2000)
client.set_timeout(30.0)

world = client.get_world()
carla_map = world.get_map()

print("Map:", carla_map.name)

assert carla_map.name.split("/")[-1] in (
    "Town01", "Town01_Opt"
), "Expected Town01"

spawns = carla_map.get_spawn_points()

planner = GlobalRoutePlanner(
    GlobalRoutePlannerDAO(carla_map, 2.5)
)
planner.setup()

# Exclude development route pairs and their reversals.
excluded = set(ROUTES)
excluded.update((b, a) for a, b in ROUTES)

# Avoid reusing development-route endpoints.
used_endpoints = {
    endpoint
    for route in ROUTES
    for endpoint in route
}

straight = []
turning = []

attempts = 0

while (
    len(straight) < 5 or len(turning) < 5
) and attempts < 5000:

    attempts += 1

    a, b = rng.sample(range(len(spawns)), 2)

    if (a, b) in excluded:
        continue

    if a in used_endpoints or b in used_endpoints:
        continue

    try:
        route = planner.trace_route(
            spawns[a].location,
            spawns[b].location,
        )
    except Exception:
        continue

    if len(route) < 3:
        continue

    xy = np.array([
        [
            wp.transform.location.x,
            wp.transform.location.y,
        ]
        for wp, command in route
    ])

    length = np.linalg.norm(
        np.diff(xy, axis=0), axis=1
    ).sum()

    # Select reasonably sized evaluation routes.
    if not 60 <= length <= 350:
        continue

    commands = {
        command.name for wp, command in route
    }

    has_turn = bool(
        commands.intersection({"LEFT", "RIGHT"})
    )

    if has_turn:
        if len(turning) >= 5:
            continue
        turning.append((a, b))
        category = "TURNING"
    else:
        if len(straight) >= 5:
            continue
        straight.append((a, b))
        category = "NON-TURNING"

    used_endpoints.update((a, b))

    print(
        f"{category:12s} | Route=({a}, {b}) "
        f"| Length={length:.1f} m "
        f"| Commands={sorted(commands)}"
    )

assert len(straight) == 5, "Insufficient non-turning routes"
assert len(turning) == 5, "Insufficient turning routes"

selected = straight + turning

assert not set(selected).intersection(excluded)

path = Path("residual_rl/heldout_routes.txt")

path.write_text(
    "".join(f"{a} {b}\n" for a, b in selected)
)

print("\nSaved:", path)
print("Total routes:", len(selected))
print("Development route pair overlap: 0")
