import carla
import time
import argparse

parser = argparse.ArgumentParser()
parser.add_argument(
    "--view",
    choices=["chase", "top", "hood"],
    default="chase"
)
args = parser.parse_args()

client = carla.Client("localhost", 2000)
client.set_timeout(5.0)

world = client.get_world()
spectator = world.get_spectator()

last_id = None

print(f"Following ego vehicle | View: {args.view}")
print("Press Ctrl+C to stop following.")

try:
    while True:
        try:
            vehicles = list(world.get_actors().filter("vehicle.*"))

            ego = next(
                (v for v in vehicles
                 if v.attributes.get("role_name") in ("hero", "ego")),
                None
            )

            # Our training environment has no NPC vehicles.
            if ego is None and len(vehicles) == 1:
                ego = vehicles[0]

            if ego is None:
                time.sleep(0.25)
                continue

            if ego.id != last_id:
                print(f"Following {ego.type_id}, ID={ego.id}")
                last_id = ego.id

            transform = ego.get_transform()
            yaw = transform.rotation.yaw

            if args.view == "chase":
                location = transform.transform(
                    carla.Location(x=-8.0, z=4.0)
                )
                rotation = carla.Rotation(
                    pitch=-18.0, yaw=yaw
                )

            elif args.view == "top":
                location = transform.transform(
                    carla.Location(z=18.0)
                )
                rotation = carla.Rotation(
                    pitch=-90.0, yaw=yaw
                )

            else:
                location = transform.transform(
                    carla.Location(x=1.5, z=1.7)
                )
                rotation = transform.rotation

            spectator.set_transform(
                carla.Transform(location, rotation)
            )

            time.sleep(0.05)

        except RuntimeError:
            time.sleep(0.25)

except KeyboardInterrupt:
    print("\nCamera follower stopped.")
