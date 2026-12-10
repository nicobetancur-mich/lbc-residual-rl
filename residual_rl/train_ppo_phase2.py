import argparse
import json
import hashlib
import shutil
from pathlib import Path

import torch
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
)

from residual_rl.phase2_env import Phase2Env


class DrivingCallback(BaseCallback):

    def __init__(self):
        super().__init__()
        self.episodes = 0
        self.successes = []
        self.collisions = []

    def _on_step(self):

        for done, info in zip(
            self.locals["dones"],
            self.locals["infos"],
        ):

            if not done:
                continue

            self.episodes += 1

            success = int(info.get("success", False))
            collision = int(info.get("collision", False))

            self.successes.append(success)
            self.collisions.append(collision)

            episode = info.get("episode", {})

            print(
                f"\nEPISODE {self.episodes} | "
                f"Steps={self.num_timesteps} | "
                f"Route={info.get('route')} | "
                f"Success={success} | "
                f"Collision={collision} | "
                f"Return={episode.get('r', 0):.2f} | "
                f"Length={episode.get('l', 0)}"
            )

            self.logger.record(
                "driving/success_rate_20",
                np.mean(self.successes[-20:]),
            )

            self.logger.record(
                "driving/collision_rate_20",
                np.mean(self.collisions[-20:]),
            )

        return True


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--arm", required=True, choices=list("ABCD"))
    parser.add_argument("--steps", type=int, default=51200)
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--routes-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()
    if args.steps <= 0 or args.steps % 2048:
        parser.error("--steps must be a positive multiple of 2048")
    routes_path = Path(args.routes_file)
    routes = [tuple(map(int, line.split())) for line in routes_path.read_text().splitlines() if line.strip()]
    if not routes or any(len(r) != 2 or r[0] == r[1] for r in routes) or len(set(routes)) != len(routes):
        parser.error("Invalid training route file")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    structured = args.arm in "BD"
    full_route = args.arm in "CD"
    student = Path("runs/student_phase1_town01_clear/model-16.th")
    config = dict(arm=args.arm, steps=args.steps, seed=args.seed, routes=routes,
                  structured_actions=structured, full_route_reward=full_route,
                  lane_reward_weight=0.5, invasion_penalty=2.0, student=str(student),
                  student_sha256=hashlib.sha256(student.read_bytes()).hexdigest(),
                  n_steps=2048, batch_size=256, n_epochs=5, learning_rate=1e-4,
                  gamma=0.99, gae_lambda=0.95, clip_range=0.2, target_kl=0.03,
                  ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
                  net_arch=[64,64], log_std_init=float(np.log(0.1)), max_steps=2000)
    (output / "config.json").write_text(json.dumps(config, indent=2))
    shutil.copyfile(routes_path, output / "train_routes.txt")
    for name in ("carla_env.py", "phase2_env.py", "train_ppo_phase2.py", "structured_actions.py"):
        shutil.copyfile(Path(__file__).parent / name, output / name)
    raw_env = Phase2Env(port=args.port, routes=routes, model_path=student,
                        visual_features=True, structured_actions=structured,
                        full_route_reward=full_route, junction_route_tracking=False,
                        lane_reward_weight=0.5, invasion_penalty=2.0, lateral_lane_reward=False)

    try:

        env = Monitor(
            raw_env,
            filename=str(output / "monitor.csv"),
            info_keywords=(
                "success",
                "collision",
                "rollover",
                "stuck",
                "timeout",
            ),
        )

        if args.resume:
            model = PPO.load(
                args.resume,
                env=env,
                device="cpu",
                tensorboard_log=str(output / "tensorboard"),
                force_reset=True,
            )

            previous_steps = model.num_timesteps
            print(f"Resuming from {previous_steps:,} timesteps")
            print(f"Additional timesteps: {args.steps:,}")
            print(f"Target: {previous_steps + args.steps:,}")

            config["resume_checkpoint"] = args.resume
            config["previous_steps"] = previous_steps
            config["target_total_steps"] = previous_steps + args.steps
            (output / "config.json").write_text(
                json.dumps(config, indent=2)
            )

        else:
            model = PPO(
                "MlpPolicy",
                env,
                learning_rate=1e-4,
                n_steps=2048,
                batch_size=256,
                n_epochs=5,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                target_kl=0.03,
                ent_coef=0.0,
                vf_coef=0.5,
                max_grad_norm=0.5,
                policy_kwargs={
                    "net_arch": {
                        "pi": [64, 64],
                        "vf": [64, 64],
                    },
                    "activation_fn": torch.nn.Tanh,
                    "log_std_init": float(np.log(0.1)),
                },
                seed=args.seed,
                device="cpu",
                verbose=1,
                tensorboard_log=str(
                    output / "tensorboard"
                ),
            )

            # Begin with zero deterministic residuals.
            torch.nn.init.zeros_(
                model.policy.action_net.weight
            )

            torch.nn.init.zeros_(
                model.policy.action_net.bias
            )

            print("Actor initialized to zero residuals.")

        checkpoint = CheckpointCallback(
            save_freq=2048,
            save_path=str(output / "checkpoints"),
            name_prefix="ppo_residual",
        )

        model.learn(
            total_timesteps=args.steps,
            callback=[
                DrivingCallback(),
                checkpoint,
            ],
            reset_num_timesteps=(args.resume is None),
        )

        model.save(str(output / "final_model"))
        print("Training completed.")

    except KeyboardInterrupt:

        if "model" in locals():
            model.save(
                str(output / "interrupted_model")
            )
            print("Interrupted model saved.")

    finally:
        raw_env.close()


if __name__ == "__main__":
    main()
