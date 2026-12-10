import argparse
from pathlib import Path

import torch
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
)

from residual_rl.carla_env import LBCResidualEnv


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

    parser.add_argument(
        "--steps", type=int, default=43856
    )

    parser.add_argument(
        "--port", type=int, default=2000
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    parser.add_argument(
        "--resume", type=str, default=None
    )

    parser.add_argument(
        "--output",
        default="runs/ppo_residual_town01_v5_extended",
    )

    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    raw_env = LBCResidualEnv(
        port=args.port,
        visual_features=True,
        structured_actions=True,
        junction_route_tracking=True,
        lane_reward_weight=1.0,
        invasion_penalty=10.0,
        lateral_lane_reward=True,
    )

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
            )

            print("Resuming:", args.resume)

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
            save_freq=5000,
            save_path=str(output / "checkpoints"),
            name_prefix="ppo_residual",
        )

        model.learn(
            total_timesteps=args.steps,
            callback=[
                DrivingCallback(),
                checkpoint,
            ],
            reset_num_timesteps=not bool(args.resume),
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
