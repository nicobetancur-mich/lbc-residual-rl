import sys
import json
import shutil
from pathlib import Path

from residual_rl import structured_actions
from residual_rl import train_ppo_phase2

OUTPUT = Path("runs/phase3/E_seed42_200k")

assert structured_actions.MAX_HEADING_DEG == 5.0
assert structured_actions.MAX_BEND == 0.5
assert structured_actions.MAX_SPEED_SCALE == 0.2

structured_actions.MAX_HEADING_DEG = 10.0
structured_actions.MAX_BEND = 1.0
structured_actions.MAX_SPEED_SCALE = 0.2

print("========== PHASE III: CONFIGURATION E ==========")
print("Heading limit: +/- 10 degrees")
print("Bend limit: +/- 1.0 meter")
print("Spacing limit: +/- 20 percent")
print("Training budget: 204800 timesteps")
print("Reward: Full-route CTE")

if OUTPUT.exists():
    raise RuntimeError(f"Output already exists: {OUTPUT}")

sys.argv = [
    sys.argv[0],
    "--arm", "D",
    "--steps", "204800",
    "--seed", "42",
    "--routes-file",
    "research_archive/phase2_splits/train.txt",
    "--output", str(OUTPUT),
]

try:
    train_ppo_phase2.main()
finally:
    if OUTPUT.exists():
        metadata = {
            "configuration": "E",
            "base_configuration": "D",
            "max_heading_deg": 10.0,
            "max_bend_m": 1.0,
            "max_speed_scale": 0.2,
            "training_steps": 204800,
            "seed": 42,
        }

        (OUTPUT / "phase3_config.json").write_text(
            json.dumps(metadata, indent=2)
        )

        shutil.copyfile(
            __file__,
            OUTPUT / "train_ppo_phase3.py"
        )
