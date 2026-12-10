import json
import importlib.util
from pathlib import Path

import numpy as np
import torch

from bird_view.models.image import ImageAgent, ImagePolicyModelSS

# Load the original, unmodified ImageAgent.
backup = Path(
    "milestone_backup/town01_lbc/image_before_rl.py"
)

spec = importlib.util.spec_from_file_location(
    "bird_view.models.image_before_rl", backup
)
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)

OriginalImageAgent = original.ImageAgent

# Force deterministic CPU inference for this test only.
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

root = Path("runs/student_phase1_town01_clear")
config = json.loads((root / "config.json").read_text())

model = ImagePolicyModelSS(**config["model_args"])
model.load_state_dict(
    torch.load(root / "model-16.th", map_location="cpu")
)
model.eval()
model.requires_grad_(False)

agents = [
    OriginalImageAgent(model=model, **config["agent_args"]),
    ImageAgent(model=model, **config["agent_args"]),
    ImageAgent(model=model, **config["agent_args"]),
]

for agent in agents:
    agent.device = torch.device("cpu")
    agent.model.to("cpu")
    agent.model.rgb_transform.mean = agent.model.rgb_transform.mean.cpu()
    agent.model.rgb_transform.std = agent.model.rgb_transform.std.cpu()

rng = np.random.default_rng(42)

def control_array(control):
    return np.array([
        control.steer,
        control.throttle,
        control.brake
    ])

max_error = 0.0

for i in range(40):
    observations = {
        "rgb": rng.integers(
            0, 256, (160, 384, 3), dtype=np.uint8
        ),
        "velocity": np.array([
            rng.uniform(0.0, 8.0), 0.0, 0.0
        ]),
        "command": (i % 4) + 1,
    }

    a = control_array(
        agents[0].run_step(observations)
    )

    b = control_array(
        agents[1].run_step(observations)
    )

    c = control_array(
        agents[2].run_step(
            observations,
            residual=np.zeros((5, 2))
        )
    )

    error = max(
        np.max(np.abs(a - b)),
        np.max(np.abs(a - c))
    )

    max_error = max(max_error, error)

    np.testing.assert_allclose(a, b, atol=1e-6)
    np.testing.assert_allclose(a, c, atol=1e-6)

    print(
        f"Test {i+1:02d}: PASS | "
        f"error={error:.3e} | control={a}"
    )

print(f"\nMaximum control difference: {max_error:.3e}")
print("Original vs refactored vs zero residual: PASS")
