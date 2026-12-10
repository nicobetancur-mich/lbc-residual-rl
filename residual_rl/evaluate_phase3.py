from pathlib import Path
from residual_rl import structured_actions
from residual_rl import final_evaluation

structured_actions.MAX_HEADING_DEG = 10.0
structured_actions.MAX_BEND = 1.0
structured_actions.MAX_SPEED_SCALE = 0.2

MODEL = "runs/phase3/E_seed42_200k/final_model.zip"

final_evaluation.MODELS = {
    "PHASE3_E_200K": (MODEL, True),
}

if __name__ == "__main__":
    assert Path(MODEL).is_file(), f"Missing model: {MODEL}"

    print("========== EVALUATING CONFIGURATION E ==========")
    print("Heading limit: +/- 10 degrees")
    print("Bend limit: +/- 1.0 meter")
    print("Spacing limit: +/- 20 percent")

    final_evaluation.main()
