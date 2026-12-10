from pathlib import Path
from residual_rl import final_evaluation

MODEL = "runs/phase2/C_seed42_200k/final_model.zip"

final_evaluation.MODELS = {
    "PHASE2_C_200K": (MODEL, False),
}

if __name__ == "__main__":
    assert Path(MODEL).is_file(), f"Missing model: {MODEL}"
    final_evaluation.main()
