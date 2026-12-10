from pathlib import Path
from residual_rl import final_evaluation

final_evaluation.MODELS = {
    "LBC_BASELINE": (
        None,
        False,
    ),
    "PHASE2_A_200K": (
        "runs/phase2/A_seed42_200k_resumed/final_model.zip",
        False,
    ),
    "PHASE2_B_200K": (
        "runs/phase2/B_seed42_200k/final_model.zip",
        True,
    ),
    "PHASE2_C_200K": (
        "runs/phase2/C_seed42_200k/final_model.zip",
        False,
    ),
    "PHASE2_D_200K": (
        "runs/phase2/D_seed42_200k/final_model.zip",
        True,
    ),
}

if __name__ == "__main__":
    for name, (path, _) in final_evaluation.MODELS.items():
        if path:
            assert Path(path).is_file(), f"Missing model: {path}"

    final_evaluation.main()
