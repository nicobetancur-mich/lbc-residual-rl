from residual_rl import final_evaluation

final_evaluation.MODELS = {
    "LBC_BASELINE": (None, False),
    "PHASE2_A": (
        "runs/phase2/A_seed42_pilot/final_model.zip",
        False,
    ),
    "PHASE2_B": (
        "runs/phase2/B_seed42_pilot/final_model.zip",
        True,
    ),
    "PHASE2_C": (
        "runs/phase2/C_seed42_pilot/final_model.zip",
        False,
    ),
    "PHASE2_D": (
        "runs/phase2/D_seed42_pilot/final_model.zip",
        True,
    ),
}

if __name__ == "__main__":
    final_evaluation.main()
