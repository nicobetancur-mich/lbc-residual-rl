# Structured Residual Reinforcement Learning for Learning by Cheating

**ROB 535 — Self-Driving Cars | University of Michigan | Fall 2026**

A research extension of [Learning by Cheating (LBC)](https://github.com/dotchen/LearningByCheating) investigating whether a reinforcement learning policy can improve the closed-loop behavior of a frozen imitation-learned driving policy by refining its predicted waypoints. This repository adapts LBC to CARLA 0.9.16 and includes the residual PPO implementation, controlled experiments, exploratory experiments, and evaluation tools.

## Overview

```mermaid
flowchart LR
    RGB[RGB camera] --> LBC[Frozen LBC student]
    LBC --> WP[Five predicted waypoints]
    LBC --> F[Frozen visual features]
    WP --> PPO[Residual PPO]
    F --> PPO
    S[Speed and navigation command] --> PPO
    PPO --> R[Waypoint refinement]
    WP --> R
    R --> C[Existing circle-fit and PID controller]
    C --> CARLA[CARLA vehicle]
```

The student is trained through privileged teacher–student imitation learning. During reinforcement learning, the student and low-level controller remain unchanged. PPO observes five predicted waypoint coordinates, vehicle speed, a four-dimensional command encoding and 3,072 pooled visual features (3,087 inputs total). The policy either predicts ten independent coordinate offsets or three structured actions: heading, lateral bend and waypoint spacing.

The structured transformation, with normalized actions in [-1, 1], is:

- Rotate the original waypoints by the heading action times the heading limit.
- Add a lateral bend proportional to `(i / 5)**2` for waypoint `i = 1,...,5`.
- Multiply the transformed waypoints by `1 + 0.2 * spacing_action`.

The difference between transformed and original waypoints is the residual. Zero action preserves the original predictions. The reward includes progress, tracking error, heading error, residual action cost, lane invasion, red-light violations, failure and success. Full-route tracking uses the CARLA planner route during training, not as an additional policy input.

## Repository layout

| Path | Purpose |
|---|---|
| `bird_view/`, `training/`, `benchmark/`, `PythonAPI/` | Adapted original LBC implementation |
| `data_collector.py` | Expert trajectory collection |
| `requirements_lbc_working.txt` | Working environment snapshot |
| `residual_rl/carla_env.py` | Closed-loop Gymnasium environment |
| `residual_rl/structured_actions.py` | Structured waypoint transformation |
| `residual_rl/phase2_env.py` | Controlled full-route reward variant |
| `residual_rl/train_ppo_phase2.py` | A–D training |
| `residual_rl/train_ppo_phase3.py` | E training |
| `residual_rl/final_evaluation.py` | Shared evaluation and trajectory logging |
| `residual_rl/evaluate_phase*.py` | Experiment-specific evaluation entry points |
| `research_archive/phase2_splits/` | Fixed train, validation and test routes |
| `results/runs/` | Archived experiment summaries and configurations |
| `plot_*.py` | Qualitative plotting utilities |

## Reproducibility status

The controlled PPO training and evaluation commands below were checked against the archived experiment source. The original simulator, datasets and trained weights are not included in ordinary Git commits. **Exact reproduction of the reported numbers requires the original frozen student checkpoint and its configuration.** Retraining the student or simulator trajectories can change the results. The imitation-learning commands below are a reconstruction recipe; original collection and teacher/warm-up settings have not all been recovered, and the complete clean-install workflow has not been independently tested. See the artifact checklist at the end.

## 1. Environment setup

The main experiments ran on Ubuntu 24.04, Python 3.12 and an NVIDIA RTX 4060 (8 GB). PPO uses CPU while the LBC model can use CUDA. Allow substantial disk space for CARLA, datasets and checkpoints. The extended PPO runs took roughly several hours each on the original machine.

Install CARLA **0.9.16** separately using the [official CARLA repository](https://github.com/carla-simulator/carla). Do not use the original LBC 0.9.6 quick-start instructions for this extension.

```bash
git clone https://github.com/nicobetancur-mich/lbc-residual-rl.git
cd lbc-residual-rl
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements_lbc_working.txt
export PYTHONPATH="$PWD:$PWD/PythonAPI:${PYTHONPATH:-}"
```

The requirements snapshot may contain machine-specific packages or CUDA builds. If installation fails, resolve those entries for your OS/GPU and install the CARLA Python API matching your server version. The working environment used NumPy 1.26.4 and OpenCV 4.11.0.86. Verify PyTorch and torchvision compatibility rather than upgrading blindly. Check whether `stable-baselines3` and `gymnasium` are included in the snapshot; if absent, install compatible versions and record them. The exact final PPO package lock still needs to be published.

```bash
python - <<'PY'
import carla, torch, torchvision, numpy, cv2, gymnasium, stable_baselines3
print('CUDA available:', torch.cuda.is_available())
print('PyTorch:', torch.__version__)
print('NumPy:', numpy.__version__)
print('OpenCV:', cv2.__version__)
print('SB3:', stable_baselines3.__version__)
PY
```

In a separate terminal, start the simulator from its installation directory:

```bash
./CarlaUE4.sh -quality-level=Epic
```

Default port: 2000. Use Town01, not Town10 or Town02. Verify client/server versions and load the map before collecting data or evaluating routes:

```bash
python - <<'PY'
import carla
client = carla.Client('localhost', 2000)
client.set_timeout(60.0)
print(client.get_client_version(), client.get_server_version())
client.load_world('Town01')
print(client.get_world().get_map().name)
PY
```

Run only one training/evaluation process against this simulator at a time. For each new terminal, activate the environment and set `PYTHONPATH` again.

## 2. Obtain or train the LBC baseline

### Recommended: use the original trained student

Place the original student weights and accompanying JSON configuration at:

```text
runs/student_phase1_town01_clear/model-16.th
runs/student_phase1_town01_clear/config.json
```

The PPO trainer records the SHA-256 of the student weights in its run configuration. Compare the downloaded checkpoint against the archived configurations in `results/` before starting. Checkpoints are not currently provided by this README; they must be published separately by the project team.

### Alternative: retrain the teacher and student

The original study used Town01, clear weather, no NPC vehicles/pedestrians, and 39,232 raw training frames and 5,384 raw validation frames (38,607 and 5,284 usable samples). Five future waypoints were predicted with dataset gap 5. The collector should create independent LMDB episodes under `data/town01_clear/train` and `data/town01_clear/val`.

Inspect the current collector options and weather/map settings first:

```bash
python data_collector.py --help
```

Example collection recipe (episode counts and lengths below are **suggested starting values**, not the recovered original command; verify clear weather in the collector before running):

```bash
python data_collector.py --dataset_path data/town01_clear/train \
  --n_episodes 20 --frames_per_episode 2000 --frame_skip 1 \
  --n_vehicles 0 --n_pedestrians 0 --port 2000 --nodisplay
python data_collector.py --dataset_path data/town01_clear/val \
  --n_episodes 3 --frames_per_episode 2000 --frame_skip 1 \
  --n_vehicles 0 --n_pedestrians 0 --port 2000 --nodisplay
```

Keep train/validation episodes separate. Inspect actual frame counts, weather, command distribution and waypoint validity; collection may end early. Adjust episode counts to reach the target dataset size. Do not assume this recreates the same dataset.

Train a privileged teacher, then a camera student in two stages, 16 epochs each. The following uses the recorded CLI names and the verified final student settings. Teacher and warm-up batch sizes/augmentation below are proposed starting settings rather than verified original values. Prefer archived original `config.json` files once released. Run from repository root; check each script's `--help` before execution.

```bash
python training/train_birdview.py \
  --dataset_dir data/town01_clear --log_dir runs/teacher_town01_clear \
  --max_epoch 16 --batch_size 32 --lr 0.0001

python training/train_image_phase0.py \
  --dataset_dir data/town01_clear --log_dir runs/student_phase0_town01_clear \
  --teacher_path runs/teacher_town01_clear/model-16.th \
  --max_epoch 16 --batch_size 8 --augment None --pretrained

python training/train_image_phase1.py \
  --dataset_dir data/town01_clear --log_dir runs/student_phase1_town01_clear \
  --teacher_path runs/teacher_town01_clear/model-16.th \
  --ckpt runs/student_phase0_town01_clear/model-16.th \
  --max_epoch 16 --batch_size 8 --batch_aug 1 --augment None \
  --speed_noise 0 --fixed_offset 4 --lr 0.0001 --log_iterations 100
```

Verify the resulting student config: ResNet34, `image_ss`, RGB 384 x 160, FOV 90°, fixed offset 4 m, five waypoints, gap 5, batch size 8, no phase-1 augmentation, no speed noise. The original study did not run the LBC online DAgger stage. Keep the student frozen for all PPO comparisons.

## 3. Verify the residual implementation

```bash
python -m residual_rl.test_phase2_geometry
python -m residual_rl.test_equivalence
python -m residual_rl.test_phase2_live --help
```

The live test requires a running simulator and the baseline checkpoint. Inspect the live-test CLI and run it before starting the full experiments. The geometry tests check route projection, invalid geometry and zero residual behavior.

## 4. Controlled experimental design

| Arm | Actions | Tracking reward | Heading limit | Bend limit |
|---|---:|---|---:|---:|
| A | 10 independent | Original lane | — | — |
| B | 3 structured | Original lane | ±5° | ±0.5 m |
| C | 10 independent | Full route | — | — |
| D | 3 structured | Full route | ±5° | ±0.5 m |
| E (exploratory) | 3 structured | Full route | ±10° | ±1.0 m |

Independent actions have a ±0.5 m per-coordinate limit. Structured spacing is ±20%. Use the checked-in route splits (40 train, 10 validation, 10 test, balanced turning/non-turning). Do not regenerate them for comparison with the published results. Routes have disjoint endpoints across splits but may share road segments.

Common PPO settings: seed 42, actor/critic MLP [64,64] with Tanh, learning rate 1e-4, rollout 2,048, batch 256, 5 epochs, gamma 0.99, GAE lambda 0.95, clip 0.2, target KL 0.03, entropy coefficient 0, value coefficient 0.5, gradient norm limit 0.5, initial action standard deviation 0.1 and zero-initialized deterministic action head. Maximum episode length 2,000 steps. Lane reward weight 0.5 and invasion penalty 2 are unchanged between A–D.

### Pilot runs: 51,200 timesteps

```bash
for arm in A B C D; do
  python -u -m residual_rl.train_ppo_phase2 \
    --arm "$arm" --steps 51200 --seed 42 \
    --routes-file research_archive/phase2_splits/train.txt \
    --output "runs/phase2/${arm}_seed42_pilot" || break
done
```

### Extended runs: 204,800 timesteps

Train B, C and D from scratch (not by continuing the pilot runs):

```bash
for arm in B C D; do
  python -u -m residual_rl.train_ppo_phase2 \
    --arm "$arm" --steps 204800 --seed 42 \
    --routes-file research_archive/phase2_splits/train.txt \
    --output "runs/phase2/${arm}_seed42_200k" || break
done
```

The original A run was interrupted at 145,408 steps and resumed for 59,392. To approximate that original schedule and satisfy the evaluation wrappers' checkpoint paths:

```bash
python -u -m residual_rl.train_ppo_phase2 \
  --arm A --steps 145408 --seed 42 \
  --routes-file research_archive/phase2_splits/train.txt \
  --output runs/phase2/A_seed42_200k

python -u -m residual_rl.train_ppo_phase2 \
  --arm A --steps 59392 --seed 42 \
  --routes-file research_archive/phase2_splits/train.txt \
  --resume runs/phase2/A_seed42_200k/checkpoints/ppo_residual_145408_steps.zip \
  --output runs/phase2/A_seed42_200k_resumed
```

Alternatively train A uninterrupted for 204,800 steps and update the A checkpoint paths in `evaluate_phase2_200k.py` and `evaluate_phase2_test.py`. Report the changed protocol. Checkpoints are saved before the PPO update; continuation does not restore all simulator/RNG state. The training output directory must not already exist.

Monitor training with `tensorboard --logdir runs/phase2`. Check `final_model.zip`, `config.json`, `monitor.csv` and TensorBoard logs in each output directory before evaluating. An interrupted process may return without a final checkpoint, so verify completion explicitly.

## 5. Evaluate the controlled experiments

All policies use deterministic PPO inference in the same evaluator. Each evaluation uses ten routes repeated three times (30 episodes per policy). The repetition labels are 42, 43, 44; these do not guarantee independently seeded simulator scenarios. Use fresh output directories for new evaluations to avoid accidentally reusing prior episode summaries.

```bash
python -u -m residual_rl.evaluate_phase2 \
  --routes-file research_archive/phase2_splits/validation.txt \
  --repeats 3 --output runs/phase2/validation_evaluation

# Original extended validation was split into two jobs.
python -u -m residual_rl.evaluate_phase2_200k \
  --routes-file research_archive/phase2_splits/validation.txt \
  --repeats 3 --output runs/phase2/validation_200k
python -u -m residual_rl.evaluate_phase2_C_200k \
  --routes-file research_archive/phase2_splits/validation.txt \
  --repeats 3 --output runs/phase2/validation_C_200k

python -u -m residual_rl.evaluate_phase2_test \
  --routes-file research_archive/phase2_splits/test.txt \
  --repeats 3 --output runs/phase2/test_200k
```

## 6. Exploratory experiment E

E was designed after inspecting the controlled test results. It doubles heading and bend limits while keeping D's reward, spacing and training budget. It is not an independent confirmatory test. The wrapper changes the constants in memory; do not edit the shared defaults when reproducing A–D.

```bash
python -u -m residual_rl.train_ppo_phase3

python -u -m residual_rl.evaluate_phase3 \
  --routes-file research_archive/phase2_splits/validation.txt \
  --repeats 3 --output runs/phase3/validation_E_200k
python -u -m residual_rl.evaluate_phase3 \
  --routes-file research_archive/phase2_splits/test.txt \
  --repeats 3 --output runs/phase3/test_E_200k
```

The wrapper writes `runs/phase3/E_seed42_200k/final_model.zip` and `phase3_config.json`. Always evaluate E with its wrapper, since loading the weights alone does not restore its expanded action limits.

## 7. Preliminary experiments (Phase I)

The earlier V3/V4/V5 trainers and evaluator are retained for historical comparison. V3 used independent offsets, V4 structured actions, and V5 changed several reward terms simultaneously. They are not the controlled factorial study. The original evaluator expects the following model paths:

```text
runs/ppo_residual_town01_v3_extended/final_model.zip
runs/ppo_residual_town01_v4/final_model.zip
runs/ppo_residual_town01_v5/checkpoints/ppo_residual_6144_steps.zip
runs/ppo_residual_town01_v5_extended/final_model.zip
```

Use the `train_ppo_v3`, `train_ppo_v4`, `train_ppo_v5`, and `train_ppo_v5_extended` modules with their `--help` options. Original final budgets were 30,720 (V3/V4), 6,144 (initial V5) and 51,200 (extended V5). The exact historical V3 continuation sequence is not verified here. The original summaries are in `research_archive/`.

With the original checkpoints available:

```bash
python -u -m residual_rl.final_evaluation \
  --repeats 1 --output runs/final_evaluation_development
python -u -m residual_rl.final_evaluation \
  --routes-file residual_rl/heldout_routes.txt \
  --repeats 3 --output runs/final_evaluation_heldout
```

The development routes overlap preliminary PPO training routes. The held-out split is separate by route pair, not necessarily by road segment.

## 8. Results

The main controlled and exploratory results below are from the archived evaluation summaries, not the original LBC benchmark. Success and collision rates are episode-level percentages; CTE is mean moving route cross-track error in meters, averaged across episodes including failures.

### Validation — 51,200 steps

| Policy | Success (%) | Collision (%) | Completion (%) | Mean CTE (m) | Median CTE (m) |
|---|---:|---:|---:|---:|---:|
| LBC | 70.0 | 30.0 | 80.0 | 0.658 | 0.634 |
| A | 70.0 | 30.0 | 81.6 | 0.640 | 0.694 |
| B | 53.3 | 46.7 | 72.9 | 1.023 | 0.686 |
| C | 63.3 | 36.7 | 76.8 | 0.698 | 0.672 |
| D | 70.0 | 30.0 | 81.9 | 0.547 | 0.582 |

### Validation — 204,800 steps

| Policy | Success (%) | Collision (%) | Completion (%) | Mean CTE (m) | Median CTE (m) |
|---|---:|---:|---:|---:|---:|
| LBC | 63.3 | 36.7 | 78.6 | 2.128 | 0.746 |
| A | 73.3 | 26.7 | 79.5 | 0.666 | 0.589 |
| B | 76.7 | 23.3 | 86.0 | 0.543 | 0.547 |
| C | 70.0 | 30.0 | 83.2 | 0.617 | 0.584 |
| D | 76.7 | 23.3 | 88.3 | 0.515 | 0.497 |
| E | 93.3 | 6.7 | 94.4 | 0.461 | 0.377 |

### Test — 204,800 steps

| Policy | Success (%) | Collision (%) | Completion (%) | Mean CTE (m) | Median CTE (m) |
|---|---:|---:|---:|---:|---:|
| LBC | 60.0 | 40.0 | 72.6 | 0.989 | 0.651 |
| A | 66.7 | 30.0 | 78.5 | 1.232 | 0.605 |
| B | 63.3 | 30.0 | 77.9 | 1.751 | 0.472 |
| C | 66.7 | 33.3 | 78.0 | 2.016 | 0.601 |
| D | 66.7 | 30.0 | 79.9 | 4.006 | 0.553 |
| E | 73.3 | 23.3 | 79.9 | 1.101 | 0.321 |

The study completed 760 formal evaluation episodes and 1,228,800 PPO interaction steps across the nine controlled/exploratory runs. E achieved 93.3% validation and 73.3% test success, compared with 63.3% and 60.0% for the corresponding LBC baseline. However, mean test CTE was worse than baseline, and sustained stopping increased in E on the test set. Extreme deviations materially affect mean CTE, especially D on the test set and LBC in extended validation. These results are descriptive, not statistically established improvements.

## 9. Reproduce the analysis and visualizations

Each evaluation writes `summary.csv`, per-step files in `episodes/`, reference routes in `references/`, and evaluation configuration metadata. Archived summaries under `results/runs/` can be analyzed without CARLA or checkpoints. For example:

```bash
python - <<'PY'
import pandas as pd
from pathlib import Path
for path in sorted(Path('results/runs').glob('phase*/**/summary.csv')):
    df = pd.read_csv(path)
    cols = ['success', 'collision', 'route_completion', 'moving_route_cte']
    if not {'model', *cols}.issubset(df.columns):
        continue
    print('\n', path)
    print(df.groupby('model')[cols].mean().round(4))
PY
```

To regenerate qualitative plots after evaluating the corresponding runs:

```bash
python plot_waypoint_corrections.py
python plot_max_right_turn.py
python plot_closed_loop.py
```

These scripts use recorded ego-frame predictions and world-frame vehicle positions, not generated illustrations. They select qualitative examples and are not representative statistical samples. Check each script's input paths before running.

## 10. Limitations and artifact release checklist

- One PPO training seed per configuration/budget; simulator behavior is not fully deterministic.
- Town01 clear-weather experiments without NPC traffic do not establish cross-town, weather, or traffic generalization.
- Original lane error can be zero inside junctions; full-route projection can produce extreme errors on route departures. Mean CTE depends on the portion of the route actually traversed.
- E was developed after the controlled test was inspected. A new independent test split is needed for confirmation.
- Normalized action penalties do not equalize physical residual magnitudes across parameterizations or action limits.
- Some observed corrections are small and similar across frames. A fixed-bias control experiment would help distinguish state-dependent policy benefits from systematic bias correction.

Before claiming exact end-to-end reproducibility, release the following alongside the source (e.g., a GitHub Release or an external research data archive):

- Original frozen student `model-16.th` and `config.json`, teacher and phase-0 checkpoints/configs.
- Original train/validation LMDB data or the exact collection commands, seeds, weather and episode manifest.
- All original PPO final checkpoints and the A resume and V5 early checkpoints.
- Final Python dependency lock (`python -m pip freeze`), Python version, simulator version and CUDA/PyTorch build information.
- Raw evaluation summaries, trajectory/reference CSVs, training scalar exports, and SHA-256 checksums for released weights.
- Final paper, poster, and author/contribution information approved by the team.

Until these are available, the repository supports inspection and protocol reproduction, but exact numerical replication cannot be guaranteed.

## Attribution and license

This project builds on Learning by Cheating by Dian Chen, Brady Zhou, Vladlen Koltun and Philipp Krähenbühl. Original source: [dotchen/LearningByCheating](https://github.com/dotchen/LearningByCheating). Paper: [arXiv:1912.12294](https://arxiv.org/abs/1912.12294). The upstream documentation is preserved separately as `README_LBC_ORIGINAL.md` when installing this README. Retain the original `LICENSE` and third-party copyright notices. The original LBC benchmark numbers should not be attributed to this extension.

```bibtex
@inproceedings{chen2019lbc,
  author = {Chen, Dian and Zhou, Brady and Koltun, Vladlen and Kr\"ahenb\"uhl, Philipp},
  title = {Learning by Cheating},
  booktitle = {Conference on Robot Learning (CoRL)},
  year = {2019}
}
```

This research extension was developed for ROB 535 at the University of Michigan. AI assistance was used in code development, debugging, experimental analysis and documentation; the project team is responsible for verifying the implementation and reported results.
