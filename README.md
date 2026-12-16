# Human-to-Robot Retargeting

This project maps hand motion from 18 personally recorded phone clips to a simulated Franka Panda pick-and-place task. The clips cover three items in clear and busy environments. Hand trajectories are retargeted to robot actions, then used to train a behavior-cloning recurrent neural network (BC-RNN) policy.

The Seed 0 rollout below was recorded from the protected phase-aligned `model_epoch_100.pth` checkpoint.

<video src="assets/seed0_success.mp4" controls width="480"></video>

[Open the Seed 0 rollout](assets/seed0_success.mp4)

## Repository layout

| Path | Contents |
| --- | --- |
| `assets/` | Custom LIBERO task definition and the Seed 0 example rollout |
| `configs/` | BC-RNN training configurations; `bc_bowl_pick_place_phase172_rnn_raw_v3.json` is the unnormalized v1 baseline |
| `data/raw/processed/` | The 18 processed human-retargeted trajectory CSVs and detection report |
| `data/raw/baseline/` | Baseline trajectories and event annotations |
| `scripts/` | Data validation, trajectory conversion, simulator demo generation, and policy evaluation |
| `train.py` | robomimic BC training entry point |
| `checkpoints/` | Local training outputs; ignored by Git |
| `LIBERO/` | Local LIBERO checkout used by the simulator; ignored by Git |

The human data, generated HDF5 datasets, simulator checkout, and model checkpoints are local files and are not included in Git. Place the processed CSVs under `data/raw/processed/` and make LIBERO and robomimic available in the active Python environment before running the commands below.

## Validate, train, and evaluate

Validate all 18 processed trajectories and any local event-annotation CSVs:

```bash
python scripts/validate_dataset.py
```

Generate physics-verified, phase-aligned demonstrations from the first processed trajectory:

```bash
python scripts/generate_feedback_demos.py \
  --episodes 17 \
  --seed 0 \
  --output data/demos_closed_loop_phase172.hdf5
```

Train the 100-epoch BC-RNN baseline. The config uses 10-step sequences and does not normalize HDF5 observations:

```bash
python train.py \
  --dataset data/demos_closed_loop_phase172.hdf5 \
  --config configs/bc_bowl_pick_place_phase172_rnn_raw_v3.json
```

Evaluate the protected checkpoint on Seeds 0–2 with a 172-step limit. Checkpoints are not versioned; place the v1 baseline at the path below or pass its actual path to `--checkpoint`.

```bash
python scripts/eval_policy.py \
  --checkpoint checkpoints/franka_bowl_pick_place_bc_phase172_rnn_raw_v3/20261216174934/models/model_epoch_100.pth \
  --episodes 3 \
  --seed 0 \
  --max-steps 172
```

## Results

| Approach | Result | Observation |
| --- | --- | --- |
| Unaligned-phase baseline | 0/3 | Failed on all three evaluation seeds. |
| Phase-aligned BC-RNN, 172-step horizon, `model_epoch_100.pth` | 1/3 overall; Seed 0 succeeded (100%) | Seed 1 grasped and lifted at step 87, then opened early at step 130, 10.1 cm from the bowl. Seed 2 reached 4.9 cm from the object at step 62 but failed to secure a grasp at step 81. |
| Ablation scaled to 102 synthetic seeds with `hdf5_normalize_obs=true` | 0/3 | Stopped 11.0–13.9 cm from the object; z-score normalization shifted the object coordinates. |

## What Worked vs. What Didn't

| Worked | Did not work |
| --- | --- |
| Phase alignment gave the policy a consistent 172-step task schedule and produced a Seed 0 success. | Open-loop phase does not adapt to actual object distance, so Seeds 1 and 2 fail during grasp or release. |
| The raw-observation phase-aligned BC-RNN reached 1/3 successes on the evaluation seeds. | Scaling to 102 synthetic training seeds while enabling HDF5 observation normalization degraded evaluation to 0/3. |

## V2 direction

Replace the open-loop clock phase with relative spatial error, and gate grasp and release actions by distance to the object and bowl. This should make task progress depend on observed geometry rather than a fixed step count.
