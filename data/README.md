# Demonstrations & Annotations

This folder documents the Franka Panda expert demonstrations for `assets/custom_bowl_pick_place.bddl`. Demonstration `.csv` files are stored externally on Google Drive rather than committed directly to Git.

- **Baseline Demonstrations (`baseline/`):** Raw/baseline trajectory `.csv` files recorded during initial task execution.
  - Link: PASTE_BASELINE_FOLDER_LINK
- **Processed Demonstrations (`processed/`):** Cleaned and validated trajectory `.csv` files prepared for retargeting/imitation learning workflows.
  - Link: PASTE_PROCESSED_FOLDER_LINK
- **Physics-verified feedback demonstrations (`demos_closed_loop_phase172.hdf5`):** Generated locally with `python scripts/generate_feedback_demos.py`. Successful simulator rollouts are retained; the `object` observation is 13 values in this order: cheese position, bowl position, each object's EEF-relative position, and phase. Phase is `min(step / 172, 1)` in both the dataset and evaluator. The generated HDF5 file is ignored by Git.
- **100-demo training set (`demos_closed_loop_phase172_train100.hdf5`):** Contains 102 physics-verified successful feedback demonstrations from training seeds 3–109, excluding evaluation seeds 0–2. It uses the same 13-value object observation and 172-step phase schedule, and is ignored by Git.
