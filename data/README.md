# Demonstrations & Annotations

This folder documents the Franka Panda expert demonstrations for `assets/custom_bowl_pick_place.bddl`. Demonstration `.csv` files are stored externally on Google Drive rather than committed directly to Git.

- **Baseline Demonstrations (`baseline/`):** Raw/baseline trajectory `.csv` files recorded during initial task execution.
  - Link: PASTE_BASELINE_FOLDER_LINK
- **Processed Demonstrations (`processed/`):** Cleaned and validated trajectory `.csv` files prepared for retargeting/imitation learning workflows.
  - Link: PASTE_PROCESSED_FOLDER_LINK
- **Physics-verified feedback demonstrations (`demos_closed_loop.hdf5`):** Generated locally with `python scripts/generate_feedback_demos.py`. Successful simulator rollouts are retained; the `object` observation is 13 values in this order: cheese position, bowl position, each object's EEF-relative position, and phase. The generated HDF5 file is ignored by Git.
