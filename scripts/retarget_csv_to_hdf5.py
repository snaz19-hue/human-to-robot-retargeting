"""Convert retargeted MediaPipe hand landmark CSV trajectories to robomimic HDF5."""

import argparse
import csv
import json
import math
from pathlib import Path

import h5py
import numpy as np


def load_detection_rates(report_path: Path) -> dict[str, float]:
    rates = {}
    if not report_path.exists():
        return rates
    with report_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rates[row["csv_file"].strip()] = float(row["detection_rate"])
    return rates


def parse_trajectory(csv_path: Path, pinch_threshold: float = 0.045, action_scale: float = 5.0):
    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            det = str(row.get("hand_detected", "")).strip().lower() in {"1", "true", "yes"}
            if not det:
                continue
            wrist = np.array([
                float(row["landmark_0_x"]),
                float(row["landmark_0_y"]),
                float(row["landmark_0_z"]),
            ], dtype=np.float32)
            thumb = np.array([
                float(row["landmark_4_x"]),
                float(row["landmark_4_y"]),
                float(row["landmark_4_z"]),
            ], dtype=np.float32)
            index = np.array([
                float(row["landmark_8_x"]),
                float(row["landmark_8_y"]),
                float(row["landmark_8_z"]),
            ], dtype=np.float32)
            pinch_dist = float(np.linalg.norm(thumb - index))
            rows.append((wrist, pinch_dist))

    if len(rows) < 2:
        return None

    wrists = np.stack([r[0] for r in rows], axis=0)
    pinches = np.array([r[1] for r in rows], dtype=np.float32)

    # Map normalized image coordinates (x right, y down, z depth) to robot workspace frame
    eef_pos = np.zeros_like(wrists)
    eef_pos[:, 0] = (0.5 - wrists[:, 1]) * 0.6   # forward/back (table X)
    eef_pos[:, 1] = (0.5 - wrists[:, 0]) * 0.6   # left/right (table Y)
    eef_pos[:, 2] = 0.90 + (-wrists[:, 2]) * 0.4  # height above table (Z)

    # Gripper state: +1.0 closed (pinched), -1.0 open
    gripper_cmd = np.where(pinches < pinch_threshold, 1.0, -1.0).astype(np.float32)
    gripper_qpos = np.stack([
        np.where(gripper_cmd > 0, 0.005, 0.04),
        np.where(gripper_cmd > 0, -0.005, -0.04),
    ], axis=1).astype(np.float32)

    # Transition steps (T - 1)
    T = len(eef_pos) - 1
    deltas = np.clip((eef_pos[1:] - eef_pos[:-1]) * action_scale, -1.0, 1.0)
    actions = np.zeros((T, 7), dtype=np.float32)
    actions[:, :3] = deltas
    actions[:, 6] = gripper_cmd[:-1]

    # Object context matching BDDL regions (cream_cheese start [0.10, 0.10], bowl target [-0.13, -0.03])
    obj_state = np.tile(
        np.array([0.10, 0.10, 0.82, -0.13, -0.03, 0.82], dtype=np.float32),
        (T, 1),
    )
    next_obj_state = obj_state.copy()

    rewards = np.zeros(T, dtype=np.float32)
    rewards[-1] = 1.0
    dones = np.zeros(T, dtype=np.int64)
    dones[-1] = 1

    return {
        "actions": actions,
        "obs": {
            "robot0_eef_pos": eef_pos[:-1],
            "robot0_gripper_qpos": gripper_qpos[:-1],
            "object": obj_state,
        },
        "next_obs": {
            "robot0_eef_pos": eef_pos[1:],
            "robot0_gripper_qpos": gripper_qpos[1:],
            "object": next_obj_state,
        },
        "rewards": rewards,
        "dones": dones,
    }


def main():
    parser = argparse.ArgumentParser(description="Convert hand trajectory CSVs to robomimic HDF5.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw/processed"))
    parser.add_argument("--output", type=Path, default=Path("data/demos.hdf5"))
    parser.add_argument("--min-detection-rate", type=float, default=80.0)
    parser.add_argument("--pinch-threshold", type=float, default=0.045)
    args = parser.parse_args()

    rates = load_detection_rates(args.input_dir / "detection_report.csv")
    csv_files = sorted(args.input_dir.glob("*_trajectory.csv"))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    kept_demos = 0
    total_samples = 0

    with h5py.File(args.output, "w") as hf:
        data_grp = hf.create_group("data")
        data_grp.attrs["env_args"] = json.dumps({
            "env_name": "LIBERO_Tabletop_Manipulation",
            "type": 1,
            "env_kwargs": {},
        })

        for csv_path in csv_files:
            rate = rates.get(csv_path.name, 100.0)
            if rate < args.min_detection_rate:
                print(f"[SKIP] {csv_path.name} (detection_rate={rate:.2f}% < {args.min_detection_rate}%)")
                continue

            traj = parse_trajectory(csv_path, pinch_threshold=args.pinch_threshold)
            if traj is None:
                print(f"[SKIP] {csv_path.name} (insufficient detected frames)")
                continue

            demo_grp = data_grp.create_group(f"demo_{kept_demos}")
            num_samples = len(traj["actions"])
            demo_grp.attrs["num_samples"] = num_samples
            demo_grp.attrs["source_csv"] = csv_path.name

            demo_grp.create_dataset("actions", data=traj["actions"])
            demo_grp.create_dataset("rewards", data=traj["rewards"])
            demo_grp.create_dataset("dones", data=traj["dones"])

            obs_grp = demo_grp.create_group("obs")
            for k, v in traj["obs"].items():
                obs_grp.create_dataset(k, data=v)

            next_obs_grp = demo_grp.create_group("next_obs")
            for k, v in traj["next_obs"].items():
                next_obs_grp.create_dataset(k, data=v)

            kept_demos += 1
            total_samples += num_samples
            print(f"[OK] demo_{kept_demos - 1} <- {csv_path.name} ({num_samples} transitions, det={rate:.1f}%)")

        data_grp.attrs["total"] = total_samples

    print(f"\nSaved {kept_demos} demos ({total_samples} total transitions) to {args.output}")


if __name__ == "__main__":
    main()
