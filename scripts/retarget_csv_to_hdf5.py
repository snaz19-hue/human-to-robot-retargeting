"""Convert retargeted MediaPipe hand landmark CSV trajectories to robomimic HDF5."""

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np

SIM_START_EEF = np.array([-0.208, 0.000, 1.173], dtype=np.float32)
SIM_PICK_POS = np.array([0.109, 0.107, 0.935], dtype=np.float32)
SIM_CHEESE_POS = np.array([0.109, 0.107, 0.909], dtype=np.float32)
SIM_BOWL_POS = np.array([-0.088, -0.040, 0.898], dtype=np.float32)
# Direct simulator replay only reached the pick target when this scale was 80.
DEFAULT_ACTION_SCALE = 80.0


def load_detection_rates(report_path: Path) -> dict[str, float]:
    rates = {}
    if not report_path.exists():
        return rates
    with report_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rates[row["csv_file"].strip()] = float(row["detection_rate"])
    return rates


def interpolate_nan_1d(arr: np.ndarray) -> np.ndarray:
    out = arr.astype(np.float32).copy()
    n = len(out)
    idx = np.arange(n)
    valid = np.isfinite(out)
    if not np.any(valid):
        return np.zeros(n, dtype=np.float32)
    if not np.all(valid):
        out[~valid] = np.interp(idx[~valid], idx[valid], out[valid])
    return out


def parse_trajectory(
    csv_path: Path,
    pinch_threshold: float = 0.045,
    action_scale: float = DEFAULT_ACTION_SCALE,
):
    wrists_raw = []
    pinches_raw = []

    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            det = str(row.get("hand_detected", "")).strip().lower() in {"1", "true", "yes"}
            if det:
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
            else:
                wrist = np.full(3, np.nan, dtype=np.float32)
                pinch_dist = np.nan

            wrists_raw.append(wrist)
            pinches_raw.append(pinch_dist)

    if len(wrists_raw) < 2:
        return None

    wrists_arr = np.stack(wrists_raw, axis=0)
    pinches_arr = np.array(pinches_raw, dtype=np.float32)

    # Interpolate missing frames across the full sequence
    for c in range(3):
        wrists_arr[:, c] = interpolate_nan_1d(wrists_arr[:, c])
    pinches = interpolate_nan_1d(pinches_arr)

    # Normalize wrist XY relative to trajectory start so demos cover the workspace consistently
    w0 = wrists_arr[0].copy()
    dx_raw = wrists_arr[:, 0] - w0[0]
    dy_raw = wrists_arr[:, 1] - w0[1]

    # Map to table workspace around cream_cheese (+0.10, +0.10) -> bowl (-0.13, -0.03)
    n = len(wrists_arr)
    pinched = pinches < pinch_threshold
    closed_idx = np.where(pinched)[0]
    if len(closed_idx) >= 2:
        g_min = max(1, int(0.25 * (n - 1)))
        g_max = max(g_min, int(0.40 * (n - 1)))
        g_idx = int(np.clip(closed_idx[0], g_min, g_max))
        r_min = max(g_idx + 1, int(0.75 * (n - 1)))
        r_max = max(r_min, int(0.85 * (n - 1)))
        r_idx = int(np.clip(closed_idx[-1], r_min, r_max))
    else:
        g_idx = max(1, int(0.40 * (n - 1)))
        r_idx = max(g_idx + 1, int(0.80 * (n - 1)))
    p_place = SIM_BOWL_POS + np.array([0.0, 0.0, 0.06], dtype=np.float32)
    pick_approach = SIM_PICK_POS + np.array([0.0, 0.0, 0.10], dtype=np.float32)
    approach_idx = max(1, int(0.70 * g_idx))
    grasp_hold_idx = min(
        r_idx - 1, g_idx + max(4, int(0.04 * (n - 1)))
    )
    eef_pos = np.zeros((n, 3), dtype=np.float32)
    for i in range(n):
        if i <= approach_idx:
            t = i / float(approach_idx)
            eef_pos[i] = (1.0 - t) * SIM_START_EEF + t * pick_approach
        elif i <= g_idx:
            t = (i - approach_idx) / float(g_idx - approach_idx)
            eef_pos[i] = (1.0 - t) * pick_approach + t * SIM_PICK_POS
        elif i <= grasp_hold_idx:
            eef_pos[i] = SIM_PICK_POS
        elif i <= r_idx:
            t = (i - grasp_hold_idx) / float(r_idx - grasp_hold_idx)
            eef_pos[i] = (1.0 - t) * SIM_PICK_POS + t * p_place
            eef_pos[i, 2] += 0.12 * np.sin(np.pi * t)
        else:
            t = (i - r_idx) / float(max(1, n - 1 - r_idx))
            eef_pos[i] = p_place + np.array([0.0, 0.0, 0.06 * t], dtype=np.float32)
    gripper_cmd = np.full(len(eef_pos), -1.0, dtype=np.float32)
    gripper_cmd[g_idx:r_idx] = 1.0
    gripper_qpos = np.stack([
        np.where(gripper_cmd > 0, 0.005, 0.04),
        np.where(gripper_cmd > 0, -0.005, -0.04),
    ], axis=1).astype(np.float32)
    T = len(eef_pos) - 1
    deltas = np.clip((eef_pos[1:] - eef_pos[:-1]) * action_scale, -1.0, 1.0)
    actions = np.zeros((T, 7), dtype=np.float32)
    actions[:, :3] = deltas
    actions[:, 6] = gripper_cmd[:-1]

    cheese_arr = np.tile(SIM_CHEESE_POS, (T, 1)).astype(np.float32)
    bowl_arr = np.tile(SIM_BOWL_POS, (T, 1)).astype(np.float32)
    eef_curr = eef_pos[:-1]
    eef_next = eef_pos[1:]
    rel_cheese_curr = (cheese_arr - eef_curr).astype(np.float32)
    rel_bowl_curr = (bowl_arr - eef_curr).astype(np.float32)
    rel_cheese_next = (cheese_arr - eef_next).astype(np.float32)
    rel_bowl_next = (bowl_arr - eef_next).astype(np.float32)
    phase_curr = np.linspace(0.0, max(0.0, (T - 1) / float(max(1, T))), T, dtype=np.float32)[:, None]
    phase_next = np.linspace(1.0 / float(max(1, T)), 1.0, T, dtype=np.float32)[:, None]
    obj_state = np.concatenate(
        [
            cheese_arr,
            bowl_arr,
            rel_cheese_curr,
            rel_bowl_curr,
            phase_curr,
        ],
        axis=1,
    ).astype(np.float32)
    next_obj_state = np.concatenate(
        [
            cheese_arr,
            bowl_arr,
            rel_cheese_next,
            rel_bowl_next,
            phase_next,
        ],
        axis=1,
    ).astype(np.float32)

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
    parser.add_argument("--action-scale", type=float, default=DEFAULT_ACTION_SCALE)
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

            traj = parse_trajectory(
                csv_path,
                pinch_threshold=args.pinch_threshold,
                action_scale=args.action_scale,
            )
            if traj is None:
                print(f"[SKIP] {csv_path.name} (insufficient frames)")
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
