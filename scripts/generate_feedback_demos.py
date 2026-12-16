"""Generate physics-verified bowl-pick demonstrations with feedback control."""

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

REPO_ROOT = Path(__file__).resolve().parent.parent
LIBERO_DIR = REPO_ROOT / "LIBERO"
if LIBERO_DIR.exists() and str(LIBERO_DIR) not in sys.path:
    sys.path.insert(0, str(LIBERO_DIR))

import h5py
import numpy as np
from libero.libero.envs import OffScreenRenderEnv
from phase_schedule import phase_for_step
from retarget_csv_to_hdf5 import (
    SIM_CHEESE_POS,
    SIM_PICK_POS,
    SIM_START_EEF,
    parse_trajectory,
)

JOINT4_ESCAPE_ROTATION = np.array([-0.1412, 0.9899, 0.0081], dtype=np.float32)


def snapshot(obs):
    return {
        "robot0_eef_pos": np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
        .reshape(-1)[:3]
        .copy(),
        "robot0_gripper_qpos": np.asarray(
            obs["robot0_gripper_qpos"], dtype=np.float32
        ).reshape(-1)[:2].copy(),
        "cream_cheese_1_pos": np.asarray(
            obs["cream_cheese_1_pos"], dtype=np.float32
        ).reshape(-1)[:3].copy(),
        "akita_black_bowl_1_pos": np.asarray(
            obs["akita_black_bowl_1_pos"], dtype=np.float32
        ).reshape(-1)[:3].copy(),
    }


def feedback_action(eef_pos, target_pos, gripper):
    action = np.zeros(7, dtype=np.float32)
    action[:3] = np.clip((target_pos - eef_pos) * 20.0, -1.0, 1.0)
    action[6] = gripper
    return action


def make_episode(env, seed, pick_actions):
    env.seed(seed)
    obs = env.reset()
    for _ in range(2):
        obs, _, _, _ = env.step(np.zeros(7, dtype=np.float32))

    states = [snapshot(obs)]
    actions = []

    def step(action):
        nonlocal obs
        actions.append(action.copy())
        obs, _, _, _ = env.step(action)
        states.append(snapshot(obs))

    cheese_obj = next(obj for obj in env.env.objects if obj.name == "cream_cheese_1")
    labels = pick_actions
    closed = np.flatnonzero(labels[:, 6] > 0)
    if len(closed) == 0:
        raise RuntimeError("The pick trajectory contains no closed-gripper segment.")
    grasp_idx = int(closed[0])
    n = len(labels) + 1
    hold_idx = min(int(closed[-1]), grasp_idx + max(4, int(0.04 * (n - 1))))
    approach_idx = max(1, int(0.70 * grasp_idx))
    pick_target = states[0]["cream_cheese_1_pos"] + (SIM_PICK_POS - SIM_CHEESE_POS)
    approach_target = pick_target + np.array([0.0, 0.0, 0.10], dtype=np.float32)
    path = []
    for index in range(hold_idx + 1):
        if index <= approach_idx:
            fraction = index / float(approach_idx)
            pos = (1.0 - fraction) * SIM_START_EEF + fraction * approach_target
        elif index <= grasp_idx:
            fraction = (index - approach_idx) / float(grasp_idx - approach_idx)
            pos = (1.0 - fraction) * approach_target + fraction * pick_target
        else:
            pos = pick_target.copy()
        path.append(pos.astype(np.float32))
    for index in range(hold_idx):
        action = np.zeros(7, dtype=np.float32)
        action[:3] = np.clip((path[index + 1] - path[index]) * 80.0, -1.0, 1.0)
        action[6] = labels[index, 6]
        step(action)

    contacts = env.env.get_contacts(cheese_obj)
    grasped = any("finger1" in name for name in contacts) and any(
        "finger2" in name for name in contacts
    )

    success = False
    high_steps = 0
    lower_steps = 0
    if grasped:
        rotation_action = np.zeros(7, dtype=np.float32)
        rotation_action[3:6] = JOINT4_ESCAPE_ROTATION
        rotation_action[6] = 1.0
        step(rotation_action)

        high_steps = 0
        while high_steps < 100:
            state = snapshot(obs)
            bowl = state["akita_black_bowl_1_pos"]
            target = bowl + np.array([0.0, 0.0, 0.175], dtype=np.float32)
            if np.linalg.norm(target - state["robot0_eef_pos"]) < 0.012:
                break
            step(feedback_action(state["robot0_eef_pos"], target, gripper=1.0))
            high_steps += 1
        else:
            high_steps = 100

        lower_steps = 0
        while lower_steps < 40:
            state = snapshot(obs)
            bowl = state["akita_black_bowl_1_pos"]
            target = bowl + np.array([0.0, 0.0, 0.035], dtype=np.float32)
            if np.linalg.norm(target - state["robot0_eef_pos"]) < 0.008:
                break
            step(feedback_action(state["robot0_eef_pos"], target, gripper=1.0))
            lower_steps += 1

        for _ in range(15):
            step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32))
        for _ in range(30):
            step(np.zeros(7, dtype=np.float32))
        success = bool(env.env._check_success())

    return {
        "seed": seed,
        "states": states,
        "actions": actions,
        "grasped": bool(grasped),
        "high_steps": high_steps,
        "lower_steps": lower_steps,
        "success": success,
    }


def observations_from_states(states, phase):
    eef = np.stack([state["robot0_eef_pos"] for state in states]).astype(np.float32)
    gripper = np.stack(
        [state["robot0_gripper_qpos"] for state in states]
    ).astype(np.float32)
    cheese = np.stack([state["cream_cheese_1_pos"] for state in states]).astype(
        np.float32
    )
    bowl = np.stack([state["akita_black_bowl_1_pos"] for state in states]).astype(
        np.float32
    )
    obj = np.concatenate(
        [cheese, bowl, cheese - eef, bowl - eef, phase[:, None]], axis=1
    ).astype(np.float32)
    return {
        "robot0_eef_pos": eef,
        "robot0_gripper_qpos": gripper,
        "object": obj,
    }


def save_demos(path, episodes):
    path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with h5py.File(path, "w") as hf:
        data = hf.create_group("data")
        data.attrs["env_args"] = json.dumps(
            {"env_name": "LIBERO_Tabletop_Manipulation", "type": 1, "env_kwargs": {}}
        )
        for index, episode in enumerate(episodes):
            actions = np.asarray(episode["actions"], dtype=np.float32)
            if not episode["success"] or len(actions) == 0:
                continue
            states = episode["states"]
            steps = len(actions)
            phase = np.array(
                [phase_for_step(step) for step in range(steps)], dtype=np.float32
            )
            next_phase = np.array(
                [phase_for_step(step + 1) for step in range(steps)],
                dtype=np.float32,
            )
            obs = observations_from_states(
                states[:-1], phase
            )
            next_obs = observations_from_states(
                states[1:], next_phase
            )
            demo = data.create_group(f"demo_{index}")
            demo.attrs["num_samples"] = steps
            demo.attrs["source_seed"] = episode["seed"]
            demo.attrs["success"] = True
            demo.create_dataset("actions", data=actions)
            rewards = np.zeros(steps, dtype=np.float32)
            rewards[-1] = 1.0
            dones = np.zeros(steps, dtype=np.int64)
            dones[-1] = 1
            demo.create_dataset("rewards", data=rewards)
            demo.create_dataset("dones", data=dones)
            obs_group = demo.create_group("obs")
            next_group = demo.create_group("next_obs")
            for key, value in obs.items():
                obs_group.create_dataset(key, data=value)
                next_group.create_dataset(key, data=next_obs[key])
            total += steps
        data.attrs["total"] = total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bddl", type=Path, default=REPO_ROOT / "assets/custom_bowl_pick_place.bddl")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data/demos_closed_loop_phase172.hdf5",
    )
    parser.add_argument("--episodes", type=int, default=17)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--pick-trajectory",
        type=Path,
        default=REPO_ROOT / "data/raw/processed/demonstration_001_trajectory.csv",
    )
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    pick_demo = parse_trajectory(args.pick_trajectory, action_scale=80.0)
    if pick_demo is None:
        raise RuntimeError(f"Could not parse pick trajectory: {args.pick_trajectory}")

    env = OffScreenRenderEnv(
        bddl_file_name=str(args.bddl), camera_heights=128, camera_widths=128
    )
    episodes = []
    try:
        for seed in range(args.seed, args.seed + args.episodes):
            episode = make_episode(env, seed, pick_demo["actions"])
            episodes.append(episode)
            print(
                json.dumps(
                    {
                        key: episode[key]
                        for key in ("seed", "grasped", "high_steps", "lower_steps", "success")
                    }
                ),
                flush=True,
            )
    finally:
        env.close()

    successful = [episode for episode in episodes if episode["success"]]
    if not successful:
        raise RuntimeError("No physics-verified successful episodes; refusing to write an empty dataset.")
    save_demos(args.output, successful)
    print(
        json.dumps(
            {
                "saved_demos": len(successful),
                "attempted_episodes": len(episodes),
                "transitions": sum(len(episode["actions"]) for episode in successful),
                "output": str(args.output),
            }
        )
    )


if __name__ == "__main__":
    main()
