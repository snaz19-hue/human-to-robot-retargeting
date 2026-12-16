"""Independent policy evaluation entry point for LIBERO rollouts."""

import argparse
import os
import sys
from pathlib import Path

# Set headless OSMesa rendering before importing robosuite / libero
os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

REPO_ROOT = Path(__file__).resolve().parent.parent
LIBERO_DIR = REPO_ROOT / "LIBERO"
if LIBERO_DIR.exists() and str(LIBERO_DIR) not in sys.path:
    sys.path.insert(0, str(LIBERO_DIR))

import numpy as np
import torch
from robomimic.utils.file_utils import policy_from_checkpoint
from libero.libero.envs import OffScreenRenderEnv


def build_policy_obs(env_obs: dict, phase: float = 0.0) -> dict:
    """Build low-dim observation dict matching trained robomimic BC keys."""
    eef_pos = np.asarray(env_obs["robot0_eef_pos"], dtype=np.float32).reshape(-1)[:3]

    if "robot0_gripper_qpos" in env_obs:
        gripper_qpos = np.asarray(env_obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1)[:2]
    else:
        gripper_qpos = np.array([0.04, -0.04], dtype=np.float32)

    cheese_pos = np.asarray(
        env_obs.get("cream_cheese_1_pos", [0.10, 0.10, 0.82]), dtype=np.float32
    ).reshape(-1)[:3]
    bowl_pos = np.asarray(
        env_obs.get("akita_black_bowl_1_pos", [-0.13, -0.03, 0.82]), dtype=np.float32
    ).reshape(-1)[:3]
    phase_arr = np.array([np.clip(phase, 0.0, 1.0)], dtype=np.float32)
    obj_vec = np.concatenate([cheese_pos, bowl_pos, phase_arr], axis=0).astype(np.float32)

    return {
        "robot0_eef_pos": eef_pos,
        "robot0_gripper_qpos": gripper_qpos,
        "object": obj_vec,
    }


def predict_action(policy, policy_obs: dict) -> np.ndarray:
    """Run RolloutPolicy inference and return a clipped 7-DoF action."""
    try:
        raw_action = policy(ob=policy_obs)
    except Exception:
        batched_obs = {k: v[None, ...] for k, v in policy_obs.items()}
        raw_action = policy(ob=batched_obs)

    if isinstance(raw_action, torch.Tensor):
        raw_action = raw_action.detach().cpu().numpy()
    action = np.asarray(raw_action, dtype=np.float32).reshape(-1)

    if action.shape[0] < 7:
        padded = np.zeros(7, dtype=np.float32)
        padded[: action.shape[0]] = action
        action = padded
    return np.clip(action[:7], -1.0, 1.0)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained imitation learning policy in LIBERO."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to trained policy checkpoint (.pth).",
    )
    parser.add_argument(
        "--bddl",
        type=Path,
        default=REPO_ROOT / "assets" / "custom_bowl_pick_place.bddl",
        help="Path to BDDL task definition file.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Number of independent evaluation episodes.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=40,
        help="Maximum steps per rollout episode.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base random seed.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not args.bddl.exists():
        raise FileNotFoundError(f"BDDL file not found: {args.bddl}")

    device = torch.device("cpu")
    policy, _ = policy_from_checkpoint(ckpt_path=str(args.checkpoint), device=device)

    env = OffScreenRenderEnv(
        bddl_file_name=str(args.bddl),
        camera_heights=128,
        camera_widths=128,
    )

    successes = 0
    total_rewards = []

    try:
        for ep in range(args.episodes):
            env.seed(args.seed + ep)
            obs = env.reset()
            policy.start_episode()

            ep_reward = 0.0
            ep_success = False
            start_eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(-1)[:3].copy()
            end_eef = start_eef.copy()
            gripper_cmds = []

            denom = float(max(1, args.max_steps - 1))
            for step_idx in range(args.max_steps):
                phase = step_idx / denom
                policy_obs = build_policy_obs(obs, phase=phase)
                action = predict_action(policy, policy_obs)
                gripper_cmds.append(float(action[6]))
                obs, reward, done, info = env.step(action)
                end_eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(-1)[:3].copy()

                ep_reward += float(reward)
                if bool(info.get("success", False)) or float(reward) >= 1.0:
                    ep_success = True
                if done or ep_success:
                    break

            eef_disp = float(np.linalg.norm(end_eef - start_eef))
            mean_grip = float(np.mean(gripper_cmds)) if gripper_cmds else 0.0
            c_pos = np.asarray(obs.get("cream_cheese_1_pos", [0.109, 0.107, 0.935]), dtype=np.float32).reshape(-1)[:3]
            b_pos = np.asarray(obs.get("akita_black_bowl_1_pos", [-0.088, -0.040, 0.970]), dtype=np.float32).reshape(-1)[:3]
            d_cheese = float(np.linalg.norm(end_eef - c_pos))
            d_bowl = float(np.linalg.norm(end_eef - b_pos))
            successes += int(ep_success)
            total_rewards.append(ep_reward)
            print(
                f"Episode {ep + 1}/{args.episodes}: "
                f"reward={ep_reward:.3f} success={ep_success} "
                f"eef_disp={eef_disp:.3f}m mean_grip={mean_grip:+.2f} "
                f"end_eef={np.round(end_eef, 3).tolist()} d_cheese={d_cheese:.3f}m d_bowl={d_bowl:.3f}m"
            )
    finally:
        env.close()

    mean_reward = float(np.mean(total_rewards)) if total_rewards else 0.0
    success_rate = (successes / args.episodes * 100.0) if args.episodes > 0 else 0.0
    print(
        f"\nSummary ({args.episodes} episodes): "
        f"success_rate={success_rate:.1f}% ({successes}/{args.episodes}), "
        f"mean_reward={mean_reward:.3f}"
    )


if __name__ == "__main__":
    main()
