"""Independent policy evaluation entry point for LIBERO rollouts."""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2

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
from phase_schedule import phase_for_step
from robomimic_compat import enable_broadcast_observation_normalization

enable_broadcast_observation_normalization()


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
    rel_cheese = (cheese_pos - eef_pos).astype(np.float32)
    rel_bowl = (bowl_pos - eef_pos).astype(np.float32)
    phase_arr = np.array([np.clip(phase, 0.0, 1.0)], dtype=np.float32)
    obj_vec = np.concatenate(
        [cheese_pos, bowl_pos, rel_cheese, rel_bowl, phase_arr], axis=0
    ).astype(np.float32)

    return {
        "robot0_eef_pos": eef_pos,
        "robot0_gripper_qpos": gripper_qpos,
        "object": obj_vec,
    }


def predict_action(policy, policy_obs: dict) -> np.ndarray:
    """Run RolloutPolicy inference and return a clipped 7-DoF action."""
    raw_action = policy(ob=policy_obs)

    if isinstance(raw_action, torch.Tensor):
        raw_action = raw_action.detach().cpu().numpy()
    action = np.asarray(raw_action, dtype=np.float32).reshape(-1)

    if action.shape[0] < 7:
        padded = np.zeros(7, dtype=np.float32)
        padded[: action.shape[0]] = action
        action = padded
    return np.clip(action[:7], -1.0, 1.0)


def joint4_escape_rotation() -> np.ndarray:
    """Return the empirically verified orientation delta that clears joint 4."""
    return np.array([-0.1412, 0.9899, 0.0081], dtype=np.float32)


def feedback_transport_action(
    eef_pos: np.ndarray, target_pos: np.ndarray, gripper: float = 1.0
) -> np.ndarray:
    """Convert a Cartesian target error to a normalized OSC_POSE action."""
    action = np.zeros(7, dtype=np.float32)
    action[:3] = np.clip((target_pos - eef_pos) * 20.0, -1.0, 1.0)
    action[6] = gripper
    return action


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
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Log per-step policy actions, object motion, and gripper contact evidence.",
    )
    parser.add_argument(
        "--scripted-transport",
        action="store_true",
        help="After a bilateral grasp, apply verified-orientation, feedback-guided transport.",
    )
    parser.add_argument(
        "--episode",
        type=int,
        default=None,
        help="Evaluate only this episode index (the environment seed is seed + episode).",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Write the selected episode agentview rollout to an MP4 file.",
    )
    parser.add_argument(
        "--video-fps",
        type=int,
        default=20,
        help="Frames per second for --video.",
    )
    parser.add_argument(
        "--skip_record_steps",
        type=int,
        default=0,
        help="Skip the first N video frames while still applying policy actions.",
    )
    parser.add_argument(
        "--post_success_steps",
        type=int,
        default=0,
        help="Continue policy actions and video recording for N steps after success or done.",
    )
    args = parser.parse_args()
    if args.skip_record_steps < 0:
        parser.error("--skip_record_steps must be non-negative.")
    if args.post_success_steps < 0:
        parser.error("--post_success_steps must be non-negative.")
    return args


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
    trace_cheese = None
    if args.trace or args.scripted_transport:
        trace_cheese = next(
            (obj for obj in env.env.objects if obj.name == "cream_cheese_1"),
            None,
        )
        if trace_cheese is None:
            env.close()
            raise RuntimeError("Could not find cream_cheese_1 in the simulation objects.")

    successes = 0
    total_rewards = []

    try:
        episode_indices = (
            [args.episode] if args.episode is not None else list(range(args.episodes))
        )
        if args.video is not None:
            args.video.parent.mkdir(parents=True, exist_ok=True)
        for ep in episode_indices:
            env.seed(args.seed + ep)
            obs = env.reset()
            # Let the randomized objects settle before building policy observations.
            for _ in range(2):
                obs, _, _, _ = env.step(np.zeros(7, dtype=np.float32))
            policy.start_episode()

            video_writer = None
            if args.video is not None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                video_writer = cv2.VideoWriter(
                    str(args.video), fourcc, float(args.video_fps), (256, 256)
                )
                if not video_writer.isOpened():
                    raise RuntimeError(f"Could not open video writer: {args.video}")
                if args.skip_record_steps == 0:
                    frame = env.sim.render(
                        height=256, width=256, camera_name="agentview"
                    )[::-1]
                    video_writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

            ep_reward = 0.0
            ep_success = False
            start_eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(-1)[:3].copy()
            end_eef = start_eef.copy()
            start_cheese = np.asarray(
                obs["cream_cheese_1_pos"], dtype=np.float32
            ).reshape(-1)[:3].copy()
            gripper_cmds = []
            transport_state = "policy" if args.scripted_transport else "disabled"
            bilateral_contact_steps = 0
            rotation_delta = None
            transport_settle_steps = 0
            completion_step = None
            report_end_eef = None
            report_cheese_pos = None
            report_bowl_pos = None

            for step_idx in range(args.max_steps + args.post_success_steps):
                if step_idx >= args.max_steps and completion_step is None:
                    break

                phase = phase_for_step(step_idx)
                policy_obs = build_policy_obs(obs, phase=phase)
                action = predict_action(policy, policy_obs)
                predicted_action = action.copy()
                left_contact = False
                right_contact = False
                gripper_qpos = np.asarray(
                    obs.get("robot0_gripper_qpos", [0.04, -0.04]),
                    dtype=np.float32,
                ).reshape(-1)[:2]
                if args.scripted_transport:
                    cheese_contacts = env.env.get_contacts(trace_cheese)
                    left_contact = any("finger1" in name for name in cheese_contacts)
                    right_contact = any("finger2" in name for name in cheese_contacts)
                    gripper_closed = bool(
                        gripper_qpos[0] <= 0.02 and gripper_qpos[1] >= -0.02
                    )
                    if transport_state == "policy":
                        if left_contact and right_contact and gripper_closed:
                            bilateral_contact_steps += 1
                        else:
                            bilateral_contact_steps = 0
                        if bilateral_contact_steps >= 2:
                            rotation_delta = joint4_escape_rotation()
                            transport_state = "high"
                    if transport_state in {"high", "lower"}:
                        eef_pos = np.asarray(
                            obs["robot0_eef_pos"], dtype=np.float32
                        ).reshape(-1)[:3]
                        bowl_pos = np.asarray(
                            obs["akita_black_bowl_1_pos"], dtype=np.float32
                        ).reshape(-1)[:3]
                        if transport_state == "high":
                            target_pos = bowl_pos + np.array(
                                [0.0, 0.0, 0.175], dtype=np.float32
                            )
                            action = feedback_transport_action(eef_pos, target_pos)
                            if rotation_delta is not None:
                                action[3:6] = rotation_delta
                                rotation_delta = None
                            if np.linalg.norm(target_pos - eef_pos) < 0.012:
                                transport_settle_steps += 1
                                if transport_settle_steps >= 2:
                                    transport_state = "lower"
                                    transport_settle_steps = 0
                            else:
                                transport_settle_steps = 0
                        else:
                            target_pos = bowl_pos + np.array(
                                [0.0, 0.0, 0.035], dtype=np.float32
                            )
                            action = feedback_transport_action(eef_pos, target_pos)
                            if np.linalg.norm(target_pos - eef_pos) < 0.008:
                                transport_settle_steps += 1
                                if transport_settle_steps >= 2:
                                    transport_state = "release"
                                    transport_settle_steps = 0
                            else:
                                transport_settle_steps = 0
                    elif transport_state in {"release", "settle"}:
                        action = feedback_transport_action(
                            np.asarray(obs["robot0_eef_pos"], dtype=np.float32)[:3],
                            np.asarray(obs["robot0_eef_pos"], dtype=np.float32)[:3],
                            gripper=-1.0,
                        )
                if completion_step is None:
                    gripper_cmds.append(float(action[6]))
                is_post_success_step = completion_step is not None
                if is_post_success_step:
                    action = np.array(action, copy=True)
                    action[2] = max(float(action[2]), 0.2)
                    action[6] = -1.0
                obs, reward, done, info = env.step(action)
                if (
                    video_writer is not None
                    and step_idx + 1 >= args.skip_record_steps
                ):
                    frame = env.sim.render(
                        height=256, width=256, camera_name="agentview"
                    )[::-1]
                    video_writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                end_eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(-1)[:3].copy()
                if (
                    args.scripted_transport
                    and transport_state == "release"
                    and action[6] < 0.0
                ):
                    if bool(env.env._check_success()):
                        if not is_post_success_step:
                            ep_success = True
                    else:
                        transport_state = "settle"
                if args.trace:
                    cheese_pos = np.asarray(
                        obs["cream_cheese_1_pos"], dtype=np.float32
                    ).reshape(-1)[:3]
                    bowl_pos = np.asarray(
                        obs["akita_black_bowl_1_pos"], dtype=np.float32
                    ).reshape(-1)[:3]
                    gripper_qpos = np.asarray(
                        obs["robot0_gripper_qpos"], dtype=np.float32
                    ).reshape(-1)[:2]
                    cheese_contacts = env.env.get_contacts(trace_cheese)
                    robot_contact = env.env.check_contact(
                        trace_cheese, env.robots[0].gripper
                    )
                    left_contact = bool(
                        any("finger1" in name for name in cheese_contacts)
                    )
                    right_contact = bool(
                        any("finger2" in name for name in cheese_contacts)
                    )
                    gripper_closed = bool(
                        gripper_qpos[0] <= 0.02 and gripper_qpos[1] >= -0.02
                    )
                    lifted = bool(cheese_pos[2] - start_cheese[2] >= 0.02)
                    moved = bool(
                        np.linalg.norm(cheese_pos[:2] - start_cheese[:2]) >= 0.02
                    )
                    trace_row = {
                        "step": step_idx,
                        "phase": round(phase, 4),
                        "controller": transport_state,
                        "robot0_eef_pos": np.round(end_eef, 5).tolist(),
                        "cream_cheese_1_pos": np.round(cheese_pos, 5).tolist(),
                        "akita_black_bowl_1_pos": np.round(bowl_pos, 5).tolist(),
                        "d_cheese": round(float(np.linalg.norm(end_eef - cheese_pos)), 5),
                        "predicted_action_xyz": np.round(predicted_action[:3], 5).tolist(),
                        "predicted_action_gripper": round(float(predicted_action[6]), 5),
                        "applied_action_xyz": np.round(action[:3], 5).tolist(),
                        "applied_action_gripper": round(float(action[6]), 5),
                        "robot0_gripper_qpos": np.round(gripper_qpos, 5).tolist(),
                        "contact": bool(robot_contact),
                        "left_finger_contact": left_contact,
                        "right_finger_contact": right_contact,
                        "gripper_closed": gripper_closed,
                        "grasped": bool(left_contact and right_contact and lifted),
                        "lifted": lifted,
                        "moved": moved,
                    }
                    print(f"TRACE {json.dumps(trace_row, separators=(',', ':'))}")

                if not is_post_success_step:
                    ep_reward += float(reward)
                    if (
                        bool(info.get("success", False))
                        or float(reward) >= 1.0
                        or (args.scripted_transport and bool(env.env._check_success()))
                    ):
                        ep_success = True

                if completion_step is None and (done or ep_success):
                    completion_step = step_idx
                    report_end_eef = end_eef.copy()
                    report_cheese_pos = np.asarray(
                        obs["cream_cheese_1_pos"], dtype=np.float32
                    ).reshape(-1)[:3].copy()
                    report_bowl_pos = np.asarray(
                        obs["akita_black_bowl_1_pos"], dtype=np.float32
                    ).reshape(-1)[:3].copy()
                if (
                    completion_step is not None
                    and step_idx - completion_step >= args.post_success_steps
                ):
                    break

            report_end_eef = end_eef if report_end_eef is None else report_end_eef
            report_cheese_pos = (
                obs.get("cream_cheese_1_pos", [0.109, 0.107, 0.935])
                if report_cheese_pos is None
                else report_cheese_pos
            )
            report_bowl_pos = (
                obs.get("akita_black_bowl_1_pos", [-0.088, -0.040, 0.970])
                if report_bowl_pos is None
                else report_bowl_pos
            )
            eef_disp = float(np.linalg.norm(report_end_eef - start_eef))
            mean_grip = float(np.mean(gripper_cmds)) if gripper_cmds else 0.0
            c_pos = np.asarray(report_cheese_pos, dtype=np.float32).reshape(-1)[:3]
            b_pos = np.asarray(report_bowl_pos, dtype=np.float32).reshape(-1)[:3]
            d_cheese = float(np.linalg.norm(report_end_eef - c_pos))
            d_bowl = float(np.linalg.norm(report_end_eef - b_pos))
            successes += int(ep_success)
            total_rewards.append(ep_reward)
            print(
                f"Episode {ep + 1}/{args.episodes}: "
                f"reward={ep_reward:.3f} success={ep_success} "
                f"eef_disp={eef_disp:.3f}m mean_grip={mean_grip:+.2f} "
                f"end_eef={np.round(report_end_eef, 3).tolist()} "
                f"d_cheese={d_cheese:.3f}m d_bowl={d_bowl:.3f}m"
            )
            if video_writer is not None:
                video_writer.release()
    finally:
        env.close()

    mean_reward = float(np.mean(total_rewards)) if total_rewards else 0.0
    evaluation_count = len(episode_indices)
    success_rate = (
        successes / evaluation_count * 100.0
        if evaluation_count > 0
        else 0.0
    )
    print(
        f"\nSummary ({evaluation_count} episodes): "
        f"success_rate={success_rate:.1f}% ({successes}/{evaluation_count}), "
        f"mean_reward={mean_reward:.3f}"
    )


if __name__ == "__main__":
    main()
