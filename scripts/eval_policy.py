"""Independent policy evaluation entry point for LIBERO rollouts."""

import argparse
from pathlib import Path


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
        "--episodes",
        type=int,
        default=10,
        help="Number of independent evaluation episodes.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    print(f"Checkpoint : {args.checkpoint} (exists={args.checkpoint.exists()})")
    print(f"Episodes   : {args.episodes}")
    print("Load policy checkpoint and step LIBERO OffScreenRenderEnv without scripted assistance.")


if __name__ == "__main__":
    main()
