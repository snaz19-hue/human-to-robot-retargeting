"""Behavioral cloning training entry point for Franka Panda imitation learning."""

import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a Behavioral Cloning policy with robomimic."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/demos.hdf5"),
        help="Path to demonstration dataset (.hdf5 or .npz).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to robomimic BC JSON config file.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate paths and imports without starting training.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    try:
        import robomimic  # noqa: F401
        robomimic_ready = True
    except ImportError:
        robomimic_ready = False

    print(f"Dataset path : {args.dataset} (exists={args.dataset.exists()})")
    print(f"Config path  : {args.config}")
    print(f"robomimic    : {'installed' if robomimic_ready else 'not installed'}")

    if args.dry_run or not args.dataset.exists() or args.config is None:
        print(
            "Ready for Step 3 (Behavioral Cloning). "
            "Provide a valid --dataset and --config (or install robomimic) to launch training."
        )
        return

    from robomimic.config import config_factory
    from robomimic.scripts.train import train as run_robomimic_train
    from scripts.robomimic_compat import enable_broadcast_observation_normalization
    import json

    with open(args.config, "r", encoding="utf-8") as f:
        ext_cfg = json.load(f)

    config = config_factory(algo_name=ext_cfg.get("algo_name", "bc"))
    with config.unlocked():
        config.update(ext_cfg)
        config.train.data = str(args.dataset)

    if config.train.hdf5_normalize_obs:
        enable_broadcast_observation_normalization()

    run_robomimic_train(config, device="cpu")


if __name__ == "__main__":
    main()
