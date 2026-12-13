
"""Inspect hand landmark CSV trajectories and extract basic retargeting signals."""

import argparse
import csv
import math
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Inspect hand landmark CSV and compute wrist & pinch signals."
    )
    parser.add_argument("csv_path", type=Path, help="Path to a demonstration CSV file.")
    parser.add_argument(
        "--require-detected",
        action="store_true",
        help="Only keep rows where hand_detected is TRUE/1.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of sample rows to print.",
    )
    return parser.parse_args()


def get_xyz(row_map, idx):
    return (
        float(row_map[f"landmark_{idx}_x"]),
        float(row_map[f"landmark_{idx}_y"]),
        float(row_map[f"landmark_{idx}_z"]),
    )


def dist3(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def main():
    args = parse_args()
    with args.csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        valid_rows = []
        for row in reader:
            detected = str(row.get("hand_detected", "")).strip().lower() in {"true", "1", "yes"}
            if args.require_detected and not detected:
                continue
            valid_rows.append((row, detected))

    print(f"File       : {args.csv_path}")
    print(f"Kept rows  : {len(valid_rows)}")

    prev_wrist = None
    for i, (row, detected) in enumerate(valid_rows[: args.limit]):
        wrist = get_xyz(row, 0)
        thumb_tip = get_xyz(row, 4)
        index_tip = get_xyz(row, 8)
        pinch_dist = dist3(thumb_tip, index_tip)

        if prev_wrist is not None:
            dw = tuple(round(wrist[k] - prev_wrist[k], 5) for k in range(3))
        else:
            dw = (0.0, 0.0, 0.0)
        prev_wrist = wrist

        print(
            f"idx={i} frame={row.get('frame')} t={row.get('timestamp')} "
            f"det={detected} wrist={tuple(round(v, 4) for v in wrist)} "
            f"d_wrist={dw} pinch={pinch_dist:.4f}"
        )


if __name__ == "__main__":
    main()
