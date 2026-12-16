import csv
import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "raw" / "processed"
ANNOTATION_DIR = PROJECT_ROOT / "data" / "raw" / "baseline"
EXPECTED_DEMOS = range(1, 19)

LANDMARK_COLS = [f"landmark_{i}_{c}" for i in range(21) for c in ("x", "y", "z")]
REQUIRED_COLUMNS = ["frame", "timestamp", "hand_detected", *LANDMARK_COLS]


def validate_trajectories():
    print("--- DATASET VALIDATION: TRAJECTORIES ---")
    valid = True

    for demo_id in EXPECTED_DEMOS:
        filename = f"demonstration_{demo_id:03d}_trajectory.csv"
        file_path = PROCESSED_DIR / filename
        if not file_path.is_file():
            print(f"[ERROR] Missing trajectory: {filename}")
            valid = False
            continue
        valid = _validate_file(file_path) and valid

    return valid


def _validate_file(file_path):
    label = file_path.name
    try:
        with file_path.open("r", encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            missing = [
                column
                for column in REQUIRED_COLUMNS
                if column not in (reader.fieldnames or [])
            ]
            if missing:
                print(f"[ERROR] {label}: Missing columns: {missing}")
                return False

            total_frames = 0
            detected_frames = 0
            previous_frame = None
            valid = True
            for row_number, row in enumerate(reader, start=2):
                total_frames += 1
                try:
                    frame = float(row["frame"])
                    timestamp = float(row["timestamp"])
                    if not math.isfinite(frame) or not math.isfinite(timestamp):
                        raise ValueError("non-finite frame or timestamp")
                except (TypeError, ValueError):
                    print(f"[ERROR] {label}:{row_number}: Invalid frame or timestamp.")
                    valid = False
                    continue

                if previous_frame is not None and frame <= previous_frame:
                    print(f"[ERROR] {label}:{row_number}: Frames are not strictly increasing.")
                    valid = False
                previous_frame = frame

                detected_value = row["hand_detected"].strip().lower()
                if detected_value not in {"1", "true", "yes", "0", "false", "no"}:
                    print(f"[ERROR] {label}:{row_number}: Invalid hand_detected value.")
                    valid = False
                    continue
                if detected_value in {"1", "true", "yes"}:
                    detected_frames += 1
                    for column in LANDMARK_COLS:
                        try:
                            value = float(row[column])
                        except (TypeError, ValueError):
                            valid = False
                            break
                        if not math.isfinite(value):
                            valid = False
                            break
                    else:
                        continue
                    print(f"[ERROR] {label}:{row_number}: Missing or invalid detected-hand landmark.")

            if total_frames == 0:
                print(f"[ERROR] {label}: No trajectory rows.")
                return False

            detection_rate = detected_frames / total_frames * 100.0
            status = "OK" if valid else "ERROR"
            print(
                f"[{status}] {label} | Frames: {total_frames} | "
                f"Det: {detection_rate:.1f}%"
            )
            return valid
    except OSError as error:
        print(f"[ERROR] {label}: Could not read file: {error}")
        return False


def validate_annotations():
    print("\n--- DATASET VALIDATION: ANNOTATIONS ---")
    annotation_files = sorted(ANNOTATION_DIR.glob("demonstration_*_events.csv"))
    if not annotation_files:
        print(f"[INFO] No annotation files found in {ANNOTATION_DIR}")
        return True

    valid = True
    for file_path in annotation_files:
        try:
            with file_path.open("r", encoding="utf-8", newline="") as source:
                reader = csv.DictReader(source)
                if reader.fieldnames != ["frame", "timestamp", "event"]:
                    print(f"[ERROR] {file_path.name}: Incorrect CSV columns.")
                    valid = False
                    continue
                event_count = sum(1 for _ in reader)
                print(f"[OK] {file_path.name} ({event_count} events)")
        except OSError as error:
            print(f"[ERROR] {file_path.name}: Could not read file: {error}")
            valid = False
    return valid


if __name__ == "__main__":
    trajectories_valid = validate_trajectories()
    annotations_valid = validate_annotations()
    success = trajectories_valid and annotations_valid
    raise SystemExit(0 if success else 1)
