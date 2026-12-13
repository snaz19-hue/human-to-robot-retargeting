import os
import pandas as pd
import numpy as np

PROJECT_ROOT = "/Users/saleh/Desktop/ML/human-to-robot-retargeting:"
EXPECTED_DEMOS = [i for i in range(1, 19) if i != 14]

# MediaPipe Hand Landmark Columns (21 landmarks * 3 coords + frame/timestamp/detected)
LANDMARK_COLS = [f"landmark_{i}_{c}" for i in range(21) for c in ['x', 'y', 'z']]
REQUIRED_COLUMNS = ['frame', 'timestamp', 'hand_detected'] + LANDMARK_COLS

def validate_trajectories():
    print("--- DATASET VALIDATION: TRAJECTORIES ---")
    processed_dir = os.path.join(PROJECT_ROOT, "data:/processed:")

    # Check separate local trajectory
    demo_001_local = os.path.join(processed_dir, "demonstration_001_trajectory.csv")
    if os.path.exists(demo_001_local):
        print(f"[FOUND] Existing local trajectory: demonstration_001_trajectory.csv")
        _validate_file(demo_001_local, "demonstration_001_trajectory.csv")
    else:
        print(f"[MISSING] Existing local trajectory: demonstration_001_trajectory.csv")

    # Check cleaned trajectories from Colab
    for i in EXPECTED_DEMOS:
        f_name = f"demonstration_{i:03d}_clean.csv"
        f_path = os.path.join(processed_dir, f_name)

        if not os.path.exists(f_path):
            print(f"[MISSING] Cleaned trajectory: {f_name}")
            continue

        _validate_file(f_path, f_name)

def _validate_file(f_path, label):
    try:
        df = pd.read_csv(f_path)

        # 1. Validate Columns
        actual_cols = list(df.columns)
        missing_cols = [c for c in REQUIRED_COLUMNS if c not in actual_cols]

        if missing_cols:
            print(f"  [ERROR] {label}: Missing columns: {missing_cols}")
            return

        # 2. Frame Ordering and Duplicates
        if not df['frame'].is_monotonic_increasing:
            print(f"  [ERROR] {label}: Frames are not monotonic.")
        if df['frame'].duplicated().any():
            print(f"  [ERROR] {label}: Duplicate frames detected.")

        # 3. Hand Detection Rates
        total_frames = len(df)
        detected_frames = df['hand_detected'].sum()
        detection_rate = (detected_frames / total_frames) * 100 if total_frames > 0 else 0

        # 4. Unexpected Missing Values (excluding landmarks where hand_detected is False)
        # Check frame, timestamp, hand_detected for NaNs
        critical_nans = df[['frame', 'timestamp', 'hand_detected']].isnull().sum().sum()

        # Check landmarks only when hand_detected is True
        landmark_nans = 0
        if detected_frames > 0:
            landmark_nans = df[df['hand_detected'] == True][LANDMARK_COLS].isnull().sum().sum()

        status = "OK" if critical_nans == 0 and landmark_nans == 0 else "WARNING"
        print(f"  [{status}] {label} | Frames: {total_frames} | Det: {detection_rate:.1f}% | Latent NaNs: {landmark_nans}")

    except Exception as e:
        print(f"  [ERROR] {label}: Could not read or process file: {str(e)}")

def validate_annotations():
    print("\n--- DATASET VALIDATION: ANNOTATIONS ---")
    annot_dir = os.path.join(PROJECT_ROOT, "data:/annotations:")

    if not os.path.exists(annot_dir):
        # Annotations folder might not exist yet if not migrated
        print(f"[INFO] Annotations directory not found at {annot_dir}")
        return

    for i in EXPECTED_DEMOS:
        f_name = f"demonstration_{i:03d}_events.csv"
        f_path = os.path.join(annot_dir, f_name)

        if os.path.exists(f_path):
            try:
                df = pd.read_csv(f_path)
                print(f"  [OK] Annotation found: {f_name} ({len(df)} events)")
            except Exception as e:
                print(f"  [ERROR] {f_name}: Error reading: {str(e)}")
        else:
            print(f"  [MISSING] Annotation: {f_name}")

if __name__ == "__main__":
    validate_trajectories()
    validate_annotations()
