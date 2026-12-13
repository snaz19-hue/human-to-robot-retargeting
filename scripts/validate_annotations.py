
import pandas as pd
import os

REQUIRED_EVENTS = [
    "first_contact_estimated",
    "grasp_established_estimated",
    "lift_estimated",
    "transport_estimated",
    "placement_approach",
    "release_estimated",
    "release_confirmed"
]

def validate_annotations(file_path):
    print(f"Validating: {file_path}")
    if not os.path.exists(file_path):
        print("  [ERROR] File does not exist.")
        return

    df = pd.read_csv(file_path)

    # 1. Schema Check
    if list(df.columns) != ['frame', 'timestamp', 'event']:
        print("  [ERROR] Incorrect CSV columns.")
        return

    # 2. Timestamp Calculation Check
    expected_ts = df['frame'] / 60.0
    if not df['timestamp'].equals(expected_ts):
        print("  [WARNING] Timestamps do not match frame/60.0 calculation.")

    # 3. Event Sequence and Missing Events
    events = df['event'].tolist()
    missing = [e for e in REQUIRED_EVENTS if e not in events]
    if missing:
        print(f"  [WARNING] Missing events: {missing}")

    # Check order
    indices = {e: events.index(e) for e in events if e in REQUIRED_EVENTS}
    last_idx = -1
    for e in REQUIRED_EVENTS:
        if e in indices:
            if indices[e] < last_idx:
                print(f"  [ERROR] Event {e} out of sequence.")
            last_idx = indices[e]

    # 4. Duplicate Check
    if df['event'].duplicated().any():
        print("  [WARNING] Duplicate events found.")

if __name__ == "__main__":
    # Placeholder for running validation on specific files
    pass

