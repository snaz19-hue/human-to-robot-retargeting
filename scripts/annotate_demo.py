import cv2
import csv
import os
import sys

REQUIRED_EVENTS = {
    '1': "first_contact_estimated",
    '2': "grasp_established_estimated",
    '3': "lift_estimated",
    '4': "transport_estimated",
    '5': "placement_approach",
    '6': "release_estimated",
    '7': "release_confirmed"
}

# Reverse mapping for display
EVENT_TO_KEY = {v: k for k, v in REQUIRED_EVENTS.items()}

def resolve_video_path(video_path):
    """
    Safely resolves the video path while preserving the actual filesystem names
    (including colons) and verifying existence using os.path.exists().
    """
    # If a relative or virtual path is provided, construct the absolute path
    # to the project root where the folders with colons actually reside.
    project_root = "/Users/saleh/Desktop/ML/human-to-robot-retargeting:"

    # If the path is already absolute and exists, use it directly
    if os.path.exists(video_path):
        return video_path

    # Clean any accidental slash duplication or relative prefix if necessary,
    # and map to the exact folder structure on disk containing colons.
    clean_name = os.path.basename(video_path)

    # Candidate 1: Direct absolute path using the project root with colons
    candidate_1 = os.path.join(project_root, "data:/raw_videos:", clean_name)
    if os.path.exists(candidate_1):
        return candidate_1

    # Candidate 2: If video_path itself was relative like 'data/raw_videos/IMG_1523.MOV'
    # map it to the colon-denominated folder structure
    if "raw_videos" in video_path and not ":" in video_path:
        candidate_2 = os.path.join(project_root, "data:/raw_videos:", clean_name)
        if os.path.exists(candidate_2):
            return candidate_2

    # Fallback to whatever was passed if it somehow exists
    if os.path.exists(video_path):
        return video_path

    return None

def inspect_video_fps(video_path):
    resolved_path = resolve_video_path(video_path)
    if not resolved_path or not os.path.exists(resolved_path):
        print(f"Error: Resolved video path does not exist: {resolved_path}")
        return None, None

    cap = cv2.VideoCapture(resolved_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {resolved_path}")
        return None, None

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, frame_count

def run_annotator(demo_id, video_path):
    resolved_video_path = resolve_video_path(video_path)
    if not resolved_video_path or not os.path.exists(resolved_video_path):
        print(f"ERROR: Video path could not be resolved or does not exist: {video_path}")
        return False

    output_path = f"data:/annotations:/demonstration_{demo_id:03d}_events.csv"
    real_output_path = output_path.replace("data:/annotations:", "data/annotations")

    # Safety Check: Never overwrite existing annotations
    if os.path.exists(real_output_path):
        print(f"ERROR: Annotation file already exists at {real_output_path}. Aborting to prevent overwrite.")
        return False

    fps, total_frames = inspect_video_fps(resolved_video_path)
    if fps is None:
        return False

    print(f"Inspecting video: {resolved_video_path}")
    print(f"  FPS: {fps}")
    print(f"  Total Frames: {total_frames}")

    # Enforce 60 FPS standard or require review
    if abs(fps - 60.0) > 0.5:
        print(f"WARNING: Video FPS is {fps:.2f} (not 60.0).")
        response = input("Do you want to proceed using actual FPS for timestamps? (y/n): ")
        if response.lower() != 'y':
            print("Annotation aborted by user due to FPS mismatch.")
            return False
        timestamp_fps = fps
    else:
        timestamp_fps = 60.0

    cap = cv2.VideoCapture(resolved_video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {resolved_video_path}")
        return False

    current_frame = 0
    paused = True
    annotations = {}  # event_name -> frame_number

    print("\n--- CONTROLS ---")
    print("Spacebar: Pause / Resume")
    print("Right Arrow / d: Step forward 1 frame")
    print("Left Arrow / a: Step backward 1 frame")
    print(". (Period): Jump forward 10 frames")
    print(", (Comma): Jump backward 10 frames")
    print("Keys 1-7: Assign event to current frame")
    print("s: Review, Edit and Save")
    print("q: Quit without saving")
    print("----------------\n")

    while cap.isOpened():
        if not paused:
            ret, frame = cap.read()
            if not ret:
                paused = True
                cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames - 1)
                continue
            current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
            ret, frame = cap.read()
            if not ret:
                break

        # Display overlay info on frame
        display_frame = frame.copy()
        cv2.putText(display_frame, f"Frame: {current_frame}/{total_frames}", (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(display_frame, f"Status: {'PAUSED' * paused + 'PLAYING' * (not paused)}", (30, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255) if paused else (0, 255, 0), 2)
        cv2.putText(display_frame, f"Assigned Events: {len(annotations)}/7", (30, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        cv2.imshow(f"Annotation Tool - Demo {demo_id:03d}", display_frame)

        wait_time = 1 if not paused else 0
        key = cv2.waitKey(wait_time) & 0xFF

        # Handle case where no key is pressed (-1 or 255 depending on OpenCV version)
        if key == 255 or key == 65535 or key < 0:
            continue

        if key == ord('q'):  # Quit
            print("Exiting without saving.")
            cap.release()
            cv2.destroyAllWindows()
            return False

        elif key == ord(' '):  # Spacebar: toggle pause
            paused = not paused

        elif key == 83 or key == ord('d'):  # Step forward
            paused = True
            current_frame = min(total_frames - 1, current_frame + 1)

        elif key == 81 or key == ord('a'):  # Step backward
            paused = True
            current_frame = max(0, current_frame - 1)

        elif key == ord('.'):  # Jump forward 10
            paused = True
            current_frame = min(total_frames - 1, current_frame + 10)

        elif key == ord(','):  # Jump backward 10
            paused = True
            current_frame = max(0, current_frame - 10)

        # Map key codes for numeric keys 1-7 (supporting both character and key codes if needed)
        elif key in [ord(k) for k in REQUIRED_EVENTS.keys()]:
            char_key = chr(key)
            event_name = REQUIRED_EVENTS[char_key]
            annotations[event_name] = current_frame
            print(f"[ASSIGNED] Frame {current_frame} -> {event_name}")

        elif key == ord('s'):  # Review and Edit Screen
            paused = True
            cap.release()
            cv2.destroyAllWindows()

            # Interactive Review Loop
            while True:
                print("\n" + "="*50)
                print("--- INTERACTIVE REVIEW SCREEN ---")
                print("="*50)

                ordered_keys = sorted(REQUIRED_EVENTS.keys())
                event_list = []
                for idx, k in enumerate(ordered_keys, 1):
                    ev_name = REQUIRED_EVENTS[k]
                    if ev_name in annotations:
                        frm = annotations[ev_name]
                        ts = frm / timestamp_fps
                        print(f"  [{idx}] {ev_name}: Frame {frm} (Timestamp: {ts:.4f}s)")
                        event_list.append((idx, ev_name, frm))
                    else:
                        print(f"  [{idx}] {ev_name}: [NOT SET]")
                        event_list.append((idx, ev_name, None))

                print("-"*50)
                print("Options:")
                print("  [e <num>] : Edit frame number for event <num>")
                print("  [d <num>] : Delete event <num>")
                print("  [r]       : Return to video annotation")
                print("  [c]       : Cancel and exit without saving")
                print("  [save]    : Confirm and save annotations")
                print("="*50)

                choice = input("Enter choice: ").strip().lower()

                if choice == 'save':
                    # Final safety check before writing
                    if len(annotations) == 0:
                        print("[ERROR] No annotations to save.")
                        continue

                    os.makedirs(os.path.dirname(real_output_path), exist_ok=True)
                    with open(real_output_path, mode='w', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow(['frame', 'timestamp', 'event'])
                        for k in ordered_keys:
                            ev_name = REQUIRED_EVENTS[k]
                            if ev_name in annotations:
                                frm = annotations[ev_name]
                                ts = frm / timestamp_fps
                                writer.writerow([frm, ts, ev_name])
                    print(f"SUCCESS: Annotations securely saved to {real_output_path}")
                    return True

                elif choice == 'c':
                    print("Annotation cancelled. Exiting without saving.")
                    return False

                elif choice == 'r':
                    print("Returning to video annotation...")
                    cap = cv2.VideoCapture(resolved_video_path)
                    break

                elif choice.startswith('e '):
                    try:
                        parts = choice.split()
                        target_idx = int(parts[1])
                        matching = [item for item in event_list if item[0] == target_idx]
                        if matching:
                            _, ev_name, _ = matching[0]
                            new_frm_str = input(f"Enter new frame number for {ev_name}: ").strip()
                            new_frm = int(new_frm_str)
                            if 0 <= new_frm < total_frames:
                                annotations[ev_name] = new_frm
                                print(f"[UPDATED] {ev_name} set to frame {new_frm}")
                            else:
                                print(f"[ERROR] Frame must be between 0 and {total_frames - 1}")
                        else:
                            print("[ERROR] Invalid event number.")
                    except ValueError:
                        print("[ERROR] Invalid format. Use 'e <number>', e.g., 'e 1'")

                elif key == ord('d') or choice.startswith('d '):  # Note: corrected check
                    try:
                        parts = choice.split()
                        target_idx = int(parts[1])
                        matching = [item for item in event_list if item[0] == target_idx]
                        if matching:
                            _, ev_name, _ = matching[0]
                            if ev_name in annotations:
                                del annotations[ev_name]
                                print(f"[DELETED] Removed {ev_name}")
                            else:
                                print("[INFO] Event was not set.")
                        else:
                            print("[ERROR] Invalid event number.")
                    except ValueError:
                        print("[ERROR] Invalid format. Use 'd <number>', e.g., 'd 2'")
                else:
                    print("[INVALID CHOICE] Please select a valid option.")

    cap.raisers() if hasattr(cap, 'raisers') else cap.release()
    cv2.destroyAllWindows()
    return False

if __name__ == "__main__":
    print("annotate_demo.py loaded successfully.")
