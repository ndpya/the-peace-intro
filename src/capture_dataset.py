import cv2
import mediapipe as mp
import time
import csv
import os

from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

MODEL_PATH = "src/hand_landmarker.task"
OUTPUT_CSV = "data/labeled/gestures.csv"

GESTURE_LABELS = {
    ord('1'): "open_hand", # "-ayy"
    ord('2'): "closed_hand", # "-mm"
    ord('3'): "peace", # "-ah"
    ord('4'): "pinch", # "-ee"
}

os.makedirs("data/labeled", exist_ok=True)

# set up csv file
file_exists = os.path.isfile(OUTPUT_CSV)
csv_file = open(OUTPUT_CSV, mode='a', newline='')
csv_writer = csv.writer(csv_file)

if not file_exists:
    header = ["label"]
    for i in range(21):
        header += [f"x{i}", f"y{i}", f"z{i}"]
    csv_writer.writerow(header)
    
# mediapipe setup
base_options = BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)
landmarker = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("error: could not open webcam")
    exit()
    
start_time = time.time()
current_gesture = None
sample_counts = {label: 0 for label in GESTURE_LABELS.values()}

print("Controls:")
print("  1-4       -> select gesture to record")
print("  SPACE     -> capture a sample for the selected gesture")
print("  q         -> quit")
print()

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue
    
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    timestamp_ms = int((time.time() - start_time) * 1000)
    result = landmarker.detect_for_video(mp_image, timestamp_ms)
    
    landmarks_flat = None
    if result.hand_landmarks:
        hand_landmarks = result.hand_landmarks[0]
        landmarks_flat = []
        
        for lm in hand_landmarks:
            landmarks_flat.extend([lm.x, lm.y, lm.z])

        # draw points
        h, w, _ = frame.shape
        for lm in hand_landmarks:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2. circle(frame, (cx, cy), 4, (0, 255, 0), -1)
            
    # status text overlay
    status = f"Selected: {current_gesture or 'None'}"
    cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    y_offset = 60
    for label, count in sample_counts.items():
        cv2.putText(frame, f"{label}: {count}", (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        y_offset += 25
    
    cv2.imshow('Gesture Dataset Capture', frame)
    key = cv2.waitKey(5) & 0xFF
    
    if key == ord('q'):
        break
    elif key in GESTURE_LABELS:
        current_gesture = GESTURE_LABELS[key]
        print(f"Selected gesture: {current_gesture}")
    elif key == ord(' '):
        if current_gesture is None:
            print("No gesture selected — press 1-4 first.")
        elif landmarks_flat is None:
            print("No hand detected — try again.")
        else:
            csv_writer.writerow([current_gesture] + landmarks_flat)
            csv_file.flush()
            sample_counts[current_gesture] += 1
            print(f"Captured sample for {current_gesture} (total: {sample_counts[current_gesture]})")
            
landmarker.close()
cap.release()
cv2.destroyAllWindows()
csv_file.close()
print("\nFinal counts:", sample_counts)
