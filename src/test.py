import cv2
import mediapipe as mp
import time

from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

MODEL_PATH = "src/hand_landmarker.task"

base_options = BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
landmarker = vision.HandLandmarker.create_from_options(options)

# default webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()
    
print("Webcam + Mediapipe HandLandmarker running. Press 'q' to quit")
start_time = time.time()

while cap.isOpened():
    success, frame = cap.read()
    if not success: 
        print("Ignoring empty camera frame.")
        continue
    
    # mediapipe takes rgb, opencv outputs bgr
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    timestamp_ms = int((time.time() - start_time) * 1000)
    
    result = landmarker.detect_for_video(mp_image, timestamp_ms)
    # draw landmarks on original bgr frame
    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
                coords = [(lm.x, lm.y, lm.z) for lm in hand_landmarks]
                print(coords[0])
                
    cv2.imshow("MediaPipe HandLandmarker Test", frame)
        
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break
        
landmarker.close()
cap.release()
cv2.destroyAllWindows()