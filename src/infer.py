import cv2
import mediapipe as mp
import time
import numpy as np
import joblib

from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
from utils import normalize_landmarks_array
from pythonosc.udp_client import SimpleUDPClient

MODEL_PATH = "src/hand_landmarker.task"
CLASSIFIER_PATH = "models/gesture_classifier.joblib"

OSC_IP = "127.0.0.1"
OSC_PORT = 9000
osc_client = SimpleUDPClient(OSC_IP, OSC_PORT)

# load trained classifier
model = joblib.load(CLASSIFIER_PATH)
print(f"Loaded classifier. Classes: {model.classes_}")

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

print(f"Sending OSC to {OSC_IP}:{OSC_PORT}. Press 'q' to quit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue
    
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    timestamp_ms = int((time.time() - start_time) * 1000)
    result = landmarker.detect_for_video(mp_image, timestamp_ms)
    
    prediction_text = "No hand detected"
    
    if result.hand_landmarks:
        hand_landmarks = result.hand_landmarks[0]
        coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks])
        normalized = normalize_landmarks_array(coords)
        
        pred_label = model.predict([normalized])[0]
        pred_proba = model.predict_proba([normalized])[0]
        confidence = max(pred_proba)
        
        prediction_text = f"{pred_label} ({confidence:.2f})"

        osc_client.send_message("/gesture", [pred_label, float(confidence)])
        
        h, w, _ = frame.shape
        for lm in hand_landmarks:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)
    else:
        osc_client.send_message("/gesture/label", ["none", 0.0]) 
    
    cv2.putText(frame, prediction_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    cv2.imshow('Live Gesture Inference', frame)
            
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break
         
landmarker.close()
cap.release()
cv2.destroyAllWindows()