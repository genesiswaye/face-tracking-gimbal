import os
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = "blaze_face_short_range.tflite"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"
)

# Download the face-detection model once (about 230 KB)
if not os.path.exists(MODEL_PATH):
    print("Downloading face model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

options = vision.FaceDetectorOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    min_detection_confidence=0.5,
)
detector = vision.FaceDetector.create_from_options(options)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # CAP_DSHOW opens faster on Windows
if not cap.isOpened():
    raise SystemExit("Could not open the webcam. Is another app (Zoom, Teams, Camera) using it?")

start = time.time()
last_print = 0.0

while True:
    ok, frame = cap.read()
    if not ok:
        print("Couldn't read a frame from the webcam")
        break

    frame = cv2.flip(frame, 1)  # mirror it, so moving left looks like left
    h, w = frame.shape[:2]

    # MediaPipe expects RGB; OpenCV gives BGR
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp_ms = int((time.time() - start) * 1000)
    result = detector.detect_for_video(mp_image, timestamp_ms)

    # Crosshair at the image centre
    cv2.drawMarker(frame, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 30, 1)

    if result.detections:
        # If several faces are visible, follow the most confident one
        face = max(result.detections, key=lambda d: d.categories[0].score)
        box = face.bounding_box
        cx = box.origin_x + box.width / 2
        cy = box.origin_y + box.height / 2

        # Offset from the centre, scaled to the range -1..+1
        error_x = (cx - w / 2) / (w / 2)
        error_y = (cy - h / 2) / (h / 2)

        cv2.rectangle(
            frame,
            (box.origin_x, box.origin_y),
            (box.origin_x + box.width, box.origin_y + box.height),
            (0, 255, 0), 2,
        )
        cv2.circle(frame, (int(cx), int(cy)), 5, (0, 0, 255), -1)
        cv2.line(frame, (w // 2, h // 2), (int(cx), int(cy)), (0, 0, 255), 1)
        status = f"error_x {error_x:+.2f}   error_y {error_y:+.2f}"
    else:
        status = "no face"

    cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imshow("face tracking (q to quit)", frame)

    t = time.time() - start
    if t - last_print > 0.5:
        last_print = t
        print(status)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
detector.close()
