import os
import time
import urllib.request

import cv2
import mediapipe as mp
import mujoco
import mujoco.viewer
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

KP_PAN = 1.5   # how hard the gimbal turns per unit of error
KP_TILT = 1.5
BALL_DISTANCE = 1.0   # how far in front of the gimbal the ball sits (m)
BALL_SWING_Y = 0.5    # how far left/right your face can move the ball (m)
BALL_SWING_Z = 0.25   # how far up/down your face can move the ball (m)
BALL_HEIGHT = 0.3     # ball height when your face is centred (m)
# -------------------------------------------------------------

# ---------- Face detector ----------
MODEL_PATH = "blaze_face_short_range.tflite"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"
)
if not os.path.exists(MODEL_PATH):
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

detector = vision.FaceDetector.create_from_options(
    vision.FaceDetectorOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
    )
)


def face_error(frame, timestamp_ms):
    """Return (error_x, error_y) of the most confident face in -1..+1, or None."""
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = detector.detect_for_video(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms
    )
    if not result.detections:
        return None
    box = max(result.detections, key=lambda d: d.categories[0].score).bounding_box
    cx = box.origin_x + box.width / 2
    cy = box.origin_y + box.height / 2
    cv2.rectangle(frame, (box.origin_x, box.origin_y),
                  (box.origin_x + box.width, box.origin_y + box.height), (0, 255, 0), 2)
    return (cx - w / 2) / (w / 2), (cy - h / 2) / (h / 2)


def ball_error(cam_rgb):
    """Find the red ball in the gimbal's camera image. Return (ex, ey) in -1..+1, or None."""
    r = cam_rgb[:, :, 0].astype(int)
    g = cam_rgb[:, :, 1].astype(int)
    b = cam_rgb[:, :, 2].astype(int)
    mask = (r > 120) & (g < 80) & (b < 80)   # "red" pixels
    ys, xs = np.nonzero(mask)
    if len(xs) < 5:
        return None
    h, w = mask.shape
    return (xs.mean() - w / 2) / (w / 2), (ys.mean() - h / 2) / (h / 2)


# ---------- Simulation ----------
model = mujoco.MjModel.from_xml_path("gimbal.xml")
data = mujoco.MjData(model)
renderer = mujoco.Renderer(model, height=240, width=320)

pan_act = model.actuator("pan_motor").id
tilt_act = model.actuator("tilt_motor").id
pan_lo, pan_hi = model.actuator_ctrlrange[pan_act]
tilt_lo, tilt_hi = model.actuator_ctrlrange[tilt_act]

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise SystemExit("Could not open the webcam.")

pan_cmd, tilt_cmd = 0.0, 0.0
start = time.time()

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        now = time.time() - start

        # 1) Your face moves the ball
        fe = face_error(frame, int(now * 1000))
        if fe is not None:
            fx, fy = fe
            data.mocap_pos[0] = [
                BALL_DISTANCE,
                -fx * BALL_SWING_Y,                 # face right -> ball to the gimbal's right
                BALL_HEIGHT - fy * BALL_SWING_Z,    # face up -> ball up
            ]

        # 2) The gimbal looks through its own camera
        renderer.update_scene(data, camera="gimbal_cam")
        cam_rgb = renderer.render()
        be = ball_error(cam_rgb)

        # 3) P-control: nudge each joint in proportion to the error
        if be is not None:
            ex, ey = be
            pan_cmd -= KP_PAN * ex     # ball right of centre -> turn right
            tilt_cmd += KP_TILT * ey   # ball above centre (ey < 0) -> tilt up
            pan_cmd = float(np.clip(pan_cmd, pan_lo, pan_hi))
            tilt_cmd = float(np.clip(tilt_cmd, tilt_lo, tilt_hi))
            status = f"gimbal error  x {ex:+.2f}  y {ey:+.2f}"
        else:
            # Lost it: drift slowly back to centre, where the ball will be back in view
            pan_cmd *= 0.95
            tilt_cmd *= 0.95
            status = "ball not in view - recentring"

        data.ctrl[pan_act] = pan_cmd
        data.ctrl[tilt_act] = tilt_cmd

        # 4) Advance physics to match real time
        while data.time < now:
            mujoco.mj_step(model, data)
        viewer.sync()

        # 5) Show webcam + gimbal view side by side
        cam_bgr = cv2.cvtColor(cam_rgb, cv2.COLOR_RGB2BGR)
        cv2.drawMarker(cam_bgr, (160, 120), (255, 255, 255), cv2.MARKER_CROSS, 20, 1)
        cv2.putText(cam_bgr, status, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        small = cv2.resize(frame, (320, 240))
        cv2.imshow("you  |  what the gimbal sees   (q to quit)", np.hstack([small, cam_bgr]))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
detector.close()
