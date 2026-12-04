"""
Milestone 5: Kalman filter on the face position (plus the tuned PID from milestone 4).

The face detector's box shakes a little every frame, even when you sit still.
That shake moves the ball, and the gimbal chases it. A Kalman filter estimates
where your face REALLY is (and how fast it's moving) by blending:
  - a prediction: "the face keeps moving the way it was moving"
  - the measurement: "the detector says the face is here"
It trusts each one according to how noisy it is.

On the webcam view:  red dot = raw detection,  green dot = Kalman estimate.
Press k to switch the filter on/off and compare.  Press q to quit.
The "KF noise" slider sets how noisy we assume the detector is:
  higher = smoother but laggier,  lower = snappier but shakier.

---- Milestone 4 notes (still true) ----
PID control with live tuning.

Same loop as milestone 3 (face -> ball -> gimbal camera -> controller), but the
controller is now a full PID, and you can tune it with sliders while it runs:

  P  reacts to the error now          (bigger = faster, but too big = wobble)
  I  reacts to error that lingers     (removes a small leftover offset)
  D  reacts to how fast error changes (brakes before overshooting, calms wobble)

The graph at the bottom shows the gimbal's error over time:
  yellow = left/right error, cyan = up/down error, white line = zero (perfect).

Run (inside your venv):  python step5_kalman.py
Press q in the video window to quit.
"""
import os
import time
import urllib.request
from collections import deque

import cv2
import mediapipe as mp
import mujoco
import mujoco.viewer
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ---------------- Ball movement settings ----------------
BALL_DISTANCE = 1.0
BALL_SWING_Y = 0.5
BALL_SWING_Z = 0.25
BALL_HEIGHT = 0.3

# ---------------- Starting PID gains (per second) ----------------
# Milestone 3's KP of 0.05 per frame is about 1.5 per second at 30 fps.
START_KP = 12.9   # your tuned gains from milestone 4
START_KI = 1.7
START_KD = 0.22
START_KF_NOISE = 20  # slider value; measurement noise std = value / 1000

WINDOW = "you | what the gimbal sees | error graph   (q to quit)"


# ---------- PID controller ----------
class PID:
    def __init__(self):
        self.integral = 0.0
        self.prev_error = None
        self.d_filtered = 0.0

    def reset(self):
        self.integral = 0.0
        self.prev_error = None
        self.d_filtered = 0.0

    def update(self, error, dt, kp, ki, kd):
        # I: add up the error over time, capped so it can't grow forever ("anti-windup")
        self.integral = float(np.clip(self.integral + error * dt, -1.0, 1.0))

        # D: rate of change of the error, lightly smoothed because it amplifies noise
        if self.prev_error is None:
            derivative = 0.0
        else:
            derivative = (error - self.prev_error) / dt
        self.prev_error = error
        self.d_filtered = 0.5 * self.d_filtered + 0.5 * derivative

        return kp * error + ki * self.integral + kd * self.d_filtered


# ---------- Kalman filter (one per axis) ----------
class Kalman1D:
    """Constant-velocity Kalman filter. State = [position, velocity]."""

    def __init__(self, process_noise=5.0):
        self.x = None                 # state estimate [pos, vel]
        self.P = np.eye(2)            # how unsure we are about the state
        self.q = process_noise        # how much the true motion can change unexpectedly

    def predict(self, dt):
        if self.x is None:
            return None
        F = np.array([[1, dt], [0, 1]])                       # pos += vel * dt
        Q = self.q * np.array([[dt**4 / 4, dt**3 / 2],
                               [dt**3 / 2, dt**2]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return self.x[0]

    def update(self, z, meas_std):
        if self.x is None:                                    # first measurement: start here
            self.x = np.array([z, 0.0])
            self.P = np.diag([meas_std**2, 1.0])
            return self.x[0]
        H = np.array([[1.0, 0.0]])                            # we only measure position
        R = meas_std**2
        S = H @ self.P @ H.T + R                              # total uncertainty
        K = (self.P @ H.T) / S                                # Kalman gain: how much to trust z
        self.x = self.x + (K * (z - H @ self.x)).ravel()
        self.P = (np.eye(2) - K @ H) @ self.P
        return self.x[0]

    def reset(self):
        self.x = None
        self.P = np.eye(2)


# ---------- Face detector (same as before) ----------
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
    r = cam_rgb[:, :, 0].astype(int)
    g = cam_rgb[:, :, 1].astype(int)
    b = cam_rgb[:, :, 2].astype(int)
    ys, xs = np.nonzero((r > 120) & (g < 80) & (b < 80))
    if len(xs) < 5:
        return None
    h, w = r.shape
    return (xs.mean() - w / 2) / (w / 2), (ys.mean() - h / 2) / (h / 2)


def draw_graph(history_x, history_y, width=640, height=160):
    """Scrolling plot of the error. Each pixel column is one frame."""
    graph = np.zeros((height, width, 3), np.uint8)
    mid = height // 2
    cv2.line(graph, (0, mid), (width, mid), (255, 255, 255), 1)           # zero error
    for level in (-0.5, 0.5):                                             # +/-0.5 guides
        y = int(mid - level * (height / 2 - 5))
        cv2.line(graph, (0, y), (width, y), (70, 70, 70), 1)
    for hist, colour in ((history_x, (0, 255, 255)), (history_y, (255, 255, 0))):
        pts = [
            (i, int(mid - np.clip(v, -1, 1) * (height / 2 - 5)))
            for i, v in enumerate(hist) if v is not None
        ]
        for p1, p2 in zip(pts, pts[1:]):
            if p2[0] - p1[0] == 1:  # don't connect across gaps where the ball was lost
                cv2.line(graph, p1, p2, colour, 1)
    cv2.putText(graph, "x error", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    cv2.putText(graph, "y error", (75, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
    return graph


# ---------- Sliders ----------
# Trackbars only take whole numbers, so each slider is scaled:
#   Kp: 0-300 -> 0.0-30.0   Ki: 0-100 -> 0.0-10.0   Kd: 0-100 -> 0.00-1.00
cv2.namedWindow(WINDOW)
cv2.createTrackbar("Kp x10", WINDOW, int(START_KP * 10), 300, lambda v: None)
cv2.createTrackbar("Ki x10", WINDOW, int(START_KI * 10), 100, lambda v: None)
cv2.createTrackbar("Kd x100", WINDOW, int(START_KD * 100), 100, lambda v: None)
cv2.createTrackbar("KF noise", WINDOW, START_KF_NOISE, 100, lambda v: None)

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

pan_pid, tilt_pid = PID(), PID()
kf_x, kf_y = Kalman1D(), Kalman1D()
use_kalman = True
face_lost_for = 0.0      # seconds since the face was last seen
MAX_COAST = 0.5          # keep predicting for up to 0.5 s without a face, then hold still
pan_cmd, tilt_cmd = 0.0, 0.0
history_x = deque([None] * 640, maxlen=640)
history_y = deque([None] * 640, maxlen=640)

start = time.time()
last_loop = start

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)

        loop_time = time.time()
        dt = max(loop_time - last_loop, 1e-3)   # real time since the last loop
        last_loop = loop_time
        now = loop_time - start

        kp = cv2.getTrackbarPos("Kp x10", WINDOW) / 10
        ki = cv2.getTrackbarPos("Ki x10", WINDOW) / 10
        kd = cv2.getTrackbarPos("Kd x100", WINDOW) / 100
        meas_std = max(cv2.getTrackbarPos("KF noise", WINDOW), 1) / 1000

        # 1) Your face moves the ball (through the Kalman filter if it's on)
        fe = face_error(frame, int(now * 1000))
        h, w = frame.shape[:2]

        px, py = kf_x.predict(dt), kf_y.predict(dt)   # where we expect the face now
        if fe is not None:
            face_lost_for = 0.0
            raw_x, raw_y = fe
            est_x, est_y = kf_x.update(raw_x, meas_std), kf_y.update(raw_y, meas_std)
            cv2.circle(frame, (int((raw_x + 1) * w / 2), int((raw_y + 1) * h / 2)), 5, (0, 0, 255), -1)
        else:
            face_lost_for += dt
            if face_lost_for > MAX_COAST:            # gone too long: stop guessing
                kf_x.reset()
                kf_y.reset()
                px = py = None
            est_x, est_y = px, py                    # brief dropout: coast on the prediction

        if est_x is not None:
            cv2.circle(frame, (int((est_x + 1) * w / 2), int((est_y + 1) * h / 2)), 5, (0, 255, 0), -1)

        target = (est_x, est_y) if use_kalman else (fe if fe is not None else (None, None))
        if target[0] is not None:
            fx, fy = target
            data.mocap_pos[0] = [BALL_DISTANCE, -fx * BALL_SWING_Y, BALL_HEIGHT - fy * BALL_SWING_Z]

        # 2) The gimbal looks through its own camera
        renderer.update_scene(data, camera="gimbal_cam")
        cam_rgb = renderer.render()
        be = ball_error(cam_rgb)

        # 3) PID: the output is how fast to turn (rad/s), so multiply by dt for this frame's step
        if be is not None:
            ex, ey = be
            pan_cmd -= pan_pid.update(ex, dt, kp, ki, kd) * dt
            tilt_cmd += tilt_pid.update(ey, dt, kp, ki, kd) * dt
            pan_cmd = float(np.clip(pan_cmd, pan_lo, pan_hi))
            tilt_cmd = float(np.clip(tilt_cmd, tilt_lo, tilt_hi))
            history_x.append(ex)
            history_y.append(ey)
            status = f"error x {ex:+.2f}  y {ey:+.2f}"
        else:
            pan_pid.reset()
            tilt_pid.reset()
            pan_cmd *= 0.95
            tilt_cmd *= 0.95
            history_x.append(None)
            history_y.append(None)
            status = "ball not in view - recentring"

        data.ctrl[pan_act] = pan_cmd
        data.ctrl[tilt_act] = tilt_cmd

        # 4) Advance physics to match real time
        while data.time < now:
            mujoco.mj_step(model, data)
        viewer.sync()

        # 5) Display: webcam | gimbal view, with the error graph underneath
        cam_bgr = cv2.cvtColor(cam_rgb, cv2.COLOR_RGB2BGR)
        cv2.drawMarker(cam_bgr, (160, 120), (255, 255, 255), cv2.MARKER_CROSS, 20, 1)
        cv2.putText(cam_bgr, status, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(frame, f"Kalman {'ON' if use_kalman else 'OFF'} (k)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0) if use_kalman else (0, 0, 255), 2)
        cv2.putText(cam_bgr, f"Kp {kp:.1f}  Ki {ki:.1f}  Kd {kd:.2f}", (5, 230),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        top = np.hstack([cv2.resize(frame, (320, 240)), cam_bgr])
        cv2.imshow(WINDOW, np.vstack([top, draw_graph(history_x, history_y)]))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("k"):
            use_kalman = not use_kalman

cap.release()
cv2.destroyAllWindows()
detector.close()
