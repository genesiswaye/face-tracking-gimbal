# Face-Tracking Pan-Tilt Gimbal (MuJoCo + MediaPipe + PID + Kalman Filter)

A simulated 2-axis camera gimbal that keeps a target centred in its own camera view. The target is driven by my face through a webcam.

![demo](demo.gif)

## How it works

```
webcam ──► MediaPipe face detection ──► Kalman filter ──► moves the red ball in MuJoCo
                                                                    │
gimbal joints ◄── PID controller ◄── ball offset from centre ◄── gimbal's own camera image
```

1. **Face detection:** MediaPipe finds my face in the webcam and measures its offset from the image centre (−1 to +1 on each axis).
2. **Kalman filter:** a constant-velocity Kalman filter (state = position, velocity) smooths the detector's frame-to-frame jitter and predicts through short dropouts, like a blink or a head turn.
3. **Target:** the filtered face position moves a red ball in the simulation.
4. **Vision feedback:** the gimbal renders its own camera view and finds the ball by colour thresholding. **The controller never knows where the ball is.** It only sees its camera image, like a real tracking camera.
5. **PID control:** separate PID loops for pan and tilt drive the offset to zero.

## Results

| Version | What I observed |
|---|---|
| P only, low gain | Stable but slow to catch up |
| P only, high gain (≈45/s) | Unstable: overshot the ball, lost it from view, and oscillated continuously |
| Tuned PID (Kp 12.9, Ki 1.7, Kd 0.22) | Fast and stable; error settles near zero after sharp head movements |
| PID + Kalman filter | Small residual jitter from face detection largely removed |

## What I learned

- **Delay makes high gains unstable.** Each correction was based on an image that was already slightly out of date. A large gain turned that lag into oscillation.
- **D damps, I removes offset.** The derivative term acts as a brake before overshoot, and a small integral term removes leftover error.
- **Some noise isn't the controller's fault.** The remaining jitter came from the face detector, not the PID. Filtering the measurement fixed it better than retuning the controller.
- **Smoothing trades against lag.** More filtering means a calmer signal but a slower response, so I tuned the Kalman measurement noise for a balance.

## Project milestones

| File | Milestone |
|---|---|
| `gimbal.xml` | MuJoCo model: base, pan joint, tilt joint, camera, target ball |
| `step1_sine_test.py` | Sine-wave test to confirm both joints follow commands |
| `step2_face_tracking.py` | Face detection and offset measurement |
| `step3_track.py` | Closed loop with a P-controller |
| `step4_pid.py` | Full PID with live tuning sliders and an error graph |
| `step5_kalman.py` | Kalman filter on the face position |

## Run it

Tested on Windows with Python 3.14.

```
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install mujoco mediapipe opencv-python
python step5_kalman.py
```

The face-detection model downloads automatically on first run.

**Controls:** sliders tune Kp, Ki, Kd and the Kalman measurement noise live. **k** toggles the Kalman filter on and off, and **q** quits.

## Built with

MuJoCo · MediaPipe · OpenCV · NumPy · Python
