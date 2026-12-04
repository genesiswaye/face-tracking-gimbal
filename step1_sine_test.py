import math
import time

import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("gimbal.xml")
data = mujoco.MjData(model)

pan_id = model.actuator("pan_motor").id
tilt_id = model.actuator("tilt_motor").id
pan_q = model.joint("pan").qposadr[0]
tilt_q = model.joint("tilt").qposadr[0]

with mujoco.viewer.launch_passive(model, data) as viewer:
    start = time.time()
    last_print = 0.0
    while viewer.is_running():
        t = time.time() - start

        # Slow sine waves: pan swings +/-45 deg, tilt +/-20 deg
        data.ctrl[pan_id] = math.radians(45) * math.sin(0.5 * t)
        data.ctrl[tilt_id] = math.radians(20) * math.sin(0.8 * t)

        mujoco.mj_step(model, data)
        viewer.sync()

        # Print twice a second so you can compare command vs reality
        if t - last_print > 0.5:
            last_print = t
            print(
                f"pan cmd {math.degrees(data.ctrl[pan_id]):6.1f}  actual {math.degrees(data.qpos[pan_q]):6.1f} | "
                f"tilt cmd {math.degrees(data.ctrl[tilt_id]):6.1f}  actual {math.degrees(data.qpos[tilt_q]):6.1f}"
            )

        time.sleep(model.opt.timestep)
