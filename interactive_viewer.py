"""
Interactive MuJoCo viewer for the continuum robot in a colon environment.

Actuator layout (6 sliders):
  0: tendon_act_0  (0°)   ┐ antagonistic pair
  1: tendon_act_1  (90°)  ┐ antagonistic pair
  2: tendon_act_2  (180°) ┘ mirrors slider 0
  3: tendon_act_3  (270°) ┘ mirrors slider 1
  4: scope_ud_ctrl        — endoscope tip up/down  (±90°)
  5: scope_lr_ctrl        — endoscope tip left/right (±90°)

Tendons are antagonistic: move slider 0 → slider 2 auto-mirrors.
Pull one side, the opposing tendon goes slack.

Controls:
  Left-drag / Right-drag / Scroll : Camera rotate / pan / zoom
  Space : Pause   |   Backspace : Reset   |   Esc : Quit
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import mujoco
import mujoco.viewer

from sim.mujoco_robot import ContinuumRobotSim


def main():
    sim = ContinuumRobotSim(render_size=640)

    xml_path = os.path.join(os.path.dirname(__file__), "robot_model.xml")
    sim.save_mjcf(xml_path)
    print(f"MJCF + colon.stl saved to: {os.path.dirname(xml_path)}")
    print(__doc__)

    # Start with a slight bend
    rng = np.random.default_rng(42)
    sim.set_joint_angles(rng.uniform(-0.12, 0.12, 10))
    mujoco.mj_forward(sim.model, sim.data)

    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        while viewer.is_running():
            # Antagonistic tendon coupling:
            # slider 2 = -slider 0,  slider 3 = -slider 1
            # forcelimited clamps actual force to [0, 0.16] (pull-only)
            sim.data.ctrl[2] = -sim.data.ctrl[0]
            sim.data.ctrl[3] = -sim.data.ctrl[1]
            # ctrl[4] = scope up/down   (user sets directly via slider)
            # ctrl[5] = scope left/right (user sets directly via slider)

            mujoco.mj_step(sim.model, sim.data)
            viewer.sync()


if __name__ == "__main__":
    main()
