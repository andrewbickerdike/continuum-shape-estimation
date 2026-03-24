"""
Quick visualisation of the continuum robot in MuJoCo.

Renders from two viewpoints:
  1. Endoscope camera view (what the network will see during training)
  2. External 3rd-person view (for inspection)
"""

import os
import sys
os.environ["MUJOCO_GL"] = "egl"

import numpy as np
import cv2
import mujoco

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim.mujoco_robot import ContinuumRobotSim, NUM_JOINTS, JOINT_PITCH


def render_endoscope_view(sim: ContinuumRobotSim, width=640, height=640):
    """Render from the built-in endoscope camera (the training view)."""
    renderer = mujoco.Renderer(sim.model, height=height, width=width)
    renderer.update_scene(sim.data, camera="endoscope")
    img = renderer.render()
    renderer.close()
    return img


def render_external_view(sim: ContinuumRobotSim, width=640, height=640):
    """Render from an external 3rd-person camera for inspection."""
    renderer = mujoco.Renderer(sim.model, height=height, width=width)

    scene_option = mujoco.MjvOption()
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = True
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = True

    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    # Side view — inside the colon tube, offset from the endoscope
    camera.lookat[:] = [0.003, 0.002, 0.010]
    camera.distance = 0.018   # 18mm — well inside 35mm tube
    camera.azimuth = 135
    camera.elevation = -20

    renderer.update_scene(sim.data, camera=camera, scene_option=scene_option)
    img = renderer.render()
    renderer.close()
    return img


def main():
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "renders")
    os.makedirs(output_dir, exist_ok=True)

    sim = ContinuumRobotSim(render_size=640)
    rng = np.random.default_rng(42)

    configs = []

    # 1. Straight
    configs.append(("straight", np.zeros(NUM_JOINTS)))

    # 2. Bent in X plane (odd joints)
    a = np.zeros(NUM_JOINTS)
    for i in range(0, NUM_JOINTS, 2):
        a[i] = np.deg2rad(12)
    configs.append(("bent_x", a))

    # 3. Bent in Y plane (even joints)
    a = np.zeros(NUM_JOINTS)
    for i in range(1, NUM_JOINTS, 2):
        a[i] = np.deg2rad(12)
    configs.append(("bent_y", a))

    # 4. S-curve
    a = np.zeros(NUM_JOINTS)
    for i in range(NUM_JOINTS):
        sign = 1 if (i // 2) % 2 == 0 else -1
        a[i] = np.deg2rad(sign * 14)
    configs.append(("s_curve", a))

    # 5. Spiral
    a = np.array([np.deg2rad(3 + i * 1.5) for i in range(NUM_JOINTS)])
    configs.append(("spiral", a))

    # 6-9. Random
    for r_idx in range(4):
        a = sim.random_configuration(max_angle_deg=15, rng=rng)
        configs.append((f"random_{r_idx+1}", a))

    print(f"Rendering {len(configs)} configurations × 2 views ...")

    endo_images = []
    ext_images = []

    for name, angles in configs:
        sim.reset()
        sim.set_joint_angles(angles)
        mujoco.mj_forward(sim.model, sim.data)

        img_endo = render_endoscope_view(sim)
        img_ext = render_external_view(sim)
        endo_images.append((name, img_endo, angles))
        ext_images.append((name, img_ext, angles))

        # Save individual
        cv2.imwrite(os.path.join(output_dir, f"endo_{name}.png"),
                    cv2.cvtColor(img_endo, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(output_dir, f"ext_{name}.png"),
                    cv2.cvtColor(img_ext, cv2.COLOR_RGB2BGR))

        tip = sim.get_tip_position() * 1000
        print(f"  {name:12s}  tip=[{tip[0]:+.2f}, {tip[1]:+.2f}, {tip[2]:+.2f}] mm")

    # Build grids
    for tag, image_list in [("endoscope_view", endo_images), ("external_view", ext_images)]:
        grid = _make_grid(image_list)
        path = os.path.join(output_dir, f"{tag}.png")
        cv2.imwrite(path, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
        print(f"\n{tag} grid → {path}")

    sim.close()


def _make_grid(image_list, cols=3, thumb_size=320, label_h=30):
    rows = (len(image_list) + cols - 1) // cols
    cell_h = thumb_size + label_h
    grid = np.ones((rows * cell_h, cols * thumb_size, 3), dtype=np.uint8) * 30

    for idx, (name, img, _) in enumerate(image_list):
        r, c = divmod(idx, cols)
        y0 = r * cell_h + label_h
        x0 = c * thumb_size
        thumb = cv2.resize(img, (thumb_size, thumb_size), interpolation=cv2.INTER_AREA)
        grid[y0:y0+thumb_size, x0:x0+thumb_size] = thumb
        cv2.putText(grid, name, (x0 + 8, r * cell_h + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return grid


if __name__ == "__main__":
    main()
