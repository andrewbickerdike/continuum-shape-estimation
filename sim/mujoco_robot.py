"""
MuJoCo model of a 10-joint roller-joint continuum robot.

Robot specs:
- 3.2mm OD, 10 links at 1.5mm pitch → 15mm total
- Alternating 1-DOF hinge joints: odd joints bend about X, even about Y
- 4 tendons at 0°/90°/180°/270°, 1.1mm from central axis
- Joint stiffness: 5e-4 N·m/rad, range ±19° per joint (geometric overlap limit)
"""

import struct
import numpy as np
import mujoco
import mujoco.viewer
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET


# Robot physical parameters (SI units: metres, radians, N)
NUM_JOINTS = 10
JOINT_PITCH = 1.5e-3          # 1.5mm between joint centres
LINK_RADIUS = 1.6e-3          # 3.2mm OD → 1.6mm radius
DISK_HEIGHT = 1.0e-3          # 1mm disk height
LINK_LENGTH = JOINT_PITCH     # distance between body origins (still pitch)
JOINT_RANGE_DEG = 19.0        # ±19° hard limit — geometric overlap boundary
JOINT_STIFFNESS = 5e-4        # N·m/rad
JOINT_DAMPING = 2e-4          # damping for smooth, non-oscillatory motion
TENDON_OFFSET = 1.1e-3        # 1.1mm from central axis
TENDON_DIAMETER = 100e-6      # 100µm NiTi wire
NUM_TENDONS = 4
TENDON_ANGLES_DEG = [0, 90, 180, 270]

# Endoscope geometry ----------------------------------------------------------
# Modelled after a therapeutic Olympus scope (~12mm tip OD, 3.7mm working channel)
# Coordinate frame: Z = forward (into body cavity), X = right, Y = up
# Camera is at the endoscope tip centre; probe exits the working channel offset
# from the optical axis, extending forward into the camera's field of view.
SCOPE_TIP_OD = 12.0e-3           # 12mm endoscope tip outer diameter
WC_OFFSET_X = 2.5e-3             # working channel 2.5mm right of optical axis
WC_OFFSET_Y = 2.0e-3             # and 2mm "down" in image (world +Y, see note)
WC_OFFSET_Z = 0.5e-3             # 0.5mm forward of tip face
# NOTE on Y: camera xyaxes puts image-down = world +Y, so positive Y here
# places the working channel at ~5 o'clock in the endoscope image.
CAMERA_FOVY = 90.0                # rectilinear render FOV (fisheye applied in post)
FISHEYE_FOV = 170.0               # target colonoscope fisheye FOV (degrees)
TISSUE_DISTANCE = 0.030           # 30mm working distance to tissue surface

# Colon environment — long tube with a bend (like a hepatic flexure)
COLON_RADIUS = 17.5e-3            # 35mm inner diameter
COLON_MESH_SEGS = 48              # segments around circumference
# Centreline: straight → 70° bend → straight
COLON_STRAIGHT_1 = 50.0e-3       # 50mm straight before the bend
COLON_BEND_RADIUS = 30.0e-3      # 30mm bend radius
COLON_BEND_ANGLE = np.deg2rad(70) # 70° turn
COLON_STRAIGHT_2 = 50.0e-3       # 50mm straight after the bend
COLON_Z_START = -5.0e-3           # start behind camera


def _colon_centreline(n_pts: int = 200):
    """
    Compute centreline points and local frames for the colon tube.

    Path: straight along +Z → circular arc bend in XZ plane → straight
    in the new direction.  Returns (centres, tangents, normals, binormals).
    """
    arc_len = COLON_BEND_RADIUS * COLON_BEND_ANGLE
    total_len = COLON_STRAIGHT_1 + arc_len + COLON_STRAIGHT_2

    centres = np.zeros((n_pts, 3))
    tangents = np.zeros((n_pts, 3))

    for i in range(n_pts):
        s = (i / (n_pts - 1)) * total_len  # arc-length parameter

        if s <= COLON_STRAIGHT_1:
            # Straight section 1 along +Z
            centres[i] = [0, 0, COLON_Z_START + s]
            tangents[i] = [0, 0, 1]
        elif s <= COLON_STRAIGHT_1 + arc_len:
            # Circular arc bend in the XZ plane
            ds = s - COLON_STRAIGHT_1
            theta = ds / COLON_BEND_RADIUS
            # Arc centre is at (R, 0, z_end_of_straight)
            z0 = COLON_Z_START + COLON_STRAIGHT_1
            cx = COLON_BEND_RADIUS * (1 - np.cos(theta))
            cz = z0 + COLON_BEND_RADIUS * np.sin(theta)
            centres[i] = [cx, 0, cz]
            tangents[i] = [np.sin(theta), 0, np.cos(theta)]
        else:
            # Straight section 2 in the post-bend direction
            ds = s - COLON_STRAIGHT_1 - arc_len
            theta_end = COLON_BEND_ANGLE
            z0 = COLON_Z_START + COLON_STRAIGHT_1
            cx_end = COLON_BEND_RADIUS * (1 - np.cos(theta_end))
            cz_end = z0 + COLON_BEND_RADIUS * np.sin(theta_end)
            t_end = np.array([np.sin(theta_end), 0, np.cos(theta_end)])
            centres[i] = [cx_end + ds * t_end[0], 0, cz_end + ds * t_end[2]]
            tangents[i] = t_end

    # Build local frames using (0,1,0) as reference up
    up = np.array([0.0, 1.0, 0.0])
    normals = np.zeros_like(centres)
    binormals = np.zeros_like(centres)
    for i in range(n_pts):
        T = tangents[i] / (np.linalg.norm(tangents[i]) + 1e-12)
        B = np.cross(T, up)
        B /= (np.linalg.norm(B) + 1e-12)
        N = np.cross(B, T)
        tangents[i] = T
        normals[i] = N
        binormals[i] = B

    return centres, tangents, normals, binormals


def _generate_colon_stl() -> bytes:
    """
    Generate a colon tube mesh as binary STL.

    Long tube (~150mm) with a 70° bend, like a colonic flexure.
    Normals point inward for correct endoscope-interior lighting.
    """
    n_segs = COLON_MESH_SEGS
    centres, tangents, normals, binormals = _colon_centreline(n_pts=200)
    n_rings = len(centres)

    # Build vertex rings perpendicular to the centreline
    rings = []
    for ri in range(n_rings):
        t = ri / (n_rings - 1)
        # Subtle haustra undulation
        r = COLON_RADIUS + 0.001 * np.sin(2.0 * np.pi * 6 * t)
        C = centres[ri]
        N = normals[ri]
        B = binormals[ri]

        verts = []
        for si in range(n_segs):
            angle = 2.0 * np.pi * si / n_segs
            pt = C + r * (np.cos(angle) * N + np.sin(angle) * B)
            verts.append(pt)
        rings.append(verts)

    # Build triangles (inward-facing)
    triangles = []
    for ri in range(n_rings - 1):
        for si in range(n_segs):
            sn = (si + 1) % n_segs
            v00 = rings[ri][si]
            v01 = rings[ri][sn]
            v10 = rings[ri + 1][si]
            v11 = rings[ri + 1][sn]

            for tri in [(v00, v10, v11), (v00, v11, v01)]:
                e1 = tri[1] - tri[0]
                e2 = tri[2] - tri[0]
                n = np.cross(e1, e2)
                mag = np.linalg.norm(n)
                if mag > 0:
                    n /= mag
                triangles.append((n, tri[0], tri[1], tri[2]))

    # Pack binary STL
    header = b"colon_mesh" + b"\x00" * 70
    buf = bytearray(header)
    buf += struct.pack("<I", len(triangles))
    for normal, v0, v1, v2 in triangles:
        buf += struct.pack("<fff", *normal)
        buf += struct.pack("<fff", *v0)
        buf += struct.pack("<fff", *v1)
        buf += struct.pack("<fff", *v2)
        buf += struct.pack("<H", 0)
    return bytes(buf)


def _apply_fisheye(image: np.ndarray,
                   rectilinear_fov: float,
                   fisheye_fov: float) -> np.ndarray:
    """
    Remap a rectilinear (pinhole) render into an equidistant fisheye image.

    A real colonoscope has a ~170° fisheye lens.  MuJoCo renders with a
    pinhole camera, so we remap in post:
      - For each output pixel, compute the fisheye angle from centre.
      - Map that angle to the corresponding position in the rectilinear image.
      - Sample via bilinear interpolation.
    Pixels outside the rectilinear coverage are black (circular mask).
    """
    import cv2

    h, w = image.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    r_max = min(cx, cy)  # output circle radius in pixels

    # Half-angles in radians
    theta_fish_max = np.deg2rad(fisheye_fov / 2.0)   # 85° for 170°
    theta_rect_max = np.deg2rad(rectilinear_fov / 2.0)  # 45° for 90°

    # Focal length of the rectilinear camera (pixels)
    f_rect = cx / np.tan(theta_rect_max)

    # Build remap tables
    map_x = np.zeros((h, w), dtype=np.float32)
    map_y = np.zeros((h, w), dtype=np.float32)

    # Pixel grid
    y_grid, x_grid = np.mgrid[0:h, 0:w]
    dx = (x_grid - cx).astype(np.float64)
    dy = (y_grid - cy).astype(np.float64)
    r_out = np.sqrt(dx * dx + dy * dy)

    # Equidistant fisheye: r_out = r_max * (theta / theta_fish_max)
    # → theta = theta_fish_max * r_out / r_max
    theta = theta_fish_max * r_out / r_max

    # Rectilinear: r_in = f_rect * tan(theta)
    # Clamp theta to avoid tan() blowup past 89°
    theta_clamped = np.clip(theta, 0, np.deg2rad(89.0))
    r_in = f_rect * np.tan(theta_clamped)

    # Scale factor: r_in / r_out  (avoid division by zero at centre)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(r_out > 0.5, r_in / r_out, 1.0)

    map_x = (cx + dx * scale).astype(np.float32)
    map_y = (cy + dy * scale).astype(np.float32)

    # Remap
    result = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

    # Circular mask — black outside the fisheye circle
    mask = (r_out <= r_max).astype(np.uint8)[:, :, np.newaxis]
    result = result * mask

    return result


def _build_mjcf() -> str:
    """Programmatically build MJCF XML for the continuum robot."""

    root = ET.Element("mujoco", model="continuum_robot")

    # Compiler / option — zero gravity (robot mass ~mg, negligible)
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    option = ET.SubElement(root, "option",
                           gravity="0 0 0",
                           timestep="0.002",
                           iterations="100",
                           integrator="implicitfast")
    ET.SubElement(option, "flag", warmstart="enable")
    # NOTE: filterparent is left ENABLED (default).  Adjacent links are
    # parent-child in the kinematic tree so MuJoCo automatically skips
    # their collision.  ±19° joint limits prevent adjacent overlap.
    # Non-adjacent links (e.g. link_1 ↔ link_3) CAN still collide.

    # Visual settings
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="640", offheight="640")
    ET.SubElement(visual, "quality", shadowsize="2048")
    ET.SubElement(visual, "map", force="0.1")

    # Assets
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "material", name="metal",
                  rgba="0.75 0.75 0.78 1", specular="0.9", shininess="0.7",
                  reflectance="0.3")
    ET.SubElement(asset, "material", name="tissue",
                  rgba="0.82 0.45 0.47 1", specular="0.15", shininess="0.08")
    ET.SubElement(asset, "material", name="tissue_wall",
                  rgba="0.78 0.42 0.43 1", specular="0.10", shininess="0.05")
    ET.SubElement(asset, "material", name="tendon_mat",
                  rgba="0.3 0.3 0.3 1", specular="0.5", shininess="0.3")
    ET.SubElement(asset, "material", name="scope_body",
                  rgba="0.12 0.12 0.14 1", specular="0.3", shininess="0.2")
    ET.SubElement(asset, "mesh", name="colon_mesh", file="colon.stl")

    # Default joint/geom settings
    default = ET.SubElement(root, "default")
    ET.SubElement(default, "joint", limited="true", damping=str(JOINT_DAMPING))
    ET.SubElement(default, "geom", type="cylinder", material="metal",
                  contype="1", conaffinity="1",
                  friction="0.5 0.005 0.0001",
                  solref="0.005 1",
                  solimp="0.9 0.95 0.001")

    # Worldbody
    worldbody = ET.SubElement(root, "worldbody")

    # --- Fixed environment (stays in world frame) ---
    # Dim ambient fill light
    ET.SubElement(worldbody, "light", name="ambient_fill",
                  pos="0 0 0.015", dir="0 0 1",
                  diffuse="0.15 0.12 0.12", specular="0.0 0.0 0.0",
                  directional="true")
    # Colon tube (STL mesh)
    ET.SubElement(worldbody, "geom", name="colon_wall",
                  type="mesh", mesh="colon_mesh",
                  material="tissue",
                  contype="0", conaffinity="0")
    # (Palpation target removed — was obstructing endoscope view)

    # --- Endoscope tip with 2-DOF deflection (up/down + left/right) ---
    # Body hierarchy: scope_ud (hinge X) → scope_tip (hinge Y)
    # Camera, lights, scope ring, and robot all ride on scope_tip.
    scope_ud = ET.SubElement(worldbody, "body", name="scope_ud", pos="0 0 0")
    ET.SubElement(scope_ud, "joint", name="scope_ud", type="hinge",
                  axis="1 0 0", range="-1.5708 1.5708",
                  damping="0.005", stiffness="0")
    ET.SubElement(scope_ud, "inertial", pos="0 0 0", mass="0.001",
                  diaginertia="1e-9 1e-9 1e-9")

    scope_tip = ET.SubElement(scope_ud, "body", name="scope_tip", pos="0 0 0")
    ET.SubElement(scope_tip, "joint", name="scope_lr", type="hinge",
                  axis="0 1 0", range="-1.5708 1.5708",
                  damping="0.005", stiffness="0")
    ET.SubElement(scope_tip, "inertial", pos="0 0 0", mass="0.001",
                  diaginertia="1e-9 1e-9 1e-9")

    # Light guides on the scope tip
    ET.SubElement(scope_tip, "light", name="light_guide_L",
                  pos="-0.004 -0.003 0.001", dir="0.05 0.03 1",
                  diffuse="0.85 0.78 0.72", specular="0.5 0.5 0.5",
                  directional="false",
                  attenuation="1 80 5000",
                  cutoff="70")
    ET.SubElement(scope_tip, "light", name="light_guide_R",
                  pos="0.004 -0.003 0.001", dir="-0.05 0.03 1",
                  diffuse="0.85 0.78 0.72", specular="0.5 0.5 0.5",
                  directional="false",
                  attenuation="1 80 5000",
                  cutoff="70")

    # Scope tip ring (visual)
    ET.SubElement(scope_tip, "geom", name="scope_ring", type="cylinder",
                  size=f"{SCOPE_TIP_OD / 2} 0.0008",
                  pos="0 0 -0.0005",
                  material="scope_body",
                  contype="0", conaffinity="0")

    # --- Robot base at working channel exit (on scope tip) ---
    base = ET.SubElement(scope_tip, "body", name="base",
                         pos=f"{WC_OFFSET_X} {WC_OFFSET_Y} {WC_OFFSET_Z}")
    ET.SubElement(base, "geom", name="base_geom", type="cylinder",
                  size=f"{LINK_RADIUS} {DISK_HEIGHT / 2}",
                  pos=f"0 0 {DISK_HEIGHT / 2}",
                  material="metal")
    for t_idx, angle_deg in enumerate(TENDON_ANGLES_DEG):
        angle_rad = np.deg2rad(angle_deg)
        bx = TENDON_OFFSET * np.cos(angle_rad)
        by = TENDON_OFFSET * np.sin(angle_rad)
        ET.SubElement(base, "site", name=f"base_tendon_{t_idx}",
                      pos=f"{bx:.6f} {by:.6f} 0", size="0.0001")

    # Build kinematic chain: 10 hinge joints with alternating axes
    # MuJoCo cylinders are aligned along Z by default.
    # Each link is a cylinder of height=LINK_LENGTH centred at half-height.
    # Joint is at the bottom of each link body.
    parent = base
    for i in range(NUM_JOINTS):
        joint_idx = i + 1  # 1-indexed
        body_name = f"link_{joint_idx}"

        # Each body origin is at the joint location (top of previous link)
        body = ET.SubElement(parent, "body", name=body_name,
                             pos=f"0 0 {LINK_LENGTH}")

        # Joint: odd (1,3,5,7,9) → hinge about X; even (2,4,6,8,10) → hinge about Y
        if joint_idx % 2 == 1:
            axis = "1 0 0"
        else:
            axis = "0 1 0"

        joint_range_rad = np.deg2rad(JOINT_RANGE_DEG)
        ET.SubElement(body, "joint", name=f"joint_{joint_idx}",
                      type="hinge", axis=axis,
                      range=f"{-joint_range_rad:.6f} {joint_range_rad:.6f}",
                      stiffness=str(JOINT_STIFFNESS))

        # Link geometry — 1mm tall disk along Z
        ET.SubElement(body, "geom", name=f"link_geom_{joint_idx}",
                      size=f"{LINK_RADIUS} {DISK_HEIGHT / 2}",
                      pos=f"0 0 {DISK_HEIGHT / 2}")

        # Sites for tendon routing at this joint
        for t_idx, angle_deg in enumerate(TENDON_ANGLES_DEG):
            angle_rad = np.deg2rad(angle_deg)
            sx = TENDON_OFFSET * np.cos(angle_rad)
            sy = TENDON_OFFSET * np.sin(angle_rad)
            ET.SubElement(body, "site",
                          name=f"tendon_site_{joint_idx}_{t_idx}",
                          pos=f"{sx:.6f} {sy:.6f} 0",
                          size="0.0001")

        # Tip site + per-tendon terminal sites on the last link
        if joint_idx == NUM_JOINTS:
            ET.SubElement(body, "site", name="tip_site",
                          pos=f"0 0 {LINK_LENGTH}",
                          size="0.0005")
            # Tendons terminate at their routing holes at the END of the last disk
            for t_idx, angle_deg in enumerate(TENDON_ANGLES_DEG):
                angle_rad = np.deg2rad(angle_deg)
                tx = TENDON_OFFSET * np.cos(angle_rad)
                ty = TENDON_OFFSET * np.sin(angle_rad)
                ET.SubElement(body, "site",
                              name=f"tip_tendon_{t_idx}",
                              pos=f"{tx:.6f} {ty:.6f} {DISK_HEIGHT}",
                              size="0.0001")

        parent = body

    # Tendons — spatial tendons routed through sites on each link.
    # Antagonistic pairs: 0°/180° control Y-plane bending,
    #                     90°/270° control X-plane bending.
    # Tendons can only PULL (positive tension).  To bend one way,
    # increase tension on one side while the opposing tendon goes slack.
    tendon_elem = ET.SubElement(root, "tendon")
    for t_idx in range(NUM_TENDONS):
        spatial = ET.SubElement(tendon_elem, "spatial",
                                name=f"tendon_{t_idx}",
                                width=str(TENDON_DIAMETER / 2),
                                material="tendon_mat")
        # Route: base hole → through each link hole → tip hole
        ET.SubElement(spatial, "site", site=f"base_tendon_{t_idx}")
        for joint_idx in range(1, NUM_JOINTS + 1):
            ET.SubElement(spatial, "site",
                          site=f"tendon_site_{joint_idx}_{t_idx}")
        ET.SubElement(spatial, "site", site=f"tip_tendon_{t_idx}")

    # Actuators — antagonistic tendon pairs.
    # ctrl range is [-0.16, +0.16].  Positive ctrl = pull, but force is
    # clamped to [0, 0.16] so negative ctrl → zero force (slack).
    # The interactive viewer enforces: ctrl[2] = -ctrl[0], ctrl[3] = -ctrl[1],
    # giving true antagonistic coupling (pull one side, release the other).
    actuator = ET.SubElement(root, "actuator")
    for t_idx in range(NUM_TENDONS):
        ET.SubElement(actuator, "general",
                      name=f"tendon_act_{t_idx}",
                      tendon=f"tendon_{t_idx}",
                      gainprm="1 0 0",
                      biasprm="0 0 0",
                      ctrlrange="-0.16 0.16",
                      ctrllimited="true",
                      forcerange="0 0.16",
                      forcelimited="true")

    # --- Endoscope camera (on scope_tip body → moves with deflection) ---
    ET.SubElement(scope_tip, "camera", name="endoscope",
                  pos="0 0 0",
                  xyaxes="1 0 0 0 -1 0",
                  fovy=str(CAMERA_FOVY))

    # --- Scope deflection actuators (position-controlled) ---
    ET.SubElement(actuator, "position", name="scope_ud_ctrl",
                  joint="scope_ud",
                  ctrlrange="-1.5708 1.5708",
                  ctrllimited="true",
                  kp="1")
    ET.SubElement(actuator, "position", name="scope_lr_ctrl",
                  joint="scope_lr",
                  ctrlrange="-1.5708 1.5708",
                  ctrllimited="true",
                  kp="1")

    # Pretty-print
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode", xml_declaration=False)


class ContinuumRobotSim:
    """Wrapper around MuJoCo simulation of the continuum robot."""

    def __init__(self, render_size: int = 640):
        self.render_size = render_size
        self.mjcf_xml = _build_mjcf()
        self._colon_stl = _generate_colon_stl()
        self.model = mujoco.MjModel.from_xml_string(
            self.mjcf_xml,
            assets={"colon.stl": self._colon_stl},
        )
        self.data = mujoco.MjData(self.model)
        self.renderer = None
        self._scene = None
        self._camera = None

    def _ensure_renderer(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(
                self.model, height=self.render_size, width=self.render_size
            )

    def get_joint_names(self) -> list[str]:
        return [f"joint_{i+1}" for i in range(NUM_JOINTS)]

    def get_joint_ids(self) -> list[int]:
        return [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                for name in self.get_joint_names()]

    def set_joint_angles(self, angles: np.ndarray):
        """Set all 10 joint angles (radians). Shape: (10,)."""
        assert angles.shape == (NUM_JOINTS,), f"Expected ({NUM_JOINTS},), got {angles.shape}"
        for i, jid in enumerate(self.get_joint_ids()):
            qpos_adr = self.model.jnt_qposadr[jid]
            self.data.qpos[qpos_adr] = angles[i]
        mujoco.mj_forward(self.model, self.data)

    def set_tendon_forces(self, forces: np.ndarray):
        """Set tendon actuator controls. Shape: (4,)."""
        assert forces.shape == (NUM_TENDONS,)
        self.data.ctrl[:NUM_TENDONS] = forces
        mujoco.mj_forward(self.model, self.data)

    def get_joint_angles(self) -> np.ndarray:
        """Read current joint angles. Returns shape (10,)."""
        angles = np.zeros(NUM_JOINTS)
        for i, jid in enumerate(self.get_joint_ids()):
            qpos_adr = self.model.jnt_qposadr[jid]
            angles[i] = self.data.qpos[qpos_adr]
        return angles

    def get_tip_position(self) -> np.ndarray:
        """Get tip site position in world frame. Returns shape (3,)."""
        tip_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tip_site")
        return self.data.site_xpos[tip_id].copy()

    def get_centerline(self) -> np.ndarray:
        """Get centerline points (base + 10 joint/link centres). Returns (11, 3)."""
        points = np.zeros((NUM_JOINTS + 1, 3))
        # Base position
        base_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        points[0] = self.data.xpos[base_id]
        # Link body positions
        for i in range(NUM_JOINTS):
            body_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, f"link_{i+1}"
            )
            points[i + 1] = self.data.xpos[body_id]
        return points

    def forward_kinematics(self, angles: np.ndarray) -> np.ndarray:
        """
        Compute centerline via forward kinematics (pure math, no MuJoCo).

        Joint i (1-indexed): Rx if odd, Ry if even, then advance JOINT_PITCH along local z.
        Returns (11, 3) centerline points.
        """
        points = np.zeros((NUM_JOINTS + 1, 3))
        R = np.eye(3)  # cumulative rotation
        pos = np.array([0.0, 0.0, 0.0])
        points[0] = pos.copy()

        for i in range(NUM_JOINTS):
            theta = angles[i]
            joint_idx = i + 1
            if joint_idx % 2 == 1:  # odd → Rx
                Ri = _rotation_x(theta)
            else:  # even → Ry
                Ri = _rotation_y(theta)
            R = R @ Ri
            pos = pos + R @ np.array([0.0, 0.0, JOINT_PITCH])
            points[i + 1] = pos.copy()

        return points

    def compute_curvature(self, centerline: np.ndarray) -> np.ndarray:
        """Compute discrete curvature at interior points. Returns (9,)."""
        curvatures = np.zeros(len(centerline) - 2)
        for i in range(1, len(centerline) - 1):
            v1 = centerline[i] - centerline[i - 1]
            v2 = centerline[i + 1] - centerline[i]
            l1 = np.linalg.norm(v1)
            l2 = np.linalg.norm(v2)
            if l1 < 1e-12 or l2 < 1e-12:
                continue
            v1n = v1 / l1
            v2n = v2 / l2
            cos_angle = np.clip(np.dot(v1n, v2n), -1.0, 1.0)
            angle = np.arccos(cos_angle)
            curvatures[i - 1] = angle / ((l1 + l2) / 2)
        return curvatures

    def render(self, camera_name: str = "endoscope",
               width: int = None, height: int = None,
               fisheye: bool = True) -> np.ndarray:
        """Render RGB image from the specified camera.

        If fisheye=True (default) and the camera is 'endoscope', a fisheye
        projection is applied to simulate the colonoscope's 170° wide-angle
        lens from the rectilinear MuJoCo render.

        Returns (H, W, 3) uint8.
        """
        self._ensure_renderer()
        if width and width != self.render_size:
            self.renderer = mujoco.Renderer(self.model, height=height or width, width=width)
        self.renderer.update_scene(self.data, camera=camera_name)
        img = self.renderer.render()
        if fisheye and camera_name == "endoscope":
            img = _apply_fisheye(img, CAMERA_FOVY, FISHEYE_FOV)
        return img

    def random_configuration(self, max_angle_deg: float = 19.0,
                             rng: np.random.Generator = None) -> np.ndarray:
        """Sample random joint angles within ±max_angle_deg. Returns (10,) radians."""
        if rng is None:
            rng = np.random.default_rng()
        max_rad = np.deg2rad(max_angle_deg)
        return rng.uniform(-max_rad, max_rad, size=NUM_JOINTS)

    def random_tendon_forces(self, max_force: float = 0.5,
                             rng: np.random.Generator = None) -> np.ndarray:
        """Sample random tendon forces. Returns (4,)."""
        if rng is None:
            rng = np.random.default_rng()
        return rng.uniform(0, max_force, size=NUM_TENDONS)

    def step_to_equilibrium(self, n_steps: int = 500):
        """Step simulation until roughly static equilibrium."""
        for _ in range(n_steps):
            mujoco.mj_step(self.model, self.data)

    def get_sample(self, angles: np.ndarray = None,
                   tendon_forces: np.ndarray = None,
                   rng: np.random.Generator = None):
        """
        Set configuration, step to equilibrium, and return all labels.

        Returns dict with keys:
            image: (H, W, 3) uint8
            joint_angles: (10,)
            centerline: (11, 3)
            curvature: (9,)
            tip_position: (3,)
            tendon_forces: (4,)
        """
        if rng is None:
            rng = np.random.default_rng()
        if angles is None:
            angles = self.random_configuration(rng=rng)
        if tendon_forces is None:
            tendon_forces = self.random_tendon_forces(rng=rng)

        self.set_joint_angles(angles)
        self.set_tendon_forces(tendon_forces)
        self.step_to_equilibrium(n_steps=200)

        # Read back actual angles (may differ slightly due to physics)
        actual_angles = self.get_joint_angles()
        centerline = self.get_centerline()
        curvature = self.compute_curvature(centerline)
        tip_pos = self.get_tip_position()
        image = self.render()

        return {
            "image": image,
            "joint_angles": actual_angles,
            "centerline": centerline,
            "curvature": curvature,
            "tip_position": tip_pos,
            "tendon_forces": tendon_forces,
        }

    def reset(self):
        """Reset simulation state."""
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def save_mjcf(self, path: str):
        """Save the MJCF XML and colon STL to disk."""
        p = Path(path)
        p.write_text(self.mjcf_xml)
        stl_path = p.parent / "colon.stl"
        stl_path.write_bytes(self._colon_stl)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def _rotation_x(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0, 0],
                     [0, c, -s],
                     [0, s, c]])


def _rotation_y(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, s],
                     [0, 1, 0],
                     [-s, 0, c]])


def forward_kinematics_batch(angles_batch: np.ndarray) -> np.ndarray:
    """Batch forward kinematics. Input: (B, 10), Output: (B, 11, 3)."""
    B = angles_batch.shape[0]
    result = np.zeros((B, NUM_JOINTS + 1, 3))
    for b in range(B):
        R = np.eye(3)
        pos = np.zeros(3)
        result[b, 0] = pos
        for i in range(NUM_JOINTS):
            theta = angles_batch[b, i]
            if (i + 1) % 2 == 1:
                Ri = _rotation_x(theta)
            else:
                Ri = _rotation_y(theta)
            R = R @ Ri
            pos = pos + R @ np.array([0.0, 0.0, JOINT_PITCH])
            result[b, i + 1] = pos
    return result


if __name__ == "__main__":
    import os
    os.environ.setdefault("MUJOCO_GL", "egl")

    sim = ContinuumRobotSim(render_size=512)
    print("MJCF XML length:", len(sim.mjcf_xml))
    print("Model nq:", sim.model.nq)
    print("Model nv:", sim.model.nv)
    print("Model nu:", sim.model.nu)

    # Test random configuration
    rng = np.random.default_rng(42)
    sample = sim.get_sample(rng=rng)
    print("Joint angles (deg):", np.rad2deg(sample["joint_angles"]))
    print("Tip position (mm):", sample["tip_position"] * 1000)
    print("Image shape:", sample["image"].shape)
    print("Centerline shape:", sample["centerline"].shape)
    print("Curvature shape:", sample["curvature"].shape)

    # Test FK consistency
    fk_centerline = sim.forward_kinematics(sample["joint_angles"])
    print("FK tip (mm):", fk_centerline[-1] * 1000)
    print("MuJoCo tip (mm):", sample["tip_position"] * 1000)

    sim.close()
    print("OK")
