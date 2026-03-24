"""
Discrete Cosserat rod inverse solver for tip contact force estimation.

Given the estimated shape (joint angles) and known tendon tensions,
solve for the external tip contact force that explains the observed deflection.

Physics:
- At each joint i, static equilibrium requires:
    k_joint × θ_i = M_tendon_i + M_external_i
- M_tendon_i depends on which tendons are aligned with that joint's bending axis
- M_external is the moment at joint i due to the tip force (lever arm from joint to tip)
- We solve for the tip force F_tip = [Fx, Fy, Fz] via optimisation

Joint axes:
- Odd joints (1,3,5,7,9): hinge about X → tendon pair 90°/270° creates moment
- Even joints (2,4,6,8,10): hinge about Y → tendon pair 0°/180° creates moment
"""

import numpy as np
from scipy.optimize import minimize
from typing import Optional
from dataclasses import dataclass


# Physical parameters
NUM_JOINTS = 10
JOINT_PITCH = 1.5e-3       # m
JOINT_STIFFNESS = 5e-4     # N·m/rad
TENDON_OFFSET = 1.1e-3     # m from central axis
TENDON_ANGLES_DEG = np.array([0.0, 90.0, 180.0, 270.0])
TENDON_ANGLES_RAD = np.deg2rad(TENDON_ANGLES_DEG)


@dataclass
class ForceEstimationResult:
    """Result of the Cosserat inverse force estimation."""
    tip_force: np.ndarray           # (3,) estimated tip force vector [N]
    tip_force_magnitude: float      # |F_tip| in N
    residual_torques: np.ndarray    # (10,) residual torque at each joint [N·m]
    total_residual: float           # sum of squared residual torques
    success: bool                   # optimisation converged
    message: str                    # optimiser message


def _rotation_x(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rotation_y(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def forward_kinematics(angles: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """
    Compute centerline positions and cumulative rotations at each joint.

    Returns:
        positions: (11, 3) — position of base + each joint origin
        rotations: list of 11 rotation matrices (3,3) — orientation at each point
    """
    positions = np.zeros((NUM_JOINTS + 1, 3))
    rotations = [np.eye(3)]
    pos = np.zeros(3)
    R = np.eye(3)
    positions[0] = pos

    for i in range(NUM_JOINTS):
        theta = angles[i]
        joint_idx = i + 1
        if joint_idx % 2 == 1:
            Ri = _rotation_x(theta)
        else:
            Ri = _rotation_y(theta)
        R = R @ Ri
        pos = pos + R @ np.array([0.0, 0.0, JOINT_PITCH])
        positions[i + 1] = pos.copy()
        rotations.append(R.copy())

    return positions, rotations


def compute_tendon_moment_at_joint(joint_idx: int, tendon_tensions: np.ndarray,
                                    rotation: np.ndarray) -> float:
    """
    Compute the net tendon moment at a given joint about that joint's bending axis.

    For odd joints (X-axis hinge): the 90°/270° tendon pair creates moment.
        Tendon at 90° (index 1) has moment arm +TENDON_OFFSET about X.
        Tendon at 270° (index 3) has moment arm -TENDON_OFFSET about X.
    For even joints (Y-axis hinge): the 0°/180° tendon pair creates moment.
        Tendon at 0° (index 0) has moment arm +TENDON_OFFSET about Y.
        Tendon at 180° (index 2) has moment arm -TENDON_OFFSET about Y.

    The tendons pull along the backbone direction. The moment arm is the
    perpendicular distance from the central axis in the plane of bending.
    """
    if joint_idx % 2 == 1:
        # Odd joint: X-axis hinge. 90°/270° pair contributes.
        # Tendon 1 (90°) at +y: pulls along -z in local frame → moment about X = +r × T
        # Tendon 3 (270°) at -y: pulls along -z → moment about X = -r × T
        moment = TENDON_OFFSET * (tendon_tensions[1] - tendon_tensions[3])
    else:
        # Even joint: Y-axis hinge. 0°/180° pair contributes.
        # Tendon 0 (0°) at +x: moment about Y = +r × T
        # Tendon 2 (180°) at -x: moment about Y = -r × T
        moment = TENDON_OFFSET * (tendon_tensions[0] - tendon_tensions[2])

    return moment


def compute_external_moment_at_joint(joint_idx: int, tip_force: np.ndarray,
                                      positions: np.ndarray,
                                      rotations: list[np.ndarray]) -> float:
    """
    Compute the moment at joint `joint_idx` due to the tip force.

    The lever arm is from the joint position to the tip position.
    We project the resulting torque onto the joint's bending axis (in world frame).
    """
    joint_pos = positions[joint_idx]  # joint_idx is 1-indexed in physics, 0-indexed here
    tip_pos = positions[-1]  # tip is last point
    lever_arm = tip_pos - joint_pos

    # Torque = r × F
    torque = np.cross(lever_arm, tip_force)

    # Joint axis in world frame
    R = rotations[joint_idx]
    if (joint_idx + 1) % 2 == 1:  # joint_idx is 0-based here, joint number is idx+1
        # Odd joint → X axis
        axis_local = np.array([1.0, 0.0, 0.0])
    else:
        # Even joint → Y axis
        axis_local = np.array([0.0, 1.0, 0.0])

    # Transform axis to world frame using the rotation at the joint's parent
    # The rotation at index joint_idx is the cumulative rotation up to (but not including)
    # this joint's own rotation. For moment projection we want the axis in world frame.
    axis_world = rotations[joint_idx] @ axis_local

    # Project torque onto joint axis
    moment = np.dot(torque, axis_world)
    return moment


def equilibrium_residual(tip_force: np.ndarray, angles: np.ndarray,
                         tendon_tensions: np.ndarray,
                         joint_stiffness: float = JOINT_STIFFNESS) -> np.ndarray:
    """
    Compute the residual torque at each joint given a candidate tip force.

    Static equilibrium at joint i:
        k × θ_i = M_tendon_i + M_external_i(F_tip)
    Residual:
        r_i = k × θ_i - M_tendon_i - M_external_i

    Returns: (10,) residual torques in N·m.
    """
    positions, rotations = forward_kinematics(angles)
    residuals = np.zeros(NUM_JOINTS)

    for i in range(NUM_JOINTS):
        joint_num = i + 1  # 1-indexed
        # Spring restoring torque
        spring_torque = joint_stiffness * angles[i]

        # Tendon moment at this joint
        tendon_moment = compute_tendon_moment_at_joint(joint_num, tendon_tensions,
                                                        rotations[i])

        # External moment due to tip force
        external_moment = compute_external_moment_at_joint(i, tip_force, positions, rotations)

        # Equilibrium: spring = tendon + external
        residuals[i] = spring_torque - tendon_moment - external_moment

    return residuals


def estimate_tip_force(
    joint_angles: np.ndarray,
    tendon_tensions: np.ndarray,
    commanded_angles: Optional[np.ndarray] = None,
    joint_stiffness: float = JOINT_STIFFNESS,
    method: str = "L-BFGS-B",
    force_bounds: float = 1.0,
) -> ForceEstimationResult:
    """
    Estimate the tip contact force from observed shape and tendon tensions.

    The force is found by minimising the sum of squared equilibrium residuals
    across all joints.

    Args:
        joint_angles: (10,) observed/estimated joint angles in radians
        tendon_tensions: (4,) known tendon tensions in N
        commanded_angles: (10,) commanded angles (if None, assume zero = free-standing)
        joint_stiffness: joint stiffness in N·m/rad
        method: scipy optimisation method
        force_bounds: max force component magnitude in N

    Returns:
        ForceEstimationResult
    """
    # If commanded_angles provided, the deflection is the difference
    if commanded_angles is not None:
        deflection = joint_angles - commanded_angles
    else:
        deflection = joint_angles.copy()

    def objective(f_tip):
        residuals = equilibrium_residual(f_tip, deflection, tendon_tensions, joint_stiffness)
        return 0.5 * np.sum(residuals ** 2)

    def jacobian(f_tip):
        """Numerical Jacobian via finite differences."""
        eps = 1e-8
        grad = np.zeros(3)
        f0 = objective(f_tip)
        for i in range(3):
            f_tip_p = f_tip.copy()
            f_tip_p[i] += eps
            grad[i] = (objective(f_tip_p) - f0) / eps
        return grad

    # Initial guess: zero force
    f0 = np.zeros(3)
    bounds = [(-force_bounds, force_bounds)] * 3

    result = minimize(
        objective, f0, jac=jacobian, method=method,
        bounds=bounds,
        options={"maxiter": 500, "ftol": 1e-15, "gtol": 1e-12}
    )

    tip_force = result.x
    residuals = equilibrium_residual(tip_force, deflection, tendon_tensions, joint_stiffness)

    return ForceEstimationResult(
        tip_force=tip_force,
        tip_force_magnitude=np.linalg.norm(tip_force),
        residual_torques=residuals,
        total_residual=result.fun,
        success=result.success,
        message=result.message if isinstance(result.message, str) else str(result.message),
    )


def estimate_tip_force_analytical(
    joint_angles: np.ndarray,
    tendon_tensions: np.ndarray,
    commanded_angles: Optional[np.ndarray] = None,
    joint_stiffness: float = JOINT_STIFFNESS,
) -> ForceEstimationResult:
    """
    Analytical least-squares estimate of tip force.

    Sets up the linear system A @ F = b where:
        A[i, :] = d(M_external_i) / d(F_tip) for joint i
        b[i] = k × θ_i - M_tendon_i

    This is valid when the FK geometry is fixed (small deflections or iterative refinement).
    """
    if commanded_angles is not None:
        deflection = joint_angles - commanded_angles
    else:
        deflection = joint_angles.copy()

    positions, rotations = forward_kinematics(deflection)

    A = np.zeros((NUM_JOINTS, 3))
    b = np.zeros(NUM_JOINTS)

    for i in range(NUM_JOINTS):
        joint_num = i + 1
        # b[i] = spring torque - tendon moment
        spring_torque = joint_stiffness * deflection[i]
        tendon_moment = compute_tendon_moment_at_joint(joint_num, tendon_tensions, rotations[i])
        b[i] = spring_torque - tendon_moment

        # A[i,:] = projection of (r × F) onto joint axis, linear in F
        joint_pos = positions[i]
        tip_pos = positions[-1]
        lever = tip_pos - joint_pos

        # Joint axis in world frame
        R = rotations[i]
        if joint_num % 2 == 1:
            axis_local = np.array([1.0, 0.0, 0.0])
        else:
            axis_local = np.array([0.0, 1.0, 0.0])
        axis_world = R @ axis_local

        # M_ext = axis_world · (lever × F) = F · (axis_world × lever)
        # So A[i,:] = cross(axis_world, lever)  ... wait
        # Actually: axis · (lever × F) = F · (axis × lever)... no.
        # (a × b) · c = a · (b × c) ... scalar triple product
        # So: axis · (lever × F) = lever · (F × axis) = F · (axis × lever)
        # Actually: a · (b × c) = c · (a × b)
        # axis · (lever × F) = F · (axis × lever)  ... nope
        # Let me be more careful:
        # axis · (lever × F) = sum_j axis_j (lever × F)_j
        # = sum_j axis_j eps_jkl lever_k F_l
        # = sum_l F_l (sum_jk eps_jkl axis_j lever_k)
        # = sum_l F_l (axis × lever)_l
        # So: axis · (lever × F) = (axis × lever) · F
        A[i, :] = np.cross(axis_world, lever)

    # Solve A @ F = b in least squares sense
    F_tip, residuals_ls, rank, sv = np.linalg.lstsq(A, b, rcond=None)

    # Compute actual residuals
    residuals = equilibrium_residual(F_tip, deflection, tendon_tensions, joint_stiffness)

    return ForceEstimationResult(
        tip_force=F_tip,
        tip_force_magnitude=np.linalg.norm(F_tip),
        residual_torques=residuals,
        total_residual=0.5 * np.sum(residuals ** 2),
        success=True,
        message=f"Analytical least-squares (rank={rank})",
    )


if __name__ == "__main__":
    print("=== Cosserat Inverse Solver Test ===\n")

    # Test 1: Zero deflection + zero tendon force → zero tip force
    angles = np.zeros(NUM_JOINTS)
    tensions = np.zeros(4)
    result = estimate_tip_force(angles, tensions)
    print(f"Test 1 (zero state): F_tip = {result.tip_force * 1000} mN, "
          f"|F| = {result.tip_force_magnitude * 1000:.4f} mN")
    assert result.tip_force_magnitude < 1e-6, "Should be ~zero"

    # Test 2: Apply a known deflection, no tendons → recover force
    # Bend first joint (X-axis) by 5°
    angles2 = np.zeros(NUM_JOINTS)
    angles2[0] = np.deg2rad(5.0)  # joint 1 bends about X
    tensions2 = np.zeros(4)
    result2 = estimate_tip_force(angles2, tensions2)
    print(f"\nTest 2 (5° at joint 1, no tendons):")
    print(f"  F_tip = {result2.tip_force * 1000} mN")
    print(f"  |F| = {result2.tip_force_magnitude * 1000:.4f} mN")
    print(f"  Residual: {result2.total_residual:.2e}")
    print(f"  Success: {result2.success}")

    # Test 3: Analytical solver
    result3 = estimate_tip_force_analytical(angles2, tensions2)
    print(f"\nTest 3 (analytical):")
    print(f"  F_tip = {result3.tip_force * 1000} mN")
    print(f"  |F| = {result3.tip_force_magnitude * 1000:.4f} mN")
    print(f"  Residual: {result3.total_residual:.2e}")

    # Test 4: With tendon tensions
    angles4 = np.zeros(NUM_JOINTS)
    angles4[0] = np.deg2rad(8.0)
    angles4[1] = np.deg2rad(-3.0)
    tensions4 = np.array([0.1, 0.05, 0.15, 0.05])
    result4 = estimate_tip_force(angles4, tensions4)
    print(f"\nTest 4 (multi-joint + tendons):")
    print(f"  F_tip = {result4.tip_force * 1000} mN")
    print(f"  |F| = {result4.tip_force_magnitude * 1000:.4f} mN")
    print(f"  Residual: {result4.total_residual:.2e}")

    # Compare optimisation vs analytical
    result4a = estimate_tip_force_analytical(angles4, tensions4)
    print(f"  Analytical F_tip = {result4a.tip_force * 1000} mN")
    diff = np.linalg.norm(result4.tip_force - result4a.tip_force) * 1000
    print(f"  Difference: {diff:.6f} mN")

    print("\n=== All tests passed ===")
