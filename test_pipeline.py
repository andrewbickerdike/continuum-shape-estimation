"""
End-to-end pipeline test.

Tests the full chain:
    Random MuJoCo config → Render image → Model forward pass →
    Shape prediction → Forward kinematics → Cosserat inverse → Force vector

Can run in two modes:
1. With a trained model checkpoint (full pipeline)
2. Without checkpoint (tests simulation + FK + Cosserat only, uses GT angles for force estimation)
"""

import os
import sys
import logging
import argparse
import time

import numpy as np
import torch

os.environ.setdefault("MUJOCO_GL", "egl")

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def test_mujoco_simulation():
    """Test 1: MuJoCo model loads and produces valid data."""
    logger.info("=" * 60)
    logger.info("TEST 1: MuJoCo Simulation")
    logger.info("=" * 60)

    from sim.mujoco_robot import ContinuumRobotSim, NUM_JOINTS, JOINT_PITCH

    sim = ContinuumRobotSim(render_size=512)
    rng = np.random.default_rng(42)

    # Check model properties
    assert sim.model.nq == NUM_JOINTS, f"Expected {NUM_JOINTS} qpos, got {sim.model.nq}"
    logger.info(f"  Model: nq={sim.model.nq}, nv={sim.model.nv}, nu={sim.model.nu}")

    # Random configuration
    angles = sim.random_configuration(rng=rng)
    assert angles.shape == (NUM_JOINTS,)
    sim.set_joint_angles(angles)

    # Check centerline
    centerline = sim.get_centerline()
    assert centerline.shape == (NUM_JOINTS + 1, 3)
    logger.info(f"  Centerline shape: {centerline.shape}")

    # Check tip position
    tip = sim.get_tip_position()
    assert tip.shape == (3,)
    logger.info(f"  Tip position: [{tip[0]*1000:.3f}, {tip[1]*1000:.3f}, {tip[2]*1000:.3f}] mm")

    # Check rendering
    image = sim.render()
    assert image.shape == (512, 512, 3)
    assert image.dtype == np.uint8
    logger.info(f"  Rendered image: {image.shape}, range [{image.min()}, {image.max()}]")

    # Check FK consistency
    fk_centerline = sim.forward_kinematics(angles)
    fk_tip = fk_centerline[-1]
    tip_diff = np.linalg.norm(fk_tip - tip) * 1000
    logger.info(f"  FK vs MuJoCo tip difference: {tip_diff:.4f} mm")

    # Curvature
    curvature = sim.compute_curvature(centerline)
    assert curvature.shape == (9,)
    logger.info(f"  Curvature range: [{curvature.min():.2f}, {curvature.max():.2f}] 1/m")

    # Full sample
    sample = sim.get_sample(rng=rng)
    assert "image" in sample
    assert "joint_angles" in sample
    assert "centerline" in sample
    assert "curvature" in sample
    assert "tip_position" in sample
    assert "tendon_forces" in sample

    sim.close()
    logger.info("  PASSED\n")
    return True


def test_forward_kinematics():
    """Test 2: Forward kinematics correctness."""
    logger.info("=" * 60)
    logger.info("TEST 2: Forward Kinematics")
    logger.info("=" * 60)

    from sim.mujoco_robot import forward_kinematics_batch, JOINT_PITCH, NUM_JOINTS
    from models.shape_estimator import forward_kinematics_torch

    # Test zero angles → straight line along z
    angles_zero = np.zeros((1, NUM_JOINTS))
    cl = forward_kinematics_batch(angles_zero)
    expected_tip_z = NUM_JOINTS * JOINT_PITCH
    assert abs(cl[0, -1, 2] - expected_tip_z) < 1e-10, \
        f"Straight tip z: {cl[0, -1, 2]*1000:.6f} mm, expected {expected_tip_z*1000:.6f} mm"
    assert abs(cl[0, -1, 0]) < 1e-10 and abs(cl[0, -1, 1]) < 1e-10, \
        "Straight robot should have zero x,y at tip"
    logger.info(f"  Zero angles → tip at z={cl[0,-1,2]*1000:.4f} mm (expected {expected_tip_z*1000:.4f})")

    # Test PyTorch FK matches NumPy FK
    rng = np.random.default_rng(123)
    angles_np = rng.uniform(-0.15, 0.15, (8, NUM_JOINTS))
    cl_np = forward_kinematics_batch(angles_np)

    angles_torch = torch.from_numpy(angles_np).float()
    cl_torch = forward_kinematics_torch(angles_torch).numpy()

    max_diff = np.abs(cl_np - cl_torch).max()
    logger.info(f"  NumPy vs PyTorch FK max difference: {max_diff*1e6:.4f} µm")
    assert max_diff < 1e-6, f"FK mismatch: {max_diff}"

    # Test gradient flow
    angles_grad = torch.randn(4, NUM_JOINTS, requires_grad=True) * 0.1
    cl_grad = forward_kinematics_torch(angles_grad)
    loss = cl_grad[:, -1, :].sum()
    loss.backward()
    assert angles_grad.grad is not None
    assert not torch.any(torch.isnan(angles_grad.grad))
    logger.info(f"  Gradient flow OK, grad shape: {angles_grad.grad.shape}")

    logger.info("  PASSED\n")
    return True


def test_domain_randomisation():
    """Test 3: Domain randomisation augmentations."""
    logger.info("=" * 60)
    logger.info("TEST 3: Domain Randomisation")
    logger.info("=" * 60)

    from sim.dataset_generator import DomainRandomiser, DomainRandomisationConfig
    from sim.mujoco_robot import ContinuumRobotSim

    sim = ContinuumRobotSim(render_size=640)
    rng = np.random.default_rng(42)
    sim.set_joint_angles(sim.random_configuration(rng=rng))

    raw_image = sim.render()
    logger.info(f"  Raw image: {raw_image.shape}")

    config = DomainRandomisationConfig(output_size=518)
    randomiser = DomainRandomiser(config, rng=rng)

    # Test each augmentation
    augmentations = [
        ("barrel_distortion", randomiser.apply_barrel_distortion),
        ("vignetting", randomiser.apply_vignetting),
        ("point_light", randomiser.apply_point_light),
        ("specular_highlights", randomiser.apply_specular_highlights),
        ("tissue_background", randomiser.apply_tissue_background),
        ("motion_blur", randomiser.apply_motion_blur),
        ("gaussian_noise", randomiser.apply_gaussian_noise),
        ("jpeg_artefacts", randomiser.apply_jpeg_artefacts),
        ("brightness_contrast", randomiser.apply_brightness_contrast),
    ]

    for name, fn in augmentations:
        result = fn(raw_image.copy())
        assert result.shape[:2] == raw_image.shape[:2] or name == "jpeg_artefacts"
        assert result.dtype == np.uint8
        logger.info(f"  {name}: OK ({result.shape})")

    # Full pipeline
    aug_image = randomiser.apply_all(raw_image.copy())
    assert aug_image.shape == (518, 518, 3)
    logger.info(f"  Full augmentation pipeline: {aug_image.shape}")

    sim.close()
    logger.info("  PASSED\n")
    return True


def test_cosserat_inverse():
    """Test 4: Cosserat inverse force estimation."""
    logger.info("=" * 60)
    logger.info("TEST 4: Cosserat Inverse Solver")
    logger.info("=" * 60)

    from force.cosserat_inverse import (
        estimate_tip_force, estimate_tip_force_analytical,
        forward_kinematics, NUM_JOINTS, JOINT_STIFFNESS
    )

    # Test 1: Zero state → zero force
    angles = np.zeros(NUM_JOINTS)
    tensions = np.zeros(4)
    result = estimate_tip_force(angles, tensions)
    assert result.tip_force_magnitude < 1e-6
    logger.info(f"  Zero state → |F|={result.tip_force_magnitude*1000:.6f} mN (should be ~0)")

    # Test 2: Known deflection → estimate force
    angles2 = np.zeros(NUM_JOINTS)
    angles2[0] = np.deg2rad(5.0)
    result2 = estimate_tip_force(angles2, tensions)
    logger.info(f"  5° at J1 → F={result2.tip_force*1000} mN, |F|={result2.tip_force_magnitude*1000:.4f} mN")
    logger.info(f"    Residual: {result2.total_residual:.2e}, Success: {result2.success}")

    # Test 3: Analytical vs optimisation
    angles3 = np.zeros(NUM_JOINTS)
    angles3[0] = np.deg2rad(8.0)
    angles3[1] = np.deg2rad(-3.0)
    angles3[4] = np.deg2rad(5.0)
    tensions3 = np.array([0.1, 0.05, 0.15, 0.05])

    result_opt = estimate_tip_force(angles3, tensions3)
    result_ana = estimate_tip_force_analytical(angles3, tensions3)

    diff = np.linalg.norm(result_opt.tip_force - result_ana.tip_force)
    logger.info(f"  Multi-joint + tendons:")
    logger.info(f"    Optimisation: F={result_opt.tip_force*1000} mN")
    logger.info(f"    Analytical:   F={result_ana.tip_force*1000} mN")
    logger.info(f"    Difference: {diff*1000:.6f} mN")

    # Test 4: Commanded vs observed
    commanded = np.zeros(NUM_JOINTS)
    observed = np.zeros(NUM_JOINTS)
    observed[0] = np.deg2rad(2.0)  # deflected from command
    observed[2] = np.deg2rad(1.5)
    result4 = estimate_tip_force(observed, tensions, commanded_angles=commanded)
    logger.info(f"  Deflection from command → |F|={result4.tip_force_magnitude*1000:.4f} mN")

    logger.info("  PASSED\n")
    return True


def test_model_forward(checkpoint_path: str = None):
    """Test 5: Model forward pass (with or without checkpoint)."""
    logger.info("=" * 60)
    logger.info("TEST 5: Model Forward Pass")
    logger.info("=" * 60)

    from models.shape_estimator import ShapeEstimator, ShapeLoss

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if checkpoint_path and os.path.exists(checkpoint_path):
        logger.info(f"  Loading checkpoint: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = ckpt.get("config", {})
        model = ShapeEstimator(
            model_size=config.get("model_size", "small"),
            lora_rank=config.get("lora_rank", 8),
            input_size=config.get("input_size", 224),
            hidden_dim=config.get("hidden_dim", 512),
        )
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        logger.info("  No checkpoint — testing with random weights (input_size=224)")
        model = ShapeEstimator(
            model_size="small", lora_rank=8, use_lora=True,
            input_size=224, hidden_dim=512,
        )

    model = model.to(device).eval()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(f"  Parameters: {trainable:,} trainable / {total:,} total")

    # Forward pass with random input
    x = torch.randn(2, 3, 224, 224).to(device)
    with torch.no_grad():
        t0 = time.time()
        output = model(x)
        dt = time.time() - t0

    assert output["joint_angles"].shape == (2, 10)
    assert output["centerline"].shape == (2, 11, 3)
    assert output["tip_position"].shape == (2, 3)
    logger.info(f"  Forward pass: {dt*1000:.1f} ms")
    logger.info(f"  Joint angles: {output['joint_angles'].shape}")
    logger.info(f"  Centerline: {output['centerline'].shape}")
    logger.info(f"  Tip position: {output['tip_position'].shape}")

    # Test loss computation
    criterion = ShapeLoss()
    targets = {
        "joint_angles": torch.randn(2, 10).to(device) * 0.1,
        "centerline": output["centerline"].detach() + torch.randn_like(output["centerline"]) * 0.0001,
        "tip_position": output["tip_position"].detach() + torch.randn(2, 3).to(device) * 0.0001,
    }
    losses = criterion(output, targets)
    logger.info(f"  Loss: {losses['total_loss'].item():.6f}")

    logger.info("  PASSED\n")
    return True


def test_end_to_end(checkpoint_path: str = None):
    """Test 6: Full end-to-end pipeline."""
    logger.info("=" * 60)
    logger.info("TEST 6: End-to-End Pipeline")
    logger.info("=" * 60)

    from sim.mujoco_robot import ContinuumRobotSim, NUM_JOINTS
    from sim.dataset_generator import DomainRandomiser, DomainRandomisationConfig
    from models.shape_estimator import ShapeEstimator, forward_kinematics_torch
    from force.cosserat_inverse import estimate_tip_force, estimate_tip_force_analytical
    import cv2
    from torchvision import transforms

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(99)

    # Step 1: Simulate
    logger.info("  Step 1: MuJoCo simulation...")
    sim = ContinuumRobotSim(render_size=640)
    angles_gt = sim.random_configuration(rng=rng)
    tendon_forces = sim.random_tendon_forces(max_force=0.2, rng=rng)
    sim.set_joint_angles(angles_gt)
    sim.set_tendon_forces(tendon_forces)
    sim.step_to_equilibrium(n_steps=200)
    actual_angles = sim.get_joint_angles()
    raw_image = sim.render()
    logger.info(f"    GT angles (deg): {np.rad2deg(actual_angles).round(2)}")
    logger.info(f"    Tendon forces: {tendon_forces.round(4)}")

    # Step 2: Domain randomisation
    logger.info("  Step 2: Domain randomisation...")
    dr_config = DomainRandomisationConfig(output_size=224)
    randomiser = DomainRandomiser(dr_config, rng=rng)
    aug_image = randomiser.apply_all(raw_image.copy())
    logger.info(f"    Augmented image: {aug_image.shape}")

    # Step 3: Model inference
    logger.info("  Step 3: Model inference...")
    use_trained = checkpoint_path and os.path.exists(checkpoint_path)
    if use_trained:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = ckpt.get("config", {})
        input_size = config.get("input_size", 224)
        model = ShapeEstimator(
            model_size=config.get("model_size", "small"),
            lora_rank=config.get("lora_rank", 8),
            input_size=input_size,
            hidden_dim=config.get("hidden_dim", 512),
        )
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        input_size = 224
        model = ShapeEstimator(model_size="small", lora_rank=8, input_size=input_size)
        logger.info("    (Using random model weights — predictions won't be meaningful)")

    model = model.to(device).eval()

    # Preprocess image
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    img_tensor = transform(aug_image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor)

    pred_angles = output["joint_angles"][0].cpu().numpy()
    pred_centerline = output["centerline"][0].cpu().numpy()
    pred_tip = output["tip_position"][0].cpu().numpy()

    logger.info(f"    Predicted angles (deg): {np.rad2deg(pred_angles).round(2)}")
    logger.info(f"    Predicted tip (mm): {pred_tip * 1000}")

    if use_trained:
        angle_err = np.rad2deg(np.abs(pred_angles - actual_angles)).mean()
        tip_err = np.linalg.norm(pred_tip - sim.get_tip_position()) * 1000
        logger.info(f"    Angle error: {angle_err:.3f}°, Tip error: {tip_err:.3f} mm")

    # Step 4: Force estimation
    logger.info("  Step 4: Cosserat inverse force estimation...")

    # Use predicted angles (or GT if no trained model)
    angles_for_force = pred_angles if use_trained else actual_angles

    result_opt = estimate_tip_force(angles_for_force, tendon_forces)
    result_ana = estimate_tip_force_analytical(angles_for_force, tendon_forces)

    logger.info(f"    Optimisation: F={result_opt.tip_force*1000} mN, "
                f"|F|={result_opt.tip_force_magnitude*1000:.4f} mN")
    logger.info(f"    Analytical:   F={result_ana.tip_force*1000} mN, "
                f"|F|={result_ana.tip_force_magnitude*1000:.4f} mN")
    logger.info(f"    Residual: {result_opt.total_residual:.2e}")

    sim.close()
    logger.info("  PASSED\n")
    return True


def main():
    parser = argparse.ArgumentParser(description="End-to-end pipeline test")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to trained model checkpoint (optional)")
    args = parser.parse_args()

    results = {}
    tests = [
        ("MuJoCo Simulation", test_mujoco_simulation),
        ("Forward Kinematics", test_forward_kinematics),
        ("Domain Randomisation", test_domain_randomisation),
        ("Cosserat Inverse", test_cosserat_inverse),
        ("Model Forward Pass", lambda: test_model_forward(args.checkpoint)),
        ("End-to-End Pipeline", lambda: test_end_to_end(args.checkpoint)),
    ]

    passed = 0
    failed = 0
    for name, test_fn in tests:
        try:
            result = test_fn()
            results[name] = "PASSED"
            passed += 1
        except Exception as e:
            logger.error(f"FAILED: {name} — {e}")
            import traceback
            traceback.print_exc()
            results[name] = f"FAILED: {e}"
            failed += 1

    # Summary
    print("\n" + "=" * 60)
    print("PIPELINE TEST SUMMARY")
    print("=" * 60)
    for name, status in results.items():
        symbol = "PASS" if status == "PASSED" else "FAIL"
        print(f"  [{symbol}] {name}")
    print(f"\n  {passed}/{passed + failed} tests passed")
    print("=" * 60)

    return failed == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
