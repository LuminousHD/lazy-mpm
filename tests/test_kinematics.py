"""Checks for the excavator URDF and the bucket IK.  Run: python -m pytest tests (from the repo root).

Needs torch, numpy, pytest; the FK cross-check also needs yourdfpy (skipped if missing).
"""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from fossor_sim import EXCAVATOR_URDF  # noqa: E402
from fossor_sim.kinematics import JOINT_NAMES, ExcavatorKinematics  # noqa: E402

torch.manual_seed(0)
K = ExcavatorKinematics(EXCAVATOR_URDF, dtype=torch.float64)


def rand_q(n, margin=0.05):
    lo, hi = K.lower + margin, K.upper - margin
    return lo + (hi - lo) * torch.rand(n, 5, dtype=torch.float64)


def test_fk_matches_yourdfpy():
    yourdfpy = pytest.importorskip("yourdfpy")
    u = yourdfpy.URDF.load(EXCAVATOR_URDF, load_meshes=False, build_scene_graph=True)
    q = rand_q(20)
    pos = K.forward(q)["pos"]
    for i in range(20):
        u.update_cfg({n: float(q[i, j]) for j, n in enumerate(JOINT_NAMES)})
        T = u.get_transform("bucket_tip", "base_link")
        assert torch.allclose(pos[i], torch.tensor(T[:3, 3], dtype=torch.float64), atol=1e-9)


def test_jacobian_matches_finite_differences():
    q = rand_q(50)
    J = K.jacobian(q)
    eps = 1e-6
    for j in range(5):
        dq = torch.zeros_like(q)
        dq[:, j] = eps
        num = (K.task(q + dq) - K.task(q - dq)) / (2 * eps)
        num[:, 3] = torch.remainder(num[:, 3] * 2 * eps + math.pi, 2 * math.pi) - math.pi
        num[:, 3] /= 2 * eps
        assert torch.allclose(J[:, :, j], num, atol=1e-5)


def test_bucket_geometry():
    q = torch.zeros(1, 5, dtype=torch.float64)
    fk = K.forward(q)
    pivot = fk["origins"][0, 4]
    wrist_axis_pt, wrist_axis = fk["origins"][0, 3], fk["axes"][0, 3]
    d = pivot - wrist_axis_pt
    d_perp = d - (d @ wrist_axis) * wrist_axis
    assert abs(d_perp.norm().item() * 1000 - 80.0) < 0.05          # 80 mm stick
    assert abs((fk["pos"][0] - pivot).norm().item() * 1000 - 82.7) < 0.1   # pivot to lip
    assert torch.allclose(fk["axes"][0, 4], wrist_axis, atol=1e-5)  # curl axis parallel to wrist flex


def test_ik_reaches_reachable_targets():
    n = 500
    q_goal = rand_q(n)
    target = K.task(q_goal)
    # start from a nearby posture (the action term always starts from the current joints)
    q0 = (q_goal + 0.3 * (torch.rand_like(q_goal) - 0.5)).clamp(K.lower, K.upper)
    q, err = K.ik(q0, target, iters=30)
    pos_err = err[:, :3].norm(dim=1)
    pitch_err = err[:, 3].abs()
    ok = (pos_err < 1e-3) & (pitch_err < math.radians(0.5))
    assert ok.float().mean() > 0.97, f"only {ok.float().mean():.1%} converged"


def test_ik_small_steps_are_smooth():
    """A 5 mm / 2 deg task-space step should need only a small joint change (no flips)."""
    q0 = rand_q(200, margin=0.3)
    t0 = K.task(q0)
    step = torch.tensor([0.005, 0.0, -0.005, math.radians(2)], dtype=torch.float64)
    q1, err = K.ik(q0, t0 + step, iters=5)
    assert (q1 - q0).abs().max(dim=1).values.median() < math.radians(10)


def test_pitch_convention():
    q = torch.zeros(1, 5, dtype=torch.float64)
    assert abs(math.degrees(K.task(q)[0, 3].item()) + 90) < 0.01   # zero pose: stick level, lip straight down
    q[0, 4] = math.radians(60)                                        # curl in by 60 deg -> lip rises
    assert abs(math.degrees(K.task(q)[0, 3].item()) + 30) < 0.01
    q[0, 0] = 1.0                                                     # pan does not change pitch
    assert abs(math.degrees(K.task(q)[0, 3].item()) + 30) < 0.01
    q = torch.zeros(1, 5, dtype=torch.float64)
    q[0, 3], q[0, 4] = math.radians(90), math.radians(45)             # stick hanging down, bucket curled 45
    assert abs(math.degrees(K.task(q)[0, 3].item()) - 45) < 0.01


def test_ik_respects_limits():
    q0 = rand_q(100)
    far = K.task(q0) + torch.tensor([0.5, 0.5, 0.5, 1.0], dtype=torch.float64)
    q, _ = K.ik(q0, far, iters=20)
    assert torch.all(q >= K.lower - 1e-12) and torch.all(q <= K.upper + 1e-12)
