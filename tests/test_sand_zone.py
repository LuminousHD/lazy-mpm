"""CPU tests of the zone logic (no Isaac, no Newton): python -m pytest tests/test_sand_zone.py"""
import math
import os
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fossor_sim.sand_zone import (BUCKET_TIP_LOCAL, CORE, FROZEN, SHELL, ZoneCfg, ZoneLogic, bucket_corners,  # noqa: E402
                                  bucket_frame, in_oriented_box, quat_rotate)

V = 0.008


def bed(nx=25, ny=20, nz=8, x0=0.12, y0=-0.08, z0=-0.06):
    """A lattice of particles (1, n, 3) at voxel centres of a 20x16x6 cm bed with the surface at z = 0."""
    xs = torch.arange(nx) * V + x0 + V / 2
    ys = torch.arange(ny) * V + y0 + V / 2
    zs = torch.arange(nz) * V + z0 + V / 2
    g = torch.stack(torch.meshgrid(xs, ys, zs, indexing="ij"), -1).view(1, -1, 3)
    return g


def pose(x=0.22, z=-0.03, pitch=0.0):
    """bucket_link origin and rotation (identity rotated about y by pitch), lip and wrist, for one env."""
    c, s = math.cos(pitch), math.sin(pitch)
    R = torch.tensor([[[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]])
    origin = torch.tensor([[x, 0.0, z + 0.058]])   # bucket box spans about -5.8..1.4 cm in y_local; this is a test pose
    lip = origin + torch.einsum("eij,j->ei", R, torch.tensor(BUCKET_TIP_LOCAL))
    wrist = origin + torch.tensor([[0.0, 0.0, 0.08]])
    return origin, R, lip, wrist


def test_quat_conventions():
    q_wxyz = torch.tensor([[math.cos(0.3), 0.0, 0.0, math.sin(0.3)]])   # 0.6 rad about z
    q_xyzw = torch.cat([q_wxyz[:, 1:], q_wxyz[:, :1]], dim=-1)
    v = torch.tensor([[1.0, 0.0, 0.0]])
    a = quat_rotate(q_wxyz, v, True)
    b = quat_rotate(q_xyzw, v, False)
    assert torch.allclose(a, b, atol=1e-6)
    assert torch.allclose(a, torch.tensor([[math.cos(0.6), math.sin(0.6), 0.0]]), atol=1e-6)
    o, R = bucket_frame(torch.zeros(1, 3), q_wxyz, True)
    assert torch.allclose(R[0] @ v[0], a[0], atol=1e-6)


def test_oriented_box_and_corners():
    origin, R, lip, wrist = pose(pitch=0.4)
    c = bucket_corners(origin, R)
    assert c.shape == (1, 8, 3)
    centre = c.mean(dim=1, keepdim=True)
    assert in_oriented_box(centre, origin, R, 0.0).all()
    far = centre + torch.tensor([[[0.2, 0.0, 0.0]]])
    assert not in_oriented_box(far, origin, R, 0.0).any()


@pytest.mark.parametrize("mode", ["fixed", "scaled"])
def test_reset_wakes_only_near_bucket(mode):
    p = bed()
    v = torch.zeros_like(p)
    z = ZoneLogic(ZoneCfg(mode=mode), 1, p.shape[1], "cpu")
    origin, R, lip, wrist = pose()
    z.reset(p, v, origin, R, lip, wrist)
    st = z.state[0]
    assert (st == CORE).any() and (st == SHELL).any() and (st == FROZEN).any()
    lo, hi = z.boxes
    # everything inside the core box is CORE, and nothing far below it is live
    inside = ZoneLogic.inside(p, lo, hi)[0]
    assert (st[inside] == CORE).all()
    deep = p[0, :, 2] < lo[0, 2] - 0.02
    assert (st[deep] == FROZEN).all()
    # the shell surrounds the core: every SHELL particle is outside the core box
    assert not inside[st == SHELL].any()


def test_scaled_box_smaller_when_shallow_and_follows_direction():
    p = bed()
    v = torch.zeros_like(p)
    cfg = ZoneCfg(mode="scaled")
    z = ZoneLogic(cfg, 1, p.shape[1], "cpu")
    origin, R, lip, wrist = pose(z=-0.035)
    z.reset(p, v, origin, R, lip, wrist)
    deep_n = (z.state != FROZEN).sum().item()
    z2 = ZoneLogic(cfg, 1, p.shape[1], "cpu")
    o2, R2, l2, w2 = pose(z=-0.005)
    z2.reset(p, v, o2, R2, l2, w2)
    assert (z2.state != FROZEN).sum().item() < deep_n
    # moving toward -x (toward the base): the -x face gets the "ahead" margin
    o3, R3, l3, w3 = pose(x=0.21, z=-0.035)
    z.update(p, v, o3, R3, l3, w3, dt=1 / 120)
    lo, hi = z.boxes
    c = bucket_corners(o3, R3)
    m_minus_x = c[0, :, 0].min() - lo[0, 0]
    m_plus_x = hi[0, 0] - c[0, :, 0].max()
    assert m_minus_x > m_plus_x


def test_sleep_then_freeze_and_wake_again():
    p = bed()
    v = torch.zeros_like(p)
    cfg = ZoneCfg(mode="fixed", margin=0.03, n_sleep=3)
    z = ZoneLogic(cfg, 1, p.shape[1], "cpu")
    o, R, lip, w = pose(x=0.16)
    z.reset(p, v, o, R, lip, w)
    was_core = z.state[0] == CORE
    # move the bucket far away and up: old core sleeps to SHELL after n_sleep slow updates, then freezes
    o2, R2, l2, w2 = pose(x=0.30, z=0.05)
    for _ in range(cfg.n_sleep + 2):
        z.update(p, v, o2, R2, l2, w2, dt=1 / 120)
    lo, hi = z.boxes
    far_old = was_core & ~ZoneLogic.inside(p, lo - 0.03, hi + 0.03)[0]
    assert far_old.any()
    assert (z.state[0][far_old] == FROZEN).all()
    # fast particles do not sleep
    z3 = ZoneLogic(cfg, 1, p.shape[1], "cpu")
    z3.reset(p, v, o, R, lip, w)
    fast = torch.full_like(p, 0.0)
    fast[..., 2] = -0.1
    for _ in range(cfg.n_sleep + 2):
        z3.update(p, fast, o2, R2, l2, w2, dt=1 / 120)
    assert (z3.state[0][was_core] == CORE).all()
    # come back: frozen sand wakes
    z.update(p, v, o, R, lip, w, dt=1 / 120)
    assert (z.state[0][was_core & ZoneLogic.inside(p, *z.boxes)[0]] == CORE).all()
    assert z.wake_events[0] > 0


def test_lift_bucket_mode_keeps_only_bucket():
    p = bed()
    v = torch.zeros_like(p)
    cfg = ZoneCfg(mode="scaled", lift_mode="bucket")
    z = ZoneLogic(cfg, 1, p.shape[1], "cpu")
    o, R, lip, w = pose(z=-0.03)
    z.reset(p, v, o, R, lip, w)
    # put some particles inside the bucket box and lift the bucket clear of the surface
    o2, R2, l2, w2 = pose(z=0.06)
    inb = bucket_corners(o2, R2).mean(dim=1)   # bucket box centre
    p2 = p.clone()
    p2[0, :10] = inb[0]
    z.update(p2, v, o2, R2, l2, w2, dt=1 / 120, lift_phase=True)
    st = z.state[0]
    assert (st[:10] == CORE).all()
    assert (st[10:] == FROZEN).all()
