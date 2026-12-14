"""Forward kinematics and bucket IK for the 5-joint SO-101 excavator (batched, torch).

Pure torch, no simulator: the same code drives the Isaac Lab action term and the real arm.

Task space (4-D), all in the robot base frame (base_link, z up):
    x, y, z  position of the middle of the bucket lip (frame `bucket_tip`), metres
    pitch    angle of the bucket floor (heel -> lip) above the horizontal, measured in the arm's vertical plane,
             radians in (-pi, pi]. The arm digs like a backhoe (the bucket mouth faces the base), so
             0 = floor level with the lip pointing back toward the base, > 0 = lip raised (curled in, carrying),
             -pi/2 = lip straight down. atan2-based: no singularity at +-90 deg; it wraps only when the
             lip points level and away from the base.
The arm has 5 joints and the task has 4 numbers, so one degree of freedom is left over (how the angle is shared
between the wrist and the bucket). Damped least squares takes the smallest joint step, which keeps the motion
smooth and close to the current posture. Roll is not controllable, and yaw follows the shoulder pan.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import torch

JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "bucket")
TIP_LINK = "bucket_tip"


def _rpy_to_matrix(r: float, p: float, y: float) -> torch.Tensor:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return torch.tensor([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=torch.float64)


def _origin(el) -> torch.Tensor:
    T = torch.eye(4, dtype=torch.float64)
    o = el.find("origin")
    if o is not None:
        xyz = [float(v) for v in o.get("xyz", "0 0 0").split()]
        rpy = [float(v) for v in o.get("rpy", "0 0 0").split()]
        T[:3, :3] = _rpy_to_matrix(*rpy)
        T[:3, 3] = torch.tensor(xyz, dtype=torch.float64)
    return T


def _axis_angle(axis: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (N,3,3) about a fixed unit axis (3,) by angles q (N,)."""
    x, y, z = axis
    c, s = torch.cos(q), torch.sin(q)
    C = 1 - c
    R = torch.stack([
        c + x * x * C, x * y * C - z * s, x * z * C + y * s,
        y * x * C + z * s, c + y * y * C, y * z * C - x * s,
        z * x * C - y * s, z * y * C + x * s, c + z * z * C,
    ], dim=-1)
    return R.reshape(-1, 3, 3)


class ExcavatorKinematics:
    """Kinematic chain base_link -> bucket_tip, read from the URDF."""

    def __init__(self, urdf_path: str, device: str | torch.device = "cpu", dtype=torch.float32):
        root = ET.parse(urdf_path).getroot()
        joints = {j.find("child").get("link"): j for j in root.findall("joint")}
        chain = []
        link = TIP_LINK
        while link in joints:
            j = joints[link]
            chain.append(j)
            link = j.find("parent").get("link")
        chain.reverse()
        self.base_link = link
        self.device, self.dtype = torch.device(device), dtype
        # fold fixed joints into the next transform
        self._steps = []   # list of (T_fixed (4,4), axis (3,) or None, joint index or None)
        pending = torch.eye(4, dtype=torch.float64)
        lower, upper = [], []
        names = []
        for j in chain:
            T = pending @ _origin(j)
            if j.get("type") == "fixed":
                pending = T
                continue
            axis = torch.tensor([float(v) for v in j.find("axis").get("xyz").split()], dtype=torch.float64)
            self._steps.append((T, axis / axis.norm()))
            lim = j.find("limit")
            lower.append(float(lim.get("lower")))
            upper.append(float(lim.get("upper")))
            names.append(j.get("name"))
            pending = torch.eye(4, dtype=torch.float64)
        self._tip_T = pending
        if tuple(names) != JOINT_NAMES:
            raise ValueError(f"unexpected joint chain {names}")
        cast = lambda t: t.to(device=self.device, dtype=dtype)
        self._steps = [(cast(T), cast(a)) for T, a in self._steps]
        self._tip_T = cast(self._tip_T)
        self.lower = cast(torch.tensor(lower))
        self.upper = cast(torch.tensor(upper))
        self.joint_names = JOINT_NAMES

    # ------------------------------------------------------------------ FK
    def forward(self, q: torch.Tensor):
        """q (N,5) -> dict with tip position (N,3), tip rotation (N,3,3), joint origins (N,5,3), joint axes (N,5,3)."""
        N = q.shape[0]
        T = torch.eye(4, device=self.device, dtype=self.dtype).expand(N, 4, 4).clone()
        origins, axes = [], []
        for i, (Tf, axis) in enumerate(self._steps):
            T = T @ Tf
            origins.append(T[:, :3, 3])
            axes.append(T[:, :3, :3] @ axis)
            Rj = torch.eye(4, device=self.device, dtype=self.dtype).expand(N, 4, 4).clone()
            Rj[:, :3, :3] = _axis_angle(axis, q[:, i])
            T = T @ Rj
        T = T @ self._tip_T
        return {"pos": T[:, :3, 3], "rot": T[:, :3, :3], "origins": torch.stack(origins, 1), "axes": torch.stack(axes, 1)}

    def task(self, q: torch.Tensor, fk=None) -> torch.Tensor:
        """q (N,5) -> task vector (N,4): lip x, y, z, bucket pitch."""
        fk = fk or self.forward(q)
        fwd = fk["rot"][:, :, 0]                      # tip x-axis: along the floor toward the lip
        a = fk["axes"][:, 4]                           # curl axis: horizontal, normal to the arm's plane
        z = torch.zeros_like(a)
        z[:, 2] = 1.0
        h = torch.nn.functional.normalize(torch.cross(z, a, dim=-1), dim=-1)   # horizontal, toward the base
        pitch = torch.atan2((fwd * z).sum(-1), (fwd * h).sum(-1))
        return torch.cat([fk["pos"], pitch[:, None]], dim=1)

    def jacobian(self, q: torch.Tensor, fk=None) -> torch.Tensor:
        """Analytic task Jacobian (N,4,5)."""
        fk = fk or self.forward(q)
        w = fk["axes"]                                  # (N,5,3)
        r = fk["pos"][:, None, :] - fk["origins"]       # (N,5,3)
        Jp = torch.cross(w, r, dim=-1).transpose(1, 2)  # (N,3,5)
        a = w[:, 4]                                     # curl axis; every pitch joint is parallel to it
        Jpitch = (w * a[:, None, :]).sum(-1)[:, None, :]    # rotating about +a raises the lip; pan: 0
        return torch.cat([Jp, Jpitch], dim=1)

    # ------------------------------------------------------------------ IK
    def ik(self, q: torch.Tensor, target: torch.Tensor, iters: int = 10, damping: float = 0.02,
           pitch_weight: float = 0.05, max_step: float = 0.2):
        """Damped-least-squares IK from q (N,5) toward target (N,4). Returns (q_new, task_error (N,4)).

        pitch_weight converts radians to metres in the error metric (0.05 m per rad: 1 deg of pitch counts
        like ~0.9 mm of lip position). max_step caps the joint change per iteration (rad).
        Joint limits are enforced by clamping after every iteration.
        """
        W = torch.tensor([1.0, 1.0, 1.0, pitch_weight], device=self.device, dtype=self.dtype)
        lam2 = damping ** 2
        eye = torch.eye(4, device=self.device, dtype=self.dtype)
        q = q.clone()
        for _ in range(iters):
            fk = self.forward(q)
            err = _wrap_pitch(target - self.task(q, fk))
            J = self.jacobian(q, fk) * W[None, :, None]
            e = err * W
            JJt = J @ J.transpose(1, 2) + lam2 * eye
            dq = (J.transpose(1, 2) @ torch.linalg.solve(JJt, e[..., None])).squeeze(-1)
            dq = dq.clamp(-max_step, max_step)
            q = torch.minimum(torch.maximum(q + dq, self.lower), self.upper)
        err = _wrap_pitch(target - self.task(q))
        return q, err


def _wrap_pitch(err: torch.Tensor) -> torch.Tensor:
    err = err.clone()
    err[:, 3] = torch.remainder(err[:, 3] + math.pi, 2 * math.pi) - math.pi
    return err
