"""Live sand zone that follows the bucket.

Only the sand near the bucket is simulated. Every sand particle is in one of three states:

- CORE:   ACTIVE flag set, normal mass. Simulated as usual.
- SHELL:  ACTIVE flag set, mass 0. Newton's implicit MPM treats a zero-density particle as a kinematic boundary
          condition (infinite mass, the grid velocity at its location is its own velocity, which we hold at 0), so
          the shell is a layer of rigid sand that the core leans on. Its position is also pinned each step.
- FROZEN: ACTIVE flag cleared. Newton (>= f94c37c5, PR #6041) leaves it out of the solve AND the sparse grid, and
          keeps its position, velocity, strain, plastic compaction and stress untouched, so waking it resumes where
          it stopped.

The zone is a world-axis-aligned BOX per env (not a column down to the floor): sand deeper than the box floor only
supports the box, so the shell's floor stands in for it.

Box options (both are tested against a fully live bed):
  "fixed":  the bucket's AABB grown by `margin` horizontally on every side and `below` under it.
  "scaled": margins scale with d = how deep the bucket's lowest point is below the sand surface:
            ahead (direction of the lip's horizontal travel) k_ahead * d, sides k_side * d, behind k_behind * d,
            each at least `min_margin`; `below` under the bucket. Unknown direction -> ahead on all sides.
The box has no top (air costs nothing). The shell is the box grown by `shell` metres on every side, floor included.

Transitions, every update:
  wake:    SHELL / FROZEN inside the core box (or within `safety` of the bucket or stick) -> CORE
  shell:   FROZEN inside the shell box -> SHELL (pinned where it is)
  sleep:   CORE outside the core box, slower than v_sleep for n_sleep updates -> SHELL
  freeze:  SHELL outside the shell box -> FROZEN
Lift (optional, lift_mode="bucket"): once the lip is `lift_clear` above the surface, only the sand inside the
bucket's own (oriented) box grown by `lift_margin` stays CORE; everything else freezes at once, no shell.

ZoneLogic is plain torch (unit-tested on CPU, tests/test_sand_zone.py). NewtonSandZone writes the states into
Newton's particle flags / masses / state arrays (Isaac Lab main only).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

CORE, SHELL, FROZEN = 0, 1, 2

# bucket_link collision mesh AABB in the link frame [m] (meshes/bucket_M_55x55x41.stl with the URDF's
# rpy (-pi/2, -pi/2, 0)); the lip (bucket_tip) is at (0.0598, -0.0572, 0) in this frame.
BUCKET_BOX_LOCAL = ((-0.0140, -0.0584, -0.0308), (0.0598, 0.0140, 0.0308))
BUCKET_TIP_LOCAL = (0.0597546, -0.0572132, 0.0)


@dataclass
class ZoneCfg:
    mode: str = "scaled"          # "fixed" or "scaled"
    surface_z: float = 0.0        # initial sand surface height in the env frame [m]
    voxel: float = 0.008
    # fixed box (option 1)
    margin: float = 0.09          # horizontal margin on every side [m] (2.5 d at d = 3.5 cm, phi 40 deg)
    below: float = 0.02           # below the bucket's lowest point [m] (both options)
    # depth-scaled box (option 2)
    k_ahead: float = 2.2          # passive wedge: d tan(45 + phi/2) = 1.6-2.1 d for phi 25-40 deg
    k_side: float = 1.5           # side crescents + trench wall slumping back to repose
    k_behind: float = 1.0         # trench wall slumping only
    min_margin: float = 0.016     # 2 voxels, when the bucket is above the sand or barely in it [m]
    v_dir: float = 0.01           # lip speed above which its travel direction is updated [m/s]
    # shell and sleep
    shell: float = 0.016          # shell thickness [m] (2 voxels)
    v_sleep: float = 0.01         # [m/s]
    n_sleep: int = 10             # updates
    # safety net
    safety: float = 0.01          # wake anything this close to the bucket box or the stick [m]
    stick_radius: float = 0.015   # stick modelled as a capsule from wrist_link to bucket_link [m]
    # after the scoop
    lift_mode: str = "keep"       # "keep" (same zone) or "bucket" (only the bucket's contents stay live)
    lift_margin: float = 0.02     # live region around the bucket's oriented box in "bucket" mode [m]
    lift_clear: float = 0.01      # switch once the lip is this far above the surface [m]


def quat_rotate(q: torch.Tensor, v: torch.Tensor, wxyz: bool) -> torch.Tensor:
    """Rotate v (..., 3) by unit quaternions q (..., 4) given as wxyz or xyzw."""
    if wxyz:
        w, xyz = q[..., :1], q[..., 1:]
    else:
        w, xyz = q[..., 3:], q[..., :3]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def bucket_frame(pos: torch.Tensor, quat: torch.Tensor, wxyz: bool):
    """Origin (E, 3) and rotation matrix (E, 3, 3) (columns = link axes) of bucket_link."""
    eye = torch.eye(3, device=pos.device, dtype=pos.dtype).expand(pos.shape[0], 3, 3)
    cols = quat_rotate(quat[:, None, :].expand(-1, 3, -1), eye, wxyz)   # row i = rotated axis i
    return pos, cols.transpose(1, 2)


def bucket_corners(origin: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """The 8 corners (E, 8, 3) of the bucket's local box."""
    lo, hi = BUCKET_BOX_LOCAL
    c = torch.tensor([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
                     device=origin.device, dtype=origin.dtype)
    return origin[:, None, :] + torch.einsum("eij,kj->eki", R, c)


def in_oriented_box(p: torch.Tensor, origin: torch.Tensor, R: torch.Tensor, grow: float) -> torch.Tensor:
    """p (E, n, 3) inside the bucket's local box grown by `grow` on every side."""
    lo, hi = BUCKET_BOX_LOCAL
    local = torch.einsum("eji,enj->eni", R, p - origin[:, None, :])   # R^T (p - o)
    lo_t = torch.tensor(lo, device=p.device, dtype=p.dtype) - grow
    hi_t = torch.tensor(hi, device=p.device, dtype=p.dtype) + grow
    return ((local >= lo_t) & (local <= hi_t)).all(dim=-1)


def seg_dist(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Distance from p (E, n, 3) to the segments a-b (E, 3)."""
    ab = (b - a)[:, None, :]
    t = (((p - a[:, None, :]) * ab).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-12)).clamp(0.0, 1.0)
    return (p - (a[:, None, :] + t[..., None] * ab)).norm(dim=-1)


class ZoneLogic:
    """Per-particle zone states for E envs x n particles. All inputs in the env frame; no host syncs."""

    def __init__(self, cfg: ZoneCfg, num_envs: int, n: int, device):
        self.cfg = cfg
        self.E, self.n = num_envs, n
        self.device = device
        self.state = torch.full((num_envs, n), CORE, dtype=torch.int8, device=device)
        self.slow = torch.zeros((num_envs, n), dtype=torch.int16, device=device)
        self.wake_age = torch.full((num_envs, n), 1000, dtype=torch.int16, device=device)
        self.pin = torch.zeros((num_envs, n, 3), device=device)
        self.dir = torch.zeros((num_envs, 2), device=device)
        self.dir_known = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.prev_lip = None
        self.lifting = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.boxes = None   # (core_lo, core_hi) of the last update, for logging
        # GPU-side stats (read once at the end)
        self.peak_live = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.peak_core = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.wake_events = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.max_wake_speed = torch.zeros(num_envs, device=device)
        self.history = []   # (3,) mean counts per update, kept on the device

    # ------------------------------------------------------------------ boxes
    def core_box(self, corners: torch.Tensor, lip: torch.Tensor, dt: float):
        """Core box (lo, hi) (E, 3) from the bucket corners (E, 8, 3) and lip (E, 3)."""
        cfg = self.cfg
        lo_b, hi_b = corners.min(dim=1).values, corners.max(dim=1).values
        if self.prev_lip is not None and dt > 0:
            v = (lip[:, :2] - self.prev_lip[:, :2]) / dt
            s = v.norm(dim=-1)
            moving = s > cfg.v_dir
            self.dir = torch.where(moving[:, None], v / s.clamp_min(1e-9)[:, None], self.dir)
            self.dir_known = self.dir_known | moving
        self.prev_lip = lip.clone()
        E = lip.shape[0]
        if cfg.mode == "fixed":
            m = torch.full((E, 4), cfg.margin, device=lip.device)   # -x, +x, -y, +y
        elif cfg.mode == "scaled":
            d = (cfg.surface_z - lo_b[:, 2]).clamp_min(0.0)
            ahead, side, behind = cfg.k_ahead * d, cfg.k_side * d, cfg.k_behind * d
            faces = []
            for comp in (-self.dir[:, 0], self.dir[:, 0], -self.dir[:, 1], self.dir[:, 1]):
                f = side + (ahead - side) * comp.clamp_min(0) + (behind - side) * (-comp).clamp_min(0)
                f = torch.where(self.dir_known, f, ahead)
                faces.append(f.clamp_min(cfg.min_margin))
            m = torch.stack(faces, dim=-1)
        else:
            raise ValueError(f"unknown zone mode {cfg.mode!r}")
        inf = torch.full_like(lo_b[:, 2], 1.0e6)
        lo = torch.stack([lo_b[:, 0] - m[:, 0], lo_b[:, 1] - m[:, 2], lo_b[:, 2] - cfg.below], dim=-1)
        hi = torch.stack([hi_b[:, 0] + m[:, 1], hi_b[:, 1] + m[:, 3], inf], dim=-1)
        return lo, hi

    @staticmethod
    def inside(p, lo, hi):
        return ((p >= lo[:, None, :]) & (p <= hi[:, None, :])).all(dim=-1)

    # ------------------------------------------------------------------ update
    def reset(self, pos, vel, origin, R, lip, wrist):
        """Freeze everything, then wake the zone around the current bucket pose."""
        self.state.fill_(FROZEN)
        self.slow.zero_()
        self.wake_age.fill_(1000)
        self.pin.copy_(pos)
        self.prev_lip = None
        self.dir.zero_()
        self.dir_known.zero_()
        self.lifting.zero_()
        return self.update(pos, vel, origin, R, lip, wrist, dt=0.0)

    def update(self, pos, vel, origin, R, lip, wrist, dt: float, lift_phase: bool = False):
        """One zone update. pos, vel (E, n, 3); bucket_link origin (E, 3) and rotation R (E, 3, 3); lip, wrist (E, 3).
        Returns (old_state, new_state)."""
        cfg = self.cfg
        corners = bucket_corners(origin, R)
        lo, hi = self.core_box(corners, lip, dt)
        self.boxes = (lo, hi)
        s = torch.tensor([cfg.shell, cfg.shell, cfg.shell], device=pos.device)
        in_core = self.inside(pos, lo, hi)
        in_shell = self.inside(pos, lo - s, hi + s)
        near = in_oriented_box(pos, origin, R, cfg.safety) | (seg_dist(pos, wrist, origin) < cfg.stick_radius + cfg.safety)
        in_core = in_core | near

        speed = vel.norm(dim=-1)
        self.slow = torch.where(speed < cfg.v_sleep, (self.slow + 1).clamp_max(30000), torch.zeros_like(self.slow))
        old = self.state
        new = old.clone()
        new = torch.where((old != CORE) & in_core, torch.full_like(new, CORE), new)
        new = torch.where((old == FROZEN) & in_shell & ~in_core, torch.full_like(new, SHELL), new)
        new = torch.where((old == CORE) & ~in_core & (self.slow >= cfg.n_sleep), torch.full_like(new, SHELL), new)
        new = torch.where((old == SHELL) & ~in_shell & ~in_core, torch.full_like(new, FROZEN), new)

        if cfg.lift_mode == "bucket" and lift_phase:
            self.lifting = self.lifting | (lip[:, 2] > cfg.surface_z + cfg.lift_clear)
            keep = in_oriented_box(pos, origin, R, cfg.lift_margin)
            lift_state = torch.where(keep, torch.full_like(new, CORE), torch.full_like(new, FROZEN))
            new = torch.where(self.lifting[:, None], lift_state, new)

        became_shell = (new == SHELL) & (old != SHELL)
        self.pin = torch.where(became_shell[..., None], pos, self.pin)
        woke = (new == CORE) & (old != CORE)
        self.wake_age = torch.where(woke, torch.zeros_like(self.wake_age), (self.wake_age + 1).clamp_max(1000))
        self.state = new

        # stats (device only)
        fresh = (self.wake_age < 5) & (new == CORE)
        self.max_wake_speed = torch.maximum(self.max_wake_speed,
                                            torch.where(fresh, speed, torch.zeros_like(speed)).amax(dim=1))
        self.wake_events += woke.sum(dim=1)
        counts = torch.stack([(new == k).sum(dim=1) for k in (CORE, SHELL, FROZEN)], dim=-1)   # (E, 3)
        self.peak_live = torch.maximum(self.peak_live, counts[:, 0] + counts[:, 1])
        self.peak_core = torch.maximum(self.peak_core, counts[:, 0])
        self.history.append(counts.float().mean(dim=0))
        return old, new

    def summary(self) -> dict:
        h = torch.stack(self.history).cpu() if self.history else torch.zeros(1, 3)
        return {
            "mean_core": h[:, 0].mean().item(), "mean_shell": h[:, 1].mean().item(), "mean_frozen": h[:, 2].mean().item(),
            "peak_live_max": self.peak_live.max().item(), "peak_core_max": self.peak_core.max().item(),
            "wake_events_mean": self.wake_events.float().mean().item(),
            "max_wake_speed": self.max_wake_speed.max().item(),
            "history": h.numpy(),
        }


class NewtonSandZone:
    """Applies ZoneLogic to Newton's implicit MPM (Isaac Lab main). Call update() after each sim step / scene.update()."""

    def __init__(self, cfg: ZoneCfg, sim, scene, sand_obj, robot):
        import newton
        import warp as wp
        from isaaclab_newton.physics.mpm_solver import implicit_mpm_solvers

        self.wp, self.newton = wp, newton
        self.cfg, self.scene, self.sand, self.robot = cfg, scene, sand_obj, robot
        backend = sim.backend_manager.backend
        self.backend = backend
        solvers = implicit_mpm_solvers(backend.solver)
        if len(solvers) != 1:
            raise RuntimeError(f"expected one implicit MPM solver, found {len(solvers)}")
        self.mpm = solvers[0]
        model = self.mpm.model
        if model is not backend.model:   # same check as scoop_dump_env: the coupler's MPM sub-model must share the order
            same = (model.particle_count == backend.model.particle_count and torch.allclose(
                wp.to_torch(model.particle_q), wp.to_torch(backend.model.particle_q)))
            if not same:
                raise RuntimeError("the MPM sub-model's particle order differs from the scene's")
        self.device = scene.env_origins.device
        E, n = sand_obj.num_instances, sand_obj.particles_per_object
        offsets = torch.as_tensor(sand_obj._particle_offsets.numpy(), device=self.device, dtype=torch.long)
        self.idx = offsets[:, None] + torch.arange(n, device=self.device)[None, :]
        self.flags = wp.to_torch(model.particle_flags)
        self.mass = wp.to_torch(model.particle_mass)
        self.inv_mass = wp.to_torch(model.particle_inv_mass) if model.particle_inv_mass is not None else None
        self.mass0 = self.mass[self.idx].clone()
        self.inv0 = None if self.inv_mass is None else self.inv_mass[self.idx].clone()
        self.ACTIVE = int(newton.ParticleFlags.ACTIVE)
        self.logic = ZoneLogic(cfg, E, n, self.device)
        self.bucket_id = robot.body_names.index("bucket_link")
        self.tip_id = robot.body_names.index("bucket_tip")
        self.wrist_id = robot.body_names.index("wrist_link")
        self.wxyz = None
        self.enabled = False

    # ---------------------------------------------------------------- helpers
    def _sync_in(self):
        """Make Warp's stream wait for torch's writes (no-op when they are the same stream)."""
        wp = self.wp
        ts = wp.stream_from_torch(torch.cuda.current_stream(self.device)) if self.device.type == "cuda" else None
        if ts is not None and ts.cuda_stream != wp.get_stream().cuda_stream:
            wp.get_stream().wait_stream(ts)

    def bucket_pose(self):
        """bucket_link origin and rotation, lip and wrist positions, env frame."""
        o = self.scene.env_origins
        pos = self.robot.data.body_pos_w.torch
        quat = self.robot.data.body_quat_w.torch[:, self.bucket_id]
        piv = pos[:, self.bucket_id] - o
        lip = pos[:, self.tip_id] - o
        wrist = pos[:, self.wrist_id] - o
        if self.wxyz is None:   # find the quaternion convention once: the one that puts the tip where it is
            tl = torch.tensor(BUCKET_TIP_LOCAL, device=self.device).expand_as(piv)
            err = {c: (piv + quat_rotate(quat, tl, c) - lip).norm(dim=-1).max().item() for c in (True, False)}
            self.wxyz = err[True] < err[False]
            print(f"[zone] quaternion convention {'wxyz' if self.wxyz else 'xyzw'} (tip error "
                  f"{1000 * min(err.values()):.2f} mm vs {1000 * max(err.values()):.2f} mm)")
        origin, R = bucket_frame(piv, quat, self.wxyz)
        return origin, R, lip, wrist

    def _particles(self):
        o = self.scene.env_origins[:, None, :]
        return self.sand.data.particle_pos_w.torch - o, self.sand.data.particle_vel_w.torch

    def _apply(self, old, new):
        """Write flags, masses, and the shell's pinned position and zero velocity into Newton."""
        live = new != FROZEN
        core = new == CORE
        f = self.flags[self.idx]
        f = torch.where(live, f | self.ACTIVE, f & ~self.ACTIVE)
        self.flags[self.idx] = f
        self.mass[self.idx] = torch.where(core, self.mass0, torch.zeros_like(self.mass0))
        if self.inv_mass is not None:
            self.inv_mass[self.idx] = torch.where(core, self.inv0, torch.zeros_like(self.inv0))
        shell = (new == SHELL)[..., None]
        pin_w = self.logic.pin + self.scene.env_origins[:, None, :]
        for st in (self.backend.state_0, self.backend.state_1):
            if st is None:
                continue
            q = self.wp.to_torch(st.particle_q)
            qd = self.wp.to_torch(st.particle_qd)
            q[self.idx] = torch.where(shell, pin_w, q[self.idx])
            qd[self.idx] = torch.where(shell, torch.zeros_like(pin_w), qd[self.idx])
            if self.backend.state_1 is self.backend.state_0:
                break
        self._sync_in()
        self.mpm.notify_model_changed(self.newton.ModelFlags.PARTICLE_PROPERTIES)
        inv = getattr(self.sand, "_invalidate_caches", None)
        if inv is not None:
            inv(pos=True, vel=True)

    # ---------------------------------------------------------------- public
    def enable(self):
        """Freeze all sand, then wake the zone around the bucket."""
        pos, vel = self._particles()
        origin, R, lip, wrist = self.bucket_pose()
        old, new = self.logic.reset(pos, vel, origin, R, lip, wrist)
        self._apply(old, new)
        self.enabled = True

    def update(self, dt: float, lift_phase: bool = False):
        if not self.enabled:
            return
        pos, vel = self._particles()
        origin, R, lip, wrist = self.bucket_pose()
        old, new = self.logic.update(pos, vel, origin, R, lip, wrist, dt, lift_phase=lift_phase)
        self._apply(old, new)

    def disable(self):
        """Everything back to CORE with its mass (for a fully live continuation)."""
        self.logic.state.fill_(CORE)
        self._apply(self.logic.state, self.logic.state)
        self.enabled = False

    def active_cells_per_8_envs(self) -> int:
        """Peak over 8-env groups of voxels holding a live particle (CORE or SHELL); host sync, call rarely."""
        pos, _ = self._particles()
        v = self.cfg.voxel
        E, n = self.logic.E, self.logic.n
        live = (self.logic.state != FROZEN).view(-1)
        ijk = torch.floor(pos / v).long().view(-1, 3) + 4096
        env = torch.arange(E, device=self.device).repeat_interleave(n)
        key = ((env * 8192 + ijk[:, 0]) * 8192 + ijk[:, 1]) * 8192 + ijk[:, 2]
        uk = torch.unique(key[live])
        env_of = uk // (8192 ** 3)
        per_env = torch.bincount(env_of, minlength=E)
        groups = per_env.view(-1, min(8, E)).sum(dim=1) if E % min(8, E) == 0 else per_env.sum().view(1)
        return int(groups.max().item())
