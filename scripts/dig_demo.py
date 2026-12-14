"""Robot + MPM sand bed + one scripted dig with the bucket IK.  First full check of phases 1 and 2.

    FOSSOR_KITLESS=1 isaaclab -p scripts/dig_demo.py --viz none --scoop_only     # Isaac Lab main, 16 envs
    isaaclab -p scripts/dig_demo.py --viz kit --num_envs 1                       # Isaac Lab 3.0, Kit viewer

Defaults are the A3 training settings: 16 envs, 8 mm voxels, 1.5 particles per axis, 2 MPM substeps, 36 iterations.

The sand surface is level with the robot base (z = 0), in a 20 x 16 x 6 cm bed in front of the arm (the practical
dig zone; the lip can reach about 0.44 m, but only fully stretched). After the lift it prints the sand mass carried
in the bucket, and at the end the throughput (num_envs x simulated s / wall s, timed after a warm-up) and GPU memory.
--sand_height moves the sand surface relative to the base.
"""
import argparse
import math
import os
import subprocess
import sys
import time

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--voxel_size", type=float, default=0.008, help="MPM voxel size [m]")
parser.add_argument("--particles_per_axis", type=float, default=1.5, help="MPM particles per voxel along each axis")
parser.add_argument("--mpm_substeps", type=int, default=2, help="MPM substeps per physics step")
parser.add_argument("--mpm_iterations", type=int, default=16, help="max implicit MPM solver iterations per substep (part C default)")
parser.add_argument("--phys_hz", type=int, default=120, help="physics rate [Hz], a multiple of the 30 Hz control rate")
parser.add_argument("--scoop_only", action="store_true", help="stop after the lift (skip the swing and dump)")
parser.add_argument("--sand_height", type=float, default=0.0, help="sand surface height relative to the base [m]")
parser.add_argument("--tolerance", type=float, default=1.0e-4, help="implicit MPM solver tolerance (per env)")
parser.add_argument("--solver", default="auto", help="implicit MPM rheology solver: auto, gs, gs-batched, jacobi, ...")
parser.add_argument("--max_active_cells", type=int, default=49152,
                    help="sparse-grid cell cap per 8 envs; <= 0 = per-step grid with no caps (Newton 1.6.1 bug workaround)")
parser.add_argument("--max_node_counts", type=int, nargs=3, default=None, metavar=("LEAF", "LOWER", "UPPER"),
                    help="sparse-grid leaf / lower / upper node caps per 8 envs (default: sand.py)")
parser.add_argument("--collider_margin", type=float, default=None,
                    help="override the MPM collider margin [m] of every sand collider (bucket, stick, bed); Isaac Lab main")
parser.add_argument("--collider_projection_threshold", type=float, default=None,
                    help="override the MPM collider projection threshold [m] of every sand collider; Isaac Lab main")
parser.add_argument("--friction", type=float, default=None, help="override the Drucker-Prager friction (default: sand.py)")
parser.add_argument("--young_modulus", type=float, default=None, help="sand Young's modulus [Pa] (default: rigid, 1e15)")
parser.add_argument("--bed_width", type=float, default=0.16, help="sand bed width across the stroke (y) [m]")
parser.add_argument("--bed_depth", type=float, default=0.06, help="sand bed depth [m]")
parser.add_argument("--solver_log", action="store_true",
                    help="print Newton's per-substep MPM iteration count and residuals (turns off the outer CUDA graph)")
parser.add_argument("--dig_depth", type=float, default=0.03,
                    help="drag depth [m]; the penetrate and curl keyframes scale with it (default 3 cm)")
parser.add_argument("--no_sand", action="store_true", help="leave the sand out (profiling: robot and bed only)")
parser.add_argument("--profile", type=int, default=0,
                    help="profile this many physics steps from t = 4 s (mid-drag) with torch.profiler (turns off the outer CUDA graph)")
parser.add_argument("--diag", action="store_true",
                    help="env 0: deepest lip, particles displaced > 5 mm, hole depth along the lip path, bucket AABB vs occupied voxels")
parser.add_argument("--loop", action="store_true",
                    help="viewer demo: after the timed scoop, repeat the scoop and lift on the same bed until closed")
parser.add_argument("--two_way", action="store_true", help="let the sand push back on the robot (experimental)")
# live sand zone (fossor_sim/sand_zone.py): only sand near the bucket is simulated
parser.add_argument("--zone", choices=("off", "fixed", "scaled"), default="off",
                    help="off = fully live bed; fixed = bucket AABB + --zone_margin box; scaled = depth-scaled box")
parser.add_argument("--zone_margin", type=float, default=0.09, help="fixed box: horizontal margin [m]")
parser.add_argument("--zone_below", type=float, default=0.02, help="box floor below the bucket's lowest point [m]")
parser.add_argument("--zone_k", type=float, nargs=3, default=(2.2, 1.5, 1.0), metavar=("AHEAD", "SIDE", "BEHIND"),
                    help="scaled box: margins as multiples of the bucket depth below the surface")
parser.add_argument("--zone_min", type=float, default=0.016, help="scaled box: minimum margin [m]")
parser.add_argument("--zone_shell", type=float, default=0.016, help="pinned shell thickness [m]")
parser.add_argument("--zone_v_sleep", type=float, default=0.01, help="sleep speed [m/s]")
parser.add_argument("--zone_n_sleep", type=int, default=10, help="physics steps below the sleep speed before sleeping")
parser.add_argument("--zone_lift", choices=("keep", "bucket"), default="keep",
                    help="after the scoop: keep the same zone, or only the bucket's contents live")
parser.add_argument("--zone_lift_margin", type=float, default=0.02, help="bucket-only lift: live margin around the bucket [m]")
parser.add_argument("--zone_every", type=int, default=1, help="update the zone every this many physics steps")
parser.add_argument("--zone_stats_every", type=int, default=15,
                    help="count live voxels every this many control steps (host sync; 0 = never)")
parser.add_argument("--save", default=None,
                    help="save grams, heightmaps, displacement and zone stats to this .npz (for scripts/compare_zone.py)")
add_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.device is None:   # Isaac Lab main leaves it unset
    args_cli.device = "cuda:0"
# the URDF importer is a Kit extension in Isaac Lab 3.0 (without this a --viz none run is kitless); Isaac Lab main has a kitless one
args_cli.require_kit = os.environ.get("FOSSOR_KITLESS") != "1"
PHYS_HZ = args_cli.phys_hz
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch  # noqa: E402
import warp as wp  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass, instantiate, replace  # noqa: E402

from fossor_sim.compat import make_scene  # noqa: E402
from fossor_sim import EXCAVATOR_URDF, sand  # noqa: E402
from fossor_sim.kinematics import ExcavatorKinematics  # noqa: E402
from fossor_sim.robots.so101_excavator import SO101_EXCAVATOR_CFG  # noqa: E402
from fossor_sim.sand_zone import NewtonSandZone, ZoneCfg, in_oriented_box  # noqa: E402

CONTROL_HZ = 30
BED_X = (0.12, 0.32)
BED_Y = (-args_cli.bed_width / 2, args_cli.bed_width / 2)
BED_DEPTH = args_cli.bed_depth
PROFILE_START = int(4.0 * PHYS_HZ)   # --profile window starts in the drag (bucket in the sand)
WARMUP_STEPS = 60   # physics steps excluded from the timing (kernel compilation, CUDA graph capture)
WALL = 0.01
d = math.radians


def waypoints(h, depth=0.03):
    """(x, y, z, pitch) keyframes in the base frame and seconds to reach each one; h = sand surface height.
    depth = drag depth; penetrate and curl depths scale with it (2/3 and 1/2 of it)."""
    s = depth / 0.03
    return [
        ((0.26, 0.00, h + 0.06, d(-60)), 2.0),   # above the sand, lip down
        ((0.26, 0.00, h - 0.02 * s, d(-50)), 1.5),   # penetrate 2 cm (at the default depth)
        ((0.19, 0.00, h - 0.03 * s, d(-10)), 2.5),   # drag toward the base, 3 cm deep
        ((0.18, 0.00, h - 0.015 * s, d(30)), 1.0),   # curl in
        ((0.18, 0.00, h + 0.10, d(45)), 1.5),    # lift and carry   <- measure here
        ((0.12, 0.14, h + 0.10, d(45)), 2.0),    # swing
        ((0.12, 0.14, h + 0.10, d(-80)), 1.0),   # dump
    ]


def main():
    v, h = args_cli.voxel_size, args_cli.sand_height
    x0, x1 = BED_X
    y0, y1 = BED_Y
    z0 = h - BED_DEPTH
    cx, cy, L, W = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    material = sand.DRY_SAND
    if args_cli.friction is not None:
        material = sand.with_friction(material, args_cli.friction)
    if args_cli.young_modulus is not None:
        from dataclasses import replace as dc_replace
        material = dc_replace(material, young_modulus=args_cli.young_modulus)
    robot_re = r"/World/envs/env_.*/Robot"
    bed_re = r"/World/envs/env_.*/Bed.*"
    # the URDF importer nests each link under its parent (Robot/Geometry/base_link/.../wrist_link/bucket_link)
    contact_re = r"/World/envs/env_.*/Robot/.*/(wrist_link|bucket_link)"

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2500.0))
        robot = replace(SO101_EXCAVATOR_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        bed_floor = sand.static_box_cfg("{ENV_REGEX_NS}/BedFloor", (L + 2 * WALL, W + 2 * WALL, WALL), (cx, cy, z0 - WALL / 2), v)
        bed_wall_n = sand.static_box_cfg("{ENV_REGEX_NS}/BedWallN", (L + 2 * WALL, WALL, BED_DEPTH + 0.03), (cx, y1 + WALL / 2, z0 + (BED_DEPTH + 0.03) / 2), v)
        bed_wall_s = sand.static_box_cfg("{ENV_REGEX_NS}/BedWallS", (L + 2 * WALL, WALL, BED_DEPTH + 0.03), (cx, y0 - WALL / 2, z0 + (BED_DEPTH + 0.03) / 2), v)
        bed_wall_e = sand.static_box_cfg("{ENV_REGEX_NS}/BedWallE", (WALL, W, BED_DEPTH + 0.03), (x1 + WALL / 2, cy, z0 + (BED_DEPTH + 0.03) / 2), v)
        bed_wall_w = sand.static_box_cfg("{ENV_REGEX_NS}/BedWallW", (WALL, W, BED_DEPTH + 0.03), (x0 - WALL / 2, cy, z0 + (BED_DEPTH + 0.03) / 2), v)
        if not args_cli.no_sand:
            sand_bed = sand.sand_object_cfg("{ENV_REGEX_NS}/Sand", (x0, y0, z0), (x1, y1, h), v, material=material,
                                              particles_per_axis=args_cli.particles_per_axis)

    physics = sand.physics_cfg(v, rigid_bodies=[robot_re, bed_re], sand_colliders=[contact_re, bed_re],
                               mpm_substeps=args_cli.mpm_substeps, two_way=args_cli.two_way, num_envs=args_cli.num_envs,
                               mpm_iterations=args_cli.mpm_iterations, tolerance=args_cli.tolerance,
                               solver=args_cli.solver, max_active_cells=args_cli.max_active_cells,
                               **({} if args_cli.max_node_counts is None else dict(max_node_counts=tuple(args_cli.max_node_counts))))
    if args_cli.solver_log or args_cli.profile:   # Newton only reads back the residuals when no outer graph is being captured
        physics.use_cuda_graph = False
    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / PHYS_HZ, device=args_cli.device, physics=physics)
    with launch_simulation(sim_cfg, args_cli):
        sim = sim_utils.SimulationContext(sim_cfg)
        sim.set_camera_view([0.55, -0.55, 0.35], [0.22, 0.0, h])
        scene = make_scene(SceneCfg(num_envs=args_cli.num_envs, env_spacing=1.0), sim)
        sim.reset()
        if args_cli.solver_log:
            from isaaclab_newton.physics.mpm_manager import NewtonMPMManager
            for mpm in NewtonMPMManager._implicit_mpm_solvers():
                mpm.verbose = True
        set_collider_materials(sim)
        robot = scene["robot"]
        sand_obj = None if args_cli.no_sand else scene["sand_bed"]
        # sim.reset() leaves the joints at 0; move them to init_state (as the Isaac Lab tutorials do)
        q0 = robot.data.default_joint_pos.torch.clone()
        robot.write_joint_position_to_sim_index(position=q0)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q0))
        robot.set_joint_position_target_index(target=q0)
        scene.reset()
        scene.update(sim.get_physics_dt())
        kin = ExcavatorKinematics(EXCAVATOR_URDF, device=sim.device)
        jids = [robot.joint_names.index(n) for n in kin.joint_names]
        tip_id = robot.body_names.index("bucket_tip")
        n_part = 0 if sand_obj is None else sand_obj.particles_per_object
        particle_kg = sand.DRY_SAND.density * (v / args_cli.particles_per_axis) ** 3
        p_init = None
        prof = None
        print(f"[dig] {args_cli.num_envs} env(s), {n_part} particles each ({n_part * particle_kg * 1000:.0f} g), voxel {v * 1000:.1f} mm, "
              f"{args_cli.particles_per_axis:g} particles per axis, {args_cli.mpm_substeps} MPM substeps")

        decim = PHYS_HZ // CONTROL_HZ
        q_cmd = robot.data.joint_pos.torch[:, jids].clone()
        start = kin.task(q_cmd)
        wps = waypoints(h, args_cli.dig_depth)
        keys = [start] + [torch.tensor([w], device=sim.device).expand_as(start) for w, _ in wps]
        durations = [t for _, t in wps]
        t_wall, n_steps = None, 0
        bucket_id = robot.body_names.index("bucket_link")
        nx, ny = round((x1 - x0) / v), round((y1 - y0) / v)
        diag = {"lip": [], "occ": []}
        zone = None
        if args_cli.zone != "off" and sand_obj is not None:
            ka, ks, kb = args_cli.zone_k
            zone = NewtonSandZone(ZoneCfg(mode=args_cli.zone, surface_z=h, voxel=v, margin=args_cli.zone_margin,
                                          below=args_cli.zone_below, k_ahead=ka, k_side=ks, k_behind=kb,
                                          min_margin=args_cli.zone_min, shell=args_cli.zone_shell,
                                          v_sleep=args_cli.zone_v_sleep, n_sleep=args_cli.zone_n_sleep,
                                          lift_mode=args_cli.zone_lift, lift_margin=args_cli.zone_lift_margin),
                                  sim, scene, sand_obj, robot)
        live_cells = []
        t_scoop = {}
        out = {}
        n_ctrl_total = 0
        for k, dur in enumerate(durations):
            n_ctrl = int(dur * CONTROL_HZ)
            for i in range(n_ctrl):
                a = (i + 1) / n_ctrl
                target = keys[k] * (1 - a) + keys[k + 1] * a
                # warm-start from the last command, not the measured pose (servo lag and sand drag)
                q_cmd, _ = kin.ik(q_cmd, target, iters=5)
                full = robot.data.joint_pos.torch.clone()
                full[:, jids] = q_cmd
                robot.set_joint_position_target_index(target=full)
                for _ in range(decim):
                    scene.write_data_to_sim()
                    sim.step(render=sim.is_rendering)
                    scene.update(sim.get_physics_dt())
                    n_steps += 1
                    if zone is not None and n_steps % args_cli.zone_every == 0:
                        zone.update(args_cli.zone_every / PHYS_HZ, lift_phase=k >= 4)
                    if n_steps == WARMUP_STEPS:
                        wp.synchronize_device()
                        t_wall = time.time()
                    if args_cli.profile and n_steps == PROFILE_START:
                        wp.synchronize_device()
                        prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                                  torch.profiler.ProfilerActivity.CUDA])
                        prof.__enter__()
                        t_prof = time.time()
                    if prof is not None and n_steps == PROFILE_START + args_cli.profile:
                        wp.synchronize_device()
                        prof.__exit__(None, None, None)
                        report_profile(prof, args_cli.profile, time.time() - t_prof)
                        prof = None
                n_ctrl_total += 1
                if (zone is not None and zone.enabled and args_cli.zone_stats_every
                        and n_ctrl_total % args_cli.zone_stats_every == 0 and k <= 4):
                    live_cells.append(zone.active_cells_per_8_envs())
                if args_cli.diag and sand_obj is not None and 1 <= k <= 3:
                    lip0 = (robot.data.body_pos_w.torch[0, tip_id] - scene.env_origins[0])
                    piv0 = (robot.data.body_pos_w.torch[0, bucket_id] - scene.env_origins[0])
                    diag["lip"].append(lip0.clone())
                    if i % 3 == 0:
                        lo = torch.minimum(lip0, piv0) - torch.tensor([0.01, 0.028, 0.01], device=lip0.device)
                        hi = torch.maximum(lip0, piv0) + torch.tensor([0.01, 0.028, 0.01], device=lip0.device)
                        if lo[2] < h:   # only while the bucket is at least partly below the surface
                            p0 = sand_obj.data.particle_pos_w.torch[0] - scene.env_origins[0]
                            diag["occ"].append(occupied_fraction(p0, lo, torch.minimum(hi, torch.tensor([9.0, 9.0, h], device=hi.device)), v))
                if not sim.is_running():
                    return
            if k == 0 and sand_obj is not None and args_cli.diag:
                diag["hm0"] = heightmap(sand_obj.data.particle_pos_w.torch[0] - scene.env_origins[0], x0, y0, nx, ny, v, z0)
            if k == 0 and sand_obj is not None:   # bucket above the sand, bed settled: reference for "moved"
                p_init = (sand_obj.data.particle_pos_w.torch - scene.env_origins[:, None, :]).clone()
                out["hm_before"] = heightmaps(p_init, None, x0, y0, nx, ny, v, z0)
                if zone is not None:   # the bed settles fully live during keyframe 0, then the zone takes over
                    zone.enable()
                wp.synchronize_device()
                t_scoop["start"] = time.time()
                t_scoop["step0"] = n_steps
            if k == 4 and sand_obj is not None:   # after the lift: sand carried = particles near the lip and well above the surface
                p = sand_obj.data.particle_pos_w.torch - scene.env_origins[:, None, :]
                lip = robot.data.body_pos_w.torch[:, tip_id] - scene.env_origins
                near = (p - lip[:, None, :]).norm(dim=-1) < 0.09
                above = p[..., 2] > h + 0.04
                grams = ((near & above).sum(dim=1) * particle_kg * 1000).tolist()
                wp.synchronize_device()
                t_scoop["end"] = time.time()
                t_scoop["step1"] = n_steps
                # second count: particles inside the bucket's own (oriented) box grown by 1 cm (frozen sand can't be in it)
                bq = robot.data.body_quat_w.torch[:, bucket_id]
                piv = robot.data.body_pos_w.torch[:, bucket_id] - scene.env_origins
                wxyz = zone.wxyz if zone is not None else None
                if wxyz is None:
                    from fossor_sim.sand_zone import BUCKET_TIP_LOCAL, quat_rotate
                    tl = torch.tensor(BUCKET_TIP_LOCAL, device=piv.device).expand_as(piv)
                    wxyz = ((piv + quat_rotate(bq, tl, True) - lip).norm(dim=-1).max()
                            < (piv + quat_rotate(bq, tl, False) - lip).norm(dim=-1).max()).item()
                from fossor_sim.sand_zone import bucket_frame
                origin_b, R_b = bucket_frame(piv, bq, wxyz)
                inbox = in_oriented_box(p, origin_b, R_b, 0.01) & (p[..., 2] > h + 0.01)
                grams_box = (inbox.sum(dim=1) * particle_kg * 1000)
                print(f"[dig] sand in the bucket box after lift (g): mean {grams_box.mean():.0f}, min {grams_box.min():.0f}, "
                      f"max {grams_box.max():.0f}")
                disp = (p - p_init).norm(dim=-1)
                out.update(grams=torch.tensor(grams).numpy(), grams_box=grams_box.cpu().numpy(),
                           hm_after=heightmaps(p, near & above | inbox, x0, y0, nx, ny, v, z0),
                           displaced_5mm=((disp > 0.005) & ~(near & above | inbox)).sum(dim=1).cpu().numpy(),
                           p_init0=p_init[0].cpu().numpy(), p_end0=p[0].cpu().numpy())
                g = torch.tensor(grams)
                print(f"[dig] sand in bucket after lift (g): mean {g.mean():.0f}, min {g.min():.0f}, max {g.max():.0f}"
                      + (f" ({', '.join(f'{x:.0f}' for x in grams)})" if len(grams) <= 64 else ""))
                # how deep the scoop disturbs the bed (from just before the dig): deepest starting position of a particle that moved > 2 mm,
                # ignoring the ones that are in the bucket
                moved = ((p - p_init).norm(dim=-1) > 0.002) & ~(near & above)
                depth_mm = torch.where(moved, h - p_init[..., 2], torch.zeros_like(p[..., 2])).amax(dim=1) * 1000
                frac = [(moved & (h - p_init[..., 2] > dz)).sum().item() / max(1, moved.sum().item()) for dz in (0.03, 0.04, 0.045)]
                print(f"[dig] deepest moved (>2 mm) particle, initial depth below surface (mm): mean {depth_mm.mean():.1f}, "
                      f"max {depth_mm.max():.1f}; of the moved particles {100 * frac[0]:.1f} % started below 30 mm, "
                      f"{100 * frac[1]:.1f} % below 40 mm, {100 * frac[2]:.1f} % below 45 mm")
                if args_cli.diag:
                    p0, q0_ = p[0], p_init[0]
                    inb = (near & above)[0]
                    disp = (p0 - q0_).norm(dim=-1)
                    hm1 = heightmap(p0[~inb], x0, y0, nx, ny, v, z0)
                    lips = torch.stack(diag["lip"])
                    ix = ((lips[:, 0] - x0) / v).long().clamp(0, nx - 1)
                    iy = ((lips[:, 1] - y0) / v).long().clamp(0, ny - 1)
                    drag = lips[:, 2] < h            # lip below the initial surface
                    cells = torch.unique(ix[drag] * ny + iy[drag])
                    hole = (diag["hm0"].view(-1) - hm1.view(-1))[cells] * 1000
                    occ = torch.tensor(diag["occ"]) if diag["occ"] else torch.tensor([float("nan")])
                    print(f"[diag] env 0: deepest lip {1000 * (lips[:, 2].min() - h):.1f} mm vs the initial surface; "
                          f"particles displaced > 5 mm: {(disp > 0.005).sum().item()} ({(disp > 0.005).float().mean() * 100:.1f} %), "
                          f"of them in the bucket {((disp > 0.005) & inb).sum().item()}; grams {grams[0]:.0f}")
                    print(f"[diag] env 0: hole along the lip path ({len(cells)} columns of {v * 1000:.0f} mm where the lip was "
                          f"below the surface): surface drop mean {hole.mean():.1f} mm, max {hole.max():.1f} mm, "
                          f"min {hole.min():.1f} mm (before {1000 * (diag['hm0'].view(-1)[cells].mean() - h):.1f} mm, "
                          f"after {1000 * (hm1.view(-1)[cells].mean() - h):.1f} mm vs the surface)")
                    print(f"[diag] env 0: bucket AABB voxels holding particles while below the surface: mean "
                          f"{occ.mean():.2f}, min {occ.min():.2f} over {len(diag['occ'])} samples")
                if args_cli.scoop_only:
                    break
        wp.synchronize_device()
        wall = time.time() - t_wall
        sim_s = (n_steps - WARMUP_STEPS) / PHYS_HZ
        try:   # Isaac Lab main only
            from isaaclab_newton.physics.mpm_solver import implicit_mpm_solvers
            solvers = implicit_mpm_solvers(sim.backend_manager.backend.solver)
        except (ImportError, AttributeError):
            solvers = ()
        for mpm in solvers:
            try:
                mpm.check_sparse_grid_rebuild_status()
                print("[dig] sparse grid: no capacity overflow")
            except RuntimeError as e:
                print(f"[dig] sparse grid OVERFLOW: {e}")
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        print(f"[dig] {sim_s:.1f} s simulated per env in {wall:.1f} s after warm-up: "
              f"{sim_s * args_cli.num_envs / wall:.2f} env-seconds per second total, GPU memory {gpu}")
        scoop_rate = float("nan")
        if "end" in t_scoop:   # the scoop + lift only (keyframes 1-4), the part the zone is meant to speed up
            s_sim = (t_scoop["step1"] - t_scoop["step0"]) / PHYS_HZ
            scoop_rate = s_sim * args_cli.num_envs / (t_scoop["end"] - t_scoop["start"])
            print(f"[dig] scoop + lift only: {s_sim:.1f} s per env in {t_scoop['end'] - t_scoop['start']:.1f} s: "
                  f"{scoop_rate:.2f} env-seconds per second, $ {1e6 / (10 * scoop_rate) / 3600 * 3.65:.1f} per 1M env steps at $3.65/h")
        if zone is not None:
            zs = zone.logic.summary()
            print(f"[zone] {args_cli.zone}: mean particles per env CORE {zs['mean_core']:.0f}, SHELL {zs['mean_shell']:.0f}, "
                  f"FROZEN {zs['mean_frozen']:.0f} (of {n_part}); peak live {zs['peak_live_max']}, peak core {zs['peak_core_max']}; "
                  f"wake events per env {zs['wake_events_mean']:.0f}; max speed in the first 5 steps after waking "
                  f"{zs['max_wake_speed']:.3f} m/s")
            out["zone_history"] = zs["history"]
            out["zone_peak_live"] = zs["peak_live_max"]
            out["zone_max_wake_speed"] = zs["max_wake_speed"]
        if live_cells:
            print(f"[zone] live voxels per 8 envs: peak {max(live_cells)}, mean {sum(live_cells) / len(live_cells):.0f} "
                  f"(cap {args_cli.max_active_cells}); suggested --max_active_cells {int(max(live_cells) * 1.3)}")
            out["live_cells"] = live_cells
        if args_cli.save:
            import numpy as np
            np.savez(args_cli.save, args=str(vars(args_cli)), env_s_per_s=sim_s * args_cli.num_envs / wall,
                     scoop_env_s_per_s=scoop_rate, num_envs=args_cli.num_envs, voxel=v, bed=(x0, x1, y0, y1, z0, h),
                     **{k_: (np.asarray(v_) if not isinstance(v_, torch.Tensor) else v_.cpu().numpy()) for k_, v_ in out.items()})
            print(f"[dig] saved {args_cli.save}")
        rep = 1
        while args_cli.loop and sim.is_running():   # repeat the scoop (to the lift) from the current pose
            keys = [kin.task(q_cmd)] + keys[1:]
            for k, dur in enumerate(durations[:5]):
                n_ctrl = int(dur * CONTROL_HZ)
                for i in range(n_ctrl):
                    a = (i + 1) / n_ctrl
                    q_cmd, _ = kin.ik(q_cmd, keys[k] * (1 - a) + keys[k + 1] * a, iters=5)
                    full = robot.data.joint_pos.torch.clone()
                    full[:, jids] = q_cmd
                    robot.set_joint_position_target_index(target=full)
                    for _ in range(decim):
                        scene.write_data_to_sim()
                        sim.step(render=sim.is_rendering)
                        scene.update(sim.get_physics_dt())
                    if not sim.is_running():
                        return
            rep += 1
            print(f"[dig] scoop {rep} done", flush=True)
        while sim.is_running() and sim.is_rendering:
            sim.step()


def heightmaps(p, exclude, x0, y0, nx, ny, cell, floor):
    """Top particle z per column for every env: p (E, n, 3), exclude (E, n) bool or None -> (E, nx, ny) numpy."""
    E = p.shape[0]
    ix = ((p[..., 0] - x0) / cell).long().clamp(0, nx - 1)
    iy = ((p[..., 1] - y0) / cell).long().clamp(0, ny - 1)
    z = p[..., 2] if exclude is None else torch.where(exclude, torch.full_like(p[..., 2], floor), p[..., 2])
    key = (torch.arange(E, device=p.device)[:, None] * (nx * ny) + ix * ny + iy).view(-1)
    hm = torch.full((E * nx * ny,), floor, device=p.device)
    return hm.scatter_reduce(0, key, z.reshape(-1), reduce="amax").view(E, nx, ny).cpu().numpy()


def heightmap(p, x0, y0, nx, ny, cell, floor):
    """Top particle z per (cell x cell) column of the bed, for one env's particles p (N, 3)."""
    ix = ((p[:, 0] - x0) / cell).long().clamp(0, nx - 1)
    iy = ((p[:, 1] - y0) / cell).long().clamp(0, ny - 1)
    hm = torch.full((nx * ny,), floor, device=p.device)
    return hm.scatter_reduce(0, ix * ny + iy, p[:, 2], reduce="amax").view(nx, ny)


def occupied_fraction(p, lo, hi, v):
    """Fraction of the voxels in the box [lo, hi] that contain at least one particle (Newton's active grid is built
    from the particles with grid_padding 0, so this is a proxy for 'the bucket is inside the active grid')."""
    key = lambda c: (c[:, 0] + 4096) * (1 << 26) + (c[:, 1] + 4096) * (1 << 13) + (c[:, 2] + 4096)
    keys = torch.unique(key(torch.floor(p / v).long()))
    rng = [torch.arange(int(torch.floor(lo[i] / v)), int(torch.floor(hi[i] / v)) + 1, device=p.device) for i in range(3)]
    g = torch.stack(torch.meshgrid(*rng, indexing="ij"), -1).view(-1, 3)
    return torch.isin(key(g), keys).float().mean().item()


def set_collider_materials(sim):
    """Print the MPM colliders' margin / projection threshold and apply --collider_margin / --collider_projection_threshold."""
    try:   # Isaac Lab main only
        from isaaclab_newton.physics.mpm_solver import implicit_mpm_solvers
        solvers = implicit_mpm_solvers(sim.backend_manager.backend.solver)
    except (ImportError, AttributeError):
        return
    for mpm in solvers:
        n = len(mpm._mpm_model.collider_material_ranges)
        for cid in range(n):
            m = mpm.collider_materials(cid)
            if cid < 4:
                print(f"[dig] MPM collider {cid}/{n}: margin {m['margin'].numpy().round(4).tolist()[:6]}, "
                      f"projection threshold {m['projection_threshold'].numpy().round(4).tolist()[:6]}")
            if args_cli.collider_margin is not None:
                m["margin"].fill_(args_cli.collider_margin)
            if args_cli.collider_projection_threshold is not None:
                m["projection_threshold"].fill_(args_cli.collider_projection_threshold)


def report_profile(prof, n_steps, wall):
    """GPU kernel time per physics step, grouped by name into MPM / robot (MJWarp) / coupling / other."""
    groups = {}
    rows = []
    for e in prof.key_averages():
        t = getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0)
        if t <= 0 or e.device_type != torch.autograd.DeviceType.CUDA:
            continue
        rows.append((t, e.key, e.count))
    gpu_total = sum(r[0] for r in rows)
    def group(name):
        n = name.lower()
        if any(k in n for k in ("mujoco", "mjw", "smooth", "collision", "constraint", "solver_", "_ray", "kinematics",
                                "passive", "euler", "fwd_", "factor", "_efc", "broadphase", "narrowphase", "contact")):
            return "robot (MJWarp, guess by name)"
        if any(k in n for k in ("couple", "proxy", "body_q", "wrench")):
            return "coupling (guess by name)"
        if any(k in n for k in ("mpm", "rheology", "p2g", "g2p", "particle", "grid", "volume", "integrand", "gauss_seidel",
                                "fem", "nanovdb", "voxel", "strain", "stress", "collider", "cell", "node", "scan", "sort",
                                "radix", "segmented", "compact", "bsr", "jacobi")):
            return "MPM (guess by name)"
        return "other"
    for t, k, c in rows:
        groups[group(k)] = groups.get(group(k), 0.0) + t
    print(f"[profile] {n_steps} physics steps: wall {wall / n_steps * 1000:.2f} ms/step (profiler on, no outer graph), "
          f"GPU kernels {gpu_total / n_steps / 1000:.2f} ms/step")
    for g, t in sorted(groups.items(), key=lambda x: -x[1]):
        print(f"[profile]   {g:34s} {t / n_steps / 1000:7.2f} ms/step  {100 * t / gpu_total:5.1f} %")
    print("[profile] top kernels (ms/step, calls/step, group):")
    for t, k, c in sorted(rows, reverse=True)[:40]:
        print(f"[profile]   {t / n_steps / 1000:7.3f}  {c / n_steps:6.1f}  {group(k)[:5]:5s}  {k[:110]}")


if __name__ == "__main__":
    main()
