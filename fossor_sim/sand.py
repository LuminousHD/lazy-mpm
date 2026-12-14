"""Newton MPM dry sand for the digging scene (Isaac Lab main, Newton 1.10 dev).  Import only inside an Isaac Lab app.

The material starts from the "dry sand" row that Isaac Lab's own G1-on-sand example takes from Table 5 of
Daviet's mixed-MPM paper (examples/mpm/g1_coupling.py, release/3.0.0): density 1600 kg/m^3, rigid elastic limit,
no cohesion. Friction is calibrated to the pile angle with scripts/sand_repose.py (6x6x12 cm column, 4 mm voxels,
2 particles per axis, 4 substeps), because Newton's friction is not tan(friction angle). On Isaac Lab main
(STATUS.md part B0): 0.75 -> 22.4 deg, 0.88 -> 25.5, 1.15 -> 30.6, 1.3 -> 31.5, 1.45 -> 35.5, 2.0 -> 37.2,
2.5 -> 38.0. Above about 2 the column stops collapsing fully, so 40 deg is not reached. Default: 1.3 (about 32 deg;
also 31.5 deg at the training settings). Isaac Lab 3.0 (Newton 1.6.1) piles about 3 deg lower.

Training defaults (STATUS.md A3 row 13): 8 mm voxels, 1.5 particles per axis, 2 MPM substeps, 36 iterations.

Robot <-> sand coupling is one-way to start: the robot's bucket and stick push the sand, the sand does not push
back (proxy_relaxation = 0).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

VOXEL_SIZE = 0.008                  # m, training default (A3)
PARTICLES_PER_VOXEL_AXIS = 1.5      # training default (A3); Isaac Lab's examples use 2
MPM_SUBSTEPS = 2
MPM_ITERATIONS = 16                 # part C (2026-12-14): same grams and pile as 36
MAX_ACTIVE_CELLS = 49152            # sparse-grid cell cap per 8 envs (part C; Newton sizes solver buffers to the caps)
MAX_NODE_COUNTS = (1024, 64, 16)    # leaf / lower / upper node caps per 8 envs (part C)
NUM_ENVS = 32                       # part C: 32 envs is the throughput sweet spot on an L40S
FRICTION_RANGE = (0.88, 2.0)        # domain randomisation: about 25-37 deg piles at 4 mm (40 deg is not reachable)


@dataclass(frozen=True)
class SandMaterial:
    density: float = 1600.0          # kg/m^3, loose dry sand
    young_modulus: float = 1.0e15    # "rigid" elastic limit (Daviet Table 5)
    poisson_ratio: float = 0.3
    friction: float = 1.3            # Drucker-Prager friction: about a 32 deg pile (see the module docstring)
    yield_pressure: float = 1.0e15
    tensile_yield_ratio: float = 0.0  # no tensile strength: dry sand
    yield_stress: float = 0.0         # no cohesion
    hardening: float = 0.0
    dilatancy: float = 0.0
    viscosity: float = 0.0
    damping: float = 0.01


DRY_SAND = SandMaterial()


def with_friction(m: SandMaterial, friction: float) -> SandMaterial:
    return replace(m, friction=friction)


def sand_object_cfg(prim_path: str, lower, upper, voxel_size: float, material: SandMaterial = DRY_SAND,
                    jitter_fraction: float = 0.3, color=(0.80, 0.68, 0.45),
                    particles_per_axis: float = PARTICLES_PER_VOXEL_AXIS):
    """An MPM block of sand filling the box lower..upper (metres, env frame)."""
    from isaaclab_newton.assets import MPMObjectCfg
    from isaaclab_newton.sim.spawners.mpm import MPMGridCfg, MPMParticleMaterialCfg

    spacing = voxel_size / particles_per_axis
    return MPMObjectCfg(
        prim_path=prim_path,
        spawn=MPMGridCfg(
            lower=tuple(lower),
            upper=tuple(upper),
            voxel_size=voxel_size,
            particles_per_cell=particles_per_axis,
            particle_placement="cell_center",
            jitter=2.0 * jitter_fraction * spacing,
            material=MPMParticleMaterialCfg(**material.__dict__),
            visual_color=color,
        ),
    )


def static_box_cfg(prim_path: str, size, position, voxel_size: float, color=(0.25, 0.27, 0.30), friction: float = 0.6):
    """A kinematic box collider the sand rests on (floor or wall of the sand bed)."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab_newton.sim.schemas import NewtonCollisionCfg

    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=sim_utils.CuboidCfg(
            size=tuple(size),
            rigid_props=[sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True, kinematic_enabled=True)],
            collision_props=[sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
                             NewtonCollisionCfg(contact_margin=voxel_size / 2.0, contact_gap=0.0)],
            physics_material=sim_utils.NewtonMaterialPropertiesCfg(static_friction=friction, dynamic_friction=friction),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(position)),
    )


def physics_cfg(voxel_size: float, rigid_bodies: list[str], sand_colliders: list[str], mpm_substeps: int = MPM_SUBSTEPS,
                two_way: bool = False, max_active_cells: int = MAX_ACTIVE_CELLS, num_envs: int = 1,
                mpm_iterations: int = MPM_ITERATIONS, tolerance: float = 1.0e-4, solver: str = "auto",
                max_node_counts: tuple[int, int, int] = MAX_NODE_COUNTS):
    """NewtonCfg coupling MuJoCo Warp (robot + kinematic boxes) with implicit MPM (sand).

    rigid_bodies:   prim-path regexes simulated by MuJoCo Warp (robot, boxes).
    sand_colliders: prim-path regexes the sand collides with (bucket, stick, bed floor and walls).
    Solver settings follow Isaac Lab's G1 coupling example. The sparse-grid caps are totals over all envs: the base
    values overflowed at 16 envs of a 20x16x6 cm bed at 8 mm once the solve converged (150 iterations), so they
    scale per 8 envs.
    max_active_cells <= 0 switches to a per-step sparse grid with no caps (max_active_cell_count = -1). Newton 1.6.1
    (Isaac Lab 3.0's pin) has Gauss-Seidel bugs on capped sparse grids (stale residuals, out-of-bounds reads; fixed in
    Newton 1.7.0, PR #4512), so this is the workaround to test on 1.6.1.
    max_node_counts: sparse-grid leaf / lower / upper node caps per 8 envs (scaled like max_active_cells).
    Newton sizes its cell buffers to these caps, so the solver's cost follows the caps, not the sand (part C).
    """
    try:   # Isaac Lab main
        from isaaclab_newton.physics.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg
        isaaclab_main = True
    except ImportError:   # Isaac Lab 3.0
        from isaaclab_contrib.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg
        isaaclab_main = False
    from isaaclab_newton.physics import MJWarpSolverCfg, MPMSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg

    scale = max(1, -(-num_envs // 8))   # ceil(num_envs / 8)
    if max_active_cells > 0:
        leaf, lower, upper = max_node_counts
        caps = dict(max_active_cell_count=max_active_cells * scale, max_leaf_node_count=leaf * scale,
                    max_lower_node_count=lower * scale, max_upper_node_count=upper * scale)
    else:
        caps = dict(max_active_cell_count=-1, max_leaf_node_count=-1, max_lower_node_count=-1, max_upper_node_count=-1)
    coupler = CouplerProxyCfg(
        entries=[
            CouplerEntryCfg(name="rigid", solver_cfg=MJWarpSolverCfg(nconmax=300), bodies=rigid_bodies,
                            include_static_shapes=False, substeps=2),
            CouplerEntryCfg(
                name="mpm",
                solver_cfg=MPMSolverCfg(
                    voxel_size=voxel_size, grid_type="sparse", grid_padding=0, **caps,
                    max_iterations=mpm_iterations, tolerance=tolerance, solver=solver, warmstart_mode="auto",
                    transfer_scheme="pic", strain_basis="P0", velocity_basis="Q1", collider_basis="pic27",
                    collider_velocity_mode="forward", air_drag=1.0, project_outside_colliders=False,
                    separate_worlds=True,
                ),
                all_particles=True, include_static_shapes=False, include_child_joints=False,
                substeps=mpm_substeps, in_place=True,
            ),
        ],
        proxies=[CouplerProxyMappingCfg(source="rigid", destination="mpm", bodies=sand_colliders, mode="staggered",
                                        mass_scale=1.0, proxy_relaxation=0.1 if two_way else 0.0,
                                        collision_pipeline=None)],
        iterations=1,
    )
    if isaaclab_main:   # main refuses a collision_cfg when the coupler doesn't use Newton's pipeline
        return NewtonCfg(solver_cfg=coupler, num_substeps=1)
    return NewtonCfg(solver_cfg=coupler, collision_cfg=NewtonCollisionPipelineCfg(soft_contact_max=0), num_substeps=1)
