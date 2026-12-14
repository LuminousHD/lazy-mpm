# Live sand zone: only simulate the sand near the bucket

A small add-on to **Newton's implicit MPM** (the granular solver behind Isaac Lab's sand) that keeps only the sand
around a digging bucket live and freezes the rest. The aim is to make MPM digging cheap enough for reinforcement
learning, and to let us use a bigger pit and a finer grid at about the same cost.

Code: `fossor_sim/sand_zone.py`. This repo is a cut-down copy of a larger private project (an SO-101 arm turned
into a mini excavator): just the zone, plus the robot, sand setup and scripted dig needed to test it.

> **Status (14 Dec 2026):** the code is written and its zone logic passes CPU unit tests, but **it hasn't run on a
> GPU against Newton yet**. The first real test is the comparison in [step 4](#4-run-the-comparison). Expect
> first-run fixes. No speed or accuracy claims are made until then.

![The three particle states around the bucket](docs/zone_states.png)

## Why

In our scoop task (an SO-101 arm with a 70 mL bucket in a 20 x 16 x 6 cm sand bed, 8 mm grid, 32 envs on one
L40S), about 99 % of the GPU time is the sand: 65 % in the rheology iterations and 34 % in grid building, sorting and
particle-to-grid transfer. Both grow with the number of live particles. But the servos push with 10-15 N at most,
which loads sand a few centimetres away by about 1 kPa. That is far below what moves dry sand, so sand away from the
bucket only holds things up. It doesn't need to be solved.

Newton commit **f94c37c5** (PR #6041, 14 Dec 2026) added the piece that makes this cheap: particles without the
`ACTIVE` flag are left out of the implicit MPM solve **and** out of the sparse-grid allocation, and they keep their
full state (position, velocity, elastic strain, plastic compaction, stress). Newton doesn't decide which particles
are active. This code decides, every physics step, on the GPU.

## How it works

Every sand particle is in one of three states:

| State | Newton flags and mass | What it does |
|---|---|---|
| **CORE** | `ACTIVE`, normal mass | Simulated as usual. |
| **SHELL** | `ACTIVE`, **mass 0** | Newton's implicit MPM treats a zero-mass particle as a kinematic boundary (infinite mass, grid velocity = its own velocity, held at 0). So the shell is a 2-voxel layer of rigid sand that the core leans on. Its position is pinned every step. Without it, the core would slump into the "invisible" frozen sand. |
| **FROZEN** | `ACTIVE` off | Not in the solve or the grid, costs about nothing. Keeps all its history, so it resumes exactly where it stopped when it wakes. |

![State rules and timeline](docs/zone_rules.png)

**The zone is a box per env that follows the bucket.** It's the bucket's bounding box, grown sideways by a margin,
extended 2 cm below the bucket's lowest point, with no top (air is free). It's a box, not a column down to the floor,
because sand deeper than the box floor only supports it (bearing failure would need about 20 kPa, roughly 60 N on
the bucket). Two margin options are built so the test can pick one:

- `fixed`: 9 cm on every horizontal side.
- `scaled` (depth-scaled, from soil mechanics): with d = how deep the bucket's lowest point is below the surface,
  **2.2 d ahead** in the direction the lip is moving (passive failure wedge, d·tan(45° + φ/2) = 1.6-2.1 d for
  φ = 25-40°), **1.5 d at the sides** (side crescents and trench walls slumping), **1.0 d behind** (trench wall
  only), and at least 1.6 cm (2 voxels).

**Transitions, every step:**
- wake: SHELL or FROZEN inside the core box, or within 1 cm of the bucket or the stick (a safety net) → CORE
- shell: FROZEN inside the shell box → SHELL, pinned where it is
- sleep: CORE outside the core box and slower than 1 cm/s for 10 steps → SHELL
- freeze: SHELL outside the shell box → FROZEN

**After the scoop (optional, `--zone_lift bucket`):** once the lip is 1 cm above the surface, only the sand inside
the bucket's own (oriented) box plus 2 cm stays live, and the whole bed freezes at once, with no shell. During the
lift, that's the only sand that matters for the reward (grams held in the bucket).

**In the scripted dig** (`dig_demo.py`), the bed settles fully live for 2 s, then `zone.enable()` freezes everything
and wakes the zone around the bucket. The zone runs through the push-in, drag, curl and lift. The speed it reports is
for that scoop + lift part only.

One more detail: Newton sizes its solver buffers to the sparse-grid caps, not to what's in use, so the zone only
saves time once the caps shrink too. Each zone run prints a suggested `--max_active_cells` (peak live voxels per 8
envs x 1.3).

## 1. Get the code

Git LFS is needed, because the robot meshes are stored with it:

```bash
git lfs install
git clone https://github.com/LuminousHD/fossor-sand-zone.git
cd fossor-sand-zone
git lfs pull
```

What's here:

```
fossor_sim/sand_zone.py        ZoneLogic (plain torch, per-particle states) + NewtonSandZone (writes them into Newton)
fossor_sim/sand.py             dry-sand MPM preset (Drucker-Prager), sand bed, robot <-> sand coupling
fossor_sim/kinematics.py       FK + bucket IK (lip x, y, z + pitch), torch
fossor_sim/robots/             Isaac Lab ArticulationCfg for the 5-joint arm
assets/so101_excavator/        URDF + meshes (SO-101 from TheRobotStudio, Apache-2.0; see NOTICE.md)
scripts/dig_demo.py            scripted scoop in a sand bed; --zone fixed|scaled, --save run.npz
scripts/compare_zone.py        compares saved runs against a fully live reference (numpy only)
tests/                         CPU tests: zone logic, kinematics
ZONE_TEST.md                   the full test plan, step by step
docs/                          the figures and the script that draws them
```

## 2. CPU tests (any machine, no GPU)

```bash
pip install torch pytest
python -m pytest -q tests/test_sand_zone.py
```

These test the state rules on a lattice of particles (wake, shell, sleep, freeze, box margins, bucket-only lift,
quaternion conventions). Newton isn't involved.

## 3. GPU setup: Isaac Lab main + Newton f94c37c5 or newer

You need an RTX-class NVIDIA GPU (we use an L40S on the NVIDIA Brev "Isaac Launchable", which gives Isaac Sim 6.2 in
a container at `/isaac-sim`). The zone needs **Isaac Lab main**, kitless (Isaac Lab 3.0 ships Newton 1.6.1, which
is too old).

```bash
cd /workspace
git clone https://github.com/isaac-sim/IsaacLab.git isaaclab-main
cd isaaclab-main
# move the newton git pin in Isaac Lab's pyproject to f94c37c5 or newer (it was 7fe30483 on 14 Dec 2026)
export UV_PROJECT_ENVIRONMENT=$PWD/.venv UV_PYTHON=/isaac-sim/kit/python/bin/python3
uv sync --extra importers
```

Check that the Newton build has the inactive-particle change (the count must be above 0):

```bash
grep -c "_update_grid_point_mask" .venv/lib/python*/site-packages/newton/_src/solvers/implicit_mpm/solver_implicit_mpm.py
```

Notes: Isaac Lab main runs kitless (`FOSSOR_KITLESS=1`, `--viz none`, `--device cuda:0`). Don't add an `_isaac_sim`
link, because it hides the kitless `isaacsim` package. If Isaac Lab main has moved on and something breaks, use a
commit from mid-December 2026.

## 4. Run the comparison

Each run is a 3 cm scripted scoop with the training settings (8 mm voxels, 1.5 particles per axis, 120 Hz,
2 substeps, 16 iterations, 32 envs). Each run saves grams, heightmaps before and after, displacement and zone stats.

```bash
source /workspace/isaaclab-main/.venv/bin/activate && cd /workspace/isaaclab-main
mkdir -p /workspace/zone_runs
DIG="FOSSOR_KITLESS=1 isaaclab -p /path/to/fossor-sand-zone/scripts/dig_demo.py --viz none --device cuda:0 --scoop_only --diag"

$DIG --num_envs 1 --zone scaled --save /workspace/zone_runs/smoke.npz   # smoke test: 1 env, ~5 min

$DIG --save /workspace/zone_runs/live_a.npz                 # fully live reference
$DIG --save /workspace/zone_runs/live_b.npz                 # again: the noise floor (GPU atomics aren't bit-identical)
$DIG --zone fixed  --save /workspace/zone_runs/fixed.npz
$DIG --zone scaled --save /workspace/zone_runs/scaled.npz

python /path/to/fossor-sand-zone/scripts/compare_zone.py \
  /workspace/zone_runs/live_a.npz /workspace/zone_runs/live_b.npz /workspace/zone_runs/fixed.npz /workspace/zone_runs/scaled.npz
```

**Smoke test check:** `[zone] quaternion convention ... tip error` under 1 mm, no `OVERFLOW`, and sane `[zone]`
counts (CORE a few thousand, FROZEN most of the bed).

**Pass:** a zone option passes if its grams (both counts), hole and heap volumes are within ±10 % of `live_a`, its
heightmap difference is no worse than `live_b`'s, and there are no speed spikes when sand wakes.

Then, in order (details and pass rules are in `ZONE_TEST.md`):
1. **Shallow scoop:** the same four runs with `--dig_depth 0.015`. The deep/shallow grams ratio must match live.
2. **Speed:** rerun each passing option with `--max_active_cells <suggested>` (and the node caps
   `--max_node_counts` scaled the same way from 1024 64 16). It must print "no capacity overflow". Compare env-s/s
   and $ per 1M steps with `live_a`. Then try `--zone_every 2`.
3. **Bucket-only lift:** `--zone scaled --zone_lift bucket`. Box grams within ±5 % of the plain scaled run.
4. **Cheaper margins:** `--zone_margin 0.06` / `0.045`, or `--zone_k 1.6 1.1 0.7` / `1.2 0.8 0.5`, and
   `--zone_shell 0.008`. Stop at the first one that fails.
5. **Deeper bed (optional):** `--bed_depth 0.10`, live vs the best zone. The zone's cost should stay about flat
   while live grows.

### Zone flags (`dig_demo.py`)

| Flag | Default | Meaning |
|---|---|---|
| `--zone` | `off` | `off` (fully live), `fixed`, `scaled` |
| `--zone_margin` | 0.09 | fixed box: horizontal margin [m] |
| `--zone_k` | 2.2 1.5 1.0 | scaled box: ahead, side, behind margins in units of d |
| `--zone_min` | 0.016 | scaled box: smallest margin [m] |
| `--zone_below` | 0.02 | box floor below the bucket's lowest point [m] |
| `--zone_shell` | 0.016 | pinned shell thickness [m] |
| `--zone_v_sleep`, `--zone_n_sleep` | 0.01, 10 | sleep below this speed [m/s] for this many steps |
| `--zone_lift` | `keep` | `bucket`: only the bucket's contents stay live once the lip clears the surface |
| `--zone_lift_margin` | 0.02 | live margin around the bucket during a bucket-only lift [m] |
| `--zone_every` | 1 | update the zone every N physics steps |
| `--save` | none | write a `.npz` for `compare_zone.py` |

## Using it in your own Newton MPM scene

`ZoneLogic` is plain torch and knows nothing about Isaac: give it particle positions and velocities `(E, n, 3)`, the
bucket frame, the lip and the wrist, and it returns the old and new states. `NewtonSandZone` applies those states
to an Isaac Lab scene that has one implicit MPM solver. It expects a robot with `bucket_link`, `bucket_tip` and
`wrist_link` bodies, and the bucket box in `BUCKET_BOX_LOCAL` (change both for another tool):

```python
from fossor_sim.sand_zone import NewtonSandZone, ZoneCfg

zone = NewtonSandZone(ZoneCfg(mode="scaled", surface_z=0.0, voxel=0.008), sim, scene, sand_obj, robot)
# ... let the bed settle fully live, then:
zone.enable()                                     # freeze all, wake the zone around the bucket
while running:
    sim.step(); scene.update(dt)
    zone.update(dt, lift_phase=lifting)           # after every physics step
zone.disable()                                    # everything back to live
```

Each update writes the `ACTIVE` flags, the masses, and the shell's pinned positions and zero velocities, then calls
`notify_model_changed(PARTICLE_PROPERTIES)`. That only touches kernels, so it can run every step and fits in a CUDA
graph. The particle count stays fixed.

## Known risks

- Moving zones are a new use of a brand-new Newton feature. Grid caps that are too small raise an overflow.
- On waking, a particle's stored stress is used to warm-start the solver; it may cost a few extra iterations.
- The pinned shell stands in for the frozen sand's support. If the edges of the core slump in the comparison, the
  margins or the shell are too thin.
