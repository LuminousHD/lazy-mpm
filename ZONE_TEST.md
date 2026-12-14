# Live sand zone: test plan (2026-12-14)

Goal: real numbers for **option 1 (fixed box)** and **option 2 (depth-scaled box)** against a **fully live** bed.
Nothing is assumed: every claim in the report comes from these runs. Code: `fossor_sim/sand_zone.py`,
`scripts/dig_demo.py --zone ...`, `scripts/compare_zone.py`. 

## How the zone works (short)
- CORE = simulated; SHELL = live but mass 0, so Newton treats it as a kinematic boundary (velocity held at 0,
  position pinned): rigid sand the core leans on; FROZEN = ACTIVE flag cleared, out of the solve and the grid, all
  history kept.
- Box per env around the bucket's AABB, no top, floor `--zone_below` (2 cm) under the bucket's lowest point. Shell =
  the box grown by `--zone_shell` (16 mm) on every side, floor included.
- fixed: `--zone_margin` (9 cm) on every horizontal side. scaled: d = depth of the bucket's lowest point below the
  surface; ahead 2.2 d (direction of the lip's travel), sides 1.5 d, behind 1.0 d, at least 1.6 cm (`--zone_k`,
  `--zone_min`).
- Wake when inside the box or within 1 cm of the bucket / stick; sleep after 10 steps below 1 cm/s outside the box.
- The bed settles fully live during keyframe 0 (2 s), then the zone switches on, for the scoop and the lift.
- `--zone_lift bucket`: once the lip is 1 cm above the surface, only the bucket's contents (its box + 2 cm) stay
  live. Use the **box grams** for this one (frozen grains in the air can fall inside the legacy 9 cm sphere).

## 0. Prerequisites (5 min)
1. Newton must include f94c37c5 (PR #6041, inactive particles out of the grid). Check:
   `grep -c "_update_grid_point_mask" /workspace/isaaclab-main/.venv/lib/python*/site-packages/newton/_src/solvers/implicit_mpm/solver_implicit_mpm.py`
   (must be > 0). If not, bump it here: note the old pin (7fe30483) and
   save `pip freeze > /workspace/zone_runs/freeze_before_bump.txt` so it can be reverted, move the newton pin in
   `/workspace/isaaclab-main` to f94c37c5 (or newer main), reinstall, and treat live_a below (32 envs, defaults) as
   the row 9 baseline check: grams and env-s/s must match part C (74 / 78 / 85 g, 6.55 env-s/s at 16 envs, 7.6 at
   32). Revert and stop if it breaks something you can't fix in 15 min.
   Don't share the GPU with other jobs while timing: shared-GPU timings are useless.
2. Clone this repo to `/workspace/fossor-sand-zone` (with `git lfs pull`).
3. `cd /workspace/fossor-sand-zone && python -m pytest -q tests/test_sand_zone.py` (CPU logic, 7 tests).

Run command (Isaac Lab main, kitless), with `mkdir -p /workspace/zone_runs`:
```
source /workspace/isaaclab-main/.venv/bin/activate && cd /workspace/isaaclab-main
DIG="FOSSOR_KITLESS=1 isaaclab -p /workspace/fossor-sand-zone/scripts/dig_demo.py --viz none --device cuda:0 --scoop_only --diag"
```
All runs: defaults (8 mm, 1.5/axis, 120 Hz, 2 substeps, 16 iterations, 32 envs, part C caps), 3 cm scripted scoop.

## 1. Smoke (1 env, 5 min)
`$DIG --num_envs 1 --zone scaled --save /workspace/zone_runs/smoke.npz`
Check: "[zone] quaternion convention ... tip error" is under 1 mm; it runs to the end; no "OVERFLOW"; the [zone]
counts look sane (CORE a few thousand, FROZEN most of the bed). If Newton raises, stop and report the trace.

## 2. Physics check (32 envs, default caps, about 10 min)
| Run | Command |
|---|---|
| live_a | `$DIG --save /workspace/zone_runs/live_a.npz` |
| live_b | `$DIG --save /workspace/zone_runs/live_b.npz` (noise floor) |
| fixed | `$DIG --zone fixed --save /workspace/zone_runs/fixed.npz` |
| scaled | `$DIG --zone scaled --save /workspace/zone_runs/scaled.npz` |

Then `python scripts/compare_zone.py live_a.npz live_b.npz fixed.npz scaled.npz` (full paths).
Pass = grams and box grams within ±10 % of live_a, hole and heap volumes within ±10 %, heightmap rms / max no
worse than live_b's, no wake speed spikes (compare with the scoop's normal sand speeds). Also look at the `[diag]`
env-0 lines (deepest lip, displaced, hole profile) side by side.

## 3. Shallow scoop (both options, about 5 min)
Same four runs with `--dig_depth 0.015` (names `*_shallow.npz`). The deep/shallow grams ratio must match live.

## 4. Speed (only the options that passed 2 and 3)
The zone only gets faster once the grid caps shrink (Newton sizes its buffers to the caps, part C). Each zone run
prints `suggested --max_active_cells` (peak live voxels per 8 envs x 1.3).
1. Rerun each passing option with `--max_active_cells <suggested>` and node caps scaled the same way from
   (1024, 64, 16) (round up), `--save *_caps.npz`. Must print "no capacity overflow". If it overflows, raise the cap
   by 1.5x and rerun.
2. Compare the "scoop + lift only" env-s/s and $ per 1M with live_a's at its own caps. Re-run compare_zone.py with
   the *_caps files to confirm grams didn't change.
3. Try `--zone_every 2` on the best one (halves the zone's own per-step cost); keep it only if grams still pass.

## 5. Bucket-only after the scoop
`$DIG --zone scaled --zone_lift bucket --save .../scaled_lift.npz` (with the step 4 caps if they passed).
Pass = box grams within ±5 % of the scaled run without it; report the speed change.

## 6. Cheaper margins (only if both pass with room to spare)
fixed: `--zone_margin 0.06`, then 0.045. scaled: `--zone_k 1.6 1.1 0.7`, then `--zone_k 1.2 0.8 0.5`; shell 0.008
(1 voxel). Stop at the first one that fails; report the cheapest that passes.

## 7. Deeper bed (optional, only if 4 passed)
live vs the best zone at `--bed_depth 0.10`: the zone's cost should stay about the same while live grows.

## Report
Write a report with the compare_zone tables, the speed
table, peak live voxels, overflow status and the env-0 diag lines.
Time box: about 75 min of GPU. If anything blocks for more than 15 min, stop and report.
