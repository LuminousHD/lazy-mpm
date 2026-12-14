"""Compare dig_demo.py --save runs against a fully live reference (no Isaac needed).

    python scripts/compare_zone.py live_a.npz live_b.npz fixed.npz scaled.npz

The first file is the reference. Run the fully live bed twice (live_a, live_b): their difference is the noise
floor (GPU atomics make MPM runs not bit-identical), and a zone passes only if it is about as close to live_a as
live_b is.

Per run: grams (legacy count: near the lip and 4 cm above the surface; box count: inside the bucket's own box), hole
and heap volumes from the heightmaps before and after the scoop, the heightmap difference to the reference (all
envs), particles displaced > 5 mm, scoop-phase speed and $ per 1M env steps, and the zone's peak live particles and
wake speed.
"""
import sys

import numpy as np


def load(path):
    d = dict(np.load(path, allow_pickle=True))
    d["path"] = path
    return d


def volumes(d):
    """Hole and heap volumes per env [cm^3] from the heightmaps (columns of voxel x voxel)."""
    dz = d["hm_after"] - d["hm_before"]
    a = float(d["voxel"]) ** 2
    hole = -(np.clip(dz, None, 0).sum(axis=(1, 2))) * a * 1e6
    heap = np.clip(dz, 0, None).sum(axis=(1, 2)) * a * 1e6
    return hole, heap


def main(paths):
    runs = [load(p) for p in paths]
    ref = runs[0]
    hole_r, heap_r = volumes(ref)
    print(f"reference: {ref['path']}")
    hdr = (f"{'run':28s} {'grams':>15s} {'d%':>6s} {'box g':>6s} {'d%':>6s} {'hole cm3':>9s} {'heap cm3':>9s} "
           f"{'hm rms mm':>9s} {'hm max mm':>9s} {'moved>5mm':>9s} {'env-s/s':>8s} {'$/1M':>6s} {'peak live':>9s} {'wake v':>7s}")
    print(hdr)
    print("-" * len(hdr))
    for r in runs:
        g, gb = r["grams"], r["grams_box"]
        dg = 100 * (g.mean() / ref["grams"].mean() - 1)
        dgb = 100 * (gb.mean() / max(ref["grams_box"].mean(), 1e-9) - 1)
        hole, heap = volumes(r)
        diff = (r["hm_after"] - ref["hm_after"]) * 1000
        rms, mx = np.sqrt((diff ** 2).mean()), np.abs(diff).max()
        rate = float(r["scoop_env_s_per_s"])
        cost = 1e6 / (10 * rate) / 3600 * 3.65 if rate == rate and rate > 0 else float("nan")
        peak = r.get("zone_peak_live", np.array(-1))
        wake = r.get("zone_max_wake_speed", np.array(float("nan")))
        name = r["path"].split("/")[-1][:28]
        print(f"{name:28s} {g.mean():5.0f} ({g.min():3.0f}-{g.max():3.0f}) {dg:+6.1f} {gb.mean():6.0f} {dgb:+6.1f} "
              f"{hole.mean():9.1f} {heap.mean():9.1f} {rms:9.2f} {mx:9.1f} {r['displaced_5mm'].mean():9.0f} "
              f"{rate:8.2f} {cost:6.1f} {int(peak):9d} {float(wake):7.3f}")
    print()
    print("Pass rules (zone vs reference): grams and box grams within +-10 %; hole and heap within +-10 %; heightmap rms")
    print("and max no worse than the second live run's (the noise floor); no wake speed far above the scoop's sand speed.")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1:])
