"""Figures for SAND_ZONE.md (schematic: the zone rules from fossor_sim/sand_zone.py re-done in numpy on an 8 mm lattice).

    pip install numpy scipy matplotlib trimesh yourdfpy && git lfs pull
    python docs/make_figures.py
"""
import math, os
import numpy as np, yourdfpy
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import FancyBboxPatch, Rectangle, Patch
from matplotlib.lines import Line2D
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
URDF = os.path.join(HERE, "..", "assets", "so101_excavator", "so101_excavator.urdf")
NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "bucket"]
BOX_LO, BOX_HI = np.array((-0.0140, -0.0584, -0.0308)), np.array((0.0598, 0.0140, 0.0308))   # sand_zone.BUCKET_BOX_LOCAL
V, SHELL_T, BELOW, K = 0.008, 0.016, 0.02, (2.2, 1.5, 1.0)                                      # ZoneCfg defaults
C_CORE, C_SHELL, C_FROZEN, ROBOT, INK = "#e8833a", "#4f7fbf", "#e6dcc6", (0.45, 0.47, 0.55), "#222"
u = yourdfpy.URDF.load(URDF)
LIM = np.array([(u.joint_map[n].limit.lower, u.joint_map[n].limit.upper) for n in NAMES]).T


def T(link, q):
    u.update_cfg(dict(zip(NAMES, q)))
    return u.get_transform(link, "base_link")


def task(q):
    Tt = T("bucket_tip", q)
    p, f = Tt[:3, 3], Tt[:3, 0]
    r = p[:2] / max(np.linalg.norm(p[:2]), 1e-9)
    return np.r_[p, math.atan2(f[2], -(f[:2] @ r))]


def ik(x, y, z, pitch_deg, q0):
    tgt = np.r_[x, y, z, math.radians(pitch_deg)]
    return least_squares(lambda q: np.r_[(task(q) - tgt) * [1, 1, 1, 0.1], 1e-3 * (q - q0)], q0, bounds=LIM).x


def robot_tris(q, axes):
    u.update_cfg(dict(zip(NAMES, q)))
    sc, out = u.scene, []
    for node in sc.graph.nodes_geometry:
        Tn, g = sc.graph[node]
        m = sc.geometry[g].copy(); m.apply_transform(Tn)
        out.append(m.triangles[:, :, axes])
    return np.concatenate(out)


def bucket(q):
    Tb = T("bucket_link", q)
    c = np.array([[x, y, z] for x in (BOX_LO[0], BOX_HI[0]) for y in (BOX_LO[1], BOX_HI[1]) for z in (BOX_LO[2], BOX_HI[2])])
    return Tb, (Tb[:3, :3] @ c.T).T + Tb[:3, 3]


def core_box(corners, direction):
    """Depth-scaled box, as ZoneLogic.core_box ('scaled'): margins ahead / side / behind = K * d."""
    lo, hi = corners.min(0), corners.max(0)
    d = max(0.0, -lo[2])
    ka, ks, kb = (k * d for k in K)
    m = []
    for comp in (-direction[0], direction[0], -direction[1], direction[1]):
        m.append(max(0.016, ks + (ka - ks) * max(comp, 0) + (kb - ks) * max(-comp, 0)))
    return np.array([lo[0] - m[0], lo[1] - m[2], lo[2] - BELOW]), np.array([hi[0] + m[1], hi[1] + m[3], 1e6]), d


def states(p, lo, hi):
    s = np.full(len(p), 2)
    ins = lambda a, b: np.all((p >= a) & (p <= b), axis=1)
    s[ins(lo - SHELL_T, hi + SHELL_T)] = 1
    s[ins(lo, hi)] = 0
    return s


def lattice(axes_fixed):
    xs, ys, zs = np.arange(0.09 + V / 2, 0.39, V), np.arange(-0.12 + V / 2, 0.12, V), np.arange(-0.06 + V / 2, 0, V)
    g = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3)
    for ax, val in axes_fixed.items():
        vals = np.unique(g[:, ax]); g = g[g[:, ax] == vals[np.argmin(abs(vals - val))]]
    return g


def dots(ax, p, s, i, j, size=22):
    for k, c in ((2, C_FROZEN), (1, C_SHELL), (0, C_CORE)):
        m = s == k
        ax.scatter(p[m, i], p[m, j], s=size, c=c, marker="s", edgecolors="none")


# ------------------------------------------------------------------ figure 1: the zone around the bucket
q = ik(0.22, 0.0, -0.03, -20, np.array([0.0, 0.3, 0.3, 0.6, 0.0]))
Tb, corners = bucket(q)
lo, hi, d = core_box(corners, np.array([-1.0, 0.0]))   # dragging toward the base (-x)

fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(19, 6.4), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
side = lattice({1: 0.0})
dots(a1, side, states(side, lo, hi), 0, 2)
a1.add_collection(PolyCollection(robot_tris(q, [0, 2]), facecolor=ROBOT, edgecolor="none", alpha=0.9))
a1.add_patch(Rectangle((lo[0], lo[2]), hi[0] - lo[0], 0.03 - lo[2], fill=False, ec=C_CORE, lw=2, ls="--"))
a1.annotate("", xy=(0.15, 0.03), xytext=(0.24, 0.03), arrowprops=dict(arrowstyle="-|>", lw=2, color=INK))
a1.text(0.195, 0.037, "bucket travel", ha="center", fontsize=10)
lx = corners[:, 0].min()
for x0, x1, lab in ((lo[0], lx, f"ahead\n2.2 d"), (corners[:, 0].max(), hi[0], "behind\n1.0 d")):
    a1.annotate("", xy=(x0, -0.068), xytext=(x1, -0.068), arrowprops=dict(arrowstyle="<->", lw=1, color=INK))
    a1.text((x0 + x1) / 2, -0.082, lab, ha="center", va="top", fontsize=9.5)
a1.text(0.39, 0.012, f"d = {d * 100:.1f} cm\n(bucket depth)", ha="right", fontsize=9.5)
a1.set_xlim(-0.06, 0.40); a1.set_ylim(-0.1, 0.32); a1.set_aspect("equal"); a1.axis("off")
a1.set_title("Side view (slice through the bucket)", fontsize=13)

top = lattice({2: -0.004})
dots(a2, top, states(top, lo, hi), 0, 1)
cx, cy = corners[:, 0], corners[:, 1]
a2.add_patch(Rectangle((cx.min(), cy.min()), np.ptp(cx), np.ptp(cy), fc=ROBOT, ec="none", alpha=0.85))
a2.text(cx.mean(), cy.mean(), "bucket", ha="center", va="center", color="white", fontsize=9)
a2.annotate("", xy=(0.15, 0.127), xytext=(0.24, 0.127), arrowprops=dict(arrowstyle="-|>", lw=2, color=INK))
a2.text(0.09, -0.133, "30 x 24 cm pit; side margins 1.5 d", fontsize=9.5)
a2.set_xlim(0.08, 0.40); a2.set_ylim(-0.135, 0.135); a2.set_aspect("equal"); a2.axis("off")
a2.set_title("Top view (just under the surface)", fontsize=13)

# bucket-only lift
q2 = ik(0.17, 0.0, 0.05, 45, q)
Tb2, c2 = bucket(q2)
inside = []
side2 = lattice({1: 0.0})
rng = np.random.default_rng(1)
load = Tb2[:3, 3] + (Tb2[:3, :3] @ (rng.uniform(BOX_LO + 0.008, BOX_HI - 0.008, (70, 3))).T).T
local = (Tb2[:3, :3].T @ (side2 - Tb2[:3, 3]).T).T
s2 = np.where(np.all((local >= BOX_LO - 0.02) & (local <= BOX_HI + 0.02), 1), 0, 2)
dots(a3, side2, s2, 0, 2)
a3.scatter(load[:, 0], load[:, 2], s=18, c=C_CORE, marker="s")
a3.add_collection(PolyCollection(robot_tris(q2, [0, 2]), facecolor=ROBOT, edgecolor="none", alpha=0.9))
a3.text(0.24, -0.075, "once the lip is 1 cm above the surface, only the bucket's\ncontents (+2 cm) stay live; the whole bed freezes", ha="center", va="top", fontsize=10)
a3.set_xlim(-0.06, 0.40); a3.set_ylim(-0.1, 0.32); a3.set_aspect("equal"); a3.axis("off")
a3.set_title("After the scoop (--zone_lift bucket)", fontsize=13)

fig.legend(handles=[Patch(color=C_CORE, label="CORE: simulated normally"),
                    Patch(color=C_SHELL, label="SHELL: live but mass 0 = rigid wall the core leans on (pinned)"),
                    Patch(color=C_FROZEN, label="FROZEN: ACTIVE flag off, out of the solve and the grid, keeps its state"),
                    Line2D([], [], color=C_CORE, ls="--", lw=2, label="core box (no top)")],
           loc="lower center", ncol=4, fontsize=10.5, frameon=False)
plt.tight_layout(rect=(0, 0.06, 1, 1))
plt.savefig(os.path.join(HERE, "zone_states.png"), dpi=100)
plt.close(fig)


# ------------------------------------------------------------------ figure 2: state machine + timeline
fig, (b1, b2) = plt.subplots(1, 2, figsize=(17, 5.6), gridspec_kw=dict(width_ratios=[1.15, 1]))
b1.set_xlim(0, 1); b1.set_ylim(0, 1); b1.axis("off")
pos = {"FROZEN": (0.13, 0.5), "SHELL": (0.5, 0.5), "CORE": (0.87, 0.5)}
col = {"FROZEN": C_FROZEN, "SHELL": C_SHELL, "CORE": C_CORE}
for k, (x, y) in pos.items():
    b1.add_patch(FancyBboxPatch((x - 0.1, y - 0.08), 0.2, 0.16, boxstyle="round,pad=0.01", fc=col[k], ec=INK))
    b1.text(x, y, k, ha="center", va="center", fontsize=13, weight="bold", color="white" if k != "FROZEN" else INK)
arc = lambda a, b, rad, lab, ly: (b1.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=1.6, color=INK,
                                                connectionstyle=f"arc3,rad={rad}")),
                                    b1.text((a[0] + b[0]) / 2, ly, lab, ha="center", fontsize=10))
arc((0.23, 0.56), (0.40, 0.56), -0.4, "inside the shell box", 0.72)
arc((0.60, 0.56), (0.77, 0.56), -0.4, "inside the core box\nor within 1 cm of bucket/stick", 0.73)
arc((0.77, 0.44), (0.60, 0.44), -0.4, "outside the core box and\nslower than 1 cm/s for 10 steps", 0.18)
arc((0.40, 0.44), (0.23, 0.44), -0.4, "outside the shell box", 0.24)
b1.text(0.5, 0.0, "FROZEN can also go straight to CORE when the bucket reaches it (wake on touch).\nAt reset everything is frozen, then the zone wakes around the bucket.", ha="center", fontsize=10, color="#666")
b1.set_title("Each particle, every physics step (all on the GPU)", fontsize=13)

b2.set_xlim(-0.2, 8.8); b2.set_ylim(0, 1); b2.axis("off")
phases = [(0, 2, "settle\n(all live)", "#cfcfcf"), (2, 7, "push in, drag, curl\n(zone follows the bucket)", C_CORE),
          (7, 8.5, "lift\n(zone or\nbucket-only)", "#f2b27e")]
for a, b, lab, c in phases:
    b2.add_patch(Rectangle((a, 0.45), b - a, 0.22, fc=c, ec=INK))
    b2.text((a + b) / 2, 0.56, lab, ha="center", va="center", fontsize=10)
[b2.text(t, 0.4, f"{t:g} s", ha="center", va="top", fontsize=9) for t in (0, 2, 7, 8.5)]
b2.annotate("zone.enable()", xy=(2, 0.67), xytext=(1.3, 0.85), fontsize=10, arrowprops=dict(arrowstyle="->"))
b2.annotate("grams counted", xy=(8.5, 0.67), xytext=(7.4, 0.85), fontsize=10, arrowprops=dict(arrowstyle="->"))
b2.text(4.25, 0.25, "dig_demo.py --scoop_only keyframes, seconds 0-8.5. The speed reported for the zone\nis the scoop + lift part only, the part the zone is meant to speed up.",
        ha="center", fontsize=10)
b2.set_title("One scripted dig with --zone", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(HERE, "zone_rules.png"), dpi=100)
print("d =", round(d, 4), "core box", lo.round(3), hi[:2].round(3))
