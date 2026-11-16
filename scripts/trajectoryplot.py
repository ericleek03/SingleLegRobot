import numpy as np
import matplotlib.pyplot as plt

import glob, os, time

# newest foot recording in any run folder
CSV = max(glob.glob("logs/results/*/trajectories/foot_*.csv"), key=os.path.getmtime)
print("plotting", CSV)
d = np.genfromtxt(CSV, delimiter=",", names=True)
T_START, T_LEN = 4.0, 1.5
t, x, z, c = d["t"], 100 * d["foot_x"], 100 * d["foot_z"], d["contact"] > 0.5      # cm, cm, on the ground?
keep = t > 2.0                                                                   # skip settling
t, x, z, c = t[keep], x[keep], z[keep], c[keep]

# ---- split the recording into step cycles: lift-off of one real step to the lift-off of the next ----
lift = np.where(c[:-1] & ~c[1:])[0] + 1                        # foot leaves the ground
td = np.append(np.where(~c[:-1] & c[1:])[0] + 1, len(c) - 1)    # foot lands
real = [i for i in lift if z[i:td[td > i][0] + 1].max() >= 0.5 * z.max()]   # ignore small bounces
cycles = []
for a, b in zip(real[:-1], real[1:]):
    s = np.linspace(0, 1, 100)                                  # stretch every cycle to 100 points
    u = np.linspace(0, 1, b - a + 1)
    cycles.append((np.interp(s, u, x[a:b + 1]), np.interp(s, u, z[a:b + 1])))
cx = np.mean([cy[0] for cy in cycles], axis=0)
cz = np.mean([cy[1] for cy in cycles], axis=0)

fig, ax = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1.4, 1]})

# ---- left: foot height over time, zoomed, with ground contact shaded ----
w = (t >= T_START) & (t <= T_START + T_LEN)
ax[0].fill_between(t[w], 0, 1, where=c[w], transform=ax[0].get_xaxis_transform(), color="0.9", lw=0,
                   label="foot on the ground")
ax[0].plot(t[w], z[w], "-o", ms=3, lw=2)
ax[0].set(xlabel="time [s]", ylabel="foot height [cm]", xlim=(T_START, T_START + T_LEN),
          title=f"Foot height ({T_LEN:g} s window)")
ax[0].legend(loc="upper right")

# ---- right: foot path, every cycle faint + the average cycle bold, with direction arrows ----
for px, pz in cycles:
    ax[1].plot(px, pz, color="0.8", lw=1)
ax[1].plot(cx, cz, lw=2.5, label=f"average of {len(cycles)} steps")
for i in (15, 40, 65, 90):                                      # arrows show which way the foot travels
    ax[1].annotate("", xy=(cx[i + 3], cz[i + 3]), xytext=(cx[i], cz[i]),
                   arrowprops=dict(arrowstyle="->", lw=2, color="C0"))
ax[1].axvline(0, color="k", ls="--", lw=1)
ax[1].text(0.2, -0.4, "hip", va="top")
ax[1].axhline(0, color="k", lw=1)
ax[1].set(xlabel="foot ahead of hip [cm]", ylabel="foot height [cm]", title="Foot path, side view")
ax[1].set_xlim(min(-2, x.min() - 1), x.max() + 1)
ax[1].set_ylim(-0.8, z.max() + 0.8)
ax[1].legend(loc="upper left")

fig.tight_layout()
run = os.path.basename(os.path.dirname(CSV))                      # e.g. 2026-11-15_18-30-12
name = os.path.splitext(os.path.basename(CSV))[0]                  # e.g. foot_3.0Hz
out = os.path.join(os.path.dirname(CSV), f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.png")
fig.savefig(out, dpi=130)
print("saved", out)