import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results_mpi.csv")
# median of the repetitions for each (kind, procs)
med = df.groupby(["kind", "procs"])["time_usec"].median().reset_index()
med["time_s"] = med["time_usec"] / 1e6

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# strong scaling: speedup T(1) / T(p), ideal is p
st = med[med["kind"] == "strong"].sort_values("procs")
t1 = st["time_s"].iloc[0]
ax1.plot(st["procs"], t1 / st["time_s"], marker="o", label="measured")
ax1.plot(st["procs"], st["procs"], "k--", label="ideal (speedup = p)")
# ideal scaling from one full node: each extra node adds as much as the first one
s24 = t1 / st[st["procs"] == 24]["time_s"].iloc[0]
nodes = st[st["procs"] >= 24]["procs"]
ax1.plot(nodes, s24 * nodes / 24, "g:", linewidth=2, label="ideal from 1 full node")
ax1.set_xlabel("Number of MPI processes")
ax1.set_ylabel("Speedup T(1) / T(p)")
ax1.set_title("Strong scaling (8000 x 8000, 500 steps)")
for x in [24, 48, 72]:
    ax1.axvline(x, color="gray", linestyle=":", linewidth=0.8)
ax1.grid(alpha=0.3)
ax1.legend()

# weak scaling: efficiency T(1) / T(p), ideal is 1
wk = med[med["kind"] == "weak"].sort_values("procs")
t1w = wk["time_s"].iloc[0]
ax2.plot(wk["procs"], t1w / wk["time_s"], marker="o", label="measured")
ax2.axhline(1.0, color="k", linestyle="--", label="ideal (efficiency = 1)")
ax2.set_xlabel("Number of MPI processes")
ax2.set_ylabel("Weak efficiency T(1) / T(p)")
ax2.set_title("Weak scaling (~1000 x 1000 per process, 1000 steps)")
for x in [24, 48, 72]:
    ax2.axvline(x, color="gray", linestyle=":", linewidth=0.8)
ax2.set_ylim(0, 1.1)
ax2.grid(alpha=0.3)
ax2.legend()

fig.tight_layout()
fig.savefig("mpi_scaling.pdf")
fig.savefig("mpi_scaling.png", dpi=150)
plt.show()
