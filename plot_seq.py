import pandas as pd
import matplotlib.pyplot as plt

# (file, label) for each benchmark campaign
runs = [("results_stencil.csv", "default (-O4)"),
        ("results_stencil_ftz.csv", "flush-to-zero (-ffast-math)")]

fig, ax = plt.subplots(figsize=(8, 5))
for file, label in runs:
    df = pd.read_csv(file)
    # aggregate the repetitions: mean, with min/max as error bars
    g = df.groupby("size")["gflops"].agg(["mean", "min", "max"])
    ax.errorbar(g.index, g["mean"],
                yerr=[g["mean"] - g["min"], g["max"] - g["mean"]],
                marker="o", capsize=3, label=label)

# grid size where 2 float arrays (8*N^2 bytes) fill each cache level
for n, name in [(181, "L2 (256 KiB)"), (1400, "L3 (15 MiB)")]:
    ax.axvline(n, color="gray", linestyle="--", linewidth=0.8)
    ax.text(n, 0.3, " " + name, rotation=90, va="bottom", color="gray")

ax.set_xscale("log")
ax.set_xlabel("Grid size N (N x N)")
ax.set_ylabel("Performance (GFlop/s)")
ax.set_title("Sequential stencil on miriel (1 core)")
ax.set_ylim(bottom=0)
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("seq_gflops.pdf")
fig.savefig("seq_gflops.png", dpi=150)
plt.show()
