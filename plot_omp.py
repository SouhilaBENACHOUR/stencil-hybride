#!/usr/bin/env python3
# Trace les courbes OpenMP a partir des CSV de bench_omp.sh
# usage : python3 plot_omp.py results_omp_v1.csv results_omp_v2.csv
import csv
import statistics
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def median_by(path, kind, key, val):
    """mediane des repetitions de `val`, groupees par `key`, pour une sorte de mesure"""
    d = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["kind"] == kind:
                d.setdefault(int(r[key]), []).append(float(r[val]))
    return {k: statistics.median(v) for k, v in sorted(d.items())}

files = sys.argv[1:]
labels = ["v1 (init sequentielle)", "v2 (first-touch)"]
colors = ["tab:orange", "tab:blue"]

# 1) strong scaling : speedup
plt.figure(figsize=(6, 4.5))
for path, lab, c in zip(files, labels, colors):
    g = median_by(path, "strong", "threads", "gflops")
    plt.plot(list(g), [v / g[1] for v in g.values()], "o-", label=lab, color=c)
ths = list(g)
plt.plot(ths, ths, "k--", label="ideal")
plt.xlabel("threads"); plt.ylabel("speedup (vs 1 thread)")
plt.title("Strong scaling, grille 8000x8000")
plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()
plt.savefig("strong_speedup.png", dpi=150)

# 2) weak scaling : efficacite = T(1) / T(p)
plt.figure(figsize=(6, 4.5))
for path, lab, c in zip(files, labels, colors):
    t = median_by(path, "weak", "threads", "time_usec")
    plt.plot(list(t), [100 * t[1] / v for v in t.values()], "o-", label=lab, color=c)
plt.axhline(100, color="k", linestyle="--", label="ideal")
plt.xlabel("threads"); plt.ylabel("efficacite (%)")
plt.title("Weak scaling, ~1000x1000 cases par thread")
plt.ylim(0, 110); plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()
plt.savefig("weak_efficiency.png", dpi=150)

# 3) effet de K (24 threads, grille 4000)
plt.figure(figsize=(6, 4.5))
w = 0.35
for i, (path, lab, c) in enumerate(zip(files, labels, colors)):
    g = median_by(path, "checkK", "k", "gflops")
    xs = [j + (i - 0.5) * w for j in range(len(g))]
    plt.bar(xs, list(g.values()), width=w, label=lab, color=c)
plt.xticks(range(len(g)), ["K=%d" % k for k in g])
plt.ylabel("GFlop/s (mediane)")
plt.title("Test de convergence tous les K pas (24 threads)")
plt.legend(); plt.tight_layout()
plt.savefig("check_k.png", dpi=150)
print("ecrit : strong_speedup.png weak_efficiency.png check_k.png")
