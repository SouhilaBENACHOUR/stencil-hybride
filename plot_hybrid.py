#!/usr/bin/env python3
# Trace les courbes de la version hybride MPI+OpenMP
# usage (depuis la racine du depot) : python3 plot_hybrid.py
import collections
import csv
import statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "results/"

def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))

# ---------- 1) un noeud : processus x threads, decoupage d'origine contre decoupage trie ----------
def one_node(path):
    d = collections.defaultdict(list)
    for r in read(path):
        d[(int(r["procs"]), int(r["threads"]))].append(float(r["gflops"]))
    return d

combos = [(24, 1), (12, 2), (8, 3), (6, 4), (4, 6), (3, 8), (2, 12), (1, 24)]
sets = [("decoupage d'origine", R + "results_hybrid_1node_dims_default.csv", "tab:orange"),
        ("decoupage trie (moins de coupes en x)", R + "results_hybrid_1node_dims_sorted.csv", "tab:blue")]
plt.figure(figsize=(8, 4.5))
w = 0.38
for i, (lab, path, col) in enumerate(sets):
    d = one_node(path)
    med = [statistics.median(d[c]) for c in combos]
    lo = [m - min(d[c]) for m, c in zip(med, combos)]
    hi = [max(d[c]) - m for m, c in zip(med, combos)]
    xs = [j + (i - 0.5) * w for j in range(len(combos))]
    plt.bar(xs, med, width=w, label=lab, color=col, yerr=[lo, hi], capsize=2)
plt.xticks(range(len(combos)), ["%dx%d" % c for c in combos])
plt.xlabel("processus x threads (24 coeurs, 1 noeud)")
plt.ylabel("GFlop/s (mediane, barres = min-max)")
plt.title("Un noeud, 8000x8000 : repartition processus x threads")
plt.legend(); plt.tight_layout()
plt.savefig(R + "hybrid_1node.png", dpi=150)

# ---------- 2) et 3) plusieurs noeuds ----------
mn = read(R + "results_hybrid_multinode.csv")

def series(kind):
    d = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in mn:
        if r["kind"] == kind:
            d[(int(r["procs_per_node"]), int(r["threads"]))][int(r["nodes"])].append(float(r["gflops"]))
    return d

configs = [(24, 1), (12, 2), (2, 12), (1, 24)]
colors = {(24, 1): "tab:green", (12, 2): "tab:blue", (2, 12): "tab:orange", (1, 24): "tab:red"}

def plot(kind, title, ylabel, fname):
    d = series(kind)
    plt.figure(figsize=(6.5, 4.5))
    ref = statistics.median(d[(24, 1)][1])
    nodes = sorted(d[(24, 1)])
    plt.plot(nodes, [n * ref for n in nodes], "k--", label="ideal (n x MPI pur a 1 noeud)")
    for c in configs:
        xs = sorted(d[c])
        plt.plot(xs, [statistics.median(d[c][n]) for n in xs], "o-", color=colors[c],
                 label="%d proc x %d threads par noeud" % c)
    plt.xticks(nodes)
    plt.ylim(bottom=0)
    plt.xlabel("noeuds (24 coeurs chacun)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.3); plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(R + fname, dpi=150)

plot("strong", "Strong scaling hybride, 8000x8000", "GFlop/s (mediane)", "hybrid_strong.png")
plot("weak", "Weak scaling hybride, ~1000x1000 par coeur", "GFlop/s (mediane)", "hybrid_weak.png")
print("ecrit : hybrid_1node.png hybrid_strong.png hybrid_weak.png dans results/")
