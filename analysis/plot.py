import json
import sys
import os
from collections import defaultdict
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    }
)

V1_COL = "#000000"
V2_COL = "#DC2626"
PHASE2_COL = "#F59E0B"
CP_COLS = ["#3B82F6", "#8B5CF6", "#EC4899", "#EF4444", "#F59E0B"]

SHARD_STYLE = {
    1: {
        "color": "#000000",
        "marker": "o",
        "ls": "--",
        "lw": 2.5,
        "ms": 8,
        "label": "V1 (1 shard)",
    },
    2: {
        "color": "#2563EB",
        "marker": "s",
        "ls": "-",
        "lw": 2,
        "ms": 7,
        "label": "2 shards",
    },
    3: {
        "color": "#10B981",
        "marker": "^",
        "ls": "-",
        "lw": 2,
        "ms": 7,
        "label": "3 shards",
    },
    5: {
        "color": "#F59E0B",
        "marker": "D",
        "ls": "-",
        "lw": 2,
        "ms": 7,
        "label": "5 shards",
    },
    10: {
        "color": "#DC2626",
        "marker": "v",
        "ls": "-",
        "lw": 2,
        "ms": 7,
        "label": "10 shards",
    },
    15: {
        "color": "#8B5CF6",
        "marker": "P",
        "ls": "-",
        "lw": 2,
        "ms": 7,
        "label": "15 shards",
    },
    20: {
        "color": "#6D4C1A",
        "marker": "X",
        "ls": "-",
        "lw": 2,
        "ms": 7,
        "label": "20 shards",
    },
}


def shard_style(s):
    if s in SHARD_STYLE:
        d = SHARD_STYLE[s]
        return dict(
            color=d["color"],
            marker=d["marker"],
            ls=d["ls"],
            lw=d["lw"],
            ms=d["ms"],
            label=d["label"],
        )
    return dict(color="gray", marker="o", ls="-", lw=1.5, ms=6, label=f"{s} shards")


def load(path):
    with open(path) as f:
        return json.load(f)


def group_by_label(data):
    g = defaultdict(list)
    for r in data:
        g[r["label"]].append(r)
    return dict(g)


def metrics(runs):
    valid = [r for r in runs if r["cycle_latency_ms"] > 0]
    if not valid:
        valid = runs
    lats = np.array([r["cycle_latency_ms"] for r in valid])
    tx = np.array([r["tx_confirmed"] for r in valid], dtype=float)
    h = np.array([r["total_hashes"] for r in valid], dtype=float)
    lats_s = np.where(lats > 0, lats / 1000.0, np.nan)
    return {
        "lats": lats,
        "tps": np.where(lats_s > 0, tx / lats_s, np.nan),
        "hpt": np.where(tx > 0, h / tx, np.nan),
        "hashes": h,
        "tx": tx,
        "p2pct": np.array(
            [
                r.get("phase2_latency_ms", 0) / r["cycle_latency_ms"] * 100
                for r in valid
                if r["cycle_latency_ms"] > 0 and r.get("num_shards", 1) > 1
            ]
        ),
        "h_cp1": np.array([r.get("hashes_cp1", 0) for r in valid], dtype=float),
        "h_cp2": np.array([r.get("hashes_cp2", 0) for r in valid], dtype=float),
        "h_cp3": np.array([r.get("hashes_cp3", 0) for r in valid], dtype=float),
        "h_final": np.array([r.get("hashes_final", 0) for r in valid], dtype=float),
        "h_p2": np.array([r.get("phase2_hashes", 0) for r in valid], dtype=float),
        "shard_lats": [r.get("shard_latencies_ms", []) for r in valid],
        "num_shards": valid[0]["num_shards"],
        "total_miners": valid[0]["total_miners"],
    }


def build_grid(groups):
    miners_set = sorted(set(r[0]["total_miners"] for r in groups.values()))
    shards_set = sorted(set(r[0]["num_shards"] for r in groups.values()))

    shape = (len(miners_set), len(shards_set))
    lat_grid = np.full(shape, np.nan)
    tps_grid = np.full(shape, np.nan)
    hpt_grid = np.full(shape, np.nan)
    p2_grid = np.full(shape, np.nan)

    for label, runs in groups.items():
        m = metrics(runs)
        mi = miners_set.index(m["total_miners"])
        si = shards_set.index(m["num_shards"])
        lat_grid[mi, si] = np.nanmean(m["lats"])
        tps_grid[mi, si] = np.nanmean(m["tps"])
        hpt_grid[mi, si] = np.nanmean(m["hpt"])
        if len(m["p2pct"]) > 0:
            p2_grid[mi, si] = np.nanmean(m["p2pct"])

    return miners_set, shards_set, lat_grid, tps_grid, hpt_grid, p2_grid


def plot_heatmaps(miners, shards, lat, tps, hpt, p2, out):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    def hmap(ax, data, title, cmap, fmt=".0f", label=""):
        im = ax.imshow(data, aspect="auto", cmap=cmap, origin="lower")
        ax.set_xticks(range(len(shards)))
        ax.set_xticklabels(shards)
        ax.set_yticks(range(len(miners)))
        ax.set_yticklabels(miners)
        ax.set_xlabel("Number of Shards")
        ax.set_ylabel("Total Miners")
        ax.set_title(title)
        for i in range(len(miners)):
            for j in range(len(shards)):
                v = data[i, j]
                if np.isfinite(v):
                    ax.text(
                        j,
                        i,
                        f"{v:{fmt}}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if v > np.nanmean(data) else "black",
                    )
        plt.colorbar(im, ax=ax, label=label, shrink=0.8)

    hmap(axes[0, 0], lat, "(a) Cycle Latency (ms)", "YlOrRd", ".1f", "ms")
    hmap(axes[0, 1], tps, "(b) Throughput (tx/s)", "YlGn", ".0f", "tx/s")
    hmap(axes[1, 0], hpt, "(c) Hashes per Transaction", "YlOrRd_r", ".0f", "h/tx")
    hmap(axes[1, 1], p2, "(d) Phase 2 Overhead (%)", "YlOrBr", ".1f", "%")

    fig.suptitle(
        "2D Scaling Grid: Miners × Shards (50 runs each)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(out, "heatmaps.png"))
    plt.close(fig)


def plot_crossover(miners, shards, tps, hpt, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    v1_col = shards.index(1)
    for si, s in enumerate(shards):
        if s == 1:
            continue
        ratios = []
        valid_miners = []
        for mi in range(len(miners)):
            v1_tps = tps[mi, v1_col]
            v2_tps = tps[mi, si]
            if np.isfinite(v1_tps) and np.isfinite(v2_tps) and v1_tps > 0:
                ratios.append(v2_tps / v1_tps)
                valid_miners.append(miners[mi])
        if ratios:
            st = shard_style(s)
            ax.plot(
                valid_miners,
                ratios,
                st["marker"] + st["ls"],
                color=st["color"],
                lw=st["lw"],
                ms=st["ms"],
                label=st["label"],
            )
    ax.axhline(1.0, color="black", ls=":", lw=1.5, alpha=0.7, label="V2 = V1")
    ax.set_xlabel("Total Miners")
    ax.set_ylabel("Throughput Ratio (V2/V1)")
    ax.set_title("(a) Throughput: When Does V2 Beat V1?")
    ax.legend(fontsize=9)

    ax = axes[1]
    for si, s in enumerate(shards):
        if s == 1:
            continue
        ratios = []
        valid_miners = []
        for mi in range(len(miners)):
            v1_h = hpt[mi, v1_col]
            v2_h = hpt[mi, si]
            if np.isfinite(v1_h) and np.isfinite(v2_h) and v2_h > 0:
                ratios.append(v1_h / v2_h)
                valid_miners.append(miners[mi])
        if ratios:
            st = shard_style(s)
            ax.plot(
                valid_miners,
                ratios,
                st["marker"] + st["ls"],
                color=st["color"],
                lw=st["lw"],
                ms=st["ms"],
                label=st["label"],
            )
    ax.axhline(1.0, color="black", ls=":", lw=1.5, alpha=0.7)
    ax.set_xlabel("Total Miners")
    ax.set_ylabel("Efficiency Ratio (V1/V2 hashes/tx)")
    ax.set_title("(b) Energy Efficiency: V2 Advantage")
    ax.legend(fontsize=9)

    fig.suptitle(
        "Crossover Analysis: When Does Sharding Win?",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(out, "crossover.png"))
    plt.close(fig)


def plot_scaling_lines(miners, shards, lat, tps, hpt, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for si, s in enumerate(shards):
        st = shard_style(s)
        valid = [
            (miners[mi], tps[mi, si], lat[mi, si], hpt[mi, si])
            for mi in range(len(miners))
            if np.isfinite(tps[mi, si])
        ]
        if not valid:
            continue
        ms_vals, ts, ls, hs = zip(*valid)

        axes[0].plot(
            ms_vals,
            ts,
            st["marker"] + st["ls"],
            color=st["color"],
            lw=st["lw"],
            ms=st["ms"],
            label=st["label"],
        )
        axes[1].plot(
            ms_vals,
            ls,
            st["marker"] + st["ls"],
            color=st["color"],
            lw=st["lw"],
            ms=st["ms"],
            label=st["label"],
        )
        axes[2].plot(
            ms_vals,
            hs,
            st["marker"] + st["ls"],
            color=st["color"],
            lw=st["lw"],
            ms=st["ms"],
            label=st["label"],
        )

    axes[0].set_xlabel("Total Miners")
    axes[0].set_ylabel("Throughput (tx/s)")
    axes[0].set_title("Throughput")
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Total Miners")
    axes[1].set_ylabel("Cycle Latency (ms)")
    axes[1].set_title("Cycle Latency")
    axes[1].legend(fontsize=8)
    axes[2].set_xlabel("Total Miners")
    axes[2].set_ylabel("Hashes/tx")
    axes[2].set_title("Energy Efficiency")
    axes[2].legend(fontsize=8)

    fig.suptitle(
        "Scaling by Miner Count (each line = shard configuration)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(out, "scaling_lines.png"))
    plt.close(fig)


def plot_bottleneck(groups, out):
    key = None
    for label, runs in groups.items():
        if runs[0]["total_miners"] == 100 and runs[0]["num_shards"] == 5:
            key = label
            break
    if not key:
        return

    runs = groups[key]
    shard_mins = np.array([r.get("shard_min_ms", 0) for r in runs])
    shard_maxs = np.array([r.get("shard_max_ms", 0) for r in runs])
    shard_means = np.array([r.get("shard_mean_ms", 0) for r in runs])
    gaps = shard_maxs - shard_mins

    if np.all(shard_maxs == 0):
        return

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    ax = axes[0]
    ax.hist(gaps, bins=20, color="#8B5CF6", alpha=0.6, edgecolor="white", lw=0.8)
    ax.axvline(
        np.nanmean(gaps),
        color="black",
        ls="--",
        lw=1.2,
        label=f"Mean gap = {np.nanmean(gaps):.1f} ms",
    )
    ax.set_xlabel("Max − Min Shard Latency (ms)")
    ax.set_ylabel("Count")
    ax.set_title("(a) Bottleneck Gap per Cycle")
    ax.legend(fontsize=9)

    ax = axes[1]
    ax.scatter(
        shard_mins, shard_maxs, alpha=0.5, s=20, color="#EC4899", edgecolors="none"
    )
    lim = max(np.nanmax(shard_mins), np.nanmax(shard_maxs)) * 1.1
    ax.plot([0, lim], [0, lim], "k:", lw=1, alpha=0.5, label="No gap")
    ax.set_xlabel("Fastest Shard (ms)")
    ax.set_ylabel("Slowest Shard (ms)")
    ax.set_title("(b) Fastest vs Slowest Shard")
    ax.legend(fontsize=9)

    ax = axes[2]
    n = min(len(shard_means), 50)
    runs_x = np.arange(1, n + 1)
    ax.plot(
        runs_x,
        shard_means[:n],
        "o-",
        color=V1_COL,
        ms=3,
        lw=0.8,
        alpha=0.6,
        label="Mean shard",
    )
    ax.plot(
        runs_x,
        shard_maxs[:n],
        "s-",
        color=V2_COL,
        ms=3,
        lw=0.8,
        alpha=0.6,
        label="Slowest shard",
    )
    ax.fill_between(runs_x, shard_means[:n], shard_maxs[:n], alpha=0.15, color=V2_COL)
    ax.set_xlabel("Cycle")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("(c) Bottleneck Cost per Cycle")
    ax.legend(fontsize=9)

    fig.suptitle(
        "Shard Bottleneck Analysis (100 Miners, 5 Shards)",
        fontsize=14,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(out, "shard_bottleneck.png"))
    plt.close(fig)


def plot_hash_breakdown(groups, out):
    v1_key = v2_key = None
    for label, runs in groups.items():
        if runs[0]["total_miners"] == 100 and runs[0]["num_shards"] == 1:
            v1_key = label
        if runs[0]["total_miners"] == 100 and runs[0]["num_shards"] == 5:
            v2_key = label
    if not v1_key or not v2_key:
        return

    v1 = metrics(groups[v1_key])
    v2 = metrics(groups[v2_key])

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    labels_v1 = ["CP1\n(d1)", "CP2\n(d2)", "CP3\n(d3)", "Final\n(d4)"]
    means_v1 = [np.nanmean(v1[k]) for k in ["h_cp1", "h_cp2", "h_cp3", "h_final"]]
    axes[0].bar(
        labels_v1, means_v1, color=CP_COLS[:4], alpha=0.7, edgecolor="white", lw=1
    )
    axes[0].set_ylabel("Mean Hashes")
    axes[0].set_title("V1 — Hash Breakdown")
    for i, v in enumerate(means_v1):
        axes[0].text(i, v * 1.02, f"{v:,.0f}", ha="center", fontsize=9)

    labels_v2 = ["CP1\n(d1)", "CP2\n(d2)", "CP3\n(d3)", "Final\n(d4)", "Meta+\nCtrl"]
    means_v2 = [
        np.nanmean(v2[k]) for k in ["h_cp1", "h_cp2", "h_cp3", "h_final", "h_p2"]
    ]
    axes[1].bar(
        labels_v2, means_v2, color=CP_COLS[:5], alpha=0.7, edgecolor="white", lw=1
    )
    axes[1].set_ylabel("Mean Hashes")
    axes[1].set_title("V2 — Hash Breakdown (all shards + meta)")
    for i, v in enumerate(means_v2):
        axes[1].text(i, v * 1.02, f"{v:,.0f}", ha="center", fontsize=9)

    fig.suptitle(
        "Where Do the Hashes Go? (100 Miners)", fontsize=14, fontweight="bold", y=1.01
    )
    fig.tight_layout()
    fig.savefig(os.path.join(out, "hash_breakdown.png"))
    plt.close(fig)


def box_strip(ax, datasets, colors, labels):
    bp = ax.boxplot(
        datasets,
        positions=list(range(1, len(datasets) + 1)),
        widths=0.5,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(
            marker="D", markerfacecolor="white", markeredgecolor="black", markersize=6
        ),
    )
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.35)
    rng = np.random.default_rng(42)
    for i, (d, c) in enumerate(zip(datasets, colors)):
        jitter = rng.normal(0, 0.04, len(d))
        ax.scatter(
            np.full_like(d, i + 1) + jitter,
            d,
            alpha=0.4,
            s=18,
            color=c,
            edgecolors="none",
            zorder=3,
        )
    ax.set_xticks(list(range(1, len(datasets) + 1)))
    ax.set_xticklabels(labels)


def plot_v1v2_dashboard(groups, out):
    v1_key = v2_key = None
    for label, runs in groups.items():
        if runs[0]["total_miners"] == 100 and runs[0]["num_shards"] == 1:
            v1_key = label
        if runs[0]["total_miners"] == 100 and runs[0]["num_shards"] == 5:
            v2_key = label
    if not v1_key or not v2_key:
        return

    v1 = metrics(groups[v1_key])
    v2 = metrics(groups[v2_key])
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    c_v1 = "#404040"
    c_v2 = "#DC2626"

    ax = axes[0, 0]
    box_strip(
        ax, [v1["lats"], v2["lats"]], [c_v1, c_v2], ["V1\n(Single)", "V2\n(5 shards)"]
    )
    ax.set_ylabel("Cycle Latency (ms)")
    ax.set_title("(a) Cycle Latency")
    r = np.nanmean(v2["lats"]) / np.nanmean(v1["lats"])
    ax.annotate(
        f"V2/V1 = {r:.1f}×",
        xy=(1.5, max(np.nanmean(v1["lats"]), np.nanmean(v2["lats"])) * 1.15),
        fontsize=10,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="gray"),
    )

    ax = axes[0, 1]
    box_strip(
        ax, [v1["tps"], v2["tps"]], [c_v1, c_v2], ["V1\n(Single)", "V2\n(5 shards)"]
    )
    ax.set_ylabel("Throughput (tx/s)")
    ax.set_title("(b) Throughput")

    ax = axes[1, 0]
    box_strip(
        ax, [v1["hpt"], v2["hpt"]], [c_v1, c_v2], ["V1\n(Single)", "V2\n(5 shards)"]
    )
    ax.set_ylabel("Hashes/tx")
    ax.set_title("(c) Energy Efficiency")
    r = np.nanmean(v1["hpt"]) / np.nanmean(v2["hpt"])
    ax.annotate(
        f"V2 is {r:.1f}× more efficient",
        xy=(1.5, max(np.nanmean(v1["hpt"]), np.nanmean(v2["hpt"])) * 1.15),
        fontsize=10,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="gray"),
    )

    ax = axes[1, 1]
    pct = v2["p2pct"]
    if len(pct) > 0:
        ax.hist(pct, bins=15, color=PHASE2_COL, alpha=0.6, edgecolor="white", lw=0.8)
        ax.axvline(
            np.nanmean(pct),
            color="black",
            ls="--",
            lw=1.2,
            label=f"Mean = {np.nanmean(pct):.1f}%",
        )
        ax.set_title(f"(d) Controller Overhead (mean={np.nanmean(pct):.1f}%)")
        ax.legend()
    ax.set_xlabel("Phase 2 (% of Cycle)")
    ax.set_ylabel("Count")

    fig.suptitle(
        "PoW++ V1 vs V2 — 100 Miners, 5 Shards", fontsize=14, fontweight="bold", y=1.01
    )
    fig.tight_layout()
    fig.savefig(os.path.join(out, "v1_vs_v2_dashboard.png"))
    plt.close(fig)


def write_summary(groups, miners, shards, tps_grid, hpt_grid, lat_grid, out):
    lines = []

    def p(s):
        lines.append(s)
        print(s)

    p("=" * 76)
    p("  SHARDED PoW++ SIMULATION — 2D GRID SUMMARY")
    p("=" * 76)

    for label in sorted(groups.keys()):
        runs = groups[label]
        m = metrics(runs)
        n = len(runs)
        p(f"\n  {label} ({n} runs):")
        p(f'    Miners={m["total_miners"]}  Shards={m["num_shards"]}')
        p(
            f'    Latency:    {np.nanmean(m["lats"]):8.1f} ± {np.nanstd(m["lats"]):.1f} ms'
        )
        p(
            f'    Throughput: {np.nanmean(m["tps"]):8.0f} ± {np.nanstd(m["tps"]):.0f} tx/s'
        )
        p(f'    Hashes/tx:  {np.nanmean(m["hpt"]):8.0f} ± {np.nanstd(m["hpt"]):.0f}')
        if len(m["p2pct"]) > 0:
            p(f'    Phase2:     {np.nanmean(m["p2pct"]):5.1f}%')

    v1_col = shards.index(1) if 1 in shards else None
    if v1_col is not None:
        p("\n" + "-" * 76)
        p("  THROUGHPUT CROSSOVER: V2/V1 ratio")
        p("-" * 76)
        header = f'  {"Miners":>8}'
        for s in shards:
            if s == 1:
                continue
            header += f" {s:>6}s"
        p(header)
        for mi, mc in enumerate(miners):
            row = f"  {mc:>8}"
            for si, s in enumerate(shards):
                if s == 1:
                    continue
                v1t = tps_grid[mi, v1_col]
                v2t = tps_grid[mi, si]
                if np.isfinite(v1t) and np.isfinite(v2t) and v1t > 0:
                    ratio = v2t / v1t
                    marker = " *" if ratio > 1 else ""
                    row += f" {ratio:>5.2f}{marker}"
                else:
                    row += f'   {"n/a":>4}'
            p(row)
        p("  (* = V2 wins on throughput)")

        p("\n" + "-" * 76)
        p("  ENERGY EFFICIENCY: V1/V2 hashes/tx ratio")
        p("-" * 76)
        header = f'  {"Miners":>8}'
        for s in shards:
            if s == 1:
                continue
            header += f" {s:>6}s"
        p(header)
        for mi, mc in enumerate(miners):
            row = f"  {mc:>8}"
            for si, s in enumerate(shards):
                if s == 1:
                    continue
                v1h = hpt_grid[mi, v1_col]
                v2h = hpt_grid[mi, si]
                if np.isfinite(v1h) and np.isfinite(v2h) and v2h > 0:
                    row += f" {v1h/v2h:>6.1f}×"
                else:
                    row += f'   {"n/a":>5}'
            p(row)

    p("\n" + "=" * 76)
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    results_path = sys.argv[1] if len(sys.argv) > 1 else "../results/results.json"
    outdir = sys.argv[2] if len(sys.argv) > 2 else "../results"
    os.makedirs(outdir, exist_ok=True)

    data = load(results_path)
    groups = group_by_label(data)
    print(f"Loaded {len(data)} runs across {len(groups)} configurations.\n")

    miners, shards, lat, tps, hpt, p2 = build_grid(groups)
    print(f"Grid: {len(miners)} miner counts × {len(shards)} shard counts")
    print(f"Miners: {miners}")
    print(f"Shards: {shards}\n")

    plot_heatmaps(miners, shards, lat, tps, hpt, p2, outdir)
    plot_crossover(miners, shards, tps, hpt, outdir)
    plot_scaling_lines(miners, shards, lat, tps, hpt, outdir)
    plot_bottleneck(groups, outdir)
    plot_hash_breakdown(groups, outdir)
    plot_v1v2_dashboard(groups, outdir)
    write_summary(groups, miners, shards, tps, hpt, lat, outdir)

    print(f"\nAll plots saved to {outdir}/")


if __name__ == "__main__":
    main()
