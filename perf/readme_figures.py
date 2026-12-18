"""
README figures and numbers for the Gemma 4 recipes, computed from the benchmark runs.
/sadata/nikkothari/venvs/aiperf-toolbox/bin/python perf/readme_figures.py [26b] [31b] [--preview DIR]
  -> recipes/gemma-4-<model>/figures/{request-time,streams}[-dark].svg; README tables and numbers on stdout

Sweep cells (perf/bench.sh at 8-64 concurrency) give throughput and request time over the steady window: requests sent
while every session was in flight, up to one median request time before the window ends. The 20-minute cells give the
streaming numbers. Figures use Fira Sans from .cache/fonts when present (text is stored as outlines in the SVGs):
  for w in Regular Medium SemiBold; do curl -so .cache/fonts/FiraSans-$w.ttf \
    https://raw.githubusercontent.com/google/fonts/main/ofl/firasans/FiraSans-$w.ttf; done
"""

import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
CACHE = ROOT / ".cache/readme_figures.json"
CACHE_VERSION = 3
CONC = (8, 16, 24, 32, 48, 64)
FREEZE_MS = 100

LAYOUTS = {"vllm-8tp1": "8x TP=1", "vllm-2tp4": "2x TP=4", "vllm-dp8": "8x TP=1", "vllm-tp4dp2": "2x TP=4",
           "vllm-dp8-fp8": "8x TP=1", "vllm-tp4dp2-fp8": "2x TP=4"}
MODELS = {
    "26b": dict(
        out=ROOT / "recipes/gemma-4-26b/figures", sweep="gemma4-26b/dec16-long", long="gemma4-26b/dec16-long",
        vllm="vLLM 8x TP=1",
        tables=[("BF16", [("vLLM, 8x TP=1", "vllm-8tp1"), ("vLLM, 2x TP=4", "vllm-2tp4"), ("Dynamo", "4p-2tp2-skip")]),
                ("BF16 + MTP", [("vLLM, 8x TP=1", "vllm-8tp1-mtp"), ("vLLM, 2x TP=4", "vllm-2tp4-mtp"),
                                ("Dynamo", "4p-2tp2-mtp-skip")])],
        chart=[("BF16", "vllm-8tp1", "4p-2tp2-skip"), ("BF16 + MTP", "vllm-8tp1-mtp", "4p-2tp2-mtp-skip")],
        targets=[("BF16", ["vllm-8tp1", "vllm-2tp4"], "4p-2tp2-skip", 6.5)],
        stream=("vllm-8tp1", "4p-2tp2-skip"),
    ),
    "31b": dict(
        out=ROOT / "recipes/gemma-4-31b/figures", sweep="gemma4-31b/dec16-long", long="gemma4-31b/dec16-long",
        vllm="vLLM 2x TP=4",
        tables=[("BF16", [("vLLM, 8x TP=1", "vllm-dp8"), ("vLLM, 2x TP=4", "vllm-tp4dp2"), ("Dynamo", "4p-tp4-skip")]),
                ("FP8", [("vLLM, 8x TP=1", "vllm-dp8-fp8"), ("vLLM, 2x TP=4", "vllm-tp4dp2-fp8"),
                         ("Dynamo", "4p-tp4-fp8-skip")]),
                ("BF16 + MTP", [("vLLM, 8x TP=1", "vllm-dp8-mtp"), ("vLLM, 2x TP=4", "vllm-tp4dp2-mtp"),
                                ("Dynamo, 4P + D TP=4", "4p-tp4-mtp-skip"), ("Dynamo, 6P + D TP=2", "6p-tp2-mtp-skip")]),
                ("FP8 + MTP", [("vLLM, 8x TP=1", "vllm-dp8-mtp-fp8"), ("vLLM, 2x TP=4", "vllm-tp4dp2-mtp-fp8"),
                               ("Dynamo, 4P + D TP=4", "4p-tp4-mtp-fp8-skip"),
                               ("Dynamo, 6P + D TP=2", "6p-tp2-mtp-fp8-skip")])],
        chart=[("BF16", "vllm-tp4dp2", "4p-tp4-skip"), ("FP8", "vllm-tp4dp2-fp8", "4p-tp4-fp8-skip")],
        targets=[("BF16", ["vllm-tp4dp2", "vllm-dp8"], "4p-tp4-skip", 10),
                 ("FP8", ["vllm-tp4dp2-fp8", "vllm-dp8-fp8"], "4p-tp4-fp8-skip", 10)],
        stream=("vllm-tp4dp2", "4p-tp4-skip"),
    ),
}
STREAM_CONC = (64, 32)

THEMES = {
    "light": dict(fg="#24292F", muted="#6E7781", grid="#EAEEF2", axis="#D0D7DE", halo="#FFFFFF", alert="#E5534B",
                  dynamo="#76B900", dynamo_text="#4F8A00", vllm="#8C96A3", vllm_text="#57606A", fill=0.10),
    "dark": dict(fg="#E6EDF3", muted="#8B949E", grid="#21262D", axis="#30363D", halo="#0D1117", alert="#F47067",
                 dynamo="#7FC31C", dynamo_text="#93D13A", vllm="#768390", vllm_text="#ADBAC7", fill=0.14),
}

for font in (ROOT / ".cache/fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(font))
plt.rcParams.update({
    "font.family": ["Fira Sans", "Liberation Sans"],
    "svg.fonttype": "path",
    "svg.hashsalt": "serve-ops",
    "axes.facecolor": "none",
})


# ---------- data ----------

def pct(values, p):
    values = sorted(values)
    k = p * (len(values) - 1)
    i = int(k)
    return values[i] + (values[min(i + 1, len(values) - 1)] - values[i]) * (k - i)


def window_requests(cell):
    win = json.load(open(cell / ("steady.json" if (cell / "steady.json").exists() else "long.json")))
    reqs = []
    for line in open(cell / "profile_export.jsonl"):
        r = json.loads(line)
        m = r["metrics"]
        if r["metadata"]["benchmark_phase"] == "profiling" and "request_latency" in m:
            reqs.append((r["metadata"]["request_start_ns"] / 1e9, m["request_latency"]["value"] / 1e3,
                         m["time_to_first_token"]["value"] / 1e3, m["inter_chunk_latency"]["value"]))
    median = statistics.median(r[1] for r in reqs)
    return win, [r for r in reqs if win["window_start"] <= r[0] < win["window_end"] - median]


def summarize(cell):
    win, reqs = window_requests(cell)
    latency = [r[1] for r in reqs]
    frozen = [sum(g > FREEZE_MS for g in r[3]) for r in reqs]
    typical = min(reqs, key=lambda r: abs(r[1] - statistics.median(latency)))
    return dict(
        tok=win.get("output_tok_s") or win.get("window_tok_s"), requests=len(reqs),
        lat50=pct(latency, 0.5), ttft50=pct([r[2] for r in reqs], 0.5),
        froze=sum(f > 0 for f in frozen), freezes=statistics.mean(frozen),
        longest50=pct([max(r[3]) for r in reqs], 0.5),
        typical=dict(latency=typical[1], ttft=typical[2], gaps=typical[3]),
    )


def load(model):
    cache = json.load(open(CACHE)) if CACHE.exists() else {}
    runs = {run for _, v, d in model["chart"] for run in (v, d)}
    runs |= {run for _, vs, d, _ in model["targets"] for run in [*vs, d]}
    runs |= {run for _, rows in model["tables"] for _, run in rows}
    cells = [f"{model['sweep']}/{run}/c{c}" for run in sorted(runs) for c in CONC]
    cells += [f"{model['long']}/{run}/c{c}" for run in model["stream"] for c in STREAM_CONC]
    stats = {}
    for cell in cells:
        path = RUNS / cell
        stamp = [(path / "profile_export.jsonl").stat().st_mtime, CACHE_VERSION]
        if cache.get(cell, {}).get("stamp") != stamp:
            print(f"reading {cell}", file=sys.stderr)
            cache[cell] = dict(summarize(path), stamp=stamp)
        stats[cell] = cache[cell]
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    json.dump(cache, open(CACHE, "w"))
    return stats


# ---------- numbers for the README ----------

def throughput_tables(model, stats):
    """Output tok/s tables; percentages against the first row. Bold: the column's best, on its percentage if Dynamo."""
    signed = lambda x: "0%" if round(x * 100) == 0 else f"{x:+.0%}".replace("-", "−")
    for precision, rows in model["tables"]:
        tok = {label: [stats[f"{model['sweep']}/{run}/c{c}"]["tok"] for c in CONC] for label, run in rows}
        base = tok[rows[0][0]]
        cells = []
        for k, (label, _) in enumerate(rows):
            out = []
            for i, v in enumerate(tok[label]):
                best = v == max(tok[lab][i] for lab, _ in rows)
                num, rel = f"{v:,.0f}", signed(v / base[i] - 1)
                if k == 0:
                    out.append(f"**{num}**" if best else num)
                elif label.startswith("Dynamo"):
                    out.append(f"{num} **({rel})**" if best else f"{num} ({rel})")
                else:
                    out.append(f"**{num}** ({rel})" if best else f"{num} ({rel})")
            cells.append([label] + out)
        head = ["Concurrency"] + [str(c) for c in CONC]
        widths = [max(len(r[j]) for r in [head] + cells) for j in range(len(head))]
        line = lambda r: "| " + " | ".join(x.ljust(w) for x, w in zip(r, widths)) + " |"
        print(f"\n**{precision}**\n\n" + line(head) + "\n| " + " | ".join("-" * w for w in widths) + " |")
        for r in cells:
            print(line(r))


def report(model, stats):
    sweep = lambda run, c: stats[f"{model['sweep']}/{run}/c{c}"]
    long = lambda run, c: stats[f"{model['long']}/{run}/c{c}"]

    for precision, vllm_runs, dyn, target in model["targets"]:
        v = max((sweep(r, c)["tok"], LAYOUTS[r], c) for r in vllm_runs for c in CONC if sweep(r, c)["lat50"] <= target)
        d = max((sweep(dyn, c)["tok"], c) for c in CONC if sweep(dyn, c)["lat50"] <= target)
        print(f"target {precision} <= {target} s: | {v[0]:,.0f} ({v[1]}, concurrency {v[2]}) | {d[0]:,.0f} "
              f"(concurrency {d[1]}) | **{d[0] / v[0]:.1f}x** |")

    for precision, v, d in model["chart"]:
        lv, ld = [sweep(v, c)["lat50"] for c in CONC], [sweep(d, c)["lat50"] for c in CONC]
        print(f"request time {precision}: vLLM {lv[0]:.1f} -> {lv[-1]:.1f} s (+{lv[-1] / lv[0] - 1:.0%}), "
              f"Dynamo {ld[0]:.1f} -> {ld[-1]:.1f} s (+{ld[-1] / ld[0] - 1:.0%}), at 64 {ld[-1] / lv[-1] - 1:+.0%}")
        print(f"first token {precision}: vLLM " + "/".join(f"{sweep(v, c)['ttft50']:.2f}" for c in CONC)
              + "; Dynamo " + "/".join(f"{sweep(d, c)['ttft50']:.2f}" for c in CONC))

    v, d = model["stream"]
    for c in STREAM_CONC:
        sv, sd = long(v, c), long(d, c)
        print(f"streams c{c}: vLLM froze {sv['froze']:,}/{sv['requests']:,}, {sv['freezes']:.1f} per request, "
              f"longest {sv['longest50']:.0f} ms | Dynamo froze {sd['froze']:,}/{sd['requests']:,}, "
              f"{sd['freezes']:.3f} per request, longest {sd['longest50']:.0f} ms")
    for run in (v, d):
        t = long(run, STREAM_CONC[0])["typical"]
        print(f"typical stream {run}: first token {t['ttft']:.2f} s, done {t['latency']:.2f} s, "
              f"{sum(g > FREEZE_MS for g in t['gaps'])} freezes")


# ---------- figures ----------

def smooth(xs, ys, n=200):
    f = PchipInterpolator(xs, ys)
    grid = [xs[0] + (xs[-1] - xs[0]) * i / (n - 1) for i in range(n)]
    return grid, [float(f(x)) for x in grid]


def request_time_figure(model, stats, th):
    fig = plt.figure(figsize=(11.6, 4.1))
    gs = fig.add_gridspec(1, len(model["chart"]), left=0.045, right=0.985, top=0.9, bottom=0.15, wspace=0.12)
    for i, (precision, vrun, drun) in enumerate(model["chart"]):
        ax = fig.add_subplot(gs[i])
        lines = [(model["vllm"], [stats[f"{model['sweep']}/{vrun}/c{c}"]["lat50"] for c in CONC], th["vllm"],
                  th["vllm_text"], 2.4, 2),
                 ("Dynamo", [stats[f"{model['sweep']}/{drun}/c{c}"]["lat50"] for c in CONC], th["dynamo"],
                  th["dynamo_text"], 3.4, 3)]
        (_, yv, *_), (_, yd, *_) = lines
        gx, gv = smooth(CONC, yv)
        _, gd = smooth(CONC, yd)
        ax.fill_between(gx, gd, gv, where=[a > b for a, b in zip(gv, gd)], interpolate=True, color=th["dynamo"],
                        alpha=th["fill"], lw=0, zorder=1)
        for label, ys, color, text, lw, z in lines:
            ax.plot(*smooth(CONC, ys), color=color, lw=lw, solid_capstyle="round", zorder=z)
            ax.scatter(CONC, ys, s=26 if z == 3 else 18, color=color, edgecolor=th["halo"], linewidth=1.3, zorder=z + 1)
        top = max(yv + yd) * 1.18
        for label, ys, color, text, lw, z in lines:
            other = yd[-1] if z == 2 else yv[-1]
            nudge = top * 0.045 * (1 if ys[-1] >= other else -1) if abs(ys[-1] - other) < top * 0.09 else 0
            ax.text(65.5, ys[-1] + nudge, label, color=text, fontsize=11.5, fontweight="semibold", va="bottom")
            ax.text(65.5, ys[-1] + nudge, f"{ys[-1]:.1f} s", color=text, fontsize=11, va="top")

        ax.set_xlim(5, 80)
        ax.set_ylim(0, top)
        ax.set_xticks(CONC)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10], integer=True))
        ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0f} s")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(th["axis"])
        ax.spines["bottom"].set_bounds(CONC[0], CONC[-1])
        ax.tick_params(colors=th["muted"], labelsize=10.5, length=0, pad=7)
        ax.grid(axis="y", color=th["grid"], lw=1)
        ax.set_axisbelow(True)
        ax.text(0, 1.02, precision, transform=ax.transAxes, fontsize=12.5, fontweight="semibold", color=th["fg"])
        ax.set_xlabel("concurrent requests", fontsize=10.5, color=th["muted"], labelpad=8)
    return fig


def streams_figure(model, stats, th, c=STREAM_CONC[0]):
    vrun, drun = model["stream"]
    rows = [(model["vllm"], stats[f"{model['long']}/{vrun}/c{c}"]["typical"], th["vllm"], th["vllm_text"]),
            ("Dynamo", stats[f"{model['long']}/{drun}/c{c}"]["typical"], th["dynamo"], th["dynamo_text"])]
    end = max(t["latency"] for _, t, _, _ in rows)
    fig = plt.figure(figsize=(11.6, 3.0))
    ax = fig.add_axes([0.13, 0.21, 0.80, 0.60])
    legend = [(Line2D([], [], color=th["vllm"], lw=9, solid_capstyle="butt"), "vLLM: answer streaming"),
              (Line2D([], [], color=th["dynamo"], lw=9, solid_capstyle="butt"), "Dynamo: answer streaming"),
              (Line2D([], [], color=th["alert"], lw=2), f"frozen: no new token for over {FREEZE_MS} ms"),
              (Line2D([], [], color=th["axis"], lw=1.4, ls=(0, (1, 2.5))), "waiting for the first token")]
    fig.legend(*zip(*legend), loc="upper left", bbox_to_anchor=(0.005, 0.99), ncol=4, frameon=False, fontsize=10.5,
               labelcolor=th["fg"], handlelength=2.2, columnspacing=1.6)
    for k, (label, t, color, text) in enumerate(rows):
        y = 1 - k
        times = [t["ttft"]]
        for g in t["gaps"]:
            times.append(times[-1] + g / 1e3)
        runs, start = [], times[0]
        for a, b in zip(times, times[1:]):
            if (b - a) * 1e3 > FREEZE_MS:
                runs.append((start, a))
                ax.plot([a, b], [y, y], color=th["alert"], lw=1.6, solid_capstyle="butt", zorder=3)
                start = b
        runs.append((start, times[-1]))
        ax.hlines([y] * len(runs), [a for a, _ in runs], [b for _, b in runs], color=color, lw=13, zorder=2)
        ax.plot([0, times[0]], [y, y], color=th["axis"], lw=1.2, ls=(0, (1, 2.5)), zorder=1)
        freezes = len(runs) - 1
        ax.text(-0.012, y, label, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=12,
                fontweight="semibold", color=text)
        ax.text(times[-1] + end * 0.012, y, f"done at {times[-1]:.1f} s", va="center", fontsize=11, color=text)
        note = f"{freezes} freezes" if freezes else "no freezes"
        ax.text(times[0], y + 0.27, note, fontsize=10, color=th["alert"] if freezes else th["dynamo_text"],
                va="bottom")
    ax.set_xlim(0, end * 1.13)
    ax.set_ylim(-0.55, 1.6)
    step = 2 if end > 8 else 1
    ax.set_xticks(range(0, int(end) + 1, step))
    ax.set_yticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(th["axis"])
    ax.spines["bottom"].set_bounds(0, end)
    ax.tick_params(colors=th["muted"], labelsize=10.5, length=0, pad=6)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0f} s")
    ax.set_xlabel("time since the request was sent", fontsize=10.5, color=th["muted"], labelpad=6)
    return fig


def save(fig, out, name, theme, preview):
    out.mkdir(parents=True, exist_ok=True)
    suffix = "" if theme == "light" else "-dark"
    fig.savefig(out / f"{name}{suffix}.svg", transparent=True, metadata={"Date": None})
    if preview:
        preview.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview / f"{out.parent.name}-{name}{suffix}.png", dpi=110,
                    facecolor="#FFFFFF" if theme == "light" else "#0D1117")
    plt.close(fig)


def main():
    args = sys.argv[1:]
    preview = Path(args[args.index("--preview") + 1]) if "--preview" in args else None
    for name in [a for a in args if a in MODELS] or list(MODELS):
        model = MODELS[name]
        stats = load(model)
        print(f"\n######## {name}")
        throughput_tables(model, stats)
        report(model, stats)
        for theme, th in THEMES.items():
            save(request_time_figure(model, stats, th), model["out"], "request-time", theme, preview)
            save(streams_figure(model, stats, th), model["out"], "streams", theme, preview)


if __name__ == "__main__":
    main()
