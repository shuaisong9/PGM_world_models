""" Three controller comparisons. Latent RSSM: rssm_long (real game) and the short rssm (dream); pixel RSSM: pixel_init
(real game) and pixel_scratch (dream), see FIXED. Every other model type: its best version (highest mean on the 100 test tracks).

  1. real-game controllers, state-space memories:    original vs latent RSSM vs pixel RSSM vs KVAE
  2. dream-trained vs real-trained, same memories:   original, latent RSSM, pixel RSSM, KVAE
  3. real-game controllers, memories in the original structure: MDN-LSTM (original), Diffusion-LSTM, ensemble MDN-LSTM, MDN-SSM

Reads  eval_results/controller_test_<name>.csv   (seed, return; written by eval_controllers.py)
Writes eval_results/comparisons/fig_comp{1,2,3}_*.png, comp{1,2,3}_*.csv (means, CIs) and *_tests.csv (paired tests)

    python -m analysis.analysis_figures

Statistics: 95% CI of the mean by bootstrap (10 000 resamples); pairs of controllers by a two-sided sign-flip
permutation test on the per-track differences (same 100 tracks), Holm-corrected within each comparison.
"""
import csv
import glob
import itertools
import os
import re
from os.path import basename, join

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.best_runs import family

IN = "eval_results"
OUT = join(IN, "comparisons")
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(0)
REAL, DREAM = "#257de0", "#ef6c2f"           # trained in the real game / in the dream
INDREAM = "#1f9e4a"                          # the dream controller's score inside its own dream (J_hat)


def dream_score(name):
    """J_hat saved with a dream controller: its mean return on 100 fixed dream starts at the best evaluation."""
    try:
        import torch
        f = sorted(glob.glob(join("exp_dir*", f"ctrl_{name}", "best.tar")))
        return float(torch.load(f[0], map_location="cpu", weights_only=False)["dream_return"]) if f else None
    except Exception as e:
        print(f"no dream score for {name}: {e}")
        return None
TEXT, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e6"

NICE = {"original": "original (MDN-RNN)", "rssm": "latent RSSM", "pixel_rssm": "pixel RSSM", "kvae_joint_k8_long": "KVAE",
        "lstm_mdrnn": "LSTM-MDN", "lstm_diffusion": "LSTM-diffusion", "ssm_mdrnn": "SSM-MDN", "ssm_diffusion": "SSM-diffusion",
        "ensemble5_lstm_mdrnn": "ensemble LSTM-MDN", "ensemble5_lstm_diffusion": "ensemble LSTM-diffusion",
        "ensemble5_ssm_mdrnn": "ensemble SSM-MDN", "ensemble5_ssm_diffusion": "ensemble SSM-diffusion"}
COMP1 = ["original", "rssm", "pixel_rssm", "kvae_joint_k8_long"]
COMP1_LABELS = {"original": "original MDN-LSTM", "rssm": "latent RSSM", "pixel_rssm": "RSSM", "kvae_joint_k8_long": "KVAE"}
COMP3 = ["original", "lstm_diffusion", "ensemble5_lstm_mdrnn", "ssm_mdrnn"]
COMP3_LABELS = {"original": "MDN-LSTM", "lstm_diffusion": "Diffusion-LSTM", "ensemble5_lstm_mdrnn": "ensemble MDN-LSTM",
                "ssm_mdrnn": "MDN-SSM"}


# ---------------------------------------------------------------- data
def read_all():
    runs = {}
    for p in glob.glob(join(IN, "controller_test_*.csv")):
        name = re.sub(r"^controller_test_|\.csv$", "", basename(p))
        with open(p) as f:
            r = {int(row["seed"]): float(row["return"]) for row in csv.DictReader(f)}
        if len(r) >= 10:
            runs[name] = r
    return runs


def best(runs, names):
    """best run among names: highest mean; ties (same mean to the nearest point) -> no-cap rerun, then longer memory."""
    return max(names, key=lambda n: (round(float(np.mean(list(runs[n].values())))), n.endswith("_nocap"), "_long" in n))


# fixed choices (memory family, trained in the dream?) -> run; every other model type uses its best version
FIXED = {("pixel_rssm", False): "pixel_init",              # pixel RSSM, real game
         ("rssm", False): "rssm_long",                     # latent RSSM, real game
         ("pixel_rssm", True): "pixel_scratch_dream_nocap",  # pixel RSSM, dream
         ("rssm", True): "rssm_dream_nocap"}               # latent RSSM (short), dream


def pick(runs, memory, dream):
    fixed = FIXED.get((memory, dream))
    if fixed:
        if fixed in runs:
            return fixed
        print(f"warning: {fixed} has no test file, using the best {memory} {'dream' if dream else 'real'} run instead")
    names = [n for n in runs if family(n)[0] == memory and (family(n)[1] != "real") == dream]
    return best(runs, names) if names else None


# ---------------------------------------------------------------- statistics
def boot_ci(x, n=10000):
    m = RNG.choice(x, size=(n, len(x))).mean(1)
    return np.percentile(m, [2.5, 97.5])


def paired(a, b, n=20000):
    seeds = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in seeds])
    obs = abs(d.mean())
    flips = RNG.choice([-1.0, 1.0], size=(n, len(d)))
    p = (1 + np.sum(np.abs((flips * d).mean(1)) >= obs - 1e-12)) / (n + 1)
    return d.mean(), p, len(d)


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def summarise(runs, items):
    """items: list of (label, run name, condition). Returns rows sorted as given."""
    rows = []
    for label, name, cond in items:
        x = np.array(list(runs[name].values()))
        lo, hi = boot_ci(x)
        rows.append(dict(model=label, run=name, trained_in=cond, n=len(x), mean=x.mean(), ci_low=lo, ci_high=hi,
                         median=np.median(x), solved=np.mean(x >= 900)))
    return rows


def tests(runs, pairs):
    """pairs: list of (label a, run a, label b, run b)."""
    raw = [(la, lb) + paired(runs[a], runs[b]) for la, a, lb, b in pairs]
    if not raw:
        return []
    adj = holm(np.array([r[3] for r in raw]))
    return [dict(a=la, b=lb, diff=d, p=p, p_holm=ph, n_tracks=n) for (la, lb, d, p, n), ph in zip(raw, adj)]


def write(rows, path):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def show_tests(title, ts):
    print(f"\n{title} (paired permutation test, Holm-corrected within this comparison)")
    for t in sorted(ts, key=lambda t: -abs(t["diff"])):
        print(f"  {t['a']:<26} - {t['b']:<26} = {t['diff']:+7.1f}   p_holm = {t['p_holm']:.4f} {stars(t['p_holm'])}")


# ---------------------------------------------------------------- plotting
def axes_style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(axis="x", colors=MUTED, length=0)
    ax.tick_params(axis="y", labelcolor=TEXT, length=0)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.axvline(900, ls=":", color="#555555", lw=1)
    ax.axvline(-100, ls=":", color="#bbbbbb", lw=1)


def better_arrow(ax, x0=1.01, x1=1.16):
    """small 'better ->' arrow under the right end of the x-axis (higher return is better)"""
    ax.annotate("better", xy=(x1, -0.075), xytext=(x0, -0.075), xycoords="axes fraction", ha="left", va="center",
                fontsize=11, color="#d62728", annotation_clip=False,
                arrowprops=dict(arrowstyle="-|>", color="#d62728", lw=1.6, shrinkA=2, shrinkB=0))


def strip(ax, y, x, color, hollow=False):
    jit = RNG.uniform(-0.18, 0.18, len(x))
    ax.scatter(x, y + jit, s=10, color=color, alpha=0.3, lw=0, zorder=2)
    lo, hi = boot_ci(x)
    ax.plot([lo, hi], [y, y], color=color, lw=3, solid_capstyle="round", zorder=3)
    ax.scatter([x.mean()], [y], s=70, zorder=4, color="white" if hollow else color, edgecolor=color if hollow else "white",
               linewidth=2 if hollow else 1.5)


def fig_ranked(runs, rows, path, title, hollow_if=lambda r: False, show_run=True,
               xlabel="return in the real game (100 tracks; dots = tracks, marker = mean, bar = 95% CI)"):
    rows = sorted(rows, key=lambda r: -r["mean"])
    fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(rows) + 1.3))
    for i, r in enumerate(rows):
        strip(ax, i, np.array(list(runs[r["run"]].values())), REAL, hollow_if(r))
        ax.text(1.01, i, f"{r['mean']:.0f}", transform=ax.get_yaxis_transform(), va="center", fontsize=13, color=TEXT)
    ax.set_yticks(range(len(rows)), [f"{r['model']}\n" if show_run else r["model"].replace("ensemble ", "ensemble\n") for r in rows], fontsize=13, color=TEXT)
    for i, r in enumerate(rows):
        if show_run:
            ax.text(-0.01, i + 0.22, r["run"], transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.5, color=MUTED)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    axes_style(ax)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=12)
    ax.tick_params(axis="x", labelsize=12)
    better_arrow(ax)
    if title:
        fig.suptitle(title, fontsize=14, color=TEXT)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


# ---------------------------------------------------------------- main
runs = read_all()
print(f"{len(runs)} tested controllers in {IN}/")

# 1. real-game controllers, original vs state-space memories
items = [(COMP1_LABELS[m], pick(runs, m, False), "real") for m in COMP1]
missing = [m for (m, (_, r, _)) in zip(COMP1, items) if r is None]
items = [it for it in items if it[1]]
rows1 = summarise(runs, items)
t1 = tests(runs, [(a[0], a[1], b[0], b[1]) for a, b in itertools.combinations(items, 2)])
write(rows1, join(OUT, "comp1_state_space.csv")); write(t1, join(OUT, "comp1_state_space_tests.csv"))
fig_ranked(runs, rows1, join(OUT, "fig_comp1_state_space.png"), None, show_run=False,
           xlabel="Return in the real CarRacing game")
print("\n1. real game, state-space memories" + (f"  (no test file for: {missing})" if missing else ""))
for r in sorted(rows1, key=lambda r: -r["mean"]):
    print(f"  {r['model']:<22} {r['run']:<32} {r['mean']:7.1f}  [{r['ci_low']:.0f}, {r['ci_high']:.0f}]  solved {r['solved']:.0%}")
show_tests("1. pairs", t1)

# 2. dream vs real, per memory
rows2, pairs2 = [], []
for m in COMP1:
    r_real, r_dream = pick(runs, m, False), pick(runs, m, True)
    if r_real and r_dream:
        rows2 += summarise(runs, [(COMP1_LABELS[m], r_real, "real"), (COMP1_LABELS[m], r_dream, "dream")])
        pairs2.append((COMP1_LABELS[m] + " real", r_real, COMP1_LABELS[m] + " dream", r_dream))
t2 = tests(runs, pairs2)
write(rows2, join(OUT, "comp2_dream_vs_real.csv")); write(t2, join(OUT, "comp2_dream_vs_real_tests.csv"))
def e9_metric(run, key="open_loop_h43"):
    """E9 prediction metric (pixel space) of the memory behind a controller run, or None."""
    f = join(IN, "exp9_rssm", "metrics.csv")
    if not os.path.exists(f):
        return None
    mem = re.sub(r"_dream.*$", "", run)
    with open(f) as fh:
        for row in csv.DictReader(fh):
            if row["model"] == mem and row.get(key):
                return float(row[key])
    return None


if rows2:
    mems = list(dict.fromkeys(r["model"] for r in rows2))
    fig, (axm, ax) = plt.subplots(1, 2, figsize=(12.5, 0.6 * len(mems) + 2.4), sharey=True,
                                  gridspec_kw={"width_ratios": [1.25, 4], "wspace": 0.34})
    for i, m in enumerate(mems):
        rr = {r["trained_in"]: r for r in rows2 if r["model"] == m}
        for cond, col, dy in (("real", REAL, -0.17), ("dream", DREAM, 0.17)):
            strip(ax, i + dy, np.array(list(runs[rr[cond]["run"]].values())), col)
        jh = dream_score(rr["dream"]["run"])
        if jh is not None:
            ax.plot([rr["dream"]["mean"], jh], [i + 0.17, i + 0.17], ls=":", color=INDREAM, lw=1.5, zorder=1)
            ax.scatter([jh], [i + 0.17], marker="D", s=60, color=INDREAM, edgecolor="white", linewidth=1, zorder=5)
            ax.text(jh + 18, i + 0.17, f"{jh:.0f}", ha="left", va="center", fontsize=11, color=INDREAM)
        t = next(t for t in t2 if t["a"].startswith(m + " "))
        # mean returns written next to their markers, like the in-dream score
        ax.text(rr["real"]["ci_high"] + 18, i - 0.17, f"{rr['real']['mean']:.0f}", ha="left", va="center", fontsize=11, color=REAL,
                fontweight="bold", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=6)
        ax.text(rr["dream"]["mean"], i + 0.17 - 0.16, f"{rr['dream']['mean']:.0f}", ha="center", va="bottom", fontsize=11,
                color=DREAM, fontweight="bold", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=6)

        # prediction quality of each controller's memory (E9, pixel space): filled = real-trained, hollow = dream-trained
        for cond, dy, hollow in (("real", -0.17, False), ("dream", 0.17, True)):
            v = e9_metric(rr[cond]["run"], "pred1_mse")
            if v is None:
                axm.text(0.5, i + dy, "n/a", transform=axm.get_yaxis_transform(), ha="center", va="center", fontsize=9, color=MUTED)
            else:
                col = REAL if cond == "real" else DREAM
                axm.scatter([v * 1e3], [i + dy], s=60, color="white" if hollow else col, edgecolor=col, linewidth=1.8, zorder=3)
                axm.text(v * 1e3 + 0.06, i + dy, f"{v * 1e3:.2f}", ha="left", va="center", fontsize=10, color=col,
                         fontweight="bold")
    ax.set_yticks(range(len(mems)), [m.replace("original ", "original\n") for m in mems], fontsize=13, color=TEXT)
    ax.tick_params(axis="y", labelleft=True, labelsize=13, labelcolor=TEXT)    # model names between the two panels
    axm.tick_params(axis="y", labelleft=False)
    for k in range(len(mems) - 1):                     # separators between models
        ax.axhline(k + 0.5, color="#c8c8c8", lw=0.8, zorder=0)
        axm.axhline(k + 0.5, color="#c8c8c8", lw=0.8, zorder=0)
    for sp in ("top", "right", "left"):
        axm.spines[sp].set_visible(False)
    axm.spines["bottom"].set_color("#999999")
    axm.grid(axis="x", color=GRID, lw=0.8); axm.set_axisbelow(True)
    axm.tick_params(axis="x", colors=MUTED, length=0, labelsize=11); axm.tick_params(axis="y", length=0, labelsize=13, labelcolor=TEXT)
    axm.set_title("Prediction error", fontsize=12, color=TEXT)
    xs = [c.get_offsets()[:, 0] for c in axm.collections if len(c.get_offsets())]
    if xs:
        axm.set_xlim(0, 1.15 * float(np.concatenate(xs).max()))
    axm.set_xlabel("pixel MSE ×10³,\n1 frame ahead", color=MUTED, fontsize=11)
    axm.annotate("better", xy=(0.12, -0.33), xytext=(0.55, -0.33), xycoords="axes fraction", ha="left", va="center",
                 fontsize=11, color="C4", annotation_clip=False,
                 arrowprops=dict(arrowstyle="-|>", color="C4", lw=1.6, shrinkA=2, shrinkB=0))
    ax.set_ylim(len(mems) - 0.4, -0.6)
    axes_style(ax)
    ax.scatter([], [], color=REAL, s=50, label="trained in the real game")
    ax.scatter([], [], color=DREAM, s=50, label="trained in the dream")
    ax.scatter([], [], color=INDREAM, marker="D", s=40, label="dream-trained, score inside its dream")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.34), ncol=3, frameon=False, fontsize=11)
    ax.set_xlabel("Return in the CarRacing game\n(blue, orange: real game, green: inside the dream)", color=MUTED, fontsize=12)
    ax.tick_params(axis="x", labelsize=12)
    better_arrow(ax, x0=0.93, x1=1.05)
    ax.set_title("Controller trained in the real game vs in its dream", loc="center", fontsize=14, color=TEXT)
    fig.subplots_adjust(left=0.03, right=0.9, top=0.88, bottom=0.27, wspace=0.34)
    fig.savefig(join(OUT, "fig_comp2_dream_vs_real.png"), dpi=160, bbox_inches="tight", pad_inches=0.08); plt.close(fig)
print("\n2. dream vs real")
for r in rows2:
    print(f"  {r['model']:<22} {r['trained_in']:<6} {r['run']:<32} {r['mean']:7.1f}  [{r['ci_low']:.0f}, {r['ci_high']:.0f}]")
show_tests("2. real - dream", t2)

# 3. real-game controllers, MDN / diffusion memories and ensembles
items = [(COMP3_LABELS[m], pick(runs, m, False), "real") for m in COMP3]
items = [it for it in items if it[1]]
rows3 = summarise(runs, items)
t3 = tests(runs, [(a[0], a[1], b[0], b[1]) for a, b in itertools.combinations(items, 2)])
write(rows3, join(OUT, "comp3_memories.csv")); write(t3, join(OUT, "comp3_memories_tests.csv"))
fig_ranked(runs, rows3, join(OUT, "fig_comp3_memories.png"),
           "Different memories in the original World Model structure",
           hollow_if=lambda r: r["model"].startswith("ensemble"), show_run=False, xlabel="Return in the real CarRacing game")
print("\n3. real game, memories in the original World Model structure")
for r in sorted(rows3, key=lambda r: -r["mean"]):
    print(f"  {r['model']:<26} {r['run']:<28} {r['mean']:7.1f}  [{r['ci_low']:.0f}, {r['ci_high']:.0f}]  solved {r['solved']:.0%}")
show_tests("3. pairs", t3)
print(f"\n   {sum(t['p_holm'] < 0.05 for t in t3)} of {len(t3)} pairs differ (all pairs in {OUT}/comp3_memories_tests.csv)")
print(f"\nfigures and tables in {OUT}/")