"""Compose the report figures from logs and raw renders (needs matplotlib; e.g. the `ece783` env).

Inputs : outputs/pour_rl_piperx_wrist/{teacher,dagger,asym_ppo}_history.json
         outputs/pour_rl_piperx_wrist/paper_evals/*.json      (scripts/paper_figs/paper_evals.py)
         outputs/paper_figs_raw/*.npz                           (scripts/paper_figs/render_frames.py)
         outputs/paper_figs_raw/real/*.png                      (scripts/paper_figs/extract_real_frames.py)
Outputs: Intro2Robo_Final_Report/figures/fig_{teaser,hardware,depth,training,robustness,real}.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import cm, colors  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "outputs" / "pour_rl_piperx_wrist"
RAW = ROOT / "outputs" / "paper_figs_raw"
FIG = ROOT / "Intro2Robo_Final_Report" / "figures"

COL_W, TEXT_W = 3.5, 7.16  # IEEEtran column / text width (in)
C_SUCC, C_POUR, C_SPILL = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
INVALID = (0.80, 0.80, 0.80)
DEPTH_LO, DEPTH_HI = 0.05, 0.70

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "savefig.dpi": 400,
})


def wilson(k: np.ndarray | float, n: int, z: float = 1.96):
    p = np.asarray(k, dtype=float) / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def depth_rgb(z_m: np.ndarray, valid: np.ndarray) -> np.ndarray:
    x = np.clip((z_m - DEPTH_LO) / (DEPTH_HI - DEPTH_LO), 0, 1)
    out = cm.viridis(x)[..., :3]
    out[~valid] = INVALID
    return out


def sensor_rgb(u16: np.ndarray) -> np.ndarray:
    return depth_rgb(u16.astype(np.float32) / 1e4, u16 > 0)


def ideal_rgb(z_m: np.ndarray) -> np.ndarray:
    return depth_rgb(z_m, (z_m >= 0.055) & (z_m <= 1.2))


def img_ax(ax, im):
    ax.imshow(im, interpolation="lanczos")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def depth_colorbar(fig, rect, orientation="horizontal"):
    cax = fig.add_axes(rect)
    sm = cm.ScalarMappable(norm=colors.Normalize(DEPTH_LO, DEPTH_HI), cmap="viridis")
    cb = fig.colorbar(sm, cax=cax, orientation=orientation)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=6.5, length=2, width=0.5)
    cb.set_ticks([0.1, 0.3, 0.5, 0.7])
    return cb


def label(ax, text, xy, xytext, color="white"):
    ax.annotate(text, xy=xy, xytext=xytext, color=color, fontsize=7, ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color=color, lw=0.6, shrinkA=0, shrinkB=1))


# ----------------------------------------------------------------------------- Fig. 1 teaser
def fig_teaser():
    d = np.load(RAW / "rollout.npz")
    keys = [0, 14, 24, 48]
    names = ["observe", "grasp", "lift and carry", "pour"]
    ext = d["ext"]
    H, W = ext.shape[1:3]
    y0, y1, x0, x1 = int(0.10 * H), int(0.90 * H), int(0.19 * W), int(0.83 * W)
    ext_ar = (x1 - x0) / (y1 - y0)
    wr_ar = 256 / 160
    left, right, gap = 0.19, 0.36, 0.04
    cw = (TEXT_W - left - right - 3 * gap) / 4
    hs = [cw / ext_ar, cw / wr_ar, cw / wr_ar]
    top, vgap = 0.17, 0.03
    fh = top + sum(hs) + 2 * vgap + 0.03
    fig = plt.figure(figsize=(TEXT_W, fh))
    rows = ["External view", "Wrist RGB", "Wrist depth"]
    ytop = fh - top
    for r in range(3):
        yb = ytop - hs[r]
        for c, k in enumerate(keys):
            ax = fig.add_axes([(left + c * (cw + gap)) / TEXT_W, yb / fh, cw / TEXT_W, hs[r] / fh])
            if r == 0:
                img_ax(ax, ext[k][y0:y1, x0:x1])
                ax.set_title(f"$t={k / 10:.1f}$ s, {names[c]}", pad=3, color=INK)
                if c == 0:
                    eh, ew = y1 - y0, x1 - x0
                    label(ax, "wrist camera", (0.45 * ew, 0.21 * eh), (0.70 * ew, 0.12 * eh))
                    label(ax, "tube", (0.27 * ew, 0.77 * eh), (0.11 * ew, 0.68 * eh))
                    label(ax, "rack", (0.41 * ew, 0.90 * eh), (0.54 * ew, 0.93 * eh))
                    label(ax, "dish", (0.75 * ew, 0.73 * eh), (0.88 * ew, 0.64 * eh))
            elif r == 1:
                img_ax(ax, d["rgb"][k])
            else:
                img_ax(ax, sensor_rgb(d["depth"][k]))
            if c == 0:
                ax.text(-0.02, 0.5, rows[r], transform=ax.transAxes, rotation=90, ha="right", va="center",
                        color=INK)
        ytop = yb - vgap
    # depth colorbar to the right of the depth row
    yb = ytop + vgap
    cb = depth_colorbar(fig, [(TEXT_W - right + 0.06) / TEXT_W, yb / fh + 0.02, 0.05 / TEXT_W, hs[2] / fh * 0.8],
                        orientation="vertical")
    cb.ax.set_title("m", fontsize=6.5, pad=2)
    fig.savefig(FIG / "fig_teaser.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------- Fig. 2 hardware
def fig_hardware():
    cu = np.load(RAW / "closeups.npz")
    su = np.load(RAW / "setup.npz")
    panels = [cu["closeup_t14_v1"][60:840, 40:820], cu["closeup_t20_v0"][40:820, 60:840], su["rack"][120:840, 90:810]]
    gap = 0.05
    w = (COL_W - 2 * gap) / 3
    fh = w + 0.02
    fig = plt.figure(figsize=(COL_W, fh))
    axs = [fig.add_axes([(i * (w + gap)) / COL_W, 0.02 / fh, w / COL_W, w / fh]) for i in range(3)]
    for ax, im, tag in zip(axs, panels, "abc"):
        img_ax(ax, im)
        ax.text(0.04, 0.96, f"({tag})", transform=ax.transAxes, color="white", ha="left", va="top", fontsize=7.5)
    h0 = panels[0].shape[0]
    label(axs[0], "camera", (0.38 * h0, 0.12 * h0), (0.80 * h0, 0.12 * h0))
    label(axs[0], "dish", (0.78 * h0, 0.24 * h0), (0.86 * h0, 0.40 * h0))
    fig.savefig(FIG / "fig_hardware.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------- Fig. 4 depth
def fig_depth():
    d = np.load(RAW / "dr_views.npz")
    e = 3
    rows = [
        [d["rgb0"][e], ideal_rgb(d["ideal0"][e]), sensor_rgb(d["depth0"][e])],
        [d["rgb1"][e], ideal_rgb(d["ideal1"][e]), sensor_rgb(d["depth1"][e])],
        [d["rgb0"][1], d["rgb0"][2], d["rgb0"][4]],
    ]
    gap, left = 0.03, 0.20
    w = (COL_W - left - 2 * gap) / 3
    h = w / 1.6
    head, cbh, vgap, sep = 0.14, 0.46, 0.03, 0.19
    fh = head + 3 * h + 2 * vgap + sep + cbh
    fig = plt.figure(figsize=(COL_W, fh))
    heads = ["Wrist RGB", "Rendered depth", "Simulated sensor depth"]
    ytop = fh - head
    for r, row in enumerate(rows):
        if r == 2:
            ytop -= sep - vgap
        yb = ytop - h
        for c, im in enumerate(row):
            ax = fig.add_axes([(left + c * (w + gap)) / COL_W, yb / fh, w / COL_W, h / fh])
            img_ax(ax, im)
            if r == 0:
                ax.set_title(heads[c], pad=2.5, color=INK)
        ax0 = fig.axes[-3]
        rl = ["$t=0$", "pre-grasp", ""][r]
        if rl:
            ax0.text(-0.06, 0.5, rl, transform=ax0.transAxes, rotation=90, ha="right", va="center", color=INK)
        if r == 2:
            ax0.text(-0.06, 0.5, "$t=0$", transform=ax0.transAxes, rotation=90, ha="right", va="center", color=INK)
            fig.text(0.5 * (left + COL_W) / COL_W, (yb + h + 0.025) / fh, "Appearance randomization (three other scenes)",
                     ha="center", va="bottom", color=INK)
        ytop = yb - vgap
    cb = depth_colorbar(fig, [(left + 0.15) / COL_W, 0.32 / fh, (COL_W - left - 1.15) / COL_W, 0.055 / fh])
    cb.set_label("depth (m)", fontsize=6.5, labelpad=1)
    fig.legend(handles=[Patch(facecolor=INVALID, edgecolor="none", label="invalid")], loc="center right",
               bbox_to_anchor=(0.99, 0.3475 / fh), frameon=False, handlelength=1.0, handleheight=0.8, fontsize=6.5)
    fig.savefig(FIG / "fig_depth.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------- Fig. 5 training
def _style(ax, ylabel=None):
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel)


def _curves(ax, x, s, p, sp, n=24, band=True):
    if band:
        lo, hi = wilson(np.round(np.asarray(s) * n), n)
        ax.fill_between(x, lo, hi, color=C_SUCC, alpha=0.14, lw=0)
    ax.plot(x, 100 * np.asarray(s), "-o", color=C_SUCC, ms=3.2, lw=1.3, label="success")
    ax.plot(x, 100 * np.asarray(p), "-s", color=C_POUR, ms=2.8, lw=1.1, label="water poured")
    ax.plot(x, 100 * np.asarray(sp), "-^", color=C_SPILL, ms=3.0, lw=1.1, label="water spilled")
    ax.set_ylim(-4, 104)
    ax.set_yticks([0, 25, 50, 75, 100])


def fig_training():
    t = json.load(open(LOG / "teacher_history.json"))
    dg = json.load(open(LOG / "dagger_history.json"))
    pp = json.load(open(LOG / "asym_ppo_history.json"))
    fig, axs = plt.subplots(1, 4, figsize=(TEXT_W, 1.85), gridspec_kw=dict(width_ratios=[0.8, 1.25, 1.0, 1.15]))
    fig.subplots_adjust(left=0.06, right=0.995, bottom=0.36, top=0.88, wspace=0.42)

    ax = axs[0]
    x = [r["global_step"] / 1e3 for r in t]
    _curves(ax, x, [r["success_rate"] for r in t], [r["mean_poured"] for r in t], [r["mean_spill"] for r in t])
    ax.set_xticks(x, [f"{v:.0f}k" for v in x])
    ax.set_xlim(35, 160)
    ax.set_xlabel("environment steps")
    _style(ax, "validation rate (%)")
    ax.set_title("(a) Privileged teacher (PPO)", loc="left")

    ax = axs[1]
    x = np.arange(1, len(dg) + 1)
    _curves(ax, x, [r["eval_success_rate"] for r in dg], [r["eval_mean_poured"] for r in dg],
            [r["eval_mean_spill"] for r in dg])
    for rr in (4, 7):
        ax.axvline(rr, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.text(4.12, 8, "encoder\nrefresh", fontsize=6.5, color=INK2, va="bottom", ha="left", linespacing=0.95)
    ax.text(7.12, 8, "encoder\nrefresh", fontsize=6.5, color=INK2, va="bottom", ha="left", linespacing=0.95)
    ax.set_xticks(x)
    ax.set_xlim(0.6, 10.4)
    ax.set_xlabel("DAgger round")
    betas = [r["beta"] for r in dg]
    for xi, b in zip(x, betas):
        ax.text(xi, -0.21, f"{b:.2f}".lstrip("0") if 0 < b < 1 else f"{b:.0f}", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=5.8, color=INK2)
    ax.text(0.3, -0.21, r"$\beta$", transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=6.5, color=INK2)
    ax.xaxis.labelpad = 9
    _style(ax)
    ax.set_title("(b) Visual student (DAgger)", loc="left")

    ax = axs[2]
    mse = np.array([r["eval_aux_pos_mse"] for r in dg])
    ax.semilogy(x, mse, "-o", color=INK, ms=3.0, lw=1.1)
    for rr in (4, 7):
        ax.axvline(rr, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.set_xticks(x)
    ax.set_xlim(0.6, 10.4)
    ax.set_ylim(5e-4, 1e-1)
    ax.set_xlabel("DAgger round")
    _style(ax, "memory-head MSE")
    ax.grid(axis="y", which="major", color=GRID, lw=0.5)
    ax.set_title("(c) Memory-head error", loc="left")

    ax = axs[3]
    x = [r["update"] for r in pp]
    ax.axvspan(0, 4, color="#ececec", lw=0, zorder=0)
    ax.text(2, 40, "critic warm-up", fontsize=6.3, color=INK2, ha="center", va="center", rotation=90)
    _curves(ax, x, [r["success_rate"] for r in pp], [r["mean_poured"] for r in pp], [r["mean_spill"] for r in pp])
    ax.set_xticks([0, 8, 16, 24, 32])
    ax.set_xlim(-1, 33)
    ax.set_xlabel("PPO update")
    _style(ax)
    ax.set_title("(d) Asymmetric PPO", loc="left")

    h, lab = axs[0].get_legend_handles_labels()
    h.append(Patch(facecolor=C_SUCC, alpha=0.14, edgecolor="none"))
    lab.append("95% CI of success ($n=24$)")
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0), columnspacing=1.6,
               handlelength=2.0)
    # direct labels on the final points of (b)
    fig.savefig(FIG / "fig_training.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------- Fig. 6 robustness
def fig_robustness():
    ev = {p.stem: json.load(open(p)) for p in (LOG / "paper_evals").glob("*.json")}
    fh = 1.6
    fig = plt.figure(figsize=(COL_W, fh))
    axs = [fig.add_axes([1.02 / COL_W, 0.36 / fh, 0.86 / COL_W, 1.0 / fh]),
           fig.add_axes([2.38 / COL_W, 0.36 / fh, 1.04 / COL_W, 1.0 / fh])]

    ax = axs[0]
    cats = [("depth_ideal", "exact depth"), ("student_dr", "sensor model (train)"),
            ("depth_tube_all", "tube depth removed"), ("depth_none", "no depth")]
    ys = np.arange(len(cats))[::-1]
    for y, (k, name) in zip(ys, cats):
        s = ev[k]["successes"]
        lo, hi = wilson(s, 60)
        ax.plot([lo, hi], [y, y], color=C_SUCC if k != "student_dr" else INK, lw=1.2, solid_capstyle="butt")
        ax.plot(100 * s / 60, y, "o", color=C_SUCC if k != "student_dr" else INK, ms=4, mec="white", mew=0.6)
        ax.text(101, y + 0.28, f"{s}/60", fontsize=6.3, color=INK2, va="center", ha="right")
    ax.set_yticks(ys, [n for _, n in cats])
    ax.set_xlim(60, 101)
    ax.set_xticks([60, 70, 80, 90, 100])
    ax.set_ylim(-0.6, len(cats) - 0.4)
    ax.set_xlabel("success (%)")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title("(a) Depth input", loc="left")

    ax = axs[1]
    ks = ["mount_x0", "student_dr", "mount_x2", "mount_x3"]
    xs = np.array([0, 1, 2, 3])
    s = np.array([ev[k]["successes"] for k in ks])
    lo, hi = wilson(s, 60)
    ax.fill_between(xs, lo, hi, color=C_SUCC, alpha=0.14, lw=0)
    ax.plot(xs, 100 * s / 60, "-o", color=C_SUCC, ms=3.5, lw=1.3)
    ax.axvline(1, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.text(1.08, 12, "training\nrange", fontsize=6.3, color=INK2, ha="left", va="bottom", linespacing=0.95)
    ax.set_xticks(xs, ["0", "1", "2", "3"])
    ax.set_ylim(0, 104)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("mount jitter (× training)")
    ax.set_ylabel("success (%)")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_title("(b) Mount error", loc="left")
    fig.savefig(FIG / "fig_robustness.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------- Fig. 7 real robot
def fig_real():
    """Setup photo + four frames of the middle-slot dry run (scripts/paper_figs/extract_real_frames.py)."""
    from PIL import Image

    real = RAW / "real"
    setup = np.asarray(Image.open(real / "setup.png").convert("RGB"))
    H, W = setup.shape[:2]
    setup = setup[int(0.03 * H):int(0.80 * H), int(0.15 * W):int(0.95 * W)]
    frames = []
    for t in (7.0, 10.0, 19.0, 32.0):
        f = np.asarray(Image.open(real / f"frame_{t:04.1f}.png").convert("RGB"))
        h, w = f.shape[:2]
        frames.append(f[:, int(0.08 * w):int(0.86 * w)])
    panels = [setup] + frames
    titles = ["(a) Hardware", "(b) Grasp, 7 s", "(c) Lift, 10 s", "(d) Carry, 19 s", "(e) Pour, 32 s"]
    gap = 0.05
    pw = (TEXT_W - 4 * gap) / 5
    ph = pw * frames[0].shape[0] / frames[0].shape[1]
    head = 0.16
    fh = ph + head + 0.01
    fig = plt.figure(figsize=(TEXT_W, fh))
    for i, (im, title) in enumerate(zip(panels, titles)):
        ax = fig.add_axes([i * (pw + gap) / TEXT_W, 0.01 / fh, pw / TEXT_W, ph / fh])
        ax.imshow(im, interpolation="lanczos", aspect="auto")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, pad=3, color=INK, loc="left")
        if i == 0:
            h0, w0 = im.shape[:2]
            label(ax, "wrist camera", (0.61 * w0, 0.29 * h0), (0.25 * w0, 0.06 * h0), color=INK)
            label(ax, "dish", (0.61 * w0, 0.62 * h0), (0.42 * w0, 0.78 * h0))
            label(ax, "rack + tube", (0.80 * w0, 0.77 * h0), (0.70 * w0, 0.93 * h0))
    fig.savefig(FIG / "fig_real.pdf", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    FIG.mkdir(parents=True, exist_ok=True)
    figs = {"teaser": fig_teaser, "hardware": fig_hardware, "depth": fig_depth, "training": fig_training,
            "robustness": fig_robustness, "real": fig_real}
    for name in sys.argv[1:] or figs:
        figs[name]()
    print("figures written to", FIG)
