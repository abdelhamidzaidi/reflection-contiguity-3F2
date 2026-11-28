"""
figure2_F_curve.py
==================

Reproduces Figure 2 of the manuscript: the function F(alpha) on the
interval 1/2 < alpha <= 4.25, together with the values obtained from the
evaluations discussed in the paper:

  * integers alpha = n (terminating series), exact rational values from
    f3f2.F_integer_exact;
  * half-integers alpha = p + 1/2 (Theorem 3.3 of the AIMS Mathematics 2025
    paper, with the corrected value for p = 3), from f3f2.F_half_integer;
  * odd quarter-integers alpha = q/4 (closed form A_q + B_q kappa_q), from
    f3f2.F_quarter_AB;
  * thirds alpha = m/3 (companion-series identity), where the value is
    reduced to the single series U_alpha(1-alpha), from f3f2.F_thirds.

The continuous curve is obtained by direct summation of the series. An
inset magnifies 1.12 <= alpha <= 1.88, where points of different families
lie close to each other. The right panel shows the absolute difference
between each lattice value and the direct sum, on a logarithmic scale.
"""

import mpmath as mp
import numpy as np

import f3f2
import plotstyle
from plotstyle import plt

f3f2.set_precision(30)
FLOOR = 1e-32        # values below this are displayed at the floor


def lattice_values(amax=4.25):
    pts = {"int": [], "half": [], "quarter": [], "third": []}
    for n in range(1, int(amax) + 1):
        v = f3f2.F_integer_exact(n)
        pts["int"].append((mp.mpf(n), mp.mpf(v.numerator) / v.denominator))
    for p in range(1, int(amax - 0.5) + 1):
        pts["half"].append((p + mp.mpf(1) / 2, f3f2.F_half_integer(p)))
    for q in range(3, int(4 * amax) + 1, 2):
        pts["quarter"].append((mp.mpf(q) / 4, f3f2.F_quarter_AB(q)))
    for m in range(2, int(3 * amax) + 1):
        if m % 3:
            pts["third"].append((mp.mpf(m) / 3, f3f2.F_thirds(m)))
    return pts


# Okabe-Ito colours; marker shapes also differ, so the figure reads in grey scale
STYLE = {"int": ("s", "#000000", "integers (terminating series)"),
         "half": ("D", "#009E73", r"half-integers ($\log 2$ closed form)"),
         "quarter": ("o", "#D55E00", r"odd quarter-integers ($A_q+B_q\kappa_q$)"),
         "third": ("^", "#0072B2", r"$\alpha=m/3$ (companion series)")}
MS = 3.6


def draw_points(ax, pts, ms=MS):
    for key, (mk, col, lab) in STYLE.items():
        x = [float(a) for a, _ in pts[key]]
        y = [float(v) for _, v in pts[key]]
        ax.plot(x, y, ls="none", marker=mk, ms=ms, color=col, mec="white", mew=0.5,
                zorder=3, label=lab)


def main():
    alphas = np.linspace(0.52, 4.25, 120)
    curve = np.array([float(f3f2.F(a)) for a in alphas])
    pts = lattice_values()
    floored = {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(plotstyle.WIDTH_IN, 0.56 * plotstyle.WIDTH_IN),
                                   gridspec_kw={"width_ratios": [1.35, 1]})

    # ---------------- panel (a) ----------------
    ax1.plot(alphas, curve, color="0.6", lw=1.2, zorder=1, label="direct summation")
    draw_points(ax1, pts)
    ax1.set_xlim(0.45, 4.4)
    ax1.set_ylim(0.5, 1.48)
    ax1.set_xlabel(r"$\alpha$")
    ax1.set_ylabel(r"$F(\alpha)$")
    ax1.set_title(r"(a) $F(\alpha)$ and its exact values")

    f34 = float(f3f2.F_quarter_AB(3))
    ax1.annotate(r"$F(3/4)=\frac{9}{5}\left(1-\frac{2\pi^3}{\Gamma(1/4)^4}\right)$",
                 xy=(0.75, f34), xytext=(0.6, 1.37), fontsize=6.8, color="#D55E00",
                 arrowprops=dict(arrowstyle="->", color="#D55E00", lw=0.6, shrinkB=2))

    # inset: 1.15 <= alpha <= 1.85, where the families interleave
    ins = ax1.inset_axes([0.53, 0.47, 0.45, 0.43])
    xs = np.linspace(1.15, 1.85, 60)
    ins.plot(xs, [float(f3f2.F(a)) for a in xs], color="0.6", lw=1.0, zorder=1)
    draw_points(ins, pts, ms=4.6)
    ins.set_xlim(1.12, 1.88)
    ins.set_ylim(0.74, 0.93)
    for a_lab, a_val in (("5/4", 1.25), ("4/3", 4 / 3), ("3/2", 1.5), ("5/3", 5 / 3), ("7/4", 1.75)):
        ins.text(a_val - 0.02, float(f3f2.F(a_val)) - 0.01, rf"${a_lab}$", fontsize=6.3,
                 ha="right", va="top", color="0.2")
    ins.set_xticks([])
    ins.tick_params(axis="y", labelsize=5.5, length=2)
    ins.set_title(r"zoom near $\alpha=3/2$", fontsize=6.5, pad=2)
    ax1.indicate_inset_zoom(ins, edgecolor="0.5", lw=0.5)

    # ---------------- panel (b) ----------------
    ax2.axhspan(FLOOR / 5, 1e-29, color="0.92", lw=0, zorder=0)
    ax2.axhline(FLOOR, color="0.6", lw=0.5, ls="--", zorder=1)
    for key, (mk, col, lab) in STYLE.items():
        x = [float(a) for a, _ in pts[key]]
        raw = [float(abs(v - f3f2.F(a))) for a, v in pts[key]]
        hi = [(xx, r) for xx, r in zip(x, raw) if r >= FLOOR]
        lo = [xx for xx, r in zip(x, raw) if r < FLOOR]
        if hi:
            ax2.semilogy([xx for xx, _ in hi], [r for _, r in hi], ls="none", marker=mk, ms=MS,
                         color=col, mec="white", mew=0.5, zorder=3)
        if lo:   # below the floor (including exact zeros): open markers on the floor
            ax2.semilogy(lo, [FLOOR] * len(lo), ls="none", marker=mk, ms=MS, mfc="white",
                         mec=col, mew=0.8, zorder=3)
        floored[key] = (len(lo), len(raw), max(raw) if raw else 0.0)
    ax2.text(0.55, 4e-29, "working precision: 30 digits", fontsize=6.6, color="0.3", va="bottom")
    ax2.text(2.4, 1e-21, "every exact value agrees with\nthe direct sum to 30 digits",
             fontsize=6.8, color="0.15", ha="center", va="center")
    ax2.text(2.4, 1e-25, "open markers on the dashed line:\n" r"differences below $10^{-32}$ (exact or rounding)",
             fontsize=6.3, color="0.3", ha="center", va="center")
    ax2.set_xlim(0.45, 4.4)
    ax2.set_xlabel(r"$\alpha$")
    ax2.set_ylabel("absolute difference")
    ax2.set_title("(b) agreement with direct summation")
    ax2.set_ylim(FLOOR / 10, 1e-18)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=6.8,
               handletextpad=0.4, columnspacing=1.2, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(w_pad=1.5, rect=(0, 0.11, 1, 1))
    for key, (nlo, ntot, mx) in floored.items():
        print(f"{key}: {nlo} of {ntot} differences below the floor {FLOOR:g}, max difference {mx:.3e}")
    plotstyle.save(fig, "figure2")
    print("saved figures/figure2.pdf")


if __name__ == "__main__":
    main()
