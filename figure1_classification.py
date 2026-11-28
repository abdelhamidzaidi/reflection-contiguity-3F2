"""
figure1_classification.py
=========================

Reproduces Figure 1 of the manuscript, which illustrates the uniqueness
classification (Theorem 2 of the manuscript).

Panel (a): alpha = 0.7, a value with 4alpha not in Z and 3alpha not in Z.
  On the chain 2alpha + Z we plot U_alpha(beta) together with
  V_t = U_alpha + t W_1 for t = -0.3 and t = 0.3, where W_1 is the
  normalized homogeneous solution (f3f2.W_homogeneous). All three sequences
  satisfy the contiguous relation, the reflection formula (W_1 is extended
  to 1 - 2alpha + Z by W_1(beta) = -W_1(1-beta)) and the decay condition,
  yet they take different values at beta = 2alpha. The three series are
  drawn with a small horizontal offset so that their markers do not overlap;
  the offset is a drawing device only, every marker belongs to a point of
  2alpha + Z.

Panel (b): residual of the reflection formula at beta = 2alpha for V_t,
      | V_t(2alpha) + V_t(1-2alpha) - D_alpha(2alpha) |,
  as a function of t. For alpha = 0.7 the residual stays at the level of the
  working precision for every t. For alpha = 3/4 (4alpha in Z) the only
  homogeneous solutions of the contiguous relation on the single class
  C_1 = C_2 are t/Lambda, and the residual grows like
  |t| |1/Lambda(2alpha) + 1/Lambda(1-2alpha)|, so t = 0 is forced.
"""

import mpmath as mp
import numpy as np

import f3f2
import plotstyle
from plotstyle import plt

f3f2.set_precision(30)

# Okabe-Ito colours, distinguishable in colour-vision deficiencies and in grey scale
C_U = "#000000"      # U_alpha
C_M = "#0072B2"      # t = -0.3, and alpha = 0.7 in panel (b)
C_P = "#D55E00"      # t = +0.3, and alpha = 3/4 in panel (b)
DODGE = 0.14         # horizontal offset of the two perturbed sequences, panel (a)


def panel_a(ax, alpha=mp.mpf("0.7"), ts=(-0.3, 0.3), jrange=range(-4, 9)):
    betas = [2 * alpha + j for j in jrange]
    u = np.array([float(f3f2.U(alpha, b)) for b in betas])
    w = np.array([float(f3f2.W_homogeneous(alpha, b)) for b in betas])
    x = np.array([float(b) for b in betas])
    x0 = float(2 * alpha)
    i0 = list(jrange).index(0)

    ax.axhline(0, color="0.75", lw=0.5, zorder=0)
    ax.axvspan(x0 - 0.45, x0 + 0.45, color="#F0E442", alpha=0.25, lw=0, zorder=0)

    styles = {-0.3: ("s", C_M, "--", -DODGE), 0.3: ("^", C_P, ":", DODGE)}
    for t in ts:
        mk, col, ls, dx = styles[t]
        ax.plot(x + dx, u + t * w, ls=ls, marker=mk, color=col, ms=3.2, lw=0.8,
                mec="white", mew=0.4, zorder=3,
                label=rf"$V_t=U_\alpha{t:+.1f}\,W_1$")
    ax.plot(x, u, "-o", color=C_U, ms=3.4, lw=1.1, mec="white", mew=0.4, zorder=4,
            label=r"$U_\alpha(\beta)$")

    # values at beta = 2 alpha: the quantity that is not determined
    ax.annotate("three different values of\n" r"$U_\alpha(2\alpha)=F(\alpha)/(2\alpha)$",
                xy=(x0 + 0.25, u[i0] + 0.3 * w[i0] + 0.05), xytext=(3.0, 1.6),
                fontsize=7, ha="left", va="center", color="0.15",
                arrowprops=dict(arrowstyle="->", color="0.3", lw=0.6, shrinkB=2))
    ax.text(x0, -2.05, r"$\beta=2\alpha$", fontsize=7.5, ha="center", va="bottom", color="0.15")

    ax.text(0.965, 0.045,
            "all three sequences satisfy\ncontiguity, reflection\nand decay",
            transform=ax.transAxes, fontsize=6.8, ha="right", va="bottom",
            multialignment="left", color="0.25",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.75", lw=0.5))

    ax.set_xlim(-3.1, 10.0)
    ax.set_ylim(-2.1, 4.5)
    ax.set_xlabel(r"$\beta\in 2\alpha+\mathbb{Z}$")
    ax.set_ylabel("value")
    ax.set_title(r"(a) $\alpha=0.7$: a line of solutions")
    ax.legend(frameon=False, loc="upper right", fontsize=7, handlelength=2.2)


FLOOR = 1e-32        # values below this are drawn at the floor with open markers


def panel_b(ax, ts=np.linspace(-1, 1, 41)):
    specs = ((mp.mpf("0.7"), "o", C_M, r"$\alpha=0.7$ ($4\alpha\notin\mathbb{Z}$)"),
             (mp.mpf(3) / 4, "s", C_P, r"$\alpha=3/4$ ($4\alpha\in\mathbb{Z}$)"))
    for alpha, mk, col, lab in specs:
        u2, u1 = f3f2.U(alpha, 2 * alpha), f3f2.U(alpha, 1 - 2 * alpha)
        d = f3f2.D(alpha, 2 * alpha)
        if alpha == mp.mpf(3) / 4:
            # single class: homogeneous solutions are t/Lambda on all of C_1 = C_2
            w2, w1 = 1 / f3f2.Lam(alpha, 2 * alpha), 1 / f3f2.Lam(alpha, 1 - 2 * alpha)
        else:
            w2, w1 = f3f2.W_homogeneous(alpha, 2 * alpha), f3f2.W_homogeneous(alpha, 1 - 2 * alpha)
        raw = [float(abs(u2 + t * w2 + u1 + t * w1 - d)) for t in ts]
        hi = [(t, r) for t, r in zip(ts, raw) if r >= FLOOR]
        lo = [t for t, r in zip(ts, raw) if r < FLOOR]
        if hi:
            ax.semilogy([t for t, _ in hi], [r for _, r in hi], ls="none", marker=mk, ms=2.6,
                        color=col, mec="white", mew=0.3, label=lab)
        if lo:
            ax.semilogy(lo, [FLOOR] * len(lo), ls="none", marker=mk, ms=2.6, mfc="white",
                        mec=col, mew=0.6, label=lab + ", below floor")
        print(f"alpha = {mp.nstr(alpha, 3)}: {len(lo)} of {len(raw)} residuals below the floor {FLOOR:g}, "
              f"max residual {max(raw):.3e}")

    ax.axhspan(FLOOR / 3, 1e-29, color="0.92", lw=0, zorder=0)
    ax.text(-0.97, 3e-29, "working precision (30 digits)", fontsize=6.5, color="0.35", va="bottom")
    ax.text(0.0, 1e-24, r"$\alpha=0.7$ ($4\alpha\notin\mathbb{Z}$): every $t$ solves" "\n"
            r"the system, so $F(0.7)$ is not determined",
            fontsize=6.8, color=C_M, ha="center", va="bottom")
    ax.text(0.0, 1e-3, r"$\alpha=3/4$ ($4\alpha\in\mathbb{Z}$): residual $\propto|t|$," "\n"
            r"only $t=0$ solves the system," "\n" r"so $F(3/4)$ is determined",
            fontsize=6.8, color=C_P, ha="center", va="top")
    ax.annotate(r"$t=0$", xy=(0.0, 8e-32), xytext=(0.3, 3e-27), fontsize=6.8, color=C_P, va="center",
                arrowprops=dict(arrowstyle="->", color=C_P, lw=0.6))
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"reflection residual at $\beta=2\alpha$")
    ax.set_title(r"(b) residual of $U_\alpha+tW$")
    ax.set_ylim(1e-33, 1e3)
    ax.set_yticks([1e-30, 1e-20, 1e-10, 1e0])


def main():
    fig, axes = plt.subplots(1, 2, figsize=(plotstyle.WIDTH_IN, 0.46 * plotstyle.WIDTH_IN))
    panel_a(axes[0])
    panel_b(axes[1])
    fig.tight_layout(w_pad=1.5)
    plotstyle.save(fig, "figure1")
    print("saved figures/figure1.pdf")


if __name__ == "__main__":
    main()
