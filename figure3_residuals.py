"""
figure3_residuals.py
====================

Reproduces Figure 3 of the manuscript (Section 11).

Panel (a): base-10 logarithm of the relative residual of Theorem 1, Eq. (16),
      | U_alpha(beta) + U_alpha(1-beta) - D_alpha(beta) | / max(1, |D_alpha(beta)|),
  on a grid of 16 x 20 points 0.55 <= alpha <= 3 and -1.95 <= beta <= 1.95,
  with beta kept at distance at least 0.05 from the integers (on this grid
  no row is closer than 0.05, so no row is omitted). The working
  precision is 20 digits, so residuals near 10^{-20} indicate agreement to
  full precision.

Panel (b): residual of Corollary 1, Eq. (25),
      | F(alpha)/(2alpha) + G(alpha)/(1-2alpha) - R(alpha) |,
  along a grid of 80 values of alpha in (1/2, 4) that avoids the
  half-integers and integers, where the formula is not defined (Remark 1).

The series are summed with f3f2.hyp_unit (a few hundredths of a second per
evaluation at 20 digits), and the grid points are distributed over all
available processor cores with multiprocessing.Pool. Running time: about
ten seconds on a standard laptop.
"""

from multiprocessing import Pool

import mpmath as mp
import numpy as np

import f3f2
import plotstyle
from plotstyle import plt

DPS = 20
f3f2.set_precision(DPS)
FLOOR = 10.0 ** (-DPS - 2)


def _theorem1_point(ab):
    """log10 of the relative residual of Eq. (16) at one grid point (worker function).
    The residual is divided by max(1, |D_alpha(beta)|), since D_alpha(beta) is
    large when beta is close to an integer."""
    a, b = mp.mpf(ab[0]), mp.mpf(ab[1])
    f3f2.set_precision(DPS)
    scale = max(1, abs(f3f2.D(a, b)))
    return np.log10(max(float(f3f2.reflection_residual(a, b) / scale), FLOOR))


def _corollary1_point(a):
    """Residual of Eq. (25) at one value of alpha (worker function)."""
    f3f2.set_precision(DPS)
    return max(float(f3f2.corollary1_residual(mp.mpf(a))), FLOOR)


def residual_grid(pool, na=16, nb=20):
    alphas = np.linspace(0.55, 3.0, na)
    betas = np.linspace(-1.95, 1.95, nb)
    Z = np.full((nb, na), np.nan)
    pts = [(i, j) for i, b in enumerate(betas) if abs(b - round(b)) >= 0.05
           for j in range(na)]
    vals = pool.map(_theorem1_point, [(alphas[j], betas[i]) for i, j in pts])
    for (i, j), v in zip(pts, vals):
        Z[i, j] = v
    return alphas, betas, Z


def corollary_curve(pool, n=80):
    alphas = [a for a in np.linspace(0.51, 3.99, n)
              if abs(2 * a - round(2 * a)) > 0.01]      # avoid half-integers and integers
    return np.array(alphas), np.array(pool.map(_corollary1_point, alphas))


# Okabe-Ito colours for panel (b)
C_PT = "#0072B2"
C_EX = "#D55E00"


def main():
    with Pool() as pool:
        alphas, betas, Z = residual_grid(pool)
        xs, rs = corollary_curve(pool)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(plotstyle.WIDTH_IN, 0.47 * plotstyle.WIDTH_IN),
                                   gridspec_kw={"width_ratios": [1.15, 1]})

    # ---------------- panel (a) ----------------
    cmap = plt.get_cmap("cividis").copy()   # perceptually uniform, colour-blind safe
    cmap.set_bad("0.85")
    im = ax1.pcolormesh(alphas, betas, np.ma.masked_invalid(Z), cmap=cmap,
                        vmin=-DPS - 2, vmax=-DPS + 2, shading="nearest",
                        edgecolors="face", linewidth=0, rasterized=True)
    cb = fig.colorbar(im, ax=ax1, pad=0.02, ticks=[-22, -21, -20, -19, -18])
    cb.set_label(r"$\log_{10}$ (relative residual)")
    cb.ax.tick_params(labelsize=7)
    cb.ax.axhline(-DPS, color="white", lw=0.8)
    cb.ax.text(1.0, -DPS, "", fontsize=6)
    for k in (-1, 0, 1):        # D_alpha has poles at integer beta; the grid avoids them
        ax1.axhline(k, color="white", lw=0.6, ls=(0, (3, 2)), alpha=0.9)
    zf = np.argwhere(Z <= np.log10(FLOOR))
    if len(zf):                  # grid values at the floor: small white dots
        ax1.plot(alphas[zf[:, 1]], betas[zf[:, 0]], "o", ms=1.5, color="white", mec="none")
    i, j = np.unravel_index(np.nanargmax(Z), Z.shape)
    ax1.plot(alphas[j], betas[i], marker="o", ms=7, mfc="none", mec="#D55E00", mew=1.1)
    ax1.annotate("largest residual\n(rounding only)", xy=(alphas[j], betas[i]),
                 xytext=(alphas[j] + 0.35, betas[i] - 0.55), fontsize=6.5, color="white",
                 ha="left", va="center",
                 arrowprops=dict(arrowstyle="->", color="white", lw=0.6, shrinkB=4))
    ax1.text(0.6, -1.5, "dashed: integer $\\beta$ (poles of $D_\\alpha$),\nnot on the grid",
             fontsize=6.3, color="white", ha="left", va="center")
    ax1.set_xlabel(r"$\alpha$")
    ax1.set_ylabel(r"$\beta$")
    ax1.set_title("(a) reflection formula on a grid")

    # ---------------- panel (b) ----------------
    at_floor = rs <= FLOOR
    for h in np.arange(1.0, 4.0, 0.5):  # values with 2alpha in Z, excluded from the test
        ax2.axvline(h, color="0.85", lw=0.6, zorder=0)
    ax2.axhspan(FLOOR / 3, 10.0 ** (-DPS + 1), color="0.93", lw=0, zorder=0)
    ax2.axhline(FLOOR, color="0.6", lw=0.5, ls="--", zorder=1)
    ax2.semilogy(xs[~at_floor], rs[~at_floor], ls="none", marker="o", ms=2.6, color=C_PT,
                 mec="white", mew=0.3, zorder=3, label="computed residual")
    if at_floor.any():   # below the floor (including exact zeros): open markers on the floor
        ax2.semilogy(xs[at_floor], rs[at_floor], ls="none", marker="o", ms=2.1, mfc="white",
                     mec=C_PT, mew=0.5, zorder=3, label=rf"below $10^{{{-DPS - 2}}}$")
    ax2.text(3.97, 2.0 * 10.0 ** (-DPS + 1), "working precision: 20 digits", fontsize=6.5,
             color="0.3", ha="right", va="bottom")
    ax2.annotate("cancellation near $\\alpha=1/2$\nand the half-integers", xy=(0.53, 2.5e-18),
                 xytext=(1.0, 1.5e-17), fontsize=6.6, color=C_EX, ha="left", va="center",
                 arrowprops=dict(arrowstyle="->", color=C_EX, lw=0.6, shrinkB=3))
    ax2.text(2.25, 1.5e-13, "grey lines: $2\\alpha\\in\\mathbb{Z}$ (excluded)",
             fontsize=6.3, color="0.35", ha="center", va="center")
    ax2.legend(frameon=False, loc="upper right", fontsize=6.5, bbox_to_anchor=(1.0, 0.93))
    n_grid = int(np.sum(~np.isnan(Z)))
    print(f"panel (a): {len(zf)} of {n_grid} grid values at the floor {FLOOR:g}")
    print(f"panel (b): {int(at_floor.sum())} of {len(rs)} residuals at the floor; "
          f"max residual {rs.max():.3e}")
    ax2.set_xlim(0.45, 4.05)
    ax2.set_xlabel(r"$\alpha$")
    ax2.set_ylabel("absolute residual")
    ax2.set_title("(b) two-term relation for $F(\\alpha)$")
    ax2.set_ylim(FLOOR / 10, 1e-12)
    fig.tight_layout(w_pad=1.2)
    plotstyle.save(fig, "figure3")
    print("saved figures/figure3.pdf")
    print(f"max relative residual on grid (log10): {np.nanmax(Z):.2f};"
          f"  Corollary 1 max: {rs.max():.2e}")
    # The largest residual comes from rounding: recompute it at 40 digits.
    a, b = mp.mpf(alphas[j]), mp.mpf(betas[i])
    with mp.workdps(40):
        r40 = f3f2.reflection_residual(a, b) / max(1, abs(f3f2.D(a, b)))
    print(f"worst grid point alpha={float(a):.4f}, beta={float(b):.4f}:"
          f" relative residual {mp.nstr(r40, 3)} at 40 digits")


if __name__ == "__main__":
    main()
