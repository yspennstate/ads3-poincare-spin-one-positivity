# A Spin-One Test for Positivity of Repaired AdS₃ Poincaré Densities

**Zenodo Preprint:** DOI [10.5281/zenodo.25632013](https://doi.org/10.5281/zenodo.25632013) — [Zenodo Record 25632013](https://zenodo.org/record/25632013)

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem; work done while in research partnership with Axia / BRAG Research Partnership)

## Overview

This repository contains the complete LaTeX source, compiled PDF, 8 vector PDF figures, and independent `python-flint` ARB ball-arithmetic & `mpmath` certification script for:

> **A spin-one test for positivity of repaired $\mathrm{AdS}_3$ Poincar\'e densities**

We establish an unconditional, all-charge spectral positivity theory for regularized Maloney--Witten--Keller (MWK) $\mathrm{AdS}_3$ genus-one primary densities repaired by spinning or scalar Virasoro primaries across arbitrary reduced central charge $X = (c-1)/24$.

### Main Mathematical Results (21 Theorems)

1. **Effective Kloosterman-Zeta Continuation & Uniform Contraction (Theorem 1.5, Proposition 2.1):** Holomorphic continuation of $Z_{j,k}(z)$ along $[1/2, 11/10]$ with explicit bound $|Z_{j,k}(1/2)| \le 4096\sqrt{|jk|}\,\sigma_{-1}(\gcd(|j|,|k|))$ via a real-norm $<1/8$ Banach contraction on the fundamental domain, plus direct modular realization without zeta continuation for $J=1$.
2. **Global Spin-One Sufficiency & Spin-Two Twist-Gap Optimality (Theorems 1.1, 1.6, 1.7, 1.9):** For any single parity-symmetric unit pair of spin $J$, positivity of the full continuous spectrum is equivalent to $F_1(0)\ge 0$ across all $X > J$. Without auxiliary bosons, $J=2$ uniquely maximizes the primary twist gap for every $X > 2$, detaching from $p_2 = 2$ at $X_c \simeq 7.75577135$ ($c_c \simeq 187.1385$), followed by an ordered sequence of crossings $X_{c,J} = 4J - \frac{2\log 2}{\pi}\sqrt{J} + \frac{1}{2} + \frac{(\log 2)^2}{4\pi^2} + O(J^{-1/2})$.
3. **Complete BOSW (6.16) Scalar Threshold Down to $X \ge 1$ (Theorems 1.3 & 1.8):** Two is the least integer multiplicity at every $X \ge 1$, while the exact real threshold $n_*(X) \in (1.118, 2)$ has a unique interior minimum $n_*(X_{\min}) \simeq 1.144390$ at $X_{\min} \simeq 1.923235$, strictly below $n_*(1) \simeq 1.219646$.
4. **Exact Primary Dimension-Gap Optimization (Theorems 1.2 & 1.10):** Exact switch charges $Y_J < P^{-1}(J+1/2)$ proving nearest-spin rounding fails up to arbitrarily large $X$, with explicit modulus-3 bias and $(-1)^J/2$ parity oscillation.
5. **Two-Pair Spectra, Delayed First Failures, & Single-Spin Exceptions (Theorems 1.11–1.14):** Optimal adjacent two-pair cost $D_*(X)$, failure of attainment at integer $A$ for repeated spin, arbitrarily large odd first failure (e.g. $j=487$ at $X=16, p=q=3.99$), and isolated single-exception spectra where only $j=N_{\mathrm{exc}}$ is negative.
6. **Switching Boundary, Correction Transition, Skipping, & Triple Ties (Theorems 1.4, 1.15–1.21):** Complete consecutive odd-spin boundary for spins $1,2$ ($X>9$), arithmetic-to-smooth switch-correction transition at $X_\dagger \simeq 11.715108$, finite-bin cutoff $w_j$, reversed-spin disconnected failure counts as $X \downarrow 9$, genuine skipping switch $19 \to 25$ at $X=9.04$, and arbitrarily large first jumps with triple ties $(1, j, j+2)$ as $X \downarrow X_0 \simeq 9.023881$.

## Repository Layout

- `tex/main.tex` — Complete self-contained LaTeX manuscript (with full linked Table of Notation at the end).
- `tex/main.pdf` — Compiled manuscript PDF.
- `tex/figures/` — All 8 vector PDF figures generated directly by `code/verify_and_plot.py`:
  1. `fig1_kloosterman_central.pdf` — Enclosed central Kloosterman zeta values and Banach contraction terms.
  2. `fig2_spin2_corner_and_crossings.pdf` — Spin-2/spin-1 detachment corners and crossing sequence $4J - X_{c,J}$.
  3. `fig3_scalar_minimum_bosw.pdf` — BOSW (6.16) scalar threshold $n_*(X)$ and unique interior minimum.
  4. `fig4_dimension_gap_switches.pdf` — Optimal primary dimension cost and failure of nearest-spin rounding.
  5. `fig5_two_pair_delayed_isolated.pdf` — Delayed first failure and isolated single exception at $j=487$.
  6. `fig6_boundary_and_transition.pdf` — Consecutive odd-spin switch at $X=16$ and transition at $X_\dagger$.
  7. `fig7_reversed_skips_and_jumps.pdf` — Reversed skipping switch $19 \to 25$ and disconnected failure counts.
  8. `fig8_microcanonical_bin_cutoffs.pdf` — Integrated microcanonical bin-mass zero convergence ($w_0(X)$) and worst-case common-bin spin cutoffs ($w_j$ at $X=16$).
- `code/verify_and_plot.py` — Independent `python-flint` ARB ball-arithmetic certification (68/130-digit central Kloosterman values, 240-subinterval $L_{\mathrm{sc}}$ cover, 100-digit $X=9.04$ skipping switch, 120-digit $X=16,j=487$ enclosures) and figure-generation script.
- `code/verification_summary.json` — Machine-readable certification output.

## Reproducibility

```bash
python code/verify_and_plot.py
cd tex
pdflatex main.tex
pdflatex main.tex
pdflatex main.tex
```

## Funding & Acknowledgements

The research presented in this paper was supported by the European Research Council (ERC) under the European Union's Horizon Europe research and innovation program (grant agreement No. 101041711). It was also supported by the Simons Foundation as part of the Collaboration on the Mathematical and Scientific Foundations of Deep Learning, by Convex Nexus Capital, by the Israel Science Foundation (grant number 2258/19 and ISF Grant 4101/25), and by Axia through the BRAG Research Partnership. Computational resources were provided in part by Google Cloud through its education credits program (credit 530550103). This work was carried out within the Math Brain program (`yspennstate/math-brain-public`) and the Brain framework (`yspennstate/brain-framework-public`).
