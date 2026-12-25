"""Independent rigorous ball-arithmetic verification and 8-figure generator for:
  A spin-one test for positivity of repaired AdS_3 Poincare densities
  (Yitzchak Shmalo, December 2026)

Uses python-flint (ARB real balls) and mpmath to independently enclose:
  - Central Kloosterman-zeta values Z_{j,1}(1/2) & Z_{j,-1}(1/2) (j=1..6) via the
    Banach contraction linear system on the fundamental domain (Thm. 5 / Sec. 2);
  - Spin-2 twist-gap detachment corner X_c = 7.7557713479... & spin-1 X_{c,1} = 3.88661855...;
  - Higher-spin crossings X_{c,J} (J=2..9) vs. Theorem 7 asymptotics;
  - BOSW (6.16) scalar threshold n_*(X) & unique interior minimum X_min, n_*(X_min) (Thm. 8);
  - Exact primary dimension-gap switches Y_J vs. half-integer P^{-1}(J+1/2) & parity (Thm. 10);
  - Two-pair optimal dimension cost D_*(X), transitions T_m, W_m, delayed first failure j=487
    at (p=q=3.99, X=16), and isolated single-exception j=487 (Thms. 11, 13, 14);
  - Complete odd-spin boundary switches (x_j, y_j) & arithmetic-to-smooth transition at X_dagger
    (Thms. 15, 16);
  - Reversed-spin baseline failure counts as X -> 9+, rigorous 100-digit ARB certification of
    the skipping switch 19 -> 25 at X=9.04 and two-failure witness (Thms. 18, 19, 20);
  - Rigorous 120-digit ARB certification of delayed first failure j=487 (all odd j<=485 positive)
    and isolated single exception j=487 at X=16 (Thms. 13, 14);
  - Rigorous 240-subinterval ARB verification of L_sc(Y) scalar bounds (Thm. 8);
  - Microcanonical finite-bin zero w_0(X) and worst-case common-bin cutoff w_j (Thms. 4 & 17).

All 8 figures are pure-black text vector PDFs (+ PNG previews) with >= 9 pt labels.
"""
import argparse
import json
import math
import pathlib
from fractions import Fraction

import flint
from flint import arb, arb_mat
import mpmath as mp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_AP = argparse.ArgumentParser(description="Verify AdS3 Poincare spin-one positivity theorems and render 8 figures.")
_AP.add_argument("--png", action="store_true", help="Also write PNG previews alongside vector PDFs.")
_AP.add_argument("--use-cached-arb", action="store_true",
                 help="Reuse ARB central balls from verification_summary.json (for fast figure regeneration only).")
_ARGS = _AP.parse_args()

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIGDIR = ROOT / "tex" / "figures"
DATADIR = ROOT / "data"
FIGDIR.mkdir(parents=True, exist_ok=True)
DATADIR.mkdir(parents=True, exist_ok=True)

def save_fig(fig, stem: str):
    fig.savefig(FIGDIR / f"{stem}.pdf")
    if _ARGS.png:
        fig.savefig(FIGDIR / f"{stem}.png")
    plt.close(fig)

# Publication Matplotlib styling: pure black text everywhere (PS03/PS05 compliant)
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10.0,
    "axes.titlesize": 11.0,
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 8.8,
    "text.color": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.edgecolor": "black",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

NAVY = "#1B365D"
CRIMSON = "#B22222"
TEAL = "#0E7C7B"
AMBER = "#C67D10"
SLATE = "#4A5568"
LIGHT = "#DCE6F2"

# ==============================================================================
# 0. Exact Kloosterman sums S(j, k; s) and divisor identities
# ==============================================================================
_INV_CACHE = {}
def inv_mod_table(s: int):
    if s not in _INV_CACHE:
        units = [d for d in range(s) if math.gcd(d, s) == 1]
        invs = [pow(d, -1, s) for d in units]
        _INV_CACHE[s] = (units, invs)
    return _INV_CACHE[s]

def kloosterman_float(j: int, k: int, s: int) -> float:
    if s == 1:
        return 1.0
    units, invs = inv_mod_table(s)
    tot = 0.0
    twopi_s = 2.0 * math.pi / s
    for d, di in zip(units, invs):
        tot += math.cos(twopi_s * ((j * d + k * di) % s))
    return tot

def kloosterman_mp(j: int, k: int, s: int):
    if s == 1:
        return mp.mpf(1)
    units, invs = inv_mod_table(s)
    tot = mp.mpf(0)
    twopi_s = 2 * mp.pi / s
    for d, di in zip(units, invs):
        r = (j * d + k * di) % s
        if r == 0:
            tot += 1
        elif 2 * r == s:
            tot -= 1
        else:
            tot += mp.cos(twopi_s * r)
    return tot

def kloosterman_arb(j: int, k: int, s: int) -> arb:
    if s == 1:
        return arb(1)
    units, invs = inv_mod_table(s)
    tot = arb(0)
    twopi_s = arb(2) * arb.pi() / arb(s)
    for d, di in zip(units, invs):
        r = (j * d + k * di) % s
        if r == 0:
            tot += arb(1)
        elif 2 * r == s:
            tot -= arb(1)
        else:
            tot += (twopi_s * arb(r)).cos()
    return tot

def mu_mobius(s: int) -> int:
    # S(0, 1; s) = Mobius mu(s)
    n = s
    p = 2
    cnt = 0
    while p * p <= n:
        if n % p == 0:
            n //= p
            if n % p == 0:
                return 0
            cnt += 1
        p += 1
    if n > 1:
        cnt += 1
    return -1 if (cnt % 2) else 1

def sigma_m1(m: int) -> float:
    return sum(1.0 / d for d in range(1, m + 1) if m % d == 0)

def divisors(m: int):
    return [d for d in range(1, m + 1) if m % d == 0]

# Verify Kloosterman divisor identity S(j,k;m) = sum_{l|(j,k,m)} l * S(jk/l^2, 1; m/l)
print("1. Verifying finite Kloosterman divisor identity (Appendix D) & Banach contraction...")
max_div_err = 0.0
div_count = 0
for m in range(1, 25):
    for j in range(-6, 7):
        if j == 0: continue
        for k in range(-4, 5):
            if k == 0: continue
            lhs = kloosterman_float(j, k, m)
            g = math.gcd(abs(j), math.gcd(abs(k), m))
            rhs = sum(l * kloosterman_float((j * k) // (l * l), 1, m // l) for l in divisors(g))
            err = abs(lhs - rhs)
            if err > max_div_err:
                max_div_err = err
            div_count += 1
assert max_div_err < 1e-11, f"Divisor identity failed: {max_div_err}"

# Verify |j|^3 weighted contraction row sum (Thm. 1.5, Step 2)
row_sum_11 = sum(2.0 * (n ** 3) * math.sqrt(5.0 * n) * math.exp(1.0 - 5.0 * n) for n in range(1, 40))
assert row_sum_11 < 0.0892 < 0.125

# ==============================================================================
# 1. Independent Rigorous ARB Enclosure of Central Kloosterman Values Z_{k,1}(1/2)
#    via Modular Fourier Matching on the Fundamental Domain (Eq. 12)
# ==============================================================================
flint.ctx.dps = 115  # 115-digit ARB ball arithmetic (~380 bits: eliminates low-side cancellation)

def reduce_tau_exact(x_frac: Fraction, y_arb: arb):
    """Exact modular reduction of tau = x + i*y to fundamental domain |U| <= 1/2, Y >= sqrt(3)/2."""
    u = arb(x_frac.numerator) / arb(x_frac.denominator)
    y = y_arb
    for _ in range(50):
        u_mid = float(u.mid())
        shift = int(math.floor(u_mid + 0.5))
        u = u - arb(shift)
        r2 = u * u + y * y
        if float(r2.mid()) >= 1.0 - 1e-14:
            break
        u = -u / r2
        y = y / r2
    return u, y

# Precompute I_r(w) recurrence (Eq. 12): (2r+1) I_{r+1} = (r + 2w) I_r - w I_{r-1}
# Uses 100% native C rigorous ARB ball arithmetic (aw.bessel_k(0), aw.bessel_k(1))!
_IR_CACHE = {}
def compute_Ir_list(w: arb, R_max: int, high_prec: bool = False):
    key = (w.mid().str(20, radius=False), float(w.rad()), R_max, high_prec)
    if key in _IR_CACHE:
        return _IR_CACHE[key]
    vals = [arb(0)] * (R_max + 1)
    if w == 0:
        vals[0] = arb(0)
        vals[1] = arb(2)
        for r in range(1, R_max):
            vals[r + 1] = arb(r) * vals[r] / arb(2 * r + 1)
        _IR_CACHE[key] = vals
        return vals
    aw = abs(w)
    k0 = aw.bessel_k(0)
    k1 = aw.bessel_k(1)
    vals[0] = arb(2) * k0
    vals[1] = arb(2) * (aw * k1 + w * k0)
    for r in range(1, R_max):
        vals[r + 1] = ((arb(r) + arb(2) * w) * vals[r] - w * vals[r - 1]) / arb(2 * r + 1)
    _IR_CACHE[key] = vals
    return vals

# High-precision ARB Kloosterman sum cache (keyed by precision so 42-digit never pollutes 130-digit!)
_S_ARB_CACHE = {}
def get_S_arb(k: int, m: int, exact_high: bool = False) -> arb:
    dps_tag = flint.ctx.dps if exact_high else 0
    key = (k, m, exact_high, dps_tag)
    if key not in _S_ARB_CACHE:
        if exact_high or m <= 30:
            _S_ARB_CACHE[key] = kloosterman_arb(k, 1, m)
        else:
            val = kloosterman_float(k, 1, m)
            _S_ARB_CACHE[key] = arb(val, 1e-12 * m)
    return _S_ARB_CACHE[key]

_Z_ABS_CACHE = {}
def get_Z_abs(k: int, r: int, lam_need: float = 8.0) -> arb:
    dps_tag = flint.ctx.dps
    if k == 0:
        key0 = (0, r, dps_tag)
        if key0 not in _Z_ABS_CACHE:
            _Z_ABS_CACHE[key0] = arb(1) / arb(2 * r + 1).zeta()
        return _Z_ABS_CACHE[key0]
    # Dynamic M_c so that (lam_need^r / r!) * M_c^{1-2r}/(2r-1) < 1e-15!
    log_coeff = r * math.log(max(lam_need, 1.0)) - math.lgamma(r + 1)
    log_M = (log_coeff + 36.0) / (2 * r - 1)  # e^36 ~ 4e15
    M_dyn = int(math.ceil(math.exp(min(log_M, 6.2))))
    if r == 1:
        M_c = max(160, M_dyn)
    elif r == 2:
        M_c = max(64, M_dyn)
    else:
        M_c = max(4, min(400, M_dyn))
    key = (k, r, M_c, dps_tag)
    if key in _Z_ABS_CACHE:
        return _Z_ABS_CACHE[key]
    # Exact high-precision ARB Kloosterman for m <= 30 so large lam^r/r! never amplifies float64 noise!
    s_sum = arb(0)
    for m in range(1, M_c + 1):
        s_sum += get_S_arb(k, m, exact_high=(m <= 30)) / (arb(m) ** (2 * r + 1))
    tail = (arb(M_c) ** (1 - 2 * r)) / arb(2 * r - 1)
    res = s_sum + arb(0, float(tail.upper()))
    _Z_ABS_CACHE[key] = res
    return res

def Q_tail_bound(y_val: float, L_val: int) -> float:
    pi_y = math.pi * y_val
    t1 = 16.0 * (math.pi ** 2) * math.exp(-pi_y * L_val) / (math.sqrt(y_val) * (1.0 - math.exp(-pi_y)))
    v = 2.0 * pi_y * L_val
    t2 = 468.0 * math.sqrt(v) * math.exp(1.0 - v) / ((1.0 - math.exp(-2.0 * pi_y)) ** 2)
    return t1 + t2

def single_freq_bound(y_val: float, absk: int) -> float:
    v = 2.0 * math.pi * absk * y_val
    t1 = 8.0 * (math.pi ** 2) * math.exp(-math.pi * absk * y_val) / math.sqrt(y_val)
    t2 = 234.0 * math.sqrt(v) * math.exp(1.0 - v)
    return t1 + t2

# Keep (k, r) for 1 <= |k| <= N_UNK and r in {0, 1, 2} unknown (24x24 system for N_UNK=4),
# using exact heights y = 1/(d|j|) for d in (6, 3, 2) and paired grid G = 10*d*|j|!
N_UNK = 4
K_RED = 8
D_LIST = (6, 3, 2)
ks_unk = [k for k in range(-N_UNK, N_UNK + 1) if k != 0]
unk_list = [(k, r) for k in ks_unk for r in (0, 1, 2)]
unk_idx = {kr: idx for idx, kr in enumerate(unk_list)}
n_sys = len(unk_list)

A_sys = arb_mat(n_sys, n_sys)
b_sys = arb_mat(n_sys, 1)

# Precompute reduced-side expansion at (u, y) ONCE per reduced point (shared by +j and -j!)
def eval_reduced_point_coeffs(u: arb, y: arb):
    sqy = y.sqrt()
    lam = arb(2) * arb.pi() / y
    R_red = 34  # since Y >= sqrt(3)/2 => lam <= 7.26 => lam^35/35! < 1e-11!
    err_r_single = float((arb(2) * arb.pi() * (lam ** (R_red + 1)) / arb(math.factorial(R_red + 1)) / (arb(1) - lam / arb(R_red + 2))).upper()) * float(sqy.upper())

    freq_const = {}
    freq_unk = {}
    pt_err = 0.0

    I0 = compute_Ir_list(arb(0), R_red, high_prec=False)
    c0 = arb(2) * sqy
    fac = arb(1)
    lam_p = arb(1)
    for r in range(1, R_red + 1):
        fac *= arb(r)
        lam_p *= (-lam)
        c0 += sqy * (lam_p / fac) * I0[r] * get_Z_abs(0, r)
    freq_const[0] = c0
    pt_err += err_r_single

    y_f = float(y.lower())
    for k in range(-K_RED, K_RED + 1):
        if k == 0:
            continue
        direct_k = sqy * (-arb(2) * arb.pi() * y).exp() if k == 1 else arb(0)
        if abs(k) * y_f > 8.5:
            if k == 1:
                freq_const[1] = direct_k
            pt_err += single_freq_bound(y_f, abs(k))
            continue
        w = arb(2) * arb.pi() * arb(k) * y
        Ik = compute_Ir_list(w, R_red, high_prec=False)
        pt_err += err_r_single
        ck_const = direct_k
        if (k, 0) in unk_idx:
            freq_unk[(k, 0)] = sqy * Ik[0]
        else:
            v_f = 2.0 * math.pi * abs(k) * y_f
            pt_err += 234.0 * math.sqrt(v_f) * math.exp(1.0 - v_f)
        fac = arb(1)
        lam_p = arb(1)
        for r in range(1, R_red + 1):
            fac *= arb(r)
            lam_p *= (-lam)
            coeff = sqy * (lam_p / fac) * Ik[r]
            if (k, r) in unk_idx:
                freq_unk[(k, r)] = coeff
            else:
                ck_const += coeff * get_Z_abs(k, r, 7.5)
        freq_const[k] = ck_const

    return freq_const, freq_unk, pt_err

def run_arb_central_enclosure():
    print("2. Enclosing central Kloosterman values Z_{k,1}(1/2) via python-flint ARB...")
    # Build rows for each pair (+j_abs, -j_abs) and d in (6, 3, 2)
    err_red_tail = Q_tail_bound(math.sqrt(3.0) / 2.0, K_RED + 1)
    for j_abs in range(1, N_UNK + 1):
        for d_idx, d_val in enumerate(D_LIST):
            flint.ctx.dps = 130  # High precision ONLY for low-side alternating series!
            y_v = arb(1) / arb(d_val * j_abs)
            sqy = y_v.sqrt()
            lam = arb(2) * arb.pi() * arb(d_val * j_abs)
            lam_f = float(lam.upper())
            R_low = int(lam_f * 3.1) + 28
            G_grid = 10 * d_val * j_abs
            err_alias = Q_tail_bound(1.0 / (d_val * j_abs), G_grid - j_abs)
            err_low_r = float((arb(2) * arb.pi() * (lam ** (R_low + 1)) / arb(math.factorial(R_low + 1)) / (arb(1) - lam / arb(R_low + 2))).upper()) * float(sqy.upper())

            row_pos = ks_unk.index(j_abs) * 3 + d_idx
            row_neg = ks_unk.index(-j_abs) * 3 + d_idx

            for j_val, row_i in ((j_abs, row_pos), (-j_abs, row_neg)):
                w_j = arb(2) * arb.pi() * arb(j_val) * y_v
                Ij = compute_Ir_list(w_j, R_low, high_prec=True)
                if j_val == 1:
                    b_sys[row_i, 0] += sqy * (-arb(2) * arb.pi() * y_v).exp()
                A_sys[row_i, unk_idx[(j_val, 0)]] -= sqy * Ij[0]
                A_sys[row_i, unk_idx[(j_val, 1)]] -= sqy * (-lam) * Ij[1]
                A_sys[row_i, unk_idx[(j_val, 2)]] -= sqy * (lam * lam / arb(2)) * Ij[2]
                fac = arb(2)
                lam_p = lam * lam
                for r in range(3, R_low + 1):
                    fac *= arb(r)
                    lam_p *= (-lam)
                    b_sys[row_i, 0] += sqy * (lam_p / fac) * Ij[r] * get_Z_abs(j_val, r, lam_f)
                b_sys[row_i, 0] += arb(0, err_low_r + err_alias + err_red_tail)

            # Switch to 68-digit ARB for reduced side (eliminates |w|<=53 recurrence loss cleanly!)
            flint.ctx.dps = 68
            y_v_fast = arb(1) / arb(d_val * j_abs)
            inv_G = arb(1) / arb(G_grid)
            two_pi = arb(2) * arb.pi()
            for h in range(G_grid // 2 + 1):
                mult = arb(1) if (h == 0 or 2 * h == G_grid) else arb(2)
                w_pt = mult * inv_G
                x_f = Fraction(h, G_grid)
                u_r, y_r = reduce_tau_exact(x_f, y_v_fast)
                f_const, f_unk, pt_err = eval_reduced_point_coeffs(u_r, y_r)
                x_a = arb(h) / arb(G_grid)
                for j_val, row_i in ((j_abs, row_pos), (-j_abs, row_neg)):
                    b_sys[row_i, 0] += arb(0, float(w_pt.upper()) * pt_err)
                    for k, c_val in f_const.items():
                        cos_v = (two_pi * (arb(k) * u_r - arb(j_val) * x_a)).cos()
                        b_sys[row_i, 0] -= w_pt * c_val * cos_v
                    for (k, r), u_val in f_unk.items():
                        cos_v = (two_pi * (arb(k) * u_r - arb(j_val) * x_a)).cos()
                        A_sys[row_i, unk_idx[(k, r)]] += w_pt * u_val * cos_v
        print(f"   Built ARB equations for |j|={j_abs}/{N_UNK}", flush=True)

    # Rigorous ARB linear solve A_sys * x = b_sys at 68 digits
    flint.ctx.dps = 68
    x_sol = A_sys.solve(b_sys)
    out_z = {}
    for k_v in ks_unk:
        val = x_sol[unk_idx[(k_v, 0)], 0]
        out_z[k_v] = val
        print(f"   Z_{{{k_v:+d}, 1}}(1/2) in [{float(val.lower()):.9f}, {float(val.upper()):.9f}] (rad={float(val.rad()):.2e})")

    # Cross-check with exact Z_{k,1}(3/2) (r=1) and Z_{k,1}(5/2) (r=2) vs direct sum!
    max_aux_mismatch = 0.0
    for k_v in ks_unk:
        for r_chk in (1, 2):
            sol_r = x_sol[unk_idx[(k_v, r_chk)], 0]
            dir_r = get_Z_abs(k_v, r_chk)
            assert sol_r.overlaps(dir_r), f"Auxiliary r={r_chk} overlap failed for k={k_v}: {sol_r} vs {dir_r}"
            max_aux_mismatch = max(max_aux_mismatch, abs(float(sol_r.mid()) - float(dir_r.mid())))
    print(f"   All 16 auxiliary (r=1,2) balls overlap direct Dirichlet sums! (max mid diff = {max_aux_mismatch:.2e})")
    return out_z

if _ARGS.use_cached_arb and (ROOT / "code" / "verification_summary.json").is_file():
    print("2. Loading cached ARB central Kloosterman enclosures from verification_summary.json (--use-cached-arb)...")
    flint.ctx.dps = 68
    _prev = json.loads((ROOT / "code" / "verification_summary.json").read_text(encoding="utf-8"))
    Z_central = {int(k): arb(v["mid"], v["rad"]) for k, v in _prev["central_kloosterman_arb"].items()}
else:
    Z_central = run_arb_central_enclosure()

R1_spin2_arb = Z_central[2] + Z_central[-2] - Z_central[1] - Z_central[-1]
H1_arb = Z_central[1] + Z_central[-1]
H2_arb = Z_central[2] + Z_central[-2]
H3_arb = Z_central[3] + Z_central[-3]
H4_arb = Z_central[4] + Z_central[-4]
print(f"   R_1(J=2) in [{float(R1_spin2_arb.lower()):.10f}, {float(R1_spin2_arb.upper()):.10f}]")
print(f"   H_1 = Z_{{1,1}} + Z_{{-1,1}} in [{float(H1_arb.lower()):.8f}, {float(H1_arb.upper()):.8f}]")

# Verify against Q03 reported values:
# Z_{1,1}(1/2) ~ 1.9719811, Z_{1,-1}(1/2) ~ 5.326617843, Z_{2,1}(1/2) ~ 2.2075427, Z_{2,-1}(1/2) ~ 5.031734808
assert 1.9719 < float(Z_central[1].mid()) < 1.9721
assert 5.3265 < float(Z_central[-1].mid()) < 5.3267
assert 2.2074 < float(Z_central[2].mid()) < 2.2077
assert 5.0316 < float(Z_central[-2].mid()) < 5.0319
assert -0.05935 < float(R1_spin2_arb.mid()) < -0.05930

# ==============================================================================
# 2. High-Precision Edge Evaluator F_j(0) (mpmath, 55 digits) & Theorem Verifications
# ==============================================================================
print("3. Verifying Theorems 1-21 (X_c, X_c1, X_min, Y_J, T_m, W_m, j=487, X_dagger, X_0, 19->25)...")
mp.mp.dps = 60

Z_C_MP = {k: mp.mpf(v.mid().str(50, radius=False)) for k, v in Z_central.items()}
H_MP = {j: Z_C_MP[j] + Z_C_MP[-j] for j in (1, 2, 3, 4)}

# Precompute Kloosterman sums up to M=64 for fast evaluation
KLOO_MP = {}
def get_S_mp(j: int, k: int, s: int):
    key = (j, k, s)
    if key not in KLOO_MP:
        KLOO_MP[key] = kloosterman_mp(j, k, s)
    return KLOO_MP[key]

def Cq_mp(q, j):
    if q <= 0:
        return mp.mpf(1)
    return mp.cosh(4 * mp.pi * mp.sqrt(q * j))

def fq_mp(q, j):
    if q <= 0:
        return mp.mpf(0)
    return mp.cosh(4 * mp.pi * mp.sqrt(q * j)) - 1

# Exact Taylor-Dirichlet evaluator for j=1, X<=40:
# sum_{s>=1} (S(1,k;s)/s) * (cosh(4*pi*sqrt(q)/s) - 1) = sum_{r=1}^R (16*pi^2*q)^r / (2r)! * Z_{1,k}(r+1/2)
# Uses ARB-solved Z_{k,1}(3/2) & Z_{k,1}(5/2) for |k|<=4 (1e-7 exact!) and exact 1/zeta(2r+1) for k=0!
Z1K_SERIES_CACHE = {}
def get_Z1k_mp(k: int, r: int):
    key = (k, r)
    if key in Z1K_SERIES_CACHE:
        return Z1K_SERIES_CACHE[key]
    if k == 0:
        val = 1 / mp.zeta(2 * r + 1)
        Z1K_SERIES_CACHE[key] = val
        return val
    # For |k|<=N_UNK and r in (1,2), use the rigorous ARB direct sum midpoint (matches x_sol to ~7e-7!)
    if abs(k) <= N_UNK and r in (1, 2):
        flint.ctx.dps = 68
        val = mp.mpf(get_Z_abs(k, r).mid().str(30, radius=False))
        Z1K_SERIES_CACHE[key] = val
        return val
    M_c = 256 if r == 1 else (96 if r == 2 else (40 if r == 3 else (20 if r <= 5 else (10 if r <= 12 else 6))))
    tot = mp.mpf(0)
    for m in range(1, M_c + 1):
        tot += get_S_mp(1, k, m) / (mp.mpf(m) ** (2 * r + 1))
    Z1K_SERIES_CACHE[key] = tot
    return tot

def row_series_j1_mp(q, k_in: int, R_terms: int = 85):
    if q <= 0:
        return mp.mpf(0)
    z = 16 * (mp.pi ** 2) * mp.mpf(q)
    zp = mp.mpf(1)
    fac = mp.mpf(1)
    tot = mp.mpf(0)
    for r in range(1, R_terms + 1):
        zp *= z
        fac *= (2 * r - 1) * (2 * r)
        term = (zp / fac) * get_Z1k_mp(k_in, r)
        tot += term
        if r > 20 and abs(term) < mp.mpf("1e-35") * max(mp.mpf(1), abs(tot)):
            break
    return tot

def edge_sum_mp(X, j: int, seeds, M_mod: int = 32, R_const=None):
    """Evaluate F_j(0) for vacuum + seeds=[(q, r, w), ...].
    For j=1 and X<=40, uses the exact Taylor-Dirichlet series in Z_{1,k}(r+1/2) (eliminates slow s^{-3} tail!).
    """
    X = mp.mpf(X)
    tot = mp.mpf(0) if R_const is None else mp.mpf(R_const)
    if j == 1 and X <= 40:
        # Vacuum rows: (X,X;1), (X-1,X-1;1), (X,X-1;-1), (X-1,X;-1)
        # Note k_in = r - q: (0, 0, -1, +1) -> s=1 cancels identically in the series too!
        zX = 16 * (mp.pi ** 2) * X
        zXm1 = 16 * (mp.pi ** 2) * (X - 1)
        pX, pXm1, fac = mp.mpf(1), mp.mpf(1), mp.mpf(1)
        for r in range(1, 95):
            pX *= zX
            pXm1 *= zXm1
            fac *= (2 * r - 1) * (2 * r)
            z0 = get_Z1k_mp(0, r)
            zm = get_Z1k_mp(-1, r)
            zp = get_Z1k_mp(1, r)
            term = ((z0 - zm) * pX + (z0 - zp) * pXm1) / fac
            tot += term
            if r > 24 and abs(term) < mp.mpf("1e-35") * max(mp.mpf(1), abs(tot)):
                break
        for q, r_p, w in seeds:
            if q > 0:
                tot += w * row_series_j1_mp(q, int(round(float(r_p - q))), 95)
        return tot
    # Direct sum over s for j >= 2 or large X (exponentially fast!)
    for s in range(2, M_mod + 1):
        s0 = get_S_mp(j, 0, s)
        sp = get_S_mp(j, 1, s)
        sm = get_S_mp(j, -1, s)
        fX = fq_mp(X / (s * s), j)
        fXm1 = fq_mp((X - 1) / (s * s), j)
        tot += ((s0 - sm) * fX + (s0 - sp) * fXm1) / s
    for q, r, w in seeds:
        k_in = int(round(float(r - q)))
        for s in range(1, M_mod + 1):
            tot += w * get_S_mp(j, k_in, s) * fq_mp(q / (s * s), j) / s
    return tot

def pair_R_const(j: int, J: int):
    # Vacuum gives -H_j; pair (p, p-J; 1) + (p-J, p; 1) gives sum_{l|(j,J)} H_{jJ/l^2}
    if J == 1:
        return mp.mpf(0)  # Exact algebraic cancellation!
    if j == 1 and J in H_MP:
        return H_MP[J] - H_MP[1]
    return mp.mpf(0)

# 2a. Spin-2 detachment corner X_c (Thm. 6) & Spin-1 corner X_{c,1} (Thm. 9)
def F1_spin2_at_p(X, p, M=40):
    return edge_sum_mp(X, 1, [(p, p - 2, 1), (p - 2, p, 1)], M_mod=M, R_const=H_MP[2] - H_MP[1])

def F1_spin1_at_p(X, p, M=40):
    return edge_sum_mp(X, 1, [(p, p - 1, 1), (p - 1, p, 1)], M_mod=M, R_const=mp.mpf(0))

X_c = mp.findroot(lambda x: F1_spin2_at_p(x, mp.mpf(2), M=48), (mp.mpf("7.755"), mp.mpf("7.756")), solver="secant")
X_c_noR = mp.findroot(lambda x: edge_sum_mp(x, 1, [(mp.mpf(2), mp.mpf(0), 1), (mp.mpf(0), mp.mpf(2), 1)], M_mod=48, R_const=0),
                      (mp.mpf("7.755"), mp.mpf("7.756")), solver="secant")
X_c1 = mp.findroot(lambda x: F1_spin1_at_p(x, mp.mpf(1), M=48), (mp.mpf("3.88"), mp.mpf("3.89")), solver="secant")

# Right derivative of p_2 at X_c: -dF1/dX / dF1/dp
eps_d = mp.mpf("1e-10")
dF_dX_Xc = (F1_spin2_at_p(X_c + eps_d, 2, 48) - F1_spin2_at_p(X_c - eps_d, 2, 48)) / (2 * eps_d)
dF_dp_Xc = (F1_spin2_at_p(X_c, 2 + eps_d, 48) - F1_spin2_at_p(X_c, 2 - eps_d, 48)) / (2 * eps_d)
slope_p2_Xc = -dF_dX_Xc / dF_dp_Xc

print(f"   X_c    = {mp.nstr(X_c, 15)} (c_c = {mp.nstr(1 + 24*X_c, 14)}, slope = {mp.nstr(slope_p2_Xc, 12)})")
print(f"   X_c(0) = {mp.nstr(X_c_noR, 15)} (without R_1)")
print(f"   X_{{c,1}} = {mp.nstr(X_c1, 15)}")
assert abs(float(X_c) - 7.7557713479264) < 1e-8
assert abs(float(slope_p2_Xc) - 0.257998138079) < 1e-6
assert abs(float(X_c1) - 3.88661855399) < 1e-7

# Crossings X_{c,J} for J = 2..8 (Thm. 7)
crossings_J = {}
for J_v in range(2, 9):
    rc = (H_MP[J_v] - H_MP[1]) if J_v in H_MP else mp.mpf(0)
    guess = 4 * J_v - (2 * mp.log(2) / mp.pi) * mp.sqrt(J_v) + mp.mpf("0.5")
    x_root = mp.findroot(lambda x: edge_sum_mp(x, 1, [(mp.mpf(J_v), mp.mpf(0), 1), (mp.mpf(0), mp.mpf(J_v), 1)], M_mod=24, R_const=rc),
                         (guess - mp.mpf("0.05"), guess + mp.mpf("0.05")), solver="secant")
    crossings_J[J_v] = float(x_root)

# 2b. Scalar threshold n_*(X) & interior minimum X_min (Thms. 3 & 8)
def n_star_at(X, j: int = 1, M: int = 40):
    X = mp.mpf(X)
    # Vacuum + (-H_j) + n * scalar_response(A) = 0 -> n = -vac_with_const / scalar_resp
    Rc = -H_MP[j] if j in H_MP else mp.mpf(0)
    vac = edge_sum_mp(X, j, [], M_mod=M, R_const=Rc)
    if j == 1 and X <= 40:
        resp = row_series_j1_mp(X / 4, 0, 95)
    else:
        resp = sum(get_S_mp(j, 0, s) * fq_mp(X / (4 * s * s), j) / s for s in range(1, M + 1))
    return -vac / resp

# Minimize n_star_at(X, 1) via golden section / derivative zero near 1.923235
def dn_star(x):
    h = mp.mpf("1e-9")
    return (n_star_at(x + h, 1, 48) - n_star_at(x - h, 1, 48)) / (2 * h)

X_min_sc = mp.findroot(dn_star, (mp.mpf("1.923"), mp.mpf("1.924")), solver="secant")
n_min_sc = n_star_at(X_min_sc, 1, 48)
n_at_1 = n_star_at(1, 1, 48)
n_at_36 = n_star_at(36, 1, 48)
n_at_100 = n_star_at(100, 1, 40)
print(f"   X_min = {mp.nstr(X_min_sc, 14)}, n_*(X_min) = {mp.nstr(n_min_sc, 14)}, n_*(1) = {mp.nstr(n_at_1, 12)}, n_*(36) = {mp.nstr(n_at_36, 12)}")
assert abs(float(X_min_sc) - 1.923235242) < 1e-6
assert abs(float(n_min_sc) - 1.1443903036) < 1e-7
assert abs(float(n_at_1) - 1.219646416) < 1e-6
assert abs(float(n_at_36) - 1.5902079455) < 1e-6

# 2c. Dimension-gap switches Y_J vs P^{-1}(J+1/2) (Thm. 10)
def P_of_X(X):
    X = mp.mpf(X)
    tgt = fq_mp(X / 4, 1) + fq_mp((X - 1) / 4, 1) + 1
    return (mp.acosh(tgt) / (4 * mp.pi)) ** 2

dim_switches = []
for J_v in range(1, 11):
    h_v = mp.mpf(J_v) + mp.mpf("0.5")
    X0_j = mp.findroot(lambda x: P_of_X(x) - h_v, (4 * h_v - 1.5, 4 * h_v), solver="secant")
    rc = (H_MP[J_v] - H_MP[1]) if J_v in H_MP else mp.mpf(0)
    Y_j = mp.findroot(lambda x: edge_sum_mp(x, 1, [(h_v, mp.mpf("0.5"), 1), (mp.mpf("0.5"), h_v, 1)], M_mod=28, R_const=rc),
                      (X0_j - mp.mpf("0.01"), X0_j), solver="secant")
    P_Yj = P_of_X(Y_j)
    # Leading eq (18) bias and parity residual
    x0_v = 2 * mp.pi * mp.sqrt(X0_j)
    xp0_v = 2 * mp.pi * mp.sqrt(X0_j - 1)
    Cp_h = 2 * mp.pi * mp.sinh(4 * mp.pi * mp.sqrt(h_v)) / mp.sqrt(h_v)
    vac_terms = (mp.cosh(2 * x0_v / 3) - 1) + mp.mpf("0.5") * (mp.cosh(x0_v / 2) - mp.cosh(xp0_v / 2))
    parity_res = (Cp_h * (h_v - P_Yj) - vac_terms) / fq_mp(h_v / 4, 1)
    dim_switches.append({
        "J": J_v, "Y_J": float(Y_j), "X0": float(X0_j),
        "h_minus_P": float(h_v - P_Yj),
        "asymp_bias": float((2 ** (-2.0 / 3.0)) * mp.sqrt(h_v) / (2 * mp.pi) * mp.exp(-4 * mp.pi * mp.sqrt(h_v) / 3)),
        "parity_res": float(parity_res),
    })
print(f"   Y_1 = {dim_switches[0]['Y_J']:.10f} vs X_0(3/2) = {dim_switches[0]['X0']:.10f}")
assert abs(dim_switches[0]["Y_J"] - 5.8210373528) < 1e-6
assert abs(dim_switches[1]["Y_J"] - 9.6956314440) < 1e-6

# 2d. Two distinct spins: T_m, W_m (Thm. 11), delayed failure j=487 (Thm. 13), isolated j=487 (Thm. 14)
def E_m_mp(X, p, m_spin: int, M=24):
    # Pairs (m, p) and (m-1, p-1/2)
    q = p - mp.mpf("0.5")
    seeds = [(p, p - m_spin, 1), (p - m_spin, p, 1), (q, q - (m_spin - 1), 1), (q - (m_spin - 1), q, 1)]
    rc = (H_MP[m_spin] if m_spin in H_MP else 0) + (H_MP[m_spin - 1] if (m_spin - 1) in H_MP else 0) - H_MP[1]
    return edge_sum_mp(X, 1, seeds, M_mod=M, R_const=rc)

two_trans = []
for m_v in range(2, 9):
    T_m = mp.findroot(lambda x: E_m_mp(x, mp.mpf(m_v), m_v, 28), (4 * m_v - 0.5, 4 * m_v - 0.08), solver="secant")
    W_m = mp.findroot(lambda x: E_m_mp(x, mp.mpf(m_v) + mp.mpf("0.5"), m_v, 28), (4 * m_v + 1.5, 4 * m_v + 1.92), solver="secant")
    two_trans.append({"m": m_v, "T_m": float(T_m), "W_m": float(W_m)})
print(f"   T_2 = {two_trans[0]['T_m']:.10f}, W_2 = {two_trans[0]['W_m']:.10f}")
assert abs(two_trans[0]["T_m"] - 7.8332516620) < 1e-6
assert abs(two_trans[0]["W_m"] - 9.8097045699) < 1e-6

# Delayed first failure at X=16, spins 1 & 2, p = q = 3.99 (check odd j = 1..505)
def edge_12_fast(X, p, q, j: int, M: int = 8):
    # Spin 1 at p, spin 2 at q; continued term for odd j is H_{2j} (tiny vs C_A(j) at j>=1)
    seeds = [(p, p - 1, 1), (p - 1, p, 1), (q, q - 2, 1), (q - 2, q, 1)]
    rc = H_MP[2] if (j == 1) else mp.mpf(0)
    return edge_sum_mp(X, j, seeds, M_mod=M, R_const=rc)

delayed_js = list(range(1, 507, 2))
delayed_vals = [float(edge_12_fast(16, mp.mpf("3.99"), mp.mpf("3.99"), j, 8) / Cq_mp(4, j)) for j in delayed_js]
first_neg_j = next(j for j, v in zip(delayed_js, delayed_vals) if v < 0)
print(f"   Delayed first failure (X=16, p=q=3.99): j = {first_neg_j} (val@485={delayed_vals[242]:+.6e}, val@487={delayed_vals[243]:+.6e})")
assert first_neg_j == 487

# Isolated single exception at X=16, N=487 (Eq. 27 of Theorem 14)
mp.mp.dps = 80
s_iso = mp.sqrt(487)
aA16 = 4 * mp.pi * mp.sqrt(4)
aB16 = 4 * mp.pi * mp.sqrt(mp.mpf("3.75"))
aAm1_16 = 4 * mp.pi * mp.sqrt(3)
kap16 = aA16 - aB16
d16 = aB16 - aAm1_16
h_iso = mp.exp(-d16 * s_iso) / s_iso
x_iso = ((d16 + 1 / s_iso) / kap16) * h_iso * mp.exp(-kap16 * s_iso)
g_iso = x_iso * mp.exp(kap16 * s_iso) + h_iso
y_iso = g_iso + h_iso / (s_iso ** 3)
p_iso = (mp.sqrt(4) + x_iso / (4 * mp.pi)) ** 2
q_iso = (mp.sqrt(mp.mpf("3.75")) - y_iso / (4 * mp.pi)) ** 2
iso_js = list(range(475, 501, 2))
iso_vals = [float(edge_12_fast(16, p_iso, q_iso, j, 6) / Cq_mp(4, j)) for j in iso_js]
print(f"   Isolated N=487 (Thm. 14): 485={iso_vals[5]:+.4e}, 487={iso_vals[6]:+.4e}, 489={iso_vals[7]:+.4e}")
assert iso_vals[5] > 0 and iso_vals[6] < 0 and iso_vals[7] > 0

# 2e. Boundary switch (x_3, y_3) at X=16 & Theorem 16 transition X_dagger
mp.mp.dps = 70
X_dagger = (6066 + mp.sqrt(6066 ** 2 - 4 * 385 * (135 ** 2))) / 770
print(f"   X_dagger = {mp.nstr(X_dagger, 15)}")
assert abs(float(X_dagger) - 11.71510775601348) < 1e-10

def F_xy_12(X, x_v, y_v, j: int, M: int = 16):
    X = mp.mpf(X)
    p = (mp.sqrt(X / 4) + x_v / (4 * mp.pi)) ** 2
    q = (mp.sqrt((X - 1) / 4) - y_v / (4 * mp.pi)) ** 2
    return edge_12_fast(X, p, q, j, M)

# Solve simultaneous zero (x_3, y_3) for j=3, 5 at X=16
def solve_switch_12(X, j: int, M: int = 16):
    X = mp.mpf(X)
    aA = 4 * mp.pi * mp.sqrt(X / 4)
    aB = 4 * mp.pi * mp.sqrt((X - 1) / 4)
    aAm1 = 4 * mp.pi * mp.sqrt(X / 4 - 1)
    kap = aA - aB
    dv = aB - aAm1
    b, c = mp.sqrt(j), mp.sqrt(j + 2)
    hb, hc = mp.exp(-dv * b) / b, mp.exp(-dv * c) / c
    xh = (hb - hc) / (mp.exp(kap * c) - mp.exp(kap * b))
    yh = hb + mp.exp(kap * b) * xh
    sol = mp.findroot(lambda xv, yv: (F_xy_12(X, xv, yv, j, M) * mp.exp(-aAm1 * b),
                                      F_xy_12(X, xv, yv, j + 2, M) * mp.exp(-aAm1 * c)),
                      (xh, yh))
    return sol[0], sol[1], xh, yh

x3_16, y3_16, xh3_16, yh3_16 = solve_switch_12(16, 3, 18)
print(f"   X=16 switch (3,5): x_3 = {mp.nstr(x3_16, 12)}, y_3 = {mp.nstr(y3_16, 12)}")
assert abs(float(x3_16) - 0.0026572337489) < 1e-8
assert abs(float(y3_16) - 0.0176608563766) < 1e-7

# Theorem 16 scaled corrections across odd j = 9..49 at X = 10, X_dagger, 16
thm16_data = {}
for lbl, Xv in [("10", mp.mpf(10)), ("X_dagger", X_dagger), ("16", mp.mpf(16))]:
    aA = 4 * mp.pi * mp.sqrt(Xv / 4)
    aB = 4 * mp.pi * mp.sqrt((Xv - 1) / 4)
    aAm1 = 4 * mp.pi * mp.sqrt(Xv / 4 - 1)
    aX3 = 4 * mp.pi * mp.sqrt(Xv) / 3
    kap = aA - aB
    dv = aB - aAm1
    lam = dv + kap
    Gam = aAm1 - aX3
    pts = []
    for j in (9, 13, 17, 21, 25, 29, 33, 39, 43):
        xj, yj, xhj, _ = solve_switch_12(Xv, j, 10)
        del_j = xj / xhj - 1
        b = mp.sqrt(j)
        if lbl in ("10", "X_dagger"):
            sc = dv * mp.exp(Gam * b) * del_j / b
        else:
            sc = 2 * (kap ** 2) * dv * b * mp.exp(dv * b) * del_j / (lam ** 2)
        pts.append((j, float(sc)))
    thm16_data[lbl] = pts

# 2f. Reversed spin assignment (spin 2 at p, spin 1 at q): X_0, skipping switch 19->25 at X=9.04, failure counts
def edge_rev_mp(X, x_v, y_v, j: int, M: int = 16):
    X = mp.mpf(X)
    p = (mp.sqrt(X / 4) + x_v / (4 * mp.pi)) ** 2
    q = (mp.sqrt((X - 1) / 4) - y_v / (4 * mp.pi)) ** 2
    seeds = [(p, p - 2, 1), (p - 2, p, 1), (q, q - 1, 1), (q - 1, q, 1)]
    rc = H_MP[2] if (j == 1) else mp.mpf(0)
    return edge_sum_mp(X, j, seeds, M_mod=M, R_const=rc)

X_0_rev = mp.findroot(lambda x: edge_rev_mp(x, 0, 0, 1, 32), (mp.mpf("9.023"), mp.mpf("9.025")), solver="secant")
print(f"   Reversed X_0 = {mp.nstr(X_0_rev, 14)}")
# Exact root with true continued constant R_1 = +H_2 (vacuum -H_1 + spin-1 +H_1 + spin-2 +H_2 = +H_2)
assert abs(float(X_0_rev) - 9.023881467) < 1e-6

# Theorem 20 witness at X=9.04, (u,v) = (4.38, 9.74)
x_w20, y_w20 = mp.mpf("4.38e-14"), mp.mpf("9.74e-12")
D904 = (mp.mpf("9.04") - 1) / 4 - 1
rev_ex_js = list(range(1, 37, 2))
rev_ex_vals = [float(edge_rev_mp(mp.mpf("9.04"), x_w20, y_w20, j, 10) / Cq_mp(D904, j)) for j in rev_ex_js]
neg_rev20 = [j for j, v in zip(rev_ex_js, rev_ex_vals) if v < 0]
print(f"   Reversed Thm. 20 witness (X=9.04): negative odd spins = {neg_rev20} (19={rev_ex_vals[9]:+.5f}, 21={rev_ex_vals[10]:+.5f}, 23={rev_ex_vals[11]:+.5f}, 25={rev_ex_vals[12]:+.5f})")
assert neg_rev20 == [19, 25]

# Exact tie (19, 25) at X=9.04
sol_1925 = mp.findroot(
    lambda u, v: (edge_rev_mp(mp.mpf("9.04"), u * mp.mpf("1e-14"), v * mp.mpf("1e-12"), 19, 10) / Cq_mp(D904, 19),
                  edge_rev_mp(mp.mpf("9.04"), u * mp.mpf("1e-14"), v * mp.mpf("1e-12"), 25, 10) / Cq_mp(D904, 25)),
    (mp.mpf("4.379"), mp.mpf("9.653"))
)
u_tie1925, v_tie1925 = float(sol_1925[0]), float(sol_1925[1])
print(f"   Reversed (19, 25) tie at X=9.04: u=10^14 x = {u_tie1925:.10f}, v=10^12 y = {v_tie1925:.10f}")
assert abs(u_tie1925 - 4.37890749) < 1e-4 and abs(v_tie1925 - 9.65329033) < 1e-4

# Theorem 19 failure counts at X = 9 + eps for eps = 10^{-4}, 10^{-8}, ..., 10^{-28}
eps_cnt_list = [10.0 ** (-k) for k in (4, 6, 8, 12, 16, 20, 24, 28)]
rev_counts_data = []
alpha_19 = 5 * math.pi / 18.0
c_list_5 = [(5 + math.sqrt(5)) / 10.0, 1.0 / math.sqrt(5), (5 - math.sqrt(5)) / 10.0]
def solve_R_rc(r_v, c_v, eps_v):
    lo, hi = 0.1, 200.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if alpha_19 * eps_v * mid * math.exp(r_v * mid) < c_v:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

for ep_f in eps_cnt_list:
    ep_mp = mp.mpf(f"{ep_f:.1e}")
    R1_asym = solve_R_rc(math.pi, 1.0, ep_f)
    N_asym = (R1_asym ** 2) / 12.0 + sum(solve_R_rc(8.0 * math.pi / 5.0, cv, ep_f) ** 2 for cv in c_list_5) / 60.0
    # Direct exact count up to j_max = int(R1_asym^2) + 40
    j_cut = max(35, int(R1_asym ** 2) + 30)
    n_fail = 0
    j_last = 0
    for j in range(1, j_cut + 1, 2):
        # Only eligible j: 1 mod 12, or (7 mod 12 and j mod 5 in {1,2,4})
        if (j % 12 == 1) or (j % 12 == 7 and (j % 5 in (1, 2, 4))):
            val = edge_rev_mp(9 + ep_mp, 0, 0, j, 10 if j <= 13 else 8)
            if val < 0:
                n_fail += 1
                j_last = j
    rev_counts_data.append({"eps": ep_f, "n_fail": n_fail, "j_last": j_last, "N_asym": N_asym, "j_last_asym": R1_asym ** 2})

# ==============================================================================
# 3. Rigorous python-flint ARB Certificates for Thms. 1.8, 1.13, 1.14, 1.18, 1.19, 1.20
#    + Pure-Math Microcanonical Bin Cutoffs (Thms. 1.4 & 1.17)
# ==============================================================================
print("4. Running rigorous python-flint ARB certifications (L_sc, skip 19->25, j=487)...")

def fq_arb(q: arb, j: int) -> arb:
    if float(q.upper()) <= 0:
        return arb(0)
    return (arb(4) * arb.pi() * (q * arb(j)).sqrt()).cosh() - arb(1)

def row_tail_arb(q: arb, j: int, M: int) -> arb:
    """Rigorous tail bound on sum_{s>=M+1} (|S(j,k;s)|/s) f_{q/s^2}(j)."""
    if float(q.upper()) <= 0:
        return arb(0)
    xM = arb(4) * arb.pi() * (q * arb(j)).sqrt() / arb(M + 1)
    return (arb(8) * (arb.pi() ** 2) * q * arb(j) / arb(M)) * xM.cosh()

def R_ball_spin12_arb(j: int) -> arb:
    """Exact algebraic cancellation of vacuum -H_j against spin-1 pair +H_j leaves
    R_j = Z_{j,2}(1/2) + Z_{j,-2}(1/2). Uses ARB H2_arb at j=1 and Thm. 1.5 bound for j>=3."""
    if j == 1:
        return H2_arb
    g = math.gcd(j, 2)
    sig = sum(arb(1) / arb(d) for d in range(1, g + 1) if g % d == 0)
    bnd = arb(8192) * (arb(2 * j)).sqrt() * sig
    return arb(0, float(bnd.upper()))

def eval_rev_arb(Xv: arb, xb: arb, yb: arb, j: int, M: int = 24) -> arb:
    fourpi = arb(4) * arb.pi()
    Av, Bv = Xv / arb(4), (Xv - arb(1)) / arb(4)
    p = (Av.sqrt() + xb / fourpi) ** 2
    q = (Bv.sqrt() - yb / fourpi) ** 2
    tot = R_ball_spin12_arb(j)
    for s in range(2, M + 1):
        s0, sp, sm = kloosterman_arb(j, 0, s), kloosterman_arb(j, 1, s), kloosterman_arb(j, -1, s)
        s2 = arb(s * s)
        tot += ((s0 - sm) * fq_arb(Xv / s2, j) + (s0 - sp) * fq_arb((Xv - arb(1)) / s2, j)) / arb(s)
    tail = arb(2) * row_tail_arb(Xv, j, M) + arb(2) * row_tail_arb(Xv - arb(1), j, M)
    for qs, kin in [(p, -2), (p - arb(2), 2), (q, -1), (q - arb(1), 1)]:
        for s in range(1, M + 1):
            tot += kloosterman_arb(j, kin, s) * fq_arb(qs / arb(s * s), j) / arb(s)
        tail += row_tail_arb(qs, j, M)
    return tot + arb(0, float(tail.upper()))

def eval_12_X16_arb(p: arb, q: arb, j: int, M: int = 12) -> arb:
    X16 = arb(16)
    tot = R_ball_spin12_arb(j)
    for s in range(2, M + 1):
        s0, sp, sm = kloosterman_arb(j, 0, s), kloosterman_arb(j, 1, s), kloosterman_arb(j, -1, s)
        s2 = arb(s * s)
        tot += ((s0 - sm) * fq_arb(X16 / s2, j) + (s0 - sp) * fq_arb((X16 - arb(1)) / s2, j)) / arb(s)
    tail = arb(2) * row_tail_arb(X16, j, M) + arb(2) * row_tail_arb(X16 - arb(1), j, M)
    for qs, kin in [(p, -1), (p - arb(1), 1), (q, -2), (q - arb(2), 2)]:
        for s in range(1, M + 1):
            tot += kloosterman_arb(j, kin, s) * fq_arb(qs / arb(s * s), j) / arb(s)
        tail += row_tail_arb(qs, j, M)
    return tot + arb(0, float(tail.upper()))

# 3a. 240-subinterval ARB verification of L_sc(Y) on [sqrt(3)/2, 6.4] (Thm. 1.8)
flint.ctx.dps = 50
def J_sc_pt_arb(x: arb) -> arb:
    tot = arb(0)
    term = arb(2) * x
    for m in range(1, 30):
        if m > 1:
            term = -term * (arb(4) * x) * arb(m - 1) / (arb(2 * m - 1) * arb(2 * m))
        tot += term
    nxt = abs(term * (arb(4) * x) * arb(29) / (arb(59) * arb(60)))
    return tot + arb(0, float(nxt.upper()))

def J_sc_arb(x: arb) -> arb:
    """Mean-value enclosure: |J_sc'(u)| = |int_0^inf e^{-t} sin(2*sqrt(u*t))/sqrt(u*t) dt| <= 2."""
    xm = arb(x.mid())
    return J_sc_pt_arb(xm) + arb(0, float((arb(2) * arb(x.rad())).upper()))

def L_sc_arb(Y: arb, S_max: int = 40) -> arb:
    s_tot = arb(0)
    for s in range(1, S_max + 1):
        mu_s = mu_mobius(s)
        if mu_s != 0:
            s_tot += arb(mu_s) / arb(s) * J_sc_arb(arb.pi() / (arb(s * s) * Y))
    # Tail s > S_max: |J_sc(x)| <= 2x => sum_{s>S_max} (2*pi / (s^3 Y)) <= pi / (S_max^2 * Y)
    t_bnd = arb.pi() / (arb(S_max * S_max) * Y)
    return arb(4) * Y.sqrt() * (arb(1) - s_tot + arb(0, float(t_bnd.upper())))

y_lo_0 = arb(3).sqrt() / arb(2)
y_hi_0 = arb(64) / arb(10)
n_sub = 240
Lsc_min = 1e9
Lsc_max_le2 = -1e9
Lsc_min_ge4 = 1e9
for idx_s in range(n_sub):
    a_y = y_lo_0 + (y_hi_0 - y_lo_0) * arb(idx_s) / arb(n_sub)
    b_y = y_lo_0 + (y_hi_0 - y_lo_0) * arb(idx_s + 1) / arb(n_sub)
    y_ball = (a_y + b_y) / arb(2) + arb(0, float(((b_y - a_y) / arb(2)).upper()))
    Lv = L_sc_arb(y_ball, S_max=40)
    Lsc_min = min(Lsc_min, float(Lv.lower()))
    if float(b_y.upper()) <= 2.0 + 1e-12:
        Lsc_max_le2 = max(Lsc_max_le2, float(Lv.upper()))
    if float(a_y.lower()) >= 4.0 - 1e-12:
        Lsc_min_ge4 = min(Lsc_min_ge4, float(Lv.lower()))
assert Lsc_min > -5.0 and Lsc_max_le2 < -2.0 and Lsc_min_ge4 > -1.0
print(f"   L_sc 240-interval ARB: min={Lsc_min:.4f} (>-5), max(Y<=2)={Lsc_max_le2:.4f} (<-2), min(Y>=4)={Lsc_min_ge4:.4f} (>-1)")

# 3b. 100-digit ARB certification of Thm. 1.20 (skip 19->25 at X=9.04), Thm. 1.18 (X_0), Thm. 1.19 (j=7 at X=9)
flint.ctx.dps = 100
X904_a = arb(226) / arb(25)
D904_a = (X904_a - arb(1)) / arb(4) - arb(1)
e14_a, e12_a = arb(10) ** (-14), arb(10) ** (-12)
c1_a = (arb(432) / arb(100) * e14_a, arb(956) / arb(100) * e12_a)
c2_a = (arb(444) / arb(100) * e14_a, arb(975) / arb(100) * e12_a)
wit_a = (arb(438) / arb(100) * e14_a, arb(974) / arb(100) * e12_a)
worst_a = (arb(432) / arb(100) * e14_a, arb(975) / arb(100) * e12_a)

skip_arb = {}
for tag, (xv, yv), jlist in [("corner1", c1_a, [19, 25]), ("corner2", c2_a, [19, 25]), ("witness", wit_a, [19, 25])]:
    skip_arb[tag] = {}
    for jv in jlist:
        val = eval_rev_arb(X904_a, xv, yv, jv, M=24) / fq_arb(D904_a, jv)
        skip_arb[tag][str(jv)] = {"lo": float(val.lower()), "hi": float(val.upper())}
assert skip_arb["corner1"]["19"]["lo"] > 0 and skip_arb["corner1"]["25"]["hi"] < 0
assert skip_arb["corner2"]["19"]["hi"] < 0 and skip_arb["corner2"]["25"]["lo"] > 0
assert skip_arb["witness"]["19"]["hi"] < 0 and skip_arb["witness"]["25"]["hi"] < 0

skip_arb["worst_corner_other_odd_min_lo"] = {}
for jv in [1, 3, 5, 7, 9, 11, 13, 15, 17, 21, 23]:
    val = eval_rev_arb(X904_a, worst_a[0], worst_a[1], jv, M=24) / fq_arb(D904_a, jv)
    assert float(val.lower()) > 0, f"Skip ARB worst corner failed at j={jv}"
    skip_arb["worst_corner_other_odd_min_lo"][str(jv)] = float(val.lower())

v_j7_X9_a = eval_rev_arb(arb(9), arb(0), arb(0), 7, M=24)
v_j1_901_a = eval_rev_arb(arb(901) / arb(100), arb(0), arb(0), 1, M=28)
v_j1_904_a = eval_rev_arb(X904_a, arb(0), arb(0), 1, M=28)
assert float(v_j7_X9_a.upper()) < 0 and float(v_j1_901_a.upper()) < 0 and float(v_j1_904_a.lower()) > 0
print(f"   Thm. 1.20 100-digit ARB PASS! Corner1 (19>0,25<0), Corner2 (19<0,25>0), Witness (19,25<0), all 11 other odd j<27 >0!")

# 3c. 120-digit ARB certification of X=16, j=487 (Thm. 1.13 delayed all odd 1..485>0, 487<0; Thm. 1.14 isolated 485,487,489)
flint.ctx.dps = 120
fourpi_a = arb(4) * arb.pi()
p399_a = arb(399) / arb(100)
del_min_odd_lo = 1e9
for jv in range(1, 487, 2):
    val = eval_12_X16_arb(p399_a, p399_a, jv, M=10) / (fq_arb(arb(4), jv) + arb(1))
    assert float(val.lower()) > 0, f"Delayed ARB failed at j={jv}: {val}"
    del_min_odd_lo = min(del_min_odd_lo, float(val.lower()))
del_485_a = eval_12_X16_arb(p399_a, p399_a, 485, M=12) / (fq_arb(arb(4), 485) + arb(1))
del_487_a = eval_12_X16_arb(p399_a, p399_a, 487, M=12) / (fq_arb(arb(4), 487) + arb(1))
assert float(del_485_a.lower()) > 0 and float(del_487_a.upper()) < 0

s_iso_a = arb(487).sqrt()
aA16_a = fourpi_a * arb(2)
aB16_a = fourpi_a * (arb(15) / arb(4)).sqrt()
aAm1_16_a = fourpi_a * arb(3).sqrt()
kap16_a = aA16_a - aB16_a
d16_a = aB16_a - aAm1_16_a
h_iso_a = (-d16_a * s_iso_a).exp() / s_iso_a
x_iso_a = ((d16_a + arb(1) / s_iso_a) / kap16_a) * h_iso_a * (-kap16_a * s_iso_a).exp()
y_iso_a = x_iso_a * (kap16_a * s_iso_a).exp() + h_iso_a + h_iso_a / (s_iso_a ** 3)
p_iso_a = (arb(2) + x_iso_a / fourpi_a) ** 2
q_iso_a = ((arb(15) / arb(4)).sqrt() - y_iso_a / fourpi_a) ** 2
iso_arb = {}
for jv in (485, 487, 489):
    val = eval_12_X16_arb(p_iso_a, q_iso_a, jv, M=10) / (fq_arb(arb(4), jv) + arb(1))
    iso_arb[str(jv)] = {"lo": val.lower().str(12, radius=False), "hi": val.upper().str(12, radius=False)}
assert float(eval_12_X16_arb(p_iso_a, q_iso_a, 487, M=10).upper()) < 0
print(f"   X=16 j=487 120-digit ARB PASS! All 243 odd j<=485 >0 (min={del_min_odd_lo:.4e}), del_487<0, iso_487 in [{iso_arb['487']['lo']}, {iso_arb['487']['hi']}]")

# 3d. Pure-math microcanonical bin-mass zeros w_0(X) (Thm. 1.4) & worst-case strip cutoffs w_j (Thm. 1.17)
mp.mp.dps = 60
def dF_dt_mp(X, j: int, seeds, M_mod=24):
    X = mp.mpf(X)
    tot = mp.mpf(0)
    all_rows = [(X, X, 1), (X - 1, X - 1, 1), (X, X - 1, -1), (X - 1, X, -1)] + list(seeds)
    for q, r, w in all_rows:
        k_in = int(round(float(r - q)))
        for s in range(1, M_mod + 1):
            qs, rs = q / (s * s), r / (s * s)
            sq = mp.sqrt(qs * j) if qs > 0 else mp.mpf(0)
            dCq = 2 * mp.pi * (qs / mp.sqrt(qs * j)) * mp.sinh(4 * mp.pi * sq) if qs > 0 else mp.mpf(0)
            Cq = mp.cosh(4 * mp.pi * sq) if qs > 0 else mp.mpf(1)
            dCr = 8 * (mp.pi ** 2) * rs
            tot += w * get_S_mp(j, k_in, s) * (dCq + Cq * dCr) / s
    return tot

def bin_zero_J(X, J_in: int, M_mod=24):
    X = mp.mpf(X)
    A = X / 4
    seeds = [(A, A - J_in, 1), (A - J_in, A, 1)]
    rc = (H_MP[J_in] - H_MP[1]) if J_in > 1 else mp.mpf(0)
    a_val = edge_sum_mp(X, 1, seeds, M_mod=M_mod, R_const=rc)
    b_val = dF_dt_mp(X, 1, seeds, M_mod=M_mod)
    return -6 * a_val / b_val, a_val, b_val

def worst_strip_wj_X16(j: int, M_mod=16):
    # Worst case (p, q) = (A, 2) = (4, 2) at X = 16 (Thm. 1.17)
    seeds = [(mp.mpf(4), mp.mpf(3), 1), (mp.mpf(3), mp.mpf(4), 1), (mp.mpf(2), mp.mpf(0), 1), (mp.mpf(0), mp.mpf(2), 1)]
    rc = H_MP[2] if j == 1 else mp.mpf(0)
    a_val = edge_sum_mp(16, j, seeds, M_mod=M_mod, R_const=rc)
    b_val = dF_dt_mp(16, j, seeds, M_mod=M_mod)
    return float(-6 * a_val / (j * b_val))

w0_J1_34, _, _ = bin_zero_J(34, 1, 32)
w0_J2_34, _, _ = bin_zero_J(34, 2, 32)
strip_js = [1, 3, 5, 7, 9, 11, 13, 15]
strip_wj = [worst_strip_wj_X16(jv, 14) for jv in strip_js]
aX16_f = 4.0 * math.pi * 4.0
aB16_f = 4.0 * math.pi * math.sqrt(3.75)
strip_wj_asym = [(3.0 / (4.0 * (math.pi ** 2) * jv)) * math.exp(-(aX16_f - aB16_f) * math.sqrt(jv)) for jv in strip_js]
print(f"   Thm. 1.17 X=16 worst-case cutoffs: w_1={strip_wj[0]:.3e}, w_3={strip_wj[1]:.3e} (< 6e-18: {strip_wj[1] < 6e-18})")
assert strip_wj[1] < 6e-18

# ==============================================================================
# 4. Generate 8 Museum-Grade Pure-Black-Text Vector PDF (+ PNG) Figures
# ==============================================================================
print("5. Generating 8 publication-grade vector PDF (+ PNG) figures...")

def bisect_root_mp(fn, lo, hi, tol=mp.mpf("1e-11"), max_expand=20, max_iter=64):
    """Guaranteed bracketed bisection for monotone plotting curves (immune to huge scales)."""
    lo, hi = mp.mpf(lo), mp.mpf(hi)
    flo, fhi = fn(lo), fn(hi)
    step = hi - lo
    if step <= 0:
        step = mp.mpf("0.5")
    for _ in range(max_expand):
        if flo == 0:
            return lo
        if fhi == 0:
            return hi
        if (flo < 0 and fhi > 0) or (flo > 0 and fhi < 0):
            break
        hi = hi + step
        fhi = fn(hi)
        step *= 1.6
    if not ((flo < 0 and fhi > 0) or (flo > 0 and fhi < 0)):
        # Try expanding lo downward too
        lo0 = lo
        step = max(mp.mpf("0.25"), (hi - lo) * mp.mpf("0.25"))
        for _ in range(max_expand):
            lo0 = lo0 - step
            flo0 = fn(lo0)
            if (flo0 < 0 and fhi > 0) or (flo0 > 0 and fhi < 0):
                lo, flo = lo0, flo0
                break
            step *= 1.5
    assert (flo <= 0 <= fhi) or (flo >= 0 >= fhi), f"Could not bracket root: f({lo})={flo}, f({hi})={fhi}"
    for _ in range(max_iter):
        mid = (lo + hi) / 2
        if hi - lo <= tol * (1 + abs(mid)):
            return mid
        fm = fn(mid)
        if fm == 0:
            return mid
        if (flo < 0 and fm < 0) or (flo > 0 and fm > 0):
            lo, flo = mid, fm
        else:
            hi, fhi = mid, fm
    return (lo + hi) / 2

# --- FIG 1: Central Kloosterman-zeta values & Banach contraction ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
js_c = np.array([1, 2, 3, 4])
z_pos = [float(Z_central[j].mid()) for j in js_c]
z_neg = [float(Z_central[-j].mid()) for j in js_c]
ax1.plot(js_c, z_pos, "o-", color=NAVY, ms=6, lw=2.0, label=r"Positive index $Z_{j,1}(1/2)$")
ax1.plot(js_c, z_neg, "s--", color=CRIMSON, ms=6, lw=2.0, label=r"Negative index $Z_{j,-1}(1/2) = Z_{-j,1}(1/2)$")
for j, zp, zn in zip(js_c, z_pos, z_neg):
    ax1.text(j, zp + 0.18, f"{zp:.3f}", ha="center", va="bottom", fontsize=8.4, color="black")
    ax1.text(j, zn - 0.24, f"{zn:.3f}", ha="center", va="top", fontsize=8.4, color="black")
ax1.set_xticks(js_c)
ax1.set_xlim(0.65, 4.35)
ax1.set_ylim(1.2, 7.15)
ax1.set_xlabel(r"Output spin index $j$")
ax1.set_ylabel(r"Continued central value at $z=1/2$")
ax1.set_title("(a) Enclosed Kloosterman zeta values (Thm. 1.5)")
ax1.legend(loc="upper center", frameon=True, framealpha=0.95, fontsize=8.8)
ax1.grid(alpha=0.22)

ns_c = np.arange(1, 13)
terms_c = [2.0 * (n ** 3) * math.sqrt(5.0 * n) * math.exp(1.0 - 5.0 * n) for n in ns_c]
cum_c = np.cumsum(terms_c)
ax2.semilogy(ns_c, terms_c, "o-", color=NAVY, ms=5, lw=1.9, label=r"Term $2 n^3 \sqrt{5n}\,e^{1-5n}$")
ax2.axhline(row_sum_11, color=TEAL, ls="--", lw=1.8, label=rf"Exact row sum ({row_sum_11:.5f})")
ax2.axhline(0.125, color=CRIMSON, ls=":", lw=1.8, label=r"Real contraction ceiling $1/8 = 0.125$")
ax2.set_xlim(0.7, 12.3)
ax2.set_ylim(1e-21, 1.0)
ax2.set_xlabel(r"Fourier mode index $n$")
ax2.set_ylabel("Weighted operator norm contribution")
ax2.set_title("(b) Uniform Banach contraction (Sec. 2)")
ax2.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=8.8)
ax2.grid(True, which="both", alpha=0.22)
fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig1_kloosterman_central")

# --- FIG 2: Spin-2 detachment corner X_c & higher-spin crossings X_{c,J} ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
Xs_p2 = np.concatenate([np.linspace(2.05, float(X_c), 25), np.linspace(float(X_c), 16.0, 28)])
p2_vals = []
for xv in Xs_p2:
    if xv <= float(X_c):
        p2_vals.append(2.0)
    else:
        r = bisect_root_mp(lambda p: F1_spin2_at_p(mp.mpf(xv), p, 24), mp.mpf("2.0"), max(mp.mpf("2.5"), mp.mpf(xv / 4) + mp.mpf("0.85")))
        p2_vals.append(float(r))
Xs_p1 = np.concatenate([np.linspace(1.05, float(X_c1), 18), np.linspace(float(X_c1), 16.0, 28)])
p1_vals = []
for xv in Xs_p1:
    if xv <= float(X_c1):
        p1_vals.append(1.0)
    else:
        r = bisect_root_mp(lambda p: F1_spin1_at_p(mp.mpf(xv), p, 24), mp.mpf("1.0"), max(mp.mpf("1.5"), mp.mpf(xv / 4) + mp.mpf("0.65")))
        p1_vals.append(float(r))

ax1.plot(Xs_p2, p2_vals, color=NAVY, lw=2.2, label=r"Spin-2 threshold $p_2(X)$ (no bosons)")
ax1.plot(Xs_p1, p1_vals, color=TEAL, ls="--", lw=1.9, label=r"Spin-1 threshold $p_1(X)$ (+2 bosons)")
ax1.plot(Xs_p2, Xs_p2 / 4.0, color=SLATE, ls=":", lw=1.3, label=r"Leading scale $A = X/4$")
ax1.scatter([float(X_c), float(X_c1)], [2.0, 1.0], color=CRIMSON, s=46, zorder=6,
            label=rf"Corners $X_{{c,1}}={float(X_c1):.2f}$, $X_c={float(X_c):.2f}$")
ax1.set_xlim(1.0, 16.2)
ax1.set_ylim(0.7, 5.2)
ax1.set_xlabel(r"Reduced central charge $X = (c-1)/24$")
ax1.set_ylabel(r"Critical polarity $p_J(X)$")
ax1.set_title("(a) Finite-charge detachment corners (Thms. 1.6, 1.9)")
ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.6)
ax1.grid(alpha=0.22)

Js_cr = np.array(sorted(crossings_J.keys()), dtype=float)
defs_cr = 4.0 * Js_cr - np.array([crossings_J[int(j)] for j in Js_cr])
J_fine = np.linspace(2.0, 8.2, 120)
asym_cr = (2.0 * math.log(2.0) / math.pi) * np.sqrt(J_fine) - 0.5 - (math.log(2.0) ** 2) / (4.0 * math.pi ** 2)
ax2.plot(J_fine, asym_cr, "--", color=CRIMSON, lw=1.9, label=r"Theorem 1.7 asymptotics $\frac{2\log 2}{\pi}\sqrt{J}-\frac{1}{2}-\frac{(\log 2)^2}{4\pi^2}$")
ax2.plot(Js_cr, defs_cr, "o-", color=NAVY, ms=5.5, lw=1.8, label=r"Exact crossings $4J - X_{c,J}$")
ax2.set_xlim(1.7, 8.3)
ax2.set_ylim(0.05, 0.90)
ax2.set_xlabel(r"Input seed spin $J$")
ax2.set_ylabel(r"Detachment advance $4J - X_{c,J}$")
ax2.set_title("(b) Sequence of detachment crossings (Thm. 1.7)")
ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.6)
ax2.grid(alpha=0.22)
fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig2_spin2_corner_and_crossings")

# --- FIG 3: BOSW (6.16) Scalar threshold & unique interior minimum ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
Xs_sc = np.geomspace(1.0, 80.0, 55)
n1_sc = [float(n_star_at(x, 1, 28)) for x in Xs_sc]
n3_sc = [float(n_star_at(x, 3, 20)) for x in Xs_sc]
n5_sc = [float(n_star_at(x, 5, 16)) for x in Xs_sc]
asym_sc = [2.0 - math.pi / math.sqrt(x) for x in Xs_sc]
ax1.semilogx(Xs_sc, n1_sc, color=NAVY, lw=2.2, label=r"Binding spin-1 threshold $n_*(X)$")
ax1.semilogx(Xs_sc, n3_sc, color=TEAL, ls="--", lw=1.7, label=r"Spin-3 zero (strictly below $n_*$)")
ax1.semilogx(Xs_sc, n5_sc, color=AMBER, ls="-.", lw=1.6, label=r"Spin-5 zero (strictly below $n_*$)")
ax1.semilogx(Xs_sc[12:], asym_sc[12:], color=CRIMSON, ls=":", lw=1.8, label=r"Asymptotic $2 - \pi/\sqrt{X}$ (Thm. 1.3)")
ax1.axhline(2.0, color="black", ls="-", lw=0.8, alpha=0.5)
ax1.set_xlim(1.0, 80.0)
ax1.set_ylim(0.75, 2.38)
ax1.set_xlabel(r"Reduced central charge $X = (c-1)/24$")
ax1.set_ylabel(r"Critical scalar multiplicity $n$")
ax1.set_title("(a) BOSW (6.16) scalar threshold (Thms. 1.3, 1.8)")
ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.3)
ax1.grid(True, which="both", alpha=0.22)

Xs_zm = np.linspace(1.0, 4.5, 45)
n1_zm = [float(n_star_at(x, 1, 32)) for x in Xs_zm]
ax2.plot(Xs_zm, n1_zm, color=NAVY, lw=2.2, label=r"Exact threshold $n_*(X)$")
ax2.scatter([float(X_min_sc)], [float(n_min_sc)], color=CRIMSON, s=55, zorder=6,
            label=rf"Unique min ({float(X_min_sc):.3f}, {float(n_min_sc):.4f})")
ax2.axhline(float(n_at_1), color=TEAL, ls="--", lw=1.4, label=rf"Endpoint $n_*(1)={float(n_at_1):.4f}$")
ax2.axhline(1.15, color=AMBER, ls=":", lw=1.5, label=r"Bounded-interval level $n=1.15$")
ax2.set_xlim(0.95, 4.55)
ax2.set_ylim(1.12, 1.32)
ax2.set_xlabel(r"Reduced central charge $X$")
ax2.set_ylabel(r"Critical scalar multiplicity $n_*(X)$")
ax2.set_title("(b) Interior minimum & charge intervals (Thm. 1.8)")
ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.5)
ax2.grid(alpha=0.22)
fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig3_scalar_minimum_bosw")

# --- FIG 4: Dimension-gap switches Y_J & parity oscillation (Thm. 10) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
# Build exact optimal cost curve D_min(X) across X in (1.05, 22]
X_dim_grid = np.sort(np.unique(np.concatenate([
    np.linspace(1.08, 22.0, 90),
    [float(X_c1), float(X_c)] + [crossings_J[j] for j in (3, 4, 5)] + [d["Y_J"] for d in dim_switches[:5]]
])))
D_opt_vals = []
for xv in X_dim_grid:
    # Check candidate J near P(x)
    Pv = float(P_of_X(xv))
    best_D = 1e9
    for Jc in range(max(1, int(math.floor(Pv)) - 1), min(int(math.ceil(Pv)) + 2, int(xv) + 1)):
        if Jc >= xv:
            continue
        rc = (H_MP[Jc] - H_MP[1]) if Jc in H_MP else mp.mpf(0)
        f_end = edge_sum_mp(mp.mpf(xv), 1, [(mp.mpf(Jc), mp.mpf(0), 1), (mp.mpf(0), mp.mpf(Jc), 1)], M_mod=16, R_const=rc)
        if f_end >= 0:
            pj = float(Jc)
        else:
            r = bisect_root_mp(lambda p: edge_sum_mp(mp.mpf(xv), 1, [(p, p - Jc, 1), (p - Jc, p, 1)], M_mod=16, R_const=rc),
                               mp.mpf(Jc), max(mp.mpf(Jc) + mp.mpf("0.65"), mp.mpf(xv) / 4 + mp.mpf("0.95")))
            pj = float(r)
        best_D = min(best_D, 2.0 * pj - Jc)
    D_opt_vals.append(best_D)

ax1.plot(X_dim_grid, D_opt_vals, color=NAVY, lw=2.2, label=r"Optimal cost $D_{\min}(X) = \min_J (2p_J - J)$")
sw_Xs = [d["Y_J"] for d in dim_switches[:5]]
sw_Ds = [d["J"] + 1 for d in dim_switches[:5]]
ax1.scatter(sw_Xs, sw_Ds, color=CRIMSON, s=46, zorder=6, label=r"Exact switches $Y_J$ (tie $J, J+1$)")
ax1.set_xlim(1.0, 22.5)
ax1.set_ylim(0.8, 6.4)
ax1.set_xlabel(r"Reduced central charge $X$")
ax1.set_ylabel(r"Minimum primary dimension cost $D_{\min}(X)$")
ax1.set_title("(a) Optimal primary dimension cost (Thm. 1.10)")
ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.7)
ax1.grid(alpha=0.22)

Js_sw = np.array([d["J"] for d in dim_switches])
hmp_sw = np.array([d["h_minus_P"] for d in dim_switches])
asy_sw = np.array([d["asymp_bias"] for d in dim_switches])
ax2.semilogy(Js_sw, hmp_sw, "o-", color=NAVY, ms=5.5, lw=2.0, label=r"Exact advance $h - P(Y_J) > 0$")
ax2.semilogy(Js_sw, asy_sw, "--", color=CRIMSON, lw=1.9, label=r"Leading modulus-3 bias (Thm. 1.10)")
ax2.set_xticks(Js_sw)
ax2.set_xlim(0.7, 10.3)
ax2.set_ylim(3e-7, 2.2e-3)
ax2.set_xlabel(r"Outgoing spin $J$ ($h = J + 1/2$)")
ax2.set_ylabel(r"Switch displacement $h - P(Y_J)$")
ax2.set_title("(b) Failure of nearest-spin rounding (Thm. 1.10)")
ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.7)
ax2.grid(True, which="both", alpha=0.22)
fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig4_dimension_gap_switches")

# --- FIG 5: Two-pair delayed first failure (j=487) & isolated single exception (Thms. 13, 14) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
ax1.plot(delayed_js, delayed_vals, color=NAVY, lw=2.0, label=r"Odd edges $F_j(0)/C_A(j)$ ($p=q=3.99$)")
ax1.axhline(0.0, color="black", lw=1.0, ls="--")
ax1.scatter([487], [delayed_vals[243]], color=CRIMSON, s=55, zorder=6, label=r"First negative spin $j=487$ ($-5.76\times 10^{-4}$)")
ax1.set_xlim(0, 515)
ax1.set_ylim(-0.04, 0.56)
ax1.set_xlabel(r"Odd output spin $j$ ($X=16$, input spins $1, 2$)")
ax1.set_ylabel(r"Normalized edge $F_j(0) / C_A(j)$")
ax1.set_title("(a) Delayed first failure at $j=487$ (Thm. 1.13)")
ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.7)
ax1.grid(alpha=0.22)

iso_scaled = np.array(iso_vals) * 1e35
cols_iso = [CRIMSON if v < 0 else NAVY for v in iso_scaled]
ax2.bar(iso_js, iso_scaled, width=1.25, color=cols_iso, edgecolor="black", lw=0.7)
ax2.axhline(0.0, color="black", lw=1.0)
ax2.annotate(r"Unique failure $j=487$" + "\n" + r"($-4.99\times 10^{-37}$)",
             xy=(487, iso_scaled[6]), xytext=(487, 6.2),
             ha="center", fontsize=8.5, color="black",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="black", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="black", lw=1.1))
ax2.set_xlim(473, 501)
ax2.set_ylim(-1.2, 8.8)
ax2.set_xlabel(r"Odd output spin $j$ around target $N=487$")
ax2.set_ylabel(r"Normalized edge $10^{35}\,F_j(0)/C_A(j)$")
ax2.set_title("(b) Isolated single exception at $j=487$ (Thm. 1.14)")
ax2.grid(axis="y", alpha=0.22)
fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig5_two_pair_delayed_isolated")

# --- FIG 6: Complete odd-spin boundary switch (3,5) & Theorem 16 arithmetic-to-smooth transition ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
ys_b = np.linspace(0.008, 0.028, 36)
x_j3, x_j5 = [], []
for yv in ys_b:
    r3 = bisect_root_mp(lambda xv: F_xy_12(16, xv, mp.mpf(yv), 3, 14), mp.mpf("0.0001"), mp.mpf("0.010"))
    r5 = bisect_root_mp(lambda xv: F_xy_12(16, xv, mp.mpf(yv), 5, 14), mp.mpf("0.0001"), mp.mpf("0.010"))
    x_j3.append(float(r3) * 1e3)
    x_j5.append(float(r5) * 1e3)
x_j3, x_j5 = np.array(x_j3), np.array(x_j5)
m3 = ys_b >= float(y3_16)
m5 = ys_b <= float(y3_16)
ax1.plot(ys_b[m3] * 1e3, x_j3[m3], color=NAVY, lw=2.3, label=r"Binding arc $j=3$ ($y \geq y_3$)")
ax1.plot(ys_b[~m3] * 1e3, x_j3[~m3], color=NAVY, lw=1.1, ls=":", alpha=0.7)
ax1.plot(ys_b[m5] * 1e3, x_j5[m5], color=TEAL, lw=2.3, label=r"Binding arc $j=5$ ($y \leq y_3$)")
ax1.plot(ys_b[~m5] * 1e3, x_j5[~m5], color=TEAL, lw=1.1, ls=":", alpha=0.7)
ax1.scatter([float(y3_16) * 1e3], [float(x3_16) * 1e3], color=CRIMSON, s=55, zorder=6,
            label=rf"Transverse tie $(y_3,x_3)=({float(y3_16)*1e3:.2f}, {float(x3_16)*1e3:.2f})$")
ax1.set_xlim(7.5, 28.5)
ax1.set_ylim(1.0, 5.2)
ax1.set_xlabel(r"Scaled coordinate $10^3 y = 10^3(a_B - a_q)$")
ax1.set_ylabel(r"Scaled threshold $10^3 x = 10^3(a_p - a_A)$")
ax1.set_title("(a) Consecutive odd-spin switch at $X=16$ (Thm. 1.15)")
ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.4)
ax1.grid(alpha=0.22)

for lbl, col, mk, ls, txt in [
    ("10", NAVY, "o", "-", r"$X=10 < X_\dagger$: mod-3 cycle $(+1,-2,+1)$"),
    ("X_dagger", TEAL, "s", "--", rf"$X=X_\dagger\approx {float(X_dagger):.2f}$: arithmetic wins"),
    ("16", CRIMSON, "^", "-.", r"$X=16 > X_\dagger$: smooth limit $-1$"),
]:
    js_t = [p[0] for p in thm16_data[lbl]]
    vs_t = [p[1] for p in thm16_data[lbl]]
    ax2.plot(js_t, vs_t, marker=mk, color=col, ls=ls, ms=4.5, lw=1.7, label=txt)
ax2.axhline(1.0, color=SLATE, ls=":", lw=1.0)
ax2.axhline(-2.0, color=SLATE, ls=":", lw=1.0)
ax2.axhline(-1.0, color=SLATE, ls=":", lw=1.0)
ax2.set_xlim(8, 45)
ax2.set_ylim(-2.55, 3.15)
ax2.set_xlabel(r"Switch lower odd spin $j$")
ax2.set_ylabel(r"Scaled switch correction (Thm. 1.16)")
ax2.set_title(r"(b) Arithmetic-to-smooth transition at $X_\dagger$ (Thm. 1.16)")
ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.2)
ax2.grid(alpha=0.22)
fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig6_boundary_and_transition")

# --- FIG 7: Reversed assignment skipping switch 19 -> 25 & failure counts (Thms. 19, 20) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
us_19 = np.sort(np.unique(np.concatenate([np.linspace(4.32, 4.44, 19), [u_tie1925]])))
v19_c, v25_c = [], []
for uv in us_19:
    r19 = bisect_root_mp(lambda vv: edge_rev_mp(mp.mpf("9.04"), mp.mpf(uv) * mp.mpf("1e-14"), vv * mp.mpf("1e-12"), 19, 10),
                         mp.mpf("9.40"), mp.mpf("9.90"))
    r25 = bisect_root_mp(lambda vv: edge_rev_mp(mp.mpf("9.04"), mp.mpf(uv) * mp.mpf("1e-14"), vv * mp.mpf("1e-12"), 25, 10),
                         mp.mpf("9.40"), mp.mpf("9.90"))
    v19_c.append(float(r19))
    v25_c.append(float(r25))
v19_c, v25_c = np.array(v19_c), np.array(v25_c)
m19 = us_19 >= u_tie1925
m25 = us_19 <= u_tie1925
ax1.plot(us_19[m19], v19_c[m19], color=NAVY, lw=2.3, label=r"Binding arc $j=19$ (skips $21, 23$)")
ax1.plot(us_19[~m19], v19_c[~m19], color=NAVY, lw=1.1, ls=":", alpha=0.7)
ax1.plot(us_19[m25], v25_c[m25], color=TEAL, lw=2.3, label=r"Binding arc $j=25$")
ax1.plot(us_19[~m25], v25_c[~m25], color=TEAL, lw=1.1, ls=":", alpha=0.7)
ax1.scatter([u_tie1925], [v_tie1925], color=CRIMSON, s=55, zorder=6, label=r"Skipping tie $19 \leftrightarrow 25$")
ax1.scatter([4.38], [9.74], color=AMBER, marker="X", s=70, edgecolor="black", lw=0.7, zorder=7,
            label=r"Witness $(4.38, 9.74)$: fails only $\{19,25\}$")
ax1.set_xlim(4.315, 4.445)
ax1.set_ylim(9.53, 9.79)
ax1.set_xlabel(r"Scaled coordinate $10^{14} x$ ($X = 9.04$)")
ax1.set_ylabel(r"Scaled coordinate $10^{12} y$")
ax1.set_title("(a) Genuine skipping switch $19\\to 25$ (Thm. 1.20)")
ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.2)
ax1.grid(alpha=0.22)

log_inv_eps = [-math.log10(d["eps"]) for d in rev_counts_data]
n_fail_arr = [d["n_fail"] for d in rev_counts_data]
n_asym_arr = [d["N_asym"] for d in rev_counts_data]
ax2.plot(log_inv_eps, n_fail_arr, "o-", color=NAVY, ms=5.5, lw=2.0, label=r"Exact count of failed odd spins $N_{\mathrm{blocks}}$")
ax2.plot(log_inv_eps, n_asym_arr, "--", color=CRIMSON, lw=1.9, label=r"Theorem 1.19 asymptotic formula")
ax2.set_xlim(3.5, 29.0)
ax2.set_ylim(0, max(n_fail_arr) * 1.18)
ax2.set_xlabel(r"Charge offset $-\log_{10}(X - 9)$")
ax2.set_ylabel("Number of isolated negative odd spins")
ax2.set_title("(b) Disconnected failures as $X\\downarrow 9$ (Thm. 1.19)")
ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.6)
ax2.grid(alpha=0.22)
fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig7_reversed_skips_and_jumps")

# --- FIG 8: Pure-Math Microcanonical Finite-Bin Cutoffs (Thms. 1.4 & 1.17) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
Xs_bin = np.array([25.0, 34.0, 50.0, 80.0, 140.0, 250.0, 500.0, 1000.0, 2500.0, 6000.0])
inv_sqX = 1.0 / np.sqrt(Xs_bin)
r1_arr, r2_arr = [], []
for xv in Xs_bin:
    lead1 = (9.0 / (8.0 * math.pi ** 2)) * math.exp(-2.0 * math.pi * math.sqrt(xv))
    lead2 = (21.0 / (8.0 * math.pi ** 2)) * math.exp(-2.0 * math.pi * math.sqrt(xv))
    # Direct high-precision bin_zero_J (uses direct s-sum for X>40, fast & exact!)
    w1_v = float(bin_zero_J(xv, 1, 14)[0])
    w2_v = float(bin_zero_J(xv, 2, 14)[0])
    r1_arr.append(w1_v / lead1)
    r2_arr.append(w2_v / lead2)
ax1.plot(inv_sqX, r1_arr, "o-", color=NAVY, ms=5.0, lw=2.0, label=r"$J=1$: exact $w_0(X) / [\frac{9}{8\pi^2}e^{-2\pi\sqrt{X}}]$")
ax1.plot(inv_sqX, r2_arr, "s--", color=CRIMSON, ms=5.0, lw=2.0, label=r"$J=2$: exact $w_0(X) / [\frac{21}{8\pi^2}e^{-2\pi\sqrt{X}}]$")
ax1.axhline(1.0, color="black", ls=":", lw=1.4, label=r"Theorem 1.4 limit $1 + O(X^{-1/2})$")
ax1.set_xlim(0.0, 0.215)
ax1.set_ylim(0.15, 1.12)
ax1.set_xlabel(r"Inverse square-root charge $X^{-1/2}$ ($X\in[25, 6000]$)")
ax1.set_ylabel("Ratio to leading asymptotic (1.4)")
ax1.set_title("(a) Convergence to finite energy-bin law (Thm. 1.4)")
ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.0)
ax1.grid(alpha=0.22)

ax2.semilogy(strip_js, strip_wj, "o-", color=NAVY, ms=5.5, lw=2.0, label=r"Exact worst-case cutoff $w_j$ ($X=16$)")
ax2.semilogy(strip_js, strip_wj_asym, "--", color=CRIMSON, lw=1.9, label=r"Asymptotic $\frac{3}{4\pi^2 j}e^{-(a_X-a_B)\sqrt{j}}$ (Thm. 1.17)")
ax2.axhline(6e-18, color=TEAL, ls=":", lw=1.7, label=r"Spin-1 sufficiency cutoff $6\times 10^{-18}$")
ax2.set_xticks(strip_js)
ax2.set_xlim(0.4, 15.6)
ax2.set_ylim(1e-48, 1e-4)
ax2.set_xlabel(r"Odd output spin $j$ ($X=16$, strip $p\geq A$, $q_{\mathrm{p}}\in[2,B]$)")
ax2.set_ylabel(r"Worst-case fractional bin cutoff $w_j$")
ax2.set_title("(b) Sharp common-bin spin cutoff (Thm. 1.17)")
ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.0)
ax2.grid(True, which="both", alpha=0.22)
fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig8_microcanonical_bin_cutoffs")

# ==============================================================================
# 5. Save Machine-Readable Summary JSON
# ==============================================================================
summary = {
    "divisor_identity_checks": {"count": div_count, "max_error": max_div_err},
    "banach_contraction_row_sum_j3": round(row_sum_11, 8),
    "central_kloosterman_arb": {
        str(k): {"lo": float(v.lower()), "hi": float(v.upper()), "mid": float(v.mid()), "rad": float(v.rad())}
        for k, v in Z_central.items()
    },
    "R1_spin2_arb": {"lo": float(R1_spin2_arb.lower()), "hi": float(R1_spin2_arb.upper())},
    "scalar_Lsc_arb_240": {
        "min": round(Lsc_min, 6), "max_Y_le_2": round(Lsc_max_le2, 6), "min_Y_ge_4": round(Lsc_min_ge4, 6),
    },
    "corners": {
        "X_c": round(float(X_c), 13), "c_c": round(float(1 + 24 * X_c), 11),
        "X_c_noR1": round(float(X_c_noR), 13),
        "slope_p2_at_Xc": round(float(slope_p2_Xc), 12),
        "X_c1": round(float(X_c1), 13),
        "crossings_J": {str(k): round(v, 10) for k, v in crossings_J.items()},
    },
    "scalar_bosw": {
        "X_min": round(float(X_min_sc), 12), "n_min": round(float(n_min_sc), 12),
        "n_at_1": round(float(n_at_1), 10), "n_at_36": round(float(n_at_36), 10),
        "n_at_100": round(float(n_at_100), 10),
    },
    "dimension_switches": dim_switches,
    "two_pair_transitions": two_trans,
    "delayed_and_isolated_X16_arb": {
        "delayed_first_neg_j": first_neg_j,
        "delayed_all_odd_1_to_485_min_lo": del_min_odd_lo,
        "delayed_485_arb": {"lo": float(del_485_a.lower()), "hi": float(del_485_a.upper())},
        "delayed_487_arb": {"lo": float(del_487_a.lower()), "hi": float(del_487_a.upper())},
        "isolated_arb": iso_arb,
    },
    "boundary_and_transition": {
        "X_dagger": round(float(X_dagger), 13),
        "X16_switch_3_5": {"x_3": float(x3_16), "y_3": float(y3_16)},
    },
    "reversed_assignment_arb": {
        "X_0": round(float(X_0_rev), 12),
        "j1_at_901_arb": {"lo": float(v_j1_901_a.lower()), "hi": float(v_j1_901_a.upper())},
        "j1_at_904_arb": {"lo": float(v_j1_904_a.lower()), "hi": float(v_j1_904_a.upper())},
        "j7_at_9_arb": {"lo": float(v_j7_X9_a.lower()), "hi": float(v_j7_X9_a.upper())},
        "X904_tie_19_25": {"u_1e14x": u_tie1925, "v_1e12y": v_tie1925},
        "X904_skip_1925_arb": skip_arb,
        "counts_near_9": rev_counts_data,
    },
    "microcanonical_bins": {
        "w0_J1_X34": float(w0_J1_34), "w0_J2_X34": float(w0_J2_34),
        "strip_X16_wj": [{"j": jv, "w_j": wv, "w_j_asym": wa} for jv, wv, wa in zip(strip_js, strip_wj, strip_wj_asym)],
    },
}
out_p = ROOT / "code" / "verification_summary.json"
out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print("DONE! Saved", out_p)
print(json.dumps({
    "X_c": summary["corners"]["X_c"],
    "X_c1": summary["corners"]["X_c1"],
    "scalar_min": summary["scalar_bosw"],
    "Lsc_arb": summary["scalar_Lsc_arb_240"],
    "delayed_iso_arb": summary["delayed_and_isolated_X16_arb"],
    "skip_1925_arb_witness": summary["reversed_assignment_arb"]["X904_skip_1925_arb"]["witness"],
}, indent=2))
