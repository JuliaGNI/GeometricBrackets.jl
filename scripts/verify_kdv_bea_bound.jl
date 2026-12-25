#!/usr/bin/env julia
#
# Quantitative backward-error bound for the semi-discrete Galerkin KdV field f1.
#
#     julia --project=scripts scripts/verify_kdv_bea_bound.jl
#
# Evaluates the explicit small parameter of Hairer & Lubich (1997, Numer. Math. 76,
# 441-462, Theorem 1) -- and compares it with Reich (1999, SIAM J. Numer. Anal. 36,
# 1549-1570, Theorem 2) -- on the semi-discrete Galerkin KdV vector field f1 = P^1 grad H1
# at the resolutions and step sizes of `discrete-kdv-brackets-notes.tex`.
#
# For the implicit midpoint rule (one-stage Gauss: a_11 = 1/2, b_1 = 1), Hairer-Lubich
# Theorem 1 gives
#
#     kappa = 1/2,   mu = 1,   nu = kappa + mu / (2 log 2 - 1) = 3.0887,
#     h0 = R / (2 e^2 nu M) = R / (45.65 M),
#
# with hypothesis dt <= h0 / 2, i.e. 4 e^2 nu dt M / R <= 1  (91.29 dt M / R <= 1),
# where M bounds ||f1(z)||_inf on the complex l^inf polydisc { z : ||z - u0||_inf <= R }.
#
# Because f1 is an entire quadratic polynomial on C^N,
#
#     f1(u0 + w) = f1(u0) + Df1(u0) w + Q(w, w),
#
# R > 0 is free and can be optimised. The triangle inequality yields a rigorous bound
# M_tri(R) = c0 + c1 R + c2 R^2 whose ratio M_tri(R)/R is minimised at R* = sqrt(c0 / c2)
# with value c1 + 2 sqrt(c0 c2). Conversely, the odd-part identity
# Df1(u0) w = (f1(u0 + w) - f1(u0 - w)) / 2 proves M_sup(R) / R >= c1 = ||Df1(u0)||_inf
# for EVERY R > 0. The optimal admissible step size dt_max = sup_{R > 0} h0(R)/2 is
# therefore bracketed tightly from both sides:
#
#     1 / (4 e^2 nu (c1 + 2 sqrt(c0 c2)))  <=  dt_max  <=  1 / (4 e^2 nu c1) .
#
# Asymmetry of the bound: all constants are majorant bounds and not optimal. A ratio <= 1
# establishes the exponential estimate rigorously; a ratio > 1 shows only that the standard
# bound does not cover that step size, not that exponential closeness fails.

using GeometricBrackets
using LinearAlgebra
using Printf
using Random

include(joinpath(@__DIR__, "check.jl"));
using .Checks: header, check, summary
include(joinpath(@__DIR__, "kdvtools.jl"));
using .KdVTools

# Hairer & Lubich (1997), Theorem 1, for implicit midpoint (kappa = 1/2, mu = 1)
const HL_KAPPA = 0.5
const HL_MU = 1.0
const HL_NU = HL_KAPPA + HL_MU / (2 * log(2) - 1)
const HL_H0_FACTOR = 2 * exp(2) * HL_NU          # h0 = R / (HL_H0_FACTOR * M) ~ R / (45.65 M)
const HL_DT_FACTOR = 2 * HL_H0_FACTOR             # dt <= h0/2 <=> HL_DT_FACTOR * dt * M / R <= 1

# Reich (1999), Theorem 2, for implicit midpoint (d = max(|a11|, |b1|) = 1, so M = K)
const REICH_C = 300.0
const REICH_GAMMA_FACTOR = REICH_C * exp(1)       # gamma = R / (REICH_GAMMA_FACTOR * M) ~ R / (815.5 M)

RESOLVED(x) = 0.1 * sin(x)

"Quadratic tensor norm c2 = max_i sum_{j,k} |B_{ijk}| for f1(u) = L u + B(u, u)."
function quadratic_inf_norm(s::KdVSys)
    Φ0 = basis_values(s.s, 0)
    W = s.W
    A = s.P1 * Φ0                    # N × nq
    c2 = 0.0
    for i in 1:s.n
        # B^{(i)}_{jk} = -3 sum_q W_q (P^1 Φ0)_{iq} Φ0_{jq} Φ0_{kq}
        w = (-3.0) .* W .* @view(A[i, :])
        Bi = (Φ0 .* transpose(w)) * transpose(Φ0)
        c2 = max(c2, sum(abs, Bi))
    end
    return c2
end

"Evaluate the quadratic form Q(w, w) for complex or real perturbation w."
function eval_Q(s::KdVSys, w::AbstractVector)
    Φ0 = basis_values(s.s, 0)
    wh = transpose(Φ0) * w
    return s.P1 * ((-3.0) .* (Φ0 * (s.W .* (wh .^ 2))))
end

"""
    polydisc_bounds(s, d; c2 = quadratic_inf_norm(s))

Compute the exact Taylor-bound constants `(c0, c1, c2, Rstar, Mstar, ratio_upper, ratio_lower, ρ)`
for `f1` around `d` in the complex l^inf polydisc:
- `ratio_lower = c1` is a rigorous lower bound on `inf_{R > 0} M_sup(R) / R`,
- `ratio_upper = c1 + 2 sqrt(c0 c2)` is achieved at `Rstar = sqrt(c0 / c2)` (approached as
  `R -> 0+` when `c0 == 0` and `c2 > 0`, and as `R -> Inf` when `c2 == 0`), with
  `Mstar = M_tri(Rstar) = c0 + c1 Rstar + c2 Rstar^2`.
"""
function polydisc_bounds(s::KdVSys, d; c2 = quadratic_inf_norm(s))
    c0 = maximum(abs, f1(s, d))
    J = Df1(s, d)
    c1 = opnorm(J, Inf)
    ρ = maximum(abs, eigvals(J))
    Rstar = c2 > 0 ? sqrt(c0 / c2) : Inf
    Mstar = isfinite(Rstar) ? (c0 + c1 * Rstar + c2 * Rstar^2) : Inf
    ratio_upper = c1 + 2 * sqrt(c0 * c2)
    return (; c0, c1, c2, Rstar, Mstar, ratio_upper, ratio_lower = c1, ρ)
end

"Least-squares slope of log y against log x."
function slope(xs, ys)
    lx, ly = log.(xs), log.(ys)
    x̄, ȳ = sum(lx) / length(lx), sum(ly) / length(ly)
    return sum((lx .- x̄) .* (ly .- ȳ)) / sum((lx .- x̄) .^ 2)
end

# --------------------------------------------------------------------------
header("1. method constants and exact quadratic Taylor decomposition")

@printf("  Hairer & Lubich (1997) Thm 1 (implicit midpoint, a11=1/2, b1=1):\n")
@printf("    nu      = %.6f\n", HL_NU)
@printf("    2e^2 nu = %.6f   (h0 = R / (%.2f M))\n", HL_H0_FACTOR, HL_H0_FACTOR)
@printf("    4e^2 nu = %.6f   (dt <= h0/2 <=> %.2f dt M / R <= 1)\n", HL_DT_FACTOR,
    HL_DT_FACTOR)
@printf("  Reich (1999) Thm 2 (d = 1, c = 300):\n")
@printf("    300 e   = %.6f   (gamma = R / (%.2f M))\n", REICH_GAMMA_FACTOR,
    REICH_GAMMA_FACTOR)

check("Hairer-Lubich constant 4 e^2 nu rounds to 91.3", abs(HL_DT_FACTOR - 91.2903) < 1e-3,
    @sprintf("%.6f", HL_DT_FACTOR))
check("Reich constant 300 e rounds to 815.5", abs(REICH_GAMMA_FACTOR - 815.4845) < 1e-3,
    @sprintf("%.6f", REICH_GAMMA_FACTOR))

let s = KdVSys(16; p = 3, u0 = RESOLVED), d = s.d0
    rng = MersenneTwister(42)
    b = polydisc_bounds(s, d)

    # Check exact complex Taylor expansion f1(d + w) = f1(d) + Df1(d) w + Q(w, w)
    w = (randn(rng, s.n) .+ im .* randn(rng, s.n)) .* 0.25
    lhs = f1(s, ComplexF64.(d) .+ w)
    rhs = ComplexF64.(f1(s, d)) .+ Df1(s, d) * w .+ eval_Q(s, w)
    e_taylor = maximum(abs, lhs .- rhs) / maximum(abs, lhs)
    check("complexified f1(d + w) matches exact quadratic expansion to roundoff",
        e_taylor < 1e-13, @sprintf("%.2e", e_taylor))

    # Check fast matrix formula for c2 against explicit 3D tensor assembly
    Φ0, W = basis_values(s.s, 0), s.W
    T = [-6.0 * sum(Φ0[m, q] * Φ0[j, q] * Φ0[k, q] * W[q] for q in eachindex(W))
         for m in 1:s.n, j in 1:s.n, k in 1:s.n]
    B_ref = [0.5 * sum(s.P1[i, m] * T[m, j, k] for m in 1:s.n)
             for i in 1:s.n, j in 1:s.n, k in 1:s.n]
    c2_ref = maximum(sum(abs, @view(B_ref[i, :, :])) for i in 1:s.n)
    e_c2 = abs(b.c2 - c2_ref) / c2_ref
    check("fast quadratic_inf_norm matches full 3D tensor norm", e_c2 < 1e-13,
        @sprintf("%.2e", e_c2))

    # Polydisc boundary sampling at R = Rstar: verify upper bound and lower-bound witness
    R = b.Rstar
    max_sample = 0.0
    for _ in 1:200
        θ = 2π .* rand(rng, s.n)
        ws = R .* cis.(θ)
        max_sample = max(max_sample, maximum(abs, f1(s, ComplexF64.(d) .+ ws)))
    end
    # Extremal sign vector for the maximizing row of Df1(d)
    J = Df1(s, d)
    row_sums = vec(sum(abs, J; dims = 2))
    imax = argmax(row_sums)
    w_ext = [J[imax, j] >= 0 ? R : -R for j in 1:s.n]
    m_ext = max(
        maximum(abs, f1(s, ComplexF64.(d) .+ w_ext)),
        maximum(abs, f1(s, ComplexF64.(d) .- w_ext))
    )
    check("every sampled polydisc point satisfies ||f1(d+w)||_inf <= M_tri(R*)",
        max(max_sample, m_ext) <= b.Mstar * (1 + 1e-12),
        @sprintf("max sample %.3e <= M_tri %.3e", max(max_sample, m_ext), b.Mstar))
    check("negative control: extremal witness violates any claimed bound < c1 R*",
        m_ext >= b.c1 * R * (1 - 1e-12),
        @sprintf("witness %.3e >= c1 R* %.3e", m_ext, b.c1 * R))
end

# --------------------------------------------------------------------------
header("2. negative controls: linear ODE y' = i omega y and KdV polydisc_bounds")

let ω = 100.0, R = 1.0
    # Independent fixed step sizes straddling the Hairer-Lubich threshold 1/(4 e^2 nu omega) ~ 1.095e-4.
    # Implicit midpoint on y' = i omega y is A-stable/unitary for all dt > 0; failure at dt_fail
    # means violation of the sufficient Hairer-Lubich hypothesis dt <= h0/2, not numerical instability.
    f_lin(z) = im * ω * z
    M_lin = maximum(abs(f_lin(R * cis(θ))) for θ in range(0, 2π; length = 65))
    ratio_lin = M_lin / R
    dt_pass = 1.0e-4
    dt_fail = 1.5e-4
    check(
        "linear ODE control: fixed dt=1.0e-4 satisfies Hairer-Lubich hypothesis dt <= h0/2",
        HL_DT_FACTOR * dt_pass * ratio_lin <= 1.0,
        @sprintf("4 e^2 nu dt M/R = %.3f", HL_DT_FACTOR * dt_pass * ratio_lin))
    check(
        "linear ODE control (sufficient hypothesis fails, not stability): fixed dt=1.5e-4 exceeds h0/2",
        HL_DT_FACTOR * dt_fail * ratio_lin > 1.0,
        @sprintf("4 e^2 nu dt M/R = %.3f", HL_DT_FACTOR * dt_fail * ratio_lin))

    # Exercise polydisc_bounds on KdVSys(12; p = 2) with independent step sizes straddling dt_adm ~ 7.82e-5
    s12 = KdVSys(12; p = 2, u0 = RESOLVED)
    b12 = polydisc_bounds(s12, s12.d0)
    dt_kdv_pass = 5.0e-5
    dt_kdv_fail = 1.2e-4
    check(
        "KdV polydisc_bounds control: fixed dt=5.0e-5 satisfies sufficient hypothesis dt <= h0/2",
        HL_DT_FACTOR * dt_kdv_pass * b12.ratio_upper <= 1.0,
        @sprintf("4 e^2 nu dt (M/R)_upper = %.3f",
            HL_DT_FACTOR * dt_kdv_pass * b12.ratio_upper))
    check(
        "KdV polydisc_bounds control (sufficient hypothesis fails): fixed dt=1.2e-4 exceeds h0/2 for every R > 0",
        HL_DT_FACTOR * dt_kdv_fail * b12.ratio_lower > 1.0,
        @sprintf("4 e^2 nu dt c1 = %.3f", HL_DT_FACTOR * dt_kdv_fail * b12.ratio_lower))

    # Equilibrium d = 0 (c0 = 0, c2 > 0): inf_{R > 0} (c1 + c2 R) = c1 is approached as R -> 0+
    b0 = polydisc_bounds(s12, zeros(s12.n); c2 = b12.c2)
    check(
        "KdV equilibrium control: c0 == 0 gives Rstar == 0, Mstar == 0, ratio_upper == c1",
        b0.c0 == 0.0 && b0.Rstar == 0.0 && b0.Mstar == 0.0 && b0.ratio_upper == b0.c1,
        @sprintf("c0=%.1e, Rstar=%.1e, Mstar=%.1e, ratio_upper=%.2f, c1=%.2f",
            b0.c0, b0.Rstar, b0.Mstar, b0.ratio_upper, b0.c1))
end

# --------------------------------------------------------------------------
header("3. plateau table: u0 = 0.1 sin x, dt = 2e-4, p = 2, 3, 4, N = 12, 16, 20, 24")

const DT_PLATEAU = 2e-4
@printf("  %2s %4s  %9s  %9s  %8s  %8s  %9s  %10s  %10s  %9s  %9s\n",
    "p", "N", "rho", "c1", "R*", "M(R*)", "M/R", "91.3dtM/R", "91.3dtc1", "dt_adm",
    "dt_ceil")
for p in (2, 3, 4)
    for N in (12, 16, 20, 24)
        s = KdVSys(N; p, u0 = RESOLVED)
        b = polydisc_bounds(s, s.d0)
        param_hi = HL_DT_FACTOR * DT_PLATEAU * b.ratio_upper
        param_lo = HL_DT_FACTOR * DT_PLATEAU * b.ratio_lower
        dt_adm = 1.0 / (HL_DT_FACTOR * b.ratio_upper)
        dt_ceil = 1.0 / (HL_DT_FACTOR * b.ratio_lower)
        @printf("  %2d %4d  %9.2f  %9.2f  %8.3f  %8.2f  %9.2f  %10.3f  %10.3f  %9.2e  %9.2e\n",
            p, N, b.ρ, b.c1, b.Rstar, b.Mstar, b.ratio_upper,
            param_hi, param_lo, dt_adm,
            dt_ceil)
    end
end

# Check the tightest and loosest cases of the plateau table
let s12_p2 = KdVSys(12; p = 2, u0 = RESOLVED), s12_p3 = KdVSys(12; p = 3, u0 = RESOLVED),
    s24_p3 = KdVSys(24; p = 3, u0 = RESOLVED)

    b12_p2 = polydisc_bounds(s12_p2, s12_p2.d0)
    b12_p3 = polydisc_bounds(s12_p3, s12_p3.d0)
    b24_p3 = polydisc_bounds(s24_p3, s24_p3.d0)
    check(
        "plateau table: even at N=12, p=2, 91.3 dt c1 > 1 (outside Hairer-Lubich hypothesis)",
        HL_DT_FACTOR * DT_PLATEAU * b12_p2.ratio_lower > 1.0,
        @sprintf("91.3 dt c1 = %.2f (upper %.2f), dt_ceil = %.2e",
            HL_DT_FACTOR * DT_PLATEAU * b12_p2.ratio_lower,
            HL_DT_FACTOR * DT_PLATEAU * b12_p2.ratio_upper,
            1.0 / (HL_DT_FACTOR * b12_p2.ratio_lower)))
    check("plateau table: at N=12, p=3, 91.3 dt M/R exceeds 1 for every R > 0",
        HL_DT_FACTOR * DT_PLATEAU * b12_p3.ratio_lower > 1.0,
        @sprintf("91.3 dt c1 = %.2f (upper %.2f), dt_ceil = %.2e",
            HL_DT_FACTOR * DT_PLATEAU * b12_p3.ratio_lower,
            HL_DT_FACTOR * DT_PLATEAU * b12_p3.ratio_upper,
            1.0 / (HL_DT_FACTOR * b12_p3.ratio_lower)))
    check("plateau table: at N=24, p=3, 91.3 dt M/R is far above 1",
        HL_DT_FACTOR * DT_PLATEAU * b24_p3.ratio_lower > 10.0,
        @sprintf("91.3 dt c1 = %.2f (upper %.2f), dt_ceil = %.2e",
            HL_DT_FACTOR * DT_PLATEAU * b24_p3.ratio_lower,
            HL_DT_FACTOR * DT_PLATEAU * b24_p3.ratio_upper,
            1.0 / (HL_DT_FACTOR * b24_p3.ratio_lower)))
end

# --------------------------------------------------------------------------
header("4. resolved run (N = 64, p = 3, dt = 1e-3, T = 100) and scaling with N")

const DT_RESOLVED = 1e-3
for (lab, u0) in (("cos x     ", cosine(2π)), ("0.1 sin x ", RESOLVED))
    s64 = KdVSys(64; p = 3, u0 = u0)
    b64 = polydisc_bounds(s64, s64.d0)
    param_hi = HL_DT_FACTOR * DT_RESOLVED * b64.ratio_upper
    param_lo = HL_DT_FACTOR * DT_RESOLVED * b64.ratio_lower
    reich_lo = REICH_GAMMA_FACTOR * DT_RESOLVED * b64.ratio_lower
    dt_adm = 1.0 / (HL_DT_FACTOR * b64.ratio_upper)
    dt_ceil = 1.0 / (HL_DT_FACTOR * b64.ratio_lower)
    @printf("  N=64, p=3, u0=%s: rho=%.1f, c1=%.1f, R*=%.3f, M/R=%.1f\n",
        lab, b64.ρ, b64.c1, b64.Rstar, b64.ratio_upper)
    @printf("    Hairer-Lubich 91.3 dt M/R in [%.1f, %.1f],  dt_adm=%.2e, dt_ceil=%.2e\n",
        param_lo, param_hi, dt_adm, dt_ceil)
    @printf("    Reich        815.5 dt M/R >= %.1f,  dt_ceil_Reich=%.2e\n",
        reich_lo, 1.0 / (REICH_GAMMA_FACTOR * b64.ratio_lower))
    check(
        "N=64, p=3, u0=$(strip(lab)): dt=1e-3 is orders of magnitude outside Hairer-Lubich",
        param_lo > 1000.0, @sprintf("91.3 dt c1 = %.1f, dt_ceil = %.2e", param_lo, dt_ceil))
end

println()
println("  N-scaling at p = 3, u0 = 0.1 sin x (and first-order operator A = Minv S control):")
const NS_SCALE = (12, 16, 20, 24, 32, 64)
let c1s = Float64[], adms = Float64[], a_norms = Float64[]
    @printf("  %4s  %10s  %10s  %7s  %10s  %10s  %10s\n",
        "N", "rho", "c1", "c1/rho", "M/R", "dt_adm", "||A||_inf")
    for N in NS_SCALE
        s = KdVSys(N; p = 3, u0 = RESOLVED)
        b = polydisc_bounds(s, s.d0)
        an = opnorm(s.Minv * s.S, Inf)
        dt_adm = 1.0 / (HL_DT_FACTOR * b.ratio_upper)
        push!(c1s, b.c1)
        push!(adms, dt_adm)
        push!(a_norms, an)
        @printf("  %4d  %10.2f  %10.2f  %7.3f  %10.2f  %10.3e  %10.3f\n",
            N, b.ρ, b.c1, b.c1 / b.ρ, b.ratio_upper, dt_adm, an)
    end
    sl_c1 = slope(collect(NS_SCALE), c1s)
    sl_adm = slope(collect(NS_SCALE), adms)
    sl_A = slope(collect(NS_SCALE), a_norms)
    check("c1 = ||Df1||_inf scales as N^3", abs(sl_c1 - 3.0) < 0.1,
        @sprintf("slope %.3f", sl_c1))
    check("admissible step size dt_adm shrinks as N^-3", abs(sl_adm + 3.0) < 0.15,
        @sprintf("slope %.3f", sl_adm))
    check("control: first-order operator ||Minv S||_inf scales as N^1, not N^3",
        abs(sl_A - 1.0) < 0.1, @sprintf("slope %.3f", sl_A))

    s64 = KdVSys(64; p = 3, u0 = cosine(2π))
    L64 = s64.P1 * s64.K1
    J64 = Df1(s64, s64.d0)
    l_inf = opnorm(L64, Inf)
    c1_64 = opnorm(J64, Inf)
    nl_rel = opnorm(J64 - L64, Inf) / l_inf
    check(
        "linear third-derivative operator P^1 K^1 dominates Df1 (nonlinear part <1% at N=64, cos x)",
        nl_rel < 0.01,
        @sprintf("||Df1 - P^1 K^1||_inf / ||P^1 K^1||_inf = %.2f%% (||L||_inf = %.1f, c1 = %.1f)",
            100 * nl_rel, l_inf, c1_64))
end

# --------------------------------------------------------------------------
header("5. trajectory check: variation of c0 and c1 along the midpoint trajectory")

let s = KdVSys(16; p = 3, u0 = RESOLVED)
    c2 = quadratic_inf_norm(s)
    b0 = polydisc_bounds(s, s.d0; c2)
    d = copy(s.d0)
    min_upper = b0.ratio_upper
    max_upper = b0.ratio_upper
    min_lower = b0.ratio_lower
    max_lower = b0.ratio_lower
    max_rel_dev_upper = 0.0
    max_rel_dev_lower = 0.0
    for k in 1:500
        d = midpoint(s, d, 2e-4, 1)[1]
        if k % 25 == 0
            bk = polydisc_bounds(s, d; c2)
            min_upper = min(min_upper, bk.ratio_upper)
            max_upper = max(max_upper, bk.ratio_upper)
            min_lower = min(min_lower, bk.ratio_lower)
            max_lower = max(max_lower, bk.ratio_lower)
            max_rel_dev_upper = max(max_rel_dev_upper,
                abs(bk.ratio_upper - b0.ratio_upper) / b0.ratio_upper)
            max_rel_dev_lower = max(max_rel_dev_lower,
                abs(bk.ratio_lower - b0.ratio_lower) / b0.ratio_lower)
        end
    end
    max_rel_dev = max(max_rel_dev_upper, max_rel_dev_lower)
    @printf("  N=16, p=3, u0=0.1 sin x over t <= 0.1 (500 steps at dt=2e-4):\n")
    @printf("    t = 0:        M/R in [%.2f, %.2f]\n", b0.ratio_lower, b0.ratio_upper)
    @printf("    lower range:  [%.2f, %.2f]   (max |rel dev| %.2e)\n",
        min_lower, max_lower, max_rel_dev_lower)
    @printf("    upper range:  [%.2f, %.2f]   (max |rel dev| %.2e)\n",
        min_upper, max_upper, max_rel_dev_upper)
    check("along the trajectory, M/R bounds stay within 5% of their t = 0 values",
        max_rel_dev < 0.05,
        @sprintf("max |rel dev| %.2e (upper [%.2f, %.2f], lower [%.2f, %.2f])",
            max_rel_dev, min_upper, max_upper, min_lower, max_lower))
end

summary("verify_kdv_bea_bound.jl")
