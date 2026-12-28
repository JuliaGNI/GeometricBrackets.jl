#!/usr/bin/env julia
#
# Higher-order energy-preserving AVF variants (Quispel & McLaren 2008,
# J. Phys. A 41, 045206, doi:10.1088/1751-8113/41/4/045206):
#
#     julia --project=scripts scripts/verify_kdv_avf4.jl
#
#   1. Analytic step Jacobians (`residual_jacobian!`, `residual_jacobian_initial`, and
#      `tangent_map`) via `jacobian_directional` match central finite differences to the
#      finite-difference floor on KdV flow1, KdV flow2, and the Miura flow.
#   2. Convergence orders on the first KdV flow against a converged reference solution:
#      order 2 for `AverageVectorField`, order 3 for `AverageVectorField3` (x̂ = uⁿ),
#      and order 4 for `AverageVectorField4` (x̂ = (uⁿ + uⁿ⁺¹)/2).
#   3. Conservation on constant-bracket flows (`KdVSystem.flow1` and `MiuraSystem.flow`):
#      the generating Hamiltonian and mass Casimir are conserved to Newton tolerance /
#      round-off, and `isenergypreserving` dispatches on the bracket type.
#   4. Expected failure on the state-dependent second KdV bracket (`KdVSystem.flow2`):
#      all AVF variants lose `H2` well above round-off, confirming the constant-S
#      restriction.
#   5. Poisson-map residual (`poisson_defect`) on `KdVSystem.flow1` across all methods
#      and its O(Δt^(p+1)) scaling: none of the energy-preserving methods is Poisson.

using GeometricBrackets
using LinearAlgebra
using Printf
using Random
using SimpleSplines: UniformMesh

include(joinpath(@__DIR__, "check.jl"))
using .Checks: header, check, summary

function fd_matrix(g, x; h = 1e-6)
    N = length(x)
    D = zeros(N, N)
    for m in 1:N
        xp = copy(x)
        xm = copy(x)
        xp[m] += h
        xm[m] -= h
        D[:, m] = (g(xp) - g(xm)) ./ (2h)
    end
    return D
end

const SPACE = SplineSpace(UniformMesh(20, 2π), 3)
const KDV = KdVSystem(SPACE)
const MIURA = MiuraSystem(SPACE)
const U_COS = project(SPACE, cosine(2π))
const U_MS = project(SPACE, x -> sin(x) + 0.4 * cos(2x))
const V_MIURA = project(SPACE, miura_initial_v(2π))

# --------------------------------------------------------------------------
header("1. analytic step Jacobians and tangent maps")

let rng = MersenneTwister(0x4a7f2c11), dt = 2e-3
    for (fname, flow, x) in (
        ("KdV flow1", KDV.flow1, U_COS),
        ("KdV flow2", KDV.flow2, U_COS),
        ("Miura flow", MIURA.flow, V_MIURA))
        y = x .+ 0.02 .* randn(rng, length(x))
        for (mname, meth) in (
            ("AverageVectorField3", AverageVectorField3()),
            ("AverageVectorField4", AverageVectorField4()))
            Jy = zeros(length(x), length(x))
            GeometricBrackets.residual_jacobian!(Jy, meth, flow, x, y, dt)
            FDy = fd_matrix(
                z -> (r = similar(z);
                    GeometricBrackets.residual!(r, meth, flow, x, z, dt); r),
                y)
            ey = maximum(abs, Jy - FDy) / max(1.0, maximum(abs, FDy))

            Ju = GeometricBrackets.residual_jacobian_initial(meth, flow, x, y, dt)
            FDu = fd_matrix(
                z -> (r = similar(z);
                    GeometricBrackets.residual!(r, meth, flow, z, y, dt); r),
                x)
            eu = maximum(abs, Ju - FDu) / max(1.0, maximum(abs, FDu))

            integ = Integrator(flow, meth, dt; û₀ = x)
            DΦ = tangent_map(integ, copy(x))
            FDΦ = fd_matrix(z -> (w = copy(z); integrate_step!(w, integ); w), x)
            eΦ = maximum(abs, DΦ - FDΦ) / max(1.0, maximum(abs, FDΦ))

            @printf("      %-11s %-20s  ∂r/∂y=%.2e  ∂r/∂u=%.2e  DΦ=%.2e\n",
                fname, mname, ey, eu, eΦ)
            check("$fname, $mname: analytic ∂r/∂y, ∂r/∂u, and DΦ match FD",
                ey < 1e-8 && eu < 1e-8 && eΦ < 1e-7,
                @sprintf("rel. errors %.1e, %.1e, %.1e", ey, eu, eΦ))
        end
    end
end

# --------------------------------------------------------------------------
header("2. measured convergence orders on the first KdV flow")

let T_end = 0.04, ns = (16, 32, 64, 128)
    rk_ref = Integrator(KDV.flow1, RungeKutta4(), T_end / 4096)
    u_ref = copy(U_COS)
    for _ in 1:4096
        integrate_step!(u_ref, rk_ref)
    end

    avf4_ref = Integrator(KDV.flow1, AverageVectorField4(), T_end / 1024; û₀ = U_COS)
    u_ref_check = copy(U_COS)
    for _ in 1:1024
        integrate_step!(u_ref_check, avf4_ref)
    end
    ref_diff = maximum(abs, u_ref - u_ref_check)
    check("independent RK4@4096 and AVF4@1024 references agree to round-off",
        ref_diff < 1e-13, @sprintf("max diff %.2e", ref_diff))

    @printf("      %-22s  %-38s  %s\n", "method", "errors (n = 16, 32, 64, 128)",
        "observed orders")
    for (mname, meth, target) in (
        ("AverageVectorField", AverageVectorField(), 2),
        ("AverageVectorField3", AverageVectorField3(), 3),
        ("AverageVectorField4", AverageVectorField4(), 4))
        errs = Float64[]
        for n in ns
            integ = Integrator(KDV.flow1, meth, T_end / n; û₀ = U_COS)
            u = copy(U_COS)
            for _ in 1:n
                integrate_step!(u, integ)
            end
            push!(errs, maximum(abs, u - u_ref))
        end
        orders = [log2(errs[i] / errs[i + 1]) for i in 1:(length(errs) - 1)]
        @printf("      %-22s  %-38s  %s\n", mname,
            join([@sprintf("%.2e", e) for e in errs], ", "),
            join([@sprintf("%.3f", o) for o in orders], ", "))
        check("$mname achieves observed order $target",
            (target - 0.1) < last(orders) < (target + 0.1),
            @sprintf("last order %.3f", last(orders)))
    end
end

# --------------------------------------------------------------------------
header("3. energy and mass conservation on constant-bracket flows")

let dt = 2e-3, nt = 500
    @printf("      %-22s  %-5s  %10s  %10s  %10s\n",
        "method (KdV flow1)", "ep?", "dH1", "dH2", "dC0")
    for (mname, meth) in (
        ("ImplicitMidpoint", ImplicitMidpoint()),
        ("AverageVectorField", AverageVectorField()),
        ("AverageVectorField3", AverageVectorField3()),
        ("AverageVectorField4", AverageVectorField4()),
        ("Gonzalez", Gonzalez()))
        integ = Integrator(KDV.flow1, meth, dt; û₀ = U_COS)
        tr = integrate(KDV, integ, U_COS, nt; stride = 10)
        ep = GeometricBrackets.isenergypreserving(meth, KDV.flow1)
        dh1, dh2, dc0 = drift(tr, :H1), drift(tr, :H2), absolute_drift(tr, :C0)
        @printf("      %-22s  %-5s  %10.2e  %10.2e  %10.2e\n", mname, string(ep), dh1, dh2,
            dc0)
        if meth isa Union{AverageVectorField, AverageVectorField3, AverageVectorField4}
            check("$mname on flow1: H1 and C0 conserved to round-off, ep == true",
                ep && dh1 < 1e-12 && dc0 < 1e-12,
                @sprintf("dH1 %.2e, dC0 %.2e", dh1, dc0))
        end
    end

    println()
    @printf("      %-22s  %-5s  %10s\n", "method (Miura flow)", "ep?", "dH2")
    for (mname, meth) in (
        ("ImplicitMidpoint", ImplicitMidpoint()),
        ("AverageVectorField", AverageVectorField()),
        ("AverageVectorField3", AverageVectorField3()),
        ("AverageVectorField4", AverageVectorField4()))
        integ = Integrator(MIURA.flow, meth, 1e-3; û₀ = V_MIURA)
        tr = integrate(MIURA, integ, V_MIURA, 200; stride = 10)
        ep = GeometricBrackets.isenergypreserving(meth, MIURA.flow)
        dh2 = drift(tr, :H2)
        @printf("      %-22s  %-5s  %10.2e\n", mname, string(ep), dh2)
        if meth isa Union{AverageVectorField, AverageVectorField3, AverageVectorField4}
            check("$mname on Miura flow: quartic H̃ (H2) conserved to round-off",
                ep && dh2 < 1e-12, @sprintf("dH2 %.2e", dh2))
        end
    end
end

# --------------------------------------------------------------------------
header("4. expected failure on the state-dependent second KdV bracket")

let dt = 2e-3, nt = 500
    for (uname, u0) in (("cos(x)", U_COS), ("sin(x) + 0.4 cos(2x)", U_MS))
        println("  initial condition: $uname")
        @printf("      %-22s  %-5s  %10s  %10s  %10s\n",
            "method (KdV flow2)", "ep?", "dH1", "dH2", "dC0")
        mid_tr = integrate(KDV, Integrator(KDV.flow2, ImplicitMidpoint(), dt; û₀ = u0),
            u0, nt; stride = 10)
        mid_h2 = drift(mid_tr, :H2)
        @printf("      %-22s  %-5s  %10.2e  %10.2e  %10.2e\n", "ImplicitMidpoint",
            string(GeometricBrackets.isenergypreserving(ImplicitMidpoint(), KDV.flow2)),
            drift(mid_tr, :H1), mid_h2, absolute_drift(mid_tr, :C0))
        check("flow2 ($uname), ImplicitMidpoint: quadratic H2 conserved as control",
            mid_h2 < 1e-12, @sprintf("dH2 %.2e", mid_h2))

        for (mname, meth, floor_drift) in (
            ("AverageVectorField", AverageVectorField(), 1e-8),
            ("AverageVectorField3", AverageVectorField3(), 1e-9),
            ("AverageVectorField4", AverageVectorField4(), 1e-10))
            ep = GeometricBrackets.isenergypreserving(meth, KDV.flow2)
            tr = integrate(
                KDV, Integrator(KDV.flow2, meth, dt; û₀ = u0), u0, nt; stride = 10)
            dh1, dh2, dc0 = drift(tr, :H1), drift(tr, :H2), absolute_drift(tr, :C0)
            @printf("      %-22s  %-5s  %10.2e  %10.2e  %10.2e\n",
                mname, string(ep), dh1, dh2, dc0)
            check("flow2 ($uname), $mname: loses H2 as expected, ep == false",
                !ep && dh2 > floor_drift && dh2 > 1e3 * mid_h2,
                @sprintf("dH2 %.2e vs midpoint %.2e", dh2, mid_h2))
        end
    end
end

# --------------------------------------------------------------------------
header("5. Poisson-map residual and step-size scaling on the first KdV flow")

let dt = 2e-3
    println("  one-step Poisson defect at N = 20, p = 3, Δt = 2e-3:")
    @printf("      %-22s  %12s  %12s\n", "method", "cos(x)", "sin+0.4cos2x")
    for (mname, meth) in (
        ("ImplicitMidpoint", ImplicitMidpoint()),
        ("AverageVectorField", AverageVectorField()),
        ("AverageVectorField3", AverageVectorField3()),
        ("AverageVectorField4", AverageVectorField4()),
        ("Gonzalez", Gonzalez()),
        ("GonzalezMass", GonzalezMass()),
        ("RungeKutta4", RungeKutta4()),
        ("ExplicitEuler", ExplicitEuler()))
        p_cos = poisson_defect(Integrator(KDV.flow1, meth, dt; û₀ = U_COS), copy(U_COS))
        p_ms = poisson_defect(Integrator(KDV.flow1, meth, dt; û₀ = U_MS), copy(U_MS))
        @printf("      %-22s  %12.3e  %12.3e\n", mname, p_cos, p_ms)
        if meth isa ImplicitMidpoint
            check("ImplicitMidpoint is a Poisson map to round-off",
                p_cos < 1e-13 && p_ms < 1e-13, @sprintf("%.2e / %.2e", p_cos, p_ms))
        elseif meth isa Union{AverageVectorField, AverageVectorField3, AverageVectorField4}
            check("$mname is NOT a Poisson map (Ge-Marsden trade-off)",
                p_cos > 1e-7 && p_ms > 1e-7, @sprintf("%.2e / %.2e", p_cos, p_ms))
        end
    end

    println("\n  step-size scaling of poisson_defect on sin(x) + 0.4 cos(2x):")
    dts = (2e-3, 1e-3, 5e-4, 2.5e-4)
    for (mname, meth, expected_rate) in (
        ("AverageVectorField", AverageVectorField(), 3),
        ("AverageVectorField3", AverageVectorField3(), 4),
        ("AverageVectorField4", AverageVectorField4(), 5))
        pds = [poisson_defect(Integrator(KDV.flow1, meth, d; û₀ = U_MS), copy(U_MS))
               for d in dts]
        rates = [log2(pds[i] / pds[i + 1]) for i in 1:(length(pds) - 1)]
        @printf("      %-22s  pds=%s  rates=%s\n", mname,
            join([@sprintf("%.2e", p) for p in pds], ", "),
            join([@sprintf("%.2f", r) for r in rates], ", "))
        check("$mname Poisson defect scales as O(Δt^$expected_rate)",
            (expected_rate - 0.15) < last(rates) < (expected_rate + 0.15),
            @sprintf("last rate %.2f", last(rates)))
    end
end

summary("verify_kdv_avf4.jl")
