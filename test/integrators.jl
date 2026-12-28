using GeometricBrackets
using GeometricSolvers: Backtracking, Fallback, LINESEARCH_FAILED, LUFactorization,
                        MAXITERS,
                        NONFINITE, Newton, QRFactorization, SINGULAR, STALLED, Static,
                        SUCCESS, SolverStatus, UMFPACKFactorization
using LinearAlgebra
using SimpleSplines: UniformMesh
using Random
using Test
import SparseArrays

Random.seed!(0x5c1e9a3b)

# Nonlinear ODE `u' = -r .* u.^2` with exact solution `u(t) = u0 ./ (1 .+ r .* u0 .* t)`.
struct _QuadraticODEFlow{ST <: DiscreteSpace{Float64}} <: AbstractFlow{Float64}
    space::ST
    rates::Vector{Float64}
end
GeometricBrackets.space(f::_QuadraticODEFlow) = f.space
function GeometricBrackets.vectorfield(f::_QuadraticODEFlow, u::AbstractVector)
    -(f.rates .* u .^ 2)
end
function GeometricBrackets.jacobian(f::_QuadraticODEFlow, u::AbstractVector)
    Matrix(Diagonal(-2 .* f.rates .* u))
end

# Custom Hamiltonian without a specialised `hessian_directional` to test the FD fallback.
struct _QuarticTestHamiltonian <: DiscreteHamiltonian{Float64} end
function GeometricBrackets.hamiltonian(::_QuarticTestHamiltonian, ::DiscreteSpace, u::AbstractVector)
    sum(u .^ 4) / 4
end
function GeometricBrackets.gradient(::_QuarticTestHamiltonian, ::DiscreteSpace, u::AbstractVector)
    u .^ 3
end
function GeometricBrackets.hessian(::_QuarticTestHamiltonian, ::DiscreteSpace, u::AbstractVector)
    Matrix(Diagonal(3 .* u .^ 2))
end

# Degree-6 Hamiltonian whose quintic gradient is not integrated exactly by 2-point Gauß-Legendre.
struct _SexticTestHamiltonian <: DiscreteHamiltonian{Float64} end
function GeometricBrackets.hamiltonian(::_SexticTestHamiltonian, ::DiscreteSpace, u::AbstractVector)
    sum(u .^ 6) / 6
end
function GeometricBrackets.gradient(::_SexticTestHamiltonian, ::DiscreteSpace, u::AbstractVector)
    u .^ 5
end
function GeometricBrackets.hessian(::_SexticTestHamiltonian, ::DiscreteSpace, u::AbstractVector)
    Matrix(Diagonal(5 .* u .^ 4))
end

# Flow with domain `u ≥ 0` (lower boundary at 0) to exercise the one-sided FD fallback.
struct _LowerBoundaryFlow{ST <: DiscreteSpace{Float64}} <: AbstractFlow{Float64}
    space::ST
end
GeometricBrackets.space(f::_LowerBoundaryFlow) = f.space
function GeometricBrackets.vectorfield(::_LowerBoundaryFlow, u::AbstractVector)
    (2 // 7) .* (sqrt.(u) .* u .^ 3) .+ (1 // 2) .* u .^ 2
end
function GeometricBrackets.jacobian(::_LowerBoundaryFlow, u::AbstractVector)
    Matrix(Diagonal(sqrt.(u) .* u .^ 2 .+ u))
end

# Custom Hamiltonian with Hessian `1 + u` restricted to `u ≥ 0` (exact derivative is `1`).
struct _NonNegLinearHessianHamiltonian <: DiscreteHamiltonian{Float64} end
function GeometricBrackets.hessian(
        ::_NonNegLinearHessianHamiltonian, ::DiscreteSpace, u::AbstractVector)
    any(<(0), u) && throw(DomainError(u, "requires u >= 0"))
    Matrix(Diagonal(1 .+ u))
end

# Custom flow with `J(u) = 2u` restricted to a closed interval `[lo, hi]`.
struct _BoxDomainFlow{ST <: DiscreteSpace{Float64}} <: AbstractFlow{Float64}
    space::ST
    lo::Float64
    hi::Float64
end
GeometricBrackets.space(f::_BoxDomainFlow) = f.space
function GeometricBrackets.jacobian(f::_BoxDomainFlow, u::AbstractVector)
    all(x -> f.lo <= x <= f.hi, u) || throw(DomainError(u, "outside [$(f.lo), $(f.hi)]"))
    Matrix(Diagonal(2 .* u))
end

@testset "$(rpad("Integrator Tests",80))" begin
    s = SplineSpace(UniformMesh(20, 2π), 3)
    sys = KdVSystem(s)
    u0 = project(s, cosine(2π))

    @testset "$(rpad("one step of every method runs and stays finite",76))" begin
        for meth in (ExplicitEuler(), RungeKutta4(), ImplicitMidpoint(),
            AverageVectorField(), AverageVectorField3(), AverageVectorField4(),
            Gonzalez(), GonzalezMass())
            for flow in (sys.flow1, sys.flow2)
                integ = Integrator(flow, meth, 1e-4)
                û = copy(u0)
                integrate_step!(û, integ)
                @test all(isfinite, û)
                @test û != u0
            end
        end
    end

    @testset "$(rpad("RungeKutta4 converges at fourth order",76))" begin
        rates = [1.5, 2.3]
        flow = _QuadraticODEFlow(s, rates)
        y0 = [1.2, 0.7]
        T = 0.5
        y_exact = y0 ./ (1 .+ rates .* y0 .* T)

        ns = (16, 32, 64)
        errs = map(ns) do n
            integ = Integrator(flow, RungeKutta4(), T / n)
            y = copy(y0)
            for _ in 1:n
                integrate_step!(y, integ)
            end
            maximum(abs, y .- y_exact)
        end
        @test all(errs[i + 1] < errs[i] for i in 1:(length(errs) - 1))
        orders = [log2(errs[i] / errs[i + 1]) for i in 1:(length(errs) - 1)]
        @test all(3.85 .< orders .< 4.15)
        @test 3.9 < last(orders) < 4.1
    end

    @testset "$(rpad("implicit midpoint reduces to the fixed point it defines",76))" begin
        integ = Integrator(sys.flow1, ImplicitMidpoint(), 1e-3)
        û = copy(u0)
        integrate_step!(û, integ)
        r = û .- u0 .- 1e-3 .* vectorfield(sys.flow1, (u0 .+ û) ./ 2)
        @test maximum(abs, r) < 1e-11
    end

    @testset "$(rpad("the discrete gradient really is one",76))" begin
        # the defining property: ḡ ⋅ Δû = ΔH exactly, which is what makes energy
        # conservation follow from antisymmetry alone
        for m in (Gonzalez(), GonzalezMass())
            x = copy(u0)
            y = u0 .+ 0.05 .* randn(length(u0))
            ḡ = GeometricBrackets.discrete_gradient(m, sys.flow1, x, y)
            ΔH = hamiltonian(sys.flow1, y) - hamiltonian(sys.flow1, x)
            @test dot(ḡ, y .- x) ≈ ΔH atol = 1e-12 * max(1, abs(ΔH))
        end
    end

    @testset "$(rpad("the rank-one correction vanishes for a quadratic Hamiltonian",76))" begin
        # which is where the name "midpoint discrete gradient" comes from: for a quadratic
        # Hamiltonian the method IS the plain midpoint rule
        x = copy(u0)
        y = u0 .+ 0.05 .* randn(length(u0))
        for m in (Gonzalez(), GonzalezMass())
            ḡ = GeometricBrackets.discrete_gradient(m, sys.flow2, x, y)
            @test ḡ ≈ gradient(sys.flow2, (x .+ y) ./ 2) atol = 1e-10
        end
    end

    @testset "$(rpad("discrete gradient Jacobian against finite differences",76))" begin
        x = copy(u0)
        y = u0 .+ 0.05 .* randn(length(u0))
        for m in (Gonzalez(), GonzalezMass())
            J = GeometricBrackets.discrete_gradient_jacobian(m, sys.flow1, x, y)
            h = 1e-6
            for k in (1, 7, 15)
                e = zeros(length(y))
                e[k] = h
                fd = (GeometricBrackets.discrete_gradient(m, sys.flow1, x, y .+ e) .-
                      GeometricBrackets.discrete_gradient(m, sys.flow1, x, y .- e)) ./ 2h
                @test J[:, k] ≈ fd atol = 1e-4 * max(1, maximum(abs, fd))
            end
        end
    end

    @testset "$(rpad("tangent map against finite differences",76))" begin
        for meth in (ImplicitMidpoint(), AverageVectorField(), AverageVectorField3(),
            AverageVectorField4(), Gonzalez(), ExplicitEuler())
            integ = Integrator(sys.flow1, meth, 1e-3)
            DΦ = tangent_map(integ, copy(u0))
            h = 1e-6
            for k in (1, 9, 17)
                e = zeros(length(u0))
                e[k] = h
                yp = u0 .+ e
                ym = u0 .- e
                integrate_step!(yp, integ)
                integrate_step!(ym, integ)
                @test DΦ[:, k] ≈ (yp .- ym) ./ 2h atol = 1e-5
            end
        end
    end

    @testset "$(rpad("hessian_directional and jacobian_directional against finite differences",76))" begin
        ch = CamassaHolmSystem(s)
        miura = MiuraSystem(s)
        v0 = project(s, miura_initial_v(2π))
        m0 = momentum(ch, project(s, x -> 1 + 0.5sin(x)))
        w = randn(length(u0))
        h = 1e-5

        for (H, x) in (
            (sys.H1, u0), (sys.H2, u0), (sys.C0, u0),
            (miura.H, v0), (ch.H1, m0), (ch.H2, m0),
            (_QuarticTestHamiltonian(), u0))
            D = GeometricBrackets.hessian_directional(H, s, x, w)
            for k in (1, 7, 15)
                e = zeros(length(x))
                e[k] = h
                fd = (hessian(H, s, x .+ e) * w .- hessian(H, s, x .- e) * w) ./ 2h
                @test D[:, k] ≈ fd atol = 1e-5 * max(1, maximum(abs, fd))
            end
        end

        for (flow, x) in (
            (sys.flow1, u0), (sys.flow2, u0), (miura.flow, v0),
            (ch.flow1, m0), (ch.flow2, m0))
            D = GeometricBrackets.jacobian_directional(flow, x, w)
            for k in (1, 7, 15)
                e = zeros(length(x))
                e[k] = h
                fd = (jacobian(flow, x .+ e) * w .- jacobian(flow, x .- e) * w) ./ 2h
                @test D[:, k] ≈ fd atol = 1e-4 * max(1, maximum(abs, fd))
            end
        end

        # Generic AbstractFlow fallback on a custom flow with exact analytic second derivative
        # ∂(J(u) v)/∂u = Diagonal(-2 .* rates .* v).
        rates = [0.7, 3.0]
        qflow = _QuadraticODEFlow(s, rates)
        x2 = [1.1, -0.8]
        v2 = [0.6, 1.3]
        D2 = GeometricBrackets.jacobian_directional(qflow, x2, v2)
        @test D2 ≈ Matrix(Diagonal(-2 .* rates .* v2)) atol = 1e-8

        # Domain-safe FD fallback near the positive boundary of BurgersSystem's sqrt gauge.
        bsys = BurgersSystem(3, 5)
        ub = fill(1.0, nbasis(bsys))
        ub[1] = 1e-7
        wb = ones(nbasis(bsys))
        Db = GeometricBrackets.jacobian_directional(bsys.flow, ub, wb)
        @test all(isfinite, Db)
        # Verify the near-boundary column against an explicit interior central difference.
        hb = 1e-12
        e1 = zeros(nbasis(bsys))
        e1[1] = hb
        fdb1 = (jacobian(bsys.flow, ub .+ e1) * wb .- jacobian(bsys.flow, ub .- e1) * wb) ./
               (2 * hb)
        @test Db[:, 1] ≈ fdb1 rtol = 1e-5

        for meth in (AverageVectorField3(), AverageVectorField4())
            integ_b = Integrator(bsys.flow, meth, 1e-5; û₀ = ub)
            ub_next = copy(ub)
            integrate_step!(ub_next, integ_b)
            @test all(isfinite, ub_next)
            @test ub_next != ub
            @test all(isfinite, tangent_map(integ_b, copy(ub)))
        end

        # One-sided stencil directly on a lower domain boundary `u[1] == 0`.
        bflow = _LowerBoundaryFlow(s)
        xb = [0.0, 1.0]
        vb = [0.7, 1.3]
        Dbnd = GeometricBrackets.jacobian_directional(bflow, xb, vb)
        @test Dbnd ≈ Matrix(Diagonal([(1.0) * vb[1], (2.5 + 1.0) * vb[2]])) atol = 1e-6

        # Near-boundary refinement stops before cancellation degrades a smooth stencil.
        Dlin = GeometricBrackets.hessian_directional(
            _NonNegLinearHessianHamiltonian(), s, [1e-7], [1.0])
        @test abs(Dlin[1, 1] - 1.0) < 1e-8

        # Tiny sub-eps domains `[0, 1e-16]` (positive one-sided) and `[-1e-16, 0]` (negative
        # one-sided) succeed below unit-scale `eps(Float64)`; an isolated-point domain throws.
        Dpos = GeometricBrackets.jacobian_directional(
            _BoxDomainFlow(s, 0.0, 1e-16), [0.0], [1.0])
        @test Dpos ≈ [2.0;;] atol = 1e-12
        Dneg = GeometricBrackets.jacobian_directional(
            _BoxDomainFlow(s, -1e-16, 0.0), [0.0], [1.0])
        @test Dneg ≈ [2.0;;] atol = 1e-12
        @test_throws r"^DomainError with 0\.0:\nfinite-difference perturbation left the domain on both sides of coordinate 1" GeometricBrackets.jacobian_directional(
            _BoxDomainFlow(s, 0.0, 0.0), [0.0], [1.0])
    end

    @testset "$(rpad("AverageVectorField3 and AverageVectorField4 Jacobians and orders",76))" begin
        miura = MiuraSystem(s)
        v0 = project(s, miura_initial_v(2π))
        dt = 2e-3
        h = 1e-6

        # Exact residual_jacobian! and residual_jacobian_initial on flow1, flow2, and Miura.
        for (flow, x) in ((sys.flow1, u0), (sys.flow2, u0), (miura.flow, v0))
            y = x .+ 0.02 .* randn(length(x))
            for meth in (AverageVectorField3(), AverageVectorField4())
                Jy = zeros(length(x), length(x))
                GeometricBrackets.residual_jacobian!(Jy, meth, flow, x, y, dt)
                Ju = GeometricBrackets.residual_jacobian_initial(meth, flow, x, y, dt)
                for k in (1, 8, 16)
                    e = zeros(length(x))
                    e[k] = h
                    rp, rm = similar(x), similar(x)
                    GeometricBrackets.residual!(rp, meth, flow, x, y .+ e, dt)
                    GeometricBrackets.residual!(rm, meth, flow, x, y .- e, dt)
                    fdy = (rp .- rm) ./ 2h
                    @test Jy[:, k] ≈ fdy atol = 1e-5 * max(1, maximum(abs, fdy))

                    GeometricBrackets.residual!(rp, meth, flow, x .+ e, y, dt)
                    GeometricBrackets.residual!(rm, meth, flow, x .- e, y, dt)
                    fdu = (rp .- rm) ./ 2h
                    @test Ju[:, k] ≈ fdu atol = 1e-5 * max(1, maximum(abs, fdu))
                end
            end
        end

        # Observed convergence orders on KdV flow1 against an independent RK4 reference.
        T_end = 0.04
        rk_ref = Integrator(sys.flow1, RungeKutta4(), T_end / 4096)
        u_ref = copy(u0)
        for _ in 1:4096
            integrate_step!(u_ref, rk_ref)
        end

        for (meth, expected_order) in (
            (AverageVectorField(), 2),
            (AverageVectorField3(), 3),
            (AverageVectorField4(), 4))
            ns = (16, 32, 64, 128)
            errs = map(ns) do n
                integ = Integrator(sys.flow1, meth, T_end / n; û₀ = u0)
                u = copy(u0)
                for _ in 1:n
                    integrate_step!(u, integ)
                end
                maximum(abs, u .- u_ref)
            end
            @test all(errs[i + 1] < errs[i] for i in 1:(length(errs) - 1))
            orders = [log2(errs[i] / errs[i + 1]) for i in 1:(length(errs) - 1)]
            @test (expected_order - 0.15) < last(orders) < (expected_order + 0.15)
        end

        # One-step Poisson-map defect scales as O(dt^(p+1)) and stays nonzero for all AVF variants.
        dts = (2e-3, 1e-3, 5e-4)
        for (meth, expected_rate) in (
            (AverageVectorField(), 3),
            (AverageVectorField3(), 4),
            (AverageVectorField4(), 5))
            pds = [poisson_defect(Integrator(sys.flow1, meth, d; û₀ = u0), copy(u0))
                   for d in dts]
            @test all(>(1e-10), pds)
            rate = log2(pds[end - 1] / pds[end])
            @test (expected_rate - 0.25) < rate < (expected_rate + 0.25)
        end

        # AverageVectorField4 is time-symmetric (Φ_{-Δt} ∘ Φ_{Δt} = id); AverageVectorField3 is not.
        dt_sym = 1e-2
        u_avf4 = copy(u0)
        integrate_step!(u_avf4, Integrator(sys.flow1, AverageVectorField4(), dt_sym; û₀ = u0))
        integrate_step!(u_avf4, Integrator(sys.flow1, AverageVectorField4(), -dt_sym; û₀ = u0))
        @test maximum(abs, u_avf4 .- u0) < 1e-13

        u_avf3 = copy(u0)
        integrate_step!(u_avf3, Integrator(sys.flow1, AverageVectorField3(), dt_sym; û₀ = u0))
        integrate_step!(u_avf3, Integrator(sys.flow1, AverageVectorField3(), -dt_sym; û₀ = u0))
        @test maximum(abs, u_avf3 .- u0) > 1e-7

        # Quadrature nodes are constructed in the state's precision so BigFloat steps
        # conserve energy far below Float64 precision.
        τ1, τ2 = GeometricBrackets._avf_nodes(BigFloat)
        @test τ1 isa BigFloat && τ2 isa BigFloat
        @test abs(τ1 + τ2 - one(BigFloat)) < BigFloat(1e-70)
        @test abs((τ2 - τ1)^2 - inv(BigFloat(3))) < BigFloat(1e-70)

        s_big = SplineSpace(UniformMesh(12, BigFloat(2) * BigFloat(pi)), 3)
        f_big = HamiltonianFlow(s_big, kdv_bracket_1(s_big), KdVHamiltonian1{BigFloat}())
        u_big0 = project(s_big, x -> cos(x))
        H0_big = hamiltonian(f_big, u_big0)
        for meth in (AverageVectorField(), AverageVectorField3(), AverageVectorField4())
            integ_big = Integrator(f_big, meth, BigFloat(1e-2); û₀ = u_big0)
            u_big = copy(u_big0)
            integrate_step!(u_big, integ_big)
            @test u_big != u_big0
            rel_err = abs(hamiltonian(f_big, u_big) - H0_big) / abs(H0_big)
            @test rel_err < BigFloat(1e-50)
        end
    end

    @testset "$(rpad("isenergypreserving dispatches on method and bracket",76))" begin
        ch = CamassaHolmSystem(s)
        miura = MiuraSystem(s)
        Λ = Matrix{Float64}(I, nbasis(s), nbasis(s))
        mflow = MetriplecticFlow(s, sys.bracket1, ProjectorBracket(s, Λ), sys.H2,
            QuadraticHamiltonian(Matrix(stiffness_matrix(s))))
        f_sextic = HamiltonianFlow(s, sys.bracket1, _SexticTestHamiltonian())
        f_kdv3 = HamiltonianFlow(s, sys.bracket1, KdVHamiltonian3())
        f_gauged = HamiltonianFlow(s, sys.bracket1, burgers_casimir(s))

        for meth in (AverageVectorField(), AverageVectorField3(), AverageVectorField4())
            @test GeometricBrackets.isenergypreserving(meth, sys.flow1)
            @test GeometricBrackets.isenergypreserving(meth, miura.flow)
            @test GeometricBrackets.isenergypreserving(meth, ch.flow1)
            @test GeometricBrackets.isenergypreserving(meth, f_kdv3)
            @test !GeometricBrackets.isenergypreserving(meth, f_sextic)
            @test !GeometricBrackets.isenergypreserving(meth, f_gauged)
            @test !GeometricBrackets.isenergypreserving(meth, sys.flow2)
            @test !GeometricBrackets.isenergypreserving(meth, ch.flow2)
            @test !GeometricBrackets.isenergypreserving(meth, mflow)
        end

        for meth in (Gonzalez(), GonzalezMass())
            @test GeometricBrackets.isenergypreserving(meth, sys.flow1)
            @test GeometricBrackets.isenergypreserving(meth, sys.flow2)
            @test GeometricBrackets.isenergypreserving(meth, miura.flow)
            @test !GeometricBrackets.isenergypreserving(meth, mflow)
        end

        @test !GeometricBrackets.isenergypreserving(ImplicitMidpoint(), sys.flow1)
        @test GeometricBrackets.isenergypreserving(ImplicitMidpoint(), sys.flow2)
        @test GeometricBrackets.isenergypreserving(ImplicitMidpoint(), ch.flow2)
        @test !GeometricBrackets.isenergypreserving(ImplicitMidpoint(), miura.flow)

        for meth in (ExplicitEuler(), RungeKutta4())
            @test !GeometricBrackets.isenergypreserving(meth, sys.flow1)
            @test !GeometricBrackets.isenergypreserving(meth, sys.flow2)
        end

        # Non-antisymmetric ConstantBracket(I) is rejected by every bracket-based rule.
        f_sym_quad = HamiltonianFlow(s, ConstantBracket(Λ), QuadraticHamiltonian(Λ))
        f_sym_ch1 = HamiltonianFlow(s, ConstantBracket(Λ), CamassaHolmHamiltonian1(s))
        for meth in (AverageVectorField(), AverageVectorField3(), AverageVectorField4(),
            Gonzalez(), GonzalezMass(), ImplicitMidpoint())
            @test !GeometricBrackets.isenergypreserving(meth, f_sym_quad)
        end
        @test !GeometricBrackets.isenergypreserving(ImplicitMidpoint(), f_sym_ch1)

        @test GeometricBrackets.isenergypreserving(
            ProjectionMethod(ImplicitMidpoint(), (sys.H1, sys.H2)), sys.flow1)
        @test !GeometricBrackets.isenergypreserving(
            ProjectionMethod(ImplicitMidpoint(), (sys.H2,)), sys.flow1)
        # Freshly constructed array-holding Hamiltonians match structurally.
        @test GeometricBrackets.isenergypreserving(
            ProjectionMethod(ImplicitMidpoint(), (QuadraticHamiltonian(copy(mass_matrix(s))),)),
            sys.flow2)
        @test GeometricBrackets.isenergypreserving(
            ProjectionMethod(ImplicitMidpoint(), (CamassaHolmHamiltonian1(s),)), ch.flow2)
        @test GeometricBrackets.isenergypreserving(
            ProjectionMethod(ImplicitMidpoint(), (CamassaHolmHamiltonian2(s),)), ch.flow1)
        @test !GeometricBrackets.isenergypreserving(
            ProjectionMethod(ImplicitMidpoint(), (CamassaHolmHamiltonian2(s),)), ch.flow2)
    end

    @testset "$(rpad("implicit midpoint IS a Poisson map, AVF is not",76))" begin
        # P¹ is constant, so implicit midpoint is the Cayley transform of P¹ times a
        # symmetric matrix, which preserves P¹ exactly. Ge-Marsden then says no method can
        # be both this and exactly energy-preserving.
        mid = Integrator(sys.flow1, ImplicitMidpoint(), 2e-3)
        avf = Integrator(sys.flow1, AverageVectorField(), 2e-3)
        avf3 = Integrator(sys.flow1, AverageVectorField3(), 2e-3)
        avf4 = Integrator(sys.flow1, AverageVectorField4(), 2e-3)
        dgr = Integrator(sys.flow1, Gonzalez(), 2e-3)
        eul = Integrator(sys.flow1, ExplicitEuler(), 2e-3)
        @test poisson_defect(mid, copy(u0)) < 1e-13
        @test poisson_defect(avf, copy(u0)) > 1e-7
        @test poisson_defect(avf3, copy(u0)) > 1e-7
        @test poisson_defect(avf4, copy(u0)) > 1e-7
        @test poisson_defect(dgr, copy(u0)) > 1e-9
        @test poisson_defect(eul, copy(u0)) > 1e-2
    end

    @testset "$(rpad("stability limit and explicit stability",76))" begin
        dtmax = GeometricBrackets.stability_limit(sys.flow1, copy(u0))
        @test dtmax > 0
        # stable at 40% of the limit, unstable at 160%
        for (factor, stable) in ((0.4, true), (1.6, false))
            integ = Integrator(sys.flow1, RungeKutta4(), factor * dtmax)
            û = copy(u0)
            for _ in 1:400
                integrate_step!(û, integ)
                all(isfinite, û) || break
            end
            grew = !all(isfinite, û) || maximum(abs, û) > 100 * maximum(abs, u0)
            @test grew == !stable
        end
    end

    @testset "$(rpad("the spectral radius reproduces the values quoted in the notes",76))" begin
        # Section 5 of discrete-kdv-brackets-notes.tex quotes rho = 115, 274, 907, 2170 at
        # N = 12, 16, 24, 32 for p = 3 on the first flow, and kdvsim.py checks the same four
        # figures. This is the one place where the step size of every explicit run in the
        # manuscript is pinned, so a change in the assembly should fail here rather than
        # show up as a silent disagreement with the notes.
        ρ_ref = (12 => 115.0, 16 => 274.0, 24 => 907.0, 32 => 2170.0)
        ρ = Float64[]
        for (N, ref) in ρ_ref
            sN = SplineSpace(N, 3; L = 2π)
            sysN = KdVSystem(sN)
            r = 2 * sqrt(2) /
                GeometricBrackets.stability_limit(sysN.flow1, project(sN, sin))
            push!(ρ, r)
            @test isapprox(r, ref; rtol = 5e-3)
        end
        # and it grows as h^-3
        for (i, (a, b)) in enumerate(((12, 16), (16, 24), (24, 32)))
            @test isapprox(ρ[i + 1] / ρ[i], (b / a)^3; rtol = 0.03)
        end
    end

    @testset "$(rpad("projection method holds several invariants at once",76))" begin
        # projecting onto both Hamiltonians alone LOSES the Casimir, because the correction
        # direction is not mass-neutral; a third multiplier along g restores all three
        both = ProjectionMethod(ImplicitMidpoint(), (sys.H1, sys.H2))
        three = ProjectionMethod(ImplicitMidpoint(), (sys.H1, sys.H2, sys.C0))

        t2 = integrate(sys, Integrator(sys.flow1, both, 2e-3), u0, 100; stride = 10)
        @test drift(t2, :H1) < 1e-12
        @test drift(t2, :H2) < 1e-12

        t3 = integrate(sys, Integrator(sys.flow1, three, 2e-3), u0, 100; stride = 10)
        @test drift(t3, :H1) < 1e-12
        @test drift(t3, :H2) < 1e-12
        @test absolute_drift(t3, :C0) < 1e-12
    end

    @testset "$(rpad("LU and QR agree, so the linear method is a performance choice",76))" begin
        # Both are linear methods of one GeometricSolvers Newton; the linear method replaces
        # only the factorisation inside its Newton loop, so the two must produce the same
        # step -- it is a performance substitution, not a different method.
        lu_newton = Newton(; linsolve = LUFactorization())
        qr_newton = Newton(; linsolve = QRFactorization())
        for meth in (ImplicitMidpoint(), AverageVectorField(), AverageVectorField3(),
            AverageVectorField4(), Gonzalez())
            a = copy(u0)
            b = copy(u0)
            integrate_step!(a, Integrator(sys.flow1, meth, 1e-3; solver = lu_newton))
            integrate_step!(b, Integrator(sys.flow1, meth, 1e-3; solver = qr_newton))
            @test a ≈ b atol = 1e-11
            @test a != u0
        end
        # and over a run
        ta = integrate(sys,
            Integrator(sys.flow1, ImplicitMidpoint(), 1e-3; solver = lu_newton),
            u0,
            100;
            stride = 10)
        tb = integrate(sys,
            Integrator(sys.flow1, ImplicitMidpoint(), 1e-3; solver = qr_newton),
            u0,
            100;
            stride = 10)
        @test ta.final ≈ tb.final atol = 1e-10
        @test drift(ta, :H1) ≈ drift(tb, :H1) rtol = 1e-6
    end

    @testset "$(rpad("the mixed two-field formulation reproduces the dense one",76))" begin
        # The mixed formulation solves 2N equations in (y, v) instead of N in y, and never
        # forms Minv*K*Minv. Its residual is the dense one premultiplied by the mass matrix,
        # so it describes the *same* step: the two must agree to solver tolerance, and the
        # substitution is a performance one exactly as QR-for-LU is.
        for flow in (sys.flow2,)          # AffineBracket only; see `kernel_operator`
            a = copy(u0)
            b = copy(u0)
            integrate_step!(a, Integrator(flow, ImplicitMidpoint(), 1e-3; û₀ = u0))
            integrate_step!(b, Integrator(flow, ImplicitMidpoint(), 1e-3; û₀ = u0,
                formulation = :mixed))
            @test a ≈ b atol = 1e-11
            @test a != u0
        end

        # and over a run, including the conserved quantities, which is the real test: an
        # equivalent step that drifted differently would mean the formulations are not
        # actually the same method.
        ta = integrate(sys, Integrator(sys.flow2, ImplicitMidpoint(), 1e-3; û₀ = u0),
            u0, 100; stride = 10)
        tb = integrate(sys,
            Integrator(sys.flow2, ImplicitMidpoint(), 1e-3; û₀ = u0,
                formulation = :mixed),
            u0,
            100; stride = 10)
        @test ta.final ≈ tb.final atol = 1e-10
        # H2 is this flow's Hamiltonian and C0 its Casimir, and both are held to round-off.
        # H1 is *not* conserved on the second bracket -- it drifts at 5.6e-5 over these 100
        # steps -- so the test is that the two formulations drift the *same*, which is the
        # statement that they are the same method. Asserting an absolute bound on H1 here
        # would be asserting something false about implicit midpoint on flow2.
        @test drift(tb, :H2) < 1e-12
        @test drift(ta, :H2) < 1e-12
        @test absolute_drift(tb, :C0) < 1e-12
        @test drift(ta, :H1) ≈ drift(tb, :H1) rtol = 1e-6
    end

    @testset "$(rpad("the mixed formulation keeps its Jacobian sparse",76))" begin
        # The Jacobian buffer and the factor are fields of the state of the first `Newton` of
        # the default `Fallback`; GeometricSolvers has no accessor for either.
        newton_state(integ) = integ.solver.state.states[1]
        integ = Integrator(sys.flow2, ImplicitMidpoint(), 1e-3; û₀ = u0,
            formulation = :mixed)
        N = nbasis(s)
        J = newton_state(integ).J
        @test J isa SparseArrays.SparseMatrixCSC
        @test size(J) == (2N, 2N)
        # the pattern is fixed for the whole run, which is what lets the solver reuse one
        # symbolic factorization -- and `mixed_jacobian!` errors if it ever grows
        nz = SparseArrays.nnz(J)
        u = copy(u0)
        for _ in 1:5
            integrate_step!(u, integ)
            @test SparseArrays.nnz(newton_state(integ).J) == nz
        end
        @test u != u0
        # and it is genuinely sparse: the stored count grows like N, not N². At the N = 20 of
        # this testset a banded 2N × 2N matrix is still a third full, so the meaningful
        # assertion is the scaling rather than a fraction at one size.
        s2 = SplineSpace(UniformMesh(4 * N, 2π), degree(s))
        sys2 = KdVSystem(s2)
        integ2 = Integrator(sys2.flow2, ImplicitMidpoint(), 1e-3;
            û₀ = project(s2, cosine(2π)), formulation = :mixed)
        nz2 = SparseArrays.nnz(newton_state(integ2).J)
        @test nz2 / nz ≈ 4 rtol = 0.05        # O(N), not O(N²) -- which would be 16
        # Sparspak's LU, not UMFPACK: UMFPACK mis-handles this block structure from N = 768
        # up. See the comment in the Integrator constructor.
        @test nameof(typeof(newton_state(integ).fac)) === :SparspakLU
        @test nameof(typeof(integ.solver.state.states[2].fac)) === :SparspakLU
        # and a caller's linear method still wins over that choice
        integ_u = Integrator(sys.flow2, ImplicitMidpoint(), 1e-3; û₀ = u0,
            formulation = :mixed,
            solver = Newton(; linsolve = UMFPACKFactorization()))
        @test nameof(typeof(integ_u.solver.state.fac)) === :UMFPACKLU
    end

    @testset "$(rpad("the mixed formulation refuses what it cannot do",76))" begin
        # Only ImplicitMidpoint is implemented: AverageVectorField needs one auxiliary per
        # quadrature node and the discrete-gradient methods carry a rank-one term.
        for meth in (AverageVectorField(), AverageVectorField3(), AverageVectorField4(),
            Gonzalez(), GonzalezMass())
            @test_throws r"^ArgumentError: formulation = :mixed is implemented for ImplicitMidpoint only" Integrator(
                sys.flow2, meth, 1e-3; formulation = :mixed)
        end
        # and only an AffineBracket: the others store the sandwiched Minv*K*Minv, so the
        # weak-form block cannot be recovered
        @test_throws ArgumentError Integrator(sys.flow1, ImplicitMidpoint(), 1e-3;
            formulation = :mixed)
        @test_throws ArgumentError Integrator(sys.flow2, ImplicitMidpoint(), 1e-3;
            formulation = :nonsense)
    end

    @testset "$(rpad("the large-amplitude Miura run agrees with a line search",76))" begin
        # The fast path takes a full Newton step. Where that fails, the default `Fallback`
        # redoes the step from uⁿ with a line search rather than accepting it as it stands.
        # The large-amplitude Miura initial condition is the hardest start of the suite.
        sm = SplineSpace(64, 3; L = 2π)
        sysm = KdVSystem(sm)
        w0 = miura_map(sm, project(sm, miura_initial_v(2π)))

        integ = Integrator(sysm.flow2, ImplicitMidpoint(), 1e-3)

        # 400 steps run without a single warning reaching the user
        w = copy(w0)
        @test_nowarn for _ in 1:400
            integrate_step!(w, integ)
        end
        @test all(isfinite, w)
        @test w != w0

        # and the trajectory matches the one a line search would have produced throughout
        back = Integrator(sysm.flow2, ImplicitMidpoint(), 1e-3;
            solver = Newton(; globalization = Backtracking()))
        wb = copy(w0)
        for _ in 1:400
            integrate_step!(wb, back)
        end
        @test maximum(abs, w .- wb) < 1e-8 * maximum(abs, wb)
    end

    @testset "$(rpad("solver is built once and reused across steps",76))" begin
        integ = Integrator(sys.flow1, ImplicitMidpoint(), 1e-3)
        solver = integ.solver
        # The residual buffer of the first `Newton` holds the residual of the last iterate. It
        # starts as NaN here, so a step that solves with any other solver leaves it NaN.
        Fx = integ.solver.state.states[1].Fx
        fill!(Fx, NaN)
        û = copy(u0)
        for _ in 1:5
            integrate_step!(û, integ)
        end
        @test integ.solver === solver
        @test integ.solver.x === integ.cache[2]
        r = similar(û)
        GeometricBrackets.residual!(
            r, ImplicitMidpoint(), sys.flow1, integ.cache[1], û, 1e-3)
        @test all(isfinite, Fx)
        @test maximum(abs, Fx .- r) < 1e-14
    end

    # keywords that `Integrator` does not take
    removed = (:refactorize, :linesearch, :fallback_linesearch, :linear_solver_method,
        :verbosity)

    @testset "$(rpad("the default solver, and a solver of the caller",76))" begin
        for formulation in (:dense, :mixed)
            integ = Integrator(sys.flow2, ImplicitMidpoint(), 1e-3; û₀ = u0, formulation)
            m = integ.solver.method
            @test m isa Fallback
            @test length(m.members) == 2
            for member in m.members
                @test member isa Newton
                @test member.linsolve === LUFactorization()
                @test member.reuse === nothing    # a fresh factor at every iteration
            end
            @test m.members[1].globalization isa Static
            @test m.members[2].globalization isa Backtracking
        end

        # a caller's method is the one that solves, a `Newton` alone or a `Fallback`
        for m in (Newton(; linsolve = QRFactorization()),
            Fallback(Newton(; globalization = Backtracking())))
            integ = Integrator(sys.flow1, ImplicitMidpoint(), 1e-3; solver = m)
            @test integ.solver.method === m
            û = copy(u0)
            integrate_step!(û, integ)
            @test û != u0
            r = û .- u0 .- 1e-3 .* vectorfield(sys.flow1, (u0 .+ û) ./ 2)
            @test maximum(abs, r) < 1e-11
            @test GeometricBrackets.laststep(integ).status.code == SUCCESS
            @test GeometricBrackets.laststep(integ).member == 1
        end

        # a solver that is no `NonlinearMethod`, and each removed keyword, is an error
        @test_throws r"^TypeError: in keyword argument solver, expected GeometricSolvers\.NonlinearMethod" Integrator(
            sys.flow1, ImplicitMidpoint(), 1e-3; solver = :newton)
        # `Options` raises the error, and Julia's printed text of it is no stable phrase
        for name in removed
            # ast-grep-ignore: test-throws-bare-type
            @test_throws MethodError Integrator(
                sys.flow1, ImplicitMidpoint(), 1e-3; (name => 5,)...)
        end
    end

    @testset "$(rpad("an unconverged step warns, and laststep records it",76))" begin
        # This step takes two Newton iterations with the default options, so a cap of one
        # iteration leaves both members of the default unconverged.
        integ = Integrator(sys.flow1, ImplicitMidpoint(), 1e-3; max_iterations = 1)
        @test GeometricBrackets.laststep(integ) === nothing
        û = copy(u0)
        @test_logs (:warn, r"the nonlinear solver did not converge") integrate_step!(û, integ)
        rec = GeometricBrackets.laststep(integ)
        @test rec.member == 2
        @test rec.status.code != SUCCESS
        @test all(isfinite, û)
        @test û != u0

        # with the default options the same step converges on the first member
        ok = Integrator(sys.flow1, ImplicitMidpoint(), 1e-3)
        v = copy(u0)
        @test_logs integrate_step!(v, ok)
        @test GeometricBrackets.laststep(ok).member == 1
        @test GeometricBrackets.laststep(ok).status.code == SUCCESS

        # each step starts from uⁿ, not from the iterate of the step before: the same step
        # taken again takes the same iterations, although the last iterate is its root
        n₁ = GeometricBrackets.laststep(ok).status.iterations
        v₂ = copy(u0)
        integrate_step!(v₂, ok)
        @test GeometricBrackets.laststep(ok).status.iterations == n₁ > 1
        @test v₂ ≈ v atol = 1e-14

        # and so does the mixed step, whose auxiliary is re-seeded from uⁿ: the same step
        # taken again takes the same iterations. An auxiliary kept from the step before starts
        # the first step from v = 0 and the repeat from its root, so the counts differ.
        mixed = Integrator(
            sys.flow2, ImplicitMidpoint(), 1e-3; û₀ = u0, formulation = :mixed)
        integrate_step!(copy(u0), mixed)
        n_mixed = GeometricBrackets.laststep(mixed).status.iterations
        integrate_step!(copy(u0), mixed)
        @test GeometricBrackets.laststep(mixed).status.iterations == n_mixed > 1

        # an explicit method solves nothing, so it has no record
        @test_throws r"^ArgumentError: laststep: the explicit method" GeometricBrackets.laststep(
            Integrator(sys.flow1, ExplicitEuler(), 1e-3))
    end

    @testset "$(rpad("a singular Newton matrix ends the step with an explanation",76))" begin
        status(code) = SolverStatus{Float64}(code, Int32(0), NaN, NaN, Int32(0), false)
        err = try
            GeometricBrackets._step_outcome(status(SINGULAR))
            nothing
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("singular", err.msg)
        @test occursin("step size", err.msg)
        @test (@test_logs GeometricBrackets._step_outcome(status(SUCCESS))) === nothing
        # every other code warns
        for code in (MAXITERS, STALLED, NONFINITE, LINESEARCH_FAILED)
            @test_logs (:warn, r"did not converge") GeometricBrackets._step_outcome(
                status(code))
        end
    end

    @testset "$(rpad("the options reach the solve",76))" begin
        # the same step as above: two iterations with the default options, one allowed here
        integ = Integrator(sys.flow1, ImplicitMidpoint(), 1e-3; max_iterations = 1)
        @test integ.solver.options.max_iterations == 1
        @test integ.solver.options.min_iterations == 1
        û = copy(u0)
        @test_logs (:warn,) integrate_step!(û, integ)
        @test GeometricBrackets.laststep(integ).status.code != SUCCESS

        ok = Integrator(sys.flow1, ImplicitMidpoint(), 1e-3)
        @test ok.solver.options.max_iterations == 40
        @test ok.solver.options.f_abstol == default_f_abstol(Float64, nbasis(s))
        @test ok.solver.options.f_reltol == 0
        v = copy(u0)
        integrate_step!(v, ok)
        @test GeometricBrackets.laststep(ok).status.code == SUCCESS
        # the residual test is `f_abstol` alone: the step ends below it
        @test GeometricBrackets.laststep(ok).status.fnorm <= ok.solver.options.f_abstol

        # another keyword of `Options` reaches it too, and one it does not take is its error
        @test Integrator(sys.flow1, ImplicitMidpoint(), 1e-3;
            f_reltol = 1e-3).solver.options.f_reltol == 1e-3
        # ast-grep-ignore: test-throws-bare-type
        @test_throws MethodError Integrator(
            sys.flow1, ImplicitMidpoint(), 1e-3; verbosity = 0)
        # and `Options` refuses the values it cannot take
        for (kw, pattern) in (
            ((f_abstol = -1.0,), r"^ArgumentError: f_abstol must be non-negative"),
            ((f_abstol = NaN,), r"^ArgumentError: f_abstol must be non-negative"),
            ((min_iterations = 3, max_iterations = 2),
            r"^ArgumentError: max_iterations = 2 is below min_iterations = 3"))
            @test_throws pattern Integrator(sys.flow1, ImplicitMidpoint(), 1e-3; kw...)
        end
    end

    @testset "$(rpad("a tolerance from the state, and the keywords of an explicit method",76))" begin
        N = nbasis(s)
        tol(û₀) = Integrator(sys.flow1, ImplicitMidpoint(), 1e-3; û₀).solver.options.f_abstol
        all_nan = fill(NaN, N)
        one_nan = copy(u0)
        one_nan[3] = NaN
        one_inf = copy(u0)
        one_inf[3] = Inf

        # a `û₀` that holds a `NaN` sets no amplitude, so it counts as no `û₀`
        @test tol(all_nan) == default_f_abstol(Float64, N)
        @test tol(one_nan) == default_f_abstol(Float64, N)
        @test default_f_abstol(Float64, N) > 0
        # an `Inf` does set one, as `default_f_abstol` gives it
        @test tol(one_inf) == Inf
        # and any other `û₀` keeps the value of `default_f_abstol`
        for û₀ in (nothing, zeros(N), 3e8 .* u0)
            @test tol(û₀) == default_f_abstol(Float64, N, û₀)
        end
        @test tol(3e8 .* u0) > default_f_abstol(Float64, N)

        # a step of a `NaN` state then warns once, and its status says why
        integ = Integrator(sys.flow1, ImplicitMidpoint(), 1e-3; û₀ = all_nan)
        @test_logs (:warn, r"the nonlinear solver did not converge") integrate_step!(
            copy(all_nan), integ)
        @test GeometricBrackets.laststep(integ).status.code == NONFINITE

        # a caller's `f_abstol` goes to `Options` unchanged, so a `NaN` one is its error
        @test_throws r"^ArgumentError: f_abstol must be non-negative" Integrator(
            sys.flow1, ImplicitMidpoint(), 1e-3; û₀ = u0, f_abstol = NaN)

        # an explicit method builds the `Options` too, so it refuses the same keywords and
        # values, and takes the same `û₀`
        for meth in (ExplicitEuler(), RungeKutta4())
            @test Integrator(sys.flow1, meth, 1e-3) isa Integrator
            @test Integrator(sys.flow1, meth, 1e-3; û₀ = all_nan) isa Integrator
            for name in removed
                # ast-grep-ignore: test-throws-bare-type
                @test_throws MethodError Integrator(
                    sys.flow1, meth, 1e-3; (name => 5,)...)
            end
            @test_throws r"^ArgumentError: f_abstol must be non-negative" Integrator(
                sys.flow1, meth, 1e-3; f_abstol = -1.0)
        end
    end
end
