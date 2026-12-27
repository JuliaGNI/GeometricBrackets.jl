using GeometricBase: functions, invariants, parameters, periodicity
using GeometricBrackets
using GeometricBrackets: GaugedCasimir, bracket_directional
using GeometricEquations:
                          MetriplecticODEProblem, PoissonODEProblem, StateVariable,
                          datatype, equation,
                          hasentropy, hashamiltonian, hasinitialguess, hasinvariants,
                          hasmetric, hasparameters,
                          hasperiodicity, haspoisson, hasvectorfield, initialguess,
                          isconstantbracket,
                          isconstantmetric
using LinearAlgebra
using Random
using SimpleSplines: UniformMesh
using Test

include(joinpath(@__DIR__, "..", "helpers", "allocations.jl"))

function parse_toml_sections(path::AbstractString)
    sections = Dict{String, Dict{String, String}}()
    current = ""
    for raw in eachline(path)
        line = strip(split(raw, '#'; limit = 2)[1])
        isempty(line) && continue
        if startswith(line, '[') && endswith(line, ']')
            current = strip(line[2:(end - 1)])
            get!(sections, current, Dict{String, String}())
        elseif occursin('=', line)
            k, v = split(line, '='; limit = 2)
            get!(sections, current, Dict{String, String}())[strip(k)] = strip(strip(v), '"')
        end
    end
    return sections
end

function random_vector(rng::AbstractRNG, ::Type{T}, n::Int) where {T}
    T[randn(rng) for _ in 1:n]
end

struct ZeroBasedVector{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::ZeroBasedVector) = size(v.data)
Base.axes(v::ZeroBasedVector) = (0:(length(v.data) - 1),)
Base.getindex(v::ZeroBasedVector, i::Int) = v.data[i + 1]
Base.setindex!(v::ZeroBasedVector, val, i::Int) = (v.data[i + 1] = val)
Base.IndexStyle(::Type{<:ZeroBasedVector}) = IndexLinear()
function Base.similar(v::ZeroBasedVector, ::Type{S}, dims::Dims) where {S}
    ZeroBasedVector(Vector{S}(undef, dims...))
end

@testset "$(rpad("GeometricEquations Extension Tests", 80))" begin
    rng = MersenneTwister(0x7c3e91a5)
    s12 = SplineSpace(UniformMesh(12, 2π), 3)
    kdv12 = KdVSystem(s12)
    N12 = nbasis(s12)
    M12 = Matrix(mass_matrix(s12))
    K12 = Matrix(stiffness_matrix(s12))
    H12_quad = QuadraticHamiltonian(M12)
    S12_quad = QuadraticHamiltonian(K12)
    Λ12 = Matrix{Float64}(I, N12, N12)

    s_lag = LagrangeSpace(1, 9; L = 2π)
    burg = BurgersSystem(s_lag)

    s16 = SplineSpace(UniformMesh(16, 2π), 3)
    H16 = QuadraticHamiltonian(Matrix(mass_matrix(s16)))
    arak = Arakawa(4, 4, 0.7, 1.3)

    @testset "$(rpad("Project.toml hygiene and extension loading", 76))" begin
        root = pkgdir(GeometricBrackets)
        proj_path = joinpath(root, "Project.toml")
        test_proj_path = joinpath(root, "test", "Project.toml")
        proj_text = read(proj_path, String)
        proj = parse_toml_sections(proj_path)
        test_proj = parse_toml_sections(test_proj_path)

        deps = get(proj, "deps", Dict{String, String}())
        weakdeps = get(proj, "weakdeps", Dict{String, String}())
        extensions = get(proj, "extensions", Dict{String, String}())
        compat = get(proj, "compat", Dict{String, String}())
        sources = get(proj, "sources", Dict{String, String}())
        test_sources = get(test_proj, "sources", Dict{String, String}())

        @test !haskey(deps, "GeometricEquations")
        @test get(weakdeps, "GeometricEquations", "") ==
              "c85262ba-a08a-430a-b926-d29770767bf2"
        @test get(extensions, "GeometricBracketsEquationsExt", "") == "GeometricEquations"
        @test get(compat, "GeometricEquations", "") == "0.21.11"
        @test !occursin("GeometricIntegrators", proj_text)
        @test !haskey(sources, "GeometricEquations")
        @test !haskey(test_sources, "GeometricEquations")

        ext = Base.get_extension(GeometricBrackets, :GeometricBracketsEquationsExt)
        @test ext isa Module

        @test Base.ispublic(GeometricBrackets, :bracket_directional)
        @test Base.ispublic(GeometricBrackets, :GaugedCasimir)
        @test !Base.isexported(GeometricBrackets, :bracket_directional)
        @test !Base.isexported(GeometricBrackets, :GaugedCasimir)
    end

    @testset "$(rpad("PoissonODEProblem mapping, traits, and analytic derivative parity", 76))" begin
        s = s12
        kdv = kdv12
        N = N12
        q0 = 0.35 .* random_vector(rng, Float64, N)
        g = 0.7 .* random_vector(rng, Float64, N)
        dq = 0.5 .* random_vector(rng, Float64, N)
        t = 0.42

        # Miura bracket at a smooth mKdV state
        v_miura = project(s, miura_initial_v(2π))
        flow_miura = HamiltonianFlow(s, kdv_miura_bracket(s, v_miura), kdv.H2)

        # Burgers GaugedBracket needs strictly positive state
        q_pos = 1.5 .+ 0.25 .* abs.(random_vector(rng, Float64, nbasis(s_lag)))
        g_pos = 0.6 .* random_vector(rng, Float64, nbasis(s_lag))
        dq_pos = 0.4 .* random_vector(rng, Float64, nbasis(s_lag))

        # Arakawa and PoissonTensor on a 4×4 periodic grid (N = 16)
        pt = PoissonTensor(Float64, 4, 4, arak)
        q16 = 0.4 .* random_vector(rng, Float64, 16)
        g16 = 0.8 .* random_vector(rng, Float64, 16)
        dq16 = 0.6 .* random_vector(rng, Float64, 16)

        cases = [
            ("ConstantBracket (KdV1)", kdv.flow1, q0, g, dq, true),
            ("AffineBracket (KdV2)", kdv.flow2, q0, g, dq, false),
            ("GaugedBracket (Burgers)", burg.flow, q_pos, g_pos, dq_pos, false),
            ("MiuraBracket", flow_miura, q0, g, dq, false),
            ("Arakawa", HamiltonianFlow(s16, arak, H16), q16, g16, dq16, false),
            ("PoissonTensor", HamiltonianFlow(s16, pt, H16), q16, g16, dq16, false)
        ]

        for (label, flow, q_vec, g_vec, dq_vec, expect_const) in cases
            @testset "$label" begin
                prob = PoissonODEProblem(flow, (0.0, 1.0), 0.05, q_vec)
                equ = equation(prob)
                fns = functions(prob)
                p = parameters(prob)
                n = length(flow)

                @test prob isa PoissonODEProblem
                @test haspoisson(prob) === true
                @test hashamiltonian(prob) === true
                @test hasvectorfield(prob) === true
                @test hasinitialguess(prob) === true
                @test isconstantbracket(prob) === expect_const

                @test equ.∇H !== nothing
                @test equ.v !== nothing
                @test equ.hessian !== nothing
                @test equ.poisson_directional !== nothing
                @test equ.jacobian !== nothing

                tol(x) = 16 * eps(Float64) * max(1.0, maximum(abs, x))

                H_ref = GeometricBrackets.hamiltonian(flow, q_vec)
                @test equ.hamiltonian(t, q_vec, p) ≈ H_ref atol = 16 * eps(Float64) *
                                                                  max(1.0, abs(H_ref))
                @test fns.h(t, q_vec, p) ≈ H_ref atol = 16 * eps(Float64) *
                                                        max(1.0, abs(H_ref))

                out = similar(q_vec)
                P_ref = poisson_apply(flow.bracket, q_vec, g_vec)
                @test equ.poisson(out, t, q_vec, g_vec, p) === out
                @test out ≈ P_ref atol = tol(P_ref)
                out2 = similar(q_vec)
                fns.poisson(out2, t, q_vec, g_vec, p)
                @test out2 ≈ P_ref atol = tol(P_ref)

                gH_ref = GeometricBrackets.gradient(flow, q_vec)
                @test equ.∇H(out, t, q_vec, p) === out
                @test out ≈ gH_ref atol = tol(gH_ref)

                v_ref = GeometricBrackets.vectorfield(flow, q_vec)
                @test equ.v(out, t, q_vec, p) === out
                @test out ≈ v_ref atol = tol(v_ref)

                Hmat = Matrix{Float64}(undef, n, n)
                Hmat_ref = GeometricBrackets.hessian(flow, q_vec)
                @test equ.hessian(Hmat, t, q_vec, p) === Hmat
                @test Hmat ≈ Hmat_ref atol = tol(Hmat_ref)

                pdir_ref = bracket_directional(flow.bracket, q_vec, g_vec) * dq_vec
                @test equ.poisson_directional(out, t, q_vec, g_vec, dq_vec, p) === out
                @test out ≈ pdir_ref atol = tol(pdir_ref)

                Jmat = Matrix{Float64}(undef, n, n)
                J_ref = GeometricBrackets.jacobian(flow, q_vec)
                @test equ.jacobian(Jmat, t, q_vec, p) === Jmat
                @test Jmat ≈ J_ref atol = tol(J_ref)

                # Independent Jacobian-vector check from problem's own callbacks
                Hg = similar(q_vec)
                equ.∇H(Hg, t, q_vec, p)
                term1 = similar(q_vec)
                equ.poisson(term1, t, q_vec, Hmat * dq_vec, p)
                term2 = similar(q_vec)
                equ.poisson_directional(term2, t, q_vec, Hg, dq_vec, p)
                jac_scale = max(1.0, norm(term1) + norm(term2) + norm(Jmat * dq_vec))
                @test (term1 .+ term2) ≈ (Jmat * dq_vec) atol = 16 * eps(Float64) *
                                                                jac_scale
            end
        end

        # Verify all ics forms and keyword forwarding
        prob_sv = PoissonODEProblem(kdv.flow1, (0.0, 1.0), 0.1, StateVariable(q0))
        prob_nt = PoissonODEProblem(kdv.flow1, (0.0, 1.0), 0.1, (q = q0,))
        @test parent(prob_sv.ics.q) == q0
        @test parent(prob_nt.ics.q) == q0

        mass_fn = (t_arg, q_arg, p_arg) -> dot(basis_integrals(s), q_arg)
        custom_vbar = (out, t_arg, q_arg, p_arg) -> (out .= 2.0 .* q_arg; out)
        per = (fill(-5.0, N), fill(5.0, N))
        params = (α = 1.7, β = 0.3)

        prob_kw = PoissonODEProblem(
            kdv.flow2, (0.0, 2.0), 0.05, q0;
            invariants = (mass = mass_fn,),
            parameters = params,
            periodicity = per,
            v̄ = custom_vbar
        )
        @test hasinvariants(prob_kw) === true
        @test invariants(prob_kw).mass(t, q0, params) ≈ mass_fn(t, q0, params)
        @test hasparameters(prob_kw) === true
        @test parameters(prob_kw) == params
        @test hasperiodicity(prob_kw) === true
        @test periodicity(prob_kw) == (q = per,)
        @test hasinitialguess(prob_kw) === true
        @test initialguess(prob_kw).v === custom_vbar

        prob_novbar = PoissonODEProblem(kdv.flow1, (0.0, 1.0), 0.1, q0; v̄ = nothing)
        @test hasinitialguess(prob_novbar) === false

        # Trait override keyword is refused
        @test_throws r"^MethodError:.*constant_bracket" PoissonODEProblem(
            kdv.flow1, (0.0, 1.0), 0.1, q0; constant_bracket = false)
        @test_throws r"^MethodError:.*constant_bracket" PoissonODEProblem(
            kdv.flow2, (0.0, 1.0), 0.1, q0; constant_bracket = true)
    end

    @testset "$(rpad("Missing Hessians on HamiltonianFlow (KdVHamiltonian3 and GaugedCasimir)", 76))" begin
        s = s12
        q0 = 0.3 .* random_vector(rng, Float64, N12)
        g = 0.6 .* random_vector(rng, Float64, N12)
        dq = 0.5 .* random_vector(rng, Float64, N12)
        t = 0.15

        q_pos = 1.5 .+ 0.25 .* abs.(random_vector(rng, Float64, nbasis(s_lag)))
        g_pos = 0.6 .* random_vector(rng, Float64, nbasis(s_lag))
        dq_pos = 0.4 .* random_vector(rng, Float64, nbasis(s_lag))

        for (flow, q_vec, g_vec, dq_vec) in (
            (HamiltonianFlow(s, kdv_bracket_1(s), KdVHamiltonian3()), q0, g, dq),
            (HamiltonianFlow(s, kdv_bracket_2(s), KdVHamiltonian3()), q0, g, dq),
            (HamiltonianFlow(s_lag, burgers_bracket(s_lag), burgers_casimir(s_lag)),
            q_pos, g_pos, dq_pos)
        )
            prob = PoissonODEProblem(flow, (0.0, 1.0), 0.05, q_vec)
            equ = equation(prob)
            fns = functions(prob)
            p = parameters(prob)
            out = similar(q_vec)

            @test equ.hessian === nothing
            @test equ.jacobian === nothing
            @test fns.hessian === nothing
            @test fns.jacobian === nothing

            @test equ.poisson !== nothing
            @test equ.hamiltonian !== nothing
            @test equ.∇H !== nothing
            @test equ.v !== nothing
            @test equ.poisson_directional !== nothing

            H_ref = GeometricBrackets.hamiltonian(flow, q_vec)
            @test equ.hamiltonian(t, q_vec, p) ≈ H_ref atol = 16 * eps(Float64) *
                                                              max(1.0, abs(H_ref))

            equ.poisson(out, t, q_vec, g_vec, p)
            P_ref = poisson_apply(flow.bracket, q_vec, g_vec)
            @test out ≈ P_ref atol = 16 * eps(Float64) * max(1.0, maximum(abs, P_ref))

            equ.∇H(out, t, q_vec, p)
            gH_ref = GeometricBrackets.gradient(flow, q_vec)
            @test out ≈ gH_ref atol = 16 * eps(Float64) * max(1.0, maximum(abs, gH_ref))

            equ.v(out, t, q_vec, p)
            v_ref = GeometricBrackets.vectorfield(flow, q_vec)
            @test out ≈ v_ref atol = 16 * eps(Float64) * max(1.0, maximum(abs, v_ref))

            equ.poisson_directional(out, t, q_vec, g_vec, dq_vec, p)
            pdir_ref = bracket_directional(flow.bracket, q_vec, g_vec) * dq_vec
            @test out ≈ pdir_ref atol = 16 * eps(Float64) * max(1.0, maximum(abs, pdir_ref))
        end
    end

    @testset "$(rpad("MetriplecticODEProblem Morrison signs, traits, 2-arg dispatch, and parity", 76))" begin
        # 1D spaces & flows
        s1 = s12
        N1 = N12
        H1 = H12_quad
        S1 = S12_quad
        φ1 = project(s1, x -> sin(x) + 0.4 * cos(2x))
        Λ1 = Λ12
        q1 = project(s1, x -> sin(x) + 0.35 * cos(2x)^2 + 0.2 * sin(3x))
        g1 = 0.7 .* random_vector(rng, Float64, N1)
        dq1 = 0.5 .* random_vector(rng, Float64, N1)
        t = 0.31

        # 2D spaces & flows
        s2 = TensorSplineSpace((3, 3), 2)
        N2 = nbasis(s2)
        M2 = Matrix(mass_matrix(s2))
        K2 = Matrix(stiffness_matrix(s2))
        Λ2 = (K2 + 0.5 .* M2) \ M2
        H2 = QuadraticHamiltonian(M2 * Λ2)
        S2 = QuadraticHamiltonian(M2)
        ĥ2 = project(s2, p -> cos(p[1])^2 * sin(p[2])^2 + 0.3 * sin(p[1]))
        q2 = 0.4 .* random_vector(rng, Float64, N2)
        g2 = 0.6 .* random_vector(rng, Float64, N2)
        dq2 = 0.5 .* random_vector(rng, Float64, N2)

        # Constant antisymmetric 2D bracket for coupled 2D metriplectic checks
        A2 = random_vector(rng, Float64, N2) * random_vector(rng, Float64, N2)'
        P2_const = ConstantBracket(A2 - A2')

        metric_cases = [
            ("ProjectorBracket vector h (pure)",
                MetriplecticFlow(s1, ProjectorBracket(s1, φ1), H1, S1),
                q1, g1, dq1, false, false, true),
            ("ProjectorBracket matrix h (pure)",
                MetriplecticFlow(s1, ProjectorBracket(s1, Λ1), H1, S1),
                q1, g1, dq1, false, false, false),
            ("ProjectorBracket vector h (coupled Const)",
                MetriplecticFlow(s1, kdv12.bracket1, ProjectorBracket(s1, φ1), H1, S1),
                q1, g1, dq1, true, true, true),
            ("ProjectorBracket matrix h (coupled Affine)",
                MetriplecticFlow(s1, kdv12.bracket2, ProjectorBracket(s1, Λ1), H1, S1),
                q1, g1, dq1, true, false, false),
            ("DoubleBracket matrix h (pure)",
                MetriplecticFlow(s2, DoubleBracket(s2, Λ2), H2, S2),
                q2, g2, dq2, false, false, false),
            ("DoubleBracket vector h (coupled Const)",
                MetriplecticFlow(s2, P2_const, DoubleBracket(s2, ĥ2), H2, S2),
                q2, g2, dq2, true, true, true),
            ("CollisionBracket vector h (pure)",
                MetriplecticFlow(s2, CollisionBracket(s2, ĥ2), H2, S2),
                q2, g2, dq2, false, false, false),
            ("CollisionBracket state-dependent mobility (coupled Const)",
                MetriplecticFlow(s2, P2_const,
                    CollisionBracket(s2, Λ2; mobility = (x, u) -> 1 + u^2,
                        mobility_derivative = (x, u) -> 2u), H2, S2),
                q2, g2, dq2, true, true, false)
        ]

        for (label, flow, q_vec, g_vec, dq_vec, expect_poisson, expect_constP, expect_constG) in metric_cases
            @testset "$label" begin
                prob = MetriplecticODEProblem(flow, (0.0, 1.0), 0.05, q_vec)
                equ = equation(prob)
                fns = functions(prob)
                p = parameters(prob)
                n = length(flow)

                @test prob isa MetriplecticODEProblem
                @test haspoisson(prob) === expect_poisson
                @test hashamiltonian(prob) === expect_poisson
                @test hasmetric(prob) === true
                @test hasentropy(prob) === true
                @test hasvectorfield(prob) === true
                @test hasinitialguess(prob) === true
                @test isconstantbracket(prob) === expect_constP
                @test isconstantmetric(prob) === expect_constG

                tol(x) = 16 * eps(Float64) * max(1.0, maximum(abs, x))

                # Morrison sign: entropy, ∇S, hessian_S are NEGATED; metric & metric_directional are UN-NEGATED
                S_gb = GeometricBrackets.entropy(flow, q_vec)
                @test abs(S_gb) > 1e-6
                @test equ.entropy(t, q_vec, p) ≈ -S_gb atol = 16 * eps(Float64) *
                                                              max(1.0, abs(S_gb))
                @test fns.s(t, q_vec, p) ≈ -S_gb atol = 16 * eps(Float64) *
                                                        max(1.0, abs(S_gb))

                out = similar(q_vec)
                gS_gb = GeometricBrackets.entropy_gradient(flow, q_vec)
                @test maximum(abs, gS_gb) > 1e-6
                @test equ.∇S(out, t, q_vec, p) === out
                @test out ≈ -gS_gb atol = tol(gS_gb)

                Smat = Matrix{Float64}(undef, n, n)
                Smat_gb = GeometricBrackets.entropy_hessian(flow, q_vec)
                @test maximum(abs, Smat_gb) > 1e-6
                @test equ.hessian_S(Smat, t, q_vec, p) === Smat
                @test Smat ≈ -Smat_gb atol = tol(Smat_gb)

                G_ref = metric_apply(flow.metric, q_vec, g_vec)
                @test equ.metric(out, t, q_vec, g_vec, p) === out
                @test out ≈ G_ref atol = tol(G_ref)
                @test dot(g_vec, out) >= -tol(G_ref) * maximum(abs, g_vec)

                mdir_ref = metric_directional(flow.metric, q_vec, g_vec) * dq_vec
                @test equ.metric_directional(out, t, q_vec, g_vec, dq_vec, p) === out
                @test out ≈ mdir_ref atol = tol(mdir_ref)

                # Vector field parity
                v_ref = GeometricBrackets.vectorfield(flow, q_vec)
                @test equ.v(out, t, q_vec, p) === out
                @test out ≈ v_ref atol = tol(v_ref)

                # Analytic Jacobian parity
                Jmat = Matrix{Float64}(undef, n, n)
                J_ref = GeometricBrackets.jacobian(flow, q_vec)
                @test equ.jacobian(Jmat, t, q_vec, p) === Jmat
                @test Jmat ≈ J_ref atol = tol(J_ref)

                # Independent Morrison vector field & Jacobian assembly from callbacks
                gS_ge = similar(q_vec)
                equ.∇S(gS_ge, t, q_vec, p)
                GvS = similar(q_vec)
                equ.metric(GvS, t, q_vec, gS_ge, p)

                G_Sdq = similar(q_vec)
                equ.metric(G_Sdq, t, q_vec, Smat * dq_vec, p)
                DG_dq = similar(q_vec)
                equ.metric_directional(DG_dq, t, q_vec, gS_ge, dq_vec, p)

                if expect_poisson
                    @test !hasinvariants(prob)
                    H_ref = GeometricBrackets.hamiltonian(flow, q_vec)
                    @test equ.hamiltonian(t, q_vec, p) ≈ H_ref atol = 16 * eps(Float64) *
                                                                      max(1.0, abs(H_ref))
                    @test fns.h(t, q_vec, p) ≈ H_ref atol = 16 * eps(Float64) *
                                                            max(1.0, abs(H_ref))

                    gH_ge = similar(q_vec)
                    @test equ.∇H(gH_ge, t, q_vec, p) === gH_ge
                    @test gH_ge ≈ GeometricBrackets.gradient(flow, q_vec) atol = tol(gH_ge)

                    PvH = similar(q_vec)
                    equ.poisson(PvH, t, q_vec, gH_ge, p)
                    @test (PvH .+ GvS) ≈ v_ref atol = tol(v_ref)

                    Hmat = Matrix{Float64}(undef, n, n)
                    @test equ.hessian_H(Hmat, t, q_vec, p) === Hmat
                    @test Hmat ≈ GeometricBrackets.hessian(flow, q_vec) atol = tol(Hmat)

                    P_Hdq = similar(q_vec)
                    equ.poisson(P_Hdq, t, q_vec, Hmat * dq_vec, p)
                    DP_dq = similar(q_vec)
                    equ.poisson_directional(DP_dq, t, q_vec, gH_ge, dq_vec, p)

                    jac_scale = max(
                        1.0,
                        norm(P_Hdq) + norm(DP_dq) + norm(G_Sdq) + norm(DG_dq) +
                        norm(Jmat * dq_vec)
                    )
                    @test (P_Hdq .+ DP_dq .+ G_Sdq .+ DG_dq) ≈ (Jmat * dq_vec) atol = 16 *
                                                                                      eps(Float64) *
                                                                                      jac_scale
                else
                    @test equ.poisson === nothing
                    @test equ.hamiltonian === nothing
                    @test equ.∇H === nothing
                    @test equ.hessian_H === nothing
                    @test equ.poisson_directional === nothing
                    @test fns.poisson === nothing
                    @test fns.h === nothing

                    @test GvS ≈ v_ref atol = tol(v_ref)
                    jac_scale = max(1.0, norm(G_Sdq) + norm(DG_dq) + norm(Jmat * dq_vec))
                    @test (G_Sdq .+ DG_dq) ≈ (Jmat * dq_vec) atol = 16 * eps(Float64) *
                                                                    jac_scale

                    # Purely dissipative flow merges flow.hamiltonian under :H
                    @test hasinvariants(prob) === true
                    @test haskey(invariants(prob), :H)
                    H_ref = GeometricBrackets.hamiltonian(flow, q_vec)
                    @test invariants(prob).H(t, q_vec, p) ≈ H_ref atol = 16 * eps(Float64) *
                                                                         max(1.0, abs(H_ref))
                end
            end
        end

        # Purely dissipative invariants merging and keyword forwarding
        flow_pure = MetriplecticFlow(s1, ProjectorBracket(s1, Λ1), H1, S1)
        c0_fn = (t_arg, q_arg, p_arg) -> dot(basis_integrals(s1), q_arg)
        user_H = (t_arg, q_arg, p_arg) -> -999.0 + sum(q_arg)
        per1 = (fill(-4.0, N1), fill(4.0, N1))
        params1 = (ν = 0.25,)
        custom_vbar = (out, t_arg, q_arg, p_arg) -> (out .= -q_arg; out)

        prob_kw = MetriplecticODEProblem(
            flow_pure, (0.0, 1.0), 0.05, (q = q1,);
            invariants = (C0 = c0_fn,), parameters = params1,
            periodicity = per1, v̄ = custom_vbar)
        @test keys(invariants(prob_kw)) == (:H, :C0)
        @test invariants(prob_kw).H(t, q1, params1) ≈
              GeometricBrackets.hamiltonian(flow_pure, q1)
        @test invariants(prob_kw).C0(t, q1, params1) ≈ c0_fn(t, q1, params1)
        @test hasparameters(prob_kw) === true
        @test parameters(prob_kw) == params1
        @test hasperiodicity(prob_kw) === true
        @test periodicity(prob_kw) == (q = per1,)
        @test initialguess(prob_kw).v === custom_vbar

        prob_override = MetriplecticODEProblem(
            flow_pure, (0.0, 1.0), 0.05, q1; invariants = (H = user_H, C0 = c0_fn))
        @test invariants(prob_override).H(t, q1, parameters(prob_override)) ==
              user_H(t, q1, parameters(prob_override))
        @test invariants(prob_override).H(t, q1, parameters(prob_override)) !=
              GeometricBrackets.hamiltonian(flow_pure, q1)
        @test invariants(prob_override).C0(t, q1, parameters(prob_override)) ≈
              c0_fn(t, q1, parameters(prob_override))

        prob_novbar = MetriplecticODEProblem(
            flow_pure, (0.0, 1.0), 0.05, StateVariable(q1); v̄ = nothing)
        @test hasinitialguess(prob_novbar) === false

        # Keyword forwarding on the coupled MetriplecticODEProblem branch
        flow_coupled = MetriplecticFlow(
            s1, kdv12.bracket1, ProjectorBracket(s1, Λ1), H1, S1)
        prob_ckw = MetriplecticODEProblem(
            flow_coupled, (0.0, 1.0), 0.05, q1;
            invariants = (C0 = c0_fn,),
            parameters = params1,
            periodicity = per1,
            v̄ = custom_vbar
        )
        @test hasinvariants(prob_ckw) === true
        @test keys(invariants(prob_ckw)) == (:C0,)
        @test invariants(prob_ckw).C0(t, q1, params1) ≈ c0_fn(t, q1, params1)
        @test hasparameters(prob_ckw) === true
        @test parameters(prob_ckw) == params1
        @test hasperiodicity(prob_ckw) === true
        @test periodicity(prob_ckw) == (q = per1,)
        @test hasinitialguess(prob_ckw) === true
        @test initialguess(prob_ckw).v === custom_vbar

        prob_cnovbar = MetriplecticODEProblem(
            flow_coupled, (0.0, 1.0), 0.05, q1; v̄ = nothing)
        @test hasinitialguess(prob_cnovbar) === false

        @test_throws r"^MethodError:.*constant_metric" MetriplecticODEProblem(
            flow_pure, (0.0, 1.0), 0.05, q1; constant_metric = true)
        @test_throws r"^MethodError:.*constant_bracket" MetriplecticODEProblem(
            flow_coupled, (0.0, 1.0), 0.05, q1; constant_bracket = false)
    end

    @testset "$(rpad("Missing Hessians on MetriplecticFlow", 76))" begin
        s = s12
        N = N12
        G = ProjectorBracket(s, Λ12)
        P = kdv12.bracket1
        H_quad = H12_quad
        S_quad = S12_quad
        H_nohess = KdVHamiltonian3()
        q = project(s, x -> sin(x) + 0.3 * cos(2x)^2)
        t = 0.2

        # 1. Coupled: H lacks hessian, S has hessian -> hessian_H = nothing, hessian_S != nothing, jacobian = nothing
        f_ch = MetriplecticFlow(s, P, G, H_nohess, S_quad)
        p_ch = MetriplecticODEProblem(f_ch, (0.0, 1.0), 0.05, q)
        @test equation(p_ch).hessian_H === nothing
        @test equation(p_ch).hessian_S !== nothing
        @test equation(p_ch).jacobian === nothing
        @test equation(p_ch).∇H !== nothing
        @test equation(p_ch).∇S !== nothing
        @test equation(p_ch).v !== nothing

        # 2. Coupled: H has hessian, S lacks hessian -> hessian_H != nothing, hessian_S = nothing, jacobian = nothing
        f_cs = MetriplecticFlow(s, P, G, H_quad, H_nohess)
        p_cs = MetriplecticODEProblem(f_cs, (0.0, 1.0), 0.05, q)
        @test equation(p_cs).hessian_H !== nothing
        @test equation(p_cs).hessian_S === nothing
        @test equation(p_cs).jacobian === nothing
        @test equation(p_cs).∇H !== nothing
        @test equation(p_cs).∇S !== nothing
        @test equation(p_cs).v !== nothing

        # 3. Purely dissipative: H lacks hessian (inactive), S has hessian -> jacobian IS wired and accurate
        f_ph = MetriplecticFlow(s, G, H_nohess, S_quad)
        p_ph = MetriplecticODEProblem(f_ph, (0.0, 1.0), 0.05, q)
        @test equation(p_ph).hessian_H === nothing
        @test equation(p_ph).hessian_S !== nothing
        @test equation(p_ph).jacobian !== nothing
        J = Matrix{Float64}(undef, N, N)
        equation(p_ph).jacobian(J, t, q, parameters(p_ph))
        J_ref = GeometricBrackets.jacobian(f_ph, q)
        @test J ≈ J_ref atol = 16 * eps(Float64) * max(1.0, maximum(abs, J_ref))

        # 4. Purely dissipative: S lacks hessian (KdVHamiltonian3 and GaugedCasimir) -> hessian_S = nothing, jacobian = nothing
        f_ps = MetriplecticFlow(s, G, H_quad, H_nohess)
        p_ps = MetriplecticODEProblem(f_ps, (0.0, 1.0), 0.05, q)
        @test equation(p_ps).hessian_H === nothing
        @test equation(p_ps).hessian_S === nothing
        @test equation(p_ps).jacobian === nothing

        Nl = nbasis(s_lag)
        Gl = ProjectorBracket(s_lag, Matrix{Float64}(I, Nl, Nl))
        Hl = QuadraticHamiltonian(Matrix(mass_matrix(s_lag)))
        q_pos = 1.5 .+ 0.25 .* abs.(random_vector(rng, Float64, Nl))
        f_gc = MetriplecticFlow(s_lag, Gl, Hl, burgers_casimir(s_lag))
        p_gc = MetriplecticODEProblem(f_gc, (0.0, 1.0), 0.05, q_pos)
        @test equation(p_gc).hessian_S === nothing
        @test equation(p_gc).jacobian === nothing
        out = similar(q_pos)
        equation(p_gc).v(out, t, q_pos, parameters(p_gc))
        v_ref = GeometricBrackets.vectorfield(f_gc, q_pos)
        @test out ≈ v_ref atol = 16 * eps(Float64) * max(1.0, maximum(abs, v_ref))
    end

    @testset "$(rpad("Aliasing safety across all callbacks (including Arakawa and StateVariable)", 76))" begin
        # Arakawa HamiltonianFlow
        flow_a = HamiltonianFlow(s16, arak, H16)
        q = 0.4 .* random_vector(rng, Float64, 16)
        g = 0.7 .* random_vector(rng, Float64, 16)
        dq = 0.5 .* random_vector(rng, Float64, 16)
        t = 0.25

        prob_a = PoissonODEProblem(flow_a, (0.0, 1.0), 0.05, q)
        equ_a = equation(prob_a)
        p_a = parameters(prob_a)

        ref_P = similar(q)
        equ_a.poisson(ref_P, t, q, g, p_a)

        # out === q
        q_buf = copy(q)
        @test equ_a.poisson(q_buf, t, q_buf, g, p_a) === q_buf
        @test q_buf ≈ ref_P atol = 16 * eps(Float64) * max(1.0, maximum(abs, ref_P))

        # out === g
        g_buf = copy(g)
        @test equ_a.poisson(g_buf, t, q, g_buf, p_a) === g_buf
        @test g_buf ≈ ref_P atol = 16 * eps(Float64) * max(1.0, maximum(abs, ref_P))

        # out === StateVariable wrapping the same buffer as q
        q_shared = copy(q)
        sv_out = StateVariable(q_shared)
        @test equ_a.poisson(sv_out, t, q_shared, g, p_a) === sv_out
        @test parent(sv_out) ≈ ref_P atol = 16 * eps(Float64) *
                                            max(1.0, maximum(abs, ref_P))

        # Partially overlapping SubArray views on Arakawa (out overlaps q, then out overlaps g)
        big_a = vcat(q, zeros(4))
        out_v = view(big_a, 5:20)
        q_v = view(big_a, 1:16)
        @test equ_a.poisson(out_v, t, q_v, g, p_a) === out_v
        @test out_v ≈ ref_P atol = 16 * eps(Float64) * max(1.0, maximum(abs, ref_P))

        big_ag = vcat(g, zeros(4))
        out_vg = view(big_ag, 5:20)
        g_v = view(big_ag, 1:16)
        @test equ_a.poisson(out_vg, t, q, g_v, p_a) === out_vg
        @test out_vg ≈ ref_P atol = 16 * eps(Float64) * max(1.0, maximum(abs, ref_P))

        # Arakawa poisson_directional with out === q, out === g, out === dq, StateVariable, and overlapping SubArray views
        ref_pdir_a = similar(q)
        equ_a.poisson_directional(ref_pdir_a, t, q, g, dq, p_a)
        @test maximum(abs, ref_pdir_a) > 1e-4

        for which in (:q, :g, :dq)
            qb, gb, dqb = copy(q), copy(g), copy(dq)
            out_b = which === :q ? qb : (which === :g ? gb : dqb)
            @test equ_a.poisson_directional(out_b, t, qb, gb, dqb, p_a) === out_b
            @test out_b ≈ ref_pdir_a atol = 16 * eps(Float64) *
                                            max(1.0, maximum(abs, ref_pdir_a))
        end

        dq_shared_a = copy(dq)
        sv_dq_a = StateVariable(dq_shared_a)
        @test equ_a.poisson_directional(sv_dq_a, t, q, g, dq_shared_a, p_a) === sv_dq_a
        @test parent(sv_dq_a) ≈ ref_pdir_a atol = 16 * eps(Float64) *
                                                  max(1.0, maximum(abs, ref_pdir_a))

        g_shared_a = copy(g)
        sv_g_a = StateVariable(g_shared_a)
        @test equ_a.poisson_directional(sv_g_a, t, q, g_shared_a, dq, p_a) === sv_g_a
        @test parent(sv_g_a) ≈ ref_pdir_a atol = 16 * eps(Float64) *
                                                 max(1.0, maximum(abs, ref_pdir_a))

        big_adq = vcat(dq, zeros(4))
        out_adqv = view(big_adq, 5:20)
        dq_av = view(big_adq, 1:16)
        @test equ_a.poisson_directional(out_adqv, t, q, g, dq_av, p_a) === out_adqv
        @test out_adqv ≈ ref_pdir_a atol = 16 * eps(Float64) *
                                           max(1.0, maximum(abs, ref_pdir_a))

        big_ag2 = vcat(g, zeros(4))
        out_agv2 = view(big_ag2, 5:20)
        g_av2 = view(big_ag2, 1:16)
        @test equ_a.poisson_directional(out_agv2, t, q, g_av2, dq, p_a) === out_agv2
        @test out_agv2 ≈ ref_pdir_a atol = 16 * eps(Float64) *
                                           max(1.0, maximum(abs, ref_pdir_a))

        # PoissonTensor poisson_directional aliasing and non-antisymmetric dense tensor parity
        pt_a = PoissonTensor(Float64, 4, 4, arak)
        prob_pt = PoissonODEProblem(HamiltonianFlow(s16, pt_a, H16), (0.0, 1.0), 0.05, q)
        equ_pt = equation(prob_pt)
        p_pt = parameters(prob_pt)
        ref_pdir_pt = similar(q)
        equ_pt.poisson_directional(ref_pdir_pt, t, q, g, dq, p_pt)
        @test maximum(abs, ref_pdir_pt) > 1e-4

        for which in (:q, :g, :dq)
            qb, gb, dqb = copy(q), copy(g), copy(dq)
            out_b = which === :q ? qb : (which === :g ? gb : dqb)
            @test equ_pt.poisson_directional(out_b, t, qb, gb, dqb, p_pt) === out_b
            @test out_b ≈ ref_pdir_pt atol = 16 * eps(Float64) *
                                             max(1.0, maximum(abs, ref_pdir_pt))
        end

        dq_shared_pt = copy(dq)
        sv_dq_pt = StateVariable(dq_shared_pt)
        @test equ_pt.poisson_directional(sv_dq_pt, t, q, g, dq_shared_pt, p_pt) === sv_dq_pt
        @test parent(sv_dq_pt) ≈ ref_pdir_pt atol = 16 * eps(Float64) *
                                                    max(1.0, maximum(abs, ref_pdir_pt))

        s5 = SplineSpace(UniformMesh(5, 2π), 2)
        T5 = reshape(random_vector(rng, Float64, 125), 5, 5, 5)
        pt5 = PoissonTensor(T5)
        q5 = random_vector(rng, Float64, 5)
        g5 = random_vector(rng, Float64, 5)
        dq5 = random_vector(rng, Float64, 5)
        prob_pt5 = PoissonODEProblem(
            HamiltonianFlow(s5, pt5, QuadraticHamiltonian(Matrix(mass_matrix(s5)))),
            (0.0, 1.0), 0.05, q5)
        out5 = similar(q5)
        equation(prob_pt5).poisson_directional(out5, t, q5, g5, dq5, parameters(prob_pt5))
        ref5 = bracket_directional(pt5, q5, g5) * dq5
        @test out5 ≈ ref5 atol = 16 * eps(Float64) * max(1.0, maximum(abs, ref5))

        # ∇H, v, poisson_directional aliased on AffineBracket (nonzero directional derivative)
        kdv = kdv12
        q12 = 0.35 .* random_vector(rng, Float64, N12)
        g12 = 0.65 .* random_vector(rng, Float64, N12)
        dq12 = 0.45 .* random_vector(rng, Float64, N12)
        prob_k = PoissonODEProblem(kdv.flow2, (0.0, 1.0), 0.05, q12)
        equ_k = equation(prob_k)
        p_k = parameters(prob_k)

        ref_gH = similar(q12)
        equ_k.∇H(ref_gH, t, q12, p_k)
        ref_v = similar(q12)
        equ_k.v(ref_v, t, q12, p_k)
        ref_pdir = similar(q12)
        equ_k.poisson_directional(ref_pdir, t, q12, g12, dq12, p_k)
        @test maximum(abs, ref_pdir) > 1e-4

        buf = copy(q12)
        equ_k.∇H(buf, t, buf, p_k)
        @test buf ≈ ref_gH atol = 16 * eps(Float64) * max(1.0, maximum(abs, ref_gH))

        buf = copy(q12)
        equ_k.v(buf, t, buf, p_k)
        @test buf ≈ ref_v atol = 16 * eps(Float64) * max(1.0, maximum(abs, ref_v))

        for which in (:q, :g, :dq)
            qb, gb, dqb = copy(q12), copy(g12), copy(dq12)
            out_b = which === :q ? qb : (which === :g ? gb : dqb)
            equ_k.poisson_directional(out_b, t, qb, gb, dqb, p_k)
            @test out_b ≈ ref_pdir atol = 16 * eps(Float64) *
                                          max(1.0, maximum(abs, ref_pdir))
        end

        # Partially overlapping SubArray views and StateVariable on poisson_directional (out overlaps dq)
        big_pd = vcat(dq12, zeros(4))
        out_pdv = view(big_pd, 5:16)
        dq_pdv = view(big_pd, 1:12)
        @test equ_k.poisson_directional(out_pdv, t, q12, g12, dq_pdv, p_k) === out_pdv
        @test out_pdv ≈ ref_pdir atol = 16 * eps(Float64) *
                                        max(1.0, maximum(abs, ref_pdir))

        dq_shared_k = copy(dq12)
        sv_dq_k = StateVariable(dq_shared_k)
        @test equ_k.poisson_directional(sv_dq_k, t, q12, g12, dq_shared_k, p_k) === sv_dq_k
        @test parent(sv_dq_k) ≈ ref_pdir atol = 16 * eps(Float64) *
                                                max(1.0, maximum(abs, ref_pdir))

        # MetriplecticFlow (matrix-h ProjectorBracket -> nonzero metric_directional)
        flow_m = MetriplecticFlow(
            s12, kdv.bracket2, ProjectorBracket(s12, Λ12), H12_quad, S12_quad)
        prob_m = MetriplecticODEProblem(flow_m, (0.0, 1.0), 0.05, q12)
        equ_m = equation(prob_m)
        p_m = parameters(prob_m)

        ref_G = similar(q12)
        equ_m.metric(ref_G, t, q12, g12, p_m)
        ref_gS = similar(q12)
        equ_m.∇S(ref_gS, t, q12, p_m)
        ref_vm = similar(q12)
        equ_m.v(ref_vm, t, q12, p_m)
        ref_mdir = similar(q12)
        equ_m.metric_directional(ref_mdir, t, q12, g12, dq12, p_m)
        @test maximum(abs, ref_mdir) > 1e-4

        qb = copy(q12)
        equ_m.metric(qb, t, qb, g12, p_m)
        @test qb ≈ ref_G atol = 16 * eps(Float64) * max(1.0, maximum(abs, ref_G))

        gb = copy(g12)
        equ_m.metric(gb, t, q12, gb, p_m)
        @test gb ≈ ref_G atol = 16 * eps(Float64) * max(1.0, maximum(abs, ref_G))

        qb = copy(q12)
        equ_m.∇S(qb, t, qb, p_m)
        @test qb ≈ ref_gS atol = 16 * eps(Float64) * max(1.0, maximum(abs, ref_gS))

        qb = copy(q12)
        equ_m.v(qb, t, qb, p_m)
        @test qb ≈ ref_vm atol = 16 * eps(Float64) * max(1.0, maximum(abs, ref_vm))

        for which in (:q, :g, :dq)
            qb, gb, dqb = copy(q12), copy(g12), copy(dq12)
            out_b = which === :q ? qb : (which === :g ? gb : dqb)
            equ_m.metric_directional(out_b, t, qb, gb, dqb, p_m)
            @test out_b ≈ ref_mdir atol = 16 * eps(Float64) *
                                          max(1.0, maximum(abs, ref_mdir))
        end

        # Partially overlapping SubArray views and StateVariable on metric_directional (out overlaps dq)
        big_md = vcat(dq12, zeros(4))
        out_mdv = view(big_md, 5:16)
        dq_mdv = view(big_md, 1:12)
        @test equ_m.metric_directional(out_mdv, t, q12, g12, dq_mdv, p_m) === out_mdv
        @test out_mdv ≈ ref_mdir atol = 16 * eps(Float64) *
                                        max(1.0, maximum(abs, ref_mdir))

        dq_shared_m = copy(dq12)
        sv_dq_m = StateVariable(dq_shared_m)
        @test equ_m.metric_directional(sv_dq_m, t, q12, g12, dq_shared_m, p_m) === sv_dq_m
        @test parent(sv_dq_m) ≈ ref_mdir atol = 16 * eps(Float64) *
                                                max(1.0, maximum(abs, ref_mdir))

        # Constant/zero directional callbacks overwrite pre-filled buffers including StateVariable
        prob_c1 = PoissonODEProblem(kdv.flow1, (0.0, 1.0), 0.05, q12)
        out_c1 = fill(7.5, N12)
        @test equation(prob_c1).poisson_directional(
            out_c1, t, q12, g12, dq12, parameters(prob_c1)) === out_c1
        @test all(iszero, out_c1)

        sv_c1 = StateVariable(fill(-3.2, N12))
        @test equation(prob_c1).poisson_directional(
            sv_c1, t, q12, g12, dq12, parameters(prob_c1)) === sv_c1
        @test all(iszero, parent(sv_c1))

        φ12_z = project(s12, x -> sin(x) + 0.4 * cos(2x))
        prob_mp_z = MetriplecticODEProblem(
            MetriplecticFlow(s12, ProjectorBracket(s12, φ12_z), H12_quad, S12_quad),
            (0.0, 1.0), 0.05, q12)
        sv_mz = StateVariable(fill(4.1, N12))
        @test equation(prob_mp_z).metric_directional(
            sv_mz, t, q12, g12, dq12, parameters(prob_mp_z)) === sv_mz
        @test all(iszero, parent(sv_mz))
    end

    @testset "$(rpad("Directional callback allocation bounds (linear and constant brackets)", 76))" begin
        if Base.JLOptions().check_bounds == 0 # skipped where a run forces --check-bounds=yes
            # Positive control: min_allocated observes real allocations
            @test min_allocated(Vector{Float64}, undef, 8) > 0

            s64 = SplineSpace(UniformMesh(64, 2π), 3)
            H64 = QuadraticHamiltonian(Matrix(mass_matrix(s64)))
            q64 = 0.35 .* random_vector(rng, Float64, 64)
            g64 = 0.65 .* random_vector(rng, Float64, 64)
            dq64 = 0.45 .* random_vector(rng, Float64, 64)
            out64 = similar(q64)
            t = 0.25

            # State-linear brackets avoid O(N^3) poisson_derivative allocation (2.1 MiB at N = 64)
            arak8 = Arakawa(8, 8, 0.7, 1.3)
            p_arak8 = PoissonODEProblem(
                HamiltonianFlow(s64, arak8, H64), (0.0, 1.0), 0.05, q64)
            @test min_allocated(equation(p_arak8).poisson_directional,
                out64, t, q64, g64, dq64, parameters(p_arak8)) <= 64

            pt8 = PoissonTensor(Float64, 8, 8, arak8)
            p_pt8 = PoissonODEProblem(
                HamiltonianFlow(s64, pt8, H64), (0.0, 1.0), 0.05, q64)
            @test min_allocated(equation(p_pt8).poisson_directional,
                out64, t, q64, g64, dq64, parameters(p_pt8)) < 2048

            # Constant Poisson and metric brackets avoid O(N^2) zero-matrix allocation
            p_const64 = PoissonODEProblem(
                HamiltonianFlow(s64, kdv_bracket_1(s64), H64), (0.0, 1.0), 0.05, q64)
            @test min_allocated(equation(p_const64).poisson_directional,
                out64, t, q64, g64, dq64, parameters(p_const64)) <= 64

            q12 = 0.35 .* random_vector(rng, Float64, N12)
            g12 = 0.65 .* random_vector(rng, Float64, N12)
            dq12 = 0.45 .* random_vector(rng, Float64, N12)
            out12 = similar(q12)
            v_miura = project(s12, miura_initial_v(2π))
            p_miura = PoissonODEProblem(
                HamiltonianFlow(s12, kdv_miura_bracket(s12, v_miura), kdv12.H2),
                (0.0, 1.0), 0.05, q12)
            @test min_allocated(equation(p_miura).poisson_directional,
                out12, t, q12, g12, dq12, parameters(p_miura)) <= 64

            φ12 = project(s12, x -> sin(x) + 0.4 * cos(2x))
            p_proj_v = MetriplecticODEProblem(
                MetriplecticFlow(s12, ProjectorBracket(s12, φ12), H12_quad, S12_quad),
                (0.0, 1.0), 0.05, q12)
            @test min_allocated(equation(p_proj_v).metric_directional,
                out12, t, q12, g12, dq12, parameters(p_proj_v)) <= 64

            s2 = TensorSplineSpace((3, 3), 2)
            N2 = nbasis(s2)
            M2 = Matrix(mass_matrix(s2))
            K2 = Matrix(stiffness_matrix(s2))
            ĥ2 = project(s2, p -> cos(p[1])^2 * sin(p[2])^2 + 0.3 * sin(p[1]))
            q9 = 0.4 .* random_vector(rng, Float64, N2)
            g9 = 0.6 .* random_vector(rng, Float64, N2)
            dq9 = 0.5 .* random_vector(rng, Float64, N2)
            out9 = similar(q9)
            p_db_v = MetriplecticODEProblem(
                MetriplecticFlow(s2, DoubleBracket(s2, ĥ2),
                    QuadraticHamiltonian(M2), QuadraticHamiltonian(K2)),
                (0.0, 1.0), 0.05, q9)
            @test min_allocated(equation(p_db_v).metric_directional,
                out9, t, q9, g9, dq9, parameters(p_db_v)) <= 64
        end
    end

    @testset "$(rpad("Dimension validation at problem construction", 76))" begin
        kdv = kdv12
        flow_m_pure = MetriplecticFlow(
            s12, ProjectorBracket(s12, Λ12), H12_quad, S12_quad)
        flow_m_coupled = MetriplecticFlow(
            s12, kdv.bracket1, ProjectorBracket(s12, Λ12), H12_quad, S12_quad)
        z_bad = ZeroBasedVector(zeros(12))

        for (ctor, flow) in (
            (PoissonODEProblem, kdv.flow1),
            (MetriplecticODEProblem, flow_m_pure),
            (MetriplecticODEProblem, flow_m_coupled)
        )
            for bad_q in (Float64[], zeros(11), zeros(13))
                rx = Regex("^DimensionMismatch: initial state q₀ has length $(length(bad_q)), expected 12")
                @test_throws rx ctor(flow, (0.0, 1.0), 0.1, bad_q)
                @test_throws rx ctor(flow, (0.0, 1.0), 0.1, StateVariable(bad_q))
                @test_throws rx ctor(flow, (0.0, 1.0), 0.1, (q = bad_q,))
            end
            @test_throws r"^ArgumentError: offset arrays are not supported" ctor(
                flow, (0.0, 1.0), 0.1, z_bad)
            @test_throws r"^ArgumentError: offset arrays are not supported" ctor(
                flow, (0.0, 1.0), 0.1, (q = z_bad,))
            @test_throws r"^DimensionMismatch: initial state q₀ must be a vector of length 12, got Matrix\{Float64\} of size \(3, 4\)$" ctor(
                flow, (0.0, 1.0), 0.1, zeros(3, 4))
            @test_throws r"^DimensionMismatch: initial state q₀ must be a vector of length 12, got Nothing$" ctor(
                flow, (0.0, 1.0), 0.1, (q = nothing,))
            @test_throws r"^DimensionMismatch: initial state q₀ must be a vector of length 12, got String$" ctor(
                flow, (0.0, 1.0), 0.1, (q = "abc",))
            @test_throws r"^DimensionMismatch: initial state q₀ must be a vector of length 12, got Float64$" ctor(
                flow, (0.0, 1.0), 0.1, (q = 1.0,))
            @test_throws r"^ArgumentError: initial conditions NamedTuple must contain key :q" ctor(
                flow, (0.0, 1.0), 0.1, (p = zeros(12),))
            @test_throws r"^ArgumentError: expected a single initial condition .*, got 0 argument\(s\)$" ctor(
                flow, (0.0, 1.0), 0.1)
            @test_throws r"^ArgumentError: expected a single initial condition .*, got 2 argument\(s\)$" ctor(
                flow, (0.0, 1.0), 0.1, zeros(12), zeros(12))
            @test_throws r"^ArgumentError: expected a single initial condition .*, got argument of type Float64$" ctor(
                flow, (0.0, 1.0), 0.1, 1.0)
            @test_throws r"^ArgumentError: expected a single initial condition .*, got argument of type String$" ctor(
                flow, (0.0, 1.0), 0.1, "hello")
            @test_throws r"^ArgumentError: expected a single initial condition .*, got argument of type Nothing$" ctor(
                flow, (0.0, 1.0), 0.1, nothing)
        end
    end

    @testset "$(rpad("Float32 and Float64 precision preservation and hostile inputs", 76))" begin
        for T in (Float32, Float64)
            s = T === Float64 ? s12 : SplineSpace(12, 3; L = T(2π))
            N = nbasis(s)
            H1 = KdVHamiltonian1{T}()
            H2 = KdVHamiltonian2(s)
            b1 = T === Float64 ? kdv12.bracket1 : kdv_bracket_1(s)
            b2 = T === Float64 ? kdv12.bracket2 : kdv_bracket_2(s)
            f_h1 = HamiltonianFlow(s, b1, H1)
            f_h2 = HamiltonianFlow(s, b2, H2)

            Λ = T === Float64 ? Λ12 : Matrix{T}(I, N, N)
            G = ProjectorBracket(s, Λ)
            Hm = T === Float64 ? H12_quad : QuadraticHamiltonian(Matrix(mass_matrix(s)))
            Sm = T === Float64 ? S12_quad :
                 QuadraticHamiltonian(Matrix(stiffness_matrix(s)))
            f_mp = MetriplecticFlow(s, b2, G, Hm, Sm)

            q = T(0.35) .* random_vector(rng, T, N)
            g = T(0.6) .* random_vector(rng, T, N)
            dq = T(0.45) .* random_vector(rng, T, N)
            t = T(0.2)

            prob_h1 = PoissonODEProblem(f_h1, (zero(T), one(T)), T(0.05), q)
            prob_h2 = PoissonODEProblem(f_h2, (zero(T), one(T)), T(0.05), q)

            for (f_h, prob) in ((f_h1, prob_h1), (f_h2, prob_h2))
                equ = equation(prob)
                p = parameters(prob)
                @test datatype(prob) === T

                hval = equ.hamiltonian(t, q, p)
                @test typeof(hval) === T
                @test hval ≈ GeometricBrackets.hamiltonian(f_h, q) atol = 16 * eps(T) *
                                                                          max(one(T), abs(hval))

                out = Vector{T}(undef, N)
                mat = Matrix{T}(undef, N, N)

                equ.poisson(out, t, q, g, p)
                @test eltype(out) === T
                P_ref = poisson_apply(f_h.bracket, q, g)
                @test out ≈ P_ref atol = 16 * eps(T) * max(one(T), maximum(abs, P_ref))

                equ.∇H(out, t, q, p)
                @test eltype(out) === T
                g_ref = GeometricBrackets.gradient(f_h, q)
                @test out ≈ g_ref atol = 16 * eps(T) * max(one(T), maximum(abs, g_ref))

                equ.v(out, t, q, p)
                @test eltype(out) === T
                v_ref = GeometricBrackets.vectorfield(f_h, q)
                @test out ≈ v_ref atol = 16 * eps(T) * max(one(T), maximum(abs, v_ref))

                equ.hessian(mat, t, q, p)
                @test eltype(mat) === T
                H_ref = GeometricBrackets.hessian(f_h, q)
                @test mat ≈ H_ref atol = 16 * eps(T) * max(one(T), maximum(abs, H_ref))

                equ.poisson_directional(out, t, q, g, dq, p)
                @test eltype(out) === T
                pd_ref = bracket_directional(f_h.bracket, q, g) * dq
                @test out ≈ pd_ref atol = 16 * eps(T) * max(one(T), maximum(abs, pd_ref))

                equ.jacobian(mat, t, q, p)
                @test eltype(mat) === T
                J_ref = GeometricBrackets.jacobian(f_h, q)
                @test mat ≈ J_ref atol = 16 * eps(T) * max(one(T), maximum(abs, J_ref))
            end

            prob_m = MetriplecticODEProblem(f_mp, (zero(T), one(T)), T(0.05), q)
            equ_m = equation(prob_m)
            pm = parameters(prob_m)
            @test datatype(prob_m) === T

            @test typeof(equ_m.hamiltonian(t, q, pm)) === T
            @test typeof(equ_m.entropy(t, q, pm)) === T

            out = Vector{T}(undef, N)
            mat = Matrix{T}(undef, N, N)
            for (cb, ref) in (
                (equ_m.∇H, GeometricBrackets.gradient(f_mp, q)),
                (equ_m.∇S, -GeometricBrackets.entropy_gradient(f_mp, q)),
                (equ_m.v, GeometricBrackets.vectorfield(f_mp, q))
            )
                cb(out, t, q, pm)
                @test eltype(out) === T
                @test out ≈ ref atol = 16 * eps(T) * max(one(T), maximum(abs, ref))
            end

            equ_m.metric(out, t, q, g, pm)
            @test eltype(out) === T
            G_ref = metric_apply(f_mp.metric, q, g)
            @test out ≈ G_ref atol = 16 * eps(T) * max(one(T), maximum(abs, G_ref))

            equ_m.metric_directional(out, t, q, g, dq, pm)
            @test eltype(out) === T
            md_ref = metric_directional(f_mp.metric, q, g) * dq
            @test out ≈ md_ref atol = 16 * eps(T) * max(one(T), maximum(abs, md_ref))

            for (cb, ref) in (
                (equ_m.hessian_H, GeometricBrackets.hessian(f_mp, q)),
                (equ_m.hessian_S, -GeometricBrackets.entropy_hessian(f_mp, q)),
                (equ_m.jacobian, GeometricBrackets.jacobian(f_mp, q))
            )
                cb(mat, t, q, pm)
                @test eltype(mat) === T
                @test mat ≈ ref atol = 16 * eps(T) * max(one(T), maximum(abs, ref))
            end

            # Hostile inputs: non-finite propagation (NaN, +Inf, -Inf) on q, g, dq and derivative hooks
            equ_h1 = equation(prob_h1)
            ph1 = parameters(prob_h1)
            equ_h = equation(prob_h2)
            ph = parameters(prob_h2)
            for bad in (T(NaN), T(Inf), -T(Inf))
                q_bad = copy(q)
                q_bad[3] = bad
                g_bad = copy(g)
                g_bad[4] = bad
                dq_bad = copy(dq)
                dq_bad[5] = bad

                @test !isfinite(equ_h.hamiltonian(t, q_bad, ph))
                equ_h.∇H(out, t, q_bad, ph)
                @test any(!isfinite, out)
                equ_h.v(out, t, q_bad, ph)
                @test any(!isfinite, out)
                equ_h.poisson(out, t, q_bad, g, ph)
                @test any(!isfinite, out)
                equ_h.poisson(out, t, q, g_bad, ph)
                @test any(!isfinite, out)
                equ_h1.hessian(mat, t, q_bad, ph1)
                @test any(!isfinite, mat)
                equ_h.poisson_directional(out, t, q, g_bad, dq, ph)
                @test any(!isfinite, out)
                equ_h.poisson_directional(out, t, q, g, dq_bad, ph)
                @test any(!isfinite, out)
                equ_h.jacobian(mat, t, q_bad, ph)
                @test any(!isfinite, mat)

                @test !isfinite(equ_m.entropy(t, q_bad, pm))
                equ_m.∇S(out, t, q_bad, pm)
                @test any(!isfinite, out)
                equ_m.v(out, t, q_bad, pm)
                @test any(!isfinite, out)
                equ_m.metric(out, t, q_bad, g, pm)
                @test any(!isfinite, out)
                equ_m.metric(out, t, q, g_bad, pm)
                @test any(!isfinite, out)
                equ_m.metric_directional(out, t, q_bad, g, dq, pm)
                @test any(!isfinite, out)
                equ_m.metric_directional(out, t, q, g_bad, dq, pm)
                @test any(!isfinite, out)
                equ_m.metric_directional(out, t, q, g, dq_bad, pm)
                @test any(!isfinite, out)
                equ_m.jacobian(mat, t, q_bad, pm)
                @test any(!isfinite, mat)
            end

            for scale in (
                zero(T), -zero(T), eps(T), T(1.3e-8), T(1.3e-4), one(T), T(1.3e4), T(1.3e8))
                qs = scale .* q
                equ_h.v(out, t, qs, ph)
                v_ref = GeometricBrackets.vectorfield(f_h2, qs)
                @test out ≈ v_ref atol = 16 * eps(T) * max(one(T), maximum(abs, v_ref))

                equ_m.v(out, t, qs, pm)
                vm_ref = GeometricBrackets.vectorfield(f_mp, qs)
                if iszero(scale)
                    @test all(isnan, out) && all(isnan, vm_ref)
                else
                    @test out ≈ vm_ref atol = 16 * eps(T) *
                                              max(one(T), maximum(abs, vm_ref))
                end
            end
        end
    end
end
