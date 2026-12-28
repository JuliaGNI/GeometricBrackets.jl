
@doc raw"""
    DiscreteHamiltonian{T}

A function of the degrees of freedom, obtained by evaluating a continuous functional on the
discrete field ``u_h = \sum_j \hat{u}_j \phi_j``.

The interface is [`hamiltonian`](@ref), [`gradient`](@ref) and [`hessian`](@ref). Casimirs
are Hamiltonians too as far as this interface is concerned — what makes a quantity a Casimir
is a relation between its gradient and a bracket, not anything about the quantity itself, so
[`MassCasimir`](@ref) is an ordinary `DiscreteHamiltonian`.

Every gradient here is analytic. That is not an optimisation: the Gonzalez discrete gradient
and the Poisson-map test both differentiate the gradient again, and a finite-difference
Jacobian has a floor several orders above the signal those tests are trying to measure.
"""
abstract type DiscreteHamiltonian{T} end

Base.eltype(::DiscreteHamiltonian{T}) where {T} = T

"""
    hamiltonian(H, space, û)

The value of `H` at the degrees of freedom `û`.
"""
function hamiltonian end

"""
    gradient(H, space, û)

The gradient ``\\partial H / \\partial \\hat{u}_i``, computed analytically.
"""
function gradient end

"""
    hessian(H, space, û)

The Hessian ``\\partial^2 H / \\partial \\hat{u}_i \\partial \\hat{u}_j``, symmetric.
"""
function hessian end

function _fd_eval(eval_fn::F, x::AbstractVector, v::AbstractVector) where {F}
    try
        return eval_fn(x) * v
    catch e
        e isa DomainError && return nothing
        rethrow()
    end
end

function _fd_directional(eval_fn::F, û::AbstractVector, v::AbstractVector) where {F}
    T = float(promote_type(eltype(û), eltype(v)))
    RT = real(T)
    N = length(û)
    D = Matrix{T}(undef, N, N)
    x = Vector{T}(undef, N)
    step_scale = cbrt(eps(RT))
    one_sided_scale = sqrt(eps(RT))
    j0 = nothing
    @inbounds for m in 1:N
        um = convert(T, û[m])
        scale = max(one(RT), abs(um))
        h = step_scale * scale
        h_min = iszero(um) ? zero(RT) : 16 * eps(abs(um))

        x .= û
        x[m] = um + h
        jp = _fd_eval(eval_fn, x, v)
        x[m] = um - h
        jm = _fd_eval(eval_fn, x, v)

        if jp !== nothing && jm !== nothing
            D[:, m] .= (jp .- jm) ./ (2 * h)
            continue
        end

        # One side left the domain (e.g. a square-root gauge near zero). Shrink the step
        # to find a domain-valid central stencil first; if the state lies on the boundary,
        # fall back to a one-sided difference on the valid side.
        h_try = h
        central_ok = false
        for _ in 1:64
            h_try /= 4
            (h_try > h_min && um + h_try != um && um - h_try != um) || break
            x[m] = um + h_try
            jp_try = _fd_eval(eval_fn, x, v)
            x[m] = um - h_try
            jm_try = _fd_eval(eval_fn, x, v)
            if jp_try !== nothing && jm_try !== nothing
                # Refine by halving only while successive central estimates converge;
                # stop as soon as round-off cancellation begins to grow.
                d_best = (jp_try .- jm_try) ./ (2 * h_try)
                prev_diff = RT(Inf)
                h_ref = h_try
                for _ in 1:16
                    h_ref /= 2
                    (h_ref > h_min && um + h_ref != um && um - h_ref != um) || break
                    x[m] = um + h_ref
                    jp_ref = _fd_eval(eval_fn, x, v)
                    x[m] = um - h_ref
                    jm_ref = _fd_eval(eval_fn, x, v)
                    (jp_ref === nothing || jm_ref === nothing) && break
                    d_ref = (jp_ref .- jm_ref) ./ (2 * h_ref)
                    diff = maximum(abs, d_ref .- d_best)
                    (iszero(diff) || diff >= prev_diff) && break
                    d_best = d_ref
                    prev_diff = diff
                end
                D[:, m] .= d_best
                central_ok = true
                break
            end
        end
        central_ok && continue

        if j0 === nothing
            x[m] = um
            j0 = eval_fn(x) * v
        end
        h_one = one_sided_scale * scale
        done = false
        for _ in 1:64
            (h_one > h_min && (um + h_one != um || um - h_one != um)) || break
            x[m] = um + h_one
            jp_one = _fd_eval(eval_fn, x, v)
            if jp_one !== nothing
                D[:, m] .= (jp_one .- j0) ./ h_one
                done = true
                break
            end
            x[m] = um - h_one
            jm_one = _fd_eval(eval_fn, x, v)
            if jm_one !== nothing
                D[:, m] .= (j0 .- jm_one) ./ h_one
                done = true
                break
            end
            h_one /= 4
        end
        done || throw(DomainError(um,
            "finite-difference perturbation left the domain on both sides of coordinate $m"))
    end
    return D
end

@doc raw"""
    hessian_directional(H, space, û, v)

The directional derivative of the Hessian applied to `v`,

```math
\left( \mathrm{hessian\_directional}(H, s, \hat{u}, v) \right)_{jm}
  = \sum_k \frac{\partial^3 H}{\partial \hat{u}_j \partial \hat{u}_k \partial \hat{u}_m} v_k .
```

Every built-in Hamiltonian with a [`hessian`](@ref) method provides this in closed form,
which keeps the step Jacobian and [`tangent_map`](@ref) of [`AverageVectorField3`](@ref) and
[`AverageVectorField4`](@ref) analytic to round-off. The fallback for an arbitrary
`DiscreteHamiltonian` differentiates `hessian(H, space, û) * v` by finite differences
(central where the domain permits, shrinking the step or switching to a one-sided stencil
near a domain boundary).
"""
function hessian_directional(
        H::DiscreteHamiltonian, s::DiscreteSpace, û::AbstractVector, v::AbstractVector)
    D = _fd_directional(x -> hessian(H, s, x), û, v)
    return (D + D') / 2
end

# Whether the fixed two-point Gauß-Legendre rule integrates the gradient of `H` exactly
# along any segment (polynomial `H` of degree at most 4). Unknown custom Hamiltonians
# default to `false`.
_avf_quadrature_exact(::DiscreteHamiltonian) = false

# Structural equality for `isenergypreserving(::ProjectionMethod, ::HamiltonianFlow)`,
# avoiding object-identity mismatches on array-holding `DiscreteHamiltonian` structs.
_same_hamiltonian(a::DiscreteHamiltonian, b::DiscreteHamiltonian) = a == b

"""
    gradient!(g, H, space, û)

In-place [`gradient`](@ref). The fallback allocates; the concrete Hamiltonians that are
evaluated in a time loop override it.
"""
function gradient!(g::AbstractVector, H::DiscreteHamiltonian, s::DiscreteSpace, û::AbstractVector)
    (g .= gradient(H, s, û); g)
end

value(H::DiscreteHamiltonian, s::DiscreteSpace, û::AbstractVector) = hamiltonian(H, s, û)

@doc raw"""
    QuadraticHamiltonian(A)

The quadratic form ``H = \tfrac{1}{2} \hat{u}^T A \hat{u}`` with `A` symmetric.

With `A` the mass matrix this is ``\tfrac{1}{2} \int_\Omega u_h^2 \, dx``, which is the
second KdV Hamiltonian and the Burgers Hamiltonian both.

The gradient ``A \hat{u}`` is what makes the second KdV flow collapse: the mass matrix in
the gradient cancels one of the two inverse mass matrices of the bracket, and what is left
is the plain Galerkin scheme with no auxiliary variable.
"""
struct QuadraticHamiltonian{T, MT <: AbstractMatrix{T}} <: DiscreteHamiltonian{T}
    A::MT

    function QuadraticHamiltonian(A::MT) where {T, MT <: AbstractMatrix{T}}
        isapprox(A, A'; atol = 1e-12 * max(one(T), maximum(abs, A))) || throw(ArgumentError(
            "the matrix of a quadratic Hamiltonian must be symmetric"))
        new{T, MT}(A)
    end
end

function hamiltonian(H::QuadraticHamiltonian, s::DiscreteSpace, û::AbstractVector)
    dot(û, H.A, û) / 2
end
gradient(H::QuadraticHamiltonian, s::DiscreteSpace, û::AbstractVector) = H.A * û
hessian(H::QuadraticHamiltonian, s::DiscreteSpace, û::AbstractVector) = H.A
function hessian_directional(
        ::QuadraticHamiltonian, s::DiscreteSpace, û::AbstractVector, v::AbstractVector)
    zeros(float(promote_type(eltype(û), eltype(v))), length(û), length(û))
end
_avf_quadrature_exact(::QuadraticHamiltonian) = true
_same_hamiltonian(a::QuadraticHamiltonian, b::QuadraticHamiltonian) = a.A == b.A

@doc raw"""
    MassCasimir(space)

The total mass ``C_0 = \int_\Omega u \, dx = \sum_i \hat{u}_i \int_\Omega \phi_i \, dx``.

Linear, so its gradient ``g_i = \int_\Omega \phi_i \, dx`` is constant and its Hessian
vanishes.

# Why it is conserved for free

``g`` spans the kernel of the first discrete bracket, ``\mathbb{P}^1 g = 0``. Every method
whose increment lies in the range of ``\mathbb{P}^1`` — that is, every method of the form
``\hat{u}^{n+1} = \hat{u}^n + \Delta t \, \mathbb{P}^1 \xi`` for any ``\xi`` whatever —
therefore leaves ``C_0`` untouched exactly, explicit Euler included. This is the only
conservation law in the package that costs nothing.

Under the second bracket the same conclusion holds, but for a weaker reason: there
``g^T \mathbb{P}^2 (\hat{u}) \, \partial H_2 / \partial \hat{u} = 0`` pointwise in
``\hat{u}`` rather than ``g^T \mathbb{P}^2 = 0``, so the mass is Hamiltonian-specific rather
than Casimir-strength, and only methods built from evaluations of *that* field inherit it.
"""
struct MassCasimir{T} <: DiscreteHamiltonian{T}
    g::Vector{T}
end

MassCasimir(s::DiscreteSpace{T}) where {T} = MassCasimir{T}(basis_integrals(s))

hamiltonian(H::MassCasimir, s::DiscreteSpace, û::AbstractVector) = dot(H.g, û)
gradient(H::MassCasimir, s::DiscreteSpace, û::AbstractVector) = H.g
function hessian(H::MassCasimir{T}, s::DiscreteSpace, û::AbstractVector) where {T}
    zeros(T, length(û), length(û))
end
function hessian_directional(
        ::MassCasimir, s::DiscreteSpace, û::AbstractVector, v::AbstractVector)
    zeros(float(promote_type(eltype(û), eltype(v))), length(û), length(û))
end
_avf_quadrature_exact(::MassCasimir) = true
_same_hamiltonian(a::MassCasimir, b::MassCasimir) = a.g == b.g

@doc raw"""
    GaugedCasimir(g, G)

The Casimir ``C = \sum_i n_i \, G(\hat{u}_i)`` of a [`GaugedBracket`](@ref), with `n` in
the kernel of its constant matrix ``\mathbb{K}`` and ``G' = 1/g``.

For the Burgers bracket, ``g(u) = \sqrt{u}`` gives ``G(u) = 2\sqrt{u}`` and
``n_i = \int_\Omega \phi_i \, dx``, so
``C = 2 \sum_i \left( \int \phi_i \right) \sqrt{u_i}``, an *exact* Casimir of the discrete
bracket and a consistent quadrature of the continuous ``2 \int \sqrt{u} \, dx``.
"""
struct GaugedCasimir{T, GT, DT} <: DiscreteHamiltonian{T}
    n::Vector{T}
    G::GT
    dG::DT
end

function hamiltonian(H::GaugedCasimir, s::DiscreteSpace, û::AbstractVector)
    sum(H.n[i] * H.G(û[i]) for i in eachindex(û))
end
gradient(H::GaugedCasimir, s::DiscreteSpace, û::AbstractVector) = H.n .* H.dG.(û)
function hessian(H::GaugedCasimir, s::DiscreteSpace, û::AbstractVector)
    throw(ArgumentError("the Hessian of a GaugedCasimir is not implemented"))
end
function _same_hamiltonian(a::GaugedCasimir, b::GaugedCasimir)
    a.n == b.n && a.G == b.G && a.dG == b.dG
end
