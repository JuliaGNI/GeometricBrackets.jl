
@doc raw"""
    IntegratorMethod

A one-step method for an [`AbstractFlow`](@ref).

The methods here are chosen to expose a trade-off rather than to cover the space of
integrators. Three properties are in play — whether the map is Poisson, whether it conserves
the generating Hamiltonian exactly, and whether it conserves the mass — and no method has
all three:

| method | Poisson map | generating `H` | mass |
|:--|:--|:--|:--|
| [`ImplicitMidpoint`](@ref) | yes, for a constant bracket | only if `H` is quadratic | yes |
| [`AverageVectorField`](@ref) | no | yes, for a constant bracket and polynomial `H` of degree ``\le 4`` | yes |
| [`AverageVectorField3`](@ref), [`AverageVectorField4`](@ref) | no | yes, for a constant bracket and polynomial `H` of degree ``\le 4`` | yes |
| [`Gonzalez`](@ref), [`GonzalezMass`](@ref) | no | yes, for any `H` | yes |
| [`ExplicitEuler`](@ref), [`RungeKutta4`](@ref) | no | no | yes |
| [`ProjectionMethod`](@ref) | no | yes, by construction | only if asked for |

That no method here is both a Poisson map and exactly energy-preserving is the Ge-Marsden
theorem, not a gap in the list: a Poisson integrator that also conserved the Hamiltonian
exactly would reproduce the exact flow up to a reparametrisation of time. The theorem carries
non-degeneracy hypotheses on the system that are not checked here, so read the statement as
the reason to expect the trade-off rather than as a proof that no such method can exist for
these particular brackets — one of which is not even Poisson.

The mass, by contrast, comes free to *every* method here, explicit Euler included, because
its gradient spans the kernel of the first bracket and every increment above lies in that
bracket's range. See [`MassCasimir`](@ref).
"""
abstract type IntegratorMethod end

"""
    isexplicit(method)

Whether the method requires no nonlinear solve.
"""
isexplicit(::IntegratorMethod) = false

"""
    ExplicitEuler()

The explicit Euler method, ``\\hat{u}^{n+1} = \\hat{u}^n + \\Delta t \\, f(\\hat{u}^n)``.

Present as a negative control. It is not a Poisson map, does not conserve energy and is not
even stable here — but it *does* conserve the mass exactly, which is the point: that
conservation is a property of the bracket's kernel and not of the integrator at all.
"""
struct ExplicitEuler <: IntegratorMethod end
isexplicit(::ExplicitEuler) = true

@doc raw"""
    RungeKutta4()

The classical explicit fourth-order Runge-Kutta method — the non-geometric reference.

Neither a Poisson map nor energy-preserving, and only conditionally stable. Both linearised
fields here have essentially imaginary spectra, so the relevant limit is the imaginary-axis
one, ``|\lambda| \Delta t \le 2\sqrt{2}``, and the spectral radius grows like ``h^{-3}``
through the third derivative; see [`stability_limit`](@ref). Inside that limit the method is
very slightly dissipative, ``|R(iy)| < 1``, so the invariants do not merely wander, they
decay.
"""
struct RungeKutta4 <: IntegratorMethod end
isexplicit(::RungeKutta4) = true

@doc raw"""
    ImplicitMidpoint()

The implicit midpoint rule,
``\hat{u}^{n+1} = \hat{u}^n + \Delta t \, f\!\left(\tfrac{1}{2}(\hat{u}^n +
\hat{u}^{n+1})\right)``.

A **Poisson integrator** whenever the structure matrix is constant. Differentiating the step
implicitly gives the Cayley transform

```math
D\Phi_{\Delta t} = \left( \mathbb{I} - \tfrac{1}{2} \Delta t \, \mathbb{P} H'' \right)^{-1}
                   \left( \mathbb{I} + \tfrac{1}{2} \Delta t \, \mathbb{P} H'' \right) ,
```

and a Cayley transform of ``\mathbb{P}`` times a symmetric matrix preserves ``\mathbb{P}``
exactly, so ``D\Phi \, \mathbb{P} \, D\Phi^T = \mathbb{P}`` to round-off. See
[`tangent_map`](@ref).

It conserves *quadratic* invariants of the differential equation, being symplectic — so it
holds the quadratic ``H_2`` exactly along the second KdV flow. It does not hold the cubic
``H_1`` along the first.
"""
struct ImplicitMidpoint <: IntegratorMethod end

@doc raw"""
    AverageVectorField()

The average vector field method with a two-point Gauß rule along the segment,

```math
\hat{u}^{n+1} = \hat{u}^n + \Delta t \int_0^1
    f\!\left( \hat{u}^n + \tau \, \Delta \hat{u} \right) d\tau ,
```

exact here because both vector fields are quadratic in ``\hat{u}``.

For a **constant** structure matrix, averaging the vector field and averaging only the
gradient are the same thing, the averaged gradient is a discrete gradient, and
``\bar{g}^T \mathbb{P} \bar{g} = 0`` by antisymmetry — so the method conserves the
generating Hamiltonian exactly, cubic or not.

!!! warning "Not energy-preserving for a variable structure matrix"
    Once ``\mathbb{P}`` depends on ``\hat{u}`` the two readings part company and the
    identity fails: what the method contracts the averaged gradient against is
    ``\int_0^1 \mathbb{P}(\xi) \, \partial H/\partial \hat{u} (\xi) \, d\tau``, and the
    average of a product is not the product of the averages. Along the second KdV flow it
    loses ``H_2``. The remedy is to keep the discrete-gradient form instead —
    [`Gonzalez`](@ref) — which evaluates ``\mathbb{P}`` at a single point.
"""
struct AverageVectorField <: IntegratorMethod end

# The two-point Gauß-Legendre nodes on [0,1], as fractions of the segment.
const AVF_NODES = (0.5 - sqrt(3.0) / 6.0, 0.5 + sqrt(3.0) / 6.0)

_avf_nodes(::Type{Float64}) = AVF_NODES
function _avf_nodes(::Type{T}) where {T <: Number}
    RT = float(real(T))
    half = inv(RT(2))
    offset = sqrt(RT(3)) / RT(6)
    (half - offset, half + offset)
end

@doc raw"""
    AverageVectorField3()
    AverageVectorField4()

Higher-order energy-preserving variants of the average vector field method (Quispel and
McLaren, *J. Phys. A: Math. Theor.* **41** (2008) 045206, doi `10.1088/1751-8113/41/4/045206`),

```math
\hat{u}^{n+1} = \hat{u}^n + \Delta t
    \left( \mathbb{I} - \tfrac{1}{12} \Delta t^2 J(\hat{x})^2 \right)
    \int_0^1 f\!\left( \hat{u}^n + \tau \, \Delta \hat{u} \right) d\tau ,
```

with ``J(\hat{x}) = Df(\hat{x})`` and the two-point Gauß-Legendre rule on ``[0, 1]`` for the
averaged field (constructed in the state's precision, exact for polynomial Hamiltonians of
degree at most four). The two singletons differ in the evaluation point ``\hat{x}``:

  - `AverageVectorField3` takes ``\hat{x} = \hat{u}^n`` (third order);
  - `AverageVectorField4` takes ``\hat{x} = \tfrac{1}{2}(\hat{u}^n + \hat{u}^{n+1})``
    (fourth order, time-symmetric).

For a **constant** antisymmetric structure matrix ``\mathbb{P}`` and a Hamiltonian whose
gradient is integrated exactly by the two-point Gauß-Legendre rule (polynomial ``H`` of
degree at most four), ``J = \mathbb{P} H''`` makes
``J(\hat{x})^2 \mathbb{P} = \mathbb{P} H'' \mathbb{P} H'' \mathbb{P}`` antisymmetric at any
``\hat{x}``, so contracting the increment with the averaged gradient ``\bar{g}`` vanishes
identically and the generating Hamiltonian is conserved to Newton tolerance. Because the
increment still lies in ``\operatorname{range}(\mathbb{P})``, the mass Casimir is also
conserved to round-off.

[`GeometricBrackets.isenergypreserving`](@ref) dispatches on the flow's bracket and
Hamiltonian types to report both restrictions: it returns `true` for a [`HamiltonianFlow`](@ref)
carrying a [`ConstantBracket`](@ref) and a built-in polynomial Hamiltonian of degree at most
four, and `false` otherwise.

!!! warning "Not energy-preserving for a variable structure matrix or higher-degree Hamiltonian"
    As for [`AverageVectorField`](@ref), exact energy conservation requires both a constant
    structure matrix ``\mathbb{P}`` and exact segment quadrature (polynomial ``H`` of degree
    at most four). On the second KdV flow, where ``\mathbb{P}^2(\hat{u})`` depends on the
    state, both variants lose ``H_2``; use [`Gonzalez`](@ref) or [`ImplicitMidpoint`](@ref)
    there instead.
"""
struct AverageVectorField3 <: IntegratorMethod end

@doc (@doc AverageVectorField3)
struct AverageVectorField4 <: IntegratorMethod end

const _CorrectedAVF = Union{AverageVectorField3, AverageVectorField4}

_avf_point(::AverageVectorField3) = 0
_avf_point(::AverageVectorField4) = 1 // 2

@doc raw"""
    Gonzalez()
    GonzalezMass()

The midpoint discrete gradient method of Gonzalez,

```math
\hat{u}^{n+1} = \hat{u}^n + \Delta t \, \mathbb{P}(\bar{u}) \, \bar{g} ,
\qquad
\bar{g} = \frac{\partial H}{\partial \hat{u}} (\bar{u})
        + \frac{\Delta H - \left\langle \partial H/\partial \hat{u} (\bar{u}),
                \Delta \hat{u} \right\rangle}
               {\left\langle \Delta \hat{u}, c \right\rangle} \, c ,
```

with ``\bar{u} = \tfrac{1}{2}(\hat{u}^n + \hat{u}^{n+1})`` and
``\Delta \hat{u} = \hat{u}^{n+1} - \hat{u}^n``.

The rank-one correction is what makes ``\bar{g}`` a *discrete gradient*, i.e. what makes
``\bar{g} \cdot \Delta\hat{u} = \Delta H`` hold exactly; energy conservation then follows
from the antisymmetry of ``\mathbb{P}`` alone, for any Hamiltonian. For a **quadratic**
Hamiltonian the correction vanishes identically and the method reduces to the plain midpoint
rule — which is where the name comes from.

The two variants differ in the direction ``c`` of the correction:

  - `Gonzalez` takes ``c = \Delta\hat{u}``, the Euclidean choice;
  - `GonzalezMass` takes ``c = \mathbb{M} \Delta\hat{u}``, the mass metric.

The discrete-gradient property fixes only the component of the correction along
``\Delta\hat{u}``, so any ``c`` with ``\langle \Delta\hat{u}, c\rangle \ne 0`` will do. The
Euclidean choice is equivariant only under Euclidean-orthogonal changes of variables,
whereas the symmetry group of the problem is ``\mathbb{M}``-orthogonal — which is the
argument for the second variant. In practice the correction it changes is ``O(\Delta t^2)``
either way and the two agree to a few per cent; both are kept because the comparison is the
point.
"""
struct Gonzalez <: IntegratorMethod end

@doc (@doc Gonzalez)
struct GonzalezMass <: IntegratorMethod end

"""
    DiscreteGradient

Either discrete-gradient method, [`Gonzalez`](@ref) or [`GonzalezMass`](@ref).

The two differ only in the metric their rank-one correction is taken in, so every dispatch
that cares about the *property* — exact conservation of the generating Hamiltonian for any
`H`, at the cost of the Poisson-map property — is written against this union rather than
against either of them.
"""
const DiscreteGradient = Union{Gonzalez, GonzalezMass}

@doc raw"""
    ProjectionMethod(base, invariants)

A `base` method followed by a projection onto the level sets of `invariants`,

```math
\hat{u}^{n+1} = \tilde{u} + \sum_k \lambda_k \, \frac{\partial I_k}{\partial \hat{u}} ,
```

with the multipliers ``\lambda`` solving ``I_k(\hat{u}^{n+1}) = I_k(\hat{u}^0)`` for every
`k`.

This is how to hold *both* Hamiltonians of a bi-Hamiltonian pair at once, and it is worth
being clear about what it costs and what it means.

  - The correction direction is not mass-neutral, so projecting onto two Hamiltonians alone
    **loses** the Casimir. Pass the mass as a third invariant and all three are held at once.
  - The projected map is no longer Poisson.
  - More fundamentally, pinning the second Hamiltonian to its initial value enforces
    something the *semi-discrete* flow itself violates, at exactly the size the projection
    removes. Exact conservation of both is therefore available, but as a label attached to
    the trajectory rather than as a property inherited from the continuous bi-Hamiltonian
    structure.
"""
struct ProjectionMethod{MT <: IntegratorMethod, IT} <: IntegratorMethod
    base::MT
    invariants::IT
end

isexplicit(m::ProjectionMethod) = isexplicit(m.base)

@doc raw"""
    GeometricBrackets.isenergypreserving(method, flow)

Whether `method` conserves the generating Hamiltonian of `flow` exactly (up to Newton
tolerance and round-off) by structure.

  - [`AverageVectorField`](@ref), [`AverageVectorField3`](@ref) and
    [`AverageVectorField4`](@ref): `true` only when `flow` is a [`HamiltonianFlow`](@ref)
    with an antisymmetric [`ConstantBracket`](@ref) and a Hamiltonian whose gradient is
    integrated exactly by the two-point Gauß-Legendre rule (built-in polynomial Hamiltonians
    of degree at most four; unknown custom Hamiltonians return `false`), and `false` for
    state-dependent brackets (such as the second KdV bracket) or metriplectic flows.
  - [`Gonzalez`](@ref) and [`GonzalezMass`](@ref): `true` for a [`HamiltonianFlow`](@ref)
    with an antisymmetric bracket ([`AffineBracket`](@ref), [`GaugedBracket`](@ref),
    [`MiuraBracket`](@ref), or an antisymmetric [`ConstantBracket`](@ref)).
  - [`ImplicitMidpoint`](@ref): `true` for a [`HamiltonianFlow`](@ref) with an antisymmetric
    bracket and a quadratic Hamiltonian ([`QuadraticHamiltonian`](@ref) or
    [`CamassaHolmHamiltonian1`](@ref)).
  - [`ProjectionMethod`](@ref): `true` when the generating Hamiltonian of `flow` appears in
    `method.invariants`.

`isenergypreserving` is public and not exported.
"""
isenergypreserving(::IntegratorMethod, ::AbstractFlow) = false

_isantisymmetric_bracket(::DiscreteBracket) = false
_isantisymmetric_bracket(::Union{AffineBracket, GaugedBracket, MiuraBracket}) = true
function _isantisymmetric_bracket(b::ConstantBracket{T}) where {T}
    P = b.P
    isempty(P) && return true
    RT = float(real(T))
    nrm = maximum(abs, P)
    tol = max(convert(RT, 1e-12), 64 * eps(RT)) * max(one(RT), nrm)
    return maximum(abs, P .+ P') <= tol
end

function isenergypreserving(
        ::Union{AverageVectorField, AverageVectorField3, AverageVectorField4},
        f::HamiltonianFlow{<:Any, <:Any, <:ConstantBracket})
    _isantisymmetric_bracket(f.bracket) && _avf_quadrature_exact(f.hamiltonian)
end

function isenergypreserving(::DiscreteGradient, f::HamiltonianFlow)
    _isantisymmetric_bracket(f.bracket)
end

function isenergypreserving(::ImplicitMidpoint,
        f::HamiltonianFlow{<:Any, <:Any, <:DiscreteBracket, <:QuadraticHamiltonian})
    _isantisymmetric_bracket(f.bracket)
end

function isenergypreserving(m::ProjectionMethod, f::HamiltonianFlow)
    any(I -> _same_hamiltonian(I, f.hamiltonian), m.invariants)
end

@doc raw"""
    default_f_abstol(T, ndofs, û₀ = nothing)

The residual tolerance for the Newton iteration,
``4 \, \max(8, N) \, \varepsilon \, \lVert \hat{u}_0 \rVert_\infty``.

The tolerance is **absolute**, so it has to sit above the round-off floor of the residual —
and that floor scales with both the number of degrees of freedom, which is how many terms
accumulate error, and the *amplitude* of the field. Getting either wrong is expensive in a
different direction, and both were measured on implicit midpoint on the second KdV flow:

| tolerance | ``\lVert u \rVert \approx 4`` | ``\lVert u \rVert \approx 1`` |
|:--|:--|:--|
| ``\max(8,N)\varepsilon`` | 40 iterations, never converges | 40 iterations, never converges |
| **this** | **3.0 iterations** | **2.5 iterations** |
| ``16 \times`` this | 2.9 iterations, ``H_2`` error ``10\times`` worse | 2.0 iterations |

Below the floor Newton reaches its limit in three iterations and then spins to the iteration
cap making no progress, reporting non-convergence on a step it has in fact solved. Above it,
Newton stops early and the conservation laws pay: at ``10^{-11}`` the drift in ``H_2`` is
``170\times`` larger. Neither is a tolerable trade in a package whose subject is exact
conservation, and the window between them is not wide — hence a formula rather than a
constant.

Pass `û₀` to [`Integrator`](@ref) so the amplitude is known; without it the factor is one,
which is right for a field of order one and too tight for anything much larger.
"""
default_f_abstol(::Type{T}, ndofs::Integer, û₀ = nothing) where {T} = 4 * max(8, ndofs) *
                                                                      eps(T) *
                                                                      (û₀ === nothing ?
                                                                       one(T) :
                                                                       max(one(T),
                                                                          convert(T, maximum(abs, û₀))))

@doc raw"""
    Integrator(flow, method, Δt; kwargs...)

A one-step integrator for `flow`, with its nonlinear solver built **once** and reused across
every step.

```jldoctest
julia> sys = KdVSystem(SplineSpace(16, 3));

julia> integ = Integrator(sys.flow1, ImplicitMidpoint(), 1e-3);

julia> û = project(sys.space, sin); integrate_step!(û, integ); length(û)
16
```

The solver is a GeometricSolvers `NonlinearSolver` with an analytic Jacobian, built by
`GeometricSolvers.init` from a `NonlinearProblem` and the method `solver`. Each `Newton` of the
default factorises the Jacobian afresh at every iteration, so a step converges quadratically
and ends at the round-off floor of its residual, which the conservation laws need. A factor
reused across iterations (`Newton(; reuse = 5)`) converges only linearly and stops above the
floor: on a metriplectic flow at `N = 16`, implicit midpoint with `Δt = 1e-3` then drifts the
energy by ``6 \times 10^{-14}`` relative over 50 steps, against about ``10^{-16}`` with a
fresh factor.

# Keyword arguments

  - `solver`: the `GeometricSolvers.NonlinearMethod` that solves every implicit step, in both
    formulations. The default is

    ```julia
    Fallback(Newton(; linsolve = LUFactorization(), globalization = Static()),
        Newton(; linsolve = LUFactorization(), globalization = Backtracking()))
    ```

    A full Newton step (`Static()`) first, which is what the problem wants at these step sizes
    and is measurably faster than a line search; a step that it does not solve is *redone*
    from the same start with a `Backtracking` line search. See [`_step!`](@ref). On the dense
    formulation `LUFactorization()` is a dense LU; on the mixed one the `SparseMatrixCSC`
    prototype of the Jacobian selects Sparspak's sparse LU. Any other method takes its place,
    such as `Newton(; linsolve = QRFactorization())`; write `using GeometricSolvers` for the
    names.
  - `formulation = :dense`: see below.
  - `û₀`: the initial state, which sets the amplitude in the default `f_abstol`. A `û₀` that
    holds a `NaN` sets none, and the default is then `default_f_abstol(T, N)`.
  - `f_abstol = default_f_abstol(T, N, û₀)`, `f_reltol = 0`, `min_iterations = 1`,
    `max_iterations = 40`: passed to `GeometricSolvers.Options`, which raises an
    `ArgumentError` on a negative or `NaN` `f_abstol` and on `max_iterations < min_iterations`,
    and an `InexactError` on a `max_iterations` above `typemax(Int32)`. With `f_reltol = 0` the
    residual test is `f_abstol` alone. `Options`' own default `f_reltol = √eps` stops a step at
    ``\sqrt{\varepsilon} \lVert F(\hat{u}^n) \rVert``, above the round-off floor: Gonzalez on
    the Miura flow at `N = 20`, `Δt = 1.6e-3`, then drifts ``H_2`` by
    ``1.9 \times 10^{-11}`` over 125 steps, against ``5 \times 10^{-15}``.
  - any other `GeometricSolvers.Options` keyword, such as `x_reltol`. A keyword that `Options`
    does not take raises its `MethodError`, for every method: an explicit method builds the
    `Options` too, and solves nothing with them.

[`GeometricBrackets.laststep`](@ref) reads the status of the last implicit step.

# The mixed two-field formulation

`formulation = :mixed` solves the step as `2N` equations in `(y, v)` rather than `N` in `y`:

```
M (y - uⁿ) - Δt K(ū) v = 0        M v - ∂H/∂u(ū) = 0        ū = (uⁿ + y)/2
```

Eliminating `v` gives back the dense residual, so it is the same step — but it never forms
`Minv * K * Minv`, which is what makes the dense Newton matrix dense. All four blocks of the
mixed Jacobian are banded with circular bandwidth `p`, and the pattern is fixed for the whole
run, so one ordering and symbolic factorisation serve every step. See [`mixed_residual!`](@ref)
and [`kernel_operator`](@ref).

It is not free: `2N` unknowns against `N`, so the dense form wins while `N` is small.
Measured on implicit midpoint on the second KdV flow at `p = 3` with the Newton solver of
GeometricBrackets 0.4, one step in milliseconds, with both formulations converging in two
Newton iterations and agreeing to 12–14 digits:

| N | dense | mixed | speedup |
|---:|---:|---:|---:|
| 64 | 0.192 | 0.259 | 0.74 |
| 128 | 0.518 | 0.485 | 1.07 |
| 384 | 3.34 | 1.56 | **2.1** |
| 1024 | 22.9 | 4.22 | **5.4** |
| 1536 | 58.2 | 6.29 | **9.3** |

So the crossover is near `N = 125`, and `:dense` stays the default.

!!! warning "Restrictions"
    Only [`ImplicitMidpoint`](@ref), and only an [`AffineBracket`](@ref) — the KdV and
    Camassa-Holm second brackets. [`AverageVectorField`](@ref) would need one auxiliary per
    quadrature node and the discrete-gradient methods carry a rank-one term in `∂ḡ/∂y` that
    would have to be bordered; the other brackets store the sandwiched `Minv*K*Minv` rather
    than `K`, so the weak-form block cannot be recovered. Each of these is an `ArgumentError`
    rather than a silently different method.

!!! warning "The linear solver is a correctness constraint here"
    The mixed system is block-structured, and UMFPACK mis-handles it: from `N = 768` upward
    `UMFPACKFactorization()` returns a solution wrong by a factor of 150 while reporting
    success, which shows up as Newton diverging. Sparspak's LU and dense LAPACK both solve the
    same matrices to the accuracy their condition number allows, so Sparspak's LU, which
    `LUFactorization()` selects on the sparse prototype, is the default for this formulation.
    Do not pass `linsolve = UMFPACKFactorization()` without checking the residual.
"""
struct Integrator{T, FT <: AbstractFlow{T}, MT <: IntegratorMethod, ST, RT}
    flow::FT
    method::MT
    Δt::T
    solver::ST                  # a GeometricSolvers NonlinearSolver; nothing if explicit
    record::RT                  # a Ref to the record of the last step; nothing if explicit
    cache::Vector{Vector{T}}    # uⁿ, and the iterate of the solve; empty if explicit
    targets::Vector{T}          # level-set values held by a ProjectionMethod
    formulation::Symbol         # :dense (the state alone) or :mixed (state + auxiliary)
end

# The record of one implicit step that `laststep` returns: the status of the solve, and the
# index of the `Fallback` member whose result the step took.
const StepRecord{T} = @NamedTuple{status::SolverStatus{T}, member::Int}

# The default `solver` of `Integrator`: a full Newton step first, and a line search for a step
# that the first member does not solve, each restarted from the start of the step.
function default_solver()
    Fallback(Newton(; linsolve = LUFactorization(), globalization = Static()),
        Newton(; linsolve = LUFactorization(), globalization = Backtracking()))
end

# The default `f_abstol` of `Integrator`. A `û₀` that holds a `NaN` sets no amplitude, so it
# counts as no `û₀`; a caller's `f_abstol` never comes here and goes to `Options` unchanged.
function integrator_f_abstol(::Type{T}, ndofs::Integer, û₀) where {T}
    tol = default_f_abstol(T, ndofs, û₀)
    return isnan(tol) ? default_f_abstol(T, ndofs) : tol
end

function Integrator(f::AbstractFlow{T}, method::IntegratorMethod, Δt::Real;
        solver::NonlinearMethod = default_solver(),
        û₀ = nothing,
        f_abstol = integrator_f_abstol(T, nbasis(space(f)), û₀),
        f_reltol = 0,
        min_iterations::Integer = 1,
        max_iterations::Integer = 40,
        formulation::Symbol = :dense,
        kwargs...) where {T}
    N = nbasis(space(f))
    dt = convert(T, Δt)
    formulation in (:dense, :mixed) || throw(ArgumentError(
        "formulation must be :dense or :mixed, but got :$(formulation)"))

    # `Options` raises its own error on a keyword it does not take, and on a negative or NaN
    # `f_abstol` or `max_iterations < min_iterations`. It is built for every method, so an
    # explicit method refuses the same keywords as an implicit one.
    options = Options(T; f_abstol, f_reltol, min_iterations, max_iterations, kwargs...)

    if isexplicit(method)
        # The explicit methods evaluate `vectorfield` and nothing else, so the formulation is
        # not a choice they have: `poisson_apply` is already matrix-free.
        return Integrator{T, typeof(f), typeof(method), Nothing, Nothing}(
            f, method, dt, nothing, nothing, Vector{T}[], T[], :dense)
    end

    # `params` carries the state at the beginning of the step; the solver passes it through
    # to both callbacks, so the solver itself can be built once, outside the loop.
    un = zeros(T, N)
    params = (un = un,)
    if formulation === :mixed
        n = mixed_dimension(method, N)
        proto = mixed_jacobian_prototype(f, method)

        # The first residual block carries a factor of the mass matrix and the second does
        # not, so the equation is scaled rather than the tolerance -- see `mixed_row_scale`.
        # `f_abstol` therefore means the same thing here as in the dense formulation.
        σ = mixed_row_scale(space(f))

        # The `SparseMatrixCSC` prototype makes `LUFactorization()` Sparspak's sparse LU. This
        # is a correctness requirement, not a preference: UMFPACK's ordering and threshold
        # pivoting mis-handle this particular *block* structure, and from N = 768 upward it
        # returns a solution wrong by a factor of 150 while reporting success. Sparspak solves
        # the same matrices to the accuracy their condition number allows, and dense LAPACK
        # agrees with it. See the notes on `formulation` in the `Integrator` docstring.
        Fm!(r, z, params) = (mixed_residual!(r, method, f, params.un, z, dt, σ); r)
        Jm!(j, z, params) = (mixed_jacobian!(j, method, f, params.un, z, dt, σ); j)
        problem = NonlinearProblem(Fm!, Jm!; jacobian_prototype = copy(proto))
        z = zeros(T, n)
    else
        F!(y, x, params) = (residual!(y, method, f, params.un, x, dt); y)
        J!(j, x, params) = (residual_jacobian!(j, method, f, params.un, x, dt); j)
        problem = NonlinearProblem(F!, J!)
        z = zeros(T, N)
    end

    nls = GeometricSolvers.init(problem, z, solver, params; options)
    record = Ref{Union{Nothing, StepRecord{T}}}(nothing)

    Integrator{T, typeof(f), typeof(method), typeof(nls), typeof(record)}(
        f, method, dt, nls, record, [un, z], T[], formulation)
end

"""
    GeometricBrackets.laststep(integ::Integrator)

The record of the last implicit step of `integ`, as a `NamedTuple` `(; status, member)`:
`status` is the `GeometricSolvers.SolverStatus` of the solve, and `member` the index of the
`Fallback` member whose result the step took (`1` for a `solver` that is no `Fallback`). It is
`nothing` before the first step. An integrator of an explicit method solves nothing, and
`laststep` raises an `ArgumentError` for it.

`laststep` is public and not exported.
"""
function laststep(integ::Integrator)
    integ.solver === nothing && throw(ArgumentError(
        "laststep: the explicit method $(integ.method) solves no nonlinear system"))
    return integ.record[]
end

Base.eltype(::Integrator{T}) where {T} = T
timestep(integ::Integrator) = integ.Δt

## Residuals of the implicit methods
#
# Each method contributes a residual r(y) = y - uⁿ - Δt Φ(uⁿ, y) and its exact Jacobian
# ∂r/∂y = I - Δt ∂Φ/∂y. Writing the Jacobians out rather than differencing them is what
# lets the Poisson-map test below measure the method instead of its own truncation error.

function residual!(r, ::ImplicitMidpoint, f::AbstractFlow, un, y, Δt)
    ū = (un .+ y) ./ 2
    r .= y .- un .- Δt .* vectorfield(f, ū)
end

function residual_jacobian!(j, ::ImplicitMidpoint, f::AbstractFlow, un, y, Δt)
    ū = (un .+ y) ./ 2
    j .= -(Δt / 2) .* jacobian(f, ū)
    @inbounds for i in axes(j, 1)
        j[i, i] += 1
    end
    return j
end

function residual!(r, ::AverageVectorField, f::AbstractFlow, un, y, Δt)
    T = eltype(r)
    half_dt = convert(T, Δt) / 2
    r .= y .- un
    for τ in _avf_nodes(T)
        r .-= half_dt .* vectorfield(f, un .+ τ .* (y .- un))
    end
    return r
end

function residual_jacobian!(j, ::AverageVectorField, f::AbstractFlow, un, y, Δt)
    T = eltype(j)
    half_dt = convert(T, Δt) / 2
    fill!(j, zero(T))
    for τ in _avf_nodes(T)
        j .-= (half_dt * τ) .* jacobian(f, un .+ τ .* (y .- un))
    end
    @inbounds for i in axes(j, 1)
        j[i, i] += one(T)
    end
    return j
end

function _avf_average_field(f::AbstractFlow, un, y)
    T = float(promote_type(eltype(un), eltype(y)))
    f̄ = zeros(T, length(un))
    half = inv(T(2))
    for τ in _avf_nodes(T)
        f̄ .+= half .* vectorfield(f, un .+ τ .* (y .- un))
    end
    return f̄
end

function residual!(r, m::_CorrectedAVF, f::AbstractFlow, un, y, Δt)
    T = eltype(r)
    α = -inv(T(12))
    θ = convert(T, _avf_point(m))
    f̄ = _avf_average_field(f, un, y)
    x̂ = iszero(θ) ? un : un .+ θ .* (y .- un)
    Jx = jacobian(f, x̂)
    corr = Jx * (Jx * f̄)
    r .= y .- un .- Δt .* f̄ .- (α * Δt^3) .* corr
    return r
end

function residual_jacobian!(j, m::_CorrectedAVF, f::AbstractFlow, un, y, Δt)
    T = eltype(j)
    α = -inv(T(12))
    θ = convert(T, _avf_point(m))
    fill!(j, zero(T))
    half = inv(T(2))
    for τ in _avf_nodes(T)
        j .+= (τ * half) .* jacobian(f, un .+ τ .* (y .- un))
    end
    x̂ = iszero(θ) ? un : un .+ θ .* (y .- un)
    Jx = jacobian(f, x̂)
    if iszero(θ)
        j .= -Δt .* j .- (α * Δt^3) .* (Jx * (Jx * j))
    else
        f̄ = _avf_average_field(f, un, y)
        v1 = Jx * f̄
        D2_v1 = jacobian_directional(f, x̂, v1)
        D2_f̄ = jacobian_directional(f, x̂, f̄)
        j .= -Δt .* j .- (α * Δt^3) .* (θ .* D2_v1 .+ Jx * (θ .* D2_f̄ .+ Jx * j))
    end
    @inbounds for i in axes(j, 1)
        j[i, i] += one(T)
    end
    return j
end

function residual!(r, m::DiscreteGradient, f::HamiltonianFlow, un, y, Δt)
    ū = (un .+ y) ./ 2
    ḡ = discrete_gradient(m, f, un, y)
    r .= y .- un .- Δt .* poisson_apply(f.bracket, ū, ḡ)
end

function residual_jacobian!(j, m::DiscreteGradient, f::HamiltonianFlow, un, y, Δt)
    ū = (un .+ y) ./ 2
    ḡ = discrete_gradient(m, f, un, y)
    dḡ = discrete_gradient_jacobian(m, f, un, y)
    j .= -Δt .* poisson_matrix(f.bracket, ū) * dḡ
    add_bracket_term!(j, f.bracket, ū, (-Δt / 2) .* ḡ)
    @inbounds for i in axes(j, 1)
        j[i, i] += 1
    end
    return j
end

"""
    correction_direction(method, space, Δ)

The direction ``c`` of the rank-one correction of the discrete gradient: ``\\Delta\\hat{u}``
for [`Gonzalez`](@ref), ``\\mathbb{M}\\Delta\\hat{u}`` for [`GonzalezMass`](@ref).
"""
correction_direction(::Gonzalez, s::DiscreteSpace, Δ::AbstractVector) = Δ
function correction_direction(::GonzalezMass, s::DiscreteSpace, Δ::AbstractVector)
    mass_matrix(s) * Δ
end

@doc raw"""
    discrete_gradient(method, flow, x, y)

The Gonzalez midpoint discrete gradient of the flow's Hamiltonian between `x` and `y`.

Falls back to the plain gradient at the midpoint when ``\Delta\hat{u}`` is too small for the
correction to be formed — which is not a special case but the limit of the formula, the
correction being ``O(|\Delta\hat{u}|)``.
"""
function discrete_gradient(m::DiscreteGradient, f::HamiltonianFlow, x, y)
    Δ = y .- x
    ū = (x .+ y) ./ 2
    g = gradient(f, ū)
    c = correction_direction(m, f.space, Δ)
    nn = dot(Δ, c)
    abs(nn) < eps(eltype(f))^2 && return g
    α = (hamiltonian(f, y) - hamiltonian(f, x) - dot(g, Δ)) / nn
    g .+ α .* c
end

@doc raw"""
    discrete_gradient_jacobian(method, flow, x, y)

The derivative of [`discrete_gradient`](@ref) with respect to `y`.

With ``\alpha = (\Delta H - \langle g(\bar{u}), \Delta \rangle) / \langle \Delta, c \rangle``
the gradient is ``\bar{g} = g(\bar{u}) + \alpha c``, so

```math
\frac{\partial \bar{g}}{\partial y} = \tfrac{1}{2} H''(\bar{u})
    + \alpha \frac{\partial c}{\partial y}
    + c \left( \frac{\partial \alpha}{\partial y} \right)^T ,
\qquad
\frac{\partial \alpha}{\partial y} =
    \frac{g(y) - \tfrac{1}{2} H''(\bar{u}) \Delta - g(\bar{u})}{\langle \Delta, c\rangle}
  - \frac{2 \alpha \, c}{\langle \Delta, c \rangle} ,
```

with ``\partial c/\partial y`` the identity for [`Gonzalez`](@ref) and ``\mathbb{M}`` for
[`GonzalezMass`](@ref).
"""
function discrete_gradient_jacobian(m::DiscreteGradient, f::HamiltonianFlow, x, y)
    Δ = y .- x
    ū = (x .+ y) ./ 2
    H = hessian(f, ū)
    g = gradient(f, ū)
    c = correction_direction(m, f.space, Δ)
    dc = m isa Gonzalez ? I : mass_matrix(f.space)
    nn = dot(Δ, c)
    abs(nn) < eps(eltype(f))^2 && return H ./ 2
    α = (hamiltonian(f, y) - hamiltonian(f, x) - dot(g, Δ)) / nn
    dα = (gradient(f, y) .- (H * Δ) ./ 2 .- g) ./ nn .- (2α / nn) .* c
    H ./ 2 + α * dc + c * dα'
end

## Stepping

"""
    integrate_step!(û, integrator)

Advance `û` by one step, in place. Returns `û`.
"""
function integrate_step!(û::AbstractVector, integ::Integrator)
    _step!(û, integ.method, integ)
end

function _step!(û, ::ExplicitEuler, integ::Integrator)
    û .+= integ.Δt .* vectorfield(integ.flow, û)
end

function _step!(û, ::RungeKutta4, integ::Integrator)
    f, Δt = integ.flow, integ.Δt
    k1 = vectorfield(f, û)
    k2 = vectorfield(f, û .+ (Δt / 2) .* k1)
    k3 = vectorfield(f, û .+ (Δt / 2) .* k2)
    k4 = vectorfield(f, û .+ Δt .* k3)
    û .+= (Δt / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
end

@doc raw"""
    _step!(û, method, integrator)

One implicit step, solved from ``\hat{u}^n`` with the `solver` of the integrator: with the
default, a full Newton step first, and a line search only if that fails.

The fast path is GeometricSolvers' `Static` — no line search — because at these
step sizes the residual is a small perturbation of the identity and Newton converges in two
or three iterations from the previous state, so a backtracking search spends several extra
residual evaluations per iteration probing a step length that is accepted at one.

It need not always be enough, and a run that silently accepts unconverged steps has no way to
tell a harmless failure from a harmful one. So the default `Fallback` *redoes* the step from
``\hat{u}^n`` with a `Backtracking` line search when the first member does not converge, and
only a failure of both is warned about (see [`_step_outcome`](@ref)). The cost is paid only on
the steps that need it. On the large-amplitude Miura initial condition at `N = 64`, implicit
midpoint on the second flow with `Δt = 1e-3` redoes none of its first 400 steps, in either
formulation; [`GeometricBrackets.laststep`](@ref) tells which member took a step.
"""
function _step!(û, method::IntegratorMethod, integ::Integrator)
    integ.formulation === :mixed && return _step_mixed!(û, method, integ)

    un, z = integ.cache
    un .= û
    z .= un
    _solve!(integ)
    û .= z
    return û
end

"""
    _solve!(integ)

Solve the step from the iterate `integ.cache[2]` in place, record its status for
[`GeometricBrackets.laststep`](@ref), and act on the status with [`_step_outcome`](@ref).
"""
function _solve!(integ::Integrator)
    _, status = GeometricSolvers.solve!(integ.solver, integ.cache[2])
    member = integ.solver.method isa Fallback ?
             Int(GeometricSolvers.fallback_member(integ.solver.state)) : 1
    integ.record[] = (; status, member)
    _step_outcome(status)
    return integ
end

"""
    _step_outcome(status)

What a step does with the `GeometricSolvers.SolverStatus` of its solve: nothing on `SUCCESS`;
an `ErrorException` on `SINGULAR`; on any other code (`MAXITERS`, `STALLED`, `NONFINITE`,
`LINESEARCH_FAILED`) a warning, at most three times, and the step keeps the iterate of the
last member of the solver.

A singular Newton matrix is a statement about the step size, not a bug, so the error says so.
The status carries no pivot, so the message names none.
"""
function _step_outcome(status::SolverStatus)
    status.code == SINGULAR && error("the Newton matrix is singular; the step size is " *
          "probably too large for the stiffness of this discretisation")
    status.code == SUCCESS || _warn_not_converged()
    return nothing
end

@noinline _warn_not_converged() = @warn("the nonlinear solver did not converge in this step; the step size is " *
                                        "probably too large for the stiffness of this discretisation",
    maxlog = 3)

"""
    _step_mixed!(û, method, integ)

One step of the mixed two-field formulation: solve the `2N` system in `(y, v)` and keep `y`.

The auxiliary is re-seeded by solving `M v = ∂H/∂u(uⁿ)` at the start of each step
(see [`mixed_initial_guess!`](@ref)), so the solve starts from a consistent pair rather than
from whatever the previous step left behind. A `Fallback` starts each later member from the
same pair.
"""
function _step_mixed!(û, ::IntegratorMethod, integ::Integrator)
    un, z = integ.cache
    un .= û

    mixed_initial_guess!(z, integ.flow, un)
    _solve!(integ)
    û .= @view z[eachindex(û)]
    return û
end

function residual!(r, m::ProjectionMethod, f::AbstractFlow, un, y, Δt)
    residual!(r, m.base, f, un, y, Δt)
end

function residual_jacobian!(j, m::ProjectionMethod, f::AbstractFlow, un, y, Δt)
    residual_jacobian!(j, m.base, f, un, y, Δt)
end

function _step!(û, method::ProjectionMethod, integ::Integrator)
    s = space(integ.flow)

    # the level sets to hold are those of the initial state, recorded on the first step
    if isempty(integ.targets)
        append!(integ.targets, (hamiltonian(I, s, û) for I in method.invariants))
    end

    # dispatch on the base method already separates the explicit step from the solver one
    _step!(û, method.base, integ)

    project_invariants!(û, s, method.invariants, integ.targets)
end

@doc raw"""
    tangent_map(integrator, û)

The Jacobian ``D\Phi_{\Delta t}(\hat{u})`` of the numerical map, obtained by differentiating
the step **implicitly** rather than by finite differences.

For an implicit method with residual ``r(y; \hat{u}) = 0`` this is
``-(\partial r/\partial y)^{-1} (\partial r/\partial \hat{u})``, and for the implicit
midpoint rule it works out to the Cayley transform of the docstring of
[`ImplicitMidpoint`](@ref).

This is what the Poisson-map test needs. A central-difference Jacobian has a floor around
``4 \times 10^{-10}`` on these problems, while the defect of a genuine Poisson integrator is
at round-off — so a differenced tangent map would report its own truncation error as a
violation of the Poisson property, three orders too large.
"""
function tangent_map(integ::Integrator, û::AbstractVector)
    _tangent_map(integ.method, integ, û)
end

function _tangent_map(::ExplicitEuler, integ::Integrator, û)
    I + integ.Δt .* jacobian(integ.flow, û)
end

function _tangent_map(::RungeKutta4, integ::Integrator, û)
    f, Δt = integ.flow, integ.Δt
    k1 = vectorfield(f, û)
    J1 = jacobian(f, û)
    k2 = vectorfield(f, û .+ (Δt/2) .* k1)
    J2 = jacobian(f, û .+ (Δt/2) .* k1)
    k3 = vectorfield(f, û .+ (Δt/2) .* k2)
    J3 = jacobian(f, û .+ (Δt/2) .* k2)
    J4 = jacobian(f, û .+ Δt .* k3)
    D1 = J1
    D2 = J2 * (I + (Δt/2) .* D1)
    D3 = J3 * (I + (Δt/2) .* D2)
    D4 = J4 * (I + Δt .* D3)
    I + (Δt/6) .* (D1 .+ 2 .* D2 .+ 2 .* D3 .+ D4)
end

function _tangent_map(method::IntegratorMethod, integ::Integrator, û)
    N = length(û)
    Δt = integ.Δt
    y = copy(û)
    integrate_step!(y, integ)

    # ∂r/∂y from the method's own Jacobian, and ∂r/∂uⁿ differentiated explicitly in uⁿ
    # (not all methods are symmetric in uⁿ and y; AverageVectorField3 evaluates J at uⁿ).
    Ry = zeros(eltype(û), N, N)
    residual_jacobian!(Ry, method, integ.flow, û, y, Δt)
    Ru = residual_jacobian_initial(method, integ.flow, û, y, Δt)
    -(Ry \ Ru)
end

"""
    residual_jacobian_initial(method, flow, uⁿ, y, Δt)

The derivative of the step's residual with respect to the *initial* state ``\\hat{u}^n``,
the second half of what [`tangent_map`](@ref) needs.
"""
function residual_jacobian_initial(::ImplicitMidpoint, f::AbstractFlow, un, y, Δt)
    ū = (un .+ y) ./ 2
    J = -(Δt / 2) .* jacobian(f, ū)
    J - I
end

function residual_jacobian_initial(::AverageVectorField, f::AbstractFlow, un, y, Δt)
    T = float(promote_type(eltype(un), eltype(y), typeof(Δt)))
    half_dt = convert(T, Δt) / 2
    N = length(un)
    J = zeros(T, N, N)
    for τ in _avf_nodes(T)
        J .-= (half_dt * (one(T) - τ)) .* jacobian(f, un .+ τ .* (y .- un))
    end
    return J - I
end

function residual_jacobian_initial(m::_CorrectedAVF, f::AbstractFlow, un, y, Δt)
    T = float(promote_type(eltype(un), eltype(y), typeof(Δt)))
    α = -inv(T(12))
    θ = convert(T, _avf_point(m))
    N = length(un)
    Dfu = zeros(T, N, N)
    half = inv(T(2))
    for τ in _avf_nodes(T)
        Dfu .+= ((one(T) - τ) * half) .* jacobian(f, un .+ τ .* (y .- un))
    end
    x̂ = iszero(θ) ? un : un .+ θ .* (y .- un)
    Jx = jacobian(f, x̂)
    f̄ = _avf_average_field(f, un, y)
    v1 = Jx * f̄
    D2_v1 = jacobian_directional(f, x̂, v1)
    D2_f̄ = jacobian_directional(f, x̂, f̄)
    w = one(T) - θ
    J = -Δt .* Dfu .- (α * Δt^3) .* (w .* D2_v1 .+ Jx * (w .* D2_f̄ .+ Jx * Dfu))
    return J - I
end

function residual_jacobian_initial(m::DiscreteGradient, f::HamiltonianFlow, un, y, Δt)
    # the discrete gradient is symmetric under x ↔ y up to the sign of Δ, so its derivative
    # in the first argument is obtained from the same expression with the roles exchanged
    ū = (un .+ y) ./ 2
    ḡ = discrete_gradient(m, f, un, y)
    dḡ = discrete_gradient_jacobian_initial(m, f, un, y)
    J = -Δt .* poisson_matrix(f.bracket, ū) * dḡ
    add_bracket_term!(J, f.bracket, ū, (-Δt / 2) .* ḡ)
    J - I
end

function discrete_gradient_jacobian_initial(m::DiscreteGradient, f::HamiltonianFlow, x, y)
    Δ = y .- x
    ū = (x .+ y) ./ 2
    H = hessian(f, ū)
    g = gradient(f, ū)
    c = correction_direction(m, f.space, Δ)
    dc = m isa Gonzalez ? I : mass_matrix(f.space)
    nn = dot(Δ, c)
    abs(nn) < eps(eltype(f))^2 && return H ./ 2
    α = (hamiltonian(f, y) - hamiltonian(f, x) - dot(g, Δ)) / nn
    dα = (-gradient(f, x) .- (H * Δ) ./ 2 .+ g) ./ nn .+ (2α / nn) .* c
    H ./ 2 - α * dc + c * dα'
end

@doc raw"""
    poisson_defect(integrator, û)

The relative defect of the Poisson-map property,

```math
\frac{\left\| D\Phi \, \mathbb{P} \, D\Phi^T - \mathbb{P} \right\|}{\left\| \mathbb{P} \right\|} ,
```

with ``D\Phi`` the analytic [`tangent_map`](@ref).

For the implicit midpoint rule on a constant bracket this is at round-off; for the average
vector field method it is around ``10^{-5}``, and for explicit Euler it is of order one.

A [`MetriplecticFlow`](@ref) is rejected rather than measured, and the error says which of the
two reasons applies. In the four-argument form there is no ``\mathbb{P}`` to preserve; with a
Poisson half there is one, but the metric half breaks
``D\Phi \, \mathbb{P} \, D\Phi^T = \mathbb{P}`` *by construction*, so the number would measure
the dissipation rather than the method — which is worse than refusing, because it looks like
an answer.
"""
function poisson_defect(integ::Integrator, û::AbstractVector)
    P = poisson_matrix(_poisson_bracket(integ.flow), û)
    DΦ = tangent_map(integ, û)
    maximum(abs, DΦ * P * DΦ' - P) / maximum(abs, P)
end

"""
    _poisson_bracket(flow)

The bracket [`poisson_defect`](@ref) measures against, or an error naming why there is none.

Routed through the `bracket` accessor rather than `f.bracket`, so that a flow carrying no
Poisson half reports the accessor it is missing instead of a `FieldError` about a field the
[`AbstractFlow`](@ref) interface never asked it to have.
"""
_poisson_bracket(f::AbstractFlow) = bracket(f)

function _poisson_bracket(f::MetriplecticFlow)
    throw(ArgumentError(
        "poisson_defect measures how far the numerical map is from preserving 𝔓, and a " *
        "MetriplecticFlow is not a candidate for it: " *
        (f.bracket === nothing ?
         "this one carries no Poisson half at all, having been built with the " *
         "four-argument form" :
         "its metric half breaks the Poisson property by construction, so the result " *
         "would measure the dissipation and not the method") *
        ". Build the Poisson half on its own as a HamiltonianFlow to measure the method"))
end

@doc raw"""
    stability_limit(flow, û)

The explicit Runge-Kutta stability limit ``2\sqrt{2} / \rho`` with ``\rho`` the spectral
radius of the linearised flow.

``2\sqrt{2}`` is the **imaginary-axis** crossing of the classical fourth-order Runge-Kutta
stability region, so this is the right constant for a flow whose spectrum lies on that axis.
A [`HamiltonianFlow`](@ref) is such a flow: ``\mathbb{P}`` is antisymmetric, so
``\mathbb{P} H''`` is similar to a skew matrix and ``\rho`` is essentially the largest
imaginary part. ``\rho`` grows like ``h^{-3}`` through the third derivative, which is why an
explicit method needs so many more steps than an implicit one at the same resolution.

A [`MetriplecticFlow`](@ref) is **not** such a flow, and the number returned here is then an
estimate rather than the limit. The metric half contributes a spectrum with a negative real
part — that is what dissipation is — and the region's crossing on the negative real axis is
``2.7853``, not ``2\sqrt{2} = 2.8284``. For a spectrum spread through the left half-plane the
governing crossing is neither of the two, so read this as an order of magnitude on a
dissipative field and not as a threshold.
"""
stability_limit(f::AbstractFlow, û::AbstractVector) = 2 * sqrt(2) /
                                                      maximum(abs, eigvals(jacobian(f, û)))

@doc raw"""
    project_invariants!(û, space, invariants, targets; maxiter = 20, tol = 1e-14)

Project `û` onto the joint level set ``I_k(\hat{u}) = \mathrm{targets}[k]`` along the span
of the invariants' gradients,

```math
\hat{u} \leftarrow \tilde{u} + \sum_k \lambda_k \frac{\partial I_k}{\partial \hat{u}} ,
```

solving the small nonlinear system for ``\lambda`` by Newton's method.

Pass the mass among the invariants if it is to be kept: the correction direction of two
Hamiltonians is not mass-neutral, and projecting onto them alone loses the Casimir.
"""
function project_invariants!(û::AbstractVector, s::DiscreteSpace, invariants, targets;
        maxiter::Integer = 20, tol = 1e-14)
    k = length(invariants)
    G = hcat((gradient(I, s, û) for I in invariants)...)
    λ = zeros(eltype(û), k)
    ũ = copy(û)
    for _ in 1:maxiter
        û .= ũ .+ G * λ
        r = [hamiltonian(invariants[i], s, û) - targets[i] for i in 1:k]
        maximum(abs, r) < tol && break
        J = [dot(gradient(invariants[i], s, û), G[:, j]) for i in 1:k, j in 1:k]
        λ .-= J \ r
    end
    return û
end
