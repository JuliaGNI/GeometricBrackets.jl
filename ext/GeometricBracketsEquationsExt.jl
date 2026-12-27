module GeometricBracketsEquationsExt

using GeometricBrackets:
                         Arakawa, ConstantBracket, DiscreteBracket, DiscreteHamiltonian,
                         DoubleBracket,
                         GaugedCasimir, HamiltonianFlow, KdVHamiltonian3, MetricBracket,
                         MetriplecticFlow, MiuraBracket, PoissonTensor, ProjectorBracket,
                         bracket_directional, entropy, entropy_gradient, entropy_hessian,
                         gradient, hamiltonian, hessian, jacobian, metric_apply,
                         metric_directional,
                         poisson_apply, poisson_apply!, vectorfield
using GeometricEquations:
                          GeometricEquations, MetriplecticODEProblem, NullInvariants,
                          NullParameters,
                          NullPeriodicity, OptionalInvariants, OptionalParameters,
                          PoissonODEProblem
using LinearAlgebra: mul!

struct _DefaultVBar end
const _DEFAULT_VBAR = _DefaultVBar()

_is_constant_bracket(::ConstantBracket) = true
_is_constant_bracket(::DiscreteBracket) = false

_is_constant_metric(::DoubleBracket{<:Any, <:Any, <:AbstractVector}) = true
_is_constant_metric(::ProjectorBracket{<:Any, <:Any, <:AbstractVector}) = true
_is_constant_metric(::MetricBracket) = false

_has_hessian(::DiscreteHamiltonian) = true
_has_hessian(::KdVHamiltonian3) = false
_has_hessian(::GaugedCasimir) = false

function _root_parent(x::AbstractArray)
    p = parent(x)
    return p === x ? x : _root_parent(p)
end

function _might_alias(a::AbstractArray, b::AbstractArray)
    Base.mightalias(a, b) || Base.mightalias(_root_parent(a), _root_parent(b))
end

function _extract_initial_q(ics::Tuple{NamedTuple})
    nt = ics[1]
    haskey(nt, :q) || throw(ArgumentError(
        "initial conditions NamedTuple must contain key :q, got keys $(keys(nt))"))
    return nt.q
end

_extract_initial_q(ics::Tuple{AbstractArray}) = ics[1]

function _extract_initial_q(ics::Tuple)
    got = length(ics) == 1 ? "argument of type $(typeof(ics[1]))" :
          "$(length(ics)) argument(s)"
    throw(ArgumentError(
        "expected a single initial condition (AbstractVector, StateVariable, or " *
        "NamedTuple with :q), got $got"))
end

function _validate_initial_state(flow, ics::Tuple)
    q₀ = _extract_initial_q(ics)
    n = length(flow)
    if !(q₀ isa AbstractVector)
        detail = q₀ isa AbstractArray ? " of size $(size(q₀))" : ""
        throw(DimensionMismatch(
            "initial state q₀ must be a vector of length $n, got $(typeof(q₀))$detail"))
    end
    Base.require_one_based_indexing(q₀)
    length(q₀) == n || throw(DimensionMismatch(
        "initial state q₀ has length $(length(q₀)), expected $n"))
    return nothing
end

function _poisson_callback(b::DiscreteBracket)
    function (out, t, q, g, params)
        if _might_alias(out, q) || _might_alias(out, g)
            out .= poisson_apply(b, q, g)
        else
            poisson_apply!(out, b, q, g)
        end
        return out
    end
end

function _metric_callback(m::MetricBracket)
    function (out, t, q, g, params)
        out .= metric_apply(m, q, g)
        return out
    end
end

_hamiltonian_callback(flow) = (t, q, params) -> hamiltonian(flow, q)
_entropy_callback(flow::MetriplecticFlow) = (t, q, params) -> -entropy(flow, q)

function _grad_H_callback(flow)
    function (g, t, q, params)
        g .= gradient(flow, q)
        return g
    end
end

function _grad_S_callback(flow::MetriplecticFlow)
    function (g, t, q, params)
        g .= .-entropy_gradient(flow, q)
        return g
    end
end

function _vectorfield_callback(flow)
    function (v, t, q, params)
        v .= vectorfield(flow, q)
        return v
    end
end

function _hessian_H_callback(flow)
    function (H, t, q, params)
        H .= hessian(flow, q)
        return H
    end
end

function _hessian_S_callback(flow::MetriplecticFlow)
    function (S, t, q, params)
        S .= .-entropy_hessian(flow, q)
        return S
    end
end

function _directional_callback(dir_fn::F, op) where {F}
    function (out, t, q, g, dq, params)
        D = dir_fn(op, q, g)
        if _might_alias(out, dq)
            out .= D * dq
        else
            mul!(out, D, dq)
        end
        return out
    end
end

function _zero_directional_callback()
    function (out, t, q, g, dq, params)
        fill!(out, zero(eltype(out)))
        return out
    end
end

function _poisson_directional_callback(::Union{ConstantBracket, MiuraBracket})
    _zero_directional_callback()
end

function _poisson_directional_callback(b::Union{Arakawa, PoissonTensor})
    function (out, t, q, g, dq, params)
        if _might_alias(out, dq) || _might_alias(out, g)
            out .= poisson_apply(b, dq, g)
        else
            poisson_apply!(out, b, dq, g)
        end
        return out
    end
end

function _poisson_directional_callback(b::DiscreteBracket)
    _directional_callback(bracket_directional, b)
end

function _metric_directional_callback(
        ::Union{DoubleBracket{<:Any, <:Any, <:AbstractVector},
        ProjectorBracket{<:Any, <:Any, <:AbstractVector}})
    _zero_directional_callback()
end

function _metric_directional_callback(m::MetricBracket)
    _directional_callback(metric_directional, m)
end

_resolve_vbar(v̄, v_cb) = v̄ isa _DefaultVBar ? v_cb : v̄

function _jacobian_callback(flow)
    function (J, t, q, params)
        J .= jacobian(flow, q)
        return J
    end
end

function _merge_hamiltonian_invariant(flow::MetriplecticFlow, ::NullInvariants)
    (H = _hamiltonian_callback(flow),)
end

function _merge_hamiltonian_invariant(flow::MetriplecticFlow, invs::NamedTuple)
    merge((H = _hamiltonian_callback(flow),), invs)
end

"""
    PoissonODEProblem(flow::HamiltonianFlow, timespan, timestep, ics...;
                      invariants = NullInvariants(),
                      parameters = NullParameters(),
                      periodicity = NullPeriodicity(),
                      v̄ = ...)

Construct a `GeometricEquations.PoissonODEProblem` from a `HamiltonianFlow`, wiring the
bracket action, Hamiltonian, gradient, vector field, and analytic derivative hooks
(`hessian`, `poisson_directional`, `jacobian`).

`isconstantbracket` is `true` only when `flow.bracket` is a `ConstantBracket`. When
`flow.hamiltonian` does not implement `hessian` (`KdVHamiltonian3`, `GaugedCasimir`),
`hessian` and `jacobian` are set to `nothing`.
"""
function GeometricEquations.PoissonODEProblem(
        flow::HamiltonianFlow, timespan, timestep, ics...;
        v̄ = _DEFAULT_VBAR,
        invariants::OptionalInvariants = NullInvariants(),
        parameters::OptionalParameters = NullParameters(),
        periodicity = NullPeriodicity())
    _validate_initial_state(flow, ics)
    has_H_hess = _has_hessian(flow.hamiltonian)
    v_cb = _vectorfield_callback(flow)
    _v̄ = _resolve_vbar(v̄, v_cb)
    return PoissonODEProblem(
        _poisson_callback(flow.bracket),
        _hamiltonian_callback(flow),
        timespan, timestep, ics...;
        ∇H = _grad_H_callback(flow),
        v = v_cb,
        v̄ = _v̄,
        hessian = has_H_hess ? _hessian_H_callback(flow) : nothing,
        poisson_directional = _poisson_directional_callback(flow.bracket),
        jacobian = has_H_hess ? _jacobian_callback(flow) : nothing,
        constant_bracket = _is_constant_bracket(flow.bracket),
        invariants,
        parameters,
        periodicity
    )
end

"""
    MetriplecticODEProblem(flow::MetriplecticFlow, timespan, timestep, ics...;
                           invariants = NullInvariants(),
                           parameters = NullParameters(),
                           periodicity = NullPeriodicity(),
                           v̄ = ...)

Construct a `GeometricEquations.MetriplecticODEProblem` from a `MetriplecticFlow`.

`GeometricBrackets` uses the decreasing-entropy convention `P∇H - G∇S`, while
`GeometricEquations` uses Morrison's convention `P∇H + G∇S`. This constructor negates
`entropy`, `∇S`, and `hessian_S` and leaves `metric` and `metric_directional` un-negated,
preserving positive semi-definiteness of `G` and exact vector-field and Jacobian parity.

When `flow.bracket === nothing`, the two-argument purely dissipative constructor is used
and `flow.hamiltonian` is merged into `invariants` under key `:H` (with any user-supplied
`:H` invariant taking precedence). `isconstantbracket` is `true` only for a coupled
`ConstantBracket`, and `isconstantmetric` is `true` only for a `DoubleBracket` or
`ProjectorBracket` with a vector generating field `h::AbstractVector`.
"""
function GeometricEquations.MetriplecticODEProblem(
        flow::MetriplecticFlow, timespan, timestep, ics...;
        v̄ = _DEFAULT_VBAR,
        invariants::OptionalInvariants = NullInvariants(),
        parameters::OptionalParameters = NullParameters(),
        periodicity = NullPeriodicity())
    _validate_initial_state(flow, ics)
    has_S_hess = _has_hessian(flow.entropy)
    v_cb = _vectorfield_callback(flow)
    _v̄ = _resolve_vbar(v̄, v_cb)
    const_G = _is_constant_metric(flow.metric)
    metric_cb = _metric_callback(flow.metric)
    entropy_cb = _entropy_callback(flow)
    ∇S_cb = _grad_S_callback(flow)
    hess_S_cb = has_S_hess ? _hessian_S_callback(flow) : nothing
    mdir_cb = _metric_directional_callback(flow.metric)

    if flow.bracket === nothing
        return MetriplecticODEProblem(
            metric_cb,
            entropy_cb,
            timespan, timestep, ics...;
            ∇S = ∇S_cb,
            v = v_cb,
            v̄ = _v̄,
            hessian_S = hess_S_cb,
            metric_directional = mdir_cb,
            jacobian = has_S_hess ? _jacobian_callback(flow) : nothing,
            constant_metric = const_G,
            invariants = _merge_hamiltonian_invariant(flow, invariants),
            parameters,
            periodicity
        )
    end

    has_H_hess = _has_hessian(flow.hamiltonian)
    return MetriplecticODEProblem(
        _poisson_callback(flow.bracket),
        metric_cb,
        _hamiltonian_callback(flow),
        entropy_cb,
        timespan, timestep, ics...;
        ∇H = _grad_H_callback(flow),
        ∇S = ∇S_cb,
        v = v_cb,
        v̄ = _v̄,
        hessian_H = has_H_hess ? _hessian_H_callback(flow) : nothing,
        hessian_S = hess_S_cb,
        poisson_directional = _poisson_directional_callback(flow.bracket),
        metric_directional = mdir_cb,
        jacobian = (has_H_hess && has_S_hess) ? _jacobian_callback(flow) : nothing,
        constant_bracket = _is_constant_bracket(flow.bracket),
        constant_metric = const_G,
        invariants,
        parameters,
        periodicity
    )
end

end
