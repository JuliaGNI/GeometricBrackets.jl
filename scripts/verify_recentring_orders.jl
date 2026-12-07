# How the uncentred diffusion tensor `M₂ - m₀ β̄ ⊗ β̄` loses its digits, over summation orders.
#
# The testset "RECENTRING is a correctness requirement, not a refinement" in
# `test/collisionbrackets.jl` compares the centred `𝔻ₛ` with the uncentred one on
# φ = 3x₁ + ε g(x), for ε = 1e-5, 1e-7, 1e-9, 1e-11. With β = ∇φ^⊥, the component β₂ ≈ 3, so
# `M₂ = Σ c β₂²` and `m₀ β̄₂²` are both ≈ 9 m₀, and their difference `Σ₂₂ ~ ε²` is what the
# uncentred form has to recover.
#
# At ε ≤ 1e-9 the true `Σ₂₂` is far below one ulp of 9 m₀. The two rounded sums then land
# on different floats -- `Σ₂₂` is pure rounding residue, and the relative error `er` of `𝔻ₛ`
# is large -- or on the same float, and `Σ₂₂ = 0`. The second outcome loses the whole term, and
# `er` equals the relative size of `Σ₂₂` in `𝔻ₛ`, 0.2108 here. Which outcome occurs depends on
# the summation order: of `dot`, which OpenBLAS chooses per CPU, and of the package's own sums
# that form its inputs, which `--check-bounds` changes.
#
# This script varies the order of `dot` alone. It sums in the natural order, the reversed order
# and 198 random orders, and prints per spread how often `M₂ - m₀ β̄₂² == 0` and the range of
# `er`. Then it checks over all orders the assertions of the testset, and assertions of
# monotone growth, `issorted(er)`, `er[end] / er[1] > 1e6` and `er[end] > 1e3`, which the
# second outcome breaks.
#
# Run: julia --project=scripts --startup-file=no scripts/verify_recentring_orders.jl
# It needs only the package and SimpleSplines, so `--project=.` runs it as well.

using GeometricBrackets, LinearAlgebra, Random
using SimpleSplines: UniformMesh, Free

# the helpers of the test file, lines `Q2def` to `tensor_error`, read from the file itself so
# that this script measures the same reference and the same error norm
let lines = readlines(joinpath(@__DIR__, "..", "test", "collisionbrackets.jl"))
    from = findfirst(startswith("Q2def(z)"), lines)
    to = findfirst(startswith("function difference_derivative"), lines) - 1
    include_string(Main, join(lines[from:to], "\n"))
end

s = TensorSplineSpace(ntuple(_ -> UniformMesh(4, 1.0), 2), 3, Free())
û = zeros(nbasis(s))
εs = (1e-5, 1e-7, 1e-9, 1e-11)
bs = [CollisionBracket(s, project(s, p -> 3p[1] + ε * (sin(4p[1]) * cos(3p[2]) + p[2]^2)))
      for ε in εs]
refs = [double_sum_diffusion(b, û) for b in bs]
ec = [tensor_error(GeometricBrackets._diffusion_tensor(b, û), r)
      for (b, r) in zip(bs, refs)]

# `uncentred_diffusion` of the test file, with the sums taken in the order `perm`
function uncentred_in_order(b, ref, perm)
    st = GeometricBrackets._collision_state(b, û)
    smp = bracket_samples(b, û)
    β = (-smp.∇φ[2][perm], smp.∇φ[1][perm])
    c, m₀, γ = st.c[perm], st.m₀, st.γ
    β̄ = ntuple(k -> dot(c, β[k]) / m₀, 2)
    Σ = [dot(c, β[k] .* β[l]) - m₀ * β̄[k] * β̄[l] for k in 1:2, l in 1:2]
    𝔻 = [@.(m₀ * γ[k] * γ[l] + Σ[k, l]) for k in 1:2, l in 1:2]
    (er = tensor_error(𝔻, ref), Σ₂₂ = Σ[2, 2])
end

Nq = length(refs[1][1, 1])
rng = Xoshiro(1)
perms = [collect(1:Nq), reverse(1:Nq), (randperm(rng, Nq) for _ in 1:198)...]
R = [uncentred_in_order(bs[i], refs[i], p) for p in perms, i in eachindex(εs)]
E = getfield.(R, :er)

println("VERSION = ", VERSION, ", check_bounds = ", Base.JLOptions().check_bounds,
    ", Nq = ", Nq, ", orders = ", length(perms))
println("ec = ", ec)
for (i, ε) in enumerate(εs)
    println("ε = ", ε, ": Σ₂₂ == 0 in ", count(r -> iszero(r.Σ₂₂), R[:, i]),
        ", er ∈ [", minimum(E[:, i]), ", ", maximum(E[:, i]), "]")
end

monotone(e) = issorted(e) && e[1] > 1e3 * ec[1] && e[end] / e[1] > 1e6 && e[end] > 1e3
asserted(e) = e[1] > 1e3 * ec[1] && e[2] > 10 * e[1] && minimum(e[3:end]) > 0.1
println("assertions of monotone growth fail in ",
    count(i -> !monotone(E[i, :]), axes(E, 1)), " orders")
println("the assertions of the testset fail in ",
    count(i -> !asserted(E[i, :]), axes(E, 1)), " orders")
println("margins: min er[1]/ec[1] = ", minimum(E[:, 1]) / ec[1],
    ", min er[2]/er[1] = ", minimum(E[:, 2] ./ E[:, 1]),
    ", min er[3:end] = ", minimum(E[:, 3:end]))

# the assertions of the testset must hold in every order. Whether some order reaches the zero
# outcome depends on the CPU and on `--check-bounds`, so its absence is reported, not failed.
all(i -> monotone(E[i, :]), axes(E, 1)) &&
    println("no order gave Σ₂₂ = 0: this run does not exercise the second outcome")
exit(all(i -> asserted(E[i, :]), axes(E, 1)) ? 0 : 1)
