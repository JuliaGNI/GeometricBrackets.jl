using SafeTestsets

const GROUPS = isempty(ARGS) ? ["core", "slow"] : ARGS

if "core" in GROUPS
    @safetestset "Aqua" include("quality/aqua.jl")
    @safetestset "ExplicitImports" include("quality/explicit_imports.jl")
    @safetestset "Exact integration" include("exact.jl")
    @safetestset "Discrete spaces" include("spaces.jl")
    @safetestset "Tensor-product spaces" include("tensorspaces.jl")
    @safetestset "Polar spaces" include("polarspaces.jl")
    @safetestset "Pullback" include("pullback.jl")
    @safetestset "Brackets" include("brackets.jl")
    @safetestset "Poisson tensors" include("poisson_tensors.jl")
    @safetestset "Arakawa" include("arakawa.jl")
    @safetestset "Metric brackets" include("metricbrackets.jl")
    @safetestset "Collision brackets" include("collisionbrackets.jl")
    @safetestset "Lie algebras" include("algebras.jl")
    @safetestset "Torus" include("torus.jl")
    @safetestset "Four-brackets" include("fourbrackets.jl")
    @safetestset "Metriplectic" include("metriplectic.jl")
    @safetestset "Dirac" include("dirac.jl")
    @safetestset "Hamiltonians" include("hamiltonians.jl")
    @safetestset "Flows" include("flows.jl")
    @safetestset "Metriplectic flows" include("metriplecticflows.jl")
    @safetestset "KdV" include("equations/kdv.jl")
    @safetestset "Miura" include("integration/miura.jl")
    @safetestset "GeometricEquations extension" include("integration/equations_ext.jl")
    @safetestset "Burgers" include("equations/burgers.jl")
    @safetestset "Camassa-Holm" include("equations/camassaholm.jl")
    @safetestset "Vlasov" include("equations/vlasov.jl")
    @safetestset "Diagnostics" include("diagnostics.jl")
end
if "slow" in GROUPS
    @safetestset "Integrators" include("integrators.jl")
end
if "doctests" in GROUPS
    @safetestset "Doctests" include("quality/doctests.jl")
end
