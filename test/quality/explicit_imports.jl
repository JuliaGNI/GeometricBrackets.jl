using ExplicitImports
using GeometricBrackets
using Test

# Each name in an ignore tuple carries its owner in a comment.
const NON_PUBLIC_QUALIFIED = (
    :BlasReal,    # LinearAlgebra
    :mightalias  # Base
)

test_explicit_imports(
    GeometricBrackets;
    # Implicit imports remain from CompactBasisFunctions, LinearAlgebra, QuadratureRules,
    # Random, SimpleSplines and SparseArrays.
    no_implicit_imports = false,
    all_qualified_accesses_are_public = (; ignore = NON_PUBLIC_QUALIFIED)
)

# GeometricBracketsMakieExt is skipped: its trigger package CairoMakie is not in test/Project.toml.
