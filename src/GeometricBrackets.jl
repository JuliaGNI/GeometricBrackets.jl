module GeometricBrackets

using CompactBasisFunctions
using LinearAlgebra
using QuadratureRules
using Random
using SimpleSplines
using SparseArrays

# The tensor a `PoissonTensor` wraps. `GridTensor` carries the grid, the stencil and the element
# type, and `stencil_indices` is the way to the stencil: `GridTensor`'s width is not public.
# Imported by name, never as `import MultiIndexArrays`, so that a qualified call cannot creep in.
using MultiIndexArrays: GridTensor, MultiIndexAxis, MultiIndexLazyArray, stencil_indices

# The nonlinear solver of the implicit methods. Imported by name: GeometricSolvers exports
# generic names, such as `init` and `solve!`, that would otherwise enter this namespace.
using GeometricSolvers: GeometricSolvers, Backtracking, Fallback, LUFactorization, Newton,
                        NonlinearMethod, NonlinearProblem, Options, SINGULAR, SUCCESS,
                        SolverStatus, Static

# Loaded for GeometricSolvers' Sparspak extension, which provides the sparse LU of the mixed
# formulation. See `Integrator`'s `formulation` keyword.
import Sparspak

# extended rather than defined here, so that the packages of the ecosystem share one
# generic function per accessor
import GeometricBase: basis, degree, integrate, invariants, nbasis, nodes, order, value
import LinearAlgebra: issymmetric, pinv
import SimpleSplines: basis_integrals, basis_values, derivative_matrix,
                      domainlength, evaluate, mass_factorization, mass_matrix,
                      mass_operator, mass_solve!, mixed_matrix,
                      ncells, quadrature_nodes, quadrature_weights,
                      stiffness_matrix, weighted_matrix,
                      pole, pole_triangle, pseudo_cartesian

export DiscreteSpace, SplineSpace, LagrangeSpace
export space
export basis, nbasis, degree, order, nodes, ncells, domainlength,
       mass_matrix, mass_factorization, inverse_mass_matrix,
       basis_values, basis_integrals, field,
       quadrature_nodes, quadrature_weights, project, project!, evaluate,
       derivative_matrix, stiffness_matrix, mixed_matrix, weighted_matrix,
       mass_operator, mass_solve!, nodal_derivative_matrix

include("spaces.jl")

export TensorSplineSpace, tensor_weighted_matrix, domainvolume

include("tensorspaces.jl")

export PolarSplineSpace, pole, pole_triangle, pseudo_cartesian

include("polarspaces.jl")

export PulledBack, measure, volume_element, metric, frame, jacobian_residual

include("pullback.jl")

export rref, exact_rank, kernel

include("exact.jl")

export DiscreteBracket, ConstantBracket, AffineBracket, GaugedBracket, MiuraBracket
export kernel_operator
export poisson_matrix, poisson_apply, poisson_apply!, poisson_tensor, isantisymmetric,
       jacobi_residual, structure_constant_residual

include("brackets.jl")

export MetricBracket, DoubleBracket, ProjectorBracket
export metric_matrix, metric_apply, metric_derivative, metric_directional, metric_operator,
       hamiltonian_field, project_orthogonal,
       issymmetric, ispositive_semidefinite, degeneracy_residual

include("metricbrackets.jl")

export CollisionBracket

include("collisionbrackets.jl")

export lie_poisson_matrix, lie_poisson_derivative,
       so3, se3, so_n, random_antisymmetric_c, sine_algebra, sine_coefficient,
       witt_truncation, poly_truncation, torus_truncation, graded_witt,
       closes_on, leak, galerkin_c

include("algebras.jl")

export TorusGrid, spectral_grid, finite_difference_grid, FD8_COEFFICIENTS
export ∂x, ∂y, sample, canonical_bracket

include("torus.jl")

export gardner_x, gardner_y, symmetric_x, symmetric_y
export gardner_2bracket, gardner_2bracket_density,
       gardner_4bracket, gardner_4bracket_density,
       symmetric_2bracket, symmetric_2bracket_density,
       symmetric_4bracket, symmetric_4bracket_density,
       weighted_2bracket, weighted_2bracket_density,
       weighted_4bracket, weighted_4bracket_density,
       lie_poisson_2bracket
export antisymmetry_residuals, plucker_residual

include("fourbrackets.jl")

export kulkarni_nomizu, metriplectic_bracket

include("metriplectic.jl")

export dirac_blocks, schur_complement, dirac_tensor, dirac_R, dirac_projector,
       dschur, reduced_bracket, jacobiator, project_jacobiator,
       restrict_c, is_antisymmetric_c, is_ideal, maximal_second_class

include("dirac.jl")

export shifted_legendre, lagrange_coefficients, dg_local_algebra, coarse_in_dg,
       assemble_dg_hierarchical

include("hierarchical.jl")

export DiscreteHamiltonian, hamiltonian, gradient, hessian
export MassCasimir, QuadraticHamiltonian

include("hamiltonians.jl")

export AbstractFlow, HamiltonianFlow, bracket, vectorfield, vectorfield!, jacobian

include("flows.jl")

export MetriplecticFlow, entropy, entropy_gradient, entropy_hessian

include("metriplecticflows.jl")

export IntegratorMethod, ExplicitEuler, RungeKutta4, ImplicitMidpoint,
       AverageVectorField, AverageVectorField3, AverageVectorField4,
       DiscreteGradient, Gonzalez, GonzalezMass,
       ProjectionMethod
export Integrator, integrate_step!, tangent_map, default_f_abstol
public laststep, isenergypreserving
public bracket_directional, hessian_directional, jacobian_directional, GaugedCasimir

include("integrators.jl")
include("mixed.jl")

export KdVSystem, kdv_bracket_1, kdv_bracket_2, kdv_miura_bracket,
       KdVHamiltonian1, KdVHamiltonian2, KdVHamiltonian3,
       MiuraSystem, MiuraHamiltonian, miura_map, miura_invert, miura_bracket,
       miura_casimir, miura_derivative, miura_moment_matrix, hill_lambda0,
       miura_lambda,
       soliton, two_soliton, solitons, cosine,
       three_solitons, five_solitons, miura_initial_v

include("equations/kdv.jl")

export BurgersSystem, burgers_bracket, BurgersHamiltonian, burgers_casimir

include("equations/burgers.jl")

export CamassaHolmSystem, camassa_holm_bracket_1, camassa_holm_bracket_2,
       CamassaHolmHamiltonian1, CamassaHolmHamiltonian2, HelmholtzMap,
       velocity, momentum, peakon

include("equations/camassaholm.jl")

export vlasov_galerkin_tensor, vlasov_weighted_poisson_matrix,
       velocity_parity_projectors, parity_vlasov_blocks,
       parity_vlasov_bracket, dlra_parity_vlasov_bracket,
       canonical_vlasov_bracket, clebsch_vlasov_tensor,
       clebsch_vlasov_map, clebsch_pushforward_matrix,
       un_hermitian_basis, un_structure_constants,
       weyl_vlasov_matrix, spectral_pushforward_bracket,
       vlasov_moment_flat_bracket, vlasov_moment_direct_bracket

include("equations/vlasov.jl")

export invariants, invariant_names, integrate, Trajectory, deviation,
       drift, absolute_drift, growth, poisson_defect, entropy_production
export energyplot, stateplot, sweepplot, convergenceplot,
       INTEGRATOR_COLORS, FLOW_STYLES, ERROR_FLOOR

include("diagnostics.jl")

export PoissonTensor, PoissonOperator

include("poisson_tensors.jl")

export Arakawa

include("arakawa.jl")
include("bracket_operators.jl")

end
