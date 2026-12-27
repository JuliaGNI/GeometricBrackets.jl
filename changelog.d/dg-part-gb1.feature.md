- **Add the `GeometricBracketsEquationsExt` weak-dependency extension for `GeometricEquations`.**
  Loading `GeometricEquations` extends `PoissonODEProblem(flow::HamiltonianFlow, ...)` and
  `MetriplecticODEProblem(flow::MetriplecticFlow, ...)` with analytic derivative hooks (`∇H`,
  `∇S`, `v`, `hessian`, `hessian_H`, `hessian_S`, `poisson_directional`, `metric_directional`,
  `jacobian`), Morrison sign conversion (`-entropy`, `-∇S`, `-hessian_S` with un-negated
  `metric` and `metric_directional`), purely dissipative two-argument dispatch with `:H` merged
  into `invariants` when `flow.bracket === nothing`, alias-safe callbacks, and upfront
  initial-state dimension validation, while keeping `GeometricEquations` out of `[deps]`.
- **Declare `bracket_directional` and `GaugedCasimir` `public` (not exported).**
  Package extensions and downstream callers can reference them explicitly without expanding
  `GeometricBrackets`'s exports.
