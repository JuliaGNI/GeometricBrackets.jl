- **`miura_invert` catches only `LinearAlgebra.SingularException` and
  `LinearAlgebra.LAPACKException` during its Newton solve and rethrows every other exception.**
  Previously, a bare `catch` turned unexpected failures such as `MethodError` or
  `InterruptException` into a silent `nothing` return value (K11).
