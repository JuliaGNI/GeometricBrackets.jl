```@meta
CurrentModule = GeometricBrackets
```

# Discrete commutators

The direct discretisation of [Discrete Lie-Poisson brackets](@ref) is a Poisson bracket if and
only if the discrete commutator is a Lie bracket. The continuous finite elements measured there
do not meet that condition. For discontinuous elements the commutator splits into a part inside
the cells and a part at the faces between them, and the two parts can be tested separately.

This page does so for linear elements on a periodic mesh. The interior part satisfies the Jacobi
identity, and its sum with a central flux does not. A second example couples the cells in
another way: it satisfies the identity, and it is not consistent at every node.

## The interior term and the central flux

The mesh has ``N`` cells of width 1. Each cell carries two basis functions, ``\varphi_L`` and
``\varphi_R``, which are linear in the cell, zero outside it, and one at the left and at the
right node respectively. The commutator is ``[u, v] = u v' - v u'``, and its discretisation is
given by the tensor ``T_{mpq}``, which is linear in the test function ``w = \varphi_m`` and
antisymmetric in ``u = \varphi_p`` and ``v = \varphi_q``.

**The interior term** is ``\int w \, (u v' - v u') \, dx`` over each cell. For linear ``u`` and
``v`` the integrand ``u v' - v u'`` is constant in the cell, and
``\varphi_L \varphi_R' - \varphi_R \varphi_L' = \varphi_L + \varphi_R = 1``. Therefore
``T_{mLR} = \int \varphi_m \, dx = \tfrac12`` for both nodes ``m`` of the cell.

**The central flux** accounts for the jumps, which the interior term does not see. At a face let
``v^-`` and ``v^+`` be the values from the left and from the right cell, and let
``\{v\} = \tfrac12 (v^- + v^+)``. The flux term is

```math
\{w\} \{u\} (v^+ - v^-) - \{w\} \{v\} (u^+ - u^-) ,
```

summed over the faces. Only the two nodes at the face contribute to it.

The mass matrix is block diagonal. The exact one has the block
``\tfrac16 \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}`` in each cell. The lumped one uses the
nodes as quadrature points and is ``\tfrac12`` times the identity. The tensor ``T`` is the same
for both, because the nodal quadrature integrates ``\varphi_m`` exactly.

```@example commutators
using GeometricBrackets, LinearAlgebra

const R = Rational{BigInt}

node(c, i, N) = 2 * mod(c, N) + i       # cell c = 0, …, N - 1; i = 1 left node, i = 2 right node
antisymmetrise(T) = T - permutedims(T, (1, 3, 2))

function interior_term(N)               # T[m, p, q], integrated over the cells
    T = zeros(R, 2N, 2N, 2N)
    for c in 0:(N - 1), m in 1:2
        T[node(c, m, N), node(c, 1, N), node(c, 2, N)] = 1 // 2
    end
    return antisymmetrise(T)
end

function central_flux(N)                # {w} {u} (v⁺ - v⁻), summed over the faces
    T = zeros(R, 2N, 2N, 2N)
    for c in 0:(N - 1)
        minus, plus = node(c, 2, N), node(c + 1, 1, N)
        for m in (minus, plus), p in (minus, plus)
            T[m, p, plus] += 1 // 4
            T[m, p, minus] -= 1 // 4
        end
    end
    return antisymmetrise(T)
end

mass(block, N) = kron(Matrix{R}(I, N, N), block)
const exact = R[1//3 1//6; 1//6 1//3]
const lumped = R[1//2 0; 0 1//2]

jacobi(M, T) = structure_constant_residual(galerkin_c(inv(M), T))
nothing # hide
```

## Which term violates the Jacobi identity

[`galerkin_c`](@ref) turns ``T`` and the inverse mass matrix into the constants ``c_{ij}^m``, and
[`structure_constant_residual`](@ref) returns the largest violation of the Jacobi identity,
divided by the largest term that enters it. The arithmetic is rational, so a zero is exact.

```@example commutators
for N in (4, 8), (name, block) in (("exact ", exact), ("lumped", lumped))
    M, D, F = mass(block, N), interior_term(N), central_flux(N)
    residuals = (interior = jacobi(M, D), flux = jacobi(M, F), sum = jacobi(M, D + F))
    println("N = $N, $name mass matrix: ", residuals)
end
```

**The interior term alone satisfies the identity**, with both mass matrices. It couples only the
two nodes of one cell, and so does the mass matrix. The commutator is then a separate bracket on
a two-dimensional space for each cell, and every antisymmetric bracket on a two-dimensional
space satisfies the Jacobi identity: the left-hand side of the identity is alternating in three
arguments.

**The sum violates it**, with the residual ``3/4`` for the exact and ``1`` for the lumped mass
matrix. The values on 4 and on 8 cells are equal. The size of a nonzero residual depends on the
basis in which the constants are written; whether it is zero does not.

**The flux alone violates the identity with the exact mass matrix and satisfies it with the
lumped one.** The flux couples the two nodes at a face. The lumped mass matrix is a multiple of
the identity and adds no coupling, so the argument of the interior term applies to each face.
The exact mass matrix couples the two nodes of a cell, and through them one face to the next;
the residual is ``1/2``. With the lumped mass matrix it is therefore only the sum of the two terms
that fails, not either of them.

That failure can be followed by hand. With the lumped mass matrix, the commutator of two
neighbouring nodal functions is their sum, ``[e_1, e_2] = e_1 + e_2``, both for the two nodes of
a cell and for the two nodes at a face, in the order from left to right. All other
commutators of nodal functions vanish. For three consecutive nodes this gives

```math
[[e_1, e_2], e_3] + [[e_2, e_3], e_1] + [[e_3, e_1], e_2]
  = (e_2 + e_3) - (e_1 + e_2) + 0 = e_3 - e_1 \neq 0 .
```

## A coupled bracket that satisfies the identity

The cells can also be coupled so that the identity holds. Let ``u_L`` and ``u_R`` be the values
of ``u`` at the left and at the right node of a cell, let ``R^+`` be the right node of the next
cell, and define in each cell

```math
[u, v]_L = u_L \, Sv - v_L \, Su , \qquad [u, v]_R = 0 , \qquad
Sv = \alpha v_R + \beta v_{R^+} .
```

For ``\beta \neq 0`` the bracket couples each cell to the next one.

**It is a Lie bracket for all ``\alpha`` and ``\beta``.** ``S`` reads only right nodes, where the
bracket vanishes, so ``S[u, v] = 0`` and
``[[u, v], w]_L = [u, v]_L \, Sw = u_L \, Sv \, Sw - v_L \, Su \, Sw``. The sum over the cyclic
permutations of ``u, v, w`` is zero, because each product occurs once with each sign.

In the code, `g[r, p, q]` holds the constants of this commutator in the nodal basis,
``[\varphi_p, \varphi_q] = \sum_r g^r_{pq} \varphi_r``. The tensor that [`galerkin_c`](@ref) takes
is ``T_{mpq} = \sum_r M_{mr} \, g^r_{pq}``, and its result satisfies the Jacobi identity if and
only if ``g`` does. The example prints the residual and three further values:

  - `coupling` is the number of nonzero constants whose three indices do not lie in one cell;
  - `left` and `right` are the nodal values of ``[1, x]`` in the first cell.

```@example commutators
function coupled_bracket(α, β, N)       # g[r, p, q], the constants of [u, v]
    g = zeros(R, 2N, 2N, 2N)
    for c in 0:(N - 1)
        left = node(c, 1, N)
        g[left, left, node(c, 2, N)] += α
        g[left, left, node(c + 1, 2, N)] += β
    end
    return antisymmetrise(g)
end

cell(k) = div(k - 1, 2)
couples(I) = !allequal(cell.(Tuple(I)))

N = 4
M = mass(lumped, N)
x = [c + i - 1 for c in 0:(N - 1) for i in 1:2]     # the function x at the nodes

for (α, β) in ((0, 1), (1, 1 // 2), (3 // 5, 7 // 10))
    g = coupled_bracket(α, β, N)
    T = reshape(M * reshape(g, 2N, :), 2N, 2N, 2N)
    one_x = [sum(g[r, :, :] * x) for r in 1:2N]     # the nodal values of [1, x]
    values = (residual = jacobi(M, T),
        coupling = count(I -> !iszero(g[I]) && couples(I), CartesianIndices(g)),
        left = one_x[1], right = one_x[2])
    println("α = $α, β = $β: ", values)
end
```

The residual is zero for the three pairs, as the proof says. Each of the 4 cells contributes the
constant ``\beta`` and its antisymmetric counterpart, which gives the 8 constants that couple
two cells.

### The price is consistency

The exact commutator of ``1`` and ``x`` is ``[1, x] = 1``. For the discrete one take the cell
whose left node is at ``x = c``. The right node is at ``c + 1`` and the next right node at
``c + 2``, so that

```math
[1, x]_L = \alpha (c + 1) + \beta (c + 2) - c \, (\alpha + \beta) = \alpha + 2 \beta ,
\qquad [1, x]_R = 0 .
```

This holds away from the last cell. The function ``x`` is not periodic, and in the last cell
``R^+`` is the right node of the first one, where ``x = 1`` instead of ``N + 1``.

The mean of ``[1, x]`` over a cell is ``\tfrac12 (\alpha + 2 \beta)``, which is 1 only for
``\alpha + 2 \beta = 2``. The three pairs of the example satisfy this condition, and so the
example prints 2 at the left and 0 at the right node. The value at the right node is 0 for every
``\alpha`` and ``\beta``, so no choice of the two gives 1 at both nodes.

## What the examples show, and what they do not

  - For linear elements, the interior term satisfies the Jacobi identity, and its sum with the
    central flux does not, on 4 and on 8 cells and with either mass matrix. Other fluxes
    and other elements are not tested here.
  - The family with ``\alpha`` and ``\beta`` is one example of a coupling that satisfies the
    identity. It does not reproduce ``[1, x]`` at the nodes. This settles nothing about other
    couplings: whether one of them satisfies the identity and is consistent is left open.
  - The condition ``\alpha + 2 \beta = 2`` concerns the one pair ``1`` and ``x``. It is no proof
    that the bracket converges to the continuum commutator.
