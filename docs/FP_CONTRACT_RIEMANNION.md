# Floating-point contract for Riemannion

Riemannion math version 1 operates on resident dense 2D F32 LoRA pairs
`(A, B)`, with shapes `[r, in]` and `[out, r]`. Both factors must have
full rank and the DAZ-effective adapter scale must be finite and positive.
The LoRA VJP already includes that scale.

All operations follow the [Exact F32 contract](FP_CONTRACT.md). A matrix
product starts at positive zero and uses increasing-K explicit FMA.
Elementwise addition, subtraction, multiplication, and division round
separately. Reductions use the fixed row-major tree. Validate finiteness
before numeric comparisons and zero shortcuts.

## Coordinates and QR

QR of `B` gives `U L` and QR of `A^T` gives `V R`. Solve
`L^T H = gA` and `R^T J^T = gB^T` independently. Set
`K = J - U (U^T J)`. For a product `F E`, project with
`H = (U^T F) E`, `J = F (E V)`, and the same expression for `K`.

Use two-pass modified Gram–Schmidt, in ascending column order with no
pivoting. Each pass visits ascending earlier nonzero columns and adds
the projection coefficient to its triangular entry, initially positive
zero. For a column `v`, let `a = max(abs(DAZ(v)))`. A nonzero column
uses `w = v / a`, `s = sqrt(tree_sum(w * w))`, norm `a * s`, and
normalized column `w / s`. Require a positive residual norm strictly
greater than `2^-12` times the original norm. Only compression QR may
skip a failed finite pivot, retaining prior triangular coefficients and
inserting a positive-zero basis column and diagonal. In either
triangular solve, subtract separately rounded products in ascending
known-index order and divide once. Transposed systems visit rows in
ascending order and upper systems visit rows in descending order.

## Momentum and retraction

After accumulation divides the gradients, optional global tangent
clipping computes `grad_norm([H0, K0, H1, K1, ...])` once. When the norm
exceeds the positive normal limit `c`, multiply all coordinates by
`c / norm`. Update each coordinate with `0x3f666666 * m + grad`.
The initial momentum is positive zero and there is no bias correction.

Compress the momentum by taking QR of `[U, K_M]` and `[H_M^T, V]`.
Let `C = R_F R_E^T` and `h = max(abs(DAZ(C)))`. If `h` vanishes, the
direction is positive zero. Otherwise set `W = C / h` and
`X = W / sqrt(tree_sum(W * W))`. Perform exactly five iterations without epsilon or early stop using
`X = (1.5 * X) - (0.5 * ((X X^T) X))`. Project the product
`(Q_F X) Q_E^T` into the original tangent coordinates `(H_D, K_D)`.

Apply decay once with `d = 1 - (eta * wd)` and require `d > 0`.
For DAZ-zero `eta` or an all-DAZ-zero direction, carry the factors
unchanged when `d == 1`, otherwise scale `B` by `d`. In the general
case form `F = [B, U, K_D]` and
`E = [d * A; (-eta) * H_D; (-eta) * V^T]`. Set `B' = F (E V)`,
`C = U^T B'`, and `H_Y = (U^T F) E`. Compute `A'` by QR of `C`
followed by upper substitution against `Q_C^T H_Y`.

Validate the retracted factors by the same pivot rule and project the
direction `[U, K_D] [H_D; V^T]` onto their bases for stored momentum.
When the update carries the factors unchanged, store the original
direction coordinates. Evaluate and validate candidates before
committing factors, momentum, counters, and optional EMA. Failed steps
preserve their previous bits.

CPU and GPU projections, all five Newton–Schulz cores, updated factors
and momentum compare at 0 ULP. Forked and resumed states compare with
the same learning-rate, accumulation, and dropout schedules at 0 ULP.
The centered retraction slope fixture uses step size `2^-10` and
absolute tolerance `2^-10 * max(1, abs(slope))`.

## Phase B and training auto-probe

The logical persistent optimizer footprint is `8*n` bytes for factors
and momentum. Candidate staging reserves another `8*n`, and global
clipping retains up to `4*n` bytes of tangent coordinates. Pair-local
work is charged by the largest pair. The admission estimate also bills
allocator page tails explicitly. This keeps the logical state size
independent from Metal's minimum allocation size for individual factors,
QR columns and rank cores. Auto-probe materializes the momentum before
the static baseline. The measured forward/backward calibration scales the
activation and logit estimate. Fresh and cached admission add the gradient,
accumulation, optimizer, and enabled EMA reserves and their allocation page
tails separately.
