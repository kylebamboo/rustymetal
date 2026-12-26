# DeepSeek V4.1 text decoder

The Slice 1 decoder uses existing Exact graph operations. CPU and Metal agree bit for bit
(`0 ULP`). Positions and the visible attention set depend on the absolute token position.
Each of the 40 layers processes every token, including during last-logit-only prefill.

## Attention and compression

Each layer owns a single RMS-normalized K/V projection shared across query heads.
Queries use the low-rank query projection with RMSNorm between its two weights.
Apply NeoX RoPE to trailing channels of queries and keys. Uncompressed layers use plain
RoPE. Compressed layers use the alternate base and unit-amplitude YaRN. The weighted
value is inverse-rotated before contiguous head-group projection and ascending concatenation.
The GGUF group projection may store output rows flattened across groups or as an explicit
group axis. Both layouts use the same consecutive rows for each group.

A ratio-two owner buffers an odd final projected value and gate. Completed blocks cast
their channel-wise gate to F32, take softmax across the two tokens, multiply the projected
values, sum, and RMS-normalize. Ratio one applies the same normalization to its single row.
The index key is projected from the unrotated compressed row and RMS-normalized. Both keys
rotate at the block's first position. Consumers share compressed keys and index selections
through the declared source schedules. Incomplete blocks are invisible.

The indexer sums rectified query-key scores across heads after weighting by the index
projection scaled by `1 / sqrt(D_idx * H_idx)`. Candidate selection max-pools consecutive
blocks, adds `+1e30f` to the block containing the newest visible row, and picks the top
candidate blocks. Later index sources mask other blocks before selecting rows.
Use ascending selected row indices. Concatenate raw SWA keys and selected compressed
keys with their overlapping ranges intact. Scale scores by `1 / sqrt(D_h)` and include
the per-head sink as a direct logit with zero value. Use a single softmax over the union.

## Hyper-connections and Engram

RMS-normalize the flattened streams with unit gamma before the HC projection.
Apply separate scale and bias to the pre, post and mixing slices in F32. The pre slice
is sigmoid plus epsilon and the post slice is twice sigmoid. Apply row softmax plus
epsilon to the source-by-destination mixing matrix. Normalize columns first, then
alternate rows and columns for the remaining iterations. Each divisor adds epsilon.
For each destination, start with the post-scaled output and add each source stream
multiplied by its matrix entry in ascending source order. Pre-mixing starts with the
weighted first stream and adds the remaining weighted streams in ascending order.
Multiply and add separately in F32 and round at the output.

Layer zero reads stream zero. Each FFN reads the same layer's attention pre mix, and
the next layer's attention reads the preceding FFN pre mix. The final FFN pre mix
collapses the residual before the decoder's output RMSNorm.

Engram uses the compressed pad ID as a monotonic lag latch for dead tokens and missing
history. Hash with wrapping U64 multiplication and XOR and bounds-check the row offset.
Both Engram layers read the same immutable token history. Project the gathered rows
to HC keys and one value. Multiply unit-gamma RMS-normalized input and key by the gate
weights, sum over channels and scale by `1 / sqrt(D)`. Compute the magnitude as
`sqrt(max(abs(dot), 1e-6))` with sign positive for either zero. Apply sigmoid and add
the gated value to the per-stream residual.

## Experts

Preserve F32 router weights from GGUF and compute router logits with F32 accumulation. Compute scores as
`sqrt(relu(x) + log(1 + exp(-abs(x))))`. Selection bias only affects selection,
including the sum of the top two scores per expert group. Gather unbiased scores.
For normalized routing with more than one chosen expert, divide by
`sum(weights) + 1e-20`, then apply the routed scaling factor.

When a SwiGLU limit exceeds `1e-6`, cap the F32 gate operand above by the limit,
clamp the up operand symmetrically, compute `(g / (1 + exp(-g))) * u`, and cast
once to the activation dtype. The ungated shared expert inherits the routed limit
when its own limit is absent. Add the shared output after the routed combination.
