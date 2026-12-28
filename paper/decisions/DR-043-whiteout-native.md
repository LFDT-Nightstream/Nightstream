# DR-043. Relate the native Whiteout response to a registered create

**Proposed on 2026-12-27. Experimental Lean result.** This extends [DR-042](DR-042-whiteout-fork.md) for Akita revision `5658dae2`, the dense 256-dimensional configuration at cut 2. The production verifier and the audited v1 declarations are unchanged.

## What the verifier proof now derives

[Native.correspondence](../../formal/tests/Whiteout/NativePacket.lean) uses three accepted reruns with a common address and distinct labels. Given the response evidence, a common context, short-kernel binding and exclusion of the aggregation error, it supplies one vector `s`. Its scaled value equals the difference of two responses. The same vector supplies all 359 application slots, the masked-prefix checks, the cut evaluation and the leading extension-ring polynomial. The theorem takes neither the decoded application check nor the opening equality as a premise.

[Native.execution](../../formal/tests/Whiteout/NativeExecution.lean) adds restoration evidence and private lanes. Its conclusion includes the original commitment relation, the opening equality, `r.Extracted W` and `r.FalseClaim → r.Collision W`. The original table is the first coordinate of the root packing read, zero beyond the 22-variable cube. It is distinct from the 20-variable table at the cut. The concrete proof that the verifier supplies the restoration evidence is still open.

## One vector for both fields

The challenge acts in the base negacyclic ring of dimension 64. The quadratic response has coefficients in the quadratic extension E. [Native.baseMap](../../formal/tests/Whiteout/NativeBase.lean) embeds the base ring. [Native.extract](../../formal/tests/Whiteout/NativeSigma.lean) projects onto both extension coordinates. Invertibility of the same challenge difference forces the two solutions to agree. The proof uses the accepted equations, the admissible challenges, the response radius H and the exclusion of a nonzero matrix-kernel vector of size at most 4GH. The bound on the recovered vector applies after multiplication by the challenge difference.

[Native.response_column and vector_unique](../../formal/tests/Whiteout/NativeVector.lean) connect the 1,410,304 live integer coordinates to 22,036 polynomials using stride four. The completion evidence supplies the integer representation, no wrap, opening, projection, transpose and good-event hypotheses. [Response.accepted](../../formal/tests/Whiteout/NativePacket.lean) uses the checked norm and a bound on the size of that exact vector. Its `equations` field is still a hypothesis linking the separated completion claims to the native linear and quadratic equations and the zero constant coefficient.

## Why constant projection suffices

[Native.packed_coeff and regular_ct](../../formal/tests/Whiteout/NativePads.lean) implement the two digit layouts. The 24 operands follow setup order. Pad 288 occurs fifth there and ninth by first product use. [Native.endpoint_pad](../../formal/tests/Whiteout/NativeLayout.lean) locates evaluation pad 358 at regular slot 343. [Native.cut_value](../../formal/tests/Whiteout/NativeEndpoint.lean) reads the first 976,256 live positions, including a final half ring. [Cut.evalResidual_projection](../../formal/tests/Whiteout/NativeCut.lean) accounts for the tensor contraction, truncation and point order.

| Labels | Contribution |
| --- | --- |
| 0 | Mask polynomial |
| 1–14 | Application product rows |
| 15–23 | Square, range and witness checks for each of three levels |
| 24–25 | Application affine row and cut equation |
| 64–1599 | 24 blocks of 64 labels. Offset zero is unused and offsets 1–63 enforce scalarity |
| All others below 2048 | Zero |

[Native.compiled_eq](../../formal/tests/Whiteout/NativeCompiled.lean) factors the scalarity sum into the low-bit twist and the weighted operand sum for arbitrary homogeneous inputs. Its first 26 terms are expressed as rows. Matching all low-level cached Rust accumulators remains a separate implementation check. [Native.transfer](../../formal/tests/Whiteout/NativeRelation.lean) first separates labels, then uses the zero tails to make each left operand scalar. This is why multiplication commutes with projection at those product rows. The mask has a row of its own.

[Native.residual_iff and complete](../../formal/tests/Whiteout/NativeCompleteness.lean) prove the converse for the aligned layout. Decoded validity is equivalent to vanishing of every individual coefficient equation. Together with the linear image equation this implies the response equations for arbitrary aggregation coordinates, challenge and masking vector. Acceptance also needs the sampler, admissibility, radius and completion checks.

## Aggregation timing

Fix the linear map, target, bounds, public prefix and residual rows before drawing the 11 aggregation coordinates. A candidate solves that linear system and is short after scaling by an invertible difference of two admissible challenges. [Linear.unique](../../formal/tests/Whiteout/NativeUnique.lean) cross-multiplies the two candidate differences. Each resulting term has size at most 2GH. Their difference lies in the matrix kernel and has size at most 4GH. Binding and the two units give uniqueness even if the responses or the pair of challenges depend on the aggregation draw.

[Linear.bad_density and Linear.bad_iff](../../formal/tests/Whiteout/NativeUnique.lean) use this uniqueness and [cancelled_bound](../../formal/tests/Whiteout/NativeWeights.lean) to bound the density of the exceptional set by `11 / card E` under those fixed inputs and uniform independent coordinates. The label polynomial has degree at most one in each coordinate. If the candidate set is empty, so is the error set. The proof does not justify this distribution for the native nonce search, the fixed hash or a context chosen after observing the draw.

## Passing from cut 2 to the original claim

1. [Path.Framed and readMessages](../../formal/tests/Whiteout/NativeFrame.lean) require the canonical extension elements in ordered, nonoverlapping windows of the actual masked prefix. The widths are 23, 21 and 20 rounds of four range coefficients, then three cubic coefficients per round, with a masked range image and a masked witness evaluation at each level. The windows come from outside Lean. Their headers, work nonces and transcript absorption still need an authenticated parser.
2. [RangeHint.halves and range_check](../../formal/tests/Whiteout/NativeRange.lean) restore the normalized range polynomial. [finish_decode](../../formal/tests/Whiteout/NativeHints.lean) restores the cubic rounds. [Stage.holds](../../formal/tests/Whiteout/NativeStage.lean) gives the square, quartic and binary oracle equations. Each level uses its own square mask from the packet.
3. [Packing.total](../../formal/tests/Whiteout/NativePacking.lean) moves the evaluation through a proposed coefficient matrix using the source coordinates, the transposed linear weights and a residual sum. These are sufficient conditions. Constructing these matrices and proving the conditions for Akita's actual coefficient packing and compression is open.
4. [Fold.reverse](../../formal/tests/Whiteout/NativeReplay.lean) uses the existing cubic round truth and trajectory lemmas. Under the weight and affine lowering identities, a correct child evaluation gives the starting claim outside the cubic root events. Excluding a batching root fixes the range contribution. A nonzero scalar opening weight then fixes the previous evaluation. [Path.opening](../../formal/tests/Whiteout/NativePath.lean) applies this argument at levels 2, 1 and 0. It concludes that `wire[358] - pads[358]` is the multilinear evaluation at the original query.
5. [group_injective](../../formal/tests/Whiteout/NativeGroup.lean) fixes the 32 public coefficients from a canonical group encoding. [unique_source](../../formal/tests/Whiteout/NativeGroup.lean) additionally requires binding of the supplied opening relation. The `authentic` field of [Restoration](../../formal/tests/Whiteout/NativeExecution.lean) requires that this relation actually hold for the reconstructed source. The encoding theorem alone cannot establish the commitment opening.

## Remaining proof obligations

[Native.packet_bound](../../formal/tests/Whiteout/NativeExecution.lean) fixes a context function of the common query key. It retains the actual replay indices, all three response certificates and the scaled difference. Under private lanes and the query bound, the acceptance-without-recovery probability is bounded by the gate term, the replay budget and the probability of `Native.Missing`. This last event includes successful forks without native evidence. Its probability is unbounded by this work. In particular the context function is an input, and the theorem does not derive it from the concrete first message or the aggregation nonce.

The next proof should construct [Response.equations](../../formal/tests/Whiteout/NativePacket.lean) from the authenticated completion data. It must identify the actual matrix, blinding term, compressed first message and aggregation challenges. In parallel the prefix verifier must supply authenticated challenge and window data, prove the packing conditions and construct the root opening relation. The remaining probability argument must handle the real challenge order, retries and application bad events. This decision makes no whole-packet privacy, deployment or performance claim.
