# DR-045. Check both Akita linear evaluations for create

**Proposed on 2026-12-27. Experimental Lean result.** This extends [DR-044](DR-044-whiteout-auth.md) for the dense Starstream create at cut 2, Akita revision `5658dae2`. It changes only private experimental proofs, their audits and documentation. The verifier, packet format, public API and v1 guarantees are unchanged.

## Decision

Prove the two linear fields against the padded forward columns. Separate the correctness of the tiled arithmetic for every stream from identifying a stream with the setup of a particular transaction. When the caller supplies answers in place of a scan, require those answers to be authenticated.

For an instance x, 15 row coordinates η and independent 21-coordinate points p and q, let D be the following pair. Column indices run over the entire Boolean cube in little-endian order. Each inner MLE uses the 32,768 rows prescribed in DR-044.

- D₀ is the MLE at p of the column vector whose j-th entry is the MLE at η of the response rows on physical basis vector j.
- D₁ uses q and the auxiliary basis instead.

The two evaluations precede the suffix corrections in the fused verifier. The registered verifier uses the same point for p and q. All identities below are field equalities, with no sampling or noncollision hypothesis.

| Lean declaration | Scope and conclusion |
| --- | --- |
| [dense_eq](../../formal/tests/Whiteout/LinearTensor.lean#L82) | Every instance and both points. Expanding each equality tensor in the two base-field coordinates gives D. The proof covers both zero-padded tails. |
| [optimized_eq](../../formal/tests/Whiteout/LinearEvaluation.lean#L96) | Every instance. Using the forward setup maps and the optimized nonmatrix terms gives D. |
| [scanned_dense](../../formal/tests/Whiteout/LinearStream.lean#L102) | Every coefficient stream. The tiled computation agrees with the dense forward columns defined from that very stream. No setup correspondence is assumed. |
| [stream_matches](../../formal/tests/Whiteout/LinearStream.lean#L108) | Given [Realizes](../../formal/tests/Whiteout/LinearMatrix.lean#L212), those stream columns evaluate to D for the abstract setup in DR-044. |
| [stream_error](../../formal/tests/Whiteout/LinearStream.lean#L120) and [stream_answers_iff](../../formal/tests/Whiteout/LinearStream.lean#L127) | Every stream and every supplied pair. Output minus dense value equals supplied pair minus scan. Exactness is equivalent to equality of both answers with the scan. |
| [answer_error](../../formal/tests/Whiteout/LinearEvaluation.lean#L110) and [answers_iff](../../formal/tests/Whiteout/LinearEvaluation.lean#L116) | The same identities hold with the abstract setup maps. |

The forward setup condition quantifies over ordinary response and auxiliary inputs before batching. It states that the commitment, compression and blinding maps produce the rows obtained from the corresponding public matrix rectangles. It never mentions p, q, η or the requested evaluation pair. The existing abstract setup type permits arbitrary linear maps, so identifying a particular stream with those maps requires evidence.

## How the calculation works

[split_rows](../../formal/tests/Whiteout/LinearRows.lean#L102) separates contributions for every row and every input. The setup image already subtracts the outer gadget. The matrix portion adds it back, and [outerAt_eq](../../formal/tests/Whiteout/LinearOuter.lean#L116) supplies its factored value for the single subtraction in the local calculation. The lift subtracts blinding and the challenge times the linear term. The two product terminals have positive signs.

The setup kernel uses signed rotations in the negacyclic ring. [kernel_dot](../../formal/tests/Whiteout/Scan.lean#L108) proves the adjoint identity under its ring-size condition. [scanPair_eq](../../formal/tests/Whiteout/LinearMatrix.lean#L202) combines the 19 response and seven auxiliary rectangles. The 1,639,680 coefficients occupy 200 full tiles of 8,192 coefficients and a final tile of 1,280. [fitsZ](../../formal/tests/Whiteout/LinearMatrix.lean#L157) and [fitsAux](../../formal/tests/Whiteout/LinearMatrix.lean#L161) verify the range conditions. The first message folds eight slices between the six low bits and the column index. A common setup prefix can contribute to multiple rectangles.

[planesAt_eq](../../formal/tests/Whiteout/LinearAux.lean#L55) recovers all eight bit-plane blocks from the point, including the 126-word quotient. [eval_words](../../formal/tests/Whiteout/Gadget.lean#L177) equates the weighted grouped algorithm to the word contractions. [scalarPad_eq](../../formal/tests/Whiteout/LinearPad.lean#L77) and [regularPad_eq](../../formal/tests/Whiteout/LinearPad.lean#L101) account for the two pad layouts. For every 21-coordinate response point, [cut_native](../../formal/tests/Whiteout/LinearCut.lean#L247) selects the factored prefix calculation for 3,813 full rings and the explicit 128-coefficient tail. The logical cutoff applies to the residual evaluation. Matrix weights can extend beyond that cutoff.

[lambda_eq](../../formal/tests/Whiteout/LinearForms.lean#L157) and [operands_eq](../../formal/tests/Whiteout/LinearForms.lean#L176) compile the 26 affine and product rows, including scalarity, product order, left-factor scaling and zero padding. [zAt_eq](../../formal/tests/Whiteout/LinearEvaluation.lean#L76) combines those terms at the three terminal row positions. These proofs model the arithmetic of Akita’s `completion/verifier.rs::eval_verifier_linear_weights`. They distribute sums over rectangles, read weighted words and use ring-valued pad expressions. They do not formalize Rust buffer sharing, iteration order, memory behavior, the compiler or setup generation.

## Consequence for the response

[Computed](../../formal/tests/Whiteout/LinearResponse.lean#L41) identifies how the two recorded values were calculated. On the scan path it includes the forward setup condition. On the supplied path it includes equality with the intended matrix contributions. [linear_fields](../../formal/tests/Whiteout/LinearResponse.lean#L63) derives the two missing equalities at the fused point from that evidence. [fused](../../formal/tests/Whiteout/LinearResponse.lean#L96) combines them with the z, auxiliary and projection openings.

[response_equations](../../formal/tests/Whiteout/LinearResponse.lean#L104) uses the same data, [Remaining](../../formal/tests/Whiteout/LinearResponse.lean#L73) and completion separation to obtain the response equations. [branches](../../formal/tests/Whiteout/LinearResponse.lean#L111) accepts separate evidence for each of the three checked responses. The remaining obligations include the three other openings, framing, batching and separation, public target, lift exclusion and norm bounds. The arithmetic alone cannot authenticate the captured transcript, verify a supplied opening, construct the registered setup from bytes or establish packet privacy.

## Independent check

In two fresh builds of the pinned public replay, the verifier used the local scan on all 16 saved creates. A diagnostic observer folded both explicitly padded prover columns using adjacent pairs. It matched reduction words 234 and 235 at the fused points and compared both paths at 16 additional unequal point pairs. It also checked 18 Boolean boundary pairs and 64 individual unit changes to the supplied matrix answers. The supplied path was called separately with the scan result. The comparison shares native field arithmetic and batch preparation. These are interoperability tests of saved public data. The experiment neither produces new private proofs nor measures proving time.
