# DR-044. Derive the Whiteout response equations from the verifier rows

**Proposed on 2026-12-27. Experimental Lean result.** This extends [DR-043](DR-043-whiteout-native.md) for the same dense create at cut 2 and Akita revision `5658dae2`. All new declarations are private in [Whiteout.Auth](../../formal/tests/Whiteout/Authentication.lean). The v1 interface, verifier, packet and audited protocol statements are unchanged.

## What changed

[Native.Response](../../formal/tests/Whiteout/NativePacket.lean) asks the caller for three equations after completion separates the claims. The new constructor [response](../../formal/tests/Whiteout/Authentication.lean#L1277) supplies that field using [Checks.equations](../../formal/tests/Whiteout/Authentication.lean#L1269). Its inputs are the checked packet, a setup, replay data and [Checks](../../formal/tests/Whiteout/Authentication.lean#L1236). Under those conditions Lean proves the following for the same signed response vector z, challenge c and decoded first message.

- The matrix image of z equals the first image plus c times the committed target.
- The compiled quadratic at (c, z) plus the blinding map on z equals e₀ + c e₁ + c² e₂.
- The constant coefficient of e₂ is zero in the extension field.

This is conditional authentication of the response equations. The outstanding work is to derive the inputs of [Checks](../../formal/tests/Whiteout/Authentication.lean#L1236) from native verification and bound its bad events. An accepted byte string by itself does not supply these proofs.

## From one batched value to the rows

The row order follows `AffineRowLayout::compute` and `weights.rs::compute_affine_batch_weights` in Akita's `akita-zk-common/src/completion/weights.rs`. Rows count from zero.

| Rows | Check |
| --- | --- |
| 0–19,199 | Inner residual image |
| 19,200–20,479 | Outer residual image |
| 20,480–21,759 | Pad image |
| 21,760 | Constant coefficient of e₂ |
| 21,761–22,784 | Commitment to the first message |
| 22,785–23,072 | Three compression chains, each with 64 intermediate and 32 terminal rows |
| 23,073 | Lift at α |
| 23,074–23,075 | Product terminals U and W |
| 23,076–32,767 | Zero padding |

[prescribed_add](../../formal/tests/Whiteout/Authentication.lean#L1061) proves additivity for every row. [fromRows_eq](../../formal/tests/Whiteout/Authentication.lean#L1143) expands both groups in their physical bases and uses the base field's natural representatives. [matrix_spec](../../formal/tests/Whiteout/Authentication.lean#L1157) proves the matrix built this way implements the row layout on every input. The model builds the two transposed columns by evaluating those basis columns at η. It also constructs the projection column from the supplied projection matrix and the recorded weights. These are mathematical definitions of the expected columns. No large tables are added to the running verifier.

[fused_only](../../formal/tests/Whiteout/Authentication.lean#L64) uses the checked fused terminal, its five evaluation equalities, the fused sumcheck exclusion, projection transpose and [OutsideBatch](../../formal/tests/Whiteout/Unbatch.lean). It takes only the affine, binary and zero-padding conclusions. The unused product table and claim in its local applications of existing lemmas never supply a product equality about the packet. This order matters because the affine rows must authenticate the product terminals first.

[publicTotal_eq](../../formal/tests/Whiteout/Authentication.lean#L970) reduces the expected right-hand side to the interval 22,849–23,075. [recover_rows](../../formal/tests/Whiteout/Authentication.lean#L42) uses the transpose calculation, agreement of that sum with record element 229 and exclusion of an affine cancellation at η. [checkedRows](../../formal/tests/Whiteout/Authentication.lean#L1169) then uses the signed coordinates, binary digits and padding to recover the row checks. For a fixed residual table and independent uniform η, [Completion.cube_miss_bound](../../formal/tests/Whiteout/Batching.lean) gives at most 15 divided by the size of E. Applying that estimate to the transcript still requires proving when the table becomes fixed.

## The quotient and product checks

[decompose](../../formal/tests/Whiteout/Authentication.lean#L569) uses the registered layout to split the 26 leading labels and the scalarity contribution into 30 ordered pairs plus a linear term. The product domain has two zero slots. The scalar-origin lemmas identify the constants used by the public target. [terminals](../../formal/tests/Whiteout/Authentication.lean#L893) derives both product evaluations from the two terminal rows. [Checks.openings](../../formal/tests/Whiteout/Authentication.lean#L1263) joins these with the fused evaluations. Only then can the existing product sumcheck argument on the true product columns supply the packet's product claim.

[liftRow_eq](../../formal/tests/Whiteout/Authentication.lean#L394) proves the adjoint calculation for c and its ring square. Evaluating a representative at α does not in general preserve multiplication modulo X⁶⁴ + 1. [lift_exact](../../formal/tests/Whiteout/Authentication.lean#L310) first obtains a polynomial identity outside [LiftMiss](../../formal/tests/Whiteout/Authentication.lean#L285), then reduces it modulo X⁶⁴ + 1. The 63 quotient coefficients give degree at most 126 after multiplication by the modulus. [lift_miss_bound](../../formal/tests/Whiteout/Authentication.lean#L302) gives at most 126 divided by the size of E for fixed polynomial inputs and a uniform α. The proof uses no inverse of α⁶⁴ + 1.

## Sharing a first message

[authenticate](../../formal/tests/Whiteout/Authentication.lean#L859) obtains all three two-level compression checks and the first-message link. The first branch determines the shared target and first message. [same](../../formal/tests/Whiteout/Authentication.lean#L1291) uses the common challenge address, the two sets of verified rows and exclusion of [Conflict](../../formal/tests/Whiteout/Authentication.lean#L233) on those actual inputs. If the decoded inputs disagree, one of the compared linear maps agrees on two distinct bit strings. This local condition avoids assuming global injectivity of a compressing map.

[framed](../../formal/tests/Whiteout/Authentication.lean#L1193) requires a canonical 256-byte residual commitment inside the gap between masked windows 91 and 92. [framed_unique](../../formal/tests/Whiteout/Authentication.lean#L1197) establishes uniqueness given the same windows and start. In all 16 replays the gap before the commitment was 257 bytes. Akita's fold-response path can omit a nonce or use a variable-length encoding. The model therefore takes an explicit start from the shared replay. Deriving that start from the transcript is open.

## What remains to authenticate

[execution](../../formal/tests/Whiteout/Authentication.lean#L1333) combines the three constructed responses and [Native.execution](../../formal/tests/Whiteout/NativeExecution.lean). It still requires private lanes, short-kernel binding, aggregation separation, restoration of the packed source and application evidence, and no observed compression conflict. [packet_bound](../../formal/tests/Whiteout/Authentication.lean#L1375) fixes a replay function and a setup per challenge address. With a query bound and private lanes it charges the gate error, the existing replay budget, missing readiness and conflicting openings separately. The last two probabilities are unbounded here.

1. Connect the public draws, prefix windows, residual start, stage coefficients, projection and setup keys to one authenticated transcript and trusted parameters. The 241-element record omits α and η.
2. Relate Akita's `completion/verifier.rs::eval_verifier_linear_weights` to the two constructed column evaluations, including the path that uses matrix answers from the final opening. Establish the other fused evaluations from the commitment opening. Prove the signed representation has no wrap and meets the admissibility, size and radius checks.
3. Supply the packed-source restoration evidence and probability arguments for the actual ordering of sumchecks, batching, retries, binding and Fiat–Shamir queries. Fixed-input estimates alone do not give a packet security bound.

The public replay matched all 16 saved targets and both terminal checks. The reference checker matched 480 product triples and 16 compiled constants with native observations. It depends on the native transcript draws and row constants. These are sample checks, with no new proving-time, completeness or privacy claim.
