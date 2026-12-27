# DR-042. Obtain three Whiteout responses from a prover that emits one packet

**Proposed on 2026-12-27. Experimental Lean result for one registered create.** This amends the replay assumption in [DR-041](DR-041-whiteout-create.md). The ledger still receives and verifies one packet. Only the security proof reruns the prover. A saved packet and the fixed hash function give no access to those reruns.

## Decision

Use the repository's classical [oracle computation](../../formal/ProtogaLattice/Spec/Security/Oracle/Oracle.lean) for the final Sigma challenge. Fix one trusted registration and create shape. Sample the prover tape uniformly from a finite nonempty set. Independently sample a uniform table of 24-byte replies. The prover may adapt its queries, retry nonces, repeat queries and select the packet after seeing replies. Count every attempted challenge query in its limit `q`. Write `Q = q + 1` to cover the verifier's lookup, including when the prover never asked it.

1. Run the prover once. Derive the challenge address from the prepared packet. [FiatShamir.address](../../formal/tests/Whiteout/ForkPacket.lean) includes both commitments, all 359 slots, the masked opening prefix and auxiliary values, the aggregation nonce, the compressed first message and the attempt nonce. The registration is fixed outside the table. Parsing failure cannot yield an accepted packet.
2. Reuse the same tape and table. Rerun twice, each time with an independent fresh reply at the original address. Each rerun sees its replacement at **every** lookup of that address. The responses, lift bytes and subsequent transcript may change. A rerun that chooses a different address is discarded.
3. Check all three packets, the work bit and pairwise label differences. [FiatShamir.procedure_iff and procedure_sound](../../formal/tests/Whiteout/ForkProcedure.lean) tie every successful result to the original bytes, first reply and both rerun byte strings. [Checked.prefix](../../formal/tests/Whiteout/ForkTranscript.lean) and [Execution.SamePrefix.query](../../formal/tests/Whiteout/Verification.lean) imply equality of the registered application queries. This includes the evaluation at slot 358.

The specialized procedure supplies the verifier backend with the registration, parsed claim and selected reply. [Forking.run_override](../../formal/tests/Whiteout/ForkProcedure.lean) proves the cache implements the one-address change. [FiatShamir.procedure_cost](../../formal/tests/Whiteout/ForkProcedure.lean) proves at most `3q + 1` challenge-oracle queries, given the two fresh replies and a pathwise prover bound. This counts queries to the designated oracle only. The model gives no wall-clock bound for prover execution, verification or producing opening evidence.

## Success probability

Let ε be the probability of one accepted packet including the work gate. For every nonnegative e with ε ≥ e + Q/2¹²⁸, [FiatShamir.procedure_cubic](../../formal/tests/Whiteout/ForkProcedure.lean) proves

\[
  \Pr[\text{procedure returns three packets}] \;\ge\; e^3 / Q^2 .
\]

This is a joint probability over the first run and both reruns. The original packet is always retained on success. Some individual accepting prefixes may have fewer than three possible responses. The theorem places no positive lower bound on success for each particular saved proof. It also gives no useful positive bound below the stated threshold.

[OracleLabel.octets_density](../../formal/tests/Whiteout/OracleLabel.lean) counts a passing work bit and one particular 128-bit label with probability 2⁻¹²⁹ per raw draw. Bytes 8 through 23 contain the label. The other 63 bits outside the label and work bit are unrestricted. This count is before acceptance or rejection. A successful prover may bias which labels it returns.

The proof first fixes a single address, then accounts for adaptive query selection and prover randomness.

* Fix the other table cells. Let p be the chance of an eligible output at this address. Excluding two labels costs at most 2μ of the mass, where μ bounds the passing mass for any one label. [Forking.three_mass](../../formal/tests/Whiteout/ForkCubic.lean) uses a linear lower bound on the resulting cubic in p.
* [Forking.stable](../../formal/tests/Whiteout/OracleTree.lean) proves that changing one reply preserves whether the computation reaches that address. The proof charges only the distinct visited addresses, including the final lookup.
* [Forking.two_draws](../../formal/tests/Whiteout/ForkTwo.lean) sums over the possible selected addresses. An accepted output has a unique selected address. This gives a loss proportional to Q in the linear bound.
* [Forking.average_cubic](../../formal/tests/Whiteout/ForkAverage.lean) averages over the random tape before optimizing the bound. The three runs share that tape.

For N reruns, keep the original tape and table and sample N independent replacements for the selected reply. [FiatShamir.packet_three](../../formal/tests/Whiteout/ForkTranscript.lean) bounds the probability of original native acceptance **and** no triple by

\[
  \Pr[\text{BadGate}] + Q\left(\frac{2}{N+1} + 2^{-128}\right).
\]

Here native acceptance means the modeled [Execution.verify](../../formal/tests/Whiteout/Verification.lean) with the supplied backend. BadGate is acceptance despite the failed work bit. This bound holds for each fixed tape. [Forking.miss_bound](../../formal/tests/Whiteout/ForkCounting.lean) charges at most two unique labels on a failed sample by symmetry, then accounts for repeated labels by fixing the other replies. [Forking.scan](../../formal/tests/Whiteout/ForkSearch.lean) selects the first usable pair. The bound can exceed one for small N.

## What three responses establish

**Ring path.** [FiatShamir.unit_difference](../../formal/tests/Whiteout/ForkRing.lean) proves that any two distinct labels give invertible challenge differences in the v1 ring, for arbitrary lift bytes. The 64 coefficients reduce to the label modulo four. Each is in [−32, 31], so a difference has magnitude at most 63. The nonzero difference satisfies the hypotheses of [Params.v1Nega_isUnit_of_infNorm_le](../../formal/ProtogaLattice/Spec/Parameters/Ring.lean). Admissibility and the operator norm still need verification.

[RingResponse.accepted and Three.ring_extract](../../formal/tests/Whiteout/ForkRing.lean) use one response certificate per checked packet, common relation, bounds and first message fixed by address, and Sigma matrix binding. Each certificate supplies column openings, good challenges, projection and batch checks, a valid integer lift, size comparison, radius, admissibility and the implication from separated completion checks to the Sigma equations. [RingModel.procedure_recovered](../../formal/tests/Whiteout/ForkProcedure.lean) yields a valid ring witness and bounds the size of the **scaled** witness by twice the response radius. [RingModel.cubic](../../formal/tests/Whiteout/ForkSuccess.lean) charges BadGate for the broader native callback. Neither the unscaled shortness nor the interpretation as the registered witness table follows from this ring result alone.

**Registered scalar path.** [ScalarModel.Selected.evidence](../../formal/tests/Whiteout/ForkEvidence.lean) builds the existing `Execution.Evidence` from the original checked response and two selected replay responses. The reader accepts one run at a time, under a common opening context fixed by address. It may fail. LocalMiss counts original native acceptances where the reader produces no usable local certificate, including missing work, opening or binding evidence. A reader that always fails gives a vacuous result.

The extension field has fewer than 2¹²⁸ elements. [FiatShamir.no_global_scalar_injection](../../formal/tests/Whiteout/ForkRing.lean) rules out treating distinct labels as automatically distinct scalar challenges. [ScalarModel.Width and mass](../../formal/tests/Whiteout/ForkEvidence.lean) require a bound w on the number of labels producing any one accepted scalar at each address, fixing all other oracle replies and prover coins. This is a separate assumption. The scalar reader and general native callback may use the complete table. The query cost above applies to the specialized packet procedure.

With an acceptance probability of at least e + Qw/2¹²⁸ + Pr[LocalMiss], [ScalarModel.evidence_cubic](../../formal/tests/Whiteout/ForkRegistered.lean) gives at least e³/Q² probability of producing those selected certificates. [Selected.valid and Selected.sound](../../formal/tests/Whiteout/ForkRegistered.lean) retain the original bytes and derive a valid restored attempt, an extracted registered execution and the collision implication for a false claim. They require private lanes, no residual cancellation on the recovered pads, a base-field table and good application challenges. [ScalarModel.execution_cubic and execution_bound](../../formal/tests/Whiteout/ForkRegistered.lean) charge failure of these last three restoration conditions separately as LateFailure. For N reruns the joint probability of original native acceptance without a certified execution is at most

\[
 \Pr[\text{LocalMiss}] + Q\left(\frac{2}{N+1}+\frac{w}{2^{128}}\right) + \Pr[\text{LateFailure}] .
\]

## What remains before deployment

1. **Transcript.** At Akita revision `5658dae258a29b1d407a54559b15ae7ae068dc04`, `crates/akita-zk-verifier/src/sigma/verifier.rs` absorbs the compressed first message and attempt nonce before drawing the 24 bytes. It appends the lift after decoding. Prove that the concrete hash inputs implement this address model or charge any failure of that correspondence. Include prefix compression, domain separation, retries and the other transcript calls. A deterministic hash implementation and a match on recorded vectors do not establish the random-oracle assumption. The proof covers classical queries only.
2. **One packet.** Prove that a native accepted packet supplies the required column and response evidence at that address, including authentication of the compressed first message. Supply the binding argument and account for exceptional events. Neither reader is implemented by the production verifier.
3. **One execution.** Connect the ring witness to the original table and pads through Akita's cut and residual checks, or justify a scalar reader and its width. Establish the restoration and timing hypotheses of [Execution.packet_bound](../../formal/tests/Whiteout/Checkpoint.lean) for this masked transcript. Applying a fixed-input cancellation bound to a witness chosen after a draw would require a separate argument.

The [test guide](../../formal/scripts/whiteout/README.md) covers the byte layout, repeated lookups and recorded public packets. The result leaves the v1 format, production verifier, completeness and privacy claims unchanged.
