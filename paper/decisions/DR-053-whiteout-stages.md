# DR-053. Match Whiteout transport and the selected create query to Akita

**Proposed on 2026-12-28. Experimental Lean result.** This extends [DR-052](DR-052-whiteout-coins.md) for a single direct Starstream create. All new definitions and theorems are private to the Whiteout tests. The v1 protocol, Rust implementation and wire format stay unchanged.

## Decision

Use the initial sample and the prover's rotation order to derive both the transport law and the verifier's query. The verifier can recover the first message from an accepted response. The proof must show that this message is exactly the one the prover used to search for a nonce.

[correspondence](../../formal/tests/Whiteout/StepEnd.lean#L54) proves this for a successful attempt. Its inputs are a prepared front of the transcript, registered rows and compression images, an honest witness, a successful search on 256 candidate nonces, a response passing the transport and norm checks, a supplied opening completion, successful packet encoding and successful preparation of that packet. It concludes that all earlier probes failed, the selected probe passed, the 288 bytes match, the decoded lift satisfies the native response equation, and the verifier reconstructs the same rows, setup, address, auxiliary commitment equations, reply and state after the squeeze.

The theorem derives the accepted address. It requires no assumption that two hash outputs identify the same input. The proof compares the typed inputs and canonical encodings before hashing.

## From a create witness to 64 transport stages

The source for the transcription is Akita revision `5658dae258a29b1d407a54559b15ae7ae068dc04` under `crates/akita-zk-prover/src/`. The create layout has 5,509 polynomials with 256 coefficients each, 1,410,304 signed digits, 64 lift coordinates and Gaussian width 25,256. [Witness](../../formal/tests/Whiteout/StepGram.lean#L46) requires each digit to have magnitude at most 127 and \(16\langle s,s\rangle\le 25256^2\), as checked by `gaussian/transport/mod.rs`. Other ring layouts require separate proofs.

| Obligation | Lean result and scope |
|---|---|
| Start with a probability law | [normal](../../formal/tests/Whiteout/StepMass.lean#L60) proves normalization of the product mass. [placed](../../formal/tests/Whiteout/StepMass.lean#L173) identifies its zero-offset law with the starting lift and payload under the prior bounded, limited test interface. |
| Change one residue | [chart](../../formal/tests/Whiteout/StepChart.lean#L32) removes coordinate \(j\) and subtracts its lift times rotation \(v_j\) from the payload. Reinserting it gives the inverse. [split](../../formal/tests/Whiteout/StepFactor.lean#L64) and [denom_step](../../formal/tests/Whiteout/StepPlan.lean#L28) factor the two adjacent densities and update their normalizers. |
| Bound every line | [poisson](../../formal/tests/Whiteout/StepEnvelope.lean#L84) and [envelope](../../formal/tests/Whiteout/StepEnvelope.lean#L141) bound the Gaussian mass ratio uniformly in the slope for \(1/16\le\kappa\le1/8\). [dummy](../../formal/tests/Whiteout/StepEnvelope.lean#L154) bounds the correction for each of the four residues. [inputs](../../formal/tests/Whiteout/StepChart.lean#L67) derives the integer parameters using the witness bound. |
| Assemble the stages | [valid](../../formal/tests/Whiteout/StepPlan.lean#L42) proves both density identities for each index. [plan](../../formal/tests/Whiteout/StepPlan.lean#L64) and [data](../../formal/tests/Whiteout/StepPlan.lean#L72) supply the stages, starting map and line inputs to the finite sampler. [normalized](../../formal/tests/Whiteout/StepPlan.lean#L80) proves nonnegativity and total mass one. [goal](../../formal/tests/Whiteout/StepPlan.lean#L19) uses only the label's residues. |

## The loop used by the prover

In `gaussian/transport/passes.rs`, a rotation reads the doubled window \((-s,s)\). [rot_apply](../../formal/tests/Whiteout/StepSpin.lean#L26) proves a shift by \(4j\) within each polynomial and a sign change on wrap. [gram_eq](../../formal/tests/Whiteout/StepGram.lean#L20) proves the reflected Gram entries and the zero at index 32. [linear_input](../../formal/tests/Whiteout/StepGram.lean#L96) proves the recurrence in `gaussian/transport/steps.rs` computes the dot product with the current response.

[ready](../../formal/tests/Whiteout/StepSupport.lean#L79) bounds each starting lift by 60, proves divisibility by four and bounds the starting payload magnitude by \(2^{25}\) on every generated reference tape. With the prefix invariant, [fits](../../formal/tests/Whiteout/StepRange.lean#L68) bounds the absolute numerator by \(2^{67}\). [build_eq](../../formal/tests/Whiteout/StepCuts.lean#L85) and [direct_eq](../../formal/tests/Whiteout/StepFused.lean#L67) identify the four fixed-point thresholds, including the peak calculation and 21 terms per ray.

Rust reads six 64-bit words per move. [order](../../formal/tests/Whiteout/StepWords.lean#L25) puts the first three in the move draw and the last three in the dummy draw, least significant word first. The reference pair stores the dummy draw first. [tape_eq](../../formal/tests/Whiteout/StepWords.lean#L49) proves equality of expectations for any tape length under independent uniform words.

[single](../../formal/tests/Whiteout/StepMove.lean#L84) and [commute](../../formal/tests/Whiteout/StepLoop.lean#L49) handle both shifts and accumulated rejection. [exact_loop](../../formal/tests/Whiteout/StepLoop.lean#L103) proves equality including rejection while the implementation runs all 64 stages. [matches_at](../../formal/tests/Whiteout/StepResponse.lean#L37) specializes this to a ready start and exactly 64 pairs. [sampler](../../formal/tests/Whiteout/StepResponse.lean#L44) transports the law to the finite sampler of DR-052.

[bounded](../../formal/tests/Whiteout/StepCheck.lean#L18) gives response magnitude below \(2^{26}\) for a returned sample. [norms_eq](../../formal/tests/Whiteout/StepNorm.lean#L154) proves the 256-entry block sums and widened sum are exact, the total is below \(2^{79}\), and the word maximum has the right threshold comparisons. [filter_eq](../../formal/tests/Whiteout/StepCheck.lean#L53) equates the machine filter to the public cap, including the lift checks, maximum 234,183 and squared norm 913,991,147,879,040. [accepted](../../formal/tests/Whiteout/StepCap.lean#L85) proves the packed nibbles decode to the intended lift.

## From the response to the selected query

1. [pack_shift](../../formal/tests/Whiteout/StepSpin.lean#L156) and [native_path](../../formal/tests/Whiteout/StepResponse.lean#L87) give \(z=y+c\,s\) in the 22,036 native lanes for the original mask \(y\) and accepted lift \(c\). [Honest](../../formal/tests/Whiteout/StepMessage.lean#L48) requires alignment, decoding, the matrix image and the public quadratic value. Under these conditions [accepted_eq](../../formal/tests/Whiteout/StepMessage.lean#L77) proves equality of all 32 first-message words. [fusedRun](../../formal/tests/Whiteout/StepBinding.lean#L68) supplies the shared-oracle run. [referenceInstance](../../formal/tests/Whiteout/StepBinding.lean#L62) also fills the earlier reference interface.
2. [start_eq](../../formal/tests/Whiteout/StepBytes.lean#L135) factors the prepared prefix before the candidate. [layout](../../formal/tests/Whiteout/StepBytes.lean#L37) and [unique](../../formal/tests/Whiteout/StepBytes.lean#L44) cover 32 canonical little-endian field words followed by 32 nonce bytes. [query](../../formal/tests/Whiteout/StepBytes.lean#L183) identifies the 24 reply bytes and the state after three squeezed words for every nonce on a prepared prefix.
3. [probe_eq](../../formal/tests/Whiteout/StepSearch.lean#L79) connects the byte probes in `sigma/prover/nonce.rs` to the transcript oracle. [first_pass](../../formal/tests/Whiteout/StepSearch.lean#L28) and [fatal](../../formal/tests/Whiteout/StepSearch.lean#L20) characterize first success and exhaustion, including repeated nonces. [same_mean](../../formal/tests/Whiteout/StepSearch.lean#L53) matches the search to the prior shared-table observation for a fixed table and independent nonce draws.
4. [address_of_packet](../../formal/tests/Whiteout/StepFrame.lean#L46) recovers the request address and lift from the encoded packet. [Registered](../../formal/tests/Whiteout/StepLoad.lean#L45) fixes the adapter relation and the compressed residual and pad images. [pinned](../../formal/tests/Whiteout/StepLoad.lean#L63) and [seal_request](../../formal/tests/Whiteout/StepPacket.lean#L49) tie the prepared packet to that setup and to the rebuilt auxiliary commitments. [packet_bound](../../formal/tests/Whiteout/StepPacket.lean#L71) proves replay at a passing probe.

## Privacy boundary

[transport](../../formal/tests/Whiteout/StepKernel.lean#L25) specializes the previous shared-table comparison to the integer loop for honest inputs, a bounded test and query bounds \(q,b\) before and after the search. It permits the visible correction to depend on the witness. [create](../../formal/tests/Whiteout/StepSalt.lean#L49) compares a salted run with the simulator under the three setup marginals from DR-052 and [Live](../../formal/tests/Whiteout/StepSalt.lean#L31). For one create, at most 32 attempts and at most 256 probes per attempt, its bound is

\[
\frac{8192(q+b+8192)+32b}{2^{256}}+2^{-144}+2^{-317}.
\]

[AlignedAt](../../formal/tests/Whiteout/StepKernel.lean#L34) requires honesty, equality between the blinded linear term and the sampled pad, and a reference vector whose difference from the secret vanishes in both arguments of the quadratic form against every vector. [cross_eq](../../formal/tests/Whiteout/StepAccess.lean#L53) uses that last condition to remove the hidden term from the correction. These obligations apply on reachable salt histories and for every prior output specified by the channel. Instantiating them for the full adapter remains open. The statistical comparison uses a uniform random function. The deterministic replay proof makes no claim that Keccak is a uniform random function.

## Implementation evidence and remaining work

One instrumented `authorized_amount.create()` on Starstream `dd771974fe9b426eacb594e5179f4c36a6775d6d` with the experimental Nightstream adapter based on `02ebe4c7` accepted on one transport attempt and three work probes. The checker recomputed the rotations, Gram and response equations, compared decisions against the Rust thresholds, checked both norms and the lift, and compared the query, reply and eight prefix fields. A separate ledger process verified the exported transaction. This is one correctness check. It gives no performance estimate.

The Lean code models the equations and encodings. A proof about compiled Rust, the random generator, SIMD execution, scheduling, memory erasure or timing would require additional work. Packet encoding accepts a supplied completion. Proving that the opening producer used these response and product tables, proving full verification and deriving the hypotheses for every live capture remain separate obligations. The release and private history boundaries in DR-052 still apply.
