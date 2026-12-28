# DR-044: Direct close, a final proof of variant R with no tail certificate and no lattice witness

Status: **Proposed**, 2026-12-26, pending the owner's acceptance and cryptographic review. Nothing here is implemented in Rust. Lean states the final proof, both final verifiers and the honest prover, and proves knowledge soundness of the ideal scheme, completeness of both verifiers, and the clear verifier's calls and proof size, at the deployed instance with 9 and with 10 children. It proves no probability for the deployed step circuits (section 8). The record concerns the two-slot scheme, which is outside deployed v1 (DR-027 governs v1).

The record marks where each claim comes from. "Lean" means the named declaration in `formal/` proves it. "Computed" means arithmetic on stated numbers. "Measured" means a run that another record reports. "Read" means the cited file says it. "Inferred" means this record derives it and nothing checks it.

## Summary

Variant R (DR-041) is an IVC with a constant state: each refresh circuit verifies the certificate of the fold it refreshes. Its final proof is not small. It holds a tail certificate and an accumulator's whole codeword for each kind, and a witness for each lattice slot, at most 419,573,410 elements of `ℤ_q` (Lean, `V1RProofSize`). The final output is meant to be one Akita argument of about 75 to 80 KB on the live benchmark. That argument has to prove a statement, and this record fixes the statement: the clear final verifier of the direct close.

The step circuits and the per-step scheme do not change. Only the final proof and the final verifier do.

Under the direct close nothing that the final verifier accepts depends on the lattice commitment. A fold verifier whose accumulator is never decided binds nothing. The proved and the heuristic security both rest on the hash certificates and Poseidon2 alone. The scheme as closed this way is hash-based, with a lattice fold that gives no assurance, unless the optional slot check of DR-043 is added.

| | |
|---|---|
| What the final proof holds | The last running instance and side state; for each kind its pending steps, at most 64, each with its public input and its full circuit assignment; the last step with its public input and assignment; for each kind with a hash accumulator, the accumulator, the message of its codeword and the Merkle paths of 134 positions (Lean, `DirectClose`, `DirectCloseProof`) |
| What it does not hold | Tail certificates, accumulator codewords, lattice slot witnesses, a fresh instance, a fold proof |
| What the verifier checks | The digests open the state hash and the pending and accumulator digests; each uncertified step's circuit is satisfied by its assignment at its public input; the last public input's output half is the claimed state's hash; each hash accumulator passes the spot-check decider; the depth caps and `n < q` (Lean, `DirectCloseClaim.Checks`, `VariantR.DirectCloseAccepts`, `directCloseAccepts_iff`) |
| What it does not check | The last lattice fold, and the two lattice accumulators (section 2, limitation 2) |
| Opened positions a kind | 134, the least number for which this closed form of the bound is below `2^-54` (Lean, `rDirectError_values`). 133 gives a bound above `2^-54`. The step-error terms, not the spot term, set the level |
| Knowledge soundness, ideal scheme | Below a `2^-54` share of the permutations at `2^64` queries and at most `2^49` exported certificates a kind; the bound is above `2^-55` at every export bound (Lean, `V1RDirectCloseSound`, `V1RDirectCloseSoundTen`) |
| Completeness | The ideal verifier accepts the honest prover on every function on the sponge's states, and the clear verifier of the deployed circuits accepts it on Poseidon2; the prover is a function of the run (Lean, `V1RDirectCloseIdealComplete`, `V1RDirectCloseComplete`, and both at 10 children) |
| Calls of one clear verification | At most 1,403,359 permutation calls: 637 for the digests and 701,361 for each kind's decider (Lean, `V1RDirectCloseVerifier`). The verifier with tail certificates makes 129,153,736 (Lean, `V1RVerifierCalls`) |
| Size of an accepted clear proof | At most 287,366,797 elements of `ℤ_q`, about 2.14 GiB at 8 bytes an element (Lean, `V1RDirectCloseVerifier`; the bytes are computed) |
| The deployed scheme | No probability is proved. Its knowledge soundness is the open proposition `two_slot_direct_close_transfer` (section 8) |
| The Akita argument | DR-045 specifies its game and counts its output. This record does not (section 7) |

## Problem

- **True IVC is kept.** The state is constant and every refresh verifies a certificate in its circuit. That is variant R's per-step scheme and it stays as it is (DR-041, section 7).
- **The final proof must end as one Akita argument of about 75 to 80 KB.** The live Starstream create submits 77,698 B (measured, `crates/pgl-starstream/live/README.md`, as DR-043 cites it). DR-043 puts a compression argument in place of the two lattice slot witnesses and estimates 92 to 104 KB for it, above that size, and it leaves the hash accumulators' deciders in the proof (DR-043, sections 5 and 6).
- **So the final verifier has to ask for less.** The Akita argument can only be small if the statement it proves has no tail certificate to verify, no lattice decider to run and no large decider of a hash accumulator (inferred). When this record was written no size estimate or measurement of an Akita argument existed for this statement, whose main table is about `2^28` cells against the `2^24` of the measured benchmark; DR-045 has the later count and measurements. This record defines such a final verifier and proves what it gives.

## Decision

### 1. What the final proof holds

For a run of `n ≥ 1` steps the final proof is `DirectCloseProof`: the last running instance `U_n` with its side state, and a `DirectClose` (Lean, `Spec/IVC/Scheme/DirectClose.lean`).

- **Pending steps.** For each kind, the steps since the kind's last refresh: each one's public input and its full circuit assignment, in order. There are at most `cap = 64` a kind.
- **The last step.** Its public input and its assignment, held apart from the pending lists. The kind of the last step is read from the schedule of `U_n`.
- **Hash accumulators.** For each kind that has one, the accumulator instance, the message `w` of its codeword and a spot opening: one Merkle path for each opened position (Lean, `CompiledStep.SpotOpening`).

The pending steps and the last step are the uncertified steps: no refresh circuit has verified a certificate for them. The verifier with tail certificates covers them with one certificate a kind. The direct close gives their assignments instead.

### 2. What the final verifier checks

The clear final verifier is `VariantR.DirectCloseAccepts` (Lean, `Spec/IVC/Scheme/TwoSlotRDirectClose.lean`). A claim of no step is accepted when its two states are equal and it has no proof. For a claim with a proof it checks the following (Lean, `directCloseAccepts_iff`).

1. `n < q` and `n ≥ 1`.
2. The last public input's output half is `hash(vk, n, z_0, z_n, U_n)`. Earlier links are forced up to collisions of the fixed sponges for the steps whose circuits are checked in the clear, and in the ideal model for the certified steps, so they are not checked again.
3. Both slot depths of `U_n` are within the cap.
4. The public inputs of each kind's pending steps open the kind's pending digest in the side state, and each accumulator opens the kind's accumulator digest.
5. Every uncertified step's assignment satisfies its kind's compiled constraint system at its public input.
6. Each kind's accumulator passes the spot-check decider `CompiledStep.spotDecideM` at 134 positions, and each pending list has at most 64 steps.

It does not run the last fold and it does not decide the lattice accumulators. The step circuit of the next step runs the fold verifier of a step, and the last step's circuit is checked in the clear by item 5, but the lattice accumulators of `U_n` are never opened, so those fold verifiers bind nothing. Section "What Lean proves" states this as limitation 2.

### 3. The ideal model and the extractor

Three questions were settled before the proof was written.

- **(a) What the ideal direct-close proof is, and whether the extractor still gets every step.** The ideal claim is the clear claim and each kind's exported certificates in full (Lean, `VariantR.DirectCloseIdealClaim`, `DirectCloseIdealAccepts`). The ideal verifier also checks that the certificates' statements open the kind's export digest and verifies each of at most `bound kind` of them on the permutation. The extractor is the walk of the existing ideal scheme, `IdealScheme.walk`, started from `DirectClose.start`: its queue is each kind's uncertified steps with their assignments, already in hand, and its accumulators are those of the proof with the witness that the spot opening names (Lean, `IdealScheme.directExtraction`, `directStart_inv`, `directExtraction_valid`). It reaches every step: the uncertified ones are read off the proof and the certified ones come from the certificates, as before.
- **(b) Whether the spot decider's soundness composes with the trace extractor.** It does. The bad event of each kind's decider is counted on the same trace as the certificates' events, that of the adversary followed by the verifier (`logGame A (directCheckM bound)`), at the adversary's and the verifier's queries (Lean, `direct_good_of_not_bad`, `card_spotBadOn_le`, `Protocols.IVC.directClose_knowledgeSound_trace`).
- **(c) Whether the chain needs more of the last accumulator than the spot check gives.** It does not. The chain asks that the last accumulator's word is near the code (`AccNear`), and an accepted spot check off the bad event gives exactly that for the word `encode w` of the opened message (Lean, `near_of_spotDecideM`, `SpotOpening.witness`). The chain is unchanged.

The ideal and the clear verifier read one state and one final proof: the ideal one accepts a claim with certificates exactly when the clear one accepts the claim and the certificates are within the bound, verify and open the export digests (Lean, `directCloseIdealAccepts_iff`).

### 4. The number of opened positions

A decider draws its positions by hashing the accumulator and the message from its own capacity. The two capacities are `directCloseRoot` of the kind over the parameter words: DR-008's tag of the label `certificate/direct-close/light` or `/refresh` under the certificates' domain, with the indices 6 and 7 after the five of a certificate. They differ from each other, from the five capacities of a certificate and from `Duplex.rootOf` of every tag (Lean, `directCloseRoot_injective`, `directCloseRoot_ne_certRoot`, `directCloseRoot_ne_rootOf`).

The error of the ideal direct close in closed form is `rDirectError` (Lean, `tests/V1R/DirectCloseNumbers.lean`): each kind's step error once, the four tree terms, and each kind's spot-check term `N · rSpotRate t` at `N` queries in all. The density of a decider's bad lists is `((2^25 − 15,728,640 − 1)/2^25 · (1 + 2^25/q))^t` for `t` positions: a word outside the radius agrees with the committed one on fewer than `2^25 − 15,728,640` positions.

- At `t = 134`, `2^64` queries of the adversary and `2^49` exported certificates a kind the bound is below `2^-54` (Lean, `rDirectError_values`).
- At `t = 133` and the same queries and certificates it is above `2^-54` (Lean, same theorem). So 134 is the least count for this closed form. The level `2^-54` is set by the step-error terms of the bound, not by the spot term (inferred from the form of `rDirectError`).
- At `t = 134` it is above `2^-55` at every export bound (Lean, same theorem). These are values of the bound and no attack is shown.

The study before this record guessed 137. The proved number is 134.

### 5. Completeness

The honest prover is a function of the run: `VariantR.proveDirectWith` on the run of the existing explicit prover `runWith`, with `directExportsWith` for the certificates of the ideal verifier (Lean, `Spec/IVC/Scheme/TwoSlotRDirectClose.lean`). The assignments are those the step circuits' layouts write, and each spot opening is `CompiledStep.spotOpen` of the accumulator's witness. Both verifiers accept it (Lean, `directClose_complete_explicit`, `directClose_ideal_complete_explicit`, `directClose_complete_poseidon`), and the prover hands the ideal verifier one certificate for each refresh fold (Lean, `directClose_exports_explicit`).

At the deployed instance: the ideal verifier accepts on every function on the sponge's states, and the clear verifier of the deployed circuits accepts on Poseidon2 (Lean, `V1RDirectCloseIdealComplete`, `V1RDirectCloseComplete`, and `…Ten`). Both hold on the reference block for a run of every length in range, and a run of 66 steps has one refresh fold (Lean, `V1RDirectCloseIdealNonVacuous`, `V1RDirectCloseNonVacuous`, `refreshCount_r`).

### 6. The clear verifier as one counted computation

`VariantR.directCloseVerifierM` computes the digests on the fixed sponge and then runs the two deciders (Lean, `Proofs/IVC/Scheme/TwoSlotRDirectCloseCalls.lean`).

- **Bridge.** `DirectCloseAccepts` accepts a claim on `O` exactly when `directCloseVerifierM` returns a true proposition, with the fixed sponge answering its calls of the fixed sponge and `O` the deciders' calls (Lean, `directCloseAccepts_iff_verifierM`). No hypothesis is asked of the sponge, since no fold verifier runs.
- **Calls.** At most 1,403,359 on every claim of any number of steps: 637 for the digests, the count of the verifier with tail certificates, and 701,361 for each decider. A decider absorbs the accumulator's 248 elements and the message's `2^21` elements of the degree-4 extension in 699,071 calls, squeezes 134 positions in 12, and takes 17 calls for each of the 134 paths of 16 steps (Lean, `V1RDirectCloseVerifier`, `rSpotCalls_values`).
- **Size.** An accepted proof holds at most 287,366,797 elements of `ℤ_q`: 3,989 for the running instance and the side state; for each kind 64 pending steps of 8 public elements and an assignment of `2^21`, an accumulator of 248, a message of `2^23` base elements and 134 paths of 192 elements; and the last step (Lean, `V1RDirectCloseVerifier`, `rDirectProofBound`). The 129 assignments are 270,532,608 of it (computed).
- **Outside the call count.** Evaluating the constraint system on up to 129 assignments, encoding each message at the opened positions, evaluating each accumulator's claim on its message, the kind's parameter digest, the tags, and the final comparisons (Lean docstring of `RDirectCloseVerifier`, which lists them).

Neither number reads the number of children.

### 7. What the Akita stage is given

The statement for the later stage is `DirectCloseAccepts` on Poseidon2, in the form of the counted computation of section 6. This record does not specify that stage; DR-045 does. Its size is not a theorem, and nothing here measures it. The 75 to 80 KB is the size of the live benchmark's argument for another statement (measured, as DR-043 cites it), and it is the target that the stage has to meet, not a result.

### 8. The deployed scheme

The deployed refresh circuit computes Poseidon2, and the clear verifier reads no exported certificate. So the ideal theorem is about another instance, as in DR-041, section 8. Knowledge soundness of the deployed step circuits with the clear direct close is stated as an open proposition, `two_slot_direct_close_transfer`: the sibling of `two_slot_recursion_transfer` with `DirectCloseAccepts` in place of `RAccepts`, the same six hypotheses, a seventh that each decider opens at least 134 positions, the same three conclusions before the bound (the compiled steps are sound within the named error, ε is not negative, and the attack profile admits an honest machine), and the same experiment over a sampled seed (Lean, `Proofs/IVC/Scheme/TwoSlotRDirectCloseTransfer.lean`). Without the seventh the proposition is false for a decider with no opened position. The conclusion at the deployed instance is the statement `V1RDirectCloseDeployedKnowledgeSoundStatement`, which no theorem proves. The seven hypotheses and the soundness of the compiled steps hold at the deployed instance, and there the proposition holds exactly when ε is not negative, the attack profile admits an honest machine and that statement holds (Lean, `V1RDirectCloseTransferPremises`, `V1RDirectCloseTransferGives`). That is non-vacuity of the hypotheses. It does not prove the proposition. Since DR-045 the targets `V1RDirectCloseCompressionDeployed` and `V1RDirectCloseCompactDeployed` take it as a hypothesis.

## Alternatives

- **Keep the tail certificates.** Rejected: the verifier with tail certificates makes 129,153,736 calls, 129,152,006 of them for the two certificates and the two hash deciders (Lean, `RVerifierCalls`), and it reads each accumulator's whole codeword. The assignments in the clear need no permutation call.
- **Decide the hash accumulators in full.** Rejected: the full decider reads the whole codeword, `2^25` elements of the extension a kind. The spot check reads the message and 134 positions, and the chain needs only that the word is near the code (section 3, c).
- **Decide the lattice accumulators with DR-043's argument inside the same final proof.** Left optional. The one probability theorem does not read the lattice final check, and DR-043's own estimate is above the size target. DR-043 remains the full check for a deployment that wants it.
- **One decider capacity for both kinds.** Rejected: separate capacities keep the two deciders' transcripts apart at no cost, and the bound counts the two among at most 8 capacities.
- **Check every link of the output chain in the final verifier.** Not needed: only the last public input is compared with the claimed state's hash, and the earlier links follow from the circuits and the pending digests.

## What Lean proves, and what it does not

Proved, with no hypothesis beyond those stated (`#audit_axioms` reports `propext`, `Classical.choice` and `Quot.sound` alone):

A run on the schedule holds one rest witness at each refresh step, which runs no step of the application (DR-046). `direct_close_ideal_application_sound` and `direct_close_complete_application` restate the soundness and completeness below for the application's own run, of exactly n − `restCount` cap n steps.

| Claim (`Claims/TwoAccumulator/DirectClose.lean`) | Statement |
|---|---|
| `direct_close_ideal_knowledge_sound` | The share of the permutations on which the ideal direct close accepts and the extractor returns neither a run on the schedule nor a collision of a fixed sponge is at most `directError` at the adversary's and the verifier's queries |
| `direct_close_ideal_history_sound` | With a bound `ε` on the share with a collision, at most `directError + ε` with no run on the schedule |
| `direct_close_ideal_accepts_iff` | The ideal verifier accepts exactly when the clear one does and the certificates are within the bound, verify and open the export digests |
| `direct_close_complete_explicit`, `direct_close_ideal_complete_explicit` | Both verifiers accept the honest prover as a function |
| `direct_close_accepts_iff_verifier` | The clear verifier is the counted computation |
| `direct_close_verifier_calls` | Its calls are at most `directCloseCalls` |
| `direct_close_proof_size` | An accepted proof holds at most `directProofBound` elements |

| Target at the deployed instance (`tests/V1R/`) | Statement |
|---|---|
| `V1RDirectCloseSound`, `V1RDirectCloseSoundTen` | Below `2^-54` at `2^64` queries and at most `2^49` exported certificates a kind; above `2^-55` at every export bound; and the form with `ε` |
| `V1RDirectCloseIdealComplete`, `…Ten` | The ideal verifier accepts `rProveDirectIdealAt` with `rDirectExportsAt` on every function `O` |
| `V1RDirectCloseComplete`, `…Ten` | The clear verifier of the deployed circuits accepts `rProveDirectAt` on Poseidon2 |
| `V1RDirectCloseIdealNonVacuous`, `V1RDirectCloseNonVacuous`, `…Ten` | Both hold on the reference block for a run of every length in range |
| `V1RDirectCloseVerifier`, `…Ten` | The bridge, 1,403,359 calls and 287,366,797 elements |
| `V1RDirectCloseTransferPremises`, `V1RDirectCloseTransferGives` | The open proposition's hypotheses at the deployed instance |

Limitations:

1. **No probability for the deployed scheme.** The theorem is for the ideal scheme: the refresh circuit checks no certificate, the final verifier is given every exported certificate and reads all of them, and the certificates and the two deciders share a random permutation. The deployed scheme's knowledge soundness is the open proposition `two_slot_direct_close_transfer`. It is a knowledge assumption, no theorem proves it at an error below one at an instance that meets its hypotheses, and the heuristic step now covers one more use of Poseidon2 as the ideal permutation: the drawing of the opened positions.
2. **The lattice fold gives no assurance.** The final verifier does not run the last fold and opens neither lattice accumulator. Each step circuit runs the fold verifier of the step before it, but an accumulator that is never decided binds nothing. The proved and the heuristic security both rest on the hash certificates and Poseidon2 alone: the scheme as closed this way is hash-based. `V1RDirectCloseSound`, like `V1RIdealSound`, has no hypothesis on the lattice fold, the commitment key or Module-SIS, so the theorem does not weaken. What is lost is the check itself: the verifier with tail certificates ran the lattice decider on both slot witnesses, and this one does not. DR-043's compression argument is the optional full check.
3. **No zero knowledge.** The final proof holds the assignments of up to 129 steps in the clear. Anything hidden has to come from the Akita stage, and nothing here states it.
4. **The bound is on the extractor's failure, not on accepting a false claim**, and collisions of the fixed Poseidon2 sponges are outcomes of the extractor. The share `ε` of collisions is a hypothesis (`OpenSecurity.two_slot_ideal_sponge_collision`).
5. **The bound covers at most `2^49` exported certificates a kind**, so runs of at most `65 · 2^49` steps, and its closed form is proved up to `2^66` queries in all. The ideal verifier's own calls, between `2^62` and `2^63` at that bound, are inside it.
6. **134 is the least count for this closed form of the bound.** The step-error terms set the level `2^-54`, not the spot term. A sharper analysis could allow fewer positions. No attack at 133 is shown.
7. **The call count leaves work out.** It counts permutation calls. Evaluating the constraint system on up to 129 assignments of `2^21` elements over `2^26` rows each is the larger part of the verifier's work, and it is outside the count (section 6).
8. **The size is a count field by field.** No encoding of the whole proof is given, and no Rust exists.
9. **The Akita output's size is not a theorem.** Every size of an Akita argument in the records is a measurement or an estimate (DR-028, DR-043). None is for this statement.
10. **The extractor's running time is not bounded.** `OpenCost.two_slot_ideal_extractor` is the open cost of the ideal scheme's walk, and none is stated for this one.

## Ways this could be wrong, for a reviewer

- The clear verifier checks the compiled constraint system `(R.steps kind).step.system` on the assignment. Check that an implementation evaluates that system, with the kind read from the schedule of `U_n` for the last step.
- The last step is held apart from the pending lists and its kind comes from the field `previous` of the schedule of `U_n`. Check that a refresh step as the last step leaves the pending list of the refreshed kind as the circuit does.
- The spot opening carries the message, and the verifier encodes it at the opened positions. Check that an implementation does not accept paths against a codeword that it is handed.
- The deciders' capacities use the indices 6 and 7 under the certificates' domain. Check them against Rust's tag derivation when it exists.
- The closed form takes at most 8 capacities and `2^66` queries. A change of either needs the numbers again.

## Open

1. **The Akita stage**: DR-045 states its game, its knowledge under `OpeningKnowledge` and a count of its output. A setup at the deployed layout and a measurement of the whole argument are open there.
2. **The statement's size.** The clear verifier evaluates up to 129 circuits of `2^26` rows and absorbs two messages of `2^23` base elements. Whether an argument for it meets the size and the prover's memory is not known.
3. **`two_slot_direct_close_transfer`.**
4. **Rust**: the final proof's wire format, the prover and the verifier.
5. **Whether to add DR-043's slot check** to the same final argument.

## Sources

- This project: DR-008, DR-028, DR-041, DR-043. Lean: `Spec/IVC/Scheme/DirectClose.lean`, `Spec/IVC/Scheme/TwoSlotRDirectClose.lean`, `Proofs/IVC/Scheme/DirectClose.lean`, `Proofs/IVC/Scheme/TwoSlotRDirectClose.lean`, `Proofs/IVC/Scheme/TwoSlotRDirectCloseCalls.lean`, `Proofs/IVC/Scheme/TwoSlotRDirectCloseTransfer.lean`, `Claims/TwoAccumulator/DirectClose.lean`, `tests/V1R/DirectCloseNumbers.lean`, `tests/V1R/TwoSlotRDirectClose.lean`, `tests/V1R/TwoSlotRDirectCloseRun.lean`, `tests/V1R/TwoSlotRDirectCloseTen.lean`, `tests/V1R/TwoSlotRDirectCloseVerifier.lean`, `tests/V1R/TwoSlotRDirectCloseTransfer.lean`.
- The extractor's walk follows ePrint 2023/1646, Section 6.3, Theorem 6.5, as DR-041 cites it.
