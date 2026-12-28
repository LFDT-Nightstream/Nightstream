import ProtogaLattice.Proofs.History.Extraction.Physical.RecursiveStage
import ProtogaLattice.Implementation.Compression.Game.CheckpointOpening
import ProtogaLattice.Proofs.Compression.Transfer.AdmittedTransfer
import ProtogaLattice.Proofs.IVC.Scheme.WitnessKnowledge
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Machine.Cost
import ProtogaLattice.Proofs.Folding.Lane.Extraction.FoldEvidence
import ProtogaLattice.Proofs.Folding.TwoSlot.Coverage
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotLongRun
import ProtogaLattice.Spec.IVC.Scheme.TwoSlotCertificateRange
import ProtogaLattice.Spec.IVC.Scheme.TwoSlotR
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Target
import ProtogaLattice.Implementation.Circuits.Gadgets.SpongeGen
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseTransfer
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseIdealLaneTransfer
import ProtogaLattice.Proofs.Compression.Commit.Extraction
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRTransfer

/-!
# Open computational security obligations for the v1 fold

The v1 specification (§1) requires at least 100 bits of end-to-end computational soundness for
the deployed verifier. This target remains open. The obligations below retain their resource
and advantage parameters so a composition proof can charge reduction losses and derive the
work required for a stated probability of accepting a false execution.

Finite-resource analogues of HyperNova Definitions 7 and 29 under DR-018 (A1–A4). The clear-history
experiment samples a uniform 32-byte seed. The deployed compressed verifier fixes its registered seed. SPEC §4.4 fixes the seed length. Each profile bounds
finite control, the supplied random tape and mean machine transitions. The fixed-hash and fixed-setup evidence theorems use the canonical opening codec.
`FoldEvidence` supplies their proved budget instances and the depth-64 adaptive evidence reduction.
Other codecs and numerical budgets remain parameters of these targets.

`CompressedHistoryTransfer` bounds real loss using existential path evidence.
`CompressedOneStepTransfer` uses opening, replay and collision losses. `CompressedFileBudget`
charges the serialized output length. `RegisteredDeterministic` uses endpoint reachability.
`AkitaRootHistoryLoss` supplies the root cancellation decomposition. `AkitaRootOracleComparison`
and `AkitaQueryTransfer` bound its cancellation term through a root-oracle comparison or a coupled
query log. Their outer transfer conclusions only assert existence of a strategy. None supplies
its stage admission. The admitted targets below additionally cover a caller-specified reference
verifier and retain the selected strategy's stage for the compressed-history theorem.

`two_slot_trace_coverage` and `two_slot_schedule_enforced` are the obligations of the
two-accumulator refresh. Both take the verifier of frames and terminal states as a parameter,
since deployed v1 has one slot and no such verifier. `TwoAccumulator.scheme_schedule_enforced`
proves `two_slot_schedule_enforced` for the two-slot scheme's verifier. The proposition stays
here for any other verifier of frames. `two_slot_trace_coverage` is unproved for the scheme's
verifier. Coverage counts only claims on the deterministic schedule.
`TwoAccumulator.coverage_needs_verifier` and `TwoAccumulator.empty_run_covered` show that it
fails for a verifier that accepts everything and holds for one that accepts only the empty run.
It states that its error is not negative and that the prover's profile has a machine, so it is
false at a profile with no control and at a negative error
(`TwoAccumulator.trace_coverage_false_of_no_control`, `trace_coverage_false_of_neg`).

`two_slot_fold_tree_coverage` and `two_slot_additive_fold_knowledge` are the obligations on one
fold of `LaneTwoSlotIVC`. Both take the instance, its relations' bounds and the machine classes
as parameters and are stated for a fixed key, with no seed. `two_slot_fold_tree_coverage` is the
step from trees of the fold to `Assumption1`. `TwoAccumulator.assumption1_of_tree_coverage`
proves that it is sufficient at a Module-SIS bound of at least `Params.TwoSlot.refreshNode K`.
`two_slot_additive_fold_knowledge` is a knowledge assumption and not a falsifiable one.
`TwoAccumulator.knowledge_sound_of_additive_fold` is conditional on it. Both are unproved for an
extractor that has to find its output. `TwoAccumulator.tree_coverage_of_kernel` and
`TwoAccumulator.additive_fold_of_kernel` show that each holds with no error once the extractor's
budget pays for one hardwired kernel vector of the key. The class of
`two_slot_additive_fold_knowledge` is over profiles and stages, and
`TwoAccumulator.additive_fold_classes` proves the assumption at such a class that holds any
given stage, through that kernel vector. Each of the two states that its error is not negative
and that its class has a member, an admitted fold adversary or a stage that one machine
computes, so each is false at the empty class and at a negative error
(`TwoAccumulator.tree_coverage_false_of_empty`, `tree_coverage_false_of_neg`,
`additive_fold_false_of_empty`, `additive_fold_false_of_neg`).

`TwoAccumulator.certificate_knowledge_sound` takes neither of the two. Its open cost obligation
is `OpenCost.two_slot_certificate_extractor`. `two_slot_sponge_collision` bounds the chance that
a machine within a profile outputs its collision outcome, `LaneTwoSlotIVC.SpongeCollision`, for a
fixed instance. No theorem proves it at a bound below one. It states that the bound is not
negative and that the profile has a machine, so it is false at a profile with no control and at
a negative bound (`TwoAccumulator.sponge_collision_false_of_no_control`,
`sponge_collision_false_of_neg`).
`TwoAccumulator.certificate_history_sound` is conditional on a bound of that kind for the
adversary followed by the extractor, and no theorem derives that bound from
`two_slot_sponge_collision`. No proposition here states a succinct final verifier.

`two_slot_recursion_transfer` and `two_slot_ideal_sponge_collision` are the obligations of
variant R. Knowledge soundness is proved for the ideal scheme of variant
R alone, whose refresh circuit checks no certificate and whose final verifier is given every
exported certificate, in the random permutation model of the certificates
(`VariantR.ideal_knowledgeSound_trace`). No probability is proved for the deployed scheme, whose
refresh circuit computes Poseidon2 and whose final verifier reads no exported certificate.
`two_slot_recursion_transfer` states the deployed scheme's knowledge soundness up to collisions
of its fixed sponges, with a free error. It transfers nothing by its statement: the ideal
theorem is evidence for it and not a premise. It is the heuristic step of recursive proof
composition, and no theorem proves it at an error below one at an instance that meets its
hypotheses. It states four things after its six hypotheses: the compiled steps are sound within
the named error on a random permutation, its own error is not negative, the adversary's profile
has an honest machine, and the bound. So it is false at a profile with no control, at a negative
error and at a step error that the compiled steps do not meet, a negative one among them
(`TwoAccumulator.recursion_transfer_false_of_no_control`, `recursion_transfer_false_of_neg`,
`recursion_transfer_false_of_unsound`). `two_slot_ideal_sponge_collision` bounds
the chance that a machine within a profile outputs one of those collisions.
`two_slot_sponge_collision` does not state it: variant R hashes a larger state and has three
more digests. No theorem proves it at a bound below one, and no theorem derives from it the
hypothesis of `VariantR.ideal_history_trace`. Both sample a 32-byte seed that is in the parameter words of
every tag, as `adaptive_ivc` samples its seed, and both read a machine's output by one fixed
code: for a fixed instance a machine that holds one collision in its control would meet the
first with no error and break the second with certainty, and so would a decoder that returns a
collision on every string. Both take that the state hash has an output element and that
`q ≤ 2^64`, and both name collisions between inputs that the scheme's sponges absorb.
`two_slot_sponge_collision` of variant L is still stated for a fixed
instance and has that defect. No theorem composes the two into a bound with no collision
outcome. The separation of a certificate's five capacities from each other and from the tags of
the scheme's other hashes is not listed here: it is the condition `VariantR.TagsSeparated`
(`Spec.IVC.Scheme.TwoSlotRTags`), which `V1RTagSeparation`
(`tests/V1R/TwoSlotRTagSeparation.lean`) proves at the v1 instance with its certificate tags.
The cost of the ideal scheme's extractor is `OpenCost.two_slot_ideal_extractor`.

`two_slot_direct_close_transfer` is the sibling of `two_slot_recursion_transfer` for DR-044's
direct close, the final verifier with no tail certificate and no lattice witness. It is stated
in `Proofs.IVC.Scheme.TwoSlotRDirectCloseTransfer`, with the same six hypotheses, a seventh
that each spot-check decider opens at least 134 positions, the same four conclusions and the
same experiment. No theorem proves it at an error below one at an instance that meets its
hypotheses, and it is false at the same three places
(`LaneTwoSlotIVC.direct_close_transfer_false_of_no_control`,
`direct_close_transfer_false_of_neg`, `direct_close_transfer_false_of_unsound`).

No proposition on the two terms of DR-045's game with drawn positions is exported. The form
at one instance, `two_slot_direct_close_poseidon_terms`, is refuted by one tree that holds a
collision of a fixed sponge (`DirectCloseCoin.terms_false_of_one_tree`). The form over a
sampled seed and a machine-bounded prover was exported and is deleted
(`paper/decisions/DR-048-ideal-closing-lane.md`): its class of provers was over injective
codes of the game's moves, which do not exist at the table game of v1, so it held there of no
prover, and with a class that is not empty it is expected false.

`two_slot_direct_close_compressed_transfer` is the obligation of the deployed step circuits
with the interactive table game of the deployed register past the first refresh, recorded in
`paper/decisions/DR-048-ideal-closing-lane.md`. It is stated in
`Proofs.IVC.Scheme.TwoSlotRDirectCloseIdealLaneTransfer`. A 32-byte seed keys a family of
instances and is in the parameter words of every tag, a machine within the profile `attackCost`
prints the prover's tree from the seed and a tape (`Restorer.Prints`), every tree has at most
`n` restorations, and the mean over a uniform seed and tape of the probability that the game
with drawn positions accepts a claim with no valid run of the application is at most `ε n`.
It also states that `ε` is not negative and that the class holds a family that the game
accepts with probability 1 on claims with a valid run, so it is false at a profile whose class
is empty and at a negative `ε`. It states that soundness outright and transfers nothing: the
bound over a uniform permutation for the ideal step circuits and the ideal closing lane
(`DirectCloseCoin.composed_certified_ideal`, `V1RDirectCloseIdealLaneKnowledge`) is evidence
for it and not a premise. It is not the soundness of the final output: the game's messages are
the two tables, and no theorem composes it with the opening argument of `opening_assumption`,
with the step to a proof that is not interactive, or with collision resistance of the fixed
sponges. Its event names no extractor: an honest prover of a valid run does not cause it. It
holds at `ε = 1` at a profile that prints an accepted family. No
theorem proves it at a smaller `ε` with a profile that prints an honest family.

`Compression.opening_assumption` is not exported here: it is not connected to the final
proof. It is the candidate obligation on the opening argument of a protocol whose first
message holds a committed table (`Compression.Committed`), recorded in
`paper/decisions/DR-047-opening-argument-assumption.md` and stated in
`Proofs.Compression.Commit.Extraction` in the shape of ePrint 2026/1983 (revision of
2026-11-23), Theorem 10.45, about the extraction experiment of Definition 10.15
(`Game.experiment`). It is about one rewinding strategy that the statement names. For a
protocol in the published shape, whose ideal game dooms a first message and a table outside
the application relation and whose ideal check accepts wherever the named row holds, the
strategy reruns every family of state-restoration provers with at most `n` restorations at
most `2 (n + 2) tree` times in expectation and fails, with probability at most
`(n + 1) (εopen + ∑ es) + δsetup`, to return a relaxed opening of the first commitment whose
table has the relation, or a solution for the seed's key. Against a family that one machine
within a profile `attack` prints from a 32-byte seed and a tape, at codes that the statement
names (`Restorer.Codes`), it returns a solution with probability at most `δ attack n`. The
codes are free: the third bound is on the families whose moves the named decoder reads, and at
a decoder that reads nothing it asks nothing (`solver_pair_of_unread`). It is unproved, and `δ` is assumed and not derived
from Module-SIS. The strategy is a free object: the cited extractor is not a Lean definition,
and for the strategy that picks a witness by choice the proposition is soundness and no more
(`chooser_pair_iff_sound`). It holds when `δsetup` is at least one (`opening_assumption_one`),
and it is false for an opening argument that accepts everything, for every strategy
(`accepting_not_assumption`). The opening argument is a parameter of the protocol: no
verifier of the committed game of the final proof is defined in Lean, the protocol of the
direct close is not in the published shape (`DirectCloseCoin.committedFirst_not_inShape`), so
the proposition holds of it for every argument and every number
(`DirectCloseCoin.committedFirst_assumption_vacuous`), and no theorem takes the proposition
as a hypothesis. It is meant to replace `Game.OpeningKnowledge`, `OracleRestoreKnowledge`
and `LiftedOpeningKnowledge`, which are stated over a free type of provers and a free
winning function and are about no defined experiment. Their callers still take them.
-/

namespace ProtogaLattice.Claims.OpenSecurity

open ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame

export Exec.IVC.InteractiveGame (interactive_fold)
export Exec.IVC.AdaptiveFoldGame.FoldEvidence (adaptive_fold adaptive_evidence_reduction efficient_stage_extraction)
export Exec.IVC.AdaptiveFoldGame.PhysicalRecursiveStage (recursive_closure)
export Exec.TwoSlot.Coverage (two_slot_trace_coverage two_slot_schedule_enforced)
export Exec.IVC.LaneTwoSlotIVC (two_slot_fold_tree_coverage two_slot_additive_fold_knowledge)
export Exec.IVC.LaneTwoSlotIVC (two_slot_direct_close_transfer)
export Exec.IVC.LaneTwoSlotIVC (two_slot_sponge_collision two_slot_ideal_sponge_collision
  two_slot_recursion_transfer)
export Exec.IVC.LaneTwoSlotIVC (two_slot_direct_close_compressed_transfer)

/-- Witnesses-only security of the final v1 clear-decider verifier for all accepted claims up to
the specified depth. The attacker chooses the fitting block and statement after seeing setup. -/
def adaptive_ivc (depth : ℕ) (wire : Wire) (attackCost extractCost : MachineProfile)
    (ε : ℚ) : Prop :=
  ∀ (aBits : ℕ → ℕ) (A : Run aBits), attackCost.Admits aBits A →
    ∃ (eBits : ℕ → ℕ) (E : Run eBits), extractCost.Admits eBits E ∧
      advantage 32 (missingHistory wire depth) A E ≤ ε

/-- Legacy A2 event `collisionWins`. Both counters are below q, the inputs differ and
their digests agree. Neither input key is required to equal the selected setup key.
`KeyedStateHash.state_hash_advantage` requires the left key to match. Its accumulator
branch still hashes accumulator words without a key. For the legacy framed event,
`PrimitiveSecurity.state_hash_profile_limit` gives δ ≥ 1 when control covers the evidence
width plus 14 and time covers n+2 at every input length. -/
def state_hash_advantage (wire : Wire) (attackCost : MachineProfile)
    (δ : ℚ) : Prop :=
  ∀ (bits : ℕ → ℕ) (A : Run bits), attackCost.Admits bits A →
    evidenceChance 32 A (collisionWins wire) ≤ δ

/-- A3 at the chain's Module-SIS bound. A solver that sees the seed may choose its application.
[Paper 2, Theorem 10.2](https://github.com/anthropics/formal-math/blob/487d55985d80f85f6b749248c513ec43eae38336/lattices/PaperDefs/P02.lean#L437-L447)
requires a solver on uniformly sampled matrices. Relating these experiments requires accounting for
the public seed and the solver’s resources. -/
def msis_advantage (wire : Wire) (attackCost : MachineProfile)
    (δ : ℚ) : Prop :=
  ∀ (bits : ℕ → ℕ) (A : Run bits), attackCost.Admits bits A →
    evidenceChance 32 A (solutionWins wire) ≤ δ

open ProtogaLattice.Compression.Game ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Exec.Circuit

attribute [local instance] fact_nonSquare_v1

/-- Legacy strategy-existence bound for a fixed registered setup. Transfer the chance that a budgeted prover submits accepted
compressed bytes with a false history to the ideal game. The supplied verifier returns the very
runs it verified. `CompressedTransferSupport.on_file` assumes an accepted file with no valid
history, control at least its bit length plus 14, and time at least n+2 at every input length n.
Under transfer it forces ideal success plus ε to be at least one. The deployed seed is pinned. -/
def compressed_opening_transfer {ℓz k : ℕ} (h8 : 4 + 4 < 2 ^ ℓz)
    (seed : Fin 32 → UInt8) (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Exec.Span)
    (S : CompressSetup (v1Runs h8 (List.ofFn seed) B spans))
    (verify : List Bool → Option (Runs (v1Runs h8 (List.ofFn seed) B spans)))
    (c : Fin k) (attackCost : MachineProfile) (queries : ℕ) (ε : ℝ) : Prop :=
  CompressedOpeningTransfer h8 seed B spans S verify c attackCost queries ε


/-- Legacy strategy-existence bound for hypothetical multi-seed compressed opening transfer sampling the 32-byte setup seed uniformly inside the
experiment and requiring non-trivial verifier acceptance on every seed. Unlike the fixed-seed
target `compressed_opening_transfer`, a single hardcoded forgery at one seed has mass `2^-256`
rather than `1`, and `fun _ _ => none` cannot satisfy the predicate. -/
def seeded_compressed_opening_transfer {ℓz k : ℕ} (h8 : 4 + 4 < 2 ^ ℓz)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Exec.Span)
    (S : (seed : Fin 32 → UInt8) → CompressSetup (v1Runs h8 (List.ofFn seed) B spans))
    (verify : (seed : Fin 32 → UInt8) → List Bool → Option (Runs (v1Runs h8 (List.ofFn seed) B spans)))
    (c : Fin k) (attackCost : MachineProfile) (queries : ℕ) (ε : ℝ) : Prop :=
  SeededCompressedOpeningTransfer h8 B spans S verify c attackCost queries ε

export Exec.IVC.Lane.AdmittedTransfer (admitted_compressed_opening_transfer seeded_admitted_compressed_opening_transfer)

end ProtogaLattice.Claims.OpenSecurity
