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
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectClosePoseidonTermsSeeded
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseIdealLaneTransfer
import ProtogaLattice.Proofs.Compression.Commit.Extraction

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

`two_slot_fold_tree_coverage` and `two_slot_additive_fold_knowledge` are the obligations on one
fold of `LaneTwoSlotIVC`. Both take the instance, its relations' bounds and the machine classes
as parameters and are stated for a fixed key, with no seed. `two_slot_fold_tree_coverage` is the
step from trees of the fold to `Assumption1`. `TwoAccumulator.assumption1_of_tree_coverage`
proves that it is sufficient at a Module-SIS bound of at least `Params.TwoSlot.refreshNode K`.
`two_slot_additive_fold_knowledge` is a knowledge assumption and not a falsifiable one.
`TwoAccumulator.knowledge_sound_of_additive_fold` is conditional on it. Both are unproved for an
extractor that has to find its output. `TwoAccumulator.tree_coverage_of_kernel` and
`TwoAccumulator.additive_fold_of_kernel` show that each holds with no error once the extractor's
budget pays for one hardwired kernel vector of the key.

`TwoAccumulator.certificate_knowledge_sound` takes neither of the two. Its open cost obligation
is `OpenCost.two_slot_certificate_extractor`. `two_slot_sponge_collision` bounds the chance that
a machine within a profile outputs its collision outcome, `LaneTwoSlotIVC.SpongeCollision`, for a
fixed instance. It is unproved for every profile and every bound below one.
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
composition and is unproved for every error below one. `two_slot_ideal_sponge_collision` bounds
the chance that a machine within a profile outputs one of those collisions.
`two_slot_sponge_collision` does not state it: variant R hashes a larger state and has three
more digests. It is unproved, and no theorem derives from it the hypothesis of
`VariantR.ideal_history_trace`. Both sample a 32-byte seed that is in the parameter words of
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
in `Proofs.IVC.Scheme.TwoSlotRDirectCloseTransfer`, with the same seven hypotheses, an eighth
that each spot-check decider opens at least 134 positions, and the same experiment, and is
unproved for every error below one.

`two_slot_direct_close_poseidon_terms_seeded` is the obligation of DR-045's game with drawn
positions past the first refresh, on the setup's own permutation. It is stated in
`Proofs.IVC.Scheme.TwoSlotRDirectClosePoseidonTermsSeeded`. A 32-byte seed keys a family of
instances and is in the parameter words of every tag, a machine within the profile `attackCost`
computes the prover's tree from the seed and a tape (`Restorer.Computes`), every tree has at
most `n` restorations and `m` queries, and the mean over a uniform seed and tape of the lift's
probabilities of `AnchoredExtractionFails` and of `CoinCollisionExtracted` on that permutation
is at most `ε n m`. It is an assumption of the kind of collision resistance of the seeded
Poseidon2 sponge with the heuristic step of recursive composition, and no proof of it is
possible while the closing lane arithmetises Poseidon2. It holds at `ε = 2` and is unproved
below. `TwoAccumulator.direct_close_coin_seeded_prover_open` is conditional on it. The form with
no seed and no machine, `two_slot_direct_close_poseidon_terms`, is not exported: one tree that
holds a collision of a fixed sponge refutes it (`DirectCloseCoin.terms_false_of_one_tree`).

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
sponges. Its event names no extractor, so it is not open to the objection against
`two_slot_direct_close_poseidon_terms_seeded`, which is expected false and is kept until its
targets are removed. It holds at `ε = 1` at a profile that prints an accepted family. No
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
within a profile `attack` computes from a 32-byte seed and a tape, it returns a solution
with probability at most `δ attack n`. It is unproved, and `δ` is assumed and not derived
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
export Exec.IVC.LaneTwoSlotIVC (two_slot_direct_close_poseidon_terms_seeded)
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

/-- Collision resistance of the fixed state sponge and digest sponge of a two-slot instance, for
machines within `attackCost`. The machine runs on the empty input with a uniform tape and wins
when its output decodes under `pair` to two hash inputs that are a
`LaneTwoSlotIVC.SpongeCollision`: both in range, with one state hash, and with one output of the
state sponge or of the digest sponge on two different element lists. Every admitted machine wins
with probability at most `δ`. The instance is fixed and there is no seed. A machine that holds a
collision in its control would win on every tape, and no theorem here says which profiles allow
such a machine. The proposition is unproved. -/
def two_slot_sponge_collision {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    (X : Exec.IVC.LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) [Fact (Exec.NonSquare q r)] [NeZero N]
    (pair : Encoding (HashInput X.types × HashInput X.types)) (attackCost : MachineProfile)
    (δ : ℚ) : Prop :=
  ∀ (bits : ℕ → ℕ) (A : Run bits), attackCost.Admits bits A →
    evidenceChance 0 A (fun _ output =>
      ∃ a b, pair.decode output = some (a, b) ∧ X.SpongeCollision a b) ≤ δ

/-- Collision resistance of the fixed sponges of variant R, for machines within `attackCost`,
over a family of instances that a sampled seed keys.

`X` and `R` give a two-slot instance and variant R's parameters for each seed. There are three
hypotheses. Each instance's parameter words are `base` and then the seed's bytes. Every tag
below is DR-008's `Duplex.tag` of a label, these words and a pattern, so the seed is in the
input of all of them. Each instance's state hash has at least one output element, `0 < w`. And
`q ≤ 2^64`, so an element fits one 8-byte word. The experiment samples a uniform 32-byte seed,
as `adaptive_ivc` does, and runs the machine on the seed with a uniform tape. The machine wins
when its output is the bits of the 8-byte words of `a ++ b`, for two different lists `a` and `b`
of field elements of one length that one of the scheme's sponges absorbs and on which it gives
one output: the state sponge at `stateTag` with `w` output elements on the `stateElems` of two
hash inputs, the lattice accumulator's digest sponge on two `digestInput`s, the pending sponge
on two `pendInput`s, a kind's accumulator sponge on two `accInput`s of that kind, or the export
sponge on two `expInput`s, each of the last four with 4 output elements. Every admitted machine
wins with probability at most `δ`.

Why the last two hypotheses. With `w = 0` the state hash has no output, every two different
lists have one hash, and the proposition would be false for every `δ` below one. With
`q > 2^64` two elements can have one 8-byte word, so the code would not determine the lists.

The output is read by this one fixed code and not by an encoding that is a parameter, because a
decoder that is chosen with the seed can return a collision on every string. The two lists have
one length because the sponge does not pad: a list and the same list with zeros after it can
have one hash. The lists are inputs that the sponge absorbs in the scheme and not any two lists
of field elements, so the proposition does not ask for collision resistance on inputs that no
hash of variant R is computed on. It still asks more than the extraction needs: a state
collision of `VariantR.SpongeCollision` is also between hash inputs in range with one state
hash, and neither is asked here.

Scope. A machine that prints a constant wins only on the seeds whose tag is the one of the
collision it holds, so a collision in the control does not give `δ = 1`. That rests on the
seed's share of each tag: no theorem here bounds how many seeds have one tag under SHAKE256,
and a table of collisions pays one entry a tag. A machine that guesses may win, so nothing is
claimed at `δ = 0`. For a family that does not meet the first hypothesis the proposition says
nothing: with tags that do not depend on the seed, one collision in the control wins on every
seed. The deployed v1 instance is a family of this form: its parameter words are a base list
and then its seed's bytes (`v1Instance_params` and `V1RTransferPremises` in
`tests/V1R/TwoSlotRTransferPremises.lean`). A deployment that fixes
its seed is one seed of this experiment, so the bound is an average over seeds and not a
statement about that deployment. The proposition is unproved for every profile
and every `δ` below one, and no theorem derives from it the hypothesis of
`VariantR.ideal_history_trace`. -/
def two_slot_ideal_sponge_collision {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    [Fact (Exec.NonSquare q r)] [NeZero N] {K : Type} [Field K] [Algebra (ZMod q) K]
    {cp ν lam l₂ sp tq ρ : ℕ}
    (X : List UInt8 → Exec.IVC.LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ) (base : List ℕ)
    (attackCost : MachineProfile) (δ : ℚ) : Prop :=
  (∀ seed, (X seed).params = base ++ seed.map UInt8.toNat) → (∀ seed, 0 < (X seed).w) →
    q ≤ 2 ^ 64 →
    ∀ (bits : ℕ → ℕ) (A : Run bits), attackCost.Admits bits A →
      evidenceChance 32 A (fun seed output =>
        ∃ a b : List (Fin q), output = seedBits (Exec.Duplex.bytesOfElems (a ++ b)) ∧
          a.length = b.length ∧
          ((Exec.Duplex.HashCollision (X seed).sponge (R seed).stateTag (X seed).w a b ∧
              ∃ x y, a = (R seed).stateElems x ∧ b = (R seed).stateElems y) ∨
            (Exec.Duplex.HashCollision (X seed).sponge (X seed).digestTag 4 a b ∧
              ∃ x y, a = (X seed).digestInput x ∧ b = (X seed).digestInput y) ∨
            (Exec.Duplex.HashCollision (X seed).sponge (R seed).pendTag 4 a b ∧
              ∃ x y, a = (R seed).pendInput x ∧ b = (R seed).pendInput y) ∨
            (∃ kind, Exec.Duplex.HashCollision (X seed).sponge ((R seed).accTag kind) 4 a b ∧
              ∃ x y, a = (R seed).accInput kind x ∧ b = (R seed).accInput kind y) ∨
            (Exec.Duplex.HashCollision (X seed).sponge (R seed).expTag 4 a b ∧
              ∃ kind x y, a = (R seed).expInput kind x ∧ b = (R seed).expInput kind y))) ≤ δ

/-- Knowledge soundness of the deployed scheme of variant R up to collisions of its fixed
sponges, for machines within `attackCost` and extractors within `extractCost`, over a family of
instances that a sampled seed keys. The name is kept from an earlier statement. The proposition
transfers nothing: it states the deployed scheme's knowledge soundness outright with a free
`ε`, and nothing in it refers to the ideal scheme or to its bound.
`VariantR.ideal_knowledgeSound_trace` is evidence for it and not a premise.

`X` and `R` give a two-slot instance and variant R's parameters for each seed, and each `R seed`
is the deployed scheme. The seven hypotheses, the first two and the last four for every seed:
the instance's parameter words are `base` and then the seed's bytes, so the seed is in the input
of every tag of a fixed sponge; the state hash has at least one output element, `0 < w`;
`q ≤ 2^64`, so an element fits one 8-byte word and the fixed code below determines the lists it
writes; each kind's step circuit is sound for its layout with `VariantR.Certified` on Poseidon2, so a
satisfying assignment of the refresh circuit holds a certificate that the compiled verifier
accepts on DR-008's Poseidon2 `Duplex.poseidonZ q`, a function on the sponge's states that is a
permutation at v1's `q`; the layouts read depths below `q`; each kind's compiled step is on the
equation system of that kind's deployed circuit (`Compiles`); and each kind's compiled step is
sound within `err kind` on a random permutation (`SoundWithin`), as
`VariantR.ideal_knowledgeSound_trace` assumes.

The experiment. Fixed before the adversary: the family, `base`, the encodings of claims,
`depth`, both profiles and the Poseidon2 permutation, which is never sampled. Sampled: a uniform
32-byte seed, as in `adaptive_ivc`, and the two machines' tapes. The adversary `A` runs on the
seed with a uniform tape. The extractor `E` is chosen after `A` and reads the seed, `A`'s tape
and its own coins. The probability of the following event is at most `ε`: the output of `A`
decodes under `claim seed` to a claim of at most `depth` steps that the deployed final verifier
`VariantR.RAccepts` accepts on Poseidon2, and the output of `E` is neither of two strings. The
first is the bits of the 8-byte words of the witnesses of a run on the schedule of the claim's
length from `z_0` to `z_n` (`VariantR.ScheduledRun`): an application step at each light step and
a rest at each refresh step. The second is the bits of the 8-byte words of `a ++ b` for a collision of
a fixed sponge as in `two_slot_ideal_sponge_collision`: two different lists of one length that
the state, digest, pending, accumulator or export sponge absorbs in the scheme, with one output
at the seed's tags.

Without the second hypothesis the proposition would hold for a reason that is no extraction:
with `w = 0` every two different inputs of the state hash collide, and an extractor that
prints two of them is right on every seed. `V1RTransferPremises`
(`tests/V1R/TwoSlotRTransferPremises.lean`) proves that the seven hypotheses hold together at
the deployed v1 instance, which its seed keys, with one `err` for all seeds, so the proposition
is not empty there. `V1RTransferGives` in the same file adds that at that instance the
proposition holds exactly when its conclusion does, and writes the conclusion out as
`V1RDeployedKnowledgeSound`.
That is a fact about the hypotheses. It does not prove the proposition and nothing assumes it.

This is the standard heuristic step of recursive proof composition. It cannot be proved in the
random permutation model: the deployed refresh circuit computes the permutation, so its
equation system is not defined for a permutation that is sampled after the circuit is fixed.
The ideal and the deployed scheme use different refresh circuits, and hence different equation
systems: the ideal refresh circuit has no verifier block, and the certificates of the ideal
scheme are for the ideal systems while those of the deployed scheme are for the deployed ones.
So `VariantR.ideal_knowledgeSound_trace` over the ideal circuits is a statement about another
instance, and no theorem relates the two. The deployed final verifier reads no exported
certificate, and no theorem turns an accepted deployed claim into the certificates that
`VariantR.idealAccepts_of_rAccepts` takes as a hypothesis.

Scope, one check a sentence. An extractor that prints a constant collision is right only on
the seeds whose tag is the collision's, since the seed is in every tag and the output is read
by a fixed code, so a collision in the control gives no `ε` below one. An adversary that prints
a constant accepted claim is accepted only where the claim's state hashes are those of the
seed's tags, or at the claim of no step, whose run is the empty one; and an extractor
chosen after it may hold that one claim's witnesses, which is what `depth` and `extractCost`
pay for. `ε = 0` needs an extractor that finds a run or a collision at every seed within
`extractCost`, and `ε` below one fails only for an adversary within `attackCost` that finds
accepted claims with neither, so no counting argument forces `ε` to `0` or to `1`. The bound on
the steps is needed: an accepted deployed claim exists for every number of steps below `q` at
v1's sizes (`V1RCompleteNonVacuous`), the first string holds one witness a step, and the
extractor's budget is fixed. The hypothesis `SoundWithin` keeps the proposition from being
asserted of a compiled verifier that accepts everything, but `err` is free and no `ε` is tied
to it: at an `err` of one or more it holds of every compiled step, so the content is in an
`err` and an `ε` stated together. The encodings `claim` are parameters and nothing is asked of
them: a decoder chosen with the seed can read one string as an accepted claim with no valid
run wherever one exists, so the proposition has meaning only for encodings that one machine
computes. For a family that does not meet the first hypothesis the proposition says nothing.
The deployed v1 instance meets it, and a deployment that fixes its seed is one seed of this
experiment.

The proposition is a knowledge assumption and not a falsifiable one: it asserts an extractor
for every machine. The hypotheses on sizes of `VariantR.ideal_knowledgeSound_trace` are not
repeated here. The proposition is unproved for every `ε` below one. -/
def two_slot_recursion_transfer {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    [Fact (Exec.NonSquare q r)] [NeZero N] {K : Type} [Field K] [Fintype K] [DecidableEq K]
    [Algebra (ZMod q) K] {ν lam l₂ sp tq ρ : ℕ}
    (X : List UInt8 → Exec.IVC.LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (R : ∀ seed, (X seed).VariantR K 4 ν lam l₂ sp tq ρ)
    (lay : ∀ seed kind, (R seed).Layout kind) (base : List ℕ)
    (C₀ : RoK.Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (err : Protocols.TwoSlot.CircuitKind → ℕ → ℝ)
    (claim : ∀ seed, Encoding
      (Claim (R seed).types (Protocols.TwoSlot.Slots (X seed).shape.AccWitness × (R seed).Final)))
    (depth : ℕ) (attackCost extractCost : MachineProfile) (ε : ℚ) : Prop :=
  (∀ seed, (X seed).params = base ++ seed.map UInt8.toNat) → (∀ seed, 0 < (X seed).w) →
    q ≤ 2 ^ 64 →
    (∀ seed kind,
      (R seed).StepSound kind (lay seed kind) ((R seed).Certified (Exec.Duplex.poseidonZ q))) →
    (∀ seed kind, (R seed).StepRanged kind (lay seed kind)) →
    (∀ seed, (X seed).Compiles (R seed).steps) →
    (∀ seed kind, ((R seed).steps kind).SoundWithin C₀ ec 12 (err kind)) →
    ∀ (aBits : ℕ → ℕ) (A : Run aBits), attackCost.Admits aBits A →
      ∃ (eBits : ℕ → ℕ) (E : Run eBits), extractCost.Admits eBits E ∧
        advantage 32 (fun seed attackOutput extracted =>
          ∃ c, (claim seed).decode attackOutput = some c ∧ c.steps ≤ depth ∧
            (R seed).RAccepts (Exec.Duplex.poseidonZ q) c ∧
            ¬ ((∃ ws : List (Fin (X seed).ww → Fin q),
                extracted = seedBits (Exec.Duplex.bytesOfElems (ws.flatMap List.ofFn)) ∧
                  ws.length = c.steps ∧ (R seed).ScheduledRun Protocols.TwoSlot.base c.z0 ws ∧
                  ws.foldl (R seed).scheme.step c.z0 = c.zn) ∨
              ∃ a b : List (Fin q), extracted = seedBits (Exec.Duplex.bytesOfElems (a ++ b)) ∧
                a.length = b.length ∧
                ((Exec.Duplex.HashCollision (X seed).sponge (R seed).stateTag (X seed).w a b ∧
                    ∃ x y, a = (R seed).stateElems x ∧ b = (R seed).stateElems y) ∨
                  (Exec.Duplex.HashCollision (X seed).sponge (X seed).digestTag 4 a b ∧
                    ∃ x y, a = (X seed).digestInput x ∧ b = (X seed).digestInput y) ∨
                  (Exec.Duplex.HashCollision (X seed).sponge (R seed).pendTag 4 a b ∧
                    ∃ x y, a = (R seed).pendInput x ∧ b = (R seed).pendInput y) ∨
                  (∃ kind,
                    Exec.Duplex.HashCollision (X seed).sponge ((R seed).accTag kind) 4 a b ∧
                      ∃ x y, a = (R seed).accInput kind x ∧ b = (R seed).accInput kind y) ∨
                  (Exec.Duplex.HashCollision (X seed).sponge (R seed).expTag 4 a b ∧
                    ∃ kind x y,
                      a = (R seed).expInput kind x ∧ b = (R seed).expInput kind y)))) A E ≤ ε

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
