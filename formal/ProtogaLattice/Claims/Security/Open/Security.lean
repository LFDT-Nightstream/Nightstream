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
import ProtogaLattice.Implementation.Circuits.Gadgets.SpongeGen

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
variant R. Knowledge soundness is proved for the ideal scheme of variant R alone, whose refresh
circuit checks no certificate and whose final verifier is given every exported certificate, in
the random permutation model of the certificates (`VariantR.ideal_knowledgeSound_trace`). No
probability is proved for the deployed scheme, whose refresh circuit computes Poseidon2 and
whose final verifier reads no exported certificate. `two_slot_recursion_transfer` states that
the deployed scheme has an extractor of the kind the ideal scheme has. It is the heuristic step
of recursive proof composition and is unproved for every error below one.
`two_slot_ideal_sponge_collision` bounds the chance that a machine within a profile outputs a
collision outcome of that extractor, `VariantR.IsCollision`. `two_slot_sponge_collision` does not
state it: variant R hashes a larger state and has three more digests. It is unproved, and no
theorem derives from it the hypothesis of `VariantR.ideal_history_trace`. The cost of the ideal
scheme's extractor is `OpenCost.two_slot_ideal_extractor`.
-/

namespace ProtogaLattice.Claims.OpenSecurity

open ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame

export Exec.IVC.InteractiveGame (interactive_fold)
export Exec.IVC.AdaptiveFoldGame.FoldEvidence (adaptive_fold adaptive_evidence_reduction efficient_stage_extraction)
export Exec.IVC.AdaptiveFoldGame.PhysicalRecursiveStage (recursive_closure)
export Exec.TwoSlot.Coverage (two_slot_trace_coverage two_slot_schedule_enforced)
export Exec.IVC.LaneTwoSlotIVC (two_slot_fold_tree_coverage two_slot_additive_fold_knowledge)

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

/-- Collision resistance of the fixed sponges of variant R over a two-slot instance, for
machines within `attackCost`. The machine runs on the empty input with a uniform tape and wins
when its output decodes under `extraction` to a `VariantR.IsCollision`: a
`VariantR.SpongeCollision` of the state hash between inputs in range, or two different element
lists with one output of the pending sponge, of a kind's accumulator sponge or of the export
sponge. These are the collision outcomes of the ideal scheme's extractor. Every admitted machine
wins with probability at most `δ`. The instance is fixed and there is no seed. A machine that
holds a collision in its control would win on every tape, and no theorem here says which
profiles allow such a machine. The proposition is unproved. -/
def two_slot_ideal_sponge_collision {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    {X : Exec.IVC.LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} [Fact (Exec.NonSquare q r)]
    [NeZero N] {K : Type} [Field K] [Algebra (ZMod q) K] {cp ν lam l₂ sp tq ρ : ℕ}
    (R : X.VariantR K cp ν lam l₂ sp tq ρ)
    (extraction : Encoding (IdealExtraction R.types R.shape)) (attackCost : MachineProfile)
    (δ : ℚ) : Prop :=
  ∀ (bits : ℕ → ℕ) (A : Run bits), attackCost.Admits bits A →
    evidenceChance 0 A (fun _ output =>
      ∃ e, extraction.decode output = some e ∧ R.IsCollision e) ≤ δ

/-- The transfer of knowledge soundness from the ideal scheme of variant R to the deployed one,
for machines within `attackCost` and extractors within `extractCost`.

The instance `R` is the deployed scheme: each kind's step circuit is sound for its layout with
`VariantR.Certified` on Poseidon2, so a satisfying assignment of the refresh circuit holds a
certificate that the compiled verifier accepts on DR-008's fixed Poseidon2 permutation
`Duplex.poseidonZ q`, and each kind's compiled step is on the equation system of that kind's
deployed circuit (`Compiles`). These are the first three hypotheses of the proposition. For
every machine `A` within `attackCost` that runs on the empty input with a uniform tape, some
machine `E` within `extractCost` reads `A`'s tape and its own coins, and the probability of the
following event is at most `ε`: the output of `A` decodes under `claim` to a claim that the
deployed final verifier `VariantR.RAccepts` accepts on Poseidon2, and the output of `E` does not
decode under `extraction` to an extraction that is `VariantR.IdealValid` for that claim. A valid
extraction is the witnesses of a valid run from `z_0` to `z_n`, or a collision of a fixed sponge
on two different lists of elements. There is no seed and no permutation is sampled.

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

The proposition is a knowledge assumption and not a falsifiable one: it asserts an extractor
for every machine. A machine that holds a collision of a fixed sponge in its control would
return it on every tape and meet the proposition with no error, and no theorem here says which
profiles allow such a machine, so the content is in `extractCost`. The hypotheses on sizes of
`VariantR.ideal_knowledgeSound_trace` are not repeated here. The proposition is unproved for
every `ε` below one. -/
def two_slot_recursion_transfer {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    {X : Exec.IVC.LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} [Fact (Exec.NonSquare q r)]
    [NeZero N] {K : Type} [Field K] [Algebra (ZMod q) K] {ν lam l₂ sp tq ρ : ℕ}
    (R : X.VariantR K 4 ν lam l₂ sp tq ρ) (lay : ∀ kind, R.Layout kind)
    (claim : Encoding (Claim R.types (Protocols.TwoSlot.Slots X.shape.AccWitness × R.Final)))
    (extraction : Encoding (IdealExtraction R.types R.shape))
    (attackCost extractCost : MachineProfile) (ε : ℚ) : Prop :=
  (∀ kind, R.StepSound kind (lay kind) (R.Certified (Exec.Duplex.poseidonZ q))) →
    (∀ kind, R.StepRanged kind (lay kind)) → X.Compiles R.steps →
    ∀ (aBits : ℕ → ℕ) (A : Run aBits), attackCost.Admits aBits A →
      ∃ (eBits : ℕ → ℕ) (E : Run eBits), extractCost.Admits eBits E ∧
        advantage 0 (fun _ attackOutput extracted =>
          ∃ c, claim.decode attackOutput = some c ∧
            R.RAccepts (Exec.Duplex.poseidonZ q) c ∧
            ¬ ∃ e, extraction.decode extracted = some e ∧ R.IdealValid c e) A E ≤ ε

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
