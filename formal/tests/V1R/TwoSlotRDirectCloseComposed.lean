import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseComposed
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseComplete
import tests.V1R.TwoSlotRDirectCloseCompression
import tests.V1R.TwoSlotRDirectCloseTen
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the direct close's game and the ideal extractor in one experiment

Decision records: `paper/decisions/DR-044-direct-close.md`,
`paper/decisions/DR-045-direct-close-compression.md`. The composed bound of
`Proofs.IVC.Scheme.TwoSlotRDirectCloseComposed` at the ideal step circuits of variant R, with
challenges in `F_q[u]/(u^2 − 2)` and 134 positions a kind.

* `rDirectCloseComposed_of`: the bound at any number of children and any layouts whose step
  circuits are sound and ranged.
* `V1RDirectCloseComposed`, `V1RDirectCloseComposedTen`: **at the deployed words and tags with
  9 and with 10 children.**
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseComposed

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.HashTree ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR
  ProtogaLattice.Tests.TwoSlotRInstance ProtogaLattice.Tests.TwoSlotRSteps
  ProtogaLattice.Tests.TwoSlotRRun ProtogaLattice.Tests.TwoSlotRIdeal
  ProtogaLattice.Tests.TwoSlotRNonVacuity ProtogaLattice.Tests.TwoSlotRIdealRun
  ProtogaLattice.Tests.TwoSlotRTen ProtogaLattice.Tests.TwoSlotRIdealTen
  ProtogaLattice.Tests.TwoSlotRProverExplicit ProtogaLattice.Tests.DirectCloseNumbers
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseRun
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompression
open ProtogaLattice.RoK.PermQuery

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

attribute [local instance high] neZero_64

local notation "Q" => Params.v1Modulus

/-- **The composed bound of the direct close's game and the ideal direct close**, for variant R
`R` at its sizes and the layouts `L`, with 134 positions a kind.

Take a setup `S σ` of the compression game on every permutation `σ` of the certificates and the
deciders, with sizes of at most 300. Take an experiment `I` of at most `n ≤ 2^64` forward and
backward queries to `σ`, the experiment's own, of which the game's verifier asks none, that on
each `σ` is a run of the state-restoration experiment of `(S σ).game` with `queries`
restorations, and a bound of at most `2^49` exported certificates a kind.

* **Ideal openings.** The probability, over a uniform `σ` and the verifier's coins, that the
  experiment ends with an accepted transcript, the prover's exported certificates for the
  transcript's clear claim are within the bound, verify on `σ` and open the export digests, and
  the extractor of `directExtractionOf` on the experiment's queries and the ideal verifier's
  calls returns neither a valid run from `z_0` to `z_n` nor a collision of a fixed Poseidon2
  sponge (`ExtractionFails`), is at most `queries / 2^119 + rDirectError` at 134 positions and
  `n` queries plus the ideal verifier's.
* `rDirectError` there is below `2^−54`.
* **Akita's openings.** Under `OracleOpeningKnowledge` for these games and that event with the
  error `εAkita`, each prover has the event with probability at most
  `queries / 2^119 + rDirectError + εAkita`.

No setup is constructed here, and `εAkita` has no number. -/
def RDirectCloseComposedFor {children : ℕ} {hK : children + 1 < 2 ^ 32} {params : List ℕ}
    {seed : List UInt8} {circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)} {B : Block Q 4}
    {T : V1Tags} {Ms : CircuitKind → SideGadget} {lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)}
    {words : Slots (List ℕ)} (tags : List ℕ)
    (L : ∀ kind, (rScheme children hK params seed circuits B T Ms lays words).Layout kind) :
    Prop :=
  let R := rScheme children hK params seed circuits B T Ms lays words
  ∀ (S : ∀ σ : Perm (Block (ZMod Q) 12 4),
      R.DirectCloseCompression (rSpot tags) σ (Fq2 Q 2)),
    (∀ σ, (S σ).bundleDegree ≤ 300) →
    (∀ σ V β g,
      ((S σ).batches V β g).n + ((S σ).batches V β g).d + ((S σ).batches V β g).members ≤ 300) →
    (∀ σ, (S σ).lanes + (S σ).values + 2 ≤ 300) →
    ∀ (Y : Type) (res : Y → Option (Option (R.CloseTranscript (rSpot tags) (Fq2 Q 2))))
      (claimOf : Y → R.DirectCloseIdealClaim (rSpot tags)) (n queries : ℕ), n ≤ 2 ^ 64 →
    ∀ bound : CircuitKind → ℕ, (∀ kind, bound kind ≤ 2 ^ 49) →
      (∀ I : Interaction (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4) Y,
        I.QueryBound n →
        (∀ σ, Interaction.Plays (answer σ) res I (restore (S σ).game queries [])) →
        Interaction.share (fun σ : Perm (Block (ZMod Q) 12 4) => answer σ) I
            (R.ExtractionFails L rStepCode (rStepCorrector RField) bound res claimOf) ≤
          queries * (1 / 2 ^ 119) +
            ((rDirectError 134 (bound .light) (bound .refresh)
              (n + rDirectCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ)) ∧
      rDirectError 134 (bound .light) (bound .refresh)
        (n + rDirectCalls 134 (bound .light) (bound .refresh)) < 1 / 2 ^ 54 ∧
      ∀ (Real : Type) (winsOf : Real → ℝ) (εAkita : ℝ),
        OracleOpeningKnowledge (fun σ : Perm (Block (ZMod Q) 12 4) => answer σ) res
            (fun σ => (S σ).game) winsOf
            (R.ExtractionFails L rStepCode (rStepCorrector RField) bound res claimOf) n queries
            εAkita →
          ∀ real, winsOf real ≤ queries * (1 / 2 ^ 119) +
            ((rDirectError 134 (bound .light) (bound .refresh)
              (n + rDirectCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) + εAkita

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

theorem rDirectCloseComposed_of (L : ∀ kind, (𝐑).Layout kind)
    (sound : ∀ kind, (𝐑).StepSound kind (L kind) fun _ _ => True)
    (ranged : ∀ kind, (𝐑).StepRanged kind (L kind)) : RDirectCloseComposedFor tags L := by
  intro S bundle fresh main Y res claimOf n queries hn bound hb
  have fits (σ : Perm (Block (ZMod Q) 12 4)) : (S σ).Fits (1 / 2 ^ 119) :=
    DirectCloseCompression.Fits.of_sizes (S σ) three_hundred_le (by norm_num)
      (by change 134 + 134 + 2 ≤ 300; norm_num) (bundle σ) (fresh σ) (main σ)
  have ideal (I : Interaction (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4) Y)
      (hI : I.QueryBound n)
      (plays : ∀ σ, Interaction.Plays (answer σ) res I (restore (S σ).game queries [])) :=
    DirectCloseCompression.composed_extraction bound
      (fun A hA => (rDirect_sound children hK params seed circuits B T Ms lays words tags L
        sound ranged A hA hn bound hb).1) S fits res claimOf I hI queries plays
  have hcalls : rDirectCalls 134 (bound .light) (bound .refresh) ≤
      rDirectCalls 134 (2 ^ 49) (2 ^ 49) := rDirectCalls_mono (hb .light) (hb .refresh)
  refine ⟨ideal, lt_of_le_of_lt (rDirectError_mono (hb .light) (hb .refresh)
    (Nat.add_le_add hn hcalls)) rDirectError_values.2.1, fun Real winsOf εAkita akita real => ?_⟩
  obtain ⟨I, hI, plays, simulated⟩ := akita real
  exact simulated.trans (add_le_add_left (ideal I hI plays) _)

end Scheme

/-- The statement of `V1RDirectCloseComposed` at a parameter list, a seed and any five tags. -/
def V1RDirectCloseComposedAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 314309 + B.rows.length ≤ 2 ^ 26 →
    RDirectCloseComposedFor params
      (rIdealLayout 9 nine_children params seed circuits B T lays words)

theorem v1RDirectCloseComposedAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseComposedAt params seed T := fun circuits B lays words _ =>
  rDirectCloseComposed_of 9 nine_children params seed circuits B T _ lays words params _
    (fun kind => rIdealStep_sound 9 nine_children params seed circuits B T lays words
      (rIdeal_refresh params seed circuits B T).2 (by norm_num) (by omega) kind)
    (rIdealStep_ranged 9 nine_children params seed circuits B T lays words)

/-- **The direct close's compression game composed with the ideal direct close, in one
experiment over the permutation and the coins, with 9 children.** At the deployed words and
tags and the ideal step circuits of `V1RDirectCloseSound`, for a block whose rows from row
314,309 end within `2^26`: `RDirectCloseComposedFor` at the ideal layouts. The term
`queries / 2^119` is the game's, `rDirectError` below `2^−54` is the ideal direct close's at the
experiment's queries, and `εAkita` is the opening's.

Scope. The step circuits are the ideal ones, whose refresh circuit exports a certificate's
statement and checks none: the extractor is the ideal scheme's. The event names the exported
certificates, which the game does not bind. The experiment's queries are the prover's:
`Interaction.Plays` counts no query as a move of the game. The setup on every `σ` is an
idealised register; the deployed register is on Poseidon2, where the statement is the open
proposition `OpenSecurity.two_slot_direct_close_transfer`. -/
def V1RDirectCloseComposed : Prop :=
  AtDeployed V1RDirectCloseComposedAt

theorem v1RDirectCloseComposed : V1RDirectCloseComposed := fun _ _ =>
  v1RDirectCloseComposedAt _ _ _

/-- The statement of `V1RDirectCloseComposedTen` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseComposedTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 332901 + B.rows.length ≤ 2 ^ 26 →
    RDirectCloseComposedFor params
      (rIdealLayout 10 ten_children params seed circuits B T lays words)

theorem v1RDirectCloseComposedTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseComposedTenAt params seed T := fun circuits B lays words _ =>
  rDirectCloseComposed_of 10 ten_children params seed circuits B T _ lays words params _
    (fun kind => rIdealStep_sound 10 ten_children params seed circuits B T lays words
      (rIdeal_refresh_ten params seed circuits B T).2 (by norm_num) (by omega) kind)
    (rIdealStep_ranged 10 ten_children params seed circuits B T lays words)

/-- **The same with 10 children**, for a block whose rows from row 332,901 end within
`2^26`. -/
def V1RDirectCloseComposedTen : Prop :=
  AtDeployed V1RDirectCloseComposedTenAt

theorem v1RDirectCloseComposedTen : V1RDirectCloseComposedTen := fun _ _ =>
  v1RDirectCloseComposedTenAt _ _ _

end ProtogaLattice.Tests.TwoSlotRDirectCloseComposed

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseComposed.rDirectCloseComposed_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseComposed.v1RDirectCloseComposedAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseComposed.v1RDirectCloseComposed
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseComposed.v1RDirectCloseComposedTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseComposed.v1RDirectCloseComposedTen
#audit_axioms ProtogaLattice.Compression.Game.Interaction.prob_nonneg
#audit_axioms ProtogaLattice.Compression.Game.Interaction.prob_le_one
#audit_axioms ProtogaLattice.Compression.Game.Interaction.prob_mono
#audit_axioms ProtogaLattice.Compression.Game.Interaction.prob_or_le
#audit_axioms ProtogaLattice.Compression.Game.Interaction.prob_eq_zero
#audit_axioms ProtogaLattice.Compression.Game.Interaction.exists_computation
#audit_axioms ProtogaLattice.Compression.Game.Interaction.Plays.prob_not_le
#audit_axioms ProtogaLattice.Compression.Game.Interaction.composed
#audit_axioms ProtogaLattice.Compression.Game.Interaction.composed_restore
#audit_axioms ProtogaLattice.Compression.Game.Interaction.share_composed_restore
#audit_axioms ProtogaLattice.Compression.Game.OracleOpeningKnowledge.transfer
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.extraction_share_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompression.composed_extraction
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.composed_knowledge
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.composed_knowledge_real
