import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRSlotCompressionRun
import tests.V1R.TwoSlotRSlotCompression
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the compressed final verifier that runs the slot argument

Decision record: `paper/decisions/DR-043-slot-compression.md`. `CompressedAccepts` reads the
slot argument's result from the claim, where the prover wrote it. The final verifier of
`Proofs.IVC.Scheme.TwoSlotRSlotCompressionRun` runs the argument's verifier, and its result is
the run's. Here it is at the deployed instance of variant R.

* `rClearClaim`: a clear claim exists, so the verifier's game is defined.
* `RSlotCompressionRun`, `V1RSlotCompressionRun`, `V1RSlotCompressionRunTen`: **knowledge and
  completeness of the running verifier at the deployed instance** with 9 and with 10 children.
-/

namespace ProtogaLattice.Tests.TwoSlotRSlotCompressionRun

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot ProtogaLattice.RoK
  ProtogaLattice.Compression ProtogaLattice.Compression.Game ProtogaLattice.Compression.Verifier
  ProtogaLattice.Exec ProtogaLattice.Exec.Compress ProtogaLattice.Exec.Compress.Lane
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR ProtogaLattice.Exec.Circuit
  ProtogaLattice.Tests.TwoSlotClosed ProtogaLattice.Tests.AccumulationCompiledV1
  ProtogaLattice.Tests.CertTagsR ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.TwoSlotRInstance ProtogaLattice.Tests.TwoSlotRSlotCompression

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

local notation "Q" => Params.v1Modulus

/-- A clear claim of no step exists at variant R's sizes. -/
instance rClearClaim (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (T : V1Tags) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) :
    Nonempty (rSlotScheme children hK params seed circuits B T lays words).ClearClaim :=
  ⟨⟨0, default, default, none⟩⟩

/-- **The compressed final verifier of variant R that runs the slot argument**, at `children`
children. At a parameter list, a seed and five tags, take any circuits, block, lane layouts and
lane words, variant R over them, a setup `S` of the slot argument that fits with error at most
`2^−121`, and a permutation `O`. The verifier's game is `VariantR.finalGame`: the prover names
the clear parts of the final proof, the slot argument's verifier runs, and the verifier accepts
when the other checks of `RAccepts` pass and the argument accepted the running instance that
the last fold returns.

* **Knowledge with ideal openings.** A prover with `queries` queries in the state-restoration
  experiment makes the verifier accept a claim that the deployed final verifier `RAccepts`
  rejects on `O` with the slot witnesses read from the argument's table with probability at
  most `queries / 2^121`.
* **Knowledge with Akita's openings.** Under DR-028's `OpeningKnowledge` for this game and the
  event `RunForged`, with the error `εAkita`, each prover makes the verifier accept a claim
  that no slot witnesses make `RAccepts` accept with probability at most
  `queries / 2^121 + εAkita`.
* **Completeness.** For a clear claim that `RAccepts` accepts on `O` with slot witnesses `Ws`
  and a table that holds them and the honest counts, some prover is accepted with the honest
  result with probability at least one less `Verifier.completenessError`, the density of the
  lookup challenges that meet a table value plus that of the challenges with no row point.

`εAkita` has no number. The completeness error is not bounded by a number here. -/
def RSlotCompressionRun (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)),
    let X := rSlotIVC children hK params seed circuits B T lays words
    let R := rSlotScheme children hK params seed circuits B T lays words
    ∀ S : X.SlotCompression, S.Premises (1 / 2 ^ 121) →
    ∀ O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4,
      (∀ (st : Strategy (Option R.RunResult)) (queries : ℕ),
        prob st (restore (R.finalGame S O) queries [])
          (fun out => ¬ ∀ a, out = some a → ∀ claim res, a = some (claim, res) →
            R.RAccepts O (R.withSlots (extracted S res) claim)) ≤ queries * (1 / 2 ^ 121)) ∧
      (∀ (Real : Type) (winsOf : Real → ℝ) (queries : ℕ) (εAkita : ℝ),
        OpeningKnowledge (R.finalGame S O) winsOf (R.RunForged O) queries εAkita →
          ∀ real, winsOf real ≤ queries * (1 / 2 ^ 121) + εAkita) ∧
      ∀ (claim : R.ClearClaim) (Ws : Slots X.shape.AccWitness)
        (p : FinalProof R.types (Unit × R.Final)) (U : R.types.Running) (W : ℕ → ZMod Q),
        R.RAccepts O (R.withSlots Ws claim) → claim.proof = some p →
        R.scheme.verify R.scheme.key (claim.steps - 1) p.running p.fresh p.proof = some U →
        (∀ c, (S.layout.witness c).vars ≤ 6 + 20) →
        (∀ c, 2 * X.slotBound U.1.schedule.depths c + 1 ≤ Q) →
        (∀ c, ∀ y < 2 ^ (S.layout.witness c).vars, W ((S.layout.witness c).offset + y) =
          witnessCell (fun j => RqC.toRq (Ws.get (slotAt c) j)) y) →
        HonestCounts (S.argParams U.1.schedule.depths) W →
        ∃ strategy : Strategy R.RunResult,
          1 - completenessError (S.argParams U.1.schedule.depths) ≤
            prob strategy (R.finalGame S O)
              fun out => out = some (claim, some (U.1, S.honestClaims U.1 Ws, W))

theorem rSlotCompressionRun_of (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : RSlotCompressionRun children hK params seed T := by
  intro circuits B lays words X R S prem O
  exact ⟨fun st queries => run_sound S prem st queries,
    fun Real winsOf queries εAkita akita real =>
      run_real_sound S prem winsOf queries εAkita akita real,
    fun claim Ws p U W accepts proof returned cells small holds counts =>
      finalGame_complete_prob S prem W accepts proof returned cells small holds counts⟩

/-- **The running compressed final verifier of variant R with 9 children.** -/
def V1RSlotCompressionRun : Prop :=
  AtDeployed (RSlotCompressionRun 9 nine_children)

theorem v1RSlotCompressionRun : V1RSlotCompressionRun := fun _ _ =>
  rSlotCompressionRun_of 9 nine_children _ _ _

/-- **The running compressed final verifier of variant R with 10 children.** -/
def V1RSlotCompressionRunTen : Prop :=
  AtDeployed (RSlotCompressionRun 10 ten_children)

theorem v1RSlotCompressionRunTen : V1RSlotCompressionRunTen := fun _ _ =>
  rSlotCompressionRun_of 10 ten_children _ _ _

end ProtogaLattice.Tests.TwoSlotRSlotCompressionRun

#audit_axioms ProtogaLattice.Tests.TwoSlotRSlotCompressionRun.rSlotCompressionRun_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRSlotCompressionRun.v1RSlotCompressionRun
#audit_axioms ProtogaLattice.Tests.TwoSlotRSlotCompressionRun.v1RSlotCompressionRunTen
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.SlotCompression.shaped_honest
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.SlotCompression.tablesDistinct
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.SlotCompression.game_complete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.withSlots_withResult
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.finalGame_avoids
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.finalGame_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.run_sound
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.run_sound_forged
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.run_real_sound
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.compressedAccepts_of_rAccepts
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.finalGame_complete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.finalGame_complete_prob
