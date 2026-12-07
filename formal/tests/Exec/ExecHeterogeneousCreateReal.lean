import ProtogaLattice.Proofs.Compression.Heterogeneous.CreateReal
import tests.Meta.AxiomAudit

/-!
# Real opening checks on the five linked statements
-/


namespace ProtogaLattice.Tests.ExecHeterogeneousCreateReal

open ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.HeterogeneousCreate
  ProtogaLattice.Exec.IVC.HeterogeneousFresh ProtogaLattice.Exec.Memory

attribute [local instance] ProtogaLattice.Exec.Circuit.fact_nonSquare_v1

variable {Meta : Type} {C : Create}
  {codec : PieceWire.Interfaces Meta (PieceWire.InnerProof fieldModulus)}
  {ctx : PieceWire.Context Meta Digest fieldModulus}
  (P : Profile (ℓ₀ := 6) C.lanes) (frame : Create.Frame C codec ctx)

example : C.OpeningFailed P (some (some (frame, none))) := by
  exact ⟨frame, none, rfl, by simp⟩

example (out : Profile.Outcome (ℓ₀ := 6) C.lanes)
    (wrong : C.publicStatements out ≠ frame.verified.checked.statements) :
    C.OpeningFailed P (some (some (frame, some out))) := by
  refine ⟨frame, some out, rfl, ?_⟩
  rintro ⟨other, same, bound, _⟩
  cases same
  exact wrong bound

example (out : Profile.Outcome (ℓ₀ := 6) C.lanes)
    (same : C.publicStatements out = frame.verified.checked.statements)
    (joined : C.Joined (C.checkedOfWire frame.verified.checked frame.registration)
      (P.evidence C.read out)) :
    ¬ C.OpeningFailed P (some (some (frame, some out))) := by
  rintro ⟨_, _, equal, fail⟩
  cases equal
  exact fail ⟨out, rfl, same, joined⟩

open ProtogaLattice.Compression ProtogaLattice.Compression.Game

/-- Under Akita opening knowledge, the probability of failing to recover a joined create from a
registered five-claim frame is bounded by the query budget times the per-query error plus the
opening knowledge error. -/
def LinkedCreateRealSound : Prop :=
  ∀ (Meta : Type) (C : Create) (codec : PieceWire.Interfaces Meta (PieceWire.InnerProof fieldModulus))
    (ctx : PieceWire.Context Meta Digest fieldModulus) (profile : Profile (ℓ₀ := 6) C.lanes)
    (ε εAkita : ℝ) (real : Game (Create.OpeningOutcome C codec ctx)) (queries : ℕ),
    0 ≤ ε → profile.Fits ε →
    OpeningKnowledge (C.openingGame profile codec ctx)
      (fun st : Strategy (Create.OpeningResult C codec ctx) =>
        prob st (restore real queries []) (C.OpeningFailed profile)) (C.OpeningFailed profile) queries εAkita →
    ∀ st, prob st (restore real queries []) (C.OpeningFailed profile) ≤ queries * ε + εAkita

theorem linkedCreateRealSound : LinkedCreateRealSound := by
  intro _ C _ _ profile _ _ real queries nonneg fits akita st
  exact C.opening_real_sound profile nonneg fits real queries akita st

end ProtogaLattice.Tests.ExecHeterogeneousCreateReal

#audit_axioms ProtogaLattice.Compression.Game.OpeningKnowledge.transfer
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.real_sound
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousCreate.Create.opening_ideal_sound
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousCreate.Create.openingExtractOn_joined
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousCreate.Create.opening_real_sound
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousCreate.Create.openingExtractOn_of_accepts
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousCreate.Create.openingGame_avoids
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousCreate.Create.openingGame_densityLe

#audit_axioms ProtogaLattice.Tests.ExecHeterogeneousCreateReal.linkedCreateRealSound
