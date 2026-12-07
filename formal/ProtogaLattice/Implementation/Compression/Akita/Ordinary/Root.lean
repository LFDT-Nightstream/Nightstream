import ProtogaLattice.Implementation.Compression.Akita.Registered.Weights
import ProtogaLattice.Implementation.Compression.Akita.Relation.Matrix
import ProtogaLattice.Spec.Compression.Akita.StageThree.Protocol

/-!
# Ordinary root verification through the recursive setup sumcheck

Akita d50f700 `fold/mod.rs::verify_fold` uses the Stage 3 input in the Stage 2
relation matrix. Its successor checks openings for the Stage 2 witness and the
Stage 3 setup prefix in the selected commitment.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaOrdinaryRoot

open CompressedArgument CompressedTranscript AkitaRootVerifier AkitaRootSponge AkitaFoldChallengeVerifier
attribute [local instance] Circuit.fact_nonSquare_v1

structure Suffix where
  queryWeight : List E → Option E
  verifyChild : AkitaStageThree.Checkpoint → Bool

abbrev Prepare := Key → (ℕ × ℕ) → Bytes → (r : Root) → Draw → Decoded r →
  AkitaSuccessor.Checkpoint → AkitaRingSwitch.Checkpoint → E → AkitaStageOne.Checkpoint →
  AkitaStageTwoInput.Checkpoint → AkitaStageTwoReplay.Checkpoint → Suffix

def matrix (suffix : Suffix) (key : Key) (row : ℕ × ℕ) {r : Root} (c : Decoded r)
    (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint) (two : AkitaStageTwoReplay.Checkpoint) : Option E := do
  let three ← AkitaStageThree.checked suffix.queryWeight key row two
  guard (suffix.verifyChild three)
  AkitaRelationMatrix.weight row c s.alpha t.tau1 two.point three.setupClaim

theorem matrix_iff (suffix : Suffix) (key : Key) (row : ℕ × ℕ) {r : Root} (c : Decoded r)
    (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint) (two : AkitaStageTwoReplay.Checkpoint) (value : E) :
    matrix suffix key row c s t two = some value ↔ ∃ three w,
      AkitaStageThree.read key row two = some three ∧ suffix.queryWeight three.point = some w ∧
      three.outputClaim = three.prefixEval*w ∧ suffix.verifyChild three = true ∧
      AkitaRelationMatrix.weight row c s.alpha t.tau1 two.point three.setupClaim = some value := by
  constructor
  · intro ok
    obtain ⟨three,checked,rest⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,child,weight⟩ := Option.bind_eq_some_iff.mp rest
    obtain ⟨read,w,query,eq⟩ := (AkitaStageThree.checked_iff ..).mp checked
    exact ⟨three,w,read,query,eq,by simpa [guard] using child,weight⟩
  · rintro ⟨three,w,read,query,eq,child,weight⟩
    have checked := (AkitaStageThree.checked_iff ..).mpr ⟨read,w,query,eq⟩
    simp [matrix,checked,child,weight]

def relation (prepare : Prepare) : AkitaBinaryWeight.ResolveLinear :=
  fun key row session r d c s t scalar one mix two =>
    matrix (prepare key row session r d c s t scalar one mix two) key row c s t two

def verify (prepare : Prepare) : CompressedVerifiedFile.VerifyOpening :=
  AkitaRegisteredWeights.fixed (relation prepare)

end ProtogaLattice.Exec.IVC.Lane.AkitaOrdinaryRoot
