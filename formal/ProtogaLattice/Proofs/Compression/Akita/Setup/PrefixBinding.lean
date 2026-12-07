import ProtogaLattice.Implementation.Compression.Akita.Ordinary.Setup
import ProtogaLattice.Proofs.Compression.Akita.Setup.PrefixTableStream

/-! # Ordinary root setup binding with the seed-derived prefix

Akita d50f700, `verify_setup_sumcheck` and `commit_streamed_prefix`. Once the child
authenticates the transmitted value as a public-prefix evaluation, a wrong inner product
requires a nonzero quadratic discrepancy at an actual replayed challenge.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaSetupPrefixBinding

open CompressedArgument CompressedTranscript Compression.Lib AkitaSetupPrefixTable
attribute [local instance] Circuit.fact_nonSquare_v1

theorem checked (key : Key) (row : ℕ × ℕ) (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint)
    (two : AkitaStageTwoReplay.Checkpoint) (c : AkitaStageThree.Checkpoint)
    (g : AkitaSetupQuery.Geometry) (roles : List AkitaSetupQuery.Role)
    (plan : AkitaSetupQueryPlan.prepare row t.tau1 = some (g,roles))
    (verified : AkitaStageThree.checked (AkitaSetupQueryPlan.weight row s.alpha t.tau1 two.point) key row two = some c)
    (budget : ℕ) (pages : Pages c.selected.slot) (derived : derive c.selected.slot budget = some pages)
    (wrong : c.setupClaim ≠ cubeSum c.selected.slot.rounds fun i =>
      table pages i * AkitaSetupQuery.flatTable g roles s.alpha two.point i) :
    AkitaStageThreeSoundness.Repairs ![table pages,AkitaSetupQuery.flatTable g roles s.alpha two.point]
      c.selected.slot.rounds c.steps [] c.setupClaim ∨ ¬ publicValue c.selected.slot c.point c.prefixEval := by
  obtain hit | mismatch := AkitaOrdinarySetup.setup_binding (table pages) key row s t two c g roles plan verified wrong
  · exact Or.inl hit
  · right
    intro value
    obtain ⟨read,_⟩ := (AkitaStageThree.checked_iff ..).mp verified
    obtain ⟨len,point,_⟩ := AkitaStageThree.verified _ _ _ _ read
    have arity : c.point.length = c.selected.slot.rounds := by rw [← point,List.length_map,len]
    exact mismatch (public_value_unique value ⟨budget,(evaluated_iff ..).mpr ⟨arity,pages,derived,rfl⟩⟩)

end ProtogaLattice.Exec.IVC.Lane.AkitaSetupPrefixBinding
