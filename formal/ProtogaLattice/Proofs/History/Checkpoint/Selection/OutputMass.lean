import ProtogaLattice.Proofs.History.Checkpoint.Output.Mass
import ProtogaLattice.Proofs.History.Checkpoint.Output.CrossApplication

/-! # Two-seed collision reporting for encoded kind-14 submissions -/

namespace ProtogaLattice.Exec.IVC.CheckpointChosenOutputMass
open AdaptiveFoldGame Kind14History CheckpointCrossApplication Finset Fintype
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
variable (A : Seed → List Bool)

def bad (z : Seed) := Kind14Work.falseFile (List.ofFn z) (A z)

noncomputable def output (z : Seed) : Option Label :=
  if bad A z then (Kind14Arguments.decode (A z)).bind (fun s => label s z) else none

def wins (z w : Seed) : Prop :=
  ∃ s t, Kind14Arguments.decode (A z) = some s ∧ Kind14Arguments.decode (A w) = some t ∧ reported s t z w

theorem decoded (z : Seed) (h : bad A z) :
    ∃ s, Kind14Arguments.decode (A z) = some s ∧
      Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some () ∧ ¬Kind14Work.hasRun s z := by
  obtain ⟨u,s,seed,read,ok,absent⟩ := h
  cases List.ofFn_injective seed
  exact ⟨s,read,ok,absent⟩

theorem labeled (z : Seed) (h : bad A z) : ∃ d, output A z = some d := by
  obtain ⟨s,read,ok,absent⟩ := decoded A z h
  let B := fun (_ : Seed) => (⟨s.steps,s.start,s.finish,s.file⟩ : CheckpointClearFileProducer.Arguments)
  obtain ⟨d,out⟩ := CheckpointOutputMass.has_digest s.app B z ⟨ok,absent⟩
  change (if Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some () then CheckpointOutputBinding.digest s z else none) = some d at out
  rw [ite_eq_left ok] at out
  exact ⟨(CheckpointSeedBinding.tag s z,d),by simp only [output,ite_eq_left h,read,Option.bind_some,label,out,Option.map_some]⟩

theorem sound (z w : Seed) (v : Label) (distinct : z ≠ w)
    (left : output A z = some v) (right : output A w = some v) : wins A z w := by
  have take (i : Seed) (hit : output A i = some v) :
      ∃ s, Kind14Arguments.decode (A i) = some s ∧ label s i = some v ∧
        Kind14Verifier.verifyV1 (s.key i) s.steps s.start s.finish s.file = some () := by
    unfold output at hit
    split at hit
    · obtain ⟨s,read,ok,_⟩ := decoded A i (by assumption)
      rw [read,Option.bind_some] at hit
      exact ⟨s,read,hit,ok⟩
    · cases hit
  obtain ⟨s,ds,ls,hs⟩ := take z left
  obtain ⟨t,dt,lt,ht⟩ := take w right
  exact ⟨s,t,ds,dt,reports s t z w distinct v ls lt hs ht⟩

noncomputable def targets := univ.biUnion fun z => (output A z).toFinset

attribute [local irreducible] bad output
set_option maxRecDepth 4096 in
theorem false_bound :
    let p := 𝔼 z : Seed, if bad A z then (1:ℝ) else 0
    p^2 ≤ ((targets A).card : ℝ) * (p * (1 / 2^256) +
      𝔼 z : Seed, 𝔼 w : Seed, if wins A z w then (1:ℝ) else 0) := by
  have mass (z : Seed) : SeedLabelMass.score (output A) (targets A) z = if bad A z then (1:ℝ) else 0 := by
    by_cases h : bad A z
    · obtain ⟨v,hit⟩ := labeled A z h
      have mem := CheckpointOutputMass.member_image (output A) z v hit
      exact (ite_eq_left (show ∃ e ∈ targets A, output A z = some e from ⟨v,mem,hit⟩)).trans (ite_eq_left h).symm
    · simp only [SeedLabelMass.score,output,ite_eq_right h,reduceCtorEq,and_false,exists_const,ite_false]
  simpa only [mass] using SeedLabelMass.concentration (output A) (wins A) (sound A) (targets A)

end ProtogaLattice.Exec.IVC.CheckpointChosenOutputMass
