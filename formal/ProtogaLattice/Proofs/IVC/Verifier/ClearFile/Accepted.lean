import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.Seven
import ProtogaLattice.Implementation.Machines.Tapes.ConstantOutput

/-! # An admitted machine with an accepted zero-step submission for every seed -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work

open Protocols.IVC Kind14History Kind14Arguments CheckpointChosenTape
attribute [local instance] Circuit.fact_nonSquare_v1

def stationary : Arguments :=
  ⟨⟨0, 0, fun _ => []⟩, [], 0, [0,0,0,0], [0,0,0,0], none⟩

def stationaryRun : Run (fun _ => 0) := fun _ _ => encoding.encode stationary

noncomputable def stationaryProfile := TabulatedControl.translated (ConstantOutput.profile (encoding.encode stationary).length)

theorem stationary_admitted : TabulatedControl.Admits stationaryProfile (fun _ => 0) stationaryRun :=
  TabulatedControl.admits_translated (ConstantOutput.admitted _)

theorem stationary_accepted (z : Seed) (t : Tape (fun _ => 0)) :
    ∃ s, decode (CheckpointChosenTape.bytes stationaryRun t z) = some s ∧
      Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some () ∧ hasRun s z := by
  have ok : stationary.check.isSome := by decide
  obtain ⟨s,read⟩ := Option.isSome_iff_exists.mp ok
  have fields := (check_iff _ _).1 read
  obtain ⟨_,_,_,_,_,steps,start,finish,file⟩ := fields
  have good : Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some () := by
    rw [steps,start,finish,file,Kind14Verifier.verifyV1]
    change Kind14Verifier.verify _ _ _ 0 [0,0,0,0] [0,0,0,0] none = some ()
    rw [Kind14Verifier.verify_absent]
    rfl
  refine ⟨s,(decode_iff ..).2 ⟨stationary,rfl,read⟩,good,?_⟩
  by_contra bad
  have present := file_present s z good bad
  rw [file] at present
  contradiction

open scoped Classical in
theorem stationary_false_rate : evidenceChance 32 stationaryRun falseFile = 0 := by
  suffices (evidenceChance 32 stationaryRun falseFile : ℝ) = 0 by exact_mod_cast this
  have good (z : Seed) (t : Tape (fun _ => 0)) :
      ¬ falseFile (List.ofFn z) (CheckpointChosenTape.bytes stationaryRun t z) := by
    obtain ⟨s,read,_,honest⟩ := stationary_accepted z t
    rintro ⟨y,q,seed,decoded,_,bad⟩
    cases List.ofFn_injective seed
    cases Option.some.inj (read.symm.trans decoded)
    exact bad honest
  rw [average]
  simp only [mass, ite_eq_right (good _ _), Fintype.expect_const]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work
